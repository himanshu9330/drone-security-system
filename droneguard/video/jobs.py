"""Background video processing jobs with ThreadPool VLM, incremental DB writes, sha256 cache, cancel, and basic mode."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Optional

from droneguard.config import load_rules, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import IncrementalSessionWriter
from droneguard.timeutil import format_ts, parse_ts
from droneguard.video.detector import detect_objects_in_frame
from droneguard.video.frames import (
    DEFAULT_MAX_DURATION_S,
    DEFAULT_MAX_FILE_BYTES,
    SampledFrame,
    sample_frames,
    save_keyframes,
)
from droneguard.video.mapper import load_video_vocab, map_frame
from droneguard.video.prompts import BATCH_SYSTEM_PROMPT, SYSTEM_PROMPT, build_user_text, build_zones_text
from droneguard.video.telemetry_sim import attach_telemetry, generate_telemetry
from droneguard.video.vlm import (
    FrameState,
    HazardState,
    ObjectState,
    OpenRouterVlm,
    VlmResult,
    clean_env_value,
    create_vlm_client,
    load_env_file,
)


@dataclass
class VideoJob:
    """Thread-safe status record for a background video processing job."""

    job_id: str
    session_id: str
    db_path: str
    mode: str  # "vlm" or "basic"
    video_sha256: str
    status: str = "queued"  # queued | running | done | cancelled | error
    total_frames: int = 0
    frames_done: int = 0
    stage: str = "Queued"
    started_at: float = field(default_factory=time.monotonic)
    error_message: Optional[str] = None
    from_file_cache: bool = False
    timings: dict[str, Any] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event)


_JOBS_LOCK = threading.Lock()
_JOB_EXEC_LOCK = threading.Lock()
_JOBS: dict[str, VideoJob] = {}
_FILE_HASH_CACHE: dict[tuple[str, str], str] = {}


def clear_job_caches() -> None:
    """Clear in-memory job registry and sha256 cache (primarily for tests)."""
    with _JOBS_LOCK:
        _JOBS.clear()
        _FILE_HASH_CACHE.clear()


def get_job(job_id: str) -> Optional[VideoJob]:
    """Return the VideoJob for job_id if present."""
    with _JOBS_LOCK:
        return _JOBS.get(job_id)


def cancel_job(job_id: str) -> bool:
    """Signal a running job to cancel between frames."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return False
        job.cancel_event.set()
        return True


def _validate_video_limits(
    video_path: Path,
    size_bytes: int,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
) -> None:
    if size_bytes > max_file_bytes:
        raise ValueError(
            f"Video file is {size_bytes / (1024 * 1024):.1f} MB, exceeding the "
            f"{max_file_bytes / (1024 * 1024):.0f} MB upload limit."
        )
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open uploaded video: {video_path.name}")
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0.0:
            native_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames > 0:
            dur = total_frames / native_fps
            if dur > max_duration_s + 0.5:
                raise ValueError(
                    f"Video duration is {dur:.1f} s, exceeding the {max_duration_s:.0f} s upload limit."
                )
    finally:
        cap.release()


def _infer_basic_zone(bx: int, by: int, bw: int, bh: int, w: int, h: int, zones_cfg: Any) -> str:
    """Assign a plausible zone name from box center when running without VLM."""
    cx = (bx + bw / 2.0) / max(1, w)
    cy = (by + bh / 2.0) / max(1, h)
    names = {z.name for z in zones_cfg.zones} if zones_cfg is not None else set()
    if cx >= 0.52 and cy >= 0.45 and "parked_car_area" in names:
        return "parked_car_area"
    if cx < 0.42 and "sidewalk" in names:
        return "sidewalk"
    if "road" in names:
        return "road"
    if zones_cfg is not None and zones_cfg.zones:
        return zones_cfg.zones[0].name
    return "monitored_area"


def basic_motion_analyze(sampled: list[SampledFrame], zones_cfg: Any = None) -> list[FrameState]:
    """Quick (no AI vision) motion + size heuristic labeled 'basic'."""
    import cv2
    import numpy as np

    states: list[FrameState] = []
    prev_gray = None
    for frame in sampled:
        arr = np.frombuffer(frame.jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        objects: list[ObjectState] = []
        if bgr is not None:
            gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            if prev_gray is not None and prev_gray.shape == gray.shape:
                diff = cv2.absdiff(prev_gray, gray)
                _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                frame_area = float(gray.shape[0] * gray.shape[1]) or 1.0
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    frac = area / frame_area
                    if frac < 0.003:
                        continue
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    if frac >= 0.035 and bw >= bh:
                        label, desc = "car", "basic motion vehicle"
                    elif frac >= 0.005:
                        label, desc = "person", "basic motion person"
                    else:
                        label, desc = "other", "basic motion object"
                    zone_guess = _infer_basic_zone(bx, by, bw, bh, gray.shape[1], gray.shape[0], zones_cfg)
                    objects.append(
                        ObjectState(
                            label=label,
                            description=desc,
                            activity="other",
                            zone=zone_guess,
                            confidence=0.4,
                        )
                    )
                    if len(objects) >= 5:
                        break
            prev_gray = gray

        states.append(
            FrameState(
                scene=f"basic: {len(objects)} moving object(s) detected (no AI vision)",
                lighting="unknown",
                objects=objects,
                hazards=HazardState(fire_or_smoke=False),
            )
        )
    return states


def _run_job(
    job: VideoJob,
    video_path: Path,
    save_upload_s: float,
    video_start: str,
    fps: float,
    max_frames: int,
    zones_path: str,
    rules_path: str,
    frames_root: Path,
    cache_dir: Path,
    vlm_override: Any,
    cleanup_video_file: bool,
) -> None:
    with _JOBS_LOCK:
        job.stage = "Queued"
    with _JOB_EXEC_LOCK:
        if job.cancel_event.is_set():
            with _JOBS_LOCK:
                job.status = "cancelled"
                job.stage = "Cancelled"
            if cleanup_video_file and video_path.exists():
                video_path.unlink(missing_ok=True)
            return
        _run_job_locked(
            job,
            video_path,
            save_upload_s,
            video_start,
            fps,
            max_frames,
            zones_path,
            rules_path,
            frames_root,
            cache_dir,
            vlm_override,
            cleanup_video_file,
        )


def _run_job_locked(
    job: VideoJob,
    video_path: Path,
    save_upload_s: float,
    video_start: str,
    fps: float,
    max_frames: int,
    zones_path: str,
    rules_path: str,
    frames_root: Path,
    cache_dir: Path,
    vlm_override: Any,
    cleanup_video_file: bool,
) -> None:
    load_env_file(".env", override=True)
    t_job0 = time.perf_counter()
    try:
        with _JOBS_LOCK:
            job.status = "running"
            job.stage = "Sampling frames"

        zones_cfg = load_zones_config(zones_path)
        override_path = None if str(rules_path).replace("\\", "/") == "config/rules.yaml" else rules_path
        rules_cfg = load_rules("config/rules.yaml", override_path)
        vocab = load_video_vocab()

        t_ext0 = time.perf_counter()
        sampled = sample_frames(
            video_path,
            fps=fps,
            max_frames=max_frames,
            long_side=768,
            jpeg_quality=80,
            dedup_threshold=2.5,
            spread_evenly=True,
            max_duration_s=DEFAULT_MAX_DURATION_S,
            max_file_bytes=DEFAULT_MAX_FILE_BYTES,
        )
        session_frames_dir = frames_root / job.session_id
        if session_frames_dir.exists():
            for old_jpg in session_frames_dir.glob("*.jpg"):
                old_jpg.unlink(missing_ok=True)
        saved_paths = save_keyframes(sampled, session_frames_dir)
        t_ext_s = time.perf_counter() - t_ext0
        print(f"[TIMING] frame_extraction: {t_ext_s:.4f}s (frames={len(sampled)})")

        with _JOBS_LOCK:
            job.total_frames = len(sampled)
            job.stage = f"Analysing frame 0 of {len(sampled)}" if sampled else "Applying rules"

        start_dt = parse_ts(video_start)
        timestamps = [format_ts(start_dt + timedelta(seconds=f.t_seconds)) for f in sampled]
        tel_stream = generate_telemetry(timestamps)

        conn = connect(job.db_path)
        init_schema(conn)
        writer = IncrementalSessionWriter(conn, job.session_id, rules_cfg, zones_cfg)
        writer.start(
            source_type="video",
            created_at=timestamps[0] if timestamps else video_start,
            notes="basic" if job.mode == "basic" else "vlm",
        )

        t_vlm_total = 0.0
        vlm_calls = 0
        vlm_failures = 0
        daily_limit_hit = False
        last_vlm_err = ""

        try:
            if job.mode == "basic":
                t_b0 = time.perf_counter()
                basic_states = basic_motion_analyze(sampled, zones_cfg=zones_cfg)
                t_vlm_total = time.perf_counter() - t_b0
                for idx_f, (frame, ts, fs) in enumerate(zip(sampled, timestamps, basic_states), start=1):
                    if job.cancel_event.is_set():
                        with _JOBS_LOCK:
                            job.status = "cancelled"
                            job.stage = "Cancelled"
                        break
                    with _JOBS_LOCK:
                        job.stage = f"Analysing frame {idx_f} of {len(sampled)} (basic)"
                    obs = map_frame(
                        fs,
                        session_id=job.session_id,
                        frame_id=frame.frame_id,
                        timestamp=ts,
                        image_path=saved_paths.get(frame.frame_id),
                        telemetry=None,
                        zones_config=zones_cfg,
                        vocab=vocab,
                    )
                    obs = attach_telemetry(obs, tel_stream)
                    writer.write_observation(obs)
                    with _JOBS_LOCK:
                        job.frames_done += 1
            else:
                if vlm_override is not None:
                    vlm = vlm_override
                else:
                    vlm = create_vlm_client(zones_config=zones_cfg, timeout_s=20.0, max_retries=1)

                t_pool0 = time.perf_counter()
                daily_limit_hit = False
                if hasattr(vlm, "describe_batch") and sampled:
                    with _JOBS_LOCK:
                        job.stage = f"Analysing 1 of {len(sampled)} (batch)"
                    batch_input = [(f.frame_id, f.t_seconds, f.jpeg_bytes) for f in sampled]
                    batch_res = vlm.describe_batch(
                        batch_input,
                        BATCH_SYSTEM_PROMPT,
                        build_zones_text(zones_cfg),
                    )
                    for idx_f, (frame, ts) in enumerate(zip(sampled, timestamps), start=1):
                        if job.cancel_event.is_set():
                            with _JOBS_LOCK:
                                job.status = "cancelled"
                                job.stage = "Cancelled"
                            break
                        with _JOBS_LOCK:
                            job.stage = f"Analysing frame {idx_f} of {len(sampled)}"
                        res = batch_res.get(frame.frame_id) or VlmResult(model_used="gemini", error="missing_frame")
                        vlm_calls += 1
                        if res.error == "daily_free_limit_reached":
                            daily_limit_hit = True
                        if res.frame_state is None or res.error:
                            vlm_failures += 1
                            if res.error:
                                last_vlm_err = res.error
                        obs = map_frame(
                            res.frame_state,
                            session_id=job.session_id,
                            frame_id=frame.frame_id,
                            timestamp=ts,
                            image_path=saved_paths.get(frame.frame_id),
                            telemetry=None,
                            zones_config=zones_cfg,
                            vocab=vocab,
                        )
                        if res.error and "vlm_unavailable" not in obs.warnings:
                            obs.warnings.append("vlm_unavailable")
                        if res.error and res.error not in obs.warnings:
                            obs.warnings.append(res.error)
                        obs = attach_telemetry(obs, tel_stream)
                        writer.write_observation(obs)
                        with _JOBS_LOCK:
                            job.frames_done += 1
                else:
                    def _call_one(frame: SampledFrame) -> tuple[VlmResult, list[Any], float]:
                        user_text = build_user_text(zones_cfg, [], frame.t_seconds)
                        t0 = time.perf_counter()
                        res = vlm.describe(frame.jpeg_bytes, SYSTEM_PROMPT, user_text)
                        use_yolo = vlm_override is None
                        det = detect_objects_in_frame(frame.jpeg_bytes) if use_yolo else []
                        return res, det, (time.perf_counter() - t0)

                    workers = 1
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        ordered: list[tuple[SampledFrame, str, Future[tuple[VlmResult, list[Any], float]]]] = [
                            (frame, ts, pool.submit(_call_one, frame))
                            for frame, ts in zip(sampled, timestamps)
                        ]
                        for idx_f, (frame, ts, fut) in enumerate(ordered, start=1):
                            if job.cancel_event.is_set():
                                for _, _, rem in ordered:
                                    rem.cancel()
                                with _JOBS_LOCK:
                                    job.status = "cancelled"
                                    job.stage = "Cancelled"
                                break
                            with _JOBS_LOCK:
                                job.stage = f"Analysing frame {idx_f} of {len(sampled)}"
                            try:
                                res, det_boxes, call_s = fut.result()
                            except Exception as exc:
                                res = VlmResult(model_used="error", error=str(exc))
                                det_boxes = []
                                call_s = 0.0
                            vlm_calls += 1
                            if res.error == "daily_free_limit_reached":
                                daily_limit_hit = True
                            if res.frame_state is None or res.error:
                                vlm_failures += 1
                            print(
                                f"[TIMING] vlm_call frame={frame.frame_id}: {call_s:.4f}s "
                                f"(from_cache={res.from_cache}, error={res.error})"
                            )
                            obs = map_frame(
                                res.frame_state,
                                session_id=job.session_id,
                                frame_id=frame.frame_id,
                                timestamp=ts,
                                image_path=saved_paths.get(frame.frame_id),
                                telemetry=None,
                                zones_config=zones_cfg,
                                vocab=vocab,
                                detected_boxes=det_boxes,
                            )
                            if res.error and "vlm_unavailable" not in obs.warnings:
                                obs.warnings.append("vlm_unavailable")
                            if res.error and res.error not in obs.warnings:
                                obs.warnings.append(res.error)
                            obs = attach_telemetry(obs, tel_stream)
                            writer.write_observation(obs)
                            with _JOBS_LOCK:
                                job.frames_done += 1
                t_vlm_total = time.perf_counter() - t_pool0

            with _JOBS_LOCK:
                if job.status != "cancelled":
                    job.stage = "Applying rules"
            writer.finalize()
        finally:
            conn.close()

        total_s = time.perf_counter() - t_job0
        timings = {
            "save_upload_s": round(save_upload_s, 4),
            "frame_extraction_s": round(t_ext_s, 4),
            "vlm_s": round(t_vlm_total, 4),
            "vlm_calls": vlm_calls,
            "vlm_failures": vlm_failures,
            "entity_tracking_s": round(writer.t_track_s, 4),
            "rules_s": round(writer.t_rules_s, 4),
            "db_write_s": round(writer.t_db_s, 4),
            "index_build_s": round(writer.t_fts_s, 4),
            "total_s": round(total_s, 4),
        }
        with _JOBS_LOCK:
            job.timings = timings
            if job.status != "cancelled":
                if job.mode == "vlm" and vlm_calls > 0 and vlm_failures >= vlm_calls:
                    job.status = "error"
                    job.stage = "Failed"
                    if daily_limit_hit:
                        job.error_message = "Daily free limit reached. Try again after midnight Pacific."
                    elif last_vlm_err == "rate_limited_429":
                        job.error_message = "Gemini rate limit (RPM) reached. Please wait a minute and retry."
                    elif last_vlm_err.startswith("auth_error_"):
                        job.error_message = "Gemini API key was rejected (401/403). Check GEMINI_API_KEY in .env."
                    else:
                        detail = f" ({last_vlm_err[:120]})" if last_vlm_err else ""
                        job.error_message = f"AI vision analysis failed{detail}."
                else:
                    job.status = "done"
                    job.stage = (
                        "Done (daily free limit reached — partial results saved)"
                        if daily_limit_hit
                        else "Done"
                    )
                    if vlm_calls == 0 or vlm_failures < vlm_calls:
                        _FILE_HASH_CACHE[(job.video_sha256, job.mode)] = job.job_id
    except Exception as exc:
        with _JOBS_LOCK:
            job.status = "error"
            job.stage = "Failed"
            job.error_message = str(exc)
    finally:
        if cleanup_video_file:
            video_path.unlink(missing_ok=True)


def start_video_job(
    video_bytes: bytes,
    filename: str,
    session_id: str,
    *,
    video_start: str = "2026-12-10T02:00:00",
    fps: float = 0.5,
    max_frames: int = 20,
    mode: str = "auto",
    zones_path: str = "data/zones_footage1.yaml",
    rules_path: str = "config/rules_video.yaml",
    frames_root: str | Path = Path(tempfile.gettempdir()) / "droneguard_upload_frames",
    cache_dir: str | Path = "data/vlm_cache",
    db_path: Optional[str | Path] = None,
    vlm_override: Any = None,
) -> VideoJob:
    """Validate upload, check sha256 file cache, and launch background processing thread."""
    load_env_file(".env", override=True)
    has_key = bool(
        clean_env_value(os.environ.get("GEMINI_API_KEY", ""))
        or clean_env_value(os.environ.get("OPENROUTER_API_KEY", ""))
    )
    can_vlm = has_key
    if mode == "basic" or (mode == "auto" and not can_vlm and vlm_override is None):
        resolved_mode = "basic"
    else:
        resolved_mode = "vlm"

    video_sha = hashlib.sha256(video_bytes).hexdigest()
    with _JOBS_LOCK:
        cached_jid = _FILE_HASH_CACHE.get((video_sha, resolved_mode))
        if cached_jid and cached_jid in _JOBS:
            prev = _JOBS[cached_jid]
            if prev.status == "done" and Path(prev.db_path).exists():
                return VideoJob(
                    job_id=prev.job_id,
                    session_id=prev.session_id,
                    db_path=prev.db_path,
                    mode=prev.mode,
                    video_sha256=prev.video_sha256,
                    status="done",
                    total_frames=prev.total_frames,
                    frames_done=prev.frames_done,
                    from_file_cache=True,
                    timings=dict(prev.timings),
                )

    t_save0 = time.perf_counter()
    suffix = Path(filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_vid:
        tmp_vid.write(video_bytes)
        tmp_vid_path = Path(tmp_vid.name)
    save_upload_s = time.perf_counter() - t_save0
    print(f"[TIMING] save_upload: {save_upload_s:.4f}s (bytes={len(video_bytes)})")

    try:
        _validate_video_limits(tmp_vid_path, len(video_bytes))
    except Exception:
        tmp_vid_path.unlink(missing_ok=True)
        raise

    clean_sid = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id.strip()) or "uploaded_video"
    target_db = Path(db_path) if db_path else (Path(tempfile.gettempdir()) / f"droneguard_upload_{clean_sid}.db")
    capped_frames = min(max(1, int(max_frames)), 20)
    job_id = f"job_{video_sha[:10]}_{int(time.time() * 1000)}"

    job = VideoJob(
        job_id=job_id,
        session_id=clean_sid,
        db_path=str(target_db),
        mode=resolved_mode,
        video_sha256=video_sha,
        status="queued",
    )
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    worker = threading.Thread(
        target=_run_job,
        args=(
            job,
            tmp_vid_path,
            save_upload_s,
            video_start,
            float(fps),
            capped_frames,
            zones_path,
            rules_path,
            Path(frames_root),
            Path(cache_dir),
            vlm_override,
            True,
        ),
        daemon=True,
    )
    worker.start()
    return job
