"""OpenCV frame sampler and keyframe writer for VLM video perception."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import BaseModel


DEFAULT_MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MB
DEFAULT_MAX_DURATION_S = 60.0


class SampledFrame(BaseModel):
    """Single sampled video frame encoded as JPEG bytes."""

    index: int
    frame_id: str
    t_seconds: float
    jpeg_bytes: bytes


def _is_near_duplicate(prev_gray: object, curr_bgr: object, threshold: float) -> tuple[bool, object]:
    """Compare downscaled grayscale frames; return (is_dup, curr_gray)."""
    import cv2
    import numpy as np

    small = cv2.resize(curr_bgr, (64, 64))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if prev_gray is None or threshold <= 0.0:
        return False, gray
    mad = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
    return mad < threshold, gray


def sample_frames(
    video_path: str | Path,
    fps: float = 1.0,
    max_frames: int = 60,
    long_side: int = 768,
    jpeg_quality: int = 80,
    *,
    dedup_threshold: float = 0.0,
    spread_evenly: bool = False,
    max_duration_s: Optional[float] = None,
    max_file_bytes: Optional[int] = None,
) -> list[SampledFrame]:
    """Sample frames from video_path, resize without upscaling, and encode JPEG."""
    import cv2

    vpath = Path(video_path)
    if max_file_bytes is not None and vpath.exists():
        size_b = vpath.stat().st_size
        if size_b > max_file_bytes:
            mb = size_b / (1024 * 1024)
            lim_mb = max_file_bytes / (1024 * 1024)
            raise ValueError(f"Video file is {mb:.1f} MB, which exceeds the {lim_mb:.0f} MB upload limit.")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    sampled: list[SampledFrame] = []
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0.0:
            native_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if max_duration_s is not None and total_frames > 0:
            duration_s = total_frames / native_fps
            if duration_s > max_duration_s + 0.5:
                raise ValueError(
                    f"Video is {duration_s:.1f} s long, which exceeds the {max_duration_s:.0f} s upload limit."
                )

        step = max(1, round(native_fps / max(fps, 0.05)))
        if spread_evenly and total_frames > 0 and max_frames > 0:
            candidate_count = max(1, (total_frames + step - 1) // step)
            if candidate_count > max_frames:
                step = max(step, total_frames // max_frames)

        prev_gray = None
        read_index = 0
        while len(sampled) < max_frames:
            if read_index % step != 0:
                if not cap.grab():
                    break
                read_index += 1
                continue

            ok, bgr = cap.read()
            if not ok or bgr is None:
                break

            is_dup, cand_gray = _is_near_duplicate(prev_gray, bgr, dedup_threshold)
            if is_dup:
                read_index += 1
                continue
            prev_gray = cand_gray

            h, w = bgr.shape[:2]
            longer = max(w, h)
            if longer > long_side:
                scale = long_side / float(longer)
                bgr = cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))))

            ok_enc, buf = cv2.imencode(
                ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
            )
            if ok_enc:
                idx_1 = len(sampled) + 1
                sampled.append(
                    SampledFrame(
                        index=idx_1,
                        frame_id=f"F{idx_1:03d}",
                        t_seconds=read_index / native_fps,
                        jpeg_bytes=buf.tobytes(),
                    )
                )
            read_index += 1
    finally:
        cap.release()

    return sampled


def find_unanalysed_gaps(
    frames: list[SampledFrame],
    expected_interval_s: float = 2.0,
) -> list[dict[str, Any]]:
    """Return time gaps between consecutive sampled frames exceeding expected_interval_s + 0.5s."""
    gaps: list[dict[str, Any]] = []
    threshold = max(0.5, float(expected_interval_s)) + 0.5
    for i in range(len(frames) - 1):
        cur, nxt = frames[i], frames[i + 1]
        dt = nxt.t_seconds - cur.t_seconds
        if dt > threshold:
            gaps.append(
                {
                    "start_frame": cur.frame_id,
                    "end_frame": nxt.frame_id,
                    "start_s": round(cur.t_seconds, 1),
                    "end_s": round(nxt.t_seconds, 1),
                    "gap_s": round(dt, 1),
                }
            )
    return gaps


def save_keyframes(
    frames: list[SampledFrame],
    out_dir: str | Path,
    max_total_bytes: int = 25 * 1024 * 1024,
) -> dict[str, str]:
    """Write sampled JPEGs to out_dir (under 25 MB) and return {frame_id: path}."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    total_bytes = 0

    for frame in frames:
        if total_bytes + len(frame.jpeg_bytes) > max_total_bytes:
            break
        out_path = target_dir / f"{frame.frame_id}.jpg"
        out_path.write_bytes(frame.jpeg_bytes)
        total_bytes += len(frame.jpeg_bytes)
        written[frame.frame_id] = out_path.as_posix()

    return written
