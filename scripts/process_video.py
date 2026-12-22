"""CLI script to process a video file through OpenRouterVlm and the DroneGuard pipeline."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import timedelta
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

from pydantic import BaseModel, Field

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard.config import load_rules, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import process_observations
from droneguard.schema import Observation
from droneguard.timeutil import format_ts, parse_ts
from droneguard.video.frames import sample_frames, save_keyframes
from droneguard.video.mapper import load_video_vocab, map_frame
from droneguard.video.prompts import SYSTEM_PROMPT, build_user_text
from droneguard.video.scene_memory import SceneMemory
from droneguard.video.telemetry_sim import attach_telemetry, generate_telemetry
from droneguard.video.vlm import OpenRouterVlm, clean_env_value, create_vlm_client, load_env_file


class RunSummary(BaseModel):
    """Structured summary returned by run_video()."""

    session_id: str
    frames_processed: int
    vlm_calls: int
    cache_hits: int
    failures: int
    average_latency_s: float
    objects_logged: int
    entities: int
    alerts_by_severity: dict[str, int] = Field(default_factory=dict)
    seconds_elapsed: float
    model_used: str
    dropped_fields: list[str] = Field(default_factory=list)
    high_failure_warning: bool = False
    night_mismatch_warning: Optional[str] = None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Process a video using OpenRouterVlm.")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--db", default="data/demo.db", help="Path to SQLite DB")
    parser.add_argument("--session-id", default="video_demo", help="Session ID")
    parser.add_argument("--video-start", default="2026-12-10T12:00:00", help="Simulated ISO start time")
    parser.add_argument("--fps", type=float, default=1.0, help="Sampling FPS")
    parser.add_argument("--max-frames", type=int, default=60, help="Maximum sampled frames")
    parser.add_argument("--zones", default="data/zones_footage1.yaml", help="Path to zones YAML")
    parser.add_argument("--rules", default="config/rules_video.yaml", help="Path to rules override YAML")
    parser.add_argument("--model", default=None, help="VLM model override")
    parser.add_argument("--backend", default=None, help="VLM backend: florence (default), openrouter, or gemini")
    parser.add_argument("--replay", action="store_true", help="Replay from cache only (no network)")
    parser.add_argument("--battery-start", type=float, default=95.0, help="Simulated starting battery %")
    parser.add_argument("--battery-drain-per-min", type=float, default=1.0, help="Simulated battery drain %/min")
    return parser


def run_video(
    args: argparse.Namespace,
    vlm_override: Any = None,
    frames_root: str | Path = "data/frames",
    cache_dir: str | Path = "data/vlm_cache",
) -> RunSummary:
    """Sample video, describe frames via VLM, map to Observations, and run pipeline."""
    load_env_file(".env")
    t0 = time.perf_counter()

    zones_cfg = load_zones_config(args.zones)
    override_path = None if str(args.rules).replace("\\", "/") == "config/rules.yaml" else args.rules
    rules_cfg = load_rules("config/rules.yaml", override_path)
    vocab = load_video_vocab()

    t_extract0 = time.perf_counter()
    sampled = sample_frames(
        args.video,
        fps=args.fps,
        max_frames=args.max_frames,
        long_side=768,
        jpeg_quality=80,
    )
    saved_paths = save_keyframes(sampled, Path(frames_root) / args.session_id)
    t_extract_s = time.perf_counter() - t_extract0
    print(f"[TIMING] frame_extraction: {t_extract_s:.4f}s (frames={len(sampled)})")

    # Simulated clock and telemetry for prototype video replay
    start_dt = parse_ts(args.video_start)
    timestamps = [format_ts(start_dt + timedelta(seconds=f.t_seconds)) for f in sampled]
    tel_stream = generate_telemetry(
        timestamps,
        battery_start=args.battery_start,
        battery_drain_per_min=args.battery_drain_per_min,
    )

    if vlm_override is not None:
        vlm = vlm_override
    else:
        backend_arg = getattr(args, "backend", None)
        if backend_arg is None and args.replay and Path(cache_dir).name == "vlm_cache":
            backend_arg = "openrouter"
        chosen_backend = clean_env_value(backend_arg or os.environ.get("VLM_BACKEND", "florence")).lower() or "florence"
        if chosen_backend == "florence":
            eff_cache = "data/florence_cache" if str(cache_dir) == "data/vlm_cache" else cache_dir
            vlm = create_vlm_client(
                cache_dir=eff_cache,
                backend="florence",
                replay=args.replay,
                zones_config=zones_cfg,
            )
        else:
            api_key = clean_env_value(os.environ.get("OPENROUTER_API_KEY", ""))
            model = clean_env_value(
                args.model or os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
            )
            fallback = clean_env_value(
                os.environ.get("OPENROUTER_FALLBACK_MODEL", "nvidia/nemotron-nano-12b-v2-vl:free")
            )
            vlm = OpenRouterVlm(
                api_key=api_key,
                model=model,
                fallback_model=fallback,
                cache_dir=cache_dir,
                replay=args.replay,
            )

    memory = SceneMemory(max_items=3)
    observations: list[Observation] = []
    lighting_votes: list[str] = []

    for frame, ts in zip(sampled, timestamps):
        user_text = build_user_text(zones_cfg, memory.lines(), frame.t_seconds)
        t_vlm0 = time.perf_counter()
        res = vlm.describe(frame.jpeg_bytes, SYSTEM_PROMPT, user_text)
        t_vlm_s = time.perf_counter() - t_vlm0
        print(
            f"[TIMING] vlm_call frame={frame.frame_id}: {t_vlm_s:.4f}s "
            f"(from_cache={res.from_cache}, error={res.error})"
        )
        memory.add(frame.t_seconds, res.frame_state)

        if res.frame_state is not None:
            lighting_votes.append(res.frame_state.lighting)

        obs = map_frame(
            res.frame_state,
            session_id=args.session_id,
            frame_id=frame.frame_id,
            timestamp=ts,
            image_path=saved_paths.get(frame.frame_id),
            telemetry=None,
            zones_config=zones_cfg,
            vocab=vocab,
        )
        if res.error and res.error not in obs.warnings:
            obs.warnings.append(res.error)
        obs = attach_telemetry(obs, tel_stream)
        observations.append(obs)

    conn = connect(args.db)
    try:
        init_schema(conn)
        pipe_res = process_observations(conn, args.session_id, observations, rules_cfg, zones_cfg)
    finally:
        conn.close()

    elapsed = time.perf_counter() - t0
    vlm_stats = vlm.stats()
    calls = int(vlm_stats.get("calls", 0))
    cache_hits = int(vlm_stats.get("cache_hits", 0))
    failures = int(vlm_stats.get("failures", 0))
    total_lat = float(vlm_stats.get("total_latency_s", 0.0))
    avg_lat = (total_lat / calls) if calls > 0 else 0.0

    high_fail = len(sampled) > 0 and (failures / len(sampled)) > 0.30
    night_warn: Optional[str] = None
    if lighting_votes:
        majority_light = Counter(lighting_votes).most_common(1)[0][0]
        if majority_light == "night" and 5 <= start_dt.hour < 22:
            night_warn = (
                "WARNING: scene looks like night but --video-start is daytime (simulated clock). "
                "Use e.g. --video-start 2026-12-10T02:00:00."
            )

    summary = RunSummary(
        session_id=args.session_id,
        frames_processed=pipe_res.stats["frame_count"],
        vlm_calls=calls,
        cache_hits=cache_hits,
        failures=failures,
        average_latency_s=round(avg_lat, 3),
        objects_logged=pipe_res.stats["detection_count"],
        entities=len(pipe_res.entities),
        alerts_by_severity=pipe_res.stats["alert_counts"],
        seconds_elapsed=round(elapsed, 2),
        model_used=getattr(vlm, "model", "stub"),
        dropped_fields=sorted(getattr(vlm, "dropped_fields", set())),
        high_failure_warning=high_fail,
        night_mismatch_warning=night_warn,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_video(args)

    print(f"Session ID:       {summary.session_id}")
    print(f"Frames processed: {summary.frames_processed}")
    print(f"VLM calls:        {summary.vlm_calls}")
    print(f"Cache hits:       {summary.cache_hits}")
    print(f"Failures:         {summary.failures}")
    print(f"Avg latency:      {summary.average_latency_s:.2f}s")
    print(f"Objects logged:   {summary.objects_logged}")
    print(f"Entities:         {summary.entities}")
    print(f"Alerts by sev:    {summary.alerts_by_severity}")
    print(f"Seconds elapsed:  {summary.seconds_elapsed:.2f}s")
    print(f"Model used:       {summary.model_used}")
    print(f"Dropped fields:   {summary.dropped_fields}")
    if summary.high_failure_warning:
        print("WARNING: >30% of frames had VLM errors.")
    if summary.night_mismatch_warning:
        print(summary.night_mismatch_warning)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
