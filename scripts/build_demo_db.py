"""Reproducibly build data/demo.db with text_main, text_emergency, and video_footage1."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import process_observations
from droneguard.schema import Observation, ObservedObject, Telemetry
from droneguard.text_parser import parse_scenario
from scripts.process_video import build_arg_parser as build_video_arg_parser, run_video


def _build_simulated_video_observations() -> list[Observation]:
    """Fallback deterministic video-mode observations when no MP4/YOLO env is present."""
    frames = [
        ("V001", "2026-12-10T12:00:00", "Blue Ford F150 entering main gate.", [
            ObservedObject(label="truck", color="blue", make_model="Ford F150", track_id=1, confidence=0.91, zone="main_gate")
        ], 94.0),
        ("V002", "2026-12-10T12:00:20", "Blue Ford F150 driving up driveway.", [
            ObservedObject(label="truck", color="blue", make_model="Ford F150", track_id=1, confidence=0.90, zone="driveway")
        ], 93.8),
        ("V003", "2026-12-10T12:01:30", "Person walking in back yard restricted zone.", [
            ObservedObject(label="person", color="black", track_id=2, confidence=0.88, zone="back_yard")
        ], 93.5),
    ]
    return [
        Observation(
            observation_id=f"obs_{fid}",
            session_id="video_demo",
            source_type="video",
            frame_id=fid,
            timestamp=ts,
            objects=objs,
            scene_description=desc,
            telemetry=Telemetry(
                timestamp=ts,
                lat=20.2961,
                lon=85.8245,
                altitude_m=30.0,
                battery_pct=bat,
                location=objs[0].zone,
                status="monitoring",
                heading_deg=90.0,
            ),
        )
        for fid, ts, desc, objs, bat in frames
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build data/demo.db reproducibly.")
    parser.add_argument("--db", default="data/demo.db", help="Output SQLite DB path")
    parser.add_argument("--video", default="data/videos/footage1.mp4", help="Video path for video_footage1")
    parser.add_argument("--backend", default="florence", help="VLM backend: florence (default) or openrouter")
    parser.add_argument("--zones", default="config/zones_footage1_florence.yaml", help="Zones YAML for video")
    parser.add_argument("--live", action="store_true", help="Run live inference instead of --replay")
    args = parser.parse_args(argv)

    db_path = Path(args.db)
    if db_path.exists():
        db_path.unlink()

    zones_cfg = load_zones_config()
    rules_cfg = load_rules_config()

    main_scenario = Path("data/scenario_main.json")
    text_source = main_scenario if main_scenario.exists() else Path("data/scenario_emergency.json")
    text_obs = parse_scenario(text_source, zones_cfg)
    for obs in text_obs:
        obs.session_id = "text_main"

    emerg_obs = parse_scenario(Path("data/scenario_emergency.json"), zones_cfg)
    for obs in emerg_obs:
        obs.session_id = "text_emergency"

    conn = connect(db_path)
    try:
        init_schema(conn)
        res_text = process_observations(conn, "text_main", text_obs, rules_cfg, zones_cfg)
        res_emerg = process_observations(conn, "text_emergency", emerg_obs, rules_cfg, zones_cfg)
    finally:
        conn.close()

    video_path = Path(args.video)
    if video_path.exists():
        v_argv = [
            "--video", str(video_path),
            "--db", str(db_path),
            "--session-id", "video_footage1",
            "--video-start", "2026-12-10T02:00:00",
            "--zones", args.zones,
            "--backend", args.backend,
        ]
        if not args.live:
            v_argv.append("--replay")
        v_args = build_video_arg_parser().parse_args(v_argv)
        v_summary = run_video(v_args)
        vid_frames = v_summary.frames_processed
        vid_alerts = sum(v_summary.alerts_by_severity.values())
    else:
        video_obs = _build_simulated_video_observations()
        for obs in video_obs:
            obs.session_id = "video_footage1"
        conn = connect(db_path)
        try:
            res_vid = process_observations(conn, "video_footage1", video_obs, rules_cfg, zones_cfg)
            vid_frames = res_vid.stats["frame_count"]
            vid_alerts = res_vid.stats["total_alerts"]
        finally:
            conn.close()

    frames_dir = Path("data/frames")
    frames_bytes = sum(p.stat().st_size for p in frames_dir.rglob("*") if p.is_file()) if frames_dir.exists() else 0
    frames_mb = frames_bytes / (1024 * 1024)
    print(f"Built {db_path} ({db_path.stat().st_size} bytes)")
    print(f"  text_main  (from {text_source.name}): {res_text.stats['frame_count']} frames, {res_text.stats['total_alerts']} alerts")
    print(f"  text_emergency: {res_emerg.stats['frame_count']} frames, {res_emerg.stats['total_alerts']} alerts")
    print(f"  video_footage1: {vid_frames} frames, {vid_alerts} alerts")
    print(f"  data/frames size: {frames_mb:.2f} MB ({frames_bytes} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
