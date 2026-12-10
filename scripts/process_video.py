"""CLI script to process a video file into DroneGuard observations and alerts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import process_observations
from droneguard.video.perception import process_video


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Process a video into DroneGuard SQLite index.")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--db", default="data/demo.db", help="Path to SQLite DB")
    parser.add_argument("--session-id", default="video_session", help="Session ID")
    parser.add_argument("--video-start", default="2026-12-10T12:00:00", help="ISO start time")
    parser.add_argument("--zones", default="config/zones.yaml", help="Path to zones.yaml")
    parser.add_argument("--rules", default="config/rules.yaml", help="Path to rules.yaml")
    parser.add_argument("--fps", type=float, default=1.0, help="Sampling FPS")
    parser.add_argument("--imgsz", type=int, default=960, help="YOLO inference size")
    parser.add_argument("--tile", type=int, default=1, help="NxN tiling grid (1=off)")
    parser.add_argument("--tile-every", type=int, default=3, help="Run tiling every Kth frame")
    parser.add_argument("--save-debug-frames", type=int, default=0, help="Save N evenly spaced debug frames")
    parser.add_argument("--max-vlm-calls", type=int, default=30, help="Hard cap on VLM calls")
    parser.add_argument("--no-vlm", action="store_true", help="Disable VLM enrichment")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    zones_cfg = load_zones_config(args.zones)
    rules_cfg = load_rules_config(args.rules)

    observations, vlm_stats = process_video(
        video_path=args.video,
        session_id=args.session_id,
        video_start=args.video_start,
        fps=args.fps,
        max_vlm_calls=args.max_vlm_calls,
        enable_vlm=not args.no_vlm,
        zones_cfg=zones_cfg,
        rules_cfg=rules_cfg,
        imgsz=args.imgsz,
        tile=args.tile,
        tile_every=args.tile_every,
        save_debug_frames=args.save_debug_frames,
    )

    conn = connect(args.db)
    try:
        init_schema(conn)
        result = process_observations(conn, args.session_id, observations, rules_cfg, zones_cfg)
    finally:
        conn.close()

    elapsed = time.perf_counter() - t0
    entries = sum(e.entry_count for e in result.entities)
    stats_out = Path("data/vlm_run_stats.json")
    stats_out.parent.mkdir(parents=True, exist_ok=True)
    stats_out.write_text(json.dumps(vlm_stats, indent=2), encoding="utf-8")

    alerts_by_rule: dict[str, int] = {}
    for al in result.alerts:
        alerts_by_rule[al.rule_id] = alerts_by_rule.get(al.rule_id, 0) + 1

    run_report = {
        "session_id": args.session_id,
        "frames_processed": result.stats["frame_count"],
        "raw_detections_by_label": vlm_stats.get("raw_detections_by_label", {}),
        "detections_after_filters": result.stats["detection_count"],
        "ignored_detections": vlm_stats.get("ignored_detections", 0),
        "tracks_raw": vlm_stats.get("raw_tracks", 0),
        "tracks_merged": vlm_stats.get("merged_tracks", 0),
        "track_merges": vlm_stats.get("merges", 0),
        "entities": len(result.entities),
        "presences": len(result.events),
        "alerts_by_rule": alerts_by_rule,
        "suppressed_alerts_count": len(result.suppressed_alerts),
        "suppressed_alerts": result.suppressed_alerts,
        "persons_without_tiling": vlm_stats.get("persons_without_tiling", 0),
        "persons_with_tiling": vlm_stats.get("persons_with_tiling", 0),
        "vlm": {
            "attempted": vlm_stats.get("attempted", 0),
            "succeeded": vlm_stats.get("succeeded", 0),
            "failed_by_error": vlm_stats.get("failed_by_error", {}),
            "cache_hits": vlm_stats.get("cache_hits", 0),
            "average_latency_s": round(float(vlm_stats.get("average_latency_s", 0.0)), 3),
            "circuit_breaker_tripped": vlm_stats.get("circuit_breaker_tripped", False),
        },
        "frames_without_vlm": vlm_stats.get("frames_without_vlm", 0),
        "wall_clock_seconds": round(elapsed, 2),
    }
    Path("data/run_report.json").write_text(json.dumps(run_report, indent=2), encoding="utf-8")

    print(f"Frames processed: {result.stats['frame_count']}")
    print(f"Detections:       {result.stats['detection_count']}")
    print(f"Ignored:          {vlm_stats.get('ignored_detections', 0)}")
    print(f"Filtered (conf/area/blk): {vlm_stats.get('filtered_low_conf', 0)}/{vlm_stats.get('filtered_small_box', 0)}/{vlm_stats.get('filtered_blocklist', 0)}")
    print(f"Tracks (raw->merged):     {vlm_stats.get('raw_tracks', 0)}->{vlm_stats.get('merged_tracks', 0)} (merges={vlm_stats.get('merges', 0)})")
    print(f"Persons (no-tile/tile):   {vlm_stats.get('persons_without_tiling', 0)}/{vlm_stats.get('persons_with_tiling', 0)}")
    print(f"Entries:          {entries}")
    print(f"Alerts:           {result.stats['total_alerts']}")
    print(f"Suppressed:       {len(result.suppressed_alerts)}")
    if result.suppressed_alerts:
        reasons = sorted({s["reason"] for s in result.suppressed_alerts})
        print(f"Suppressed reason:{', '.join(reasons)}")
    print(f"Seconds elapsed:  {elapsed:.2f}s")
    print("\n=== VLM RUN STATS ===")
    print(f"Attempted:        {vlm_stats['attempted']}")
    print(f"Succeeded:        {vlm_stats['succeeded']}")
    print(f"Cache hits:       {vlm_stats['cache_hits']}")
    print(f"Frames w/o VLM:   {vlm_stats.get('frames_without_vlm', 0)}")
    print(f"Failed by error:  {vlm_stats['failed_by_error']}")
    print(f"Avg latency:      {vlm_stats['average_latency_s']:.2f}s")
    if vlm_stats.get("circuit_breaker_tripped"):
        print("Circuit breaker:  TRIPPED (3 consecutive 429 rate_limited failures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
