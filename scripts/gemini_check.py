"""Manual verification script: sends 1 Gemini batch request with 3 saved frames and prints parsed output, time, and tokens."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard.config import load_zones_config
from droneguard.video.prompts import BATCH_SYSTEM_PROMPT, build_zones_text
from droneguard.video.vlm import GeminiVlm, clean_env_value, load_env_file
import os


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Gemini Vision on 3 saved frames (1 request).")
    parser.add_argument(
        "--frames",
        nargs=3,
        default=[
            "data/frames/video_footage1/F002.jpg",
            "data/frames/video_footage1/F003.jpg",
            "data/frames/video_footage1/F004.jpg",
        ],
        help="Three JPEG frame paths to send in one batch request",
    )
    parser.add_argument("--zones", default="config/zones_footage1.yaml", help="Zones YAML path")
    parser.add_argument("--no-cache", action="store_true", help="Use a temporary cache dir so a live request runs")
    args = parser.parse_args(argv)

    load_env_file(".env")
    api_key = clean_env_value(os.environ.get("GEMINI_API_KEY", ""))
    model = clean_env_value(os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")) or "gemini-3.5-flash-lite"
    if not api_key:
        print("FAIL: GEMINI_API_KEY is not set in .env.")
        return 1

    zones_cfg = load_zones_config(args.zones)
    zones_text = build_zones_text(zones_cfg)

    batch: list[tuple[str, float, bytes]] = []
    for idx, p_str in enumerate(args.frames, start=1):
        p = Path(p_str)
        if not p.is_file():
            print(f"FAIL: Missing frame file: {p}")
            return 1
        fid = p.stem or f"F{idx:03d}"
        batch.append((fid, float(idx), p.read_bytes()))

    cache_dir = Path("data/vlm_cache_check") if args.no_cache else Path("data/vlm_cache")
    client = GeminiVlm(api_key=api_key, model=model, cache_dir=cache_dir)

    t0 = time.perf_counter()
    results = client.describe_batch(batch, BATCH_SYSTEM_PROMPT, zones_text, batch_size=3)
    elapsed = time.perf_counter() - t0

    print(f"Model:   {client.model}")
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"Stats:   {client.stats()}")
    print(f"Tokens:  {client._last_usage or 'n/a (cache hit or no usageMetadata)'}")
    print()

    ok = True
    for fid, _, _ in batch:
        res = results.get(fid)
        if res is None or res.frame_state is None:
            ok = False
            print(f"[{fid}] ERROR: {res.error if res else 'missing'}")
            continue
        fs = res.frame_state
        print(f"[{fid}] ({fs.lighting}) {fs.scene}")
        for obj in fs.objects:
            print(
                f"   - {obj.label} bbox={obj.bbox} posture={obj.posture} "
                f"carried={obj.carried_items} near_car={obj.adjacent_to_vehicle} "
                f"contact={obj.body_part_contact} zone={obj.zone}"
            )
        if fs.hazards.fire_or_smoke:
            print(f"   ! HAZARD: {fs.hazards.reason}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
