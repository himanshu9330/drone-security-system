"""Smoke test script for OpenRouterVlm on evenly spaced frames of a video."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard.video.vlm import OpenRouterVlm, clean_env_value, load_env_file


TEMP_SYSTEM_PROMPT = (
    "You are the vision module of a security drone. Describe only what is visible. "
    "Return ONLY JSON matching the schema. List every person, vehicle and animal. "
    "Fog, mist, haze, lamp glare and reflections are NOT fire or smoke."
)


def _extract_evenly_spaced_jpegs(video_path: str, n: int) -> list[tuple[int, bytes]]:
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return []
        indices = sorted({int(i * (total - 1) / max(1, n - 1)) for i in range(min(n, total))})
        frames: list[tuple[int, bytes]] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            h, w = bgr.shape[:2]
            if max(w, h) > 768:
                scale = 768 / float(max(w, h))
                bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
            ok_enc, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok_enc:
                frames.append((idx, buf.tobytes()))
        return frames
    finally:
        cap.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test OpenRouterVlm on video frames.")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--n", type=int, default=5, help="Number of evenly spaced frames")
    parser.add_argument("--model", action="append", default=None, help="Model override (repeatable)")
    parser.add_argument(
        "--zones-text",
        default="sidewalk: walkway; road: the street; unknown",
        help="Zones description text",
    )
    args = parser.parse_args(argv)

    load_env_file(".env")
    api_key = clean_env_value(os.environ.get("OPENROUTER_API_KEY", ""))
    primary = clean_env_value(
        os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
    )
    fallback = clean_env_value(
        os.environ.get("OPENROUTER_FALLBACK_MODEL", "nvidia/nemotron-nano-12b-v2-vl:free")
    )

    if args.model:
        models_to_run = [clean_env_value(m) for m in args.model if clean_env_value(m)]
    else:
        models_to_run = [m for m in [primary, fallback] if m]

    frames = _extract_evenly_spaced_jpegs(args.video, args.n)
    user_text = f"Describe this frame. Zones: {args.zones_text}"

    for model_id in models_to_run:
        print(f"\n=== MODEL: {model_id} ===")
        vlm = OpenRouterVlm(api_key=api_key, model=model_id, fallback_model="")
        for idx, jpeg_bytes in frames:
            t0 = time.perf_counter()
            res = vlm.describe(jpeg_bytes, TEMP_SYSTEM_PROMPT, user_text)
            dt = time.perf_counter() - t0
            ok = res.frame_state is not None and res.error is None
            print(f"\n[Frame {idx}] latency={dt:.2f}s valid={'ok' if ok else 'not ok'} cache={res.from_cache}")
            if not ok:
                print(f"  error: {res.error}")
                continue
            fs = res.frame_state
            assert fs is not None
            print(f"  scene: {fs.scene}")
            print(f"  fire_or_smoke: {fs.hazards.fire_or_smoke} (reason={fs.hazards.reason})")
            for obj in fs.objects:
                print(
                    f"  - {obj.label}: desc={obj.description!r}, activity={obj.activity}, "
                    f"zone={obj.zone}, adjacent_to_vehicle={obj.adjacent_to_vehicle}"
                )
        print(f"\nStats ({model_id}): {vlm.stats()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
