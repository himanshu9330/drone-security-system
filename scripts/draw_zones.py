"""CLI script to draw configured zone polygons onto frame 1 of a video."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard.config import load_zones_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw zones.yaml polygons on video frame 1.")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--zones", default="config/zones.yaml", help="Path to zones.yaml")
    parser.add_argument("--out", default="data/zone_preview.png", help="Output PNG path")
    args = parser.parse_args(argv)

    import cv2
    import numpy as np

    cap = cv2.VideoCapture(args.video)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        print(f"Error: could not read frame 1 from {args.video}", file=sys.stderr)
        return 1

    zones_cfg = load_zones_config(args.zones)
    h, w = frame.shape[:2]

    for zone in zones_cfg.zones:
        if not zone.polygon:
            print(f"Skipping zone {zone.name!r} (no polygon defined)")
            continue
        pts = np.array([[int(x * w), int(y * h)] for x, y in zone.polygon], dtype=np.int32)
        color = (0, 0, 255) if zone.restricted else (0, 220, 120)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
        cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
        cv2.putText(
            frame,
            zone.name,
            (cx - 40, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), frame)
    print(f"Saved zone preview to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
