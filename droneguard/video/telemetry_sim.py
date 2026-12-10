"""Simulated drone telemetry generator for offline video processing.

NOTE: All telemetry produced by this module is SIMULATED for prototype testing.
"""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import random
from typing import Optional

from droneguard.schema import Telemetry
from droneguard.timeutil import format_ts, parse_ts, seconds_between


def generate_telemetry_stream(
    start_ts: str,
    duration_s: float,
    step_s: float = 1.0,
    seed: int = 42,
    location: str = "main_gate",
    output_path: Optional[str | Path] = None,
) -> list[Telemetry]:
    """Generate a deterministic simulated telemetry stream for a video clip.

    NOTE: This telemetry is simulated (not from a real flight controller).
    """
    rng = random.Random(seed)
    start_dt = parse_ts(start_ts)
    steps = max(1, int(duration_s / max(step_s, 0.1)) + 1)

    base_lat = 20.2961
    base_lon = 85.8245
    battery = 92.0
    stream: list[Telemetry] = []

    for i in range(steps):
        ts = format_ts(start_dt + timedelta(seconds=i * step_s))
        alt = round(30.0 + rng.uniform(-0.5, 0.5), 2)
        bat = round(max(5.0, battery - i * 0.08), 2)
        heading = round((90.0 + rng.uniform(-2.0, 2.0)) % 360.0, 1)
        stream.append(
            Telemetry(
                timestamp=ts,
                lat=round(base_lat + rng.uniform(-0.00005, 0.00005), 6),
                lon=round(base_lon + rng.uniform(-0.00005, 0.00005), 6),
                altitude_m=alt,
                battery_pct=bat,
                location=location,
                status="monitoring",
                heading_deg=heading,
            )
        )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps([t.model_dump() for t in stream], indent=2),
            encoding="utf-8",
        )

    return stream


def nearest_telemetry(stream: list[Telemetry], ts: str) -> Optional[Telemetry]:
    """Return the Telemetry item in stream closest in time to ts."""
    if not stream:
        return None
    return min(stream, key=lambda t: abs(seconds_between(t.timestamp, ts)))
