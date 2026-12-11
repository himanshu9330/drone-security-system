"""Simulated drone telemetry generator for offline video processing.

NOTE: All telemetry produced by this module is SIMULATED for prototype testing.
"""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import random
from typing import Optional

from droneguard.schema import DroneStatus, Observation, Telemetry
from droneguard.timeutil import format_ts, parse_ts, seconds_between


def generate_telemetry(
    timestamps: list[str],
    seed: int = 7,
    altitude_m: float = 30.0,
    battery_start: float = 95.0,
    battery_drain_per_min: float = 1.0,
    location: str = "monitoring_position",
    status: DroneStatus = "monitoring",
) -> list[Telemetry]:
    """Generate deterministic SIMULATED telemetry for a hovering drone at given timestamps."""
    if not timestamps:
        return []

    rng = random.Random(seed)
    lat = round(20.2961 + rng.uniform(-0.0005, 0.0005), 6)
    lon = round(85.8245 + rng.uniform(-0.0005, 0.0005), 6)
    heading = round(rng.uniform(0.0, 359.9), 1)
    t0 = timestamps[0]

    stream: list[Telemetry] = []
    for ts in timestamps:
        elapsed_min = max(0.0, seconds_between(t0, ts) / 60.0)
        bat = max(0.0, min(100.0, round(battery_start - battery_drain_per_min * elapsed_min, 2)))
        stream.append(
            Telemetry(
                timestamp=format_ts(ts),
                lat=lat,
                lon=lon,
                altitude_m=altitude_m,
                battery_pct=bat,
                location=location,
                status=status,
                heading_deg=heading,
            )
        )
    return stream


def attach_telemetry(obs: Observation, stream: list[Telemetry]) -> Observation:
    """Attach the nearest simulated Telemetry entry to an Observation."""
    tel = nearest_telemetry(stream, obs.timestamp)
    return obs.model_copy(update={"telemetry": tel})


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
