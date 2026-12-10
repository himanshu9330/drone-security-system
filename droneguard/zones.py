"""Zone loading, alias resolution, and ray-casting point-in-polygon lookup."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from droneguard.config import ZonesConfig, load_zones_config


_EDGE_EPS = 1e-9


def load_zones(path: Optional[Path | str] = None) -> ZonesConfig:
    """Load zones configuration from YAML."""
    return load_zones_config(path)


def resolve_zone_alias(text: Optional[str], zones: Optional[ZonesConfig] = None) -> str:
    """Resolve a zone name or alias to its canonical zone name, or 'unknown'."""
    if text is None or not text.strip():
        return "unknown"

    cfg = zones if zones is not None else load_zones()
    cleaned = " ".join(text.strip().lower().replace("_", " ").split())

    for zone in cfg.zones:
        candidates = [zone.name, zone.display_name, *zone.aliases]
        for cand in candidates:
            normalized = " ".join(cand.strip().lower().replace("_", " ").split())
            if cleaned == normalized:
                return zone.name
    return "unknown"


def _point_on_segment(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> bool:
    """Return True if (px, py) lies on the closed segment [(ax, ay), (bx, by)]."""
    cross = (px - ax) * (by - ay) - (py - ay) * (bx - ax)
    if abs(cross) > _EDGE_EPS:
        return False
    dot = (px - ax) * (bx - ax) + (py - ay) * (by - ay)
    if dot < -_EDGE_EPS:
        return False
    sq_len = (bx - ax) ** 2 + (by - ay) ** 2
    return dot <= sq_len + _EDGE_EPS


def point_in_polygon(x: float, y: float, polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon check (inclusive of polygon edges)."""
    n = len(polygon)
    if n < 3:
        return False

    # Check edges explicitly so boundary points always return True deterministically.
    for i in range(n):
        ax, ay = polygon[i]
        bx, by = polygon[(i + 1) % n]
        if _point_on_segment(x, y, ax, ay, bx, by):
            return True

    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            x_intersect = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_intersect:
                inside = not inside
        j = i
    return inside


def zone_for_point(x: float, y: float, zones: Optional[ZonesConfig] = None) -> str:
    """Return the canonical zone name containing normalized point (x, y), or 'unknown'."""
    cfg = zones if zones is not None else load_zones()
    for zone in cfg.zones:
        if zone.polygon and point_in_polygon(x, y, zone.polygon):
            return zone.name
    return "unknown"


def is_restricted(zone: str, zones: Optional[ZonesConfig] = None) -> bool:
    """Return True if the named zone is marked restricted in zones config."""
    cfg = zones if zones is not None else load_zones()
    return zone in cfg.restricted_zone_names()
