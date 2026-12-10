"""Tests for Phase 1 zone alias resolution and ray-casting polygon checks."""

from __future__ import annotations

from droneguard.zones import (
    is_restricted,
    load_zones,
    point_in_polygon,
    resolve_zone_alias,
    zone_for_point,
)


def test_resolve_zone_alias() -> None:
    zones = load_zones()
    assert resolve_zone_alias("front gate", zones) == "main_gate"
    assert resolve_zone_alias("back yard", zones) == "back_yard"
    assert resolve_zone_alias("moon", zones) == "unknown"
    assert resolve_zone_alias("", zones) == "unknown"


def test_point_in_polygon_inside_outside_edge() -> None:
    square = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]
    assert point_in_polygon(0.25, 0.25, square) is True
    assert point_in_polygon(0.75, 0.75, square) is False
    # Edge cases: on boundary segment and on corner vertex
    assert point_in_polygon(0.5, 0.25, square) is True
    assert point_in_polygon(0.0, 0.0, square) is True


def test_zone_for_point_and_restricted() -> None:
    zones = load_zones()
    assert zone_for_point(0.2, 0.2, zones) == "main_gate"
    assert zone_for_point(0.3, 0.8, zones) == "back_yard"
    assert zone_for_point(1.5, 1.5, zones) == "unknown"
    assert is_restricted("back_yard", zones) is True
    assert is_restricted("main_gate", zones) is False
