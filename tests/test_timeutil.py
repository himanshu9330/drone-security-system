"""Tests for Phase 1 timestamp parsing, formatting, and night-window logic."""

from __future__ import annotations

import pytest

from droneguard.timeutil import fmt_hhmm, is_night, parse_ts, seconds_between


@pytest.mark.parametrize(
    ("ts", "expected"),
    [
        ("2026-12-10T23:30:00", True),
        ("2026-12-11T00:00:00", True),
        ("2026-12-11T04:59:00", True),
        ("2026-12-11T05:00:00", False),
        ("2026-12-11T12:00:00", False),
    ],
)
def test_is_night_wrap_around(ts: str, expected: bool) -> None:
    assert is_night(ts, "22:00", "05:00") is expected


def test_is_night_non_wrap_window() -> None:
    assert is_night("2026-12-10T01:30:00", "01:00", "04:00") is True
    assert is_night("2026-12-10T04:00:00", "01:00", "04:00") is False
    assert is_night("2026-12-10T23:30:00", "01:00", "04:00") is False


def test_parse_fmt_and_seconds_between() -> None:
    dt = parse_ts("2026-12-10T23:30:00")
    assert fmt_hhmm(dt) == "23:30"
    assert seconds_between("2026-12-10T23:30:00", "2026-12-10T23:31:15") == 75.0

    with pytest.raises(ValueError):
        parse_ts("2026-12-10T23:30:00+05:30")
