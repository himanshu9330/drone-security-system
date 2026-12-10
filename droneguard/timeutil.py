"""Timestamp parsing, formatting, and night-window helpers.

All timestamps are timezone-naive ISO-8601 strings in property local time.
"""

from __future__ import annotations

from datetime import datetime, time


ISO_FORMAT = "%Y-%m-%dT%H:%M:%S"


def parse_ts(ts: str | datetime) -> datetime:
    """Parse a timezone-naive ISO timestamp string into a naive datetime."""
    if isinstance(ts, datetime):
        if ts.tzinfo is not None:
            raise ValueError(f"Expected timezone-naive datetime, got {ts.isoformat()}")
        return ts

    dt = datetime.fromisoformat(ts.strip())
    if dt.tzinfo is not None:
        raise ValueError(f"Expected timezone-naive ISO timestamp, got {ts!r}")
    return dt


def format_ts(ts: str | datetime) -> str:
    """Format a datetime or ISO string into canonical YYYY-MM-DDTHH:MM:SS."""
    return parse_ts(ts).strftime(ISO_FORMAT)


def fmt_hhmm(ts: str | datetime) -> str:
    """Format a datetime or ISO string as HH:MM."""
    return parse_ts(ts).strftime("%H:%M")


def _parse_hhmm(hhmm: str) -> time:
    parts = hhmm.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM time string: {hhmm!r}")
    return time(hour=int(parts[0]), minute=int(parts[1]))


def is_night(ts: str | datetime, start: str, end: str) -> bool:
    """Return True if timestamp falls within [start, end).

    Handles windows that wrap midnight (e.g. 22:00 to 05:00) as well as
    same-day windows (e.g. 01:00 to 04:00).
    """
    current = parse_ts(ts).time()
    start_t = _parse_hhmm(start)
    end_t = _parse_hhmm(end)

    if start_t == end_t:
        return False
    if start_t < end_t:
        return start_t <= current < end_t
    return current >= start_t or current < end_t


def seconds_between(start: str | datetime, end: str | datetime) -> float:
    """Compute elapsed seconds from start to end."""
    return (parse_ts(end) - parse_ts(start)).total_seconds()
