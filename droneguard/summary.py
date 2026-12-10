"""Deterministic one-sentence session summary generator with optional LLM rewrite."""

from __future__ import annotations

import sqlite3
from typing import Any

from droneguard import queries
from droneguard.agent import optional_llm_rephrase
from droneguard.timeutil import seconds_between


def summarize_session(
    stats: dict[str, Any],
    events: list[dict[str, Any]] | None = None,
    alerts: list[dict[str, Any]] | None = None,
) -> str:
    """Return a concise one-sentence deterministic summary of a monitored session."""
    frame_count = int(stats.get("frame_count", 0))
    if frame_count == 0:
        return "No frames recorded in this session."

    det_count = int(stats.get("detection_count", 0))
    ev_count = int(stats.get("event_count", 0))
    total_alerts = int(stats.get("total_alerts", 0))
    counts = stats.get("alert_counts", {})
    crit = int(counts.get("critical", 0))
    high = int(counts.get("high", 0))
    med = int(counts.get("medium", 0))
    low = int(counts.get("low", 0))

    return (
        f"Monitored {frame_count} frames with {det_count} detections across "
        f"{ev_count} presences, raising {total_alerts} alerts "
        f"({crit} critical, {high} high, {med} medium, {low} low)."
    )


def video_summary(conn: sqlite3.Connection, session_id: str) -> str:
    """Generate a single-sentence summary for a session using queries.py and optional LLM."""
    stats = queries.session_stats(conn, session_id)
    frame_count = int(stats.get("frame_count", 0))
    if frame_count == 0:
        return "No frames were logged in this session."

    frames = queries.frames_between(
        conn, session_id, "2000-01-01T00:00:00", "2100-01-01T00:00:00"
    )
    span_minutes = 0
    if len(frames) >= 2:
        span_minutes = max(1, round(seconds_between(frames[0]["ts"], frames[-1]["ts"]) / 60.0))

    inventory = queries.object_inventory(conn, session_id)
    total_alerts = int(stats.get("total_alerts", 0))
    ac = stats.get("alert_counts", {})
    sev_parts = [
        f"{ac[s]} {s}"
        for s in ("critical", "high", "medium", "low")
        if int(ac.get(s, 0)) > 0
    ]
    sev_text = ", ".join(sev_parts) if sev_parts else "none"

    obj_count = len(inventory)
    base = (
        f"Over {span_minutes} minute{'s' if span_minutes != 1 else ''} the drone logged "
        f"{frame_count} frames with {obj_count} distinct object type{'s' if obj_count != 1 else ''}, "
        f"triggering {total_alerts} alert{'s' if total_alerts != 1 else ''} ({sev_text})."
    )
    return optional_llm_rephrase(base, "Summarize this drone monitoring session in one sentence.")
