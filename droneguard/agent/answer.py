"""Deterministic template answer composer for the grounded DroneGuard Q&A agent."""

from __future__ import annotations

from typing import Any, Optional

from droneguard.agent.router import Route


def _fmt_duration(seconds: float | int) -> str:
    total = max(0, int(round(float(seconds))))
    if total < 60:
        return f"{total} s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes} min {secs} s" if secs else f"{minutes} min"
    hours, rem_mins = divmod(minutes, 60)
    return f"{hours} h {rem_mins} min" if rem_mins else f"{hours} h"


def _plural_label(label: str, n: int) -> str:
    if n == 1:
        return label
    if label == "person":
        return "people"
    if label == "bus":
        return "buses"
    return f"{label}s"


def _append_frames(text: str, evidence: list[str]) -> str:
    if not evidence:
        return text
    return f"{text} Frames: {', '.join(evidence)}"


def format_zero_rows(thing: str, suggestions: list[str]) -> str:
    """Format a plain-English empty-result response with 3 working suggestions."""
    sug_lines = " ".join(f'"{s}"' for s in suggestions[:3])
    return f"I could not find any {thing} in this video. Try asking: {sug_lines}."


def compose_answer(
    route: Route,
    rows: list[dict[str, Any]],
    evidence: list[str],
    suggestions: Optional[list[str]] = None,
) -> str:
    """Build a grounded deterministic answer from retrieved rows and evidence frame IDs."""
    intent = route.intent
    slots = route.slots
    sugs = suggestions or ["What happened in the video?", "What objects were in the video?", "Any alerts?"]

    if not rows:
        labels = slots.get("labels") or []
        if labels:
            thing = labels[0]
        elif slots.get("keyword"):
            thing = str(slots["keyword"])
        elif slots.get("zone"):
            thing = f"activity in {slots['zone']}"
        elif intent == "alerts":
            thing = "matching alerts"
        elif intent == "time_query":
            thing = "activity in that time window"
        else:
            thing = "matching records"
        return format_zero_rows(thing, sugs)

    if intent == "count":
        labels = slots.get("labels") or []
        noun = _plural_label(labels[0], len(rows)) if labels else _plural_label("object", len(rows))
        first, last = rows[0], rows[-1]
        base = (
            f"I found {len(rows)} {noun} in the video. "
            f"First seen at {first['time']} ({first['frame_id']}), "
            f"last seen at {last['time']} ({last['frame_id']})."
        )
        return _append_frames(base, evidence)

    if intent == "summary":
        parts = [f"{r['description']} at {r['time']} ({r['frame_id']})" for r in rows[:6]]
        return _append_frames("Summary: " + "; ".join(parts) + ".", evidence)

    if intent == "alerts":
        parts = [
            f"[{str(r['label']).upper()}] {r['description']} at {r['time']} ({r['frame_id']})"
            for r in rows[:6]
        ]
        return _append_frames(f"Found {len(rows)} alert(s): " + " | ".join(parts) + ".", evidence)

    if intent == "zone":
        zname = slots.get("zone") or rows[0].get("zone") or "the zone"
        parts = [f"{r['label'] or 'object'} ({r['description']}) at {r['time']} ({r['frame_id']})" for r in rows[:6]]
        return _append_frames(f"Activity in {zname}: " + "; ".join(parts) + ".", evidence)

    if intent == "time_query":
        parts = [f"{r['frame_id']} at {r['time']}: {r['description']}" for r in rows[:6]]
        return _append_frames(f"Found {len(rows)} frame(s): " + "; ".join(parts) + ".", evidence)

    if intent in {"object_search", "object_detail"}:
        parts = []
        for r in rows[:6]:
            act = str(r.get("activity") or "").strip()
            desc = str(r.get("description") or "").strip()
            act_suffix = f" ({act})" if act and act not in {"unknown", "other"} and act.lower() not in desc.lower() else ""
            parts.append(f"{r['label'] or 'frame'} in {r['zone']} at {r['time']} ({r['frame_id']}): {desc}{act_suffix}")
        return _append_frames(f"Found {len(rows)} match(es): " + "; ".join(parts) + ".", evidence)

    return _append_frames(f"Found {len(rows)} record(s).", evidence)
