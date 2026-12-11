"""Deterministic answer composition from retrieved SQLite rows."""

from __future__ import annotations

import json
from typing import Any

from droneguard.timeutil import fmt_hhmm


def compose_deterministic(
    intent: str,
    results: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> tuple[str, bool]:
    """Build deterministic answer from retrieved rows; return (answer, allow_llm)."""
    sug = (
        'Try asking:\n- "What happened in the video?"\n'
        '- "What objects were in the video?"\n- "Any alerts?"'
    )
    if intent == "unknown":
        return (
            "I can answer questions about objects, entries, events, alerts, and time windows. " + sug,
            False,
        )
    if intent == "object_inventory":
        if not results:
            return f"No objects were detected in this session. {sug}", False
        items = [
            f"{(r['color'] + ' ') if r['color'] else ''}{r['make_model'] or r['label']} "
            f"({r['sightings']} sightings, {fmt_hhmm(r['first_seen'])}-{fmt_hhmm(r['last_seen'])}, "
            f"frames {', '.join(r.get('frame_ids') or []) or 'none'})"
            for r in results
        ]
        return "Observed objects: " + "; ".join(items) + ".", False
    if intent == "what_happened":
        if not results:
            return f"No events were recorded in this session. {sug}", False
        parts = [
            f"{ev['summary']}{' [' + ' -> '.join(ev['activities']) + ']' if ev.get('activities') else ''} "
            f"({fmt_hhmm(ev['start_ts'])}-{fmt_hhmm(ev['end_ts'])}; frames {', '.join(ev.get('frame_ids') or []) or 'none'})"
            for ev in results
        ]
        return "Timeline: " + "; ".join(parts) + ".", False
    if intent == "count_entries":
        if not results:
            return f"0 entries counted by presence for matching objects (appearance matches are not proven identity). {sug}", False
        total = sum(int(r["entry_count"]) for r in results)
        times = ", ".join(fmt_hhmm(ev["ts"]) for ev in evidence) or "none"
        fids = ", ".join(fid for ev in evidence for fid in ev.get("frame_ids", [])) or "none"
        return f"{total} entries counted by presence (at {times}; frames {fids}). Note: appearance matches are not proven identity.", False
    if intent in {"person_count", "vehicle_count"}:
        noun = "person" if intent == "person_count" else "vehicle"
        if not results:
            return f"0 {'people' if noun == 'person' else 'vehicles'} were observed on site. {sug}", False
        fids = ", ".join(sorted({fid for r in results for fid in r.get("frame_ids", [])})) or "none"
        times = ", ".join(sorted({fmt_hhmm(r["first_seen"]) for r in results}))
        extra = ""
        if noun == "vehicle":
            lbls = ", ".join(f"{(r['color'] + ' ') if r['color'] else ''}{r['make_model'] or r['label']}" for r in results)
            extra = f": {lbls}"
        return f"{len(results)} distinct {noun} appearance(s) on site{extra} (at {times}; frames {fids}). Note: appearance matches are not proven identity.", False
    if intent == "object_events":
        if not results:
            return f"No matching events were found. {sug}", False
        parts = [
            f"{ev['summary']} ({fmt_hhmm(ev['start_ts'])}-{fmt_hhmm(ev['end_ts'])}, dwell {int(ev['dwell_s'])}s; frames {', '.join(json.loads(ev.get('frame_ids_json') or '[]')) or 'none'})"
            for ev in results
        ]
        return f"Found {len(results)} event(s): " + "; ".join(parts) + ".", False
    if intent == "hazard_check":
        if not results:
            return "No fire or smoke hazards were detected in this session.", False
        times = ", ".join(sorted({fmt_hhmm(ev["ts"]) for ev in evidence})) or "unknown"
        fids = ", ".join(fid for ev in evidence for fid in ev.get("frame_ids", [])) or "none"
        return f"Yes: {len(results)} fire/smoke alert(s) raised (at {times}; frames {fids}).", False
    if intent == "alerts_summary":
        if not results:
            return f"No matching alerts fired in this session. {sug}", False
        parts = [
            f"[{a['severity']}] {a['message']} ({fmt_hhmm(a['ts'])}; frames {', '.join(json.loads(a.get('frame_ids_json') or '[]')) or 'none'})"
            for a in results
        ]
        return f"Found {len(results)} alert(s): " + " | ".join(parts), False
    if intent in {"time_window", "frame_search"}:
        if not results:
            return f"No matching frames found. {sug}", False
        parts = [f"{r['frame_id']} ({fmt_hhmm(r['ts'])}): {r['description']}" for r in results]
        return f"Matching frames ({len(results)}): " + "; ".join(parts) + ".", True
    return f"No matching information found. {sug}", False
