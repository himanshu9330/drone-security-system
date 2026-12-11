"""Read-only SQL retrieval tools for the grounded DroneGuard Q&A agent."""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Optional

from droneguard import queries


_ROW_CAP = 25


def _fmt_time(ts: Optional[str]) -> str:
    if not ts:
        return "00:00:00"
    s = str(ts)
    part = s.split("T", 1)[1] if "T" in s else s
    return part.split(".", 1)[0][:8]


def _normalize_row(
    *, frame_id: str, ts: Optional[str], label: Optional[str] = None,
    activity: Optional[str] = None, zone: Optional[str] = None,
    description: Optional[str] = None, confidence: Optional[float] = None,
) -> dict[str, Any]:
    return {
        "frame_id": str(frame_id), "time": _fmt_time(ts),
        "label": str(label or ""), "activity": str(activity or ""),
        "zone": str(zone or "unknown"), "description": str(description or ""),
        "confidence": round(float(confidence), 3) if confidence is not None else 1.0,
    }


def _dedupe_evidence(rows: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for r in rows:
        fid = str(r.get("frame_id") or "")
        if fid and fid not in seen:
            seen.add(fid)
            out.append(fid)
    return out


def _apply_ordinal(rows: list[dict[str, Any]], ordinal: Optional[str]) -> list[dict[str, Any]]:
    if not rows or not ordinal:
        return rows
    if ordinal == "first":
        return [rows[0]]
    if ordinal == "second" and len(rows) >= 2:
        return [rows[1]]
    if ordinal == "last":
        return [rows[-1]]
    return rows


def get_summary(conn: sqlite3.Connection, session_id: str) -> dict[str, Any]:
    """Return chronological event/frame summary rows capped at 25."""
    events = queries.session_events(conn, session_id)
    rows: list[dict[str, Any]] = []
    for ev in events[:_ROW_CAP]:
        fids = json.loads(ev.get("frame_ids_json") or "[]")
        fid = str(fids[0]) if fids else ""
        rows.append(
            _normalize_row(
                frame_id=fid,
                ts=ev.get("start_ts"),
                label=ev.get("label"),
                activity="presence",
                zone=ev.get("zone"),
                description=f"{ev.get('summary')} (dwell {int(float(ev.get('dwell_s') or 0))}s)",
                confidence=1.0,
            )
        )
    for al in queries.alerts(conn, session_id):
        if al.get("rule_id") in {"fire_smoke_hazard", "vehicle_tampering"}:
            fids = json.loads(al.get("frame_ids_json") or "[]")
            fid = str(fids[0]) if fids else ""
            rows.append(
                _normalize_row(
                    frame_id=fid,
                    ts=al.get("ts"),
                    label=al.get("severity"),
                    activity=al.get("rule_id"),
                    zone=al.get("zone"),
                    description=f"ALERT [{str(al.get('severity') or '').upper()}]: {al.get('message')}",
                    confidence=1.0,
                )
            )
    if not rows:
        frames = queries.frames_between(conn, session_id, "2000-01-01T00:00:00", "2037-12-31T23:59:59")
        rows = [
            _normalize_row(frame_id=str(f["frame_id"]), ts=f.get("ts"), zone=f.get("location"), description=f.get("description"))
            for f in frames[:_ROW_CAP]
        ]
    return {"rows": rows[:_ROW_CAP], "evidence": _dedupe_evidence(rows)}


def count_objects(
    conn: sqlite3.Connection,
    session_id: str,
    label: Optional[str] = None,
) -> dict[str, Any]:
    """Return detection rows matching label (or all detections) capped at 25."""
    dets = queries.session_detections(conn, session_id)
    if label:
        dets = [d for d in dets if str(d.get("label") or "").lower() == label.lower()]
    rows = [
        _normalize_row(
            frame_id=str(d["frame_id"]), ts=d.get("ts"), label=d.get("label"),
            activity=d.get("activity"), zone=d.get("zone"),
            description=d.get("description") or d.get("make_model") or d.get("color") or d.get("label"),
            confidence=d.get("confidence"),
        )
        for d in dets
    ]
    return {"rows": rows[:_ROW_CAP], "evidence": _dedupe_evidence(rows)}


def search_objects(
    conn: sqlite3.Connection,
    session_id: str,
    label: Optional[str] = None,
    zone: Optional[str] = None,
    ordinal: Optional[str] = None,
    keyword: Optional[str] = None,
) -> dict[str, Any]:
    """Search detections/frames by optional label, zone, keyword, and ordinal."""
    if keyword and not label:
        matched = queries.search_text(conn, session_id, keyword)
        if not matched and keyword.lower() == "bag":
            matched = queries.search_text(conn, session_id, "backpack")
        if not matched:
            dets = queries.session_detections(conn, session_id)
            kw_l = keyword.lower()
            kw_alts = (kw_l, "backpack") if kw_l == "bag" else (kw_l,)
            matched_dets = [
                d for d in dets
                if any(k in str(d.get("description") or "").lower() for k in kw_alts)
            ]
            if matched_dets:
                rows = [
                    _normalize_row(
                        frame_id=str(d["frame_id"]), ts=d.get("ts"), label=d.get("label"),
                        activity=d.get("activity"), zone=d.get("zone"),
                        description=d.get("description") or d.get("label"),
                        confidence=d.get("confidence"),
                    )
                    for d in matched_dets
                ]
                rows = _apply_ordinal(rows, ordinal)[:_ROW_CAP]
                return {"rows": rows, "evidence": _dedupe_evidence(rows)}
        rows = [
            _normalize_row(frame_id=str(f["frame_id"]), ts=f.get("ts"), zone=f.get("location"), description=f.get("description"))
            for f in matched
        ]
        rows = _apply_ordinal(rows, ordinal)[:_ROW_CAP]
        return {"rows": rows, "evidence": _dedupe_evidence(rows)}
    dets = queries.session_detections(conn, session_id)
    if label:
        dets = [d for d in dets if str(d.get("label") or "").lower() == label.lower()]
    if zone:
        dets = [d for d in dets if str(d.get("zone") or "").lower() == zone.lower()]
    rows = [
        _normalize_row(
            frame_id=str(d["frame_id"]), ts=d.get("ts"), label=d.get("label"),
            activity=d.get("activity"), zone=d.get("zone"),
            description=d.get("description") or d.get("make_model") or d.get("color") or d.get("label"),
            confidence=d.get("confidence"),
        )
        for d in dets
    ]
    rows = _apply_ordinal(rows, ordinal)[:_ROW_CAP]
    return {"rows": rows, "evidence": _dedupe_evidence(rows)}


def events_in_range(
    conn: sqlite3.Connection,
    session_id: str,
    start_hhmm: Optional[str] = None,
    end_hhmm: Optional[str] = None,
    night: bool = False,
    morning: bool = False,
    ordinal: Optional[str] = None,
) -> dict[str, Any]:
    """Return frames in a time window, night/morning filter, or ordinal position."""
    all_frames = queries.frames_between(conn, session_id, "2000-01-01T00:00:00", "2037-12-31T23:59:59")
    if start_hhmm and end_hhmm and all_frames:
        dp = str(all_frames[0]["ts"])[:10]
        s_hms = f"{start_hhmm}:00" if len(start_hhmm.split(":")) == 2 else start_hhmm
        e_hms = f"{end_hhmm}:00" if len(end_hhmm.split(":")) == 2 else end_hhmm
        s_hms = ":".join(f"{int(p):02d}" for p in s_hms.split(":"))
        e_hms = ":".join(f"{int(p):02d}" for p in e_hms.split(":"))
        frames = queries.frames_between(conn, session_id, f"{dp}T{s_hms}", f"{dp}T{e_hms}")
    else:
        frames = all_frames
        if night:
            frames = [f for f in frames if int(_fmt_time(f.get("ts"))[:2]) >= 22 or int(_fmt_time(f.get("ts"))[:2]) < 5]
        elif morning:
            frames = [f for f in frames if 5 <= int(_fmt_time(f.get("ts"))[:2]) < 12]

    rows = [
        _normalize_row(frame_id=str(f["frame_id"]), ts=f.get("ts"), zone=f.get("location"), description=f.get("description"))
        for f in frames
    ]
    rows = _apply_ordinal(rows, ordinal)[:_ROW_CAP]
    return {"rows": rows, "evidence": _dedupe_evidence(rows)}


_SEV_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


def get_alerts(
    conn: sqlite3.Connection,
    session_id: str,
    severity: Optional[str] = None,
    hazard_only: bool = False,
    night: bool = False,
) -> dict[str, Any]:
    """Return alert rows filtered by optional severity, fire/smoke hazard, or night hours."""
    raw = queries.alerts(conn, session_id, severity=severity)
    if hazard_only:
        raw = [a for a in raw if a.get("rule_id") == "fire_smoke_hazard"]
    if night:
        raw = [a for a in raw if int(_fmt_time(a.get("ts"))[:2]) >= 22 or int(_fmt_time(a.get("ts"))[:2]) < 5]
    raw = sorted(
        raw,
        key=lambda a: (_SEV_ORDER.get(str(a.get("severity") or "").lower(), 9), str(a.get("ts") or "")),
    )
    rows: list[dict[str, Any]] = []
    evidence: list[str] = []
    for a in raw[:_ROW_CAP]:
        fids = json.loads(a.get("frame_ids_json") or "[]")
        fid = str(fids[0]) if fids else ""
        for f in fids:
            if str(f) not in evidence:
                evidence.append(str(f))
        rows.append(
            _normalize_row(
                frame_id=fid,
                ts=a.get("ts"),
                label=a.get("severity"),
                activity=a.get("rule_id"),
                zone=a.get("zone"),
                description=a.get("message"),
                confidence=1.0,
            )
        )
    return {"rows": rows, "evidence": evidence}


def get_zone_activity(
    conn: sqlite3.Connection,
    session_id: str,
    zone: Optional[str] = None,
) -> dict[str, Any]:
    """Return detections in a zone (or all zones if zone is None)."""
    return search_objects(conn, session_id, zone=zone)


def get_frame_detail(
    conn: sqlite3.Connection,
    session_id: str,
    label: Optional[str] = None,
    ordinal: Optional[str] = None,
) -> dict[str, Any]:
    """Return detailed frame/detection rows for object_detail queries."""
    if label:
        return search_objects(conn, session_id, label=label, ordinal=ordinal)
    return events_in_range(conn, session_id, ordinal=ordinal)


def session_suggestions(conn: sqlite3.Connection, session_id: str) -> list[str]:
    """Generate 3 suggested questions grounded in real labels and alerts of the session."""
    suggestions: list[str] = []
    inv = queries.object_inventory(conn, session_id)
    for item in inv:
        lbl = str(item.get("label") or "").strip()
        if lbl:
            suggestions.append(f"How many {lbl} sightings were there?")
        if len(suggestions) >= 2:
            break
    if queries.alerts(conn, session_id):
        suggestions.append("Any alerts?")
    defaults = ["What happened in the video?", "What objects were in the video?", "Any alerts?"]
    for d in defaults:
        if d not in suggestions and len(suggestions) < 3:
            suggestions.append(d)
    return suggestions[:3]
