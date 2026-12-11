"""Deterministic intent routing, follow-up memory resolution, and SQL query execution."""

from __future__ import annotations

from difflib import get_close_matches
import json
import re
import sqlite3
from typing import Any, Optional

from droneguard import queries
from droneguard.config import load_rules_config, load_zones_config
from droneguard.timeutil import fmt_hhmm, is_night


_LABELS = ["person", "car", "truck", "bus", "motorcycle", "bicycle", "animal"]
_COLORS = ["blue", "white", "red", "black", "orange", "grey", "gray", "green", "yellow", "silver"]
_SEVERITIES = ["critical", "high", "medium", "low"]

_VOCAB_FOR_TYPOS = [
    "person", "car", "truck", "bus", "motorcycle", "bicycle", "animal",
    "objects", "inventory", "enter", "entered", "entries",
    "events", "alerts", "alert", "between", "night", "search", "frame",
]

_FOLLOWUP_MARKERS = (
    "what about", "how about", "and at", "and in", "those", "them",
    "that one", "which frames", "what frames", "same ",
)


def _normalize_typos(tokens: list[str]) -> list[str]:
    out: list[str] = []
    for tok in tokens:
        if tok in _VOCAB_FOR_TYPOS or len(tok) < 4:
            out.append(tok)
            continue
        match = get_close_matches(tok, _VOCAB_FOR_TYPOS, n=1, cutoff=0.75)
        out.append(match[0] if match else tok)
    return out


def _extract_params(question: str, norm_tokens: list[str]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    q_lower = question.lower()
    for lbl in _LABELS:
        if lbl in norm_tokens:
            params["label"] = lbl
            break
    for col in _COLORS:
        if col in norm_tokens:
            params["color"] = "grey" if col == "gray" else col
            break
    if re.search(r"\bf-?150\b", q_lower):
        params["make_model"] = "Ford F150"
        params.setdefault("label", "truck")
    elif "camry" in q_lower:
        params["make_model"] = "Toyota Camry"
        params.setdefault("label", "car")
    for sev in _SEVERITIES:
        if sev in norm_tokens:
            params["severity"] = sev
            break
    if "night" in norm_tokens:
        params["night_only"] = True

    for z_path in (None, "data/zones_footage1.yaml"):
        try:
            zones_cfg = load_zones_config(z_path) if z_path else load_zones_config()
        except Exception:
            continue
        for z in zones_cfg.zones:
            candidates = [z.name.replace("_", " "), z.display_name, *z.aliases]
            if any(c.lower() in q_lower for c in candidates):
                params["zone"] = z.name
                break
        if "zone" in params:
            break

    times = re.findall(r"\b(\d{1,2}:\d{2}(?::\d{2})?)\b", q_lower)
    if len(times) >= 2:
        params["start_hhmm"], params["end_hhmm"] = times[0], times[1]
    elif len(times) == 1:
        params["at_hhmm"] = times[0]
    return params


def _last_turn_context(history: Optional[list[dict[str, Any]]]) -> tuple[str, dict[str, Any]]:
    if not history:
        return "", {}
    for i in range(len(history) - 1, -1, -1):
        msg = history[i]
        if msg.get("role") == "assistant" and msg.get("intent"):
            params = dict(msg.get("params") or {})
            if not params and i > 0 and history[i - 1].get("role") == "user":
                prev_q = str(history[i - 1].get("content") or "")
                toks = _normalize_typos(re.findall(r"[a-z0-9:_-]+", prev_q.lower()))
                params = _extract_params(prev_q, toks)
            return str(msg["intent"]), params
    return "", {}


def classify_intent_with_memory(
    question: str,
    history: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, dict[str, Any]]:
    """Classify question into a read-only SQL route, resolving follow-up context."""
    q_lower = question.lower().strip()
    raw_tokens = re.findall(r"[a-z0-9:_-]+", q_lower)
    norm_tokens = _normalize_typos(raw_tokens)
    joined = " ".join(norm_tokens)
    params = _extract_params(question, norm_tokens)
    prev_intent, prev_params = _last_turn_context(history)

    if any(p in joined for p in ["fire", "smoke", "hazard"]):
        return "hazard_check", params
    if any(p in joined for p in ["how many vehicles", "vehicles were on site", "vehicle count"]):
        return "vehicle_count", params
    if any(p in joined for p in ["how many people", "how many persons", "people count", "person count"]):
        return "person_count", params
    if any(p in joined for p in ["how many", "count", "entries", "enter", "entered"]):
        if "label" not in params and "label" in prev_params:
            params["label"] = prev_params["label"]
        return "count_entries", params
    if any(p in joined for p in ["alert", "alerts", "warning", "restricted", "critical", "severity"]):
        return "alerts_summary", params
    if "start_hhmm" in params and "end_hhmm" in params:
        return "time_window", params
    if any(p in joined for p in ["what happened", "summary", "summarise", "summarize", "timeline", "story"]):
        return "what_happened", params
    if any(p in joined for p in ["inventory", "what objects", "which objects", "list objects"]):
        return "object_inventory", params
    if any(p in joined for p in ["event", "events", "when was", "when did"]):
        return "object_events", params
    if any(
        p in joined
        for p in ["search", "find", "frame", "frames", "sighting", "sightings", "spotted", "saw"]
    ) or any(k in params for k in ("label", "color", "zone", "make_model")):
        for k in ("label", "color", "zone", "make_model"):
            if k not in params and k in prev_params and any(m in q_lower for m in _FOLLOWUP_MARKERS):
                params[k] = prev_params[k]
        return "frame_search", params

    # Follow-up without explicit keywords (e.g. "what about at night?")
    if prev_intent and (params.get("night_only") or any(m in q_lower for m in _FOLLOWUP_MARKERS)):
        merged = dict(prev_params)
        merged.update(params)
        return prev_intent, merged

    return "unknown", params


def _normalize_hhmmss(t_str: str) -> str:
    parts = t_str.split(":")
    if len(parts) == 2:
        return f"{int(parts[0]):02d}:{int(parts[1]):02d}:00"
    return f"{int(parts[0]):02d}:{int(parts[1]):02d}:{int(parts[2]):02d}"


def _session_date(conn: sqlite3.Connection, session_id: str) -> str:
    frames = queries.frames_between(conn, session_id, "2000-01-01T00:00:00", "2037-12-31T23:59:59")
    return str(frames[0]["ts"])[:10] if frames else "2026-12-10"


def execute_route(
    conn: sqlite3.Connection,
    session_id: str,
    intent: str,
    params: dict[str, Any],
    question: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run only read-only parameterized queries for the classified intent."""
    if intent == "object_inventory":
        inv = queries.object_inventory(conn, session_id)
        fids_map: dict[tuple[str, Optional[str], Optional[str]], list[str]] = {}
        for d in queries.session_detections(conn, session_id):
            k = (d["label"], d.get("color"), d.get("make_model"))
            fids_map.setdefault(k, [])
            if d["frame_id"] not in fids_map[k]:
                fids_map[k].append(d["frame_id"])
        for r in inv:
            r["frame_ids"] = fids_map.get((r["label"], r.get("color"), r.get("make_model")), [])
        return inv, [{"frame_ids": r["frame_ids"], "ts": r["first_seen"]} for r in inv]

    if intent == "what_happened":
        evs = queries.session_events(conn, session_id)
        acts_by_f: dict[str, list[str]] = {}
        for d in queries.session_detections(conn, session_id):
            if d.get("activity") and d["activity"] not in {"unknown", "other"}:
                acts_by_f.setdefault(d["frame_id"], []).append(str(d["activity"]))
        for ev in evs:
            fids = json.loads(ev.get("frame_ids_json") or "[]")
            ev["frame_ids"] = fids
            ev_acts: list[str] = []
            for fid in fids:
                for a in acts_by_f.get(fid, []):
                    if not ev_acts or ev_acts[-1] != a:
                        ev_acts.append(a)
            ev["activities"] = ev_acts
        return evs, [{"frame_ids": ev["frame_ids"], "ts": ev["start_ts"]} for ev in evs]

    if intent == "count_entries":
        ents = [
            e for e in queries.entity_entry_counts(conn, session_id)
            if (params.get("label") is None or e["label"] == params.get("label"))
            and (params.get("color") is None or (e["color"] or "").lower() == params["color"].lower())
            and (params.get("make_model") is None or (e["make_model"] or "").lower() == params["make_model"].lower())
        ]
        evs = queries.events_for_object(
            conn, session_id, label=params.get("label"), color=params.get("color"), make_model=params.get("make_model")
        )
        entries = [ev for ev in evs if ev.get("is_entry") == 1]
        return ents, [{"frame_ids": json.loads(ev.get("frame_ids_json") or "[]"), "ts": ev["start_ts"]} for ev in entries]

    if intent in {"person_count", "vehicle_count"}:
        target_labels = {"person"} if intent == "person_count" else {"car", "truck", "bus", "motorcycle"}
        ents = [e for e in queries.entity_entry_counts(conn, session_id) if e["label"] in target_labels]
        fids_ent: dict[str, list[str]] = {}
        for d in queries.session_detections(conn, session_id):
            if d.get("label") in target_labels and d.get("entity_id"):
                fids_ent.setdefault(d["entity_id"], [])
                if d["frame_id"] not in fids_ent[d["entity_id"]]:
                    fids_ent[d["entity_id"]].append(d["frame_id"])
        for e in ents:
            e["frame_ids"] = fids_ent.get(e["entity_id"], [])
        return ents, [{"frame_ids": e["frame_ids"], "ts": e["first_seen"]} for e in ents]

    if intent == "object_events":
        rows = queries.events_for_object(conn, session_id, label=params.get("label"), color=params.get("color"), make_model=params.get("make_model"), zone=params.get("zone"))
        return rows, [{"frame_ids": json.loads(ev.get("frame_ids_json") or "[]"), "ts": ev["start_ts"]} for ev in rows]

    if intent == "hazard_check":
        haz = [a for a in queries.alerts(conn, session_id) if a["rule_id"] == "fire_smoke_hazard"]
        return haz, [{"frame_ids": json.loads(a.get("frame_ids_json") or "[]"), "ts": a["ts"]} for a in haz]

    if intent == "alerts_summary":
        rows = queries.alerts(conn, session_id, severity=params.get("severity"))
        if params.get("night_only"):
            cfg = load_rules_config()
            rows = [r for r in rows if is_night(r["ts"], cfg.night_hours.start, cfg.night_hours.end)]
        return rows, [{"frame_ids": json.loads(r.get("frame_ids_json") or "[]"), "ts": r["ts"]} for r in rows]

    if intent == "time_window" and "start_hhmm" in params and "end_hhmm" in params:
        dp = _session_date(conn, session_id)
        rows = queries.frames_between(conn, session_id, f"{dp}T{_normalize_hhmmss(params['start_hhmm'])}", f"{dp}T{_normalize_hhmmss(params['end_hhmm'])}")
        return rows, [{"frame_ids": [r["frame_id"]], "ts": r["ts"]} for r in rows]

    if intent == "frame_search":
        if any(k in params for k in ("label", "color", "make_model", "zone")):
            rows = queries.frames_with_object(conn, session_id, label=params.get("label"), color=params.get("color"), make_model=params.get("make_model"), zone=params.get("zone"))
        else:
            rows = queries.search_text(conn, session_id, question)
        return rows, [{"frame_ids": [r["frame_id"]], "ts": r["ts"]} for r in rows]

    return [], []
