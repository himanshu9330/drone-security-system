"""LangGraph security analyst agent with deterministic query execution and fallback."""

from __future__ import annotations

from difflib import get_close_matches
import json
import os
import re
import sqlite3
from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
import requests

from droneguard import queries
from droneguard.config import load_rules_config, load_zones_config
from droneguard.timeutil import fmt_hhmm, is_night
from droneguard.zones import resolve_zone_alias


class AgentState(TypedDict):
    question: str
    intent: str
    params: dict[str, Any]
    results: list[dict[str, Any]]
    answer: str
    evidence: list[dict[str, Any]]


_LABELS = ["person", "car", "truck", "bus", "motorcycle", "bicycle"]
_COLORS = ["blue", "white", "red", "black", "orange", "grey", "gray", "green", "yellow", "silver"]
_SEVERITIES = ["critical", "high", "medium", "low"]

_VOCAB_FOR_TYPOS = [
    "person", "car", "truck", "bus", "motorcycle", "bicycle",
    "objects", "inventory", "enter", "entered", "entries",
    "events", "alerts", "alert", "between", "night", "search", "frame",
]


def _normalize_typos(tokens: list[str]) -> list[str]:
    normalized: list[str] = []
    for tok in tokens:
        if tok in _VOCAB_FOR_TYPOS or len(tok) < 4:
            normalized.append(tok)
            continue
        match = get_close_matches(tok, _VOCAB_FOR_TYPOS, n=1, cutoff=0.75)
        normalized.append(match[0] if match else tok)
    return normalized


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

    zones_cfg = load_zones_config()
    for z in zones_cfg.zones:
        candidates = [z.name.replace("_", " "), z.display_name, *z.aliases]
        for cand in candidates:
            if cand.lower() in q_lower:
                params["zone"] = z.name
                break
        if "zone" in params:
            break

    # Extract time range like "between 12:00 and 12:03" or "from 00:00 to 00:05"
    time_matches = re.findall(r"\b(\d{1,2}:\d{2}(?::\d{2})?)\b", q_lower)
    if len(time_matches) >= 2:
        params["start_hhmm"] = time_matches[0]
        params["end_hhmm"] = time_matches[1]
    elif len(time_matches) == 1:
        params["at_hhmm"] = time_matches[0]

    return params


def _classify_intent_text(question: str) -> tuple[str, dict[str, Any]]:
    raw_tokens = re.findall(r"[a-z0-9:_-]+", question.lower())
    norm_tokens = _normalize_typos(raw_tokens)
    joined = " ".join(norm_tokens)
    params = _extract_params(question, norm_tokens)

    if any(p in joined for p in ["fire", "smoke", "hazard"]):
        return "hazard_check", params

    if any(p in joined for p in ["how many vehicles", "vehicles were on site", "vehicle count"]):
        return "vehicle_count", params

    if any(p in joined for p in ["how many", "count", "entries", "enter", "entered"]):
        return "count_entries", params

    if any(p in joined for p in ["alert", "alerts", "warning", "restricted", "critical", "severity"]):
        return "alerts_summary", params

    if "between" in norm_tokens and ("start_hhmm" in params and "end_hhmm" in params):
        return "time_window", params

    if "start_hhmm" in params and "end_hhmm" in params:
        return "time_window", params

    if any(p in joined for p in ["inventory", "what objects", "which objects", "list objects"]):
        return "object_inventory", params

    if any(p in joined for p in ["event", "events", "when was", "when did"]):
        return "object_events", params

    if any(p in joined for p in ["search", "find", "frame", "frames"]) or any(
        k in params for k in ("label", "color", "zone", "make_model")
    ):
        return "frame_search", params

    return "unknown", params


def _facts_only_guard(rephrased: str, deterministic: str) -> str:
    """Discard LLM rephrase if it introduces any number or time absent from deterministic facts."""
    det_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", deterministic))
    rep_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", rephrased))
    if not rep_nums.issubset(det_nums):
        return deterministic

    det_times = set(re.findall(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", deterministic))
    rep_times = set(re.findall(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", rephrased))
    if not rep_times.issubset(det_times):
        return deterministic

    return rephrased.strip() or deterministic


def optional_llm_rephrase(deterministic_answer: str, question: str) -> str:
    """Optionally rephrase deterministic answer using OpenRouter, guarded by facts-only check."""
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return deterministic_answer

    model = os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip()
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Rephrase the provided security analyst answer clearly and concisely. "
                    "Use ONLY the numbers, timestamps, frame IDs, and facts already present. "
                    "Do not add or alter any numbers or times."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\nFacts:\n{deterministic_answer}",
            },
        ],
        "temperature": 0.0,
    }
    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=15.0,
        )
        resp.raise_for_status()
        content = str(resp.json()["choices"][0]["message"]["content"])
        return _facts_only_guard(content, deterministic_answer)
    except Exception:
        return deterministic_answer


def _session_date_prefix(conn: sqlite3.Connection, session_id: str) -> str:
    """Get session date prefix via queries.object_inventory / queries.alerts, fallback 2026-12-10."""
    # Use queries.alerts or queries.frames_between over wide range
    frames = queries.frames_between(conn, session_id, "2000-01-01T00:00:00", "2100-01-01T00:00:00")
    if frames:
        return str(frames[0]["ts"])[:10]
    return "2026-12-10"


def _normalize_hhmmss(t_str: str) -> str:
    parts = t_str.split(":")
    if len(parts) == 2:
        return f"{int(parts[0]):02d}:{int(parts[1]):02d}:00"
    return f"{int(parts[0]):02d}:{int(parts[1]):02d}:{int(parts[2]):02d}"


def build_agent_graph(conn: sqlite3.Connection, session_id: str):
    """Build and compile the 4-node LangGraph analyst workflow."""

    def classify_intent(state: AgentState) -> dict[str, Any]:
        intent, params = _classify_intent_text(state["question"])
        return {"intent": intent, "params": params}

    def plan_query(state: AgentState) -> dict[str, Any]:
        params = dict(state["params"])
        intent = state["intent"]
        if intent == "time_window" and "start_hhmm" in params and "end_hhmm" in params:
            date_prefix = _session_date_prefix(conn, session_id)
            params["start_ts"] = f"{date_prefix}T{_normalize_hhmmss(params['start_hhmm'])}"
            params["end_ts"] = f"{date_prefix}T{_normalize_hhmmss(params['end_hhmm'])}"
        return {"params": params}

    def run_query(state: AgentState) -> dict[str, Any]:
        intent = state["intent"]
        params = state["params"]

        if intent == "object_inventory":
            rows = queries.object_inventory(conn, session_id)
            return {"results": rows}

        if intent == "count_entries":
            entities = queries.entity_entry_counts(conn, session_id)
            label = params.get("label")
            color = params.get("color")
            make_model = params.get("make_model")
            filtered = [
                e for e in entities
                if (label is None or e["label"] == label)
                and (color is None or (e["color"] or "").lower() == color.lower())
                and (make_model is None or (e["make_model"] or "").lower() == make_model.lower())
            ]
            events = queries.events_for_object(
                conn,
                session_id,
                label=label,
                color=color,
                make_model=make_model,
            )
            entry_events = [ev for ev in events if ev.get("is_entry") == 1]
            return {
                "results": filtered,
                "evidence": [
                    {
                        "frame_ids": json.loads(ev.get("frame_ids_json") or "[]"),
                        "ts": ev["start_ts"],
                        "zone": ev["zone"],
                    }
                    for ev in entry_events
                ],
            }

        if intent == "object_events":
            rows = queries.events_for_object(
                conn,
                session_id,
                label=params.get("label"),
                color=params.get("color"),
                make_model=params.get("make_model"),
                zone=params.get("zone"),
            )
            evidence = [
                {
                    "frame_ids": json.loads(ev.get("frame_ids_json") or "[]"),
                    "ts": ev["start_ts"],
                    "end_ts": ev["end_ts"],
                    "zone": ev["zone"],
                }
                for ev in rows
            ]
            return {"results": rows, "evidence": evidence}

        if intent == "hazard_check":
            all_alerts = queries.alerts(conn, session_id)
            haz_alerts = [a for a in all_alerts if a["rule_id"] == "fire_smoke_hazard"]
            fire_frames = queries.frames_with_object(conn, session_id, label="fire")
            smoke_frames = queries.frames_with_object(conn, session_id, label="smoke")
            combined_frames = {f["frame_id"]: f for f in [*fire_frames, *smoke_frames]}
            evidence = [
                {"frame_ids": [fid], "ts": f["ts"]}
                for fid, f in sorted(combined_frames.items(), key=lambda x: x[1]["ts"])
            ]
            return {"results": haz_alerts, "evidence": evidence}

        if intent == "vehicle_count":
            entities = queries.entity_entry_counts(conn, session_id)
            veh_labels = {"car", "truck", "bus", "motorcycle"}
            vehs = [e for e in entities if e["label"] in veh_labels]
            evidence = [{"frame_ids": [], "ts": v["first_seen"]} for v in vehs]
            return {"results": vehs, "evidence": evidence}

        if intent == "alerts_summary":
            rows = queries.alerts(conn, session_id, severity=params.get("severity"))
            if params.get("night_only"):
                rules_cfg = load_rules_config()
                rows = [
                    r for r in rows
                    if is_night(r["ts"], rules_cfg.night_hours.start, rules_cfg.night_hours.end)
                ]
            evidence = [
                {
                    "frame_ids": json.loads(r.get("frame_ids_json") or "[]"),
                    "ts": r["ts"],
                    "zone": r["zone"],
                }
                for r in rows
            ]
            return {"results": rows, "evidence": evidence}

        if intent == "time_window":
            start_ts = params.get("start_ts")
            end_ts = params.get("end_ts")
            if start_ts and end_ts:
                rows = queries.frames_between(conn, session_id, start_ts, end_ts)
                evidence = [{"frame_ids": [r["frame_id"]], "ts": r["ts"]} for r in rows]
                return {"results": rows, "evidence": evidence}
            return {"results": [], "evidence": []}

        if intent == "frame_search":
            if any(k in params for k in ("label", "color", "make_model", "zone")):
                rows = queries.frames_with_object(
                    conn,
                    session_id,
                    label=params.get("label"),
                    color=params.get("color"),
                    make_model=params.get("make_model"),
                    zone=params.get("zone"),
                )
            else:
                rows = queries.search_text(conn, session_id, state["question"])
            evidence = [{"frame_ids": [r["frame_id"]], "ts": r["ts"]} for r in rows]
            return {"results": rows, "evidence": evidence}

        return {"results": [], "evidence": []}

    def compose_answer(state: AgentState) -> dict[str, Any]:
        intent = state["intent"]
        results = state["results"]
        evidence = state["evidence"]
        params = state["params"]

        if intent == "unknown":
            det_answer = (
                "I can answer questions about objects, entries, events, alerts, and time windows "
                "in this session. Try asking:\n"
                "- \"What objects were in the video?\"\n"
                "- \"How many times did the truck enter?\"\n"
                "- \"Any alerts at night?\"\n"
                "- \"What happened between 12:00 and 12:03?\""
            )
            return {"answer": det_answer}

        if intent == "object_inventory":
            if not results:
                return {"answer": "No objects were detected in this session."}
            items = [
                f"{(r['color'] + ' ') if r['color'] else ''}{r['make_model'] or r['label']} "
                f"({r['sightings']} sightings, {fmt_hhmm(r['first_seen'])}-{fmt_hhmm(r['last_seen'])})"
                for r in results
            ]
            det_answer = "Observed objects: " + "; ".join(items) + "."

        elif intent == "count_entries":
            if not results:
                det_answer = (
                    "0 entries counted by presence for matching objects "
                    "(appearance matches are not proven identity)."
                )
            else:
                total = sum(int(r["entry_count"]) for r in results)
                times = [fmt_hhmm(ev["ts"]) for ev in evidence]
                fids = [fid for ev in evidence for fid in ev.get("frame_ids", [])]
                time_str = ", ".join(times) if times else "none"
                fid_str = ", ".join(fids) if fids else "none"
                det_answer = (
                    f"{total} entries counted by presence (at {time_str}; frames {fid_str}). "
                    "Note: appearance matches are not proven identity."
                )

        elif intent == "object_events":
            if not results:
                det_answer = "No matching events were found."
            else:
                parts = [
                    f"{ev['summary']} ({fmt_hhmm(ev['start_ts'])}-{fmt_hhmm(ev['end_ts'])}, "
                    f"dwell {int(ev['dwell_s'])}s)"
                    for ev in results
                ]
                det_answer = f"Found {len(results)} event(s): " + "; ".join(parts) + "."

        elif intent == "hazard_check":
            if not results and not evidence:
                det_answer = "No fire or smoke hazards were detected in this session."
            else:
                times = sorted({fmt_hhmm(ev["ts"]) for ev in evidence})
                fids = [fid for ev in evidence for fid in ev.get("frame_ids", [])]
                det_answer = (
                    f"Yes: {len(results)} fire/smoke alert(s) raised "
                    f"(at {', '.join(times) or 'unknown'}; frames {', '.join(fids) or 'none'})."
                )

        elif intent == "vehicle_count":
            if not results:
                det_answer = "0 vehicles were observed on site."
            else:
                labels_summary = ", ".join(
                    f"{(r['color'] + ' ') if r['color'] else ''}{r['make_model'] or r['label']}"
                    for r in results
                )
                det_answer = (
                    f"{len(results)} distinct vehicle appearance(s) on site: {labels_summary}. "
                    "Note: appearance matches are not proven identity."
                )

        elif intent == "alerts_summary":
            if not results:
                det_answer = "No matching alerts fired in this session."
            else:
                parts = [
                    f"[{a['severity']}] {a['message']} ({fmt_hhmm(a['ts'])})"
                    for a in results
                ]
                det_answer = f"Found {len(results)} alert(s): " + " | ".join(parts)

        elif intent == "time_window":
            if not results:
                det_answer = "No frames were recorded in that time window."
            else:
                parts = [
                    f"{r['frame_id']} ({fmt_hhmm(r['ts'])}): {r['description']}"
                    for r in results
                ]
                det_answer = f"Found {len(results)} frame(s): " + "; ".join(parts) + "."

        elif intent == "frame_search":
            if not results:
                det_answer = "No matching frames found."
            else:
                parts = [
                    f"{r['frame_id']} ({fmt_hhmm(r['ts'])}): {r['description']}"
                    for r in results
                ]
                det_answer = f"Matching frames ({len(results)}): " + "; ".join(parts) + "."
        else:
            det_answer = "No matching information found."

        final_answer = optional_llm_rephrase(det_answer, state["question"])
        return {"answer": final_answer}

    graph = StateGraph(AgentState)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("plan_query", plan_query)
    graph.add_node("run_query", run_query)
    graph.add_node("compose_answer", compose_answer)

    graph.add_edge(START, "classify_intent")
    graph.add_edge("classify_intent", "plan_query")
    graph.add_edge("plan_query", "run_query")
    graph.add_edge("run_query", "compose_answer")
    graph.add_edge("compose_answer", END)
    return graph.compile()


def run_agent(question: str, conn: sqlite3.Connection, session_id: str) -> AgentState:
    """Execute the LangGraph analyst pipeline for a question."""
    app = build_agent_graph(conn, session_id)
    initial: AgentState = {
        "question": question,
        "intent": "unknown",
        "params": {},
        "results": [],
        "answer": "",
        "evidence": [],
    }
    return app.invoke(initial)


def answer_question(
    question: str,
    conn: sqlite3.Connection,
    session_id: str,
) -> str:
    """Answer a user question about the indexed session."""
    return run_agent(question, conn, session_id)["answer"]
