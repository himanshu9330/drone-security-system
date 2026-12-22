"""Grounded Q&A agent entry point: route -> tool -> deterministic answer -> optional LLM."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field
import requests

from droneguard.agent.answer import compose_answer
from droneguard.agent.memory import (
    build_context,
    maybe_summarize_chat,
    reconcile_facts,
    relevant_facts,
    resolve_followup,
)
from droneguard.agent.router import Route, classify_route
from droneguard.agent.tools import (
    count_objects,
    events_in_range,
    get_alerts,
    get_frame_detail,
    get_summary,
    get_zone_activity,
    search_objects,
    session_suggestions,
)


_FRAME_ID_RE = re.compile(r"\b[A-Za-z]\d{3,6}\b")


class Answer(BaseModel):
    """Structured answer returned by ask()."""

    text: str
    cited_frames: list[str] = Field(default_factory=list)
    intent: str
    used_llm: bool = False
    rows_count: int = 0
    original_question: str = ""
    rewritten_question: str = ""


def _build_llm_prompt(rows: list[dict[str, Any]], question: str) -> str:
    compact = json.dumps(rows[:25], separators=(",", ":"))
    return (
        "You are a drone security analyst assistant. Answer ONLY using the DATA below. "
        "If the DATA does not contain the answer, reply: I could not find that in the video data. "
        "Never guess. Mention frame ids and times. Keep it under 120 words. "
        f"DATA: {compact}. QUESTION: {question}"
    )


def _default_openrouter_call(prompt: str) -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("No OPENROUTER_API_KEY configured")
    model = os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip()
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    return str(resp.json()["choices"][0]["message"]["content"]).strip()


def _validate_cited_frames(reply: str, valid_frames: set[str]) -> bool:
    """Return True only if every frame ID mentioned in reply exists in valid_frames."""
    mentioned = set(_FRAME_ID_RE.findall(reply))
    return mentioned.issubset(valid_frames)


def _run_tool(conn: sqlite3.Connection, session_id: str, route: Route, question: str = "") -> dict[str, Any]:
    s = route.slots
    labels = s.get("labels") or []
    first_label = labels[0] if labels else None
    q_low = question.lower()

    if route.intent == "summary":
        return get_summary(conn, session_id)
    if route.intent == "count":
        return count_objects(conn, session_id, label=first_label)
    if route.intent == "alerts":
        q_has_fire = "fire" in q_low or "smoke" in q_low
        return get_alerts(conn, session_id, severity=s.get("severity"), hazard_only=q_has_fire, night=bool(s.get("night")))
    if route.intent == "zone":
        return get_zone_activity(conn, session_id, zone=s.get("zone"))
    if route.intent == "time_query":
        tr = s.get("time_range")
        if first_label and s.get("ordinal") and not tr and not s.get("night") and not s.get("morning"):
            return search_objects(conn, session_id, label=first_label, ordinal=s.get("ordinal"))
        return events_in_range(
            conn,
            session_id,
            start_hhmm=tr[0] if tr else None,
            end_hhmm=tr[1] if tr else None,
            night=bool(s.get("night")),
            morning=bool(s.get("morning")),
            ordinal=s.get("ordinal"),
        )
    if route.intent == "object_detail":
        return get_frame_detail(conn, session_id, label=first_label, ordinal=s.get("ordinal"))
    if route.intent == "object_search":
        return search_objects(
            conn, session_id, label=first_label, zone=s.get("zone"),
            ordinal=s.get("ordinal"), keyword=s.get("keyword"),
        )
    return get_summary(conn, session_id)


def ask(
    question: str,
    session_id: str,
    context: Optional[dict[str, Any]] = None,
    *,
    conn: Optional[sqlite3.Connection] = None,
    llm_fn: Optional[Callable[[str], str]] = None,
) -> Answer:
    """Answer a question strictly grounded in retrieved database rows."""
    if conn is None:
        raise ValueError("ask() requires an open SQLite connection via conn=")

    ctx = context or {}
    chat_id = ctx.get("chat_id")
    chat_db = ctx.get("chat_db_path")
    turns = list(ctx.get("messages") or [])
    if not turns and chat_id:
        turns = build_context(str(chat_id), db_path=chat_db)["messages"] if chat_db else build_context(str(chat_id))["messages"]

    res_fu = resolve_followup(question, turns, ctx.get("last_route"), llm_fn=llm_fn)
    effective_q = res_fu.rewritten

    route = classify_route(effective_q)
    tool_out = _run_tool(conn, session_id, route, effective_q)
    rows = list(tool_out.get("rows") or [])
    evidence = list(tool_out.get("evidence") or [])
    suggestions = session_suggestions(conn, session_id) if not rows else []
    det_text = compose_answer(route, rows, evidence, suggestions=suggestions)

    if chat_db:
        vid = str((context or {}).get("visitor_id") or "")
        reconcile_facts(
            session_id,
            route,
            rows,
            evidence,
            source_chat_id=chat_id,
            db_path=chat_db,
            visitor_id=vid,
        )
        if chat_id:
            maybe_summarize_chat(str(chat_id), db_path=chat_db, llm_fn=llm_fn)

    q_lower = effective_q.lower()
    wants_explain = "explain" in q_lower or "why" in q_lower
    needs_llm = (route.intent == "unknown" or route.confidence < 0.6 or wants_llm_reword(wants_explain))

    used_llm = False
    final_text = det_text

    if needs_llm and rows:
        vid = str((context or {}).get("visitor_id") or "")
        mem_facts = relevant_facts(session_id, effective_q, db_path=chat_db, visitor_id=vid) if chat_db else []
        prompt = _build_llm_prompt(rows, effective_q)
        if mem_facts:
            mem_str = "; ".join(f"{f['key']}={f['value']}" for f in mem_facts)
            prompt = f"{prompt} Remembered (verify against data): {mem_str}"
        caller = llm_fn or _default_openrouter_call
        try:
            llm_reply = caller(prompt)
            valid_fids = {str(r["frame_id"]) for r in rows if r.get("frame_id")} | set(evidence)
            if llm_reply and _validate_cited_frames(llm_reply, valid_fids):
                final_text = llm_reply
                used_llm = True
        except Exception:
            used_llm = False
            final_text = det_text

    cited = [f for f in evidence if f in final_text] or evidence
    return Answer(
        text=final_text,
        cited_frames=cited,
        intent=route.intent,
        used_llm=used_llm,
        rows_count=len(rows),
        original_question=res_fu.original,
        rewritten_question=res_fu.rewritten,
    )


def wants_llm_reword(flag: bool) -> bool:
    return bool(flag)
