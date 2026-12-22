"""Grounded per-video fact extraction, privacy sanitization, and conflict reconciliation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from droneguard.agent.router import Route
from droneguard.chat_store import (
    DEFAULT_CHAT_DB_PATH,
    delete_fact,
    list_facts,
    upsert_fact,
)

_UNSAFE_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/(?:Users|home|tmp|var|etc)/|sk-[A-Za-z0-9_-]{8,})")


def _sanitize_fact_text(text: str) -> str:
    cleaned = _UNSAFE_PATH_RE.sub("[redacted]", str(text or "")).strip()
    return cleaned[:200]


def extract_facts_from_rows(
    route: Route,
    rows: list[dict[str, Any]],
    evidence: list[str],
) -> list[dict[str, Any]]:
    """Extract up to 3 facts directly from retrieved rows (empty rows -> [])."""
    if not rows:
        return []
    facts: list[dict[str, Any]] = []
    labels = route.slots.get("labels") or []

    if route.intent == "alerts":
        sev_counts: dict[str, list[str]] = {}
        for r in rows:
            sev = str(r.get("label") or "info").lower()
            sev_counts.setdefault(sev, [])
            if r.get("frame_id"):
                sev_counts[sev].append(str(r["frame_id"]))
        for sev, fids in list(sev_counts.items())[:3]:
            facts.append({
                "key": f"alert_count_{sev}",
                "value": _sanitize_fact_text(f"{len(fids)} {sev} alert(s)"),
                "evidence": fids[:5],
            })
        return facts[:3]

    target_lbl = labels[0] if labels else (str(rows[0].get("label") or "").strip() or None)
    if target_lbl:
        first = rows[0]
        facts.append({
            "key": f"first_{target_lbl}_seen",
            "value": _sanitize_fact_text(f"{target_lbl.capitalize()} first seen at {first['time']} near {first['zone']}"),
            "evidence": [str(first["frame_id"])] if first.get("frame_id") else [],
        })
        if route.intent == "count":
            facts.append({
                "key": f"count_{target_lbl}",
                "value": _sanitize_fact_text(f"{len(rows)} {target_lbl} sighting(s) recorded"),
                "evidence": evidence[:5],
            })
    return facts[:3]


def reconcile_facts(
    session_id: str,
    route: Route,
    rows: list[dict[str, Any]],
    evidence: list[str],
    source_chat_id: str | None = None,
    db_path: str | Path = DEFAULT_CHAT_DB_PATH,
    visitor_id: str = "",
) -> None:
    """Upsert fresh facts from rows, or delete stale facts if fresh rows contradict them."""
    if rows:
        for f in extract_facts_from_rows(route, rows, evidence):
            upsert_fact(
                session_id,
                f["key"],
                f["value"],
                f["evidence"],
                source_chat_id,
                db_path=db_path,
                visitor_id=visitor_id,
            )
        return

    labels = route.slots.get("labels") or []
    if labels:
        lbl = labels[0]
        for existing in list_facts(session_id, db_path=db_path, visitor_id=visitor_id):
            if existing["key"] in {f"first_{lbl}_seen", f"count_{lbl}"}:
                delete_fact(int(existing["id"]), db_path=db_path, visitor_id=visitor_id)


def relevant_facts(
    session_id: str,
    question: str,
    db_path: str | Path = DEFAULT_CHAT_DB_PATH,
    limit: int = 5,
    visitor_id: str = "",
) -> list[dict[str, Any]]:
    """Return up to 5 session facts ranked by keyword overlap with question."""
    q_words = set(re.findall(r"[a-z0-9_]+", question.lower()))
    facts = list_facts(session_id, db_path=db_path, visitor_id=visitor_id)
    scored: list[tuple[int, dict[str, Any]]] = []
    for f in facts:
        f_words = set(re.findall(r"[a-z0-9_]+", f"{f['key']} {f['value']}".lower()))
        overlap = len(q_words & f_words)
        scored.append((overlap, f))
    scored.sort(key=lambda pair: (pair[0], pair[1]["id"]), reverse=True)
    return [f for _, f in scored[:limit]]
