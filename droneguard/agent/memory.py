"""Conversational short-term context, follow-up resolution, rolling summaries, and session facts."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel
import requests

from droneguard.agent.facts import (
    _sanitize_fact_text,
    extract_facts_from_rows,
    reconcile_facts,
    relevant_facts,
)
from droneguard.agent.router import Route, classify_route
from droneguard.chat_store import (
    DEFAULT_CHAT_DB_PATH,
    get_chat,
    get_messages,
    set_summary,
)


_PRONOUN_RE = re.compile(r"\b(it|that|they|them|those)\b")
_ORDINAL_ONE_RE = re.compile(r"\b(the\s+)?(first|second|last)\s+one\b")
_FOLLOWUP_PHRASES = ("again", "more", "what about", "how about", "and at night", "then")


class FollowupResolution(BaseModel):
    """Result of resolving a potentially elliptical follow-up question."""

    original: str
    rewritten: str
    used_llm: bool = False


def build_context(
    chat_id: str,
    db_path: str | Path = DEFAULT_CHAT_DB_PATH,
) -> dict[str, Any]:
    """Return the chat summary (if any) plus the last 6 messages."""
    chat = get_chat(chat_id, db_path=db_path)
    if chat is None:
        return {"summary": "", "messages": [], "session_id": ""}
    msgs = get_messages(chat_id, limit=6, db_path=db_path)
    return {
        "summary": str(chat.get("summary") or ""),
        "messages": msgs,
        "session_id": str(chat.get("session_id") or ""),
    }


def _infer_prev_route(last_turns: list[dict[str, Any]], last_route: Optional[Route]) -> Optional[Route]:
    if last_route is not None and (last_route.slots or last_route.intent != "unknown"):
        return last_route
    for m in reversed(last_turns):
        if m.get("role") == "user" and m.get("content"):
            r = classify_route(str(m["content"]))
            if r.intent != "unknown":
                return r
    return last_route


def _is_followup_trigger(question: str, current_route: Route) -> bool:
    q = question.lower().strip()
    if _PRONOUN_RE.search(q) or _ORDINAL_ONE_RE.search(q):
        return True
    if any(p in q for p in _FOLLOWUP_PHRASES):
        return True
    has_obj = bool(current_route.slots.get("labels"))
    has_time = any(k in current_route.slots for k in ("time", "time_range", "night", "morning"))
    if len(q.split()) < 5 and not has_obj and not has_time:
        return True
    return False


def _llm_rewrite_followup(
    question: str,
    last_turns: list[dict[str, Any]],
    llm_fn: Optional[Callable[[str], str]] = None,
) -> Optional[str]:
    if llm_fn is None and not os.environ.get("OPENROUTER_API_KEY", "").strip():
        return None
    hist_txt = "\n".join(f"{m.get('role')}: {m.get('content')}" for m in last_turns[-4:])
    prompt = (
        "Rewrite the follow-up question into a standalone security-video question using the recent turns. "
        "Keep it under 20 words. Return ONLY the rewritten question.\n"
        f"Recent turns:\n{hist_txt}\nFollow-up: {question}"
    )
    try:
        if llm_fn is not None:
            out = llm_fn(prompt).strip()
        else:
            api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
            model = os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip()
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0},
                timeout=10.0,
            )
            resp.raise_for_status()
            out = str(resp.json()["choices"][0]["message"]["content"]).strip()
        return out if out else None
    except Exception:
        return None


def resolve_followup(
    question: str,
    last_turns: list[dict[str, Any]],
    last_route: Optional[Route] = None,
    *,
    llm_fn: Optional[Callable[[str], str]] = None,
) -> FollowupResolution:
    """Resolve follow-up questions with deterministic rules first, optional 10s LLM fallback."""
    orig = question.strip()
    if not last_turns and last_route is None:
        return FollowupResolution(original=orig, rewritten=orig, used_llm=False)
    curr = classify_route(orig)
    if not _is_followup_trigger(orig, curr):
        return FollowupResolution(original=orig, rewritten=orig, used_llm=False)

    prev = _infer_prev_route(last_turns, last_route)
    if prev is None:
        llm_out = _llm_rewrite_followup(orig, last_turns, llm_fn=llm_fn)
        return FollowupResolution(original=orig, rewritten=llm_out or orig, used_llm=bool(llm_out))

    q_low = orig.lower()
    prev_labels = prev.slots.get("labels") or []
    prev_zone = prev.slots.get("zone")
    noun = prev_labels[0] if prev_labels else None

    m_ord = _ORDINAL_ONE_RE.search(q_low)
    if m_ord and noun:
        ord_word = m_ord.group(2)
        if q_low.startswith("when"):
            rew = f"When was the {ord_word} {noun} event?"
        else:
            rew = f"Show the {ord_word} {noun}"
        return FollowupResolution(original=orig, rewritten=rew, used_llm=False)

    if "worst" in q_low and prev.intent == "alerts":
        return FollowupResolution(original=orig, rewritten="Show critical alerts", used_llm=False)

    if "and at night" in q_low or "what about at night" in q_low or "how about at night" in q_low:
        if prev.intent == "alerts":
            return FollowupResolution(original=orig, rewritten="Any alerts at night?", used_llm=False)
        if noun:
            return FollowupResolution(original=orig, rewritten=f"Show {noun} at night", used_llm=False)
        return FollowupResolution(original=orig, rewritten="What happened at night?", used_llm=False)

    if _PRONOUN_RE.search(q_low) and noun:
        rew = _PRONOUN_RE.sub(noun, q_low, count=1).capitalize()
        if not rew.endswith("?") and orig.endswith("?"):
            rew += "?"
        return FollowupResolution(original=orig, rewritten=rew, used_llm=False)

    if ("what about" in q_low or "how about" in q_low) and curr.slots.get("zone"):
        z = curr.slots["zone"].replace("_", " ")
        rew = f"Show {noun} in {z}" if noun else f"Any activity in {z}?"
        return FollowupResolution(original=orig, rewritten=rew, used_llm=False)

    if any(p in q_low for p in ("which frames", "what frames", "more", "again")) and (noun or prev_zone):
        target = noun or prev_zone.replace("_", " ")
        return FollowupResolution(original=orig, rewritten=f"Show frames with {target}", used_llm=False)

    if "then" in q_low and prev.intent == "summary":
        return FollowupResolution(original=orig, rewritten="What happened next in the video?", used_llm=False)

    llm_out = _llm_rewrite_followup(orig, last_turns, llm_fn=llm_fn)
    return FollowupResolution(original=orig, rewritten=llm_out or orig, used_llm=bool(llm_out))


def maybe_summarize_chat(
    chat_id: str,
    db_path: str | Path = DEFAULT_CHAT_DB_PATH,
    *,
    llm_fn: Optional[Callable[[str], str]] = None,
) -> Optional[str]:
    """Summarize oldest messages when > 12 messages exist (re-runs every 8 new messages)."""
    chat = get_chat(chat_id, db_path=db_path)
    if chat is None:
        return None
    all_msgs = get_messages(chat_id, db_path=db_path)
    n = len(all_msgs)
    if n <= 12:
        return None
    existing_sum = str(chat.get("summary") or "")
    if existing_sum and (n - 13) % 8 != 0:
        return existing_sum

    oldest = all_msgs[:-6]
    user_goals = [
        f"- {str(m.get('content') or '')[:80]} ({m.get('intent') or 'query'})"
        for m in oldest
        if m.get("role") == "user"
    ]
    det_summary = "Previous questions:\n" + "\n".join(user_goals[-6:])
    words = det_summary.split()
    if len(words) > 120:
        det_summary = " ".join(words[:120])

    final_summary = det_summary
    if llm_fn is not None:
        try:
            cand = llm_fn("Summarize in <= 120 words (facts and user goals only):\n" + det_summary).strip()
            if cand:
                final_summary = " ".join(cand.split()[:120])
        except Exception:
            pass

    set_summary(chat_id, final_summary, db_path=db_path)
    return final_summary
