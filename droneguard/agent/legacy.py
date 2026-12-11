"""Legacy LangGraph analyst graph and persistent thread wrapper (backward compatibility)."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from droneguard.agent_compose import compose_deterministic
from droneguard.agent_router import classify_intent_with_memory, execute_route
from droneguard.chat_store import (
    DEFAULT_CHAT_DB_PATH,
    add_message,
    create_chat,
    get_messages,
    list_chats,
)


class AgentState(TypedDict):
    question: str
    history: list[dict[str, Any]]
    intent: str
    params: dict[str, Any]
    results: list[dict[str, Any]]
    answer: str
    evidence: list[dict[str, Any]]


def _facts_only_guard(rephrased: str, deterministic: str) -> str:
    """Discard LLM response if it introduces any number or time absent from deterministic facts."""
    det_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", deterministic))
    rep_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", rephrased))
    if not rep_nums.issubset(det_nums):
        return deterministic

    det_times = set(re.findall(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", deterministic))
    rep_times = set(re.findall(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", rephrased))
    if not rep_times.issubset(det_times):
        return deterministic

    return rephrased.strip() or deterministic


def answer_from_rows_with_llm(
    question: str,
    rows: list[dict[str, Any]],
    deterministic_answer: str,
) -> str:
    """Use OpenRouter on ONLY the retrieved rows (15s timeout), falling back on any error."""
    import droneguard.agent as agent_pkg

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key or not rows:
        return deterministic_answer

    model = os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip()
    compact_rows = [
        {
            k: r.get(k)
            for k in (
                "frame_id", "ts", "start_ts", "end_ts", "zone",
                "label", "severity", "message", "description", "summary",
            )
            if r.get(k) is not None
        }
        for r in rows[:20]
    ]
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer using only the data below. "
                    "If the data does not contain the answer, say you could not find it. "
                    "Cite frame ids."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\nData:\n{json.dumps(compact_rows)}",
            },
        ],
        "temperature": 0.0,
    }
    try:
        resp = agent_pkg.requests.post(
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


def build_agent_graph(conn: sqlite3.Connection, session_id: str):
    """Build and compile the 4-node LangGraph analyst workflow."""

    def classify_intent(state: AgentState) -> dict[str, Any]:
        intent, params = classify_intent_with_memory(state["question"], state.get("history"))
        return {"intent": intent, "params": params}

    def plan_query(state: AgentState) -> dict[str, Any]:
        return {"params": dict(state["params"])}

    def run_query(state: AgentState) -> dict[str, Any]:
        rows, evidence = execute_route(
            conn, session_id, state["intent"], state["params"], state["question"]
        )
        return {"results": rows, "evidence": evidence}

    def compose_answer(state: AgentState) -> dict[str, Any]:
        det_answer, allow_llm = compose_deterministic(
            state["intent"], state["results"], state["evidence"]
        )
        if allow_llm:
            final_answer = answer_from_rows_with_llm(state["question"], state["results"], det_answer)
        else:
            final_answer = det_answer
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


def run_agent(
    question: str,
    conn: sqlite3.Connection,
    session_id: str,
    history: Optional[list[dict[str, Any]]] = None,
) -> AgentState:
    """Execute the LangGraph analyst pipeline for a question with optional chat history."""
    app = build_agent_graph(conn, session_id)
    initial: AgentState = {
        "question": question,
        "history": list(history or []),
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
    history: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Answer a user question about the indexed session."""
    return run_agent(question, conn, session_id, history=history)["answer"]


def answer_in_thread(
    question: str,
    demo_conn: sqlite3.Connection,
    session_id: str,
    chat_db_path: str | Any = DEFAULT_CHAT_DB_PATH,
    thread_id: Optional[str] = None,
) -> dict[str, Any]:
    """Answer a question using thread memory and persist both turns in data/chat.db."""
    existing = list_chats(session_id, limit=50, db_path=chat_db_path)
    if thread_id and any(c["id"] == thread_id for c in existing):
        active_tid = thread_id
    elif existing:
        active_tid = str(existing[0]["id"])
    else:
        active_tid = create_chat(session_id, db_path=chat_db_path)

    recent_history = get_messages(active_tid, limit=12, db_path=chat_db_path)
    add_message(active_tid, "user", question, db_path=chat_db_path)

    state = run_agent(question, demo_conn, session_id, history=recent_history)
    cited_fids = sorted(
        {fid for ev in state.get("evidence", []) for fid in ev.get("frame_ids", [])}
    )
    add_message(
        active_tid,
        "assistant",
        state["answer"],
        cited_frames=cited_fids,
        intent=state["intent"],
        db_path=chat_db_path,
    )
    return {
        "thread_id": active_tid,
        "answer": state["answer"],
        "intent": state["intent"],
        "params": state["params"],
        "frame_ids": cited_fids,
    }
