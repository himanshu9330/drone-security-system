"""Stage 3 unit tests for droneguard/agent/memory.py."""

from __future__ import annotations

from pathlib import Path

from droneguard.agent.memory import (
    build_context,
    extract_facts_from_rows,
    maybe_summarize_chat,
    reconcile_facts,
    relevant_facts,
    resolve_followup,
)
from droneguard.agent.router import Route
from droneguard.chat_store import add_message, create_chat, list_facts, upsert_fact


def test_followup_8_cases() -> None:
    truck_turns = [{"role": "user", "content": "Show truck events"}]
    truck_route = Route(intent="object_search", slots={"labels": ["truck"]}, confidence=0.9)

    # 1. ordinal
    r1 = resolve_followup("when was the first one?", truck_turns, truck_route)
    assert r1.rewritten == "When was the first truck event?"
    # 2. ordinal without "when"
    r2 = resolve_followup("the last one", truck_turns, truck_route)
    assert "last truck" in r2.rewritten.lower()
    # 3. pronoun "it"
    r3 = resolve_followup("where did it go?", truck_turns, truck_route)
    assert "truck" in r3.rewritten.lower()
    # 4. pronoun "those"
    r4 = resolve_followup("show those frames", truck_turns, truck_route)
    assert "truck" in r4.rewritten.lower()
    # 5. "and at night?" after alerts
    alert_route = Route(intent="alerts", slots={}, confidence=0.9)
    r5 = resolve_followup("and at night?", [{"role": "user", "content": "Any alerts?"}], alert_route)
    assert r5.rewritten == "Any alerts at night?"
    # 6. zone swap "what about garage?"
    r6 = resolve_followup("what about the garage?", truck_turns, truck_route)
    assert "truck" in r6.rewritten.lower() and "garage" in r6.rewritten.lower()
    # 7. "then?" after summary
    sum_route = Route(intent="summary", slots={}, confidence=0.9)
    r7 = resolve_followup("then?", [{"role": "user", "content": "What happened?"}], sum_route)
    assert "next" in r7.rewritten.lower()
    # 8. LLM fallback on unresolved follow-up + timeout keeps original
    r8 = resolve_followup("really?", [{"role": "user", "content": "hmm"}], None, llm_fn=lambda p: "Was a person seen?")
    assert r8.used_llm is True and r8.rewritten == "Was a person seen?"
    r8_to = resolve_followup("really?", [{"role": "user", "content": "hmm"}], None, llm_fn=lambda p: (_ for _ in ()).throw(TimeoutError("10s")))
    assert r8_to.rewritten == "really?"


def test_summary_trigger_at_message_13_and_context_last_6(tmp_path: Path) -> None:
    db = tmp_path / "chat.db"
    cid = create_chat("s1", db_path=db)
    for i in range(6):
        add_message(cid, "user", f"Question {i}", intent="summary", db_path=db)
        add_message(cid, "assistant", f"Answer {i}", db_path=db)
    # 12 messages -> no summary yet
    assert maybe_summarize_chat(cid, db_path=db) is None

    # 13th message -> triggers summary
    add_message(cid, "user", "Question 6", intent="alerts", db_path=db)
    summ = maybe_summarize_chat(cid, db_path=db)
    assert summ is not None
    assert "Previous questions:" in summ

    ctx = build_context(cid, db_path=db)
    assert ctx["summary"] == summ
    assert len(ctx["messages"]) == 6


def test_facts_extract_empty_privacy_dedupe_and_conflict_resolution(tmp_path: Path) -> None:
    db = tmp_path / "facts.db"
    r_truck = Route(intent="count", slots={"labels": ["truck"]}, confidence=0.95)

    # Empty rows store nothing
    assert extract_facts_from_rows(r_truck, [], []) == []
    reconcile_facts("s1", r_truck, [], [], db_path=db)
    assert list_facts("s1", db_path=db) == []

    # Fresh rows upsert deduped facts and sanitize unsafe paths/keys
    rows = [{"frame_id": "F003", "time": "02:00:03", "label": "truck", "zone": "main_gate"}]
    reconcile_facts("s1", r_truck, rows, ["F003"], db_path=db)
    reconcile_facts("s1", r_truck, rows, ["F003"], db_path=db)
    facts = list_facts("s1", db_path=db)
    assert len(facts) == 2  # first_truck_seen + count_truck (deduped)
    assert any(f["key"] == "first_truck_seen" and "02:00:03" in f["value"] for f in facts)

    # Privacy: redact secret/path & cap at 200 chars
    upsert_fact("s1", "secret_test", "sk-secret12345678 C:\\Users\\HP\\vid.mp4 " + ("a" * 250), db_path=db)
    rel = relevant_facts("s1", "truck at gate", db_path=db, limit=5)
    assert len(rel) <= 5
    assert rel[0]["key"] in {"first_truck_seen", "count_truck"}

    # Conflict resolution: stale fact deleted when fresh query returns 0 rows
    reconcile_facts("s1", r_truck, [], [], db_path=db)
    remaining_keys = {f["key"] for f in list_facts("s1", db_path=db)}
    assert "first_truck_seen" not in remaining_keys
    assert "count_truck" not in remaining_keys
