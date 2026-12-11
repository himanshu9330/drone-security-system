"""Unit tests for persistent chat.db history and conversational memory."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from droneguard.agent import answer_in_thread
from droneguard.chat_store import add_message, create_chat, delete_chat, get_messages, list_chats
from droneguard.db import connect


def test_chat_store_persistence_and_clear(tmp_path: Path) -> None:
    chat_db = tmp_path / "chat.db"
    tid = create_chat("text_emergency", db_path=chat_db)
    add_message(tid, "user", "Any alerts?", db_path=chat_db)
    add_message(tid, "assistant", "Found 4 alert(s).", cited_frames=["E002"], intent="alerts_summary", db_path=chat_db)

    threads = list_chats("text_emergency", db_path=chat_db)
    assert len(threads) == 1
    assert threads[0]["title"] == "Any alerts"

    msgs = get_messages(tid, db_path=chat_db)
    assert len(msgs) == 2
    assert msgs[1]["intent"] == "alerts_summary"
    assert msgs[1]["cited_frames"] == ["E002"]

    delete_chat(tid, db_path=chat_db)
    assert get_messages(tid, db_path=chat_db) == []


def test_answer_in_thread_followup_memory_and_demo_db_readonly(tmp_path: Path) -> None:
    demo_path = Path("data/demo.db")
    if not demo_path.exists():
        pytest.skip("data/demo.db not built; run scripts/build_demo_db.py")

    before_hash = hashlib.sha256(demo_path.read_bytes()).hexdigest()
    demo_conn = connect(demo_path, read_only=True)
    chat_db = tmp_path / "chat.db"
    try:
        r1 = answer_in_thread("Any alerts?", demo_conn, "text_emergency", chat_db_path=chat_db)
        assert r1["intent"] == "alerts_summary"
        assert "E002" in r1["answer"]
        tid = r1["thread_id"]

        r2 = answer_in_thread("What about at night?", demo_conn, "text_emergency", chat_db_path=chat_db, thread_id=tid)
        assert r2["intent"] == "alerts_summary"
        assert r2["params"].get("night_only") is True

        r3 = answer_in_thread("Find frames with blue truck", demo_conn, "text_emergency", chat_db_path=chat_db, thread_id=tid)
        assert r3["intent"] == "frame_search"
        assert "E001" in r3["answer"]

        r4 = answer_in_thread("Which frames?", demo_conn, "text_emergency", chat_db_path=chat_db, thread_id=tid)
        assert r4["intent"] == "frame_search"
        assert r4["params"].get("label") == "truck"
        assert "E001" in r4["answer"]

        assert len(get_messages(tid, db_path=chat_db)) == 8
    finally:
        demo_conn.close()

    assert hashlib.sha256(demo_path.read_bytes()).hexdigest() == before_hash
