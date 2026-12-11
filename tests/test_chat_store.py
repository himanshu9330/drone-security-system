"""Stage 2 unit tests for droneguard/chat_store.py."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from droneguard.chat_store import (
    add_message,
    clear_all_chats,
    clear_facts,
    create_chat,
    delete_chat,
    delete_fact,
    export_markdown,
    get_chat,
    get_messages,
    list_chats,
    list_facts,
    pin_chat,
    rename_chat,
    set_summary,
    upsert_fact,
)


def test_create_add_list_rename_pin_and_delete_cascade(tmp_path: Path) -> None:
    db = tmp_path / "chat.db"
    c1 = create_chat("s1", db_path=db)
    c2 = create_chat("s1", db_path=db)

    # Auto-title from first user question: strip punctuation, capitalize, max 40 chars
    add_message(c1, "user", "what happened with the blue truck?!", db_path=db)
    add_message(c1, "assistant", "Truck seen in F001.", cited_frames=["F001"], intent="summary", db_path=db)
    assert get_chat(c1, db_path=db)["title"] == "What happened with the blue truck"

    # Punctuation-only falls back to "New chat"
    add_message(c2, "user", "??!!", db_path=db)
    assert get_chat(c2, db_path=db)["title"] == "New chat"

    # Newest updated_at first (c2 updated after c1)
    listed = list_chats("s1", db_path=db)
    assert [c["id"] for c in listed] == [c2, c1]

    # Pin c1 -> c1 comes first even if c2 is newer
    pin_chat(c1, True, db_path=db)
    assert [c["id"] for c in list_chats("s1", db_path=db)][0] == c1

    # Rename & summary
    rename_chat(c1, "Truck investigation", db_path=db)
    set_summary(c1, "Blue truck spotted at main gate.", db_path=db)
    c1_data = get_chat(c1, db_path=db)
    assert c1_data["title"] == "Truck investigation"
    assert c1_data["summary"] == "Blue truck spotted at main gate."

    # Export markdown format
    md = export_markdown(c1, db_path=db)
    assert "# Truck investigation" in md
    assert "**Summary:** Blue truck spotted at main gate." in md
    assert "**User:** what happened with the blue truck?!" in md
    assert "_Frames: F001_" in md

    # Delete cascade removes messages too
    delete_chat(c1, db_path=db)
    assert get_chat(c1, db_path=db) is None
    assert get_messages(c1, db_path=db) == []


def test_long_message_truncation_and_facts_upsert(tmp_path: Path) -> None:
    db = tmp_path / "chat.db"
    c1 = create_chat("s2", db_path=db)
    add_message(c1, "user", "x" * 5000, db_path=db)
    msgs = get_messages(c1, db_path=db)
    assert len(msgs[0]["content"]) == 4000

    # Upsert dedupe on (session_id, key)
    upsert_fact("s2", "truck_color", "red", evidence=["F001"], source_chat_id=c1, db_path=db)
    upsert_fact("s2", "truck_color", "blue", evidence=["F001", "F002"], source_chat_id=c1, db_path=db)
    facts = list_facts("s2", db_path=db)
    assert len(facts) == 1
    assert facts[0]["value"] == "blue"
    assert facts[0]["evidence"] == ["F001", "F002"]

    delete_fact(facts[0]["id"], db_path=db)
    assert list_facts("s2", db_path=db) == []

    upsert_fact("s2", "k1", "v1", db_path=db)
    clear_facts("s2", db_path=db)
    assert list_facts("s2", db_path=db) == []

    clear_all_chats("s2", db_path=db)
    assert list_chats("s2", db_path=db) == []


def test_concurrent_writes_from_4_threads(tmp_path: Path) -> None:
    db = tmp_path / "concurrent.db"
    cid = create_chat("s_conc", db_path=db)

    def _worker(idx: int) -> None:
        for j in range(5):
            add_message(cid, "user", f"thread {idx} msg {j}", db_path=db)
            upsert_fact("s_conc", f"k_{idx}_{j}", f"v_{idx}_{j}", db_path=db)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_worker, i) for i in range(4)]
        for f in futures:
            f.result()

    assert len(get_messages(cid, db_path=db)) == 20
    assert len(list_facts("s_conc", db_path=db)) == 20
