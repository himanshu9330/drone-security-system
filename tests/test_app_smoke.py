"""Streamlit AppTest smoke tests for the 3-tab DroneGuard console & Stage 4 Ask UI."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import droneguard.chat_store as cs
import ui.sidebar_chats as sc
import ui.views.ask as ask_view


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _patch_chat_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    test_chat = tmp_path / "test_chat.db"
    monkeypatch.setattr(cs, "DEFAULT_CHAT_DB_PATH", test_chat)
    monkeypatch.setattr(sc, "DEFAULT_CHAT_DB_PATH", test_chat)
    monkeypatch.setattr(ask_view, "DEFAULT_CHAT_DB_PATH", test_chat)
    return test_chat


def test_app_text_session_tabs_alerts_ask_and_ack(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db_path = Path("data/demo.db")
    if not db_path.exists():
        pytest.skip("data/demo.db not built; run scripts/build_demo_db.py")

    _patch_chat_db(monkeypatch, tmp_path)
    before_hash = _sha256(db_path)

    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Summary", "Evidence", "Ask"]

    # Summary has 3 metrics: Frames, Objects, Alerts
    expected_alerts = 6 if Path("data/scenario_main.json").exists() else 4
    assert len(at.tabs[0].metric) == 3
    assert int(at.tabs[0].metric[2].value) == expected_alerts

    # Toggle "Acknowledged" on Summary and verify demo.db hash is unchanged
    summary_tab = at.tabs[0]
    assert len(summary_tab.toggle) == min(5, expected_alerts)
    summary_tab.toggle[0].set_value(True).run(timeout=20)
    assert not at.exception
    assert _sha256(db_path) == before_hash

    # Example buttons appear on empty chat, vanish after first message, and follow-up appears
    ask_tab = at.tabs[2]
    assert any("What happened" in b.label for b in ask_tab.button)
    ex_btn = next(b for b in ask_tab.button if "What happened" in b.label)
    ex_btn.click().run(timeout=20)
    assert not at.exception
    assert len(at.tabs[2].chat_message) == 2
    assert not any("Show all truck events" in b.label for b in at.tabs[2].button)

    # Clicking a follow-up suggestion adds another 2 messages
    fu_btn = next(b for b in at.tabs[2].button if "When was the first one?" in b.label)
    fu_btn.click().run(timeout=20)
    assert not at.exception
    assert len(at.tabs[2].chat_message) == 4
    assert _sha256(db_path) == before_hash


def test_app_chat_persistence_new_chat_delete_and_session_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db_path = Path("data/demo.db")
    if not db_path.exists():
        pytest.skip("data/demo.db not built; run scripts/build_demo_db.py")

    test_chat = _patch_chat_db(monkeypatch, tmp_path)
    before_hash = _sha256(db_path)

    # 1. Send a question in text_main
    at1 = AppTest.from_file("app.py")
    at1.run(timeout=30)
    ex_btn = next(b for b in at1.tabs[2].button if "Any alerts at night?" in b.label)
    ex_btn.click().run(timeout=20)
    assert not at1.exception
    assert len(at1.tabs[2].chat_message) == 2
    saved_cid = cs.list_chats("text_main", db_path=test_chat)[0]["id"]

    # 2. Fresh AppTest rerun with ?chat=<saved_cid> persists messages
    at2 = AppTest.from_file("app.py")
    at2.query_params["chat"] = saved_cid
    at2.run(timeout=30)
    assert not at2.exception
    assert len(at2.tabs[2].chat_message) == 2

    # 3. Click "New chat" -> separate empty chat
    new_btn = next(b for b in at2.sidebar.button if "New chat" in b.label)
    new_btn.click().run(timeout=20)
    assert not at2.exception
    assert len(at2.tabs[2].chat_message) == 0

    ex2 = next(b for b in at2.tabs[2].button if "What objects" in b.label)
    ex2.click().run(timeout=20)
    assert len(cs.list_chats("text_main", db_path=test_chat)) == 2

    # 4. Delete active chat via popover 2-step delete
    del1 = next(b for b in at2.sidebar.button if "Delete chat" in b.label)
    del1.click().run(timeout=20)
    del2 = next(b for b in at2.sidebar.button if "Confirm delete" in b.label)
    del2.click().run(timeout=20)
    assert len(cs.list_chats("text_main", db_path=test_chat)) == 1

    # 5. Switch session to video_footage1 -> shows only that session's chats (0 initially)
    session_box = at2.sidebar.selectbox[0]
    video_opt = next((o for o in session_box.options if "footage1" in o), None)
    if video_opt is not None:
        session_box.set_value(video_opt).run(timeout=30)
        assert not at2.exception
        assert len(at2.tabs[2].chat_message) == 0

    assert _sha256(db_path) == before_hash


def test_app_ingest_custom_scenario_does_not_touch_demo_db(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db_path = Path("data/demo.db")
    if not db_path.exists():
        pytest.skip("data/demo.db not built; run scripts/build_demo_db.py")

    _patch_chat_db(monkeypatch, tmp_path)
    before_hash = _sha256(db_path)
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    assert not at.exception

    run_btn = next(b for b in at.sidebar.button if "Run JSON" in b.label)
    run_btn.click().run(timeout=30)
    assert not at.exception
    assert _sha256(db_path) == before_hash
    at.run(timeout=30)
    assert not at.exception
    assert int(at.tabs[0].metric[0].value) == 2
