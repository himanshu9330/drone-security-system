"""Thread-safe persistent SQLite store for chats, messages, and session facts."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterator, Optional
import uuid

DEFAULT_CHAT_DB_PATH = Path("data/chat.db")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    session_id TEXT NOT NULL,
    created_at TEXT,
    updated_at TEXT,
    summary TEXT DEFAULT '',
    pinned INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role TEXT CHECK(role IN ('user', 'assistant')),
    content TEXT,
    cited_frames TEXT DEFAULT '[]',
    intent TEXT,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    key TEXT,
    value TEXT,
    evidence TEXT DEFAULT '[]',
    source_chat_id TEXT,
    created_at TEXT,
    UNIQUE(session_id, key)
);
CREATE INDEX IF NOT EXISTS idx_chats_session_updated ON chats(session_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_chat_id ON messages(chat_id, id);
"""


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="microseconds")


def _auto_title(content: str) -> str:
    cleaned = " ".join(re.sub(r"[^\w\s]", "", content).split())
    return (cleaned.capitalize()[:40].rstrip() or "New chat") if cleaned else "New chat"


@contextmanager
def _conn_ctx(db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a fresh WAL + FK SQLite connection per call and close it afterwards."""
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(_SCHEMA_SQL)
        conn.commit()
        yield conn
    finally:
        conn.close()


def create_chat(session_id: str, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> str:
    cid, now = f"chat_{uuid.uuid4().hex[:12]}", _now_iso()
    with _conn_ctx(db_path) as conn:
        conn.execute(
            "INSERT INTO chats(id, title, session_id, created_at, updated_at, summary, pinned) VALUES (?, ?, ?, ?, ?, '', 0)",
            (cid, "New chat", session_id, now, now),
        )
        conn.commit()
    return cid


def list_chats(session_id: str, limit: int = 50, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> list[dict[str, Any]]:
    with _conn_ctx(db_path) as conn:
        rows = conn.execute(
            "SELECT id, title, session_id, created_at, updated_at, summary, pinned "
            "FROM chats WHERE session_id = ? ORDER BY pinned DESC, updated_at DESC, rowid DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def get_chat(chat_id: str, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> Optional[dict[str, Any]]:
    with _conn_ctx(db_path) as conn:
        row = conn.execute(
            "SELECT id, title, session_id, created_at, updated_at, summary, pinned FROM chats WHERE id = ?",
            (chat_id,),
        ).fetchone()
        return dict(row) if row is not None else None


def get_messages(chat_id: str, limit: Optional[int] = None, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> list[dict[str, Any]]:
    with _conn_ctx(db_path) as conn:
        if limit is not None:
            rows = list(reversed(conn.execute(
                "SELECT id, chat_id, role, content, cited_frames, intent, created_at "
                "FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
                (chat_id, limit),
            ).fetchall()))
        else:
            rows = conn.execute(
                "SELECT id, chat_id, role, content, cited_frames, intent, created_at "
                "FROM messages WHERE chat_id = ? ORDER BY id ASC",
                (chat_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            try:
                item["cited_frames"] = json.loads(item.get("cited_frames") or "[]")
            except Exception:
                item["cited_frames"] = []
            out.append(item)
        return out


def add_message(
    chat_id: str,
    role: str,
    content: str,
    cited_frames: Optional[list[str]] = None,
    intent: Optional[str] = None,
    db_path: str | Path = DEFAULT_CHAT_DB_PATH,
) -> int:
    truncated, now = (content or "")[:4000], _now_iso()
    with _conn_ctx(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO messages(chat_id, role, content, cited_frames, intent, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (chat_id, role, truncated, json.dumps(cited_frames or []), intent, now),
        )
        if role == "user":
            chat_row = conn.execute("SELECT title FROM chats WHERE id = ?", (chat_id,)).fetchone()
            cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM messages WHERE chat_id = ? AND role = 'user'", (chat_id,)).fetchone()
            if chat_row is not None and cnt_row is not None and int(cnt_row["cnt"]) == 1 and chat_row["title"] == "New chat":
                conn.execute("UPDATE chats SET title = ? WHERE id = ?", (_auto_title(truncated), chat_id))
        conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
        conn.commit()
        return int(cur.lastrowid or 0)


def rename_chat(chat_id: str, title: str, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> None:
    with _conn_ctx(db_path) as conn:
        conn.execute("UPDATE chats SET title = ?, updated_at = ? WHERE id = ?", (title.strip()[:80] or "New chat", _now_iso(), chat_id))
        conn.commit()


def pin_chat(chat_id: str, pinned: bool = True, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> None:
    with _conn_ctx(db_path) as conn:
        conn.execute("UPDATE chats SET pinned = ? WHERE id = ?", (1 if pinned else 0, chat_id))
        conn.commit()


def delete_chat(chat_id: str, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> None:
    with _conn_ctx(db_path) as conn:
        conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        conn.commit()


def set_summary(chat_id: str, summary: str, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> None:
    with _conn_ctx(db_path) as conn:
        conn.execute("UPDATE chats SET summary = ?, updated_at = ? WHERE id = ?", (summary, _now_iso(), chat_id))
        conn.commit()


def upsert_fact(
    session_id: str,
    key: str,
    value: str,
    evidence: Optional[list[str]] = None,
    source_chat_id: Optional[str] = None,
    db_path: str | Path = DEFAULT_CHAT_DB_PATH,
) -> None:
    with _conn_ctx(db_path) as conn:
        conn.execute(
            "INSERT INTO facts(session_id, key, value, evidence, source_chat_id, created_at) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(session_id, key) DO UPDATE SET value = excluded.value, evidence = excluded.evidence, "
            "source_chat_id = excluded.source_chat_id, created_at = excluded.created_at",
            (session_id, key, value, json.dumps(evidence or []), source_chat_id, _now_iso()),
        )
        conn.commit()


def list_facts(session_id: str, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> list[dict[str, Any]]:
    with _conn_ctx(db_path) as conn:
        rows = conn.execute(
            "SELECT id, session_id, key, value, evidence, source_chat_id, created_at FROM facts WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["evidence"] = json.loads(d.get("evidence") or "[]")
            except Exception:
                d["evidence"] = []
            out.append(d)
        return out


def delete_fact(fact_id: int, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> None:
    with _conn_ctx(db_path) as conn:
        conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        conn.commit()


def clear_facts(session_id: str, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> None:
    with _conn_ctx(db_path) as conn:
        conn.execute("DELETE FROM facts WHERE session_id = ?", (session_id,))
        conn.commit()


def clear_all_chats(session_id: Optional[str] = None, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> None:
    with _conn_ctx(db_path) as conn:
        if session_id is None:
            conn.execute("DELETE FROM chats")
        else:
            conn.execute("DELETE FROM chats WHERE session_id = ?", (session_id,))
        conn.commit()


def export_markdown(chat_id: str, db_path: str | Path = DEFAULT_CHAT_DB_PATH) -> str:
    chat = get_chat(chat_id, db_path=db_path)
    if chat is None:
        return ""
    msgs = get_messages(chat_id, db_path=db_path)
    lines = [f"# {chat['title']}", f"- Session: `{chat['session_id']}`", ""]
    if chat.get("summary"):
        lines.extend([f"**Summary:** {chat['summary']}", ""])
    for m in msgs:
        role_lbl = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"**{role_lbl}:** {m['content']}")
        if m.get("cited_frames"):
            lines.append(f"_Frames: {', '.join(m['cited_frames'])}_")
        lines.append("")
    return "\n".join(lines)
