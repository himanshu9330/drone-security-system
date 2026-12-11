"""SQLite storage layer for DroneGuard using parameterized queries only."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS frames (
    frame_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    ts_epoch REAL NOT NULL,
    source_type TEXT NOT NULL,
    image_path TEXT,
    description TEXT NOT NULL DEFAULT '',
    lat REAL,
    lon REAL,
    altitude_m REAL,
    battery_pct REAL,
    location TEXT,
    status TEXT,
    lighting TEXT,
    warnings TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (session_id, frame_id),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    label TEXT NOT NULL,
    subtype TEXT,
    color TEXT,
    make_model TEXT,
    track_id INTEGER,
    confidence REAL NOT NULL DEFAULT 1.0,
    zone TEXT NOT NULL DEFAULT 'unknown',
    activity TEXT,
    description TEXT,
    adjacent_to_vehicle INTEGER NOT NULL DEFAULT 0,
    bbox_json TEXT,
    entity_id TEXT,
    FOREIGN KEY (session_id, frame_id) REFERENCES frames(session_id, frame_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    signature TEXT NOT NULL,
    label TEXT NOT NULL,
    color TEXT,
    color_confidence REAL,
    make_model TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    entry_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (session_id, entity_id),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    event_type TEXT NOT NULL DEFAULT 'presence',
    entity_id TEXT,
    label TEXT NOT NULL,
    zone TEXT NOT NULL,
    start_ts TEXT NOT NULL,
    end_ts TEXT NOT NULL,
    dwell_s REAL NOT NULL DEFAULT 0.0,
    is_entry INTEGER NOT NULL DEFAULT 0,
    frame_ids_json TEXT NOT NULL DEFAULT '[]',
    summary TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (session_id, event_id),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    ts TEXT NOT NULL,
    zone TEXT NOT NULL,
    entity_id TEXT,
    frame_ids_json TEXT NOT NULL DEFAULT '[]',
    recommendation TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    PRIMARY KEY (session_id, alert_id),
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
    frame_id,
    description,
    labels_text
);

CREATE INDEX IF NOT EXISTS idx_frames_ts_epoch ON frames(ts_epoch);
CREATE INDEX IF NOT EXISTS idx_detections_label ON detections(label);
CREATE INDEX IF NOT EXISTS idx_detections_zone ON detections(zone);
CREATE INDEX IF NOT EXISTS idx_events_label ON events(label);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
"""


def connect(path: str | Path, read_only: bool = False) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory and foreign keys enabled."""
    path_str = str(path)
    if read_only:
        if path_str == ":memory:":
            conn = sqlite3.connect(":memory:")
            conn.execute("PRAGMA query_only = ON;")
        else:
            resolved = Path(path).resolve().as_posix()
            conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)
    else:
        if path_str != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path_str, timeout=15.0)
        if path_str != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success and rolls back on error."""
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def _ensure_column(
    conn: sqlite3.Connection,
    table: str,
    column: str,
    col_def: str,
) -> None:
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")


def init_schema(conn: sqlite3.Connection) -> None:
    """Create all tables, FTS5 virtual table, and indexes if they do not exist."""
    with transaction(conn):
        conn.executescript(SCHEMA_SQL)
        _ensure_column(conn, "frames", "lighting", "TEXT")
        _ensure_column(conn, "detections", "description", "TEXT")
        _ensure_column(conn, "detections", "adjacent_to_vehicle", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "entities", "color_confidence", "REAL")
        _ensure_column(conn, "alerts", "recommendation", "TEXT NOT NULL DEFAULT ''")


def reset_session(conn: sqlite3.Connection, session_id: str) -> None:
    """Delete all indexed rows belonging to a session in a single transaction."""
    with transaction(conn):
        conn.execute(
            "DELETE FROM frames_fts WHERE frame_id IN (SELECT frame_id FROM frames WHERE session_id = ?)",
            (session_id,),
        )
        conn.execute("DELETE FROM alerts WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM events WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM entities WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM detections WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM frames WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
