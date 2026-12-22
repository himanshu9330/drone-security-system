"""Persistent session registry, job ownership, and alert-ack SQLite store (outside read-only demo.db)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import sqlite3
from typing import Optional

from droneguard.db import connect


DEFAULT_STATE_DB_PATH = Path("data/app_state.db")
DEFAULT_DEMO_DB_PATH = Path("data/demo.db")
DEFAULT_UPLOADS_DIR = Path("data/uploads")


def _connect_state(db_path: Path = DEFAULT_STATE_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS uploaded_sessions (
            session_id TEXT PRIMARY KEY,
            visitor_id TEXT NOT NULL DEFAULT '',
            db_path TEXT NOT NULL,
            source_type TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(uploaded_sessions)").fetchall()}
    if "visitor_id" not in cols:
        conn.execute("ALTER TABLE uploaded_sessions ADD COLUMN visitor_id TEXT NOT NULL DEFAULT ''")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS job_owners (
            job_id TEXT PRIMARY KEY,
            visitor_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS visitor_alert_acks (
            visitor_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            alert_id TEXT NOT NULL,
            acknowledged INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (visitor_id, session_id, alert_id)
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS visitor_daily_uploads (
            date_pt TEXT NOT NULL,
            visitor_id TEXT NOT NULL,
            upload_count INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (date_pt, visitor_id)
        );
        """
    )
    conn.commit()
    return conn


def reserve_visitor_daily_upload(
    visitor_id: str,
    max_per_day: int,
    date_pt: str,
    state_db: Path = DEFAULT_STATE_DB_PATH,
) -> bool:
    """Enforce per-visitor daily upload cap so one visitor cannot exhaust shared quota."""
    if max_per_day <= 0:
        return True
    conn = _connect_state(state_db)
    try:
        row = conn.execute(
            "SELECT upload_count FROM visitor_daily_uploads WHERE date_pt = ? AND visitor_id = ?",
            (date_pt, visitor_id),
        ).fetchone()
        cnt = int(row["upload_count"]) if row else 0
        if cnt >= max_per_day:
            return False
        conn.execute(
            """
            INSERT INTO visitor_daily_uploads(date_pt, visitor_id, upload_count)
            VALUES (?, ?, ?)
            ON CONFLICT(date_pt, visitor_id) DO UPDATE SET upload_count = excluded.upload_count
            """,
            (date_pt, visitor_id, cnt + 1),
        )
        conn.commit()
        return True
    finally:
        conn.close()


def register_uploaded_session(
    session_id: str,
    db_path: str | Path,
    source_type: str,
    visitor_id: str = "",
    state_db: Path = DEFAULT_STATE_DB_PATH,
) -> None:
    """Persist an uploaded session's DB path and owner so it survives backend restarts."""
    now = datetime.now(timezone.utc).isoformat()
    conn = _connect_state(state_db)
    try:
        conn.execute(
            """
            INSERT INTO uploaded_sessions(session_id, visitor_id, db_path, source_type, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                visitor_id = excluded.visitor_id,
                db_path = excluded.db_path,
                source_type = excluded.source_type,
                created_at = excluded.created_at
            """,
            (session_id, visitor_id, str(Path(db_path).resolve()), source_type, now),
        )
        conn.commit()
    finally:
        conn.close()


def list_uploaded_sessions(
    visitor_id: Optional[str] = None,
    state_db: Path = DEFAULT_STATE_DB_PATH,
) -> list[dict[str, str]]:
    """Return registered uploaded sessions owned by visitor_id whose DB files exist."""
    conn = _connect_state(state_db)
    try:
        if visitor_id is None:
            rows = conn.execute(
                "SELECT session_id, visitor_id, db_path, source_type, created_at "
                "FROM uploaded_sessions ORDER BY created_at DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT session_id, visitor_id, db_path, source_type, created_at "
                "FROM uploaded_sessions WHERE visitor_id = ? ORDER BY created_at DESC",
                (visitor_id,),
            ).fetchall()
        return [dict(r) for r in rows if Path(r["db_path"]).exists()]
    finally:
        conn.close()


def delete_uploaded_session(
    session_id: str,
    visitor_id: str,
    uploads_dir: Optional[Path] = None,
    state_db: Path = DEFAULT_STATE_DB_PATH,
) -> bool:
    """Delete an uploaded session if owned by visitor_id. Returns True if deleted."""
    conn = _connect_state(state_db)
    try:
        row = conn.execute(
            "SELECT db_path, visitor_id FROM uploaded_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if not row or str(row["visitor_id"]) != visitor_id:
            return False
        conn.execute(
            "DELETE FROM uploaded_sessions WHERE session_id = ? AND visitor_id = ?",
            (session_id, visitor_id),
        )
        conn.execute(
            "DELETE FROM visitor_alert_acks WHERE session_id = ? AND visitor_id = ?",
            (session_id, visitor_id),
        )
        conn.commit()
        db_file = Path(str(row["db_path"]))
        if uploads_dir is not None:
            try:
                if db_file.exists() and db_file.resolve().is_relative_to(uploads_dir.resolve()):
                    db_file.unlink(missing_ok=True)
            except Exception:
                pass
        return True
    finally:
        conn.close()


def resolve_session_db(
    session_id: str,
    visitor_id: Optional[str] = None,
    demo_db: Path = DEFAULT_DEMO_DB_PATH,
    state_db: Path = DEFAULT_STATE_DB_PATH,
) -> Optional[Path]:
    """Resolve the SQLite DB path for session_id, enforcing visitor ownership for uploads."""
    conn = _connect_state(state_db)
    try:
        row = conn.execute(
            "SELECT db_path, visitor_id FROM uploaded_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row:
            owner = str(row["visitor_id"] or "")
            if visitor_id is not None and owner != visitor_id:
                return None
            if Path(row["db_path"]).exists():
                return Path(row["db_path"])
            return None
    finally:
        conn.close()
    if demo_db.exists():
        c = connect(demo_db, read_only=True)
        try:
            hit = c.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            if hit:
                return demo_db
        finally:
            c.close()
    return None


def register_job_owner(
    job_id: str,
    visitor_id: str,
    session_id: str,
    state_db: Path = DEFAULT_STATE_DB_PATH,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    conn = _connect_state(state_db)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO job_owners(job_id, visitor_id, session_id, created_at) VALUES (?, ?, ?, ?)",
            (job_id, visitor_id, session_id, now),
        )
        conn.commit()
    finally:
        conn.close()


def is_job_owned_by(
    job_id: str,
    visitor_id: str,
    state_db: Path = DEFAULT_STATE_DB_PATH,
) -> bool:
    conn = _connect_state(state_db)
    try:
        row = conn.execute(
            "SELECT visitor_id FROM job_owners WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        return bool(row and str(row["visitor_id"]) == visitor_id)
    finally:
        conn.close()


def set_alert_ack(
    session_id: str,
    alert_id: str,
    acknowledged: bool,
    visitor_id: str = "",
    state_db: Path = DEFAULT_STATE_DB_PATH,
) -> bool:
    now = datetime.now(timezone.utc).isoformat()
    conn = _connect_state(state_db)
    try:
        conn.execute(
            """
            INSERT INTO visitor_alert_acks(visitor_id, session_id, alert_id, acknowledged, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(visitor_id, session_id, alert_id) DO UPDATE SET
                acknowledged = excluded.acknowledged,
                updated_at = excluded.updated_at
            """,
            (visitor_id, session_id, alert_id, 1 if acknowledged else 0, now),
        )
        conn.commit()
        return acknowledged
    finally:
        conn.close()


def get_alert_acks(
    session_id: str,
    visitor_id: str = "",
    state_db: Path = DEFAULT_STATE_DB_PATH,
) -> dict[str, bool]:
    conn = _connect_state(state_db)
    try:
        rows = conn.execute(
            "SELECT alert_id, acknowledged FROM visitor_alert_acks WHERE visitor_id = ? AND session_id = ?",
            (visitor_id, session_id),
        ).fetchall()
        return {str(r["alert_id"]): bool(r["acknowledged"]) for r in rows}
    finally:
        conn.close()


def cleanup_expired_uploads(
    ttl_hours: float = 24.0,
    uploads_dir: Optional[Path] = None,
    state_db: Path = DEFAULT_STATE_DB_PATH,
) -> int:
    """Delete uploaded sessions older than ttl_hours along with their DBs and frame folders."""
    if ttl_hours <= 0:
        return 0
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=ttl_hours)).isoformat()
    conn = _connect_state(state_db)
    removed = 0
    try:
        rows = conn.execute(
            "SELECT session_id, visitor_id, db_path FROM uploaded_sessions WHERE created_at < ?",
            (cutoff,),
        ).fetchall()
        for r in rows:
            sid = str(r["session_id"])
            vid = str(r["visitor_id"] or "")
            db_file = Path(str(r["db_path"]))
            conn.execute(
                "DELETE FROM uploaded_sessions WHERE session_id = ? AND visitor_id = ?",
                (sid, vid),
            )
            conn.execute(
                "DELETE FROM visitor_alert_acks WHERE session_id = ? AND visitor_id = ?",
                (sid, vid),
            )
            if uploads_dir is not None:
                try:
                    if db_file.exists() and db_file.resolve().is_relative_to(uploads_dir.resolve()):
                        db_file.unlink(missing_ok=True)
                    frames_dir = uploads_dir / "frames" / sid
                    if frames_dir.exists() and frames_dir.resolve().is_relative_to(uploads_dir.resolve()):
                        shutil.rmtree(frames_dir, ignore_errors=True)
                except Exception:
                    pass
            removed += 1
        conn.commit()
        return removed
    finally:
        conn.close()
