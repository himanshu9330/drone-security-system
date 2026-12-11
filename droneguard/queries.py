"""Read-only parameterized queries over the DroneGuard SQLite index."""

from __future__ import annotations

import re
import sqlite3
from typing import Any, Optional

from droneguard.timeutil import parse_ts


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


def _ts_to_epoch(ts: str) -> float:
    return parse_ts(ts).timestamp()


def frames_between(
    conn: sqlite3.Connection,
    session_id: str,
    start_ts: str,
    end_ts: str,
) -> list[dict[str, Any]]:
    """Return frames in [start_ts, end_ts) (inclusive start, exclusive end)."""
    start_epoch = _ts_to_epoch(start_ts)
    end_epoch = _ts_to_epoch(end_ts)
    cur = conn.execute(
        """
        SELECT *
        FROM frames
        WHERE session_id = ? AND ts_epoch >= ? AND ts_epoch < ?
        ORDER BY ts_epoch ASC, frame_id ASC
        """,
        (session_id, start_epoch, end_epoch),
    )
    return _rows_to_dicts(cur.fetchall())


def frames_with_object(
    conn: sqlite3.Connection,
    session_id: str,
    label: Optional[str] = None,
    color: Optional[str] = None,
    make_model: Optional[str] = None,
    zone: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Return distinct frames containing at least one matching detection."""
    clauses = ["f.session_id = ?"]
    params: list[Any] = [session_id]

    if label is not None:
        clauses.append("LOWER(d.label) = LOWER(?)")
        params.append(label)
    if color is not None:
        clauses.append("LOWER(d.color) = LOWER(?)")
        params.append(color)
    if make_model is not None:
        clauses.append("LOWER(d.make_model) = LOWER(?)")
        params.append(make_model)
    if zone is not None:
        clauses.append("LOWER(d.zone) = LOWER(?)")
        params.append(zone)

    where_sql = " AND ".join(clauses)
    cur = conn.execute(
        f"""
        SELECT DISTINCT f.*
        FROM frames f
        JOIN detections d
          ON f.session_id = d.session_id AND f.frame_id = d.frame_id
        WHERE {where_sql}
        ORDER BY f.ts_epoch ASC, f.frame_id ASC
        """,
        tuple(params),
    )
    return _rows_to_dicts(cur.fetchall())


def events_for_object(
    conn: sqlite3.Connection,
    session_id: str,
    label: Optional[str] = None,
    color: Optional[str] = None,
    make_model: Optional[str] = None,
    zone: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Return events matching optional label, color, make_model, and zone filters."""
    clauses = ["e.session_id = ?"]
    params: list[Any] = [session_id]

    if label is not None:
        clauses.append("LOWER(e.label) = LOWER(?)")
        params.append(label)
    if color is not None:
        clauses.append("LOWER(ent.color) = LOWER(?)")
        params.append(color)
    if make_model is not None:
        clauses.append("LOWER(ent.make_model) = LOWER(?)")
        params.append(make_model)
    if zone is not None:
        clauses.append("LOWER(e.zone) = LOWER(?)")
        params.append(zone)

    where_sql = " AND ".join(clauses)
    cur = conn.execute(
        f"""
        SELECT e.*, ent.color AS entity_color, ent.make_model AS entity_make_model
        FROM events e
        LEFT JOIN entities ent
          ON e.entity_id = ent.entity_id AND e.session_id = ent.session_id
        WHERE {where_sql}
        ORDER BY e.start_ts ASC, e.event_id ASC
        """,
        tuple(params),
    )
    return _rows_to_dicts(cur.fetchall())


def entity_entry_counts(conn: sqlite3.Connection, session_id: str) -> list[dict[str, Any]]:
    """Return tracked entities and their entry counts for a session."""
    cur = conn.execute(
        """
        SELECT entity_id, signature, label, color, make_model, first_seen, last_seen, entry_count
        FROM entities
        WHERE session_id = ?
        ORDER BY entry_count DESC, entity_id ASC
        """,
        (session_id,),
    )
    return _rows_to_dicts(cur.fetchall())


def alerts(
    conn: sqlite3.Connection,
    session_id: str,
    severity: Optional[str] = None,
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Return alerts for a session filtered by optional severity and [start_ts, end_ts)."""
    clauses = ["session_id = ?"]
    params: list[Any] = [session_id]

    if severity is not None:
        clauses.append("LOWER(severity) = LOWER(?)")
        params.append(severity)
    if start_ts is not None:
        clauses.append("ts >= ?")
        params.append(start_ts)
    if end_ts is not None:
        clauses.append("ts < ?")
        params.append(end_ts)

    where_sql = " AND ".join(clauses)
    cur = conn.execute(
        f"""
        SELECT *
        FROM alerts
        WHERE {where_sql}
        ORDER BY ts ASC, alert_id ASC
        """,
        tuple(params),
    )
    return _rows_to_dicts(cur.fetchall())


def _sanitize_fts_query(query: str) -> str:
    """Escape an arbitrary user query into safe double-quoted FTS5 terms."""
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    if not tokens:
        return ""
    return " ".join(f'"{tok}"' for tok in tokens)


def search_text(
    conn: sqlite3.Connection,
    session_id: str,
    query: str,
) -> list[dict[str, Any]]:
    """Full-text search across frame descriptions and detected labels."""
    fts_query = _sanitize_fts_query(query)
    if not fts_query:
        return []

    cur = conn.execute(
        """
        SELECT f.*
        FROM frames_fts fts
        JOIN frames f
          ON f.frame_id = fts.frame_id
        WHERE f.session_id = ? AND frames_fts MATCH ?
        ORDER BY f.ts_epoch ASC, f.frame_id ASC
        """,
        (session_id, fts_query),
    )
    return _rows_to_dicts(cur.fetchall())


def object_inventory(conn: sqlite3.Connection, session_id: str) -> list[dict[str, Any]]:
    """Return distinct (label, color, make_model) sightings with first/last seen."""
    cur = conn.execute(
        """
        SELECT
            d.label,
            d.color,
            d.make_model,
            MIN(f.ts) AS first_seen,
            MAX(f.ts) AS last_seen,
            COUNT(*) AS sightings
        FROM detections d
        JOIN frames f
          ON d.session_id = f.session_id AND d.frame_id = f.frame_id
        WHERE d.session_id = ?
        GROUP BY d.label, d.color, d.make_model
        ORDER BY sightings DESC, d.label ASC
        """,
        (session_id,),
    )
    return _rows_to_dicts(cur.fetchall())


def session_stats(conn: sqlite3.Connection, session_id: str) -> dict[str, Any]:
    """Return frame, detection, event, and severity-grouped alert counts."""
    frame_count = conn.execute(
        "SELECT COUNT(*) FROM frames WHERE session_id = ?",
        (session_id,),
    ).fetchone()[0]
    detection_count = conn.execute(
        "SELECT COUNT(*) FROM detections WHERE session_id = ?",
        (session_id,),
    ).fetchone()[0]
    event_count = conn.execute(
        "SELECT COUNT(*) FROM events WHERE session_id = ?",
        (session_id,),
    ).fetchone()[0]

    severity_rows = conn.execute(
        """
        SELECT severity, COUNT(*) AS cnt
        FROM alerts
        WHERE session_id = ?
        GROUP BY severity
        """,
        (session_id,),
    ).fetchall()

    alert_counts: dict[str, int] = {"low": 0, "medium": 0, "high": 0, "critical": 0}
    for row in severity_rows:
        alert_counts[row["severity"]] = row["cnt"]

    return {
        "session_id": session_id,
        "frame_count": frame_count,
        "detection_count": detection_count,
        "event_count": event_count,
        "alert_counts": alert_counts,
        "total_alerts": sum(alert_counts.values()),
    }


def session_detections(conn: sqlite3.Connection, session_id: str) -> list[dict[str, Any]]:
    """Return all detections with frame timestamps for a session in chronological order."""
    cur = conn.execute(
        """
        SELECT d.*, f.ts
        FROM detections d
        JOIN frames f
          ON d.session_id = f.session_id AND d.frame_id = f.frame_id
        WHERE d.session_id = ?
        ORDER BY f.ts_epoch ASC, d.id ASC
        """,
        (session_id,),
    )
    return _rows_to_dicts(cur.fetchall())


def session_events(conn: sqlite3.Connection, session_id: str) -> list[dict[str, Any]]:
    """Return all presence events for a session with entity metadata."""
    cur = conn.execute(
        """
        SELECT e.*, ent.color AS entity_color, ent.make_model AS entity_make_model
        FROM events e
        LEFT JOIN entities ent
          ON e.entity_id = ent.entity_id AND e.session_id = ent.session_id
        WHERE e.session_id = ?
        ORDER BY e.start_ts ASC, e.event_id ASC
        """,
        (session_id,),
    )
    return _rows_to_dicts(cur.fetchall())


def list_sessions(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return available sessions with source_type and creation timestamp."""
    cur = conn.execute(
        """
        SELECT session_id, source_type, created_at, notes
        FROM sessions
        ORDER BY created_at DESC, session_id ASC
        """
    )
    return _rows_to_dicts(cur.fetchall())
