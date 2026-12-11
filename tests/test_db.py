"""Tests for Phase 3 SQLite schema, read-only connections, and parameterized queries."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import pytest

from droneguard import queries
from droneguard.db import connect, init_schema, reset_session, transaction
from droneguard.timeutil import parse_ts


def _seed_sample_db(conn: sqlite3.Connection) -> None:
    init_schema(conn)
    with transaction(conn):
        conn.execute(
            "INSERT INTO sessions(session_id, source_type, created_at, notes) VALUES (?, ?, ?, ?)",
            ("s1", "text", "2026-12-10T00:00:00", "test session"),
        )
        frames = [
            ("F001", "s1", "2026-12-10T00:00:00", "person in black hoodie at main gate"),
            ("F002", "s1", "2026-12-10T00:01:00", "blue Ford F-150 truck on driveway"),
            ("F003", "s1", "2026-12-10T00:02:00", "white car near garage"),
        ]
        for fid, sid, ts, desc in frames:
            conn.execute(
                """
                INSERT INTO frames(frame_id, session_id, ts, ts_epoch, source_type, description)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (fid, sid, ts, parse_ts(ts).timestamp(), "text", desc),
            )

        conn.execute(
            "INSERT INTO entities(entity_id, session_id, signature, label, color, make_model, first_seen, last_seen, entry_count) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("ent_1", "s1", "person|black|-", "person", "black", None, "2026-12-10T00:00:00", "2026-12-10T00:00:00", 1),
        )
        conn.execute(
            "INSERT INTO entities(entity_id, session_id, signature, label, color, make_model, first_seen, last_seen, entry_count) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("ent_2", "s1", "truck|blue|ford f150", "truck", "blue", "Ford F150", "2026-12-10T00:01:00", "2026-12-10T00:01:00", 2),
        )

        conn.execute(
            "INSERT INTO detections(session_id, frame_id, label, color, make_model, zone, entity_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("s1", "F001", "person", "black", None, "main_gate", "ent_1"),
        )
        conn.execute(
            "INSERT INTO detections(session_id, frame_id, label, color, make_model, zone, entity_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("s1", "F002", "truck", "blue", "Ford F150", "driveway", "ent_2"),
        )
        conn.execute(
            "INSERT INTO detections(session_id, frame_id, label, color, make_model, zone, entity_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("s1", "F003", "car", "white", None, "garage", None),
        )

        conn.execute(
            "INSERT INTO events(event_id, session_id, event_type, entity_id, label, zone, start_ts, end_ts, dwell_s, is_entry, frame_ids_json, summary) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("ev_1", "s1", "presence", "ent_2", "truck", "driveway", "2026-12-10T00:01:00", "2026-12-10T00:01:00", 0.0, 1, '["F002"]', "Blue Ford F150 in driveway"),
        )
        conn.execute(
            "INSERT INTO alerts(alert_id, session_id, rule_id, severity, message, ts, zone, entity_id, frame_ids_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("al_1", "s1", "night_presence", "high", "Person at main gate", "2026-12-10T00:00:00", "main_gate", "ent_1", '["F001"]'),
        )

        conn.execute(
            "INSERT INTO frames_fts(frame_id, description, labels_text) VALUES (?, ?, ?)",
            ("F001", "person in black hoodie at main gate", "person black"),
        )
        conn.execute(
            "INSERT INTO frames_fts(frame_id, description, labels_text) VALUES (?, ?, ?)",
            ("F002", "blue Ford F-150 truck on driveway", "truck blue Ford F150"),
        )
        conn.execute(
            "INSERT INTO frames_fts(frame_id, description, labels_text) VALUES (?, ?, ?)",
            ("F003", "white car near garage", "car white"),
        )


def test_queries_time_range_and_filters() -> None:
    conn = connect(":memory:")
    try:
        _seed_sample_db(conn)

        # Inclusive start, exclusive end: F001 (00:00:00) included, F002 (00:01:00) excluded
        ranged = queries.frames_between(conn, "s1", "2026-12-10T00:00:00", "2026-12-10T00:01:00")
        assert [f["frame_id"] for f in ranged] == ["F001"]

        by_label = queries.frames_with_object(conn, "s1", label="truck")
        assert [f["frame_id"] for f in by_label] == ["F002"]

        by_color = queries.frames_with_object(conn, "s1", color="black")
        assert [f["frame_id"] for f in by_color] == ["F001"]

        combined = queries.frames_with_object(conn, "s1", label="truck", color="blue", zone="driveway")
        assert [f["frame_id"] for f in combined] == ["F002"]

        truck_events = queries.events_for_object(conn, "s1", label="truck", color="blue")
        assert len(truck_events) == 1
        assert truck_events[0]["event_id"] == "ev_1"

        counts = queries.entity_entry_counts(conn, "s1")
        assert counts[0]["entity_id"] == "ent_2"
        assert counts[0]["entry_count"] == 2

        inv = queries.object_inventory(conn, "s1")
        assert len(inv) == 3

        stats = queries.session_stats(conn, "s1")
        assert stats["frame_count"] == 3
        assert stats["detection_count"] == 3
        assert stats["event_count"] == 1
        assert stats["alert_counts"]["high"] == 1
    finally:
        conn.close()


def test_fts_search_with_quotes_and_hyphen() -> None:
    conn = connect(":memory:")
    try:
        _seed_sample_db(conn)

        hits = queries.search_text(conn, "s1", '"F-150" truck')
        assert [h["frame_id"] for h in hits] == ["F002"]

        # Punctuation-only query returns [] cleanly
        assert queries.search_text(conn, "s1", '--- "" ***') == []
    finally:
        conn.close()


def test_read_only_connection_refuses_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "ro_test.db"
    rw_conn = connect(db_path)
    _seed_sample_db(rw_conn)
    rw_conn.close()

    ro_conn = connect(db_path, read_only=True)
    with pytest.raises(sqlite3.OperationalError):
        ro_conn.execute(
            "INSERT INTO sessions(session_id, source_type, created_at) VALUES (?, ?, ?)",
            ("s2", "text", "2026-12-10T01:00:00"),
        )
    ro_conn.close()


def test_sql_injection_and_empty_results() -> None:
    conn = connect(":memory:")
    try:
        _seed_sample_db(conn)

        evil = "truck' OR '1'='1'; DROP TABLE frames; --"
        assert queries.frames_with_object(conn, "s1", label=evil) == []
        assert queries.alerts(conn, "s1", severity=evil) == []

        # Verify frames table is intact
        assert queries.session_stats(conn, "s1")["frame_count"] == 3

        # Empty session returns [] without errors
        assert queries.frames_with_object(conn, "nonexistent") == []
        assert queries.events_for_object(conn, "nonexistent") == []
        assert queries.alerts(conn, "nonexistent") == []
    finally:
        conn.close()


def test_reset_session() -> None:
    conn = connect(":memory:")
    try:
        _seed_sample_db(conn)
        reset_session(conn, "s1")
        stats = queries.session_stats(conn, "s1")
        assert stats["frame_count"] == 0
        assert stats["detection_count"] == 0
        assert stats["event_count"] == 0
        assert stats["total_alerts"] == 0
    finally:
        conn.close()


def test_list_sessions() -> None:
    conn = connect(":memory:")
    try:
        _seed_sample_db(conn)
        rows = queries.list_sessions(conn)
        assert len(rows) == 1
        assert rows[0]["session_id"] == "s1"
        assert rows[0]["source_type"] == "text"
    finally:
        conn.close()
