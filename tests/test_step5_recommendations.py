"""Step 5 tests: config-driven recommendations and old-DB migration."""

from __future__ import annotations

from pathlib import Path
import sqlite3

from droneguard import queries
from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema, transaction
from droneguard.pipeline import process_observations
from droneguard.schema import Observation, ObservedObject, Telemetry
from scripts.evaluate import evaluate_scenario


def test_recommendations_filled_from_rules_yaml() -> None:
    rules = load_rules_config()
    zones = load_zones_config()
    p = ObservedObject(label="person", color="black", zone="back_yard")
    t = ObservedObject(label="truck", color="blue", make_model="Ford F150", zone="main_gate")

    observations = [
        Observation(
            observation_id="o1",
            session_id="rec",
            source_type="text",
            frame_id="F001",
            timestamp="2026-12-10T00:00:00",
            objects=[p],
            telemetry=Telemetry(
                timestamp="2026-12-10T00:00:00",
                lat=20.2961,
                lon=85.8245,
                altitude_m=150.0,
                battery_pct=15.0,
                location="back_yard",
                status="monitoring",
                heading_deg=90.0,
            ),
        ),
        Observation(
            observation_id="o2",
            session_id="rec",
            source_type="text",
            frame_id="F002",
            timestamp="2026-12-10T00:01:00",
            objects=[p],
        ),
        Observation(
            observation_id="o3",
            session_id="rec",
            source_type="text",
            frame_id="F003",
            timestamp="2026-12-10T12:00:00",
            objects=[t],
        ),
        Observation(
            observation_id="o4",
            session_id="rec",
            source_type="text",
            frame_id="F004",
            timestamp="2026-12-10T12:02:00",
            objects=[t],
        ),
    ]

    conn = connect(":memory:")
    try:
        init_schema(conn)
        res = process_observations(conn, "rec", observations, rules, zones)
        assert len(res.alerts) >= 4
        for al in res.alerts:
            assert al.recommendation.strip() != ""
            assert "{" not in al.recommendation
            assert "}" not in al.recommendation
    finally:
        conn.close()


def test_old_alerts_table_migration_adds_recommendation(tmp_path: Path) -> None:
    db_path = tmp_path / "old_schema.db"
    raw_conn = sqlite3.connect(db_path)
    raw_conn.executescript(
        """
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            source_type TEXT NOT NULL,
            created_at TEXT NOT NULL,
            notes TEXT
        );
        CREATE TABLE alerts (
            alert_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            rule_id TEXT NOT NULL,
            severity TEXT NOT NULL,
            message TEXT NOT NULL,
            ts TEXT NOT NULL,
            zone TEXT NOT NULL,
            entity_id TEXT,
            frame_ids_json TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'open',
            PRIMARY KEY (session_id, alert_id)
        );
        """
    )
    raw_conn.close()

    conn = connect(db_path)
    try:
        init_schema(conn)
        with transaction(conn):
            conn.execute(
                "INSERT INTO sessions(session_id, source_type, created_at) VALUES (?, ?, ?)",
                ("s_mig", "text", "2026-12-10T00:00:00"),
            )
            conn.execute(
                "INSERT INTO alerts(alert_id, session_id, rule_id, severity, message, ts, zone, recommendation) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("A1", "s_mig", "night_person", "high", "Person at gate", "2026-12-10T00:00:00", "main_gate", "Check gate"),
            )
        rows = queries.alerts(conn, "s_mig")
        assert len(rows) == 1
        assert rows[0]["recommendation"] == "Check gate"
    finally:
        conn.close()


def test_evaluate_emergency_unaffected_by_recommendations() -> None:
    prec, rec, missing, unexpected = evaluate_scenario(
        "data/scenario_emergency.json", "data/expected_emergency.json"
    )
    assert prec == 1.0 and rec == 1.0
    assert missing == [] and unexpected == []
