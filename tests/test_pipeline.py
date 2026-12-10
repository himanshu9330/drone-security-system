"""Tests for Phase 6 end-to-end pipeline, CLI scripts, and emergency scenario."""

from __future__ import annotations

from pathlib import Path

from droneguard import queries
from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import process_observations
from droneguard.text_parser import parse_scenario
from scripts.evaluate import evaluate_scenario
from scripts.run_scenario import main as run_scenario_main


def test_emergency_scenario_end_to_end_and_idempotency(tmp_path: Path) -> None:
    zones_cfg = load_zones_config()
    rules_cfg = load_rules_config()
    observations = parse_scenario("data/scenario_emergency.json", zones_cfg)
    assert len(observations) == 10

    db_path = tmp_path / "test_emergency.db"
    conn = connect(db_path)
    init_schema(conn)

    res1 = process_observations(conn, "emergency", observations, rules_cfg, zones_cfg)
    assert res1.stats["frame_count"] == 10
    assert res1.stats["detection_count"] == 7
    assert res1.stats["total_alerts"] == 4

    # Running twice for the same session_id must not duplicate rows
    res2 = process_observations(conn, "emergency", observations, rules_cfg, zones_cfg)
    assert res2.stats["frame_count"] == 10
    assert res2.stats["detection_count"] == 7
    assert res2.stats["total_alerts"] == 4

    # Query checks on the indexed DB
    truck_frames = queries.frames_with_object(conn, "emergency", label="truck")
    assert [f["frame_id"] for f in truck_frames] == ["E001"]

    truck_events = queries.events_for_object(conn, "emergency", label="truck")
    assert len(truck_events) == 1
    assert truck_events[0]["zone"] == "back_yard"

    # Inclusive start (14:00:00), exclusive end (14:01:30) -> E006, E007, E008
    ranged = queries.frames_between(
        conn, "emergency", "2026-12-10T14:00:00", "2026-12-10T14:01:30"
    )
    assert [f["frame_id"] for f in ranged] == ["E006", "E007", "E008"]
    conn.close()


def test_evaluate_emergency_scenario_perfect_score() -> None:
    precision, recall, missing, unexpected = evaluate_scenario(
        "data/scenario_emergency.json",
        "data/expected_emergency.json",
    )
    assert missing == []
    assert unexpected == []
    assert precision == 1.0
    assert recall == 1.0


def test_corrupt_frame_line_yields_warning_and_rest_processes(tmp_path: Path) -> None:
    scenario_file = tmp_path / "corrupt.json"
    scenario_file.write_text(
        """{
  "scenario_id": "corrupt_test",
  "date": "2026-12-10",
  "frames": [
    {"frame_id": "C001", "time": "12:00:00", "text": "zzzzz blorp glorp"},
    {"frame_id": "C002", "time": "12:01:00", "text": "person in red jacket at back yard"},
    {"frame_id": "C003", "time": "12:01:15", "text": "person in red jacket at back yard"}
  ]
}""",
        encoding="utf-8",
    )
    zones_cfg = load_zones_config()
    rules_cfg = load_rules_config()
    observations = parse_scenario(scenario_file, zones_cfg)

    conn = connect(":memory:")
    init_schema(conn)
    result = process_observations(conn, "corrupt_test", observations, rules_cfg, zones_cfg)
    conn.close()

    assert result.stats["frame_count"] == 3
    assert len(result.warnings) == 1
    assert "blorp" in result.warnings[0]
    assert len(result.alerts) == 1
    assert result.alerts[0].rule_id == "restricted_zone"


def test_run_scenario_cli(tmp_path: Path) -> None:
    db_path = tmp_path / "cli.db"
    rc = run_scenario_main(
        ["--scenario", "data/scenario_emergency.json", "--db", str(db_path)]
    )
    assert rc == 0
    assert db_path.exists()
