"""Step 6 tests: show_results.py CLI, fire/vehicle Q&A intents, and incident banner."""

from __future__ import annotations

from pathlib import Path

from droneguard.agent import run_agent
from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import process_observations
from droneguard.schema import Observation, ObservedObject
from scripts.show_results import main as show_results_main


def test_show_results_cli_and_qa_intents(tmp_path: Path, capsys) -> None:
    zones = load_zones_config()
    rules = load_rules_config()
    observations = [
        Observation(
            observation_id="obs_1",
            session_id="s6",
            source_type="video",
            frame_id="F001",
            timestamp="2026-12-10T12:00:00",
            objects=[
                ObservedObject(label="fire", zone="back_yard", confidence=0.9, source="vlm"),
                ObservedObject(label="truck", color="red", zone="driveway"),
                ObservedObject(label="person", color="black", zone="main_gate"),
            ],
            scene_description="House fire with red fire truck in driveway.",
        ),
        Observation(
            observation_id="obs_2",
            session_id="s6",
            source_type="video",
            frame_id="F002",
            timestamp="2026-12-10T12:00:10",
            objects=[
                ObservedObject(label="truck", color="red", zone="driveway"),
                ObservedObject(label="person", color="black", zone="main_gate"),
            ],
            scene_description="Red fire truck in driveway.",
        ),
    ]

    db_path = tmp_path / "s6.db"
    conn = connect(db_path)
    init_schema(conn)
    process_observations(conn, "s6", observations, rules, zones)

    fire_res = run_agent("Was there a fire?", conn, "s6")
    assert fire_res["intent"] == "hazard_check"
    assert "Yes:" in fire_res["answer"]
    assert "F001" in fire_res["answer"]

    veh_res = run_agent("How many vehicles were on site?", conn, "s6")
    assert veh_res["intent"] == "vehicle_count"
    assert "1 distinct vehicle" in veh_res["answer"]
    conn.close()

    rc = show_results_main(["--db", str(db_path), "--session", "s6"])
    assert rc == 0
    out = capsys.readouterr().out
    for section in ["=== LOGS ===", "=== ALERTS ===", "=== INDEXED FRAMES ===", "=== SUMMARY ===", "=== Q&A ==="]:
        assert section in out
    assert "Fire or smoke detected, 12:00." in out
    assert "Notify emergency services" in out
