"""Phase 10 tests for LangGraph analyst agent and one-sentence video_summary."""

from __future__ import annotations

import os
import re
from unittest.mock import patch

from droneguard.agent import _facts_only_guard, answer_question, run_agent
from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import process_observations
from droneguard.schema import Observation, ObservedObject
from droneguard.summary import video_summary


def _build_test_session_db():
    zones = load_zones_config()
    rules = load_rules_config()
    person_black = ObservedObject(label="person", color="black", zone="main_gate")
    person_yard = ObservedObject(label="person", color="black", zone="back_yard")
    truck = ObservedObject(label="truck", color="blue", make_model="Ford F150", zone="main_gate")
    truck_drive = ObservedObject(label="truck", color="blue", make_model="Ford F150", zone="driveway")

    observations = [
        Observation(
            observation_id="obs_F001",
            session_id="agent_test",
            source_type="text",
            frame_id="F001",
            timestamp="2026-12-10T00:00:00",
            objects=[person_black],
            scene_description="person in black hoodie at main gate",
        ),
        Observation(
            observation_id="obs_F001b",
            session_id="agent_test",
            source_type="text",
            frame_id="F001b",
            timestamp="2026-12-10T00:00:30",
            objects=[person_black],
            scene_description="person in black hoodie at main gate",
        ),
        Observation(
            observation_id="obs_F002",
            session_id="agent_test",
            source_type="text",
            frame_id="F002",
            timestamp="2026-12-10T00:01:00",
            objects=[person_black],
            scene_description="person in black hoodie at main gate",
        ),
        Observation(
            observation_id="obs_F003",
            session_id="agent_test",
            source_type="text",
            frame_id="F003",
            timestamp="2026-12-10T00:02:00",
            objects=[person_yard],
            scene_description="person in black hoodie at back yard",
        ),
        Observation(
            observation_id="obs_F003b",
            session_id="agent_test",
            source_type="text",
            frame_id="F003b",
            timestamp="2026-12-10T00:02:15",
            objects=[person_yard],
            scene_description="person in black hoodie at back yard",
        ),
        Observation(
            observation_id="obs_F004",
            session_id="agent_test",
            source_type="text",
            frame_id="F004",
            timestamp="2026-12-10T12:00:00",
            objects=[truck],
            scene_description="blue Ford F150 at main gate",
        ),
        Observation(
            observation_id="obs_F005",
            session_id="agent_test",
            source_type="text",
            frame_id="F005",
            timestamp="2026-12-10T12:01:00",
            objects=[truck_drive],
            scene_description="blue Ford F150 on driveway",
        ),
        Observation(
            observation_id="obs_F006",
            session_id="agent_test",
            source_type="text",
            frame_id="F006",
            timestamp="2026-12-10T12:04:30",
            objects=[truck],
            scene_description="blue Ford F150 at main gate",
        ),
    ]

    conn = connect(":memory:")
    init_schema(conn)
    process_observations(conn, "agent_test", observations, rules, zones)
    return conn


def test_all_six_intents_and_unknown_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    conn = _build_test_session_db()
    try:
        # 1. object_inventory
        inv = run_agent("What objects were in the video?", conn, "agent_test")
        assert inv["intent"] == "object_inventory"
        assert "Ford F150" in inv["answer"]

        # 2. count_entries
        cnt = run_agent("How many times did the truck enter?", conn, "agent_test")
        assert cnt["intent"] == "count_entries"
        assert "2" in cnt["answer"]
        assert "12:00" in cnt["answer"]
        assert "12:04" in cnt["answer"]
        assert "entries counted by presence" in cnt["answer"]
        assert "not proven identity" in cnt["answer"]

        # 3. object_events
        evs = run_agent("Show all truck events", conn, "agent_test")
        assert evs["intent"] == "object_events"
        assert "driveway" in evs["answer"]

        # 4. alerts_summary (night)
        al = run_agent("Any alerts at night?", conn, "agent_test")
        assert al["intent"] == "alerts_summary"
        assert "3 alert(s)" in al["answer"]  # night_person, loitering, restricted_zone

        # 5. time_window
        tw = run_agent("What happened between 12:00 and 12:03?", conn, "agent_test")
        assert tw["intent"] == "time_window"
        assert "F004" in tw["answer"]
        assert "F005" in tw["answer"]
        assert "F006" not in tw["answer"]

        # 6. frame_search
        fs = run_agent("Find frames with blue truck", conn, "agent_test")
        assert fs["intent"] == "frame_search"
        assert "F004" in fs["answer"]

        # 7. unknown
        unk = run_agent("What is the capital of France?", conn, "agent_test")
        assert unk["intent"] == "unknown"
        assert "Try asking:" in unk["answer"]
    finally:
        conn.close()


def test_typo_classification_and_no_invented_times() -> None:
    conn = _build_test_session_db()
    try:
        typo_res = run_agent("How many times did the truk entred?", conn, "agent_test")
        assert typo_res["intent"] == "count_entries"
        assert "2" in typo_res["answer"]

        # Property check: every HH:MM in answer must exist in evidence or results
        ans_times = set(re.findall(r"\b\d{2}:\d{2}\b", typo_res["answer"]))
        ev_times = {ev["ts"][11:16] for ev in typo_res["evidence"]}
        assert ans_times.issubset(ev_times)
    finally:
        conn.close()


def test_video_summary_one_sentence_and_facts_guard(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    conn = _build_test_session_db()
    try:
        summ = video_summary(conn, "agent_test")
        assert summ.endswith(".")
        assert summ.count(".") == 1
        assert "4 alerts" in summ
    finally:
        conn.close()

    # Facts-only guard discards hallucinated numbers or times
    det = "2 entries counted by presence (at 12:00, 12:04)."
    assert _facts_only_guard("3 entries at 12:00, 12:04.", det) == det
    assert _facts_only_guard("2 entries at 12:00, 13:55.", det) == det
    assert _facts_only_guard("2 entries were recorded at 12:00 and 12:04.", det) == (
        "2 entries were recorded at 12:00 and 12:04."
    )
