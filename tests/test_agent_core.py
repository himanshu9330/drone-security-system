"""Stage 1 unit tests for droneguard/agent/{router,tools,answer,agent}.py."""

from __future__ import annotations

import pytest

from droneguard.agent import ask, classify_route
from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import process_observations
from droneguard.schema import Observation, ObservedObject


def _seed_agent_core_db():
    zones = load_zones_config()
    rules = load_rules_config()
    obs = [
        Observation(
            observation_id="obs_F001",
            session_id="core_s1",
            source_type="text",
            frame_id="F001",
            timestamp="2026-12-10T02:00:00",
            objects=[ObservedObject(label="person", color="black", zone="main_gate", activity="walking")],
            scene_description="person in black hoodie at main gate",
        ),
        Observation(
            observation_id="obs_F002",
            session_id="core_s1",
            source_type="text",
            frame_id="F002",
            timestamp="2026-12-10T02:00:30",
            objects=[ObservedObject(label="person", color="black", zone="main_gate", activity="loitering")],
            scene_description="person loitering at main gate",
        ),
        Observation(
            observation_id="obs_F003",
            session_id="core_s1",
            source_type="text",
            frame_id="F003",
            timestamp="2026-12-10T02:01:05",
            objects=[ObservedObject(label="person", color="black", zone="back_yard", activity="walking")],
            scene_description="person in restricted back yard",
        ),
        Observation(
            observation_id="obs_F004",
            session_id="core_s1",
            source_type="text",
            frame_id="F004",
            timestamp="2026-12-10T12:00:00",
            objects=[ObservedObject(label="truck", color="blue", make_model="Ford F150", zone="driveway")],
            scene_description="blue Ford F150 in driveway",
        ),
    ]
    conn = connect(":memory:")
    init_schema(conn)
    process_observations(conn, "core_s1", obs, rules, zones)
    return conn


@pytest.mark.parametrize(
    ("question", "expected_intent"),
    [
        # summary (3+)
        ("What happened?", "summary"),
        ("Please summarize the clip", "summary"),
        ("Give me an overview", "summary"),
        # count (3+)
        ("How many people were there?", "count"),
        ("How many trucks appeared?", "count"),
        ("Count the cars", "count"),
        # object_search (3+)
        ("Show all trucks", "object_search"),
        ("Find any person", "object_search"),
        ("Was there a bus?", "object_search"),
        # time_query (3+)
        ("What occurred between 02:00 and 02:01?", "time_query"),
        ("Activity at night", "time_query"),
        ("When was the first frame?", "time_query"),
        # alerts (3+)
        ("Any alerts?", "alerts"),
        ("Was there any critical danger?", "alerts"),
        ("Any fire or smoke?", "alerts"),
        # zone (3+)
        ("Anything at the gate?", "zone"),
        ("Check the driveway zone", "zone"),
        ("Where did it go in parking?", "zone"),
        # object_detail (3+)
        ("Tell me about the person", "object_detail"),
        ("Describe the truck", "object_detail"),
        ("Give details on the first event", "object_detail"),
        # unknown
        ("What is the weather in Paris?", "unknown"),
    ],
)
def test_router_intents_three_phrasings_each(question: str, expected_intent: str) -> None:
    route = classify_route(question)
    assert route.intent == expected_intent


def test_router_slot_extraction() -> None:
    r = classify_route("What happened between 02:00 and 02:01?")
    assert r.slots["time_range"] == ("02:00", "02:01")

    r2 = classify_route("Show critical alerts at main gate")
    assert r2.intent == "alerts"
    assert r2.slots["severity"] == "critical"
    assert r2.slots["zone"] == "main_gate"

    r3 = classify_route("Show the last truck")
    assert r3.slots["ordinal"] == "last"
    assert r3.slots["labels"] == ["truck"]


def test_zero_row_returns_three_grounded_suggestions() -> None:
    conn = _seed_agent_core_db()
    try:
        ans = ask("Show any bus", "core_s1", conn=conn)
        assert ans.rows_count == 0
        assert ans.used_llm is False
        assert "I could not find any bus in this video." in ans.text
        assert "Try asking:" in ans.text
        assert "Any alerts?" in ans.text
    finally:
        conn.close()


def test_hallucinated_frame_id_rejected_and_timeout_fallback() -> None:
    conn = _seed_agent_core_db()
    try:
        # 1. Hallucinated frame id F999 is rejected -> deterministic fallback
        def _hallucinating_llm(prompt: str) -> str:
            assert "You are a drone security analyst assistant." in prompt
            return "A person appeared in F999 at 02:00:00."

        ans_hall = ask("Explain what happened", "core_s1", conn=conn, llm_fn=_hallucinating_llm)
        assert ans_hall.used_llm is False
        assert "F999" not in ans_hall.text
        assert "F001" in ans_hall.text

        # 2. Timeout -> deterministic fallback
        def _timeout_llm(prompt: str) -> str:
            raise TimeoutError("15s timeout")

        ans_to = ask("Why did alerts happen?", "core_s1", conn=conn, llm_fn=_timeout_llm)
        assert ans_to.used_llm is False
        assert "F001" in ans_to.text

        # 3. Valid LLM reply citing retrieved frame IDs -> accepted
        def _valid_llm(prompt: str) -> str:
            return "A person was seen at the gate at 02:00:00 in F001."

        ans_ok = ask("Explain what happened", "core_s1", conn=conn, llm_fn=_valid_llm)
        assert ans_ok.used_llm is True
        assert "F001" in ans_ok.text
    finally:
        conn.close()
