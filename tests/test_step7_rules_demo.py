"""Step 7 tests: config/rules_demo.yaml triggers loitering at 5s for short clips."""

from __future__ import annotations

from droneguard.config import load_rules_config, load_zones_config
from droneguard.events import EventEngine
from droneguard.rules import RuleEngine
from droneguard.schema import Observation, ObservedObject


def test_rules_demo_yaml_triggers_loitering_at_5s() -> None:
    rules_demo = load_rules_config("config/rules_demo.yaml")
    zones = load_zones_config()
    assert rules_demo.loitering.dwell_seconds == 5.0
    assert rules_demo.restricted_zone.min_frames == 2

    ev_eng = EventEngine(rules_demo, session_id="short_clip")
    rule_eng = RuleEngine(rules_demo, zones)
    person = ObservedObject(label="person", color="blue", zone="main_gate")

    o1 = Observation(
        observation_id="o1",
        session_id="short_clip",
        source_type="video",
        frame_id="F001",
        timestamp="2026-12-10T00:00:00",
        objects=[person],
    )
    o2 = Observation(
        observation_id="o2",
        session_id="short_clip",
        source_type="video",
        frame_id="F002",
        timestamp="2026-12-10T00:00:05",
        objects=[person],
    )

    a1 = rule_eng.evaluate(o1, ev_eng.process(o1))
    assert [a.rule_id for a in a1] == ["night_person"]

    a2 = rule_eng.evaluate(o2, ev_eng.process(o2))
    assert [a.rule_id for a in a2] == ["loitering"]
    assert a2[0].severity == "high"
