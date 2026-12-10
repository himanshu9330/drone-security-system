"""Step 2 tests: restricted_zone labels/min_frames, ignored zones, and alert display grouping."""

from __future__ import annotations

from droneguard.config import load_rules_config, load_zones_config
from droneguard.events import EventEngine
from droneguard.logfmt import group_alerts_for_display
from droneguard.rules import RuleEngine
from droneguard.schema import Observation, ObservedObject


def _obs(frame_id: str, ts: str, objs: list[ObservedObject]) -> Observation:
    return Observation(
        observation_id=f"obs_{frame_id}",
        session_id="s2",
        source_type="text",
        frame_id=frame_id,
        timestamp=ts,
        objects=objs,
    )


def test_restricted_zone_ignores_vehicles_and_requires_min_frames() -> None:
    rules = load_rules_config()
    zones = load_zones_config()
    ev_eng = EventEngine(rules, session_id="s2")
    rule_eng = RuleEngine(rules, zones)

    truck = ObservedObject(label="truck", color="red", zone="back_yard")
    person = ObservedObject(label="person", color="blue", zone="back_yard")

    # Vehicles in restricted zone do NOT fire restricted_zone by default
    for fid, ts in [("F001", "2026-12-10T12:00:00"), ("F002", "2026-12-10T12:00:10")]:
        o = _obs(fid, ts, [truck])
        assert rule_eng.evaluate(o, ev_eng.process(o)) == []

    # 1 frame of person does NOT fire
    o3 = _obs("F003", "2026-12-10T12:00:20", [person])
    assert rule_eng.evaluate(o3, ev_eng.process(o3)) == []

    # 2nd consecutive frame fires once with display_name
    o4 = _obs("F004", "2026-12-10T12:00:30", [person])
    alerts4 = rule_eng.evaluate(o4, ev_eng.process(o4))
    assert len(alerts4) == 1
    assert alerts4[0].message == "Person in blue in restricted zone back yard, 12:00."

    # 3rd frame does NOT fire again for same presence
    o5 = _obs("F005", "2026-12-10T12:00:40", [person])
    assert rule_eng.evaluate(o5, ev_eng.process(o5)) == []


def test_zone_templates_and_ignore_flag() -> None:
    z1 = load_zones_config("config/zones_clip1.yaml")
    z2 = load_zones_config("config/zones_drone2.yaml")
    assert z1.zone_names() == z2.zone_names()
    assert z1.ignored_zone_names() == set()


def test_group_alerts_for_display() -> None:
    rows = [
        {
            "alert_id": "A1",
            "rule_id": "restricted_zone",
            "severity": "critical",
            "message": "Person in blue in restricted zone back yard, 12:00.",
            "ts": "2026-12-10T12:00:00",
            "zone": "back_yard",
            "frame_ids_json": '["F001", "F002"]',
            "status": "open",
        },
        {
            "alert_id": "A2",
            "rule_id": "restricted_zone",
            "severity": "critical",
            "message": "Person in red in restricted zone back yard, 12:00.",
            "ts": "2026-12-10T12:00:05",
            "zone": "back_yard",
            "frame_ids_json": '["F002", "F003"]',
            "status": "open",
        },
        {
            "alert_id": "A3",
            "rule_id": "restricted_zone",
            "severity": "critical",
            "message": "Person in black in restricted zone back yard, 12:00.",
            "ts": "2026-12-10T12:00:09",
            "zone": "back_yard",
            "frame_ids_json": '["F003", "F004"]',
            "status": "open",
        },
    ]
    grouped = group_alerts_for_display(rows)
    assert len(grouped) == 1
    assert grouped[0]["message"] == "3 people in restricted zone back yard, 12:00."
    assert grouped[0]["group_count"] == 3
