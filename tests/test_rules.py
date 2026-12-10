"""Tests for Phase 5 RuleEngine and logfmt."""

from __future__ import annotations

from typing import Optional

from droneguard.config import load_rules_config, load_zones_config
from droneguard.events import EventEngine
from droneguard.logfmt import alert_line, observation_log_lines
from droneguard.rules import RuleEngine
from droneguard.schema import Alert, Observation, ObservedObject, Telemetry


def _tel(
    ts: str,
    battery_pct: float = 80.0,
    altitude_m: float = 30.0,
    location: str = "main_gate",
) -> Telemetry:
    return Telemetry(
        timestamp=ts,
        lat=20.2961,
        lon=85.8245,
        altitude_m=altitude_m,
        battery_pct=battery_pct,
        location=location,
        status="monitoring",
        heading_deg=90.0,
    )


def _obs(
    frame_id: str,
    ts: str,
    objects: list[ObservedObject],
    telemetry: Optional[Telemetry] = None,
) -> Observation:
    return Observation(
        observation_id=f"obs_{frame_id}",
        session_id="test_rules",
        source_type="text",
        frame_id=frame_id,
        timestamp=ts,
        objects=objects,
        telemetry=telemetry,
    )


def _run_sequence(observations: list[Observation]) -> list[Alert]:
    rules_cfg = load_rules_config()
    zones_cfg = load_zones_config()
    event_engine = EventEngine(rules_cfg, session_id="test_rules")
    rule_engine = RuleEngine(rules_cfg, zones_cfg)
    all_alerts: list[Alert] = []
    for obs in observations:
        updates = event_engine.process(obs)
        all_alerts.extend(rule_engine.evaluate(obs, updates))
    event_engine.finalize()
    return all_alerts


def test_low_battery_fires_once_and_rearms() -> None:
    # 19 -> 18 (still below rearm 25, must not re-fire) -> 30 (rearms) -> 18 (fires again)
    frames = [
        _obs("F001", "2026-12-10T12:00:00", [], _tel("2026-12-10T12:00:00", battery_pct=19)),
        _obs("F002", "2026-12-10T12:01:00", [], _tel("2026-12-10T12:01:00", battery_pct=18)),
        _obs("F003", "2026-12-10T12:02:00", [], _tel("2026-12-10T12:02:00", battery_pct=30)),
        _obs("F004", "2026-12-10T12:03:00", [], _tel("2026-12-10T12:03:00", battery_pct=18)),
    ]
    alerts = _run_sequence(frames)
    bat_alerts = [a for a in alerts if a.rule_id == "low_battery"]
    assert len(bat_alerts) == 2
    assert bat_alerts[0].message == "Drone battery low (19%), 12:00."
    assert bat_alerts[1].message == "Drone battery low (18%), 12:03."


def test_altitude_boundaries_and_rearm() -> None:
    # 120 ok, 120.1 fires, 5 ok (rearms), 4.9 fires
    frames = [
        _obs("F001", "2026-12-10T12:00:00", [], _tel("2026-12-10T12:00:00", altitude_m=120.0)),
        _obs("F002", "2026-12-10T12:01:00", [], _tel("2026-12-10T12:01:00", altitude_m=120.1)),
        _obs("F003", "2026-12-10T12:02:00", [], _tel("2026-12-10T12:02:00", altitude_m=5.0)),
        _obs("F004", "2026-12-10T12:03:00", [], _tel("2026-12-10T12:03:00", altitude_m=4.9)),
    ]
    alerts = _run_sequence(frames)
    alt_alerts = [a for a in alerts if a.rule_id == "altitude_violation"]
    assert len(alt_alerts) == 2
    assert alt_alerts[0].message == "Drone altitude 120.1 m outside limits (5-120 m), 12:01."
    assert alt_alerts[1].message == "Drone altitude 4.9 m outside limits (5-120 m), 12:03."


def test_loitering_threshold_and_day_vs_night_severity() -> None:
    person = ObservedObject(label="person", color="black", zone="main_gate")

    # 59s at noon -> no loitering
    noon_59 = _run_sequence([
        _obs("F001", "2026-12-10T12:00:00", [person]),
        _obs("F002", "2026-12-10T12:00:30", [person]),
        _obs("F003", "2026-12-10T12:00:59", [person]),
    ])
    assert [a for a in noon_59 if a.rule_id == "loitering"] == []

    # 60s at noon -> loitering severity medium
    noon_60 = _run_sequence([
        _obs("F001", "2026-12-10T12:00:00", [person]),
        _obs("F002", "2026-12-10T12:00:30", [person]),
        _obs("F003", "2026-12-10T12:01:00", [person]),
    ])
    loit_noon = [a for a in noon_60 if a.rule_id == "loitering"]
    assert len(loit_noon) == 1
    assert loit_noon[0].severity == "medium"
    assert loit_noon[0].message == "Person loitering at main gate, 12:01."
    assert loit_noon[0].frame_ids == ["F001", "F002", "F003"]

    # 60s at midnight -> night_person (00:00) + loitering severity high (00:01)
    night_60 = _run_sequence([
        _obs("F001", "2026-12-10T00:00:00", [person]),
        _obs("F002", "2026-12-10T00:00:30", [person]),
        _obs("F003", "2026-12-10T00:01:00", [person]),
    ])
    assert any(a.rule_id == "night_person" and a.ts == "2026-12-10T00:00:00" for a in night_60)
    loit_night = [a for a in night_60 if a.rule_id == "loitering"]
    assert len(loit_night) == 1
    assert loit_night[0].severity == "high"
    assert loit_night[0].ts == "2026-12-10T00:01:00"


def test_daytime_restricted_zone_and_orange_vest_no_alert() -> None:
    p_yard = ObservedObject(label="person", color="black", zone="back_yard")
    p_orange = ObservedObject(label="person", color="orange", zone="main_gate")

    # 1 frame is not enough (min_frames=2)
    assert _run_sequence([_obs("F001", "2026-12-10T13:00:00", [p_yard])]) == []

    # 2 consecutive frames fire critical with display_name
    alerts_yard = _run_sequence([
        _obs("F001", "2026-12-10T13:00:00", [p_yard]),
        _obs("F002", "2026-12-10T13:00:10", [p_yard]),
    ])
    assert len(alerts_yard) == 1
    assert alerts_yard[0].rule_id == "restricted_zone"
    assert alerts_yard[0].severity == "critical"
    assert alerts_yard[0].message == "Person in black in restricted zone back yard, 13:00."

    alerts_orange = _run_sequence([_obs("F003", "2026-12-10T14:00:00", [p_orange])])
    assert alerts_orange == []


def test_repeated_vehicle_entry_and_missing_telemetry() -> None:
    truck = ObservedObject(label="truck", color="blue", make_model="Ford F150", zone="main_gate")
    frames = [
        _obs("F001", "2026-12-10T12:00:00", [truck], telemetry=None),
        _obs("F002", "2026-12-10T12:04:30", [truck], telemetry=None),
    ]
    alerts = _run_sequence(frames)
    assert len(alerts) == 1
    assert alerts[0].rule_id == "repeated_vehicle_entry"
    assert alerts[0].message == "Blue Ford F150 entered main gate 2 times, 12:04."


def test_determinism_and_logfmt() -> None:
    person = ObservedObject(label="person", color="black", zone="main_gate")
    truck = ObservedObject(label="truck", color="blue", make_model="Ford F150", zone="garage")
    frames = [
        _obs("F001", "2026-12-10T00:00:00", [person]),
        _obs("F002", "2026-12-10T12:01:00", [truck]),
    ]

    run1 = _run_sequence(frames)
    run2 = _run_sequence(frames)
    assert [a.model_dump() for a in run1] == [a.model_dump() for a in run2]

    zones_cfg = load_zones_config()
    assert observation_log_lines(frames[0], zones_cfg) == [
        "Person in black spotted at main gate, 00:00."
    ]
    assert observation_log_lines(frames[1], zones_cfg) == [
        "Blue Ford F150 spotted at garage, 12:01."
    ]
    assert alert_line(run1[0]) == run1[0].message
