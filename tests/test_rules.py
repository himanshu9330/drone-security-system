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


def test_alert_cooldown_suppresses_within_window_and_allows_after() -> None:
    from droneguard.config import load_rules

    rules_vid = load_rules("config/rules.yaml", "config/rules_video.yaml")  # gap=4s, cooldown=15s
    zones_cfg = load_zones_config()
    ev_eng = EventEngine(rules_vid, session_id="cd")
    rule_eng = RuleEngine(rules_vid, zones_cfg)
    p = ObservedObject(label="person", color="black", zone="back_yard")

    # First presence at t=0..1 -> fires restricted_zone at t=1
    a1 = rule_eng.evaluate(_obs("F1", "2026-12-10T12:00:00", [p]), ev_eng.process(_obs("F1", "2026-12-10T12:00:00", [p])))
    a2 = rule_eng.evaluate(_obs("F2", "2026-12-10T12:00:01", [p]), ev_eng.process(_obs("F2", "2026-12-10T12:00:01", [p])))
    assert len(a1) == 0 and len(a2) == 1

    # Gap > 4s (t=6..7, 6s after t=1 < 15s cooldown) -> new presence, but alert dropped by cooldown
    rule_eng.evaluate(_obs("F3", "2026-12-10T12:00:06", [p]), ev_eng.process(_obs("F3", "2026-12-10T12:00:06", [p])))
    a4 = rule_eng.evaluate(_obs("F4", "2026-12-10T12:00:07", [p]), ev_eng.process(_obs("F4", "2026-12-10T12:00:07", [p])))
    assert a4 == []

    # Gap > 4s and >= 15s after t=1 (t=21..22) -> fires second alert
    rule_eng.evaluate(_obs("F5", "2026-12-10T12:00:21", [p]), ev_eng.process(_obs("F5", "2026-12-10T12:00:21", [p])))
    a6 = rule_eng.evaluate(_obs("F6", "2026-12-10T12:00:22", [p]), ev_eng.process(_obs("F6", "2026-12-10T12:00:22", [p])))
    assert len(a6) == 1


def test_person_near_vehicle_rule() -> None:
    from droneguard.config import load_rules

    rules_vid = load_rules("config/rules.yaml", "config/rules_video.yaml")  # dwell=3, gap=4
    zones_cfg = load_zones_config()

    p_adj = ObservedObject(label="person", color="black", zone="driveway", adjacent_to_vehicle=True)
    p_far = ObservedObject(label="person", color="black", zone="driveway", adjacent_to_vehicle=False)

    # 2s adjacent -> does not fire; non-adjacent at t=2 (within gap=4s) keeps episode; adjacent at t=3 -> fires once
    ev_eng = EventEngine(rules_vid, session_id="pv_day")
    r_eng = RuleEngine(rules_vid, zones_cfg)
    assert r_eng.evaluate(_obs("F1", "2026-12-10T12:00:00", [p_adj]), ev_eng.process(_obs("F1", "2026-12-10T12:00:00", [p_adj]))) == []
    assert r_eng.evaluate(_obs("F2", "2026-12-10T12:00:01", [p_adj]), ev_eng.process(_obs("F2", "2026-12-10T12:00:01", [p_adj]))) == []
    assert r_eng.evaluate(_obs("F3", "2026-12-10T12:00:02", [p_far]), ev_eng.process(_obs("F3", "2026-12-10T12:00:02", [p_far]))) == []
    a4 = r_eng.evaluate(_obs("F4", "2026-12-10T12:00:03", [p_adj]), ev_eng.process(_obs("F4", "2026-12-10T12:00:03", [p_adj])))
    assert len(a4) == 1
    assert a4[0].rule_id == "person_near_vehicle"
    assert a4[0].severity == "medium"
    assert a4[0].message == "Person lingering at parked vehicle, 12:00."
    assert a4[0].frame_ids == ["F1", "F2", "F4"]

    # Subsequent frame does not re-fire person_near_vehicle
    a5 = r_eng.evaluate(_obs("F5", "2026-12-10T12:00:04", [p_adj]), ev_eng.process(_obs("F5", "2026-12-10T12:00:04", [p_adj])))
    assert [a for a in a5 if a.rule_id == "person_near_vehicle"] == []

    # Gap > presence_gap_seconds (4s) resets episode; night -> high
    ev_n = EventEngine(rules_vid, session_id="pv_night")
    r_n = RuleEngine(rules_vid, zones_cfg)
    r_n.evaluate(_obs("N1", "2026-12-10T23:00:00", [p_adj]), ev_n.process(_obs("N1", "2026-12-10T23:00:00", [p_adj])))
    # Gap 6s > 4s resets episode
    r_n.evaluate(_obs("N2", "2026-12-10T23:00:06", [p_adj]), ev_n.process(_obs("N2", "2026-12-10T23:00:06", [p_adj])))
    a_n = r_n.evaluate(_obs("N3", "2026-12-10T23:00:09", [p_adj]), ev_n.process(_obs("N3", "2026-12-10T23:00:09", [p_adj])))
    pv_night = [a for a in a_n if a.rule_id == "person_near_vehicle"]
    assert len(pv_night) == 1
    assert pv_night[0].severity == "high"


def test_fire_smoke_hazard_vlm_flag_and_rearm() -> None:
    rules_cfg = load_rules_config()
    zones_cfg = load_zones_config()

    def _hobs(fid: str, ts: str, flag: bool, fog: bool = False) -> Observation:
        return Observation(
            observation_id=f"o_{fid}",
            session_id="fs",
            source_type="video",
            frame_id=fid,
            timestamp=ts,
            hazard_fire_smoke=flag,
            warnings=["hazard_downgraded_fog"] if fog else [],
        )

    # 1 frame True then False -> no alert + unconfirmed_hazard warning
    ev1 = EventEngine(rules_cfg, session_id="fs1")
    r1 = RuleEngine(rules_cfg, zones_cfg)
    o1 = _hobs("F1", "2026-12-10T12:00:00", True)
    assert r1.evaluate(o1, ev1.process(o1)) == []
    assert "unconfirmed_hazard" in o1.warnings
    o2 = _hobs("F2", "2026-12-10T12:00:01", False)
    assert r1.evaluate(o2, ev1.process(o2)) == []

    # 6 consecutive True frames -> still 1 critical alert
    ev2 = EventEngine(rules_cfg, session_id="fs2")
    r2 = RuleEngine(rules_cfg, zones_cfg)
    collected: list[Alert] = []
    for i in range(6):
        oi = _hobs(f"F{i+1}", f"2026-12-10T12:00:{i:02d}", True)
        collected.extend(r2.evaluate(oi, ev2.process(oi)))
    assert len(collected) == 1
    assert collected[0].severity == "critical"
    assert collected[0].frame_ids == ["F1", "F2"]

    # True, True, (3 False), True, True -> 2 alerts
    ev3 = EventEngine(rules_cfg, session_id="fs3")
    r3 = RuleEngine(rules_cfg, zones_cfg)
    seq = [True, True, False, False, False, True, True]
    c3: list[Alert] = []
    for i, flg in enumerate(seq):
        oi = _hobs(f"G{i+1}", f"2026-12-10T12:01:{i:02d}", flg)
        c3.extend(r3.evaluate(oi, ev3.process(oi)))
    assert len(c3) == 2

    # Fog-downgraded frame does not count
    ev4 = EventEngine(rules_cfg, session_id="fs4")
    r4 = RuleEngine(rules_cfg, zones_cfg)
    f_fog = _hobs("H1", "2026-12-10T12:02:00", True, fog=True)
    f_next = _hobs("H2", "2026-12-10T12:02:01", True, fog=False)
    assert r4.evaluate(f_fog, ev4.process(f_fog)) == []
    assert r4.evaluate(f_next, ev4.process(f_next)) == []


def test_golden_vehicle_tampering_end_to_end(tmp_path: Path) -> None:
    """Golden case: crouching person in black hoodie with backpack pulling car door -> 1 critical alert."""
    from droneguard.agent import ask
    from droneguard.config import load_rules
    from droneguard.db import connect, init_schema
    from droneguard.pipeline import process_observations
    from droneguard.video.mapper import load_video_vocab, map_frame
    from droneguard.video.vlm import FrameState, HazardState, ObjectState

    rules_vid = load_rules("config/rules.yaml", "config/rules_video.yaml")
    zones_cfg = load_zones_config("data/zones_footage1.yaml")
    vocab = load_video_vocab()

    frames = [
        ("F002", "2026-12-10T02:00:02", "crouching", "car_door", "hand_on_door_handle"),
        ("F003", "2026-12-10T02:00:04", "crouching", "car_door", "hand_on_door_handle"),
        ("F004", "2026-12-10T02:00:06", "crouching", "car_door", "hand_on_door_handle"),
    ]
    observations = []
    for fid, ts, posture, inter, contact in frames:
        fs = FrameState(
            scene="A person in a black hoodie with a backpack crouches by a parked silver car and pulls the door.",
            lighting="night",
            objects=[
                ObjectState(
                    label="person",
                    color="black",
                    description="black hoodie with backpack",
                    attire="black hoodie",
                    carried_items=["backpack"],
                    posture=posture,
                    interacting_with=inter,
                    body_part_contact=contact,
                    activity="crouching",
                    zone="unknown",
                    adjacent_to_vehicle=False,
                    confidence=0.9,
                ),
                ObjectState(
                    label="car",
                    color="silver",
                    description="parked silver sedan",
                    activity="parked",
                    zone="parked_car_area",
                    confidence=0.95,
                ),
            ],
            hazards=HazardState(fire_or_smoke=False),
        )
        observations.append(
            map_frame(
                fs,
                session_id="golden_s",
                frame_id=fid,
                timestamp=ts,
                zones_config=zones_cfg,
                vocab=vocab,
            )
        )

    db_path = tmp_path / "golden.db"
    conn = connect(db_path)
    init_schema(conn)
    res = process_observations(conn, "golden_s", observations, rules_vid, zones_cfg)
    conn.close()

    assert len(res.alerts) == 1
    al = res.alerts[0]
    assert al.rule_id == "vehicle_tampering"
    assert al.severity == "critical"
    assert al.frame_ids == ["F002", "F003", "F004"]
    msg_l = al.message.lower()
    assert "possible vehicle tampering" in msg_l
    assert "hoodie" in msg_l
    assert "backpack" in msg_l
    assert "door" in msg_l
    assert "unknown" not in msg_l
    assert al.recommendation.strip() != ""

    ro_conn = connect(db_path, read_only=True)
    try:
        ans = ask("any alerts?", "golden_s", conn=ro_conn)
    finally:
        ro_conn.close()
    ans_l = ans.text.lower()
    assert "[critical]" in ans_l
    assert "possible vehicle tampering" in ans_l
    assert "unknown" not in ans_l
    assert ans.cited_frames == ["F002", "F003", "F004"]


def test_phase3_negative_and_false_alarm_sets(tmp_path: Path) -> None:
    """Negative & false-alarm frame sets must never trigger critical vehicle_tampering."""
    from droneguard.config import load_rules
    from droneguard.db import connect, init_schema
    from droneguard.pipeline import process_observations
    from droneguard.video.mapper import load_video_vocab, map_frame
    from droneguard.video.vlm import FrameState, HazardState, ObjectState

    rules_vid = load_rules("config/rules.yaml", "config/rules_video.yaml")
    zones_cfg = load_zones_config("data/zones_footage1.yaml")
    vocab = load_video_vocab()

    def _run_set(name: str, frames_data: list[tuple[str, str, str, list[ObjectState]]]):
        obs = [
            map_frame(
                FrameState(scene=f"Scene {fid}", lighting=light, objects=objs, hazards=HazardState(fire_or_smoke=False)),
                session_id=name,
                frame_id=fid,
                timestamp=ts,
                zones_config=zones_cfg,
                vocab=vocab,
            )
            for fid, ts, light, objs in frames_data
        ]
        dbp = tmp_path / f"{name}.db"
        c = connect(dbp)
        init_schema(c)
        res = process_observations(c, name, obs, rules_vid, zones_cfg)
        c.close()
        return res

    # 1. Person walking past a car without touching it at night -> NOT critical
    walk_res = _run_set(
        "walk_night",
        [
            ("F001", "2026-12-10T02:00:00", "night", [
                ObjectState(label="person", color="blue", attire="blue jacket", posture="walking", activity="walking", zone="sidewalk", adjacent_to_vehicle=False),
                ObjectState(label="car", color="silver", activity="parked", zone="parked_car_area"),
            ]),
            ("F002", "2026-12-10T02:00:02", "night", [
                ObjectState(label="person", color="blue", attire="blue jacket", posture="walking", activity="walking", zone="sidewalk", adjacent_to_vehicle=False),
                ObjectState(label="car", color="silver", activity="parked", zone="parked_car_area"),
            ]),
            ("F003", "2026-12-10T02:00:04", "night", [
                ObjectState(label="person", color="blue", attire="blue jacket", posture="walking", activity="walking", zone="sidewalk", adjacent_to_vehicle=False),
                ObjectState(label="car", color="silver", activity="parked", zone="parked_car_area"),
            ]),
        ],
    )
    assert all(a.severity != "critical" for a in walk_res.alerts)
    assert all(a.rule_id != "vehicle_tampering" for a in walk_res.alerts)

    # 2. Two people near a car by day without tampering -> NOT critical
    day_res = _run_set(
        "two_day",
        [
            ("F001", "2026-12-10T12:00:00", "day", [
                ObjectState(label="person", color="red", attire="red shirt", posture="standing", activity="standing", zone="parked_car_area", adjacent_to_vehicle=True),
                ObjectState(label="person", color="white", attire="white shirt", posture="standing", activity="standing", zone="parked_car_area", adjacent_to_vehicle=True),
                ObjectState(label="car", color="silver", activity="parked", zone="parked_car_area"),
            ]),
            ("F002", "2026-12-10T12:00:04", "day", [
                ObjectState(label="person", color="red", attire="red shirt", posture="standing", activity="standing", zone="parked_car_area", adjacent_to_vehicle=True),
                ObjectState(label="person", color="white", attire="white shirt", posture="standing", activity="standing", zone="parked_car_area", adjacent_to_vehicle=True),
                ObjectState(label="car", color="silver", activity="parked", zone="parked_car_area"),
            ]),
        ],
    )
    assert all(a.severity != "critical" for a in day_res.alerts)
    assert all(a.rule_id != "vehicle_tampering" for a in day_res.alerts)

    # 3. Empty street -> 0 alerts
    empty_res = _run_set(
        "empty_street",
        [
            ("F001", "2026-12-10T02:00:00", "night", []),
            ("F002", "2026-12-10T02:00:02", "night", []),
            ("F003", "2026-12-10T02:00:04", "night", []),
        ],
    )
    assert empty_res.alerts == []


def test_atm_crowbar_tampering_and_no_unknown_zone(tmp_path: Path) -> None:
    """ATM/crowbar tampering raises 1 critical alert without 'unknown' even when no car is present."""
    from droneguard.config import load_rules
    from droneguard.db import connect, init_schema
    from droneguard.pipeline import process_observations
    from droneguard.video.mapper import load_video_vocab, map_frame
    from droneguard.video.vlm import FrameState, HazardState, ObjectState

    rules_vid = load_rules("config/rules.yaml", "config/rules_video.yaml")
    zones_cfg = load_zones_config("data/zones_footage1.yaml")
    vocab = load_video_vocab()

    obs = []
    for fid, ts in [("F001", "2026-12-10T02:00:00"), ("F003", "2026-12-10T02:00:04")]:
        fs = FrameState(
            scene="Person in grey hoodie with backpack prying ATM with crowbar.",
            lighting="night",
            objects=[
                ObjectState(
                    label="person",
                    color="grey",
                    attire="grey hoodie",
                    carried_items=["backpack", "crowbar"],
                    posture="crouching",
                    interacting_with="atm",
                    body_part_contact="crowbar_on_atm",
                    activity="crouching",
                    zone="unknown",
                    adjacent_to_vehicle=False,
                    confidence=0.92,
                )
            ],
            hazards=HazardState(fire_or_smoke=False),
        )
        obs.append(map_frame(fs, session_id="atm_s", frame_id=fid, timestamp=ts, zones_config=zones_cfg, vocab=vocab))

    db_path = tmp_path / "atm.db"
    conn = connect(db_path)
    init_schema(conn)
    res = process_observations(conn, "atm_s", obs, rules_vid, zones_cfg)
    conn.close()

    assert len(res.alerts) == 1
    al = res.alerts[0]
    assert al.severity == "critical"
    assert "tampering" in al.message.lower()
    assert "unknown" not in al.message.lower()
    assert al.frame_ids == ["F001", "F003"]


def test_tampering_word_boundary_no_atmosphere_or_safety_vest(tmp_path: Path) -> None:
    """'atmosphere' must not match 'atm' and 'safety vest' must not match 'safe'."""
    from droneguard.config import load_rules
    from droneguard.db import connect, init_schema
    from droneguard.pipeline import process_observations

    rules_vid = load_rules("config/rules.yaml", "config/rules_video.yaml")
    zones_cfg = load_zones_config("data/zones_footage1.yaml")
    obs = [
        Observation(
            observation_id=f"obs_{fid}",
            session_id="wb_s",
            source_type="video",
            frame_id=fid,
            timestamp=ts,
            scene_description="Calm evening atmosphere with worker in safety vest.",
            objects=[
                ObservedObject(
                    label="person",
                    color="orange",
                    description="worker in safety vest in calm atmosphere",
                    activity="standing",
                    zone="sidewalk",
                    adjacent_to_vehicle=False,
                )
            ],
        )
        for fid, ts in [("F001", "2026-12-10T02:00:00"), ("F002", "2026-12-10T02:00:04")]
    ]
    conn = connect(tmp_path / "wb.db")
    init_schema(conn)
    res = process_observations(conn, "wb_s", obs, rules_vid, zones_cfg)
    conn.close()
    assert all(a.rule_id != "vehicle_tampering" for a in res.alerts)
    assert all(a.severity != "critical" for a in res.alerts)


def test_tampering_requires_two_frames() -> None:
    from droneguard.config import load_rules

    rules_vid = load_rules("config/rules.yaml", "config/rules_video.yaml")
    zones_cfg = load_zones_config("data/zones_footage1.yaml")
    p_crouch = ObservedObject(
        label="person", color="black", posture="crouching", zone="parked_car_area", adjacent_to_vehicle=True
    )
    p_stand = ObservedObject(
        label="person", color="black", posture="standing", zone="parked_car_area", adjacent_to_vehicle=True
    )
    ev = EventEngine(rules_vid, session_id="t2f")
    re_eng = RuleEngine(rules_vid, zones_cfg)
    a1 = re_eng.evaluate(_obs("F1", "2026-12-10T02:00:00", [p_crouch]), ev.process(_obs("F1", "2026-12-10T02:00:00", [p_crouch])))
    a2 = re_eng.evaluate(_obs("F2", "2026-12-10T02:00:04", [p_stand]), ev.process(_obs("F2", "2026-12-10T02:00:04", [p_stand])))
    assert all(a.rule_id != "vehicle_tampering" for a in a1 + a2)
    assert any(a.rule_id == "person_near_vehicle" for a in a2)
