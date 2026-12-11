"""Step 3 tests: hazard heuristic, fire_smoke_hazard rule, recommendation, and IncidentContext."""

from __future__ import annotations

import numpy as np

from droneguard.config import HazardHeuristicConfig, load_rules_config, load_zones_config
from droneguard.events import EventEngine
from droneguard.rules import RuleEngine
from droneguard.schema import Observation, ObservedObject
from droneguard.video.hazard_heuristic import detect_hazards_heuristic


def _obs(
    frame_id: str,
    ts: str,
    objs: list[ObservedObject],
    desc: str = "",
) -> Observation:
    return Observation(
        observation_id=f"obs_{frame_id}",
        session_id="s3",
        source_type="video",
        frame_id=frame_id,
        timestamp=ts,
        objects=objs,
        scene_description=desc,
    )


def test_hazard_heuristic_flame_smoke_and_orange_vest_negative() -> None:
    cfg = HazardHeuristicConfig()

    # Large bright flame image -> detects fire with confidence <= 0.5
    flame_img = np.zeros((100, 100, 3), dtype=np.uint8)
    flame_img[10:60, 10:60] = [255, 90, 0]  # 25% bright saturated orange-red
    res_fire = detect_hazards_heuristic(flame_img, cfg)
    assert any(o.label == "fire" and o.source == "heuristic" and o.confidence <= 0.5 for o in res_fire)

    # Large grey low-saturation smoke region -> detects smoke with confidence <= 0.5
    smoke_img = np.full((100, 100, 3), 150, dtype=np.uint8)
    res_smoke = detect_hazards_heuristic(smoke_img, cfg)
    assert any(o.label == "smoke" and o.source == "heuristic" and o.confidence <= 0.5 for o in res_smoke)

    # Small orange safety vest (~1% of frame) -> must NOT trigger flame mask
    vest_img = np.full((100, 100, 3), 40, dtype=np.uint8)
    vest_img[45:55, 45:55] = [255, 110, 0]  # 1% area < 4% threshold
    res_vest = detect_hazards_heuristic(vest_img, cfg)
    assert res_vest == []


def test_fire_smoke_hazard_rule_rearm_and_recommendations() -> None:
    rules = load_rules_config()
    zones = load_zones_config()
    ev_eng = EventEngine(rules, session_id="s3")
    rule_eng = RuleEngine(rules, zones)

    # 1 frame -> not enough yet
    o1 = Observation(
        observation_id="obs_F001",
        session_id="s3",
        source_type="video",
        frame_id="F001",
        timestamp="2026-12-10T12:00:00",
        hazard_fire_smoke=True,
    )
    assert rule_eng.evaluate(o1, ev_eng.process(o1)) == []

    # 2nd consecutive frame -> fires critical fire_smoke_hazard with recommendation
    o2 = Observation(
        observation_id="obs_F002",
        session_id="s3",
        source_type="video",
        frame_id="F002",
        timestamp="2026-12-10T12:00:05",
        hazard_fire_smoke=True,
    )
    alerts2 = rule_eng.evaluate(o2, ev_eng.process(o2))
    assert len(alerts2) == 1
    assert alerts2[0].rule_id == "fire_smoke_hazard"
    assert alerts2[0].severity == "critical"
    assert alerts2[0].message == "Fire or smoke detected, 12:00."
    assert "emergency services" in alerts2[0].recommendation
    assert alerts2[0].frame_ids == ["F001", "F002"]
    assert rule_eng.state.incident.active is True

    # 3 clear frames re-arm and close incident
    for i in range(3):
        oc = _obs(f"C{i}", f"2026-12-10T12:00:{10 + i:02d}", [])
        rule_eng.evaluate(oc, ev_eng.process(oc))
    assert rule_eng.state.hazard_armed is True
    assert rule_eng.state.incident.active is False


def test_incident_context_suppresses_responders_and_downgrades_nearby_person() -> None:
    rules = load_rules_config()
    zones = load_zones_config()
    ev_eng = EventEngine(rules, session_id="s3")
    rule_eng = RuleEngine(rules, zones)

    red_truck = ObservedObject(label="truck", color="red", zone="main_gate")
    person = ObservedObject(label="person", color="black", zone="back_yard")

    # 2 consecutive hazard frames trigger incident
    o0 = Observation(
        observation_id="obs_F000",
        session_id="s3",
        source_type="video",
        frame_id="F000",
        timestamp="2026-12-10T11:59:55",
        objects=[red_truck],
        hazard_fire_smoke=True,
        scene_description="house fire with red fire truck",
    )
    rule_eng.evaluate(o0, ev_eng.process(o0))

    o1 = Observation(
        observation_id="obs_F001",
        session_id="s3",
        source_type="video",
        frame_id="F001",
        timestamp="2026-12-10T12:00:00",
        objects=[red_truck],
        hazard_fire_smoke=True,
        scene_description="house fire with red fire truck",
    )
    a1 = rule_eng.evaluate(o1, ev_eng.process(o1))
    rule_ids_1 = [a.rule_id for a in a1]
    assert "fire_smoke_hazard" in rule_ids_1
    assert "probable_responder" in rule_ids_1
    assert any("Probable emergency vehicle on site" in a.message for a in a1)
    assert any("Emergency response in progress" in a.message for a in a1)

    # Red truck re-entering main_gate during active incident is suppressed from repeated_vehicle_entry
    o2 = _obs("F002", "2026-12-10T12:01:00", [red_truck, person])
    rule_eng.evaluate(o2, ev_eng.process(o2))
    o3 = _obs("F003", "2026-12-10T12:01:10", [person])
    a3 = rule_eng.evaluate(o3, ev_eng.process(o3))

    assert any(s.rule_id == "repeated_vehicle_entry" for s in rule_eng.state.incident.suppressed_alerts)
    # Person in restricted zone during incident with responders alerts with severity 'high' (not 'critical')
    rz = [a for a in a3 if a.rule_id == "restricted_zone"]
    assert len(rz) == 1
    assert rz[0].severity == "high"
