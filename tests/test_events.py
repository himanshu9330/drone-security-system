"""Tests for Phase 4 EventEngine: entity tracking, presences, entries, and edge cases."""

from __future__ import annotations

import pytest

from droneguard.config import load_rules_config
from droneguard.events import EventEngine
from droneguard.schema import Observation, ObservedObject


def _obs(frame_id: str, ts: str, objects: list[ObservedObject]) -> Observation:
    return Observation(
        observation_id=f"obs_{frame_id}",
        session_id="test_sess",
        source_type="text",
        frame_id=frame_id,
        timestamp=ts,
        objects=objects,
    )


def test_gap_boundary_and_empty_frame_closure() -> None:
    rules = load_rules_config()  # presence_gap_seconds = 45
    engine = EventEngine(rules, session_id="s1")

    person = ObservedObject(label="person", color="black", zone="main_gate")
    u1 = engine.process(_obs("F001", "2026-12-10T00:00:00", [person]))
    assert [u.update_type for u in u1] == ["presence_started"]

    # Gap == 45s (exact boundary) must NOT close; it updates the open presence.
    u2 = engine.process(_obs("F002", "2026-12-10T00:00:45", [person]))
    assert [u.update_type for u in u2] == ["presence_updated"]
    assert u2[0].dwell_s == 45.0

    # Empty frame at +46s (> 45s) advances time and closes the stale presence.
    u3 = engine.process(_obs("F003", "2026-12-10T00:01:31", []))
    assert [u.update_type for u in u3] == ["presence_closed"]
    assert u3[0].dwell_s == 45.0
    assert u3[0].frame_ids == ["F001", "F002"]

    # finalize() is idempotent when nothing is open
    assert engine.finalize() == []
    assert engine.finalize() == []


def test_same_entity_two_zones_and_same_signature_in_one_frame() -> None:
    rules = load_rules_config()
    engine = EventEngine(rules, session_id="s2")

    p_gate = ObservedObject(label="person", color="orange", zone="main_gate")
    p_yard = ObservedObject(label="person", color="orange", zone="back_yard")

    # Two identical objects in one frame are coalesced into a single presence update
    u1 = engine.process(_obs("F001", "2026-12-10T01:00:00", [p_gate, p_gate]))
    assert len(u1) == 1
    assert u1[0].update_type == "presence_started"

    # Consecutive frame in a different zone creates a second separate presence
    u2 = engine.process(_obs("F002", "2026-12-10T01:00:10", [p_yard]))
    assert len(u2) == 1
    assert u2[0].zone == "back_yard"

    closed = engine.finalize()
    assert len(closed) == 2
    assert len(engine.events) == 2
    # Second finalize() call is idempotent
    assert engine.finalize() == []


def test_out_of_order_raises() -> None:
    rules = load_rules_config()
    engine = EventEngine(rules, session_id="s3")

    engine.process(_obs("F002", "2026-12-10T00:01:00", []))
    with pytest.raises(ValueError, match="Out-of-order"):
        engine.process(_obs("F001", "2026-12-10T00:00:30", []))


def test_track_id_keying_and_entry_counting() -> None:
    rules = load_rules_config()
    engine = EventEngine(rules, session_id="s4")

    # Tracked vehicle enters main_gate twice with a >45s gap -> 2 entries even with same track_id
    truck_t1 = ObservedObject(label="truck", color="blue", make_model="Ford F150", track_id=7, zone="main_gate")
    u1 = engine.process(_obs("F001", "2026-12-10T12:00:00", [truck_t1]))
    assert [u.update_type for u in u1] == ["presence_started", "entry_counted"]
    assert u1[1].entry_count == 1

    engine.process(_obs("F002", "2026-12-10T12:00:30", [truck_t1]))
    # Gap > 45s closes first presence, then re-entry at main_gate increments entry_count to 2
    u3 = engine.process(_obs("F003", "2026-12-10T12:02:00", [truck_t1]))
    assert [u.update_type for u in u3] == ["presence_closed", "presence_started", "entry_counted"]
    assert u3[2].entry_count == 2
    assert u3[2].entity_id == "track:7"


def test_scenario_like_sequence_presences_and_entities() -> None:
    """Exercise the scenario patterns (night person, back_yard, orange vest, truck, Camry).

    Note: Once Phase 2's scenario_main.json is populated, the full 20-frame
    scenario can also be fed directly into EventEngine.
    """
    rules = load_rules_config()
    engine = EventEngine(rules, session_id="main_sim")

    p_black_gate = ObservedObject(label="person", color="black", zone="main_gate")
    p_black_yard = ObservedObject(label="person", color="black", zone="back_yard")
    p_orange_gate = ObservedObject(label="person", color="orange", zone="main_gate")
    truck_gate = ObservedObject(label="truck", color="blue", make_model="Ford F150", zone="main_gate")
    truck_drive = ObservedObject(label="truck", color="blue", make_model="Ford F150", zone="driveway")
    truck_garage = ObservedObject(label="truck", color="blue", make_model="Ford F150", zone="garage")
    camry_gate = ObservedObject(label="car", color="white", make_model="Toyota Camry", zone="main_gate")

    frames = [
        _obs("F001", "2026-12-10T00:00:00", [p_black_gate]),
        _obs("F002", "2026-12-10T00:00:45", [p_black_gate]),
        _obs("F003", "2026-12-10T00:01:30", [p_black_gate]),
        _obs("F004", "2026-12-10T00:02:00", [p_black_yard]),
        _obs("F008", "2026-12-10T12:00:00", [truck_gate]),
        _obs("F009", "2026-12-10T12:00:30", [truck_gate]),
        _obs("F010", "2026-12-10T12:00:45", [truck_drive]),
        _obs("F011", "2026-12-10T12:01:00", [truck_garage]),
        _obs("F013", "2026-12-10T13:00:00", [camry_gate]),
        _obs("F015", "2026-12-10T14:00:00", [p_orange_gate]),
        _obs("F017", "2026-12-10T15:00:00", [truck_gate]),
    ]

    for frame in frames:
        engine.process(frame)
    engine.finalize()

    entities = {e.entity_id: e for e in engine.entities}
    assert entities["truck|blue|ford f150"].entry_count == 2
    assert entities["car|white|toyota camry"].entry_count == 1
    assert "person|black|-" in entities
    assert "person|orange|-" in entities

    # Hand-computed total presences:
    # 1. person|black|- @ main_gate (00:00:00 - 00:01:30, dwell 90s)
    # 2. person|black|- @ back_yard (00:02:00)
    # 3. truck|blue|ford f150 @ main_gate (12:00:00 - 12:00:30, dwell 30s)
    # 4. truck|blue|ford f150 @ driveway (12:00:45)
    # 5. truck|blue|ford f150 @ garage (12:01:00)
    # 6. car|white|toyota camry @ main_gate (13:00:00)
    # 7. person|orange|- @ main_gate (14:00:00)
    # 8. truck|blue|ford f150 @ main_gate (15:00:00)
    assert len(engine.events) == 8

    night_gate = [e for e in engine.events if e.entity_id == "person|black|-" and e.zone == "main_gate"][0]
    assert night_gate.start_ts == "2026-12-10T00:00:00"
    assert night_gate.end_ts == "2026-12-10T00:01:30"
    assert night_gate.dwell_s == 90.0

    truck_first_gate = [e for e in engine.events if e.entity_id == "truck|blue|ford f150" and e.zone == "main_gate"][0]
    assert truck_first_gate.start_ts == "2026-12-10T12:00:00"
    assert truck_first_gate.end_ts == "2026-12-10T12:00:30"
    assert truck_first_gate.dwell_s == 30.0


def test_entity_merge_on_and_off() -> None:
    from droneguard.config import load_rules

    p_grey = ObservedObject(label="person", color="grey", description="grey hoodie", zone="main_gate")
    p_black = ObservedObject(label="person", color="black", description="black hoodie", zone="main_gate")

    # Merge ON (rules_video.yaml): t=0 and t=1s -> 1 entity
    rules_vid = load_rules("config/rules.yaml", "config/rules_video.yaml")
    eng_on = EventEngine(rules_vid, session_id="merge_on")
    eng_on.process(_obs("F001", "2026-12-10T12:00:00", [p_grey]))
    eng_on.process(_obs("F002", "2026-12-10T12:00:01", [p_black]))
    eng_on.finalize()
    assert len(eng_on.entities) == 1
    assert len(eng_on.events) == 1

    # Merge ON: two persons in same frame -> 2 entities
    eng_two = EventEngine(rules_vid, session_id="merge_two")
    eng_two.process(_obs("F001", "2026-12-10T12:00:00", [p_grey, p_black]))
    eng_two.finalize()
    assert len(eng_two.entities) == 2

    # Merge ON: gap 30s > 10s -> 2 entities
    eng_gap = EventEngine(rules_vid, session_id="merge_gap")
    eng_gap.process(_obs("F001", "2026-12-10T12:00:00", [p_grey]))
    eng_gap.process(_obs("F002", "2026-12-10T12:00:30", [p_black]))
    eng_gap.finalize()
    assert len(eng_gap.entities) == 2

    # Merge OFF (default rules.yaml): same inputs as first test -> 2 entities
    rules_def = load_rules_config()
    eng_off = EventEngine(rules_def, session_id="merge_off")
    eng_off.process(_obs("F001", "2026-12-10T12:00:00", [p_grey]))
    eng_off.process(_obs("F002", "2026-12-10T12:00:01", [p_black]))
    eng_off.finalize()
    assert len(eng_off.entities) == 2
