"""Step 3 tests: VLM FrameState -> Observation mapper, vocab, logfmt, and telemetry_sim."""

from __future__ import annotations

from droneguard.config import load_zones_config
from droneguard.logfmt import observation_log_lines
from droneguard.video.mapper import load_video_vocab, map_frame
from droneguard.video.telemetry_sim import attach_telemetry, generate_telemetry
from droneguard.video.vlm import FrameState, HazardState, ObjectState


def test_map_frame_person_color_description_and_log_line() -> None:
    zones = load_zones_config("data/zones_footage1.yaml")
    vocab = load_video_vocab()

    fs = FrameState(
        scene="Person crouching near sidewalk",
        lighting="night",
        objects=[
            ObjectState(
                label="person",
                color="dark",
                description="dark hoodie and backpack",
                activity="crouching",
                zone="sidewalk",
                adjacent_to_vehicle=False,
                confidence=0.88,
            )
        ],
    )
    obs = map_frame(
        fs,
        session_id="s_map",
        frame_id="F001",
        timestamp="2026-12-10T02:00:00",
        zones_config=zones,
        vocab=vocab,
    )
    assert obs.source_type == "video"
    assert obs.lighting == "night"
    assert len(obs.objects) == 1
    obj = obs.objects[0]
    assert obj.color == "black"
    assert obj.display_name() == "Person in dark hoodie and backpack"

    lines = observation_log_lines(obs, zones, vocab)
    assert lines == ["Person in dark hoodie and backpack crouching at sidewalk, 02:00."]


def test_map_frame_unknown_zone_fog_downgrade_none_and_dog() -> None:
    zones = load_zones_config("data/zones_footage1.yaml")
    vocab = load_video_vocab()

    # Unknown zone + fog downgrade + dog->animal
    fs = FrameState(
        scene="Foggy street with a dog running",
        lighting="night",
        objects=[
            ObjectState(label="dog", color="tan", activity="running", zone="helipad"),
        ],
        hazards=HazardState(fire_or_smoke=True, reason="haze near lamp"),
    )
    obs = map_frame(
        fs,
        session_id="s_map",
        frame_id="F002",
        timestamp="2026-12-10T02:01:00",
        zones_config=zones,
        vocab=vocab,
    )
    assert obs.objects[0].label == "animal"
    assert obs.objects[0].color == "brown"
    assert obs.objects[0].zone == "unknown"
    assert obs.hazard_fire_smoke is False
    assert "unknown zone 'helipad' in F002" in obs.warnings
    assert "hazard_downgraded_fog" in obs.warnings

    # None frame_state -> vlm_unavailable
    obs_none = map_frame(
        None,
        session_id="s_map",
        frame_id="F003",
        timestamp="2026-12-10T02:02:00",
        zones_config=zones,
        vocab=vocab,
    )
    assert obs_none.objects == []
    assert obs_none.warnings == ["vlm_unavailable"]


def test_generate_telemetry_deterministic_and_bounded() -> None:
    ts_list = ["2026-12-10T02:00:00", "2026-12-10T02:01:00", "2026-12-10T02:02:00"]
    s1 = generate_telemetry(ts_list, seed=7, battery_start=95.0, battery_drain_per_min=1.0)
    s2 = generate_telemetry(ts_list, seed=7, battery_start=95.0, battery_drain_per_min=1.0)
    assert [t.model_dump() for t in s1] == [t.model_dump() for t in s2]
    assert s1[0].battery_pct == 95.0
    assert s1[1].battery_pct == 94.0
    assert s1[2].battery_pct == 93.0
    assert s1[0].lat == s1[2].lat and s1[0].lon == s1[2].lon
    assert s1[0].heading_deg == s1[2].heading_deg

    zones = load_zones_config("data/zones_footage1.yaml")
    vocab = load_video_vocab()
    obs = map_frame(None, session_id="s", frame_id="F001", timestamp=ts_list[1], zones_config=zones, vocab=vocab)
    obs_tel = attach_telemetry(obs, s1)
    assert obs_tel.telemetry == s1[1]
