"""Step 8 comprehensive unit tests for remaining invariants."""

from __future__ import annotations

from droneguard.config import load_rules_config, load_zones_config
from droneguard.schema import Observation, ObservedObject
from droneguard.video.perception import merge_fragmented_tracks, stabilize_track_colors
from droneguard.video.vlm import VlmClient, VlmConfig


def test_color_flicker_1_in_5_stabilized() -> None:
    obs = [
        Observation(
            observation_id=f"o{i}",
            session_id="s8",
            source_type="video",
            frame_id=f"F{i}",
            timestamp=f"2026-12-10T12:00:0{i}",
            objects=[ObservedObject(label="car", color=c, track_id=3, zone="driveway")],
        )
        for i, c in enumerate(["blue", "blue", "silver", "blue", "blue"])
    ]
    out = stabilize_track_colors(obs)
    assert all(o.objects[0].color == "blue" for o in out)
    assert all(o.objects[0].color_confidence == 0.8 for o in out)


def test_merge_fragmented_tracks_does_not_merge_distant_tracks() -> None:
    obs = [
        Observation(
            observation_id="o1",
            session_id="s8",
            source_type="video",
            frame_id="F001",
            timestamp="2026-12-10T12:00:00",
            objects=[ObservedObject(label="person", track_id=1, bbox=[0.05, 0.05, 0.15, 0.20], zone="main_gate")],
        ),
        Observation(
            observation_id="o2",
            session_id="s8",
            source_type="video",
            frame_id="F002",
            timestamp="2026-12-10T12:00:01",
            objects=[ObservedObject(label="person", track_id=2, bbox=[0.80, 0.80, 0.90, 0.95], zone="perimeter")],
        ),
    ]
    merged, stats = merge_fragmented_tracks(obs)
    assert stats["raw_tracks"] == 2
    assert stats["merged_tracks"] == 2
    assert stats["merges"] == 0
    assert merged[1].objects[0].track_id == 2


def test_vlm_cap_never_exceeded(tmp_path) -> None:
    from PIL import Image

    client = VlmClient(
        max_calls=2,
        cache_dir=tmp_path / "cache",
        api_key="",
        model="nvidia/nemotron-3.5-super-vl:free",
        config=VlmConfig(),
        verify_model=False,
    )
    img = Image.new("RGB", (32, 32), color=(10, 20, 30))
    for i in range(5):
        res = client.describe_frame(img, frame_id=f"F{i:03d}")
        assert res.ok is False
        assert res.error_type == "no_key"
    assert client.calls_made == 0
