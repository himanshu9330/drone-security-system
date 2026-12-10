"""Step 4 tests: detection quality, track majority color, track merging, tiling, and VLM cross-check."""

from __future__ import annotations

import numpy as np

from droneguard.config import load_rules_config
from droneguard.schema import Observation, ObservedObject
from droneguard.video.colors import estimate_dominant_color
from droneguard.video.perception import (
    _vlm_crosscheck_warnings,
    generate_tiles,
    merge_fragmented_tracks,
    nms_boxes,
    stabilize_track_colors,
)
from droneguard.video.vlm import VlmResponse


def test_person_upper_50_color_and_track_majority_color() -> None:
    # Top 50% red jacket, bottom 50% blue jeans -> person should be 'red'
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:50, :] = [220, 20, 20]
    img[50:, :] = [20, 40, 220]
    assert estimate_dominant_color(img, [0.0, 0.0, 1.0, 1.0], label="person") == "red"

    # Track majority color across 4 frames: 3 red, 1 blue -> red with 0.75 share
    obs = [
        Observation(
            observation_id=f"o{i}",
            session_id="s4",
            source_type="video",
            frame_id=f"F{i}",
            timestamp=f"2026-12-10T12:00:0{i}",
            objects=[ObservedObject(label="truck", color=col, track_id=7, zone="driveway")],
        )
        for i, col in enumerate(["red", "red", "blue", "red"])
    ]
    stabilized = stabilize_track_colors(obs)
    assert all(o.objects[0].color == "red" for o in stabilized)
    assert all(o.objects[0].color_confidence == 0.75 for o in stabilized)


def test_merge_fragmented_tracks() -> None:
    obs = [
        Observation(
            observation_id="o1",
            session_id="s4",
            source_type="video",
            frame_id="F001",
            timestamp="2026-12-10T12:00:00",
            objects=[ObservedObject(label="person", track_id=1, bbox=[0.1, 0.1, 0.2, 0.3], zone="main_gate")],
        ),
        Observation(
            observation_id="o2",
            session_id="s4",
            source_type="video",
            frame_id="F002",
            timestamp="2026-12-10T12:00:01",
            objects=[ObservedObject(label="person", track_id=5, bbox=[0.11, 0.11, 0.21, 0.31], zone="main_gate")],
        ),
    ]
    merged, stats = merge_fragmented_tracks(obs, max_gap_s=2.0, min_iou=0.3, max_center_dist=0.10)
    assert stats["raw_tracks"] == 2
    assert stats["merged_tracks"] == 1
    assert stats["merges"] == 1
    assert merged[1].objects[0].track_id == 1


def test_tiling_nms_and_vlm_crosscheck_warnings() -> None:
    tiles = generate_tiles(1000, 800, 2, overlap=0.2)
    assert len(tiles) == 4

    kept = nms_boxes([
        ([0.1, 0.1, 0.3, 0.3], "person", 0.9, 1),
        ([0.11, 0.11, 0.29, 0.29], "person", 0.6, None),  # overlapping duplicate
        ([0.6, 0.6, 0.8, 0.8], "car", 0.8, 2),
    ])
    assert len(kept) == 2

    yolo_objs = [ObservedObject(label="person", zone="main_gate")]
    vlm = VlmResponse(scene="Crowd", people_count=4, vehicle_count=3)
    warns = _vlm_crosscheck_warnings(yolo_objs, vlm)
    assert len(warns) == 2
    assert "4 people vs 1 YOLO" in warns[0]
    assert "3 vehicles vs 0 YOLO" in warns[1]

    # Config has detection filters
    rules = load_rules_config()
    assert rules.detection.min_conf == 0.35
    assert rules.detection.min_box_area_frac == 0.0005
