"""Tests for optional local detector and geometry-based near_vehicle logic."""

from __future__ import annotations

from droneguard.config import load_zones_config
from droneguard.video.detector import (
    DetectedBox,
    compute_box_distance,
    compute_iou,
    detect_objects_in_frame,
    is_near_vehicle,
    link_bags_to_persons,
)
from droneguard.video.mapper import load_video_vocab, map_frame
from droneguard.video.vlm import FrameState, HazardState, ObjectState


def test_geometry_distance_iou_and_near_vehicle() -> None:
    car = [0.55, 0.50, 0.95, 0.95]
    person_touching = [0.35, 0.60, 0.60, 0.90]
    person_far = [0.05, 0.10, 0.18, 0.40]

    assert compute_iou(car, person_touching) > 0.0
    assert compute_box_distance(car, person_touching) == 0.0
    near, dist, iou = is_near_vehicle(person_touching, [car])
    assert near is True
    assert dist == 0.0
    assert iou > 0.0

    near_far, dist_far, iou_far = is_near_vehicle(person_far, [car])
    assert near_far is False
    assert dist_far > 0.08
    assert iou_far == 0.0


def test_link_bags_to_persons() -> None:
    boxes = [
        DetectedBox(label="person", confidence=0.9, bbox=[0.35, 0.60, 0.60, 0.90]),
        DetectedBox(label="backpack", confidence=0.8, bbox=[0.32, 0.65, 0.45, 0.80]),
        DetectedBox(label="car", confidence=0.95, bbox=[0.55, 0.50, 0.95, 0.95]),
    ]
    links = link_bags_to_persons(boxes)
    assert links[0] == ["backpack"]


def test_detector_graceful_fallback_when_disabled_or_missing() -> None:
    assert detect_objects_in_frame(b"fake", enabled=False) == []
    assert detect_objects_in_frame(b"fake", model_path="nonexistent_weights.pt", enabled=True) == []


def test_mapper_uses_geometry_for_near_vehicle_and_car_retention() -> None:
    zones_cfg = load_zones_config("data/zones_footage1.yaml")
    vocab = load_video_vocab()
    fs = FrameState(
        scene="Person crouching near car.",
        lighting="night",
        objects=[
            ObjectState(
                label="person",
                color="black",
                attire="black hoodie",
                activity="crouching",
                zone="unknown",
                adjacent_to_vehicle=False,
                confidence=0.85,
            )
        ],
        hazards=HazardState(fire_or_smoke=False),
    )
    boxes = [
        DetectedBox(label="person", confidence=0.9, bbox=[0.35, 0.60, 0.60, 0.90]),
        DetectedBox(label="backpack", confidence=0.8, bbox=[0.32, 0.65, 0.45, 0.80]),
        DetectedBox(label="car", confidence=0.95, bbox=[0.55, 0.50, 0.95, 0.95]),
    ]
    obs = map_frame(
        fs,
        session_id="s1",
        frame_id="F002",
        timestamp="2026-12-10T02:00:02",
        zones_config=zones_cfg,
        vocab=vocab,
        detected_boxes=boxes,
    )
    persons = [o for o in obs.objects if o.label == "person"]
    cars = [o for o in obs.objects if o.label == "car"]
    assert len(persons) == 1
    assert persons[0].adjacent_to_vehicle is True
    assert persons[0].bbox == [0.35, 0.60, 0.60, 0.90]
    assert "backpack" in persons[0].carried_items
    assert persons[0].zone == "parked_car_area"
    assert len(cars) == 1
    assert cars[0].bbox == [0.55, 0.50, 0.95, 0.95]
