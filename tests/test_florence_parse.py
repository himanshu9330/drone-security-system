"""Unit tests for droneguard/video/florence_parse.py (Phase 3)."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from droneguard.config import load_zones_config
from droneguard.video.florence_parse import load_florence_vocab, parse_florence_outputs


def test_parse_saved_phase1_f004_json() -> None:
    json_path = Path("reports/florence_smoke/Florence-2-base/video_footage1_F004.json")
    img_path = Path("data/frames/video_footage1/F004.jpg")
    if not json_path.exists() or not img_path.exists():
        pytest.skip("Phase 1 smoke outputs not present")

    rec = json.loads(json_path.read_text(encoding="utf-8"))
    zones_cfg = load_zones_config("config/zones_footage1_florence.yaml")
    vocab = load_florence_vocab()
    fs = parse_florence_outputs(
        rec["outputs"],
        image_size=tuple(rec["image_size"]),
        image_bytes=img_path.read_bytes(),
        zones_config=zones_cfg,
        vocab=vocab,
    )
    assert fs.lighting == "night"
    assert fs.scene.startswith("The image is a black and white photograph")
    labels = [o.label for o in fs.objects]
    assert "person" in labels
    assert "car" in labels
    assert "street light" not in labels
    assert "door handle" not in labels

    person = next(o for o in fs.objects if o.label == "person")
    assert person.color is None  # grey/IR night frame
    assert person.bbox is not None
    assert person.zone in {"parked_car_area", "sidewalk", "road"}
    assert person.adjacent_to_vehicle is True
    assert person.posture == "crouching"
    assert "backpack" in person.carried_items
    assert "crowbar" not in person.carried_items
    assert person.interacting_with == "car_door"
    assert person.confidence in {0.5, 0.75}


def test_parse_saved_phase1_f009_crowbar_and_hoodie() -> None:
    json_path = Path("reports/florence_smoke/Florence-2-base/video_footage2_F009.json")
    img_path = Path("data/frames/video_footage2/F009.jpg")
    if not json_path.exists() or not img_path.exists():
        pytest.skip("Phase 1 smoke outputs not present")

    rec = json.loads(json_path.read_text(encoding="utf-8"))
    vocab = load_florence_vocab()
    fs = parse_florence_outputs(
        rec["outputs"],
        image_size=tuple(rec["image_size"]),
        image_bytes=img_path.read_bytes(),
        vocab=vocab,
    )
    person = next(o for o in fs.objects if o.label == "person")
    assert person.attire is not None and "hoodie" in person.attire
    assert "backpack" in person.carried_items


def test_negative_walking_past_parked_car_not_interacting() -> None:
    zones_cfg = load_zones_config("config/zones_footage1_florence.yaml")
    vocab = load_florence_vocab()
    raw = {
        "<MORE_DETAILED_CAPTION>": {
            "<MORE_DETAILED_CAPTION>": "A person walking on the sidewalk past a parked silver car."
        },
        "<OD>": {
            "<OD>": {
                "labels": ["person", "car", "wheel"],
                "bboxes": [[300, 350, 480, 720], [450, 400, 750, 750], [470, 620, 560, 720]],
            }
        },
        "<DENSE_REGION_CAPTION>": {
            "<DENSE_REGION_CAPTION>": {
                "labels": ["person walking in blue jacket"],
                "bboxes": [[300, 350, 480, 720]],
            }
        },
        "ovd": {
            "crowbar": {
                "<OPEN_VOCABULARY_DETECTION>": {
                    "bboxes": [[320, 420, 400, 500]],
                    "bboxes_labels": ["crowbar"],
                }
            }
        },
    }
    fs = parse_florence_outputs(raw, image_size=(768, 768), zones_config=zones_cfg, vocab=vocab)
    assert [o.label for o in fs.objects] == ["person", "car"]  # wheel dropped
    person = fs.objects[0]
    assert person.adjacent_to_vehicle is True  # geometry overlap
    assert person.interacting_with is None  # NO caption evidence of contact
    assert person.body_part_contact is None
    assert person.posture == "walking"
    assert person.carried_items == []  # crowbar rejected without caption/OD support


def test_posture_aspect_ratio_fallback_crouching() -> None:
    vocab = load_florence_vocab()
    raw = {
        "<MORE_DETAILED_CAPTION>": {"<MORE_DETAILED_CAPTION>": "A person near a parked car."},
        "<OD>": {"<OD>": {"labels": ["person"], "bboxes": [[100, 400, 300, 600]]}},
    }
    # Current h/w = 200/200 = 1.0; prev standing h/w = 2.4 -> 1.0 <= 2.4 * 0.75 -> crouching
    fs = parse_florence_outputs(raw, image_size=(768, 768), vocab=vocab, prev_person_aspect=2.4)
    assert fs.objects[0].posture == "crouching"


def test_iou_tracker_links_frames_and_detects_crouch() -> None:
    from droneguard.video.florence_parse import IoUBoxTracker

    vocab = load_florence_vocab()
    tracker = IoUBoxTracker()
    f1 = {
        "<MORE_DETAILED_CAPTION>": {"<MORE_DETAILED_CAPTION>": "A person near a car."},
        "<OD>": {"<OD>": {"labels": ["person"], "bboxes": [[100, 100, 200, 340]]}},  # h/w = 2.4
    }
    f2 = {
        "<MORE_DETAILED_CAPTION>": {"<MORE_DETAILED_CAPTION>": "A person near a car."},
        "<OD>": {"<OD>": {"labels": ["person"], "bboxes": [[105, 190, 215, 330]]}},  # h/w = 1.27 <= 2.4*0.75
    }
    s1 = parse_florence_outputs(f1, image_size=(768, 768), vocab=vocab, tracker=tracker)
    s2 = parse_florence_outputs(f2, image_size=(768, 768), vocab=vocab, tracker=tracker)
    assert s1.objects[0].track_id == s2.objects[0].track_id
    assert s2.objects[0].posture == "crouching"


def test_fire_smoke_two_of_three_and_headlight_in_scene_not_cancelled() -> None:
    from droneguard.video.mapper import load_video_vocab, map_frame

    zones_cfg = load_zones_config("config/zones_footage1_florence.yaml")
    vocab = load_florence_vocab()

    # 1 of 3 (caption only) -> False
    raw_one = {
        "<MORE_DETAILED_CAPTION>": {"<MORE_DETAILED_CAPTION>": "Smoke visible near a parked car with headlight glare."},
        "<OD>": {"<OD>": {"labels": [], "bboxes": []}},
    }
    fs_one = parse_florence_outputs(raw_one, image_size=(768, 768), vocab=vocab)
    assert fs_one.hazards.fire_or_smoke is False

    # 2 of 3 (caption + OVD box) -> True, and 'headlight' in scene must NOT cancel it in map_frame
    raw_two = {
        "<MORE_DETAILED_CAPTION>": {"<MORE_DETAILED_CAPTION>": "Fire and smoke on roof near car headlight."},
        "<OD>": {"<OD>": {"labels": [], "bboxes": []}},
        "ovd": {
            "smoke": {
                "<OPEN_VOCABULARY_DETECTION>": {"bboxes": [[100, 100, 300, 300]], "bboxes_labels": ["smoke"]}
            }
        },
    }
    fs_two = parse_florence_outputs(raw_two, image_size=(768, 768), vocab=vocab)
    assert fs_two.hazards.fire_or_smoke is True
    obs = map_frame(
        fs_two,
        session_id="s_fire",
        frame_id="F001",
        timestamp="2026-12-10T02:00:00",
        zones_config=zones_cfg,
        vocab=load_video_vocab(),
    )
    assert obs.hazard_fire_smoke is True
