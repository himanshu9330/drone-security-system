"""Phase 9 unit tests for video helpers (runs without ultralytics installed)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests

from droneguard.config import load_zones_config
from droneguard.schema import ObservedObject
from droneguard.video.colors import estimate_dominant_color
from droneguard.video.telemetry_sim import generate_telemetry_stream, nearest_telemetry
from droneguard.video.vlm import (
    VlmClient,
    parse_vlm_json,
    should_trigger_vlm,
    template_scene_description,
)
from droneguard.zones import zone_for_point


_HAS_CV2 = importlib.util.find_spec("cv2") is not None


def test_color_estimation_synthetic_rectangles() -> None:
    red_img = np.zeros((100, 100, 3), dtype=np.uint8)
    red_img[:, :] = [220, 20, 20]
    assert estimate_dominant_color(red_img) == "red"

    blue_img = np.zeros((100, 100, 3), dtype=np.uint8)
    blue_img[:, :] = [20, 40, 230]
    assert estimate_dominant_color(blue_img) == "blue"

    white_img = np.full((100, 100, 3), 245, dtype=np.uint8)
    assert estimate_dominant_color(white_img) == "white"


def test_zone_for_point_each_configured_zone() -> None:
    zones = load_zones_config()
    assert zone_for_point(0.15, 0.15, zones) == "main_gate"
    assert zone_for_point(0.50, 0.25, zones) == "driveway"
    assert zone_for_point(0.85, 0.25, zones) == "garage"
    assert zone_for_point(0.30, 0.75, zones) == "back_yard"
    assert zone_for_point(0.85, 0.75, zones) == "perimeter"


@pytest.mark.skipif(not _HAS_CV2, reason="opencv-python-headless not installed in base env")
def test_sampler_picks_1fps_from_synthetic_video(tmp_path: Path) -> None:
    import cv2
    from droneguard.video.perception import sample_video_frames

    video_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (320, 240),
    )
    for _ in range(50):  # 5 seconds at 10 FPS
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    sampled = list(sample_video_frames(video_path, fps=1.0, max_side=960))
    assert len(sampled) == 5


def test_vlm_json_parser_and_timeout_handling(tmp_path: Path) -> None:
    valid_json = (
        '{"scene": "Blue truck in driveway", '
        '"objects": [{"label": "truck", "color": "blue", "make_model": "Ford F150", "activity": "parked", "zone_hint": "driveway"}], '
        '"hazards": [], "notable": null, "uncertainty": null}'
    )
    parsed = parse_vlm_json(valid_json)
    assert parsed is not None
    assert parsed.objects[0].make_model == "Ford F150"

    fenced = f"```json\n{valid_json}\n```"
    parsed_fenced = parse_vlm_json(fenced)
    assert parsed_fenced is not None
    assert parsed_fenced.scene == "Blue truck in driveway"

    assert parse_vlm_json("{not valid json") is None

    # Timeout with requests mocked -> returns VlmResult(ok=False, error_type="timeout")
    from PIL import Image

    img = Image.new("RGB", (64, 64), color=(0, 0, 255))
    client = VlmClient(
        max_calls=5,
        cache_dir=tmp_path / "vlm_cache",
        api_key="test-key",
        model="test-model",
        verify_model=False,
    )
    client.cfg.max_retries = 0
    with patch("droneguard.video.vlm.requests.post", side_effect=requests.Timeout("timed out")):
        res = client.describe_frame(img, frame_id="F001")
    assert res.ok is False
    assert res.error_type == "timeout"
    assert client.calls_made == 1
    assert client.calls_failed == 1

    # Fallback template description works without VLM
    desc = template_scene_description(
        [
            ObservedObject(label="truck", zone="driveway"),
            ObservedObject(label="car", zone="garage"),
            ObservedObject(label="person", zone="main_gate"),
        ]
    )
    assert "2 vehicles and 1 person visible" in desc


def test_vlm_trigger_logic() -> None:
    # Empty tracks -> never trigger
    assert should_trigger_vlm({}, {}, seconds_since_last=20.0) is False
    # New track -> trigger
    assert should_trigger_vlm({1: "main_gate"}, {}, seconds_since_last=1.0) is True
    # Same track, same zone, < 10s -> do NOT trigger on every frame
    assert should_trigger_vlm({1: "main_gate"}, {1: "main_gate"}, seconds_since_last=1.0) is False
    # Track changed zone -> trigger
    assert should_trigger_vlm({1: "driveway"}, {1: "main_gate"}, seconds_since_last=1.0) is True
    # 10 seconds elapsed -> trigger
    assert should_trigger_vlm({1: "main_gate"}, {1: "main_gate"}, seconds_since_last=10.0) is True


def test_telemetry_sim_deterministic_with_seed() -> None:
    s1 = generate_telemetry_stream("2026-12-10T12:00:00", duration_s=5.0, step_s=1.0, seed=99)
    s2 = generate_telemetry_stream("2026-12-10T12:00:00", duration_s=5.0, step_s=1.0, seed=99)
    assert [t.model_dump() for t in s1] == [t.model_dump() for t in s2]
    assert nearest_telemetry(s1, "2026-12-10T12:00:02") == s1[2]
