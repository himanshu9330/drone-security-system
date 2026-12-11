"""Step 2 tests: frame sampler, polygon-free zones, prompt builder, and SceneMemory."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from droneguard.config import load_zones_config
from droneguard.video.frames import sample_frames, save_keyframes
from droneguard.video.prompts import SYSTEM_PROMPT, build_user_text
from droneguard.video.scene_memory import SceneMemory
from droneguard.video.vlm import FrameState, ObjectState
from droneguard.zones import resolve_zone_alias


def _make_synthetic_video(path: Path, fps: float = 10.0, duration_s: float = 5.0, w: int = 1280, h: int = 960) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(int(fps * duration_s)):
        frame = np.full((h, w, 3), (i * 5) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_sample_frames_and_save_keyframes(tmp_path: Path) -> None:
    vid = tmp_path / "clip.mp4"
    _make_synthetic_video(vid, fps=10.0, duration_s=5.0, w=1280, h=960)

    frames = sample_frames(vid, fps=1.0, max_frames=60, long_side=768)
    assert 5 <= len(frames) <= 6
    assert frames[0].frame_id == "F001"
    assert frames[0].index == 1
    assert all(frames[i].t_seconds < frames[i + 1].t_seconds for i in range(len(frames) - 1))

    # Verify decoded JPEG longer side <= 768
    arr = np.frombuffer(frames[0].jpeg_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert max(decoded.shape[:2]) <= 768

    # max_frames respected
    capped = sample_frames(vid, fps=1.0, max_frames=2)
    assert len(capped) == 2

    # save_keyframes writes JPEGs
    written = save_keyframes(capped, tmp_path / "kf")
    assert set(written.keys()) == {"F001", "F002"}
    assert Path(written["F001"]).exists()

    # Bad path raises ValueError
    with pytest.raises(ValueError):
        sample_frames(tmp_path / "missing.mp4")


def test_scene_memory_and_prompt_builder() -> None:
    mem = SceneMemory(max_items=3)
    fs1 = FrameState(
        scene="Person walking",
        objects=[ObjectState(label="person", description="dark hoodie", activity="walking", zone="sidewalk")],
    )
    fs2 = FrameState(scene="Empty", objects=[])

    mem.add(0.0, fs1)
    mem.add(1.0, None)
    mem.add(2.0, fs2)
    mem.add(3.0, fs1)

    lines = mem.lines()
    assert len(lines) == 3
    assert lines == [
        "t=1s: frame unavailable",
        "t=2s: nothing visible",
        "t=3s: person (dark hoodie) walking in sidewalk",
    ]

    zones = load_zones_config("data/zones_footage1.yaml")
    user_text = build_user_text(zones, lines, 4.0)
    assert "sidewalk" in user_text
    assert "road" in user_text
    assert "parked_car_area" in user_text
    assert "t=1s: frame unavailable" in user_text
    assert "t=3s: person (dark hoodie) walking in sidewalk" in user_text
    assert "Current frame time offset: 4s." in user_text
    assert "Fog, mist, haze" in SYSTEM_PROMPT


def test_zones_footage1_loads_without_polygons_and_unknown_resolves() -> None:
    zones = load_zones_config("data/zones_footage1.yaml")
    assert zones.zone_names() == {"sidewalk", "road", "parked_car_area"}
    assert all(z.polygon is None for z in zones.zones)
    assert resolve_zone_alias("sidewalk", zones) == "sidewalk"
    assert resolve_zone_alias("rooftop_mart", zones) == "unknown"
