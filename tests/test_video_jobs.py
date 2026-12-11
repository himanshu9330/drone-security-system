"""Tests for background video jobs, 20-frame cap, sha256 cache, cancel, failure tolerance, and basic mode."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import cv2
import numpy as np
import pytest

from droneguard.db import connect
from droneguard.video.jobs import (
    cancel_job,
    clear_job_caches,
    get_job,
    start_video_job,
)
from droneguard.video.vlm import FrameState, HazardState, ObjectState, VlmResult


def _make_changing_video(path: Path, fps: float = 2.0, duration_s: float = 30.0, w: int = 320, h: int = 240) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    total = int(fps * duration_s)
    for i in range(total):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        # Draw a moving bright rectangle so near-duplicate dedup keeps frames
        x = (i * 17) % max(1, w - 60)
        y = (i * 11) % max(1, h - 60)
        cv2.rectangle(frame, (x, y), (x + 55, y + 55), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def _wait_for_terminal(job_id: str, timeout_s: float = 15.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        j = get_job(job_id)
        if j is not None and j.status in {"done", "cancelled", "error"}:
            return j
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s")


def test_fake_vlm_30s_cap_20_frames_one_failure_and_sha256_cache(tmp_path: Path) -> None:
    clear_job_caches()
    vid_bytes = _make_changing_video(tmp_path / "vid30.mp4", fps=2.0, duration_s=30.0)

    class _FakeVlm:
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.calls = 0

        def describe(self, image_jpeg: bytes, system_prompt: str, user_text: str) -> VlmResult:
            with self.lock:
                self.calls += 1
                n = self.calls
            if n == 2:
                return VlmResult(model_used="fake-vl", latency_s=0.001, error="timeout")
            return VlmResult(
                frame_state=FrameState(
                    scene="Person walking near sidewalk.",
                    lighting="night",
                    objects=[ObjectState(label="person", description="dark hoodie", activity="walking", zone="sidewalk")],
                    hazards=HazardState(fire_or_smoke=False),
                ),
                model_used="fake-vl",
                latency_s=0.001,
            )

    fake = _FakeVlm()
    t0 = time.perf_counter()
    job = start_video_job(
        vid_bytes,
        "vid30.mp4",
        "test_30s",
        fps=1.0,  # would be 30 frames without cap
        max_frames=20,
        mode="vlm",
        frames_root=tmp_path / "frames",
        cache_dir=tmp_path / "vlm_cache",
        db_path=tmp_path / "job.db",
        vlm_override=fake,
    )
    done = _wait_for_terminal(job.job_id, timeout_s=10.0)
    elapsed = time.perf_counter() - t0

    assert done.status == "done"
    assert elapsed < 10.0
    assert 1 <= done.total_frames <= 20
    assert done.frames_done == done.total_frames
    assert fake.calls == done.total_frames

    # One failed frame recorded vlm_unavailable and did not stop the job
    conn = connect(done.db_path, read_only=True)
    try:
        rows = conn.execute("SELECT frame_id, warnings FROM frames WHERE session_id = ?", ("test_30s",)).fetchall()
        assert len(rows) == done.total_frames
        assert any("vlm_unavailable" in r["warnings"] for r in rows)
    finally:
        conn.close()

    # Same file sha256 is NOT reprocessed
    prev_calls = fake.calls
    cached_job = start_video_job(
        vid_bytes,
        "vid30.mp4",
        "test_30s_again",
        mode="vlm",
        frames_root=tmp_path / "frames",
        cache_dir=tmp_path / "vlm_cache",
        db_path=tmp_path / "job2.db",
        vlm_override=fake,
    )
    assert cached_job.from_file_cache is True
    assert cached_job.status == "done"
    assert fake.calls == prev_calls


def test_cancel_stops_job_between_frames(tmp_path: Path) -> None:
    clear_job_caches()
    vid_bytes = _make_changing_video(tmp_path / "cancel.mp4", fps=2.0, duration_s=10.0)

    class _SlowFakeVlm:
        def describe(self, image_jpeg: bytes, system_prompt: str, user_text: str) -> VlmResult:
            time.sleep(0.15)
            return VlmResult(
                frame_state=FrameState(scene="clear", lighting="day", objects=[]),
                model_used="slow-fake",
                latency_s=0.15,
            )

    job = start_video_job(
        vid_bytes,
        "cancel.mp4",
        "test_cancel",
        fps=1.0,
        max_frames=10,
        mode="vlm",
        frames_root=tmp_path / "frames",
        cache_dir=tmp_path / "vlm_cache",
        db_path=tmp_path / "cancel.db",
        vlm_override=_SlowFakeVlm(),
    )
    time.sleep(0.25)
    assert cancel_job(job.job_id) is True
    done = _wait_for_terminal(job.job_id, timeout_s=10.0)
    assert done.status == "cancelled"


def test_basic_motion_mode_without_api_key_and_duration_cap(tmp_path: Path) -> None:
    clear_job_caches()
    vid_bytes = _make_changing_video(tmp_path / "basic.mp4", fps=2.0, duration_s=6.0)
    job = start_video_job(
        vid_bytes,
        "basic.mp4",
        "test_basic",
        fps=0.5,
        max_frames=20,
        mode="basic",
        frames_root=tmp_path / "frames",
        db_path=tmp_path / "basic.db",
    )
    done = _wait_for_terminal(job.job_id, timeout_s=10.0)
    assert done.status == "done"
    assert done.mode == "basic"

    conn = connect(done.db_path, read_only=True)
    try:
        sess = conn.execute("SELECT notes FROM sessions WHERE session_id = ?", ("test_basic",)).fetchone()
        assert sess["notes"] == "basic"
        frames = conn.execute("SELECT description FROM frames WHERE session_id = ?", ("test_basic",)).fetchall()
        assert len(frames) >= 1
        assert all("basic:" in r["description"] for r in frames)
    finally:
        conn.close()

    # > 50 MB size limit raises friendly ValueError
    with pytest.raises(ValueError, match="upload limit"):
        start_video_job(b"0" * (50 * 1024 * 1024 + 10), "huge.mp4", "huge_vid")
