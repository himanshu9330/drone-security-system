"""Tests for 1-in-2s sampling, 20-frame cap, 768px resize, dedupe, and gap reporting."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from droneguard.video.frames import find_unanalysed_gaps, sample_frames


def test_sample_frames_every_2s_cap_20_resize_768_and_report_gaps(tmp_path: Path) -> None:
    vid_path = tmp_path / "sample_50s.mp4"
    # 50s video at 2 fps = 100 frames, 1280x720 (> 768px)
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (1280, 720))
    for i in range(100):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Frames 10..40s are identical so dedupe skips them and creates an unanalysed gap
        if 20 <= i < 80:
            frame[:, :] = (60, 60, 60)
        else:
            frame[:, :] = ((i * 17) % 255, (i * 31) % 255, (i * 47) % 255)
            cv2.putText(frame, str(i), (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 4)
        writer.write(frame)
    writer.release()

    sampled = sample_frames(
        str(vid_path),
        fps=0.5,
        max_frames=20,
        long_side=768,
        dedup_threshold=2.5,
    )
    assert 1 <= len(sampled) <= 20

    # Check 768px max long side
    arr = np.frombuffer(sampled[0].jpeg_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert decoded is not None
    assert max(decoded.shape[0], decoded.shape[1]) == 768

    # Identical middle section produces an unanalysed time gap > 2.5s
    gaps = find_unanalysed_gaps(sampled, expected_interval_s=2.0)
    assert len(gaps) >= 1
    assert gaps[0]["gap_s"] > 2.5
