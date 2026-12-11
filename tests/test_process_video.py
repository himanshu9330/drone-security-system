"""Step 7 tests for rewritten scripts/process_video.py (synthetic video, stub VLM, no network)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from droneguard import queries
from droneguard.db import connect
from droneguard.video.vlm import FrameState, ObjectState, VlmResult
from scripts.process_video import build_arg_parser, main as process_video_main, run_video


def _make_video(path: Path, fps: float = 10.0, duration_s: float = 3.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(int(fps * duration_s)):
        writer.write(np.full((240, 320, 3), (i * 10) % 255, dtype=np.uint8))
    writer.release()


class _StubVlm:
    def __init__(self, states: list[FrameState] | None = None, error: str | None = None) -> None:
        self.states = states or []
        self.error = error
        self.idx = 0
        self.model = "stub-vlm"
        self.dropped_fields: set[str] = set()
        self.calls = 0

    def describe(self, image_jpeg: bytes, system_prompt: str, user_text: str) -> VlmResult:
        self.calls += 1
        if self.error is not None:
            return VlmResult(model_used=self.model, error=self.error)
        fs = self.states[min(self.idx, len(self.states) - 1)]
        self.idx += 1
        return VlmResult(frame_state=fs, model_used=self.model, latency_s=0.01)

    def stats(self) -> dict[str, object]:
        return {
            "calls": self.calls,
            "cache_hits": 0,
            "failures": self.calls if self.error else 0,
            "total_latency_s": 0.01 * self.calls,
        }


def test_run_video_pipeline_idempotency_and_night_warning(tmp_path: Path) -> None:
    vid = tmp_path / "test.mp4"
    db_path = tmp_path / "test.db"
    _make_video(vid, fps=10.0, duration_s=3.0)

    night_state = FrameState(
        scene="Person walking on sidewalk at night",
        lighting="night",
        objects=[
            ObjectState(
                label="person",
                color="black",
                description="dark hoodie",
                activity="walking",
                zone="sidewalk",
            )
        ],
    )
    stub = _StubVlm(states=[night_state])
    args = build_arg_parser().parse_args([
        "--video", str(vid),
        "--db", str(db_path),
        "--session-id", "s_vid",
        "--video-start", "2026-12-10T12:00:00",  # daytime clock vs night lighting -> warning
    ])

    sum1 = run_video(args, vlm_override=stub, frames_root=tmp_path / "frames", cache_dir=tmp_path / "cache")
    sum2 = run_video(args, vlm_override=_StubVlm(states=[night_state]), frames_root=tmp_path / "frames", cache_dir=tmp_path / "cache")

    assert sum1.frames_processed == 3
    assert sum1.objects_logged == 3
    assert sum1.entities == 1
    assert sum1.night_mismatch_warning is not None
    # Idempotent: running twice does not duplicate rows
    assert sum2.frames_processed == sum1.frames_processed
    assert sum2.objects_logged == sum1.objects_logged

    conn = connect(db_path, read_only=True)
    try:
        st = queries.session_stats(conn, "s_vid")
        assert st["frame_count"] == 3
        assert st["detection_count"] == 3
    finally:
        conn.close()


def test_run_video_error_stub_and_replay_empty_cache(tmp_path: Path, capsys) -> None:
    vid = tmp_path / "err.mp4"
    db_path = tmp_path / "err.db"
    _make_video(vid, fps=10.0, duration_s=2.0)

    args = build_arg_parser().parse_args([
        "--video", str(vid),
        "--db", str(db_path),
        "--session-id", "s_err",
    ])
    res = run_video(
        args,
        vlm_override=_StubVlm(error="timeout"),
        frames_root=tmp_path / "frames",
        cache_dir=tmp_path / "cache",
    )
    assert res.frames_processed == 2
    assert res.objects_logged == 0
    assert res.high_failure_warning is True

    # --replay with empty cache exits 0 and reports failures
    rc = process_video_main([
        "--video", str(vid),
        "--db", str(db_path),
        "--session-id", "s_rep",
        "--replay",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Failures:         2" in out
