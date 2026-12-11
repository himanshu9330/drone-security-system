"""Video regression test in --replay mode against cached OpenRouter VLM outputs."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from droneguard import queries
from droneguard.db import connect
from scripts.process_video import build_arg_parser, run_video


def test_footage1_replay_regression(tmp_path: Path) -> None:
    video_path = Path("data/videos/footage1.mp4")
    cache_dir = Path("data/vlm_cache")

    if not video_path.exists():
        pytest.skip("data/videos/footage1.mp4 not present")
    if not cache_dir.exists() or not any(cache_dir.glob("*.json")):
        pytest.skip("data/vlm_cache has no cached entries")

    db1 = tmp_path / "reg1.db"
    db2 = tmp_path / "reg2.db"
    args1 = build_arg_parser().parse_args([
        "--video", str(video_path),
        "--db", str(db1),
        "--session-id", "reg_footage1",
        "--video-start", "2026-12-10T02:00:00",
        "--replay",
    ])
    args2 = build_arg_parser().parse_args([
        "--video", str(video_path),
        "--db", str(db2),
        "--session-id", "reg_footage1",
        "--video-start", "2026-12-10T02:00:00",
        "--replay",
    ])

    run_video(args1, frames_root=tmp_path / "frames1", cache_dir=cache_dir)
    run_video(args2, frames_root=tmp_path / "frames2", cache_dir=cache_dir)

    c1 = connect(db1, read_only=True)
    c2 = connect(db2, read_only=True)
    try:
        entities1 = queries.entity_entry_counts(c1, "reg_footage1")
        person_entities = [e for e in entities1 if e["label"] == "person"]
        # (1) at most 1 entity with label person
        assert len(person_entities) <= 1

        alerts1 = queries.alerts(c1, "reg_footage1")
        alerts2 = queries.alerts(c2, "reg_footage1")
        # (2) no alert with rule_id fire_smoke_hazard
        assert all(a["rule_id"] != "fire_smoke_hazard" for a in alerts1)

        # (3) every alert has non-empty recommendation and >= 1 frame_id existing in frames
        frame_ids = {
            r["frame_id"]
            for r in c1.execute(
                "SELECT frame_id FROM frames WHERE session_id = ?", ("reg_footage1",)
            ).fetchall()
        }
        for al in alerts1:
            assert str(al.get("recommendation") or "").strip() != ""
            ev_fids = json.loads(al.get("frame_ids_json") or "[]")
            assert len(ev_fids) >= 1
            assert all(fid in frame_ids for fid in ev_fids)

        # (4) two runs give identical alert lists
        assert alerts1 == alerts2
    finally:
        c1.close()
        c2.close()
