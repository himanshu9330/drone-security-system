"""Fake-backend unit tests for droneguard/video/florence.py (no torch or weights needed)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from droneguard.video.florence import FlorenceConfig, FlorenceVlm, load_florence_config


def test_load_florence_config_defaults() -> None:
    cfg = load_florence_config("config/florence.yaml")
    assert cfg.model_id == "florence-community/Florence-2-base"
    assert "<OD>" in cfg.always_tasks
    assert "<MORE_DETAILED_CAPTION>" in cfg.always_tasks
    assert "backpack" in cfg.ovd_targets


def test_florence_caching_and_replay_without_torch(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    calls: list[tuple[str, str]] = []

    def _fake_backend(_img: bytes, task: str, extra: str) -> dict[str, Any]:
        calls.append((task, extra))
        if task == "<OD>":
            return {"<OD>": {"bboxes": [[10, 20, 100, 200]], "labels": ["person"]}}
        if task == "<MORE_DETAILED_CAPTION>":
            return {"<MORE_DETAILED_CAPTION>": "A person wearing a hoodie near a parked car."}
        if task == "<DENSE_REGION_CAPTION>":
            return {"<DENSE_REGION_CAPTION>": {"bboxes": [[10, 20, 100, 200]], "labels": ["person in hoodie"]}}
        if task == "<OPEN_VOCABULARY_DETECTION>":
            return {"<OPEN_VOCABULARY_DETECTION>": {"bboxes": [[10, 20, 50, 80]], "bboxes_labels": [extra]}}
        return {}

    cfg = FlorenceConfig(cache_dir=str(tmp_path / "fcache"))
    vlm = FlorenceVlm(config=cfg, backend=_fake_backend)

    # First call: runs always + triggered tasks and writes raw task outputs to disk cache
    r1 = vlm.describe(b"img_1")
    assert r1.error is None
    assert r1.from_cache is False
    assert r1.frame_state is not None
    assert len(calls) == 2 + 1 + len(cfg.ovd_targets)
    assert vlm.stats()["calls"] == 1
    assert vlm.stats()["trigger_hits"] == 1

    cache_files = list((tmp_path / "fcache").glob("*.json"))
    assert len(cache_files) == 1
    cached_json = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert "raw_outputs" in cached_json
    assert "<OD>" in cached_json["raw_outputs"]
    assert "ovd" in cached_json["raw_outputs"]

    # Second call: hits disk cache, backend not invoked
    calls.clear()
    r2 = vlm.describe(b"img_1")
    assert r2.from_cache is True
    assert calls == []
    assert vlm.stats()["cache_hits"] == 1

    # Replay mode with no backend and torch=None works offline from cache
    replay_vlm = FlorenceVlm(config=cfg, replay=True, backend=None)
    r3 = replay_vlm.describe(b"img_1")
    assert r3.error is None
    assert r3.from_cache is True

    r_miss = replay_vlm.describe(b"img_missing")
    assert r_miss.error == "cache_miss"
    assert r_miss.frame_state is None


def test_florence_triggers_skip_when_no_person_or_keyword(tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []

    def _empty_street(_img: bytes, task: str, extra: str) -> dict[str, Any]:
        calls.append((task, extra))
        if task == "<OD>":
            return {"<OD>": {"bboxes": [[10, 20, 200, 200]], "labels": ["car"]}}
        if task == "<MORE_DETAILED_CAPTION>":
            return {"<MORE_DETAILED_CAPTION>": "An empty street with a parked car."}
        return {}

    cfg = FlorenceConfig(cache_dir=str(tmp_path / "fcache2"))
    vlm = FlorenceVlm(config=cfg, backend=_empty_street)
    res = vlm.describe(b"car_only")
    assert res.error is None
    assert calls == [("<OD>", ""), ("<MORE_DETAILED_CAPTION>", "")]
    assert vlm.stats()["trigger_hits"] == 0

    # Caption keyword trigger ("smoke") fires trigger tasks even without a person in <OD>
    calls.clear()

    def _smoke_caption(_img: bytes, task: str, extra: str) -> dict[str, Any]:
        calls.append((task, extra))
        if task == "<OD>":
            return {"<OD>": {"bboxes": [], "labels": []}}
        if task == "<MORE_DETAILED_CAPTION>":
            return {"<MORE_DETAILED_CAPTION>": "Smoke rising from a roof."}
        return {}

    vlm_smoke = FlorenceVlm(config=cfg, backend=_smoke_caption)
    res2 = vlm_smoke.describe(b"smoke_frame")
    assert res2.error is None
    assert len(calls) == 2 + 1 + len(cfg.ovd_targets)
    assert vlm_smoke.stats()["trigger_hits"] == 1


def test_florence_errors_return_vlm_result_error(tmp_path: Path) -> None:
    def _boom(_img: bytes, _task: str, _extra: str) -> dict[str, Any]:
        raise RuntimeError("cuda out of memory")

    cfg = FlorenceConfig(cache_dir=str(tmp_path / "fcache_err"))
    vlm = FlorenceVlm(config=cfg, backend=_boom)
    res = vlm.describe(b"bad_frame")
    assert res.frame_state is None
    assert res.error is not None
    assert "cuda out of memory" in res.error
    assert vlm.stats()["failures"] == 1


def test_create_vlm_client_defaults_to_florence_and_keeps_cloud_selectable(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from droneguard.video.vlm import GeminiVlm, OpenRouterVlm, create_vlm_client

    monkeypatch.delenv("VLM_BACKEND", raising=False)
    client = create_vlm_client(cache_dir=tmp_path / "fc")
    assert isinstance(client, FlorenceVlm)

    monkeypatch.setenv("VLM_BACKEND", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k-or")
    or_client = create_vlm_client(cache_dir=tmp_path / "orc")
    assert isinstance(or_client, OpenRouterVlm)

    monkeypatch.setenv("VLM_BACKEND", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "k-gem")
    gem_client = create_vlm_client(cache_dir=tmp_path / "gc")
    assert isinstance(gem_client, GeminiVlm)


def test_offline_upload_auto_mode_frames_logs_alerts_and_answers(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import cv2
    import numpy as np
    from droneguard import queries
    from droneguard.agent import ask
    from droneguard.config import load_zones_config
    from droneguard.db import connect
    from droneguard.video.jobs import clear_job_caches, get_job, start_video_job

    clear_job_caches()
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("VLM_BACKEND", "florence")

    def _no_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Network must not be called in offline Florence mode")

    monkeypatch.setattr("requests.post", _no_network)
    monkeypatch.setattr("requests.get", _no_network)

    # Create 4-second synthetic clip (2 distinct frames at fps=0.5 -> t=0s, t=2s; wait 5s -> 3 frames)
    vid_path = tmp_path / "offline.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (160, 120))
    for i in range(10):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:, :, :] = (i * 20) % 200
        cv2.rectangle(frame, (20 + i * 5, 20), (60 + i * 5, 90), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    def _fake_florence_backend(_img: bytes, task: str, extra: str) -> dict[str, Any]:
        if task == "<OD>":
            return {"<OD>": {"labels": ["person", "car"], "bboxes": [[300, 360, 480, 720], [440, 380, 760, 750]]}}
        if task == "<MORE_DETAILED_CAPTION>":
            return {"<MORE_DETAILED_CAPTION>": "A person in a black hoodie with a backpack crouches and pulls a parked car door."}
        if task == "<DENSE_REGION_CAPTION>":
            return {"<DENSE_REGION_CAPTION>": {"labels": ["person in black hoodie crouching at car door"], "bboxes": [[300, 360, 480, 720]]}}
        if task == "<OPEN_VOCABULARY_DETECTION>":
            return {"<OPEN_VOCABULARY_DETECTION>": {"bboxes": [[310, 380, 390, 520]] if extra == "backpack" else [], "bboxes_labels": [extra] if extra == "backpack" else []}}
        return {}

    zones_cfg = load_zones_config("config/zones_footage1_florence.yaml")
    florence_vlm = FlorenceVlm(
        config=FlorenceConfig(cache_dir=str(tmp_path / "fcache")),
        backend=_fake_florence_backend,
        zones_config=zones_cfg,
    )

    db_path = tmp_path / "offline.db"
    job = start_video_job(
        vid_path.read_bytes(),
        "offline.mp4",
        "offline_florence",
        fps=0.5,
        max_frames=10,
        mode="auto",
        zones_path="config/zones_footage1_florence.yaml",
        frames_root=tmp_path / "frames",
        cache_dir=tmp_path / "fcache",
        db_path=db_path,
        vlm_override=florence_vlm,
    )
    deadline = __import__("time").monotonic() + 10.0
    while __import__("time").monotonic() < deadline:
        cur = get_job(job.job_id)
        if cur is not None and cur.status in {"done", "error", "cancelled"}:
            break
        __import__("time").sleep(0.05)

    done = get_job(job.job_id)
    assert done is not None and done.status == "done", f"status={done.status if done else None} err={done.error_message if done else None}"
    assert done.mode == "vlm"

    conn = connect(db_path, read_only=True)
    try:
        frames = queries.frames_between(conn, "offline_florence", "2000-01-01T00:00:00", "2037-12-31T23:59:59")
        alerts = queries.alerts(conn, "offline_florence")
        ans = ask("any alerts?", "offline_florence", conn=conn)
    finally:
        conn.close()

    assert len(frames) >= 2
    assert len(alerts) == 1
    assert alerts[0]["rule_id"] == "vehicle_tampering"
    assert alerts[0]["severity"] == "critical"
    assert "possible vehicle tampering" in ans.text.lower()
    assert "hoodie" in ans.text.lower()
    assert "backpack" in ans.text.lower()
    assert "door" in ans.text.lower()
