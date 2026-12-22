"""Unit tests for quota-friendly batched GeminiVlm (no real network calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from droneguard.video.vlm import GeminiVlm


class _FakeResponse:
    def __init__(self, status_code: int, body: dict[str, Any], text: str = "") -> None:
        self.status_code = status_code
        self._body = body
        self.text = text or json.dumps(body)

    def json(self) -> dict[str, Any]:
        return self._body


def test_gemini_batch_20_frames_uses_2_requests_header_auth_and_cache(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, headers=None, json=None, params=None, timeout=None, **_kw):
        assert params is None, "API key must not be in query params"
        assert headers and headers.get("x-goog-api-key") == "secret-test-key"
        gen_cfg = (json or {}).get("generationConfig") or {}
        assert "temperature" not in gen_cfg
        assert "topP" not in gen_cfg
        assert "topK" not in gen_cfg
        calls.append({"url": url, "headers": headers, "json": json})

        parts = ((json or {}).get("contents") or [{}])[0].get("parts") or []
        fids = [
            p["text"].split()[1]
            for p in parts
            if isinstance(p, dict) and str(p.get("text", "")).startswith("Frame ")
        ]
        payload = [
            {
                "frame_id": fid,
                "scene": f"Night street at {fid}.",
                "lighting": "night",
                "objects": [
                    {
                        "label": "person",
                        "bbox": [100, 200, 400, 800],  # 0..1000 normalized to 0.1..0.8
                        "posture": "crouching",
                        "carried_items": ["backpack"],
                        "adjacent_to_vehicle": True,
                        "interacting_with": "car_door",
                        "body_part_contact": "hand_on_door_handle",
                        "activity": "crouching",
                        "zone": "parked_car_area",
                        "confidence": 0.85,
                    }
                ],
                "hazards": {"fire_or_smoke": False, "reason": None},
            }
            for fid in fids
        ]
        return _FakeResponse(
            200,
            {"candidates": [{"content": {"parts": [{"text": __import__("json").dumps(payload)}]}}]},
        )

    monkeypatch.setattr("droneguard.video.vlm.requests.post", fake_post)

    client = GeminiVlm(api_key="secret-test-key", cache_dir=tmp_path / "cache")
    assert client.model == "gemini-3.5-flash-lite"

    frames = [(f"F{i:03d}", float(i * 2), f"jpeg_bytes_{i}".encode()) for i in range(1, 21)]
    res1 = client.describe_batch(frames, "system", "zones")
    assert len(calls) == 2
    assert len(res1) == 20
    assert res1["F001"].frame_state is not None
    assert res1["F001"].frame_state.objects[0].bbox == [0.1, 0.2, 0.4, 0.8]
    assert res1["F001"].frame_state.objects[0].posture == "crouching"
    assert res1["F001"].frame_state.objects[0].carried_items == ["backpack"]
    assert res1["F001"].frame_state.objects[0].adjacent_to_vehicle is True

    # Repeat upload uses zero requests
    res2 = client.describe_batch(frames, "system", "zones")
    assert len(calls) == 2
    assert all(r.from_cache for r in res2.values())


def test_gemini_batch_retries_only_missing_or_invalid_frames_once(tmp_path: Path, monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_post(url: str, *, headers=None, json=None, timeout=None, **_kw):
        parts = ((json or {}).get("contents") or [{}])[0].get("parts") or []
        fids = [
            p["text"].split()[1]
            for p in parts
            if isinstance(p, dict) and str(p.get("text", "")).startswith("Frame ")
        ]
        calls.append(fids)

        if len(calls) == 1:
            # Omit F002 and make F003 invalid (missing scene)
            payload = [
                {"frame_id": "F001", "scene": "Clear street.", "lighting": "night", "objects": []},
                {"frame_id": "F003", "lighting": "night"},  # invalid: scene missing
            ]
        else:
            # Retry receives ONLY F002 and F003
            payload = [
                {"frame_id": fid, "scene": f"Recovered {fid}.", "lighting": "unknown", "objects": []}
                for fid in fids
            ]
        return _FakeResponse(
            200,
            {"candidates": [{"content": {"parts": [{"text": __import__("json").dumps(payload)}]}}]},
        )

    monkeypatch.setattr("droneguard.video.vlm.requests.post", fake_post)

    client = GeminiVlm(api_key="secret-test-key", cache_dir=tmp_path / "cache")
    frames = [(f"F{i:03d}", float(i), f"img_{i}".encode()) for i in range(1, 4)]
    res = client.describe_batch(frames, "system", "zones")

    assert calls == [["F001", "F002", "F003"], ["F002", "F003"]]
    assert res["F001"].frame_state is not None
    assert res["F002"].frame_state is not None and res["F002"].frame_state.scene == "Recovered F002."
    assert res["F003"].frame_state is not None and res["F003"].frame_state.scene == "Recovered F003."


def test_gemini_never_leaks_api_key_in_errors(tmp_path: Path, monkeypatch) -> None:
    def fake_post(*_a, **_kw):
        raise RuntimeError("Connection failed for key=my-super-secret-key")

    monkeypatch.setattr("droneguard.video.vlm.requests.post", fake_post)
    client = GeminiVlm(api_key="my-super-secret-key", cache_dir=tmp_path / "cache", max_retries=0)
    res = client.describe(b"jpeg", "sys", "usr")
    assert res.error is not None
    assert "my-super-secret-key" not in res.error


def test_pacific_midnight_resets_daily_counter(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from droneguard.video.gemini_limits import (
        GeminiLimitsConfig,
        get_quota_status,
        reserve_daily_slot,
    )

    qdb = tmp_path / "quota.db"
    cfg = GeminiLimitsConfig(model="gemini-3.5-flash-lite", rpm_limit=15, rpd_limit=10)
    before_midnight = datetime(2026, 12, 23, 7, 59, tzinfo=timezone.utc)  # 23:59 PT Dec 22
    after_midnight = datetime(2026, 12, 23, 8, 1, tzinfo=timezone.utc)   # 00:01 PT Dec 23

    ok, s1 = reserve_daily_slot(cfg, db_path=qdb, now=before_midnight)
    assert ok is True and s1["requests_used_today"] == 1

    s_next = get_quota_status(cfg, db_path=qdb, now=after_midnight)
    assert s_next["requests_used_today"] == 0
    assert s_next["requests_remaining_today"] == 10


def test_rpm_429_waits_suggested_delay_and_retries_up_to_3_times(tmp_path: Path, monkeypatch) -> None:
    from droneguard.video.gemini_limits import GeminiLimitsConfig, reset_rpm_window

    reset_rpm_window()
    sleeps: list[float] = []
    calls = 0
    models_seen: list[str] = []

    class _RespWithHeaders(_FakeResponse):
        def __init__(self, status_code: int, body: dict[str, Any], headers=None) -> None:
            super().__init__(status_code, body)
            self.headers = headers or {}

    def fake_post(url: str, *, headers=None, json=None, timeout=None, **_kw):
        nonlocal calls
        calls += 1
        models_seen.append(url.split("/models/")[1].split(":")[0])
        if calls <= 3:
            return _RespWithHeaders(
                429,
                {"error": {"message": "Rate limit per minute exceeded"}},
                headers={"Retry-After": "4"},
            )
        payload = {"scene": "Clear street.", "lighting": "night", "objects": []}
        return _RespWithHeaders(
            200,
            {"candidates": [{"content": {"parts": [{"text": __import__("json").dumps(payload)}]}}]},
        )

    monkeypatch.setattr("droneguard.video.vlm.requests.post", fake_post)
    cfg = GeminiLimitsConfig(model="gemini-3.5-flash-lite", rpm_limit=15, rpd_limit=100, max_rpm_retries=3)
    client = GeminiVlm(
        api_key="test-key",
        limits_config=cfg,
        quota_db_path=tmp_path / "quota.db",
        cache_dir=tmp_path / "cache",
        sleep_fn=sleeps.append,
    )
    res = client.describe(b"jpeg_rpm_test", "sys", "usr")
    assert res.frame_state is not None
    assert calls == 4
    assert sleeps == [4.0, 4.0, 4.0]
    assert all(m == "gemini-3.5-flash-lite" for m in models_seen)


def test_rpd_429_stops_immediately_keeps_partial_results_and_never_retries(tmp_path: Path, monkeypatch) -> None:
    from droneguard.video.gemini_limits import GeminiLimitsConfig, get_quota_status, reset_rpm_window

    reset_rpm_window()
    calls = 0

    class _RespWithHeaders(_FakeResponse):
        def __init__(self, status_code: int, body: dict[str, Any]) -> None:
            super().__init__(status_code, body)
            self.headers = {}

    def fake_post(url: str, *, headers=None, json=None, timeout=None, **_kw):
        nonlocal calls
        calls += 1
        if calls == 1:
            # First batch (F001..F010) succeeds
            payload = [
                {"frame_id": f"F{i:03d}", "scene": f"Frame {i}.", "lighting": "night", "objects": []}
                for i in range(1, 11)
            ]
            return _RespWithHeaders(
                200,
                {"candidates": [{"content": {"parts": [{"text": __import__("json").dumps(payload)}]}}]},
            )
        # Second batch hits per-day 429 -> must stop immediately without retrying
        return _RespWithHeaders(
            429,
            {"error": {"message": "GenerateRequestsPerDayPerProjectPerModel quota exceeded"}},
        )

    monkeypatch.setattr("droneguard.video.vlm.requests.post", fake_post)
    qdb = tmp_path / "quota.db"
    cfg = GeminiLimitsConfig(model="gemini-3.5-flash-lite", rpm_limit=15, rpd_limit=100, max_rpm_retries=3)
    client = GeminiVlm(
        api_key="test-key",
        limits_config=cfg,
        quota_db_path=qdb,
        cache_dir=tmp_path / "cache",
        max_retries=1,
    )
    frames = [(f"F{i:03d}", float(i), f"img_{i}".encode()) for i in range(1, 15)]
    res = client.describe_batch(frames, "sys", "zones", batch_size=10)

    # 1 call for batch 1, 1 call for batch 2 -> stopped immediately on daily 429
    assert calls == 2
    assert res["F001"].frame_state is not None
    assert res["F010"].frame_state is not None
    assert res["F011"].error == "daily_free_limit_reached"
    assert res["F014"].error == "daily_free_limit_reached"
    assert get_quota_status(cfg, db_path=qdb)["daily_limit_reached"] is True


def test_acceptance_car_tampering_raises_one_incident_and_normal_clip_raises_none(tmp_path: Path) -> None:
    from droneguard.config import load_rules, load_zones_config
    from droneguard.db import connect, init_schema
    from droneguard.pipeline import process_observations
    from droneguard.video.mapper import load_video_vocab, map_frame
    from droneguard.video.vlm import FrameState, ObjectState

    zones_cfg = load_zones_config("config/zones_footage1.yaml")
    rules_cfg = load_rules("config/rules.yaml", "config/rules_video.yaml")
    vocab = load_video_vocab()

    # 1) Car tampering clip -> raises one vehicle_tampering incident with F002..F005 (3s dwell)
    tamper_obs = []
    for idx, fid in enumerate(("F002", "F003", "F004", "F005"), start=2):
        fs = FrameState(
            scene="Person crouching beside parked car.",
            lighting="night",
            objects=[
                ObjectState(
                    label="person",
                    attire="dark hoodie",
                    carried_items=["backpack"],
                    posture="crouching",
                    activity="crouching",
                    zone="parked_car_area",
                    adjacent_to_vehicle=True,
                    interacting_with="car_door",
                    body_part_contact="hand_on_door_handle",
                    bbox=[0.2, 0.4, 0.4, 0.9],
                    confidence=0.85,
                ),
                ObjectState(
                    label="car",
                    activity="parked",
                    zone="parked_car_area",
                    bbox=[0.45, 0.5, 0.95, 0.98],
                    confidence=0.9,
                ),
            ],
        )
        tamper_obs.append(
            map_frame(
                fs,
                session_id="tamper_clip",
                frame_id=fid,
                timestamp=f"2026-12-10T02:00:0{idx}",
                image_path=None,
                zones_config=zones_cfg,
                vocab=vocab,
            )
        )

    c1 = connect(tmp_path / "tamper.db")
    init_schema(c1)
    res_tamper = process_observations(c1, "tamper_clip", tamper_obs, rules_cfg, zones_cfg)
    c1.close()
    tamper_alerts = [a for a in res_tamper.alerts if a.rule_id == "vehicle_tampering"]
    assert len(tamper_alerts) == 1
    assert tamper_alerts[0].frame_ids == ["F002", "F003", "F004", "F005"]

    # 2) Normal daytime clip -> raises zero alerts
    normal_obs = []
    for idx, fid in enumerate(("F001", "F002", "F003"), start=1):
        fs = FrameState(
            scene="Person walking past parked car on sidewalk.",
            lighting="day",
            objects=[
                ObjectState(
                    label="person",
                    attire="blue jacket",
                    posture="walking",
                    activity="walking",
                    zone="sidewalk",
                    adjacent_to_vehicle=False,
                    bbox=[0.1, 0.4, 0.25, 0.85],
                    confidence=0.85,
                ),
                ObjectState(
                    label="car",
                    activity="parked",
                    zone="parked_car_area",
                    bbox=[0.55, 0.5, 0.95, 0.95],
                    confidence=0.9,
                ),
            ],
        )
        normal_obs.append(
            map_frame(
                fs,
                session_id="normal_clip",
                frame_id=fid,
                timestamp=f"2026-12-10T12:00:0{idx}",
                image_path=None,
                zones_config=zones_cfg,
                vocab=vocab,
            )
        )

    c2 = connect(tmp_path / "normal.db")
    init_schema(c2)
    res_normal = process_observations(c2, "normal_clip", normal_obs, rules_cfg, zones_cfg)
    c2.close()
    assert res_normal.alerts == []


def test_per_visitor_daily_upload_limit_isolates_visitors(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from backend.app import create_app

    monkeypatch.setenv("DRONEGUARD_VISITOR_DAILY_UPLOADS", "1")
    app = create_app(
        demo_db=Path("data/demo.db"),
        state_db=tmp_path / "app_state.db",
        chat_db=tmp_path / "chat.db",
        uploads_dir=tmp_path / "uploads",
    )
    v1 = TestClient(app)
    v2 = TestClient(app)

    r1 = v1.post("/uploads/video", files={"file": ("a.txt", b"x", "text/plain")})
    assert r1.status_code == 400  # allowed slot, rejected on extension
    r2 = v1.post("/uploads/video", files={"file": ("b.txt", b"x", "text/plain")})
    assert r2.status_code == 429  # visitor 1 hit daily upload cap
    r_v2 = v2.post("/uploads/video", files={"file": ("c.txt", b"x", "text/plain")})
    assert r_v2.status_code == 400  # visitor 2 still has own quota


