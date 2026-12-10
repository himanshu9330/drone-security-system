"""Phase 9c mocked unit tests for OpenRouter VLM integration (no network)."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image
import requests

from droneguard.config import load_zones_config
from droneguard.schema import ObservedObject
from droneguard.video.perception import merge_vlm_into_objects
from droneguard.video.vlm import (
    VlmClient,
    VlmConfig,
    VlmResponse,
    clean_env_value,
    parse_vlm_json,
    parse_vlm_message,
    should_trigger_vlm_budget,
    validate_model,
)


def _mock_resp(status_code: int, json_body: dict | None = None, text: str = "", headers: dict | None = None):
    m = MagicMock()
    m.status_code = status_code
    m.text = text
    m.headers = headers or {}
    m.json.return_value = json_body or {}
    m.raise_for_status = MagicMock()
    if status_code >= 400:
        m.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}")
    return m


def _img(color=(200, 30, 30)) -> Image.Image:
    return Image.new("RGB", (64, 64), color=color)


def test_clean_env_value_quotes_and_spaces() -> None:
    assert clean_env_value(' "nvidia/nemotron-3.5-super-vl:free" ') == "nvidia/nemotron-3.5-super-vl:free"
    assert clean_env_value(" 'model-x'  ") == "model-x"


def test_text_only_model_rejected_without_chat_call(tmp_path: Path) -> None:
    models_payload = {
        "data": [
            {
                "id": "nvidia/nemotron-3-ultra-550b-a55b:free",
                "architecture": {"input_modalities": ["text"]},
                "supported_parameters": ["response_format"],
            }
        ]
    }
    with patch("droneguard.video.vlm.requests.get", return_value=_mock_resp(200, models_payload)), \
         patch("droneguard.video.vlm.requests.post") as mock_post:
        mcheck = validate_model("nvidia/nemotron-3-ultra-550b-a55b:free", use_cache=False)
        assert mcheck.ok is False
        assert mcheck.supports_images is False
        assert "text-only" in mcheck.message

        client = VlmClient(
            cache_dir=tmp_path / "cache",
            api_key="sk-secret",
            model="nvidia/nemotron-3-ultra-550b-a55b:free",
            verify_model=True,
        )
        client._model_check = mcheck
        res = client.describe_frame(_img(), frame_id="F001")
        assert res.ok is False
        assert res.error_type == "text_only_model"
        mock_post.assert_not_called()


def test_json_parsing_variants_and_reasoning_fallback() -> None:
    raw_json = (
        '{"scene":"Driveway clear","objects":[],"people_count":0,"vehicle_count":1,'
        '"hazards":[],"emergency_vehicles_visible":true,"notable":null,"uncertainty":null}'
    )
    parsed_main = parse_vlm_json(raw_json)
    assert parsed_main is not None
    assert parsed_main.people_count == 0
    assert parsed_main.vehicle_count == 1
    assert parsed_main.emergency_vehicles_visible is True
    assert parse_vlm_json(f"```json\n{raw_json}\n```") is not None
    assert parse_vlm_json(f"Here is the JSON:\n{raw_json}\nThanks!") is not None

    parsed, err, _ = parse_vlm_message({"content": "", "reasoning": raw_json})
    assert parsed is not None
    assert err is None

    bad, err_bad, _ = parse_vlm_message({"content": "not json at all"})
    assert bad is None
    assert err_bad == "bad_json"


def test_429_retry_after_and_circuit_breaker(tmp_path: Path) -> None:
    ok_body = {
        "choices": [{"message": {"content": '{"scene":"Car","objects":[],"hazards":[]}'}}],
        "usage": {"total_tokens": 42},
    }
    cfg = VlmConfig(max_retries=1, backoff_seconds=[0.01])
    client = VlmClient(cache_dir=tmp_path / "c1", api_key="sk-test", model="vis-model", config=cfg, verify_model=False)

    with patch("droneguard.video.vlm.time.sleep") as mock_sleep, \
         patch("droneguard.video.vlm.requests.post", side_effect=[
             _mock_resp(429, headers={"Retry-After": "1"}),
             _mock_resp(200, ok_body),
         ]):
        res = client.describe_frame(_img(), frame_id="F001")
        assert res.ok is True
        mock_sleep.assert_called_once_with(1.0)

    # 3 consecutive 429 frames -> circuit breaker trips
    cfg2 = VlmConfig(max_retries=0)
    client2 = VlmClient(cache_dir=tmp_path / "c2", api_key="sk-test", model="vis-model", config=cfg2, verify_model=False)
    with patch("droneguard.video.vlm.requests.post", return_value=_mock_resp(429)) as mock_post:
        for i in range(4):
            r = client2.describe_frame(_img((i * 40, 10, 10)), frame_id=f"F{i:03d}")
            assert r.ok is False
            assert r.error_type == "rate_limited"
        assert client2.stats.circuit_breaker_tripped is True
        assert mock_post.call_count == 3  # 4th frame did not hit HTTP


def test_400_retries_without_reasoning_and_response_format(tmp_path: Path) -> None:
    ok_body = {"choices": [{"message": {"content": '{"scene":"OK","objects":[],"hazards":[]}'}}]}
    cfg = VlmConfig(max_retries=2, backoff_seconds=[0.0])
    client = VlmClient(cache_dir=tmp_path / "c3", api_key="sk-test", model="vis-model", config=cfg, verify_model=False)

    sent_payloads: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent_payloads.append(dict(json))
        if len(sent_payloads) == 1:
            return _mock_resp(400, text="Unsupported parameter: reasoning")
        if len(sent_payloads) == 2:
            return _mock_resp(400, text="Invalid response_format json_schema")
        return _mock_resp(200, ok_body)

    with patch("droneguard.video.vlm.requests.post", side_effect=fake_post):
        res = client.describe_frame(_img(), frame_id="F001")
    assert res.ok is True
    assert "reasoning" in sent_payloads[0]
    assert "reasoning" not in sent_payloads[1]
    assert "response_format" in sent_payloads[1]
    assert "response_format" not in sent_payloads[2]


def test_timeout_fallback_cache_and_no_secret_in_logs(tmp_path: Path, caplog) -> None:
    ok_body = {"choices": [{"message": {"content": '{"scene":"Fallback ok","objects":[],"hazards":[]}'}}]}
    cfg = VlmConfig(max_retries=0)
    secret_key = "sk-or-super-secret-value"
    client = VlmClient(
        cache_dir=tmp_path / "c4",
        api_key=secret_key,
        model="primary-vis",
        fallback_model="fallback-vis",
        config=cfg,
        verify_model=False,
    )

    captured_payloads: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        captured_payloads.append(json)
        if json["model"] == "primary-vis":
            raise requests.Timeout("timed out")
        return _mock_resp(200, ok_body)

    with caplog.at_level(logging.WARNING):
        with patch("droneguard.video.vlm.requests.post", side_effect=fake_post):
            res1 = client.describe_frame(_img(), frame_id="F001")
            assert res1.ok is True
            assert res1.model_used == "fallback-vis"

        # Cache hit makes NO HTTP call
        with patch("droneguard.video.vlm.requests.post") as mock_post_cached:
            res2 = client.describe_frame(_img(), frame_id="F002")
            assert res2.ok is True
            assert res2.from_cache is True
            mock_post_cached.assert_not_called()

    # Request body contains image data URL and model id; logs never contain API key
    img_url = captured_payloads[0]["messages"][1]["content"][1]["image_url"]["url"]
    assert img_url.startswith("data:image/jpeg;base64,")
    assert captured_payloads[0]["model"] == "primary-vis"
    assert secret_key not in caplog.text


def test_merge_vlm_adds_missed_objects_and_hazards() -> None:
    zones_cfg = load_zones_config()
    yolo_objs = [ObservedObject(label="truck", color="blue", zone="driveway", confidence=0.9)]
    vlm_resp = VlmResponse(
        scene="Blue Ford F150 in driveway with smoke near garage",
        objects=[
            {"label": "truck", "color": "blue", "make_model": "Ford F150", "activity": "parked", "zone_hint": "driveway"},
            {"label": "person", "color": "black", "make_model": None, "activity": "walking", "zone_hint": "main gate"},
        ],
        hazards=[{"type": "smoke", "confidence": "high", "where": "garage"}],
    )
    merged = merge_vlm_into_objects(yolo_objs, vlm_resp, zones_cfg)
    labels = [o.label for o in merged]
    assert labels == ["truck", "person", "smoke"]
    assert merged[0].make_model == "Ford F150"
    assert merged[0].source == "yolo"
    assert merged[1].confidence == 0.5
    assert merged[1].source == "vlm"
    assert merged[1].zone == "main_gate"
    assert merged[2].label == "smoke"
    assert merged[2].zone == "garage"
    assert merged[2].source == "vlm"


def test_vlm_budget_planner_triggers() -> None:
    # First frame always triggers
    assert should_trigger_vlm_budget(0, None, {}, {}, (0, 0), (0, 0), set(), set()) is True
    # No change, 1 frame since last -> False
    assert should_trigger_vlm_budget(1, 0, {1: "gate"}, {1: "gate"}, (1, 0), (1, 0), set(), set()) is False
    # Count changed -> True
    assert should_trigger_vlm_budget(1, 0, {1: "gate"}, {1: "gate"}, (2, 0), (1, 0), set(), set()) is True
    # Hazard changed -> True
    assert should_trigger_vlm_budget(1, 0, {1: "gate"}, {1: "gate"}, (1, 0), (1, 0), {"smoke"}, set()) is True
    # Zone changed -> True
    assert should_trigger_vlm_budget(1, 0, {1: "driveway"}, {1: "gate"}, (1, 0), (1, 0), set(), set()) is True
    # Every 3rd sampled frame -> True
    assert should_trigger_vlm_budget(3, 0, {1: "gate"}, {1: "gate"}, (1, 0), (1, 0), set(), set()) is True
