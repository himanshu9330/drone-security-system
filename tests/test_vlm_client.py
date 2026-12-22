"""Step 1 unit tests for OpenRouterVlm, FrameState schema, cache, retries, and fallback."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

from droneguard.video.vlm import FrameState, ObjectState, OpenRouterVlm


def _mock_resp(status_code: int, body: dict | None = None, text: str = "", headers: dict | None = None):
    m = MagicMock()
    m.status_code = status_code
    m.text = text
    m.headers = headers or {}
    m.json.return_value = body or {}
    return m


def _ok_payload(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def test_valid_json_caches_and_replays_without_http(tmp_path: Path) -> None:
    content = (
        '{"scene":"Clear driveway","lighting":"day",'
        '"objects":[{"label":"car","color":"blue","make_model":null,"description":"blue sedan",'
        '"activity":"parked","zone":"driveway","adjacent_to_vehicle":false,"confidence":0.9}],'
        '"hazards":{"fire_or_smoke":false,"reason":null},"notable":null}'
    )
    vlm = OpenRouterVlm(api_key="sk-test", cache_dir=tmp_path, min_interval_s=0.0)
    with patch("droneguard.video.vlm.requests.post", return_value=_mock_resp(200, _ok_payload(content))) as m_post:
        r1 = vlm.describe(b"jpeg-bytes-1", "sys", "usr")
        assert r1.error is None
        assert r1.frame_state is not None
        assert r1.from_cache is False
        assert m_post.call_count == 1

        r2 = vlm.describe(b"jpeg-bytes-1", "sys", "usr")
        assert r2.error is None
        assert r2.frame_state is not None
        assert r2.from_cache is True
        assert m_post.call_count == 1


def test_code_fences_and_chatter_parse(tmp_path: Path) -> None:
    content = (
        "Sure! Here is the JSON:\n```json\n"
        '{"scene":"Road","lighting":"night","objects":[],"hazards":{"fire_or_smoke":false,"reason":null},"notable":null}'
        "\n```\nHope this helps!"
    )
    vlm = OpenRouterVlm(api_key="sk-test", cache_dir=tmp_path, min_interval_s=0.0)
    with patch("droneguard.video.vlm.requests.post", return_value=_mock_resp(200, _ok_payload(content))):
        res = vlm.describe(b"jpeg-2", "sys", "usr")
    assert res.error is None
    assert res.frame_state is not None
    assert res.frame_state.lighting == "night"


def test_enum_coercion_for_animals_and_unknowns() -> None:
    dog = ObjectState(label="dog", activity="sprinting")
    cat = ObjectState(label="cat")
    bird = ObjectState(label="bird")
    ufo = ObjectState(label="spaceship", activity="hovering")
    fs = FrameState(scene="Yard", lighting="overcast", objects=[dog, cat, bird, ufo])

    assert dog.label == "animal"
    assert dog.activity == "unknown"
    assert cat.label == "animal"
    assert bird.label == "animal"
    assert ufo.label == "other"
    assert fs.lighting == "unknown"


def test_429_twice_then_200(tmp_path: Path) -> None:
    content = '{"scene":"OK","lighting":"day","objects":[],"hazards":{"fire_or_smoke":false,"reason":null},"notable":null}'
    vlm = OpenRouterVlm(api_key="sk-test", cache_dir=tmp_path, min_interval_s=0.0)
    with patch("droneguard.video.vlm.time.sleep") as m_sleep, \
         patch("droneguard.video.vlm.requests.post", side_effect=[
             _mock_resp(429, headers={"Retry-After": "1"}),
             _mock_resp(429),
             _mock_resp(200, _ok_payload(content)),
         ]):
        res = vlm.describe(b"jpeg-3", "sys", "usr")
    assert res.error is None
    assert res.frame_state is not None
    assert m_sleep.call_count == 2


def test_400_response_format_dropped_and_remembered(tmp_path: Path) -> None:
    content = '{"scene":"OK","lighting":"day","objects":[],"hazards":{"fire_or_smoke":false,"reason":null},"notable":null}'
    vlm = OpenRouterVlm(api_key="sk-test", cache_dir=tmp_path, min_interval_s=0.0)
    sent_payloads: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent_payloads.append(dict(json))
        if len(sent_payloads) == 1:
            return _mock_resp(400, text="Invalid parameter: response_format not supported")
        return _mock_resp(200, _ok_payload(content))

    with patch("droneguard.video.vlm.requests.post", side_effect=fake_post):
        res = vlm.describe(b"jpeg-4", "sys", "usr")
    assert res.error is None
    assert "response_format" in vlm.dropped_fields
    assert "response_format" in sent_payloads[0]
    assert "response_format" not in sent_payloads[1]


def test_primary_500_uses_fallback_model(tmp_path: Path) -> None:
    content = '{"scene":"Fallback","lighting":"day","objects":[],"hazards":{"fire_or_smoke":false,"reason":null},"notable":null}'
    vlm = OpenRouterVlm(
        api_key="sk-test",
        model="primary-m",
        fallback_model="fallback-m",
        cache_dir=tmp_path,
        min_interval_s=0.0,
    )

    def fake_post(url, headers=None, json=None, timeout=None):
        if json["model"] == "primary-m":
            return _mock_resp(500, text="server error")
        return _mock_resp(200, _ok_payload(content))

    with patch("droneguard.video.vlm.time.sleep"), \
         patch("droneguard.video.vlm.requests.post", side_effect=fake_post):
        res = vlm.describe(b"jpeg-5", "sys", "usr")
    assert res.error is None
    assert res.model_used == "fallback-m"


def test_empty_content_no_key_replay_miss_and_max_calls(tmp_path: Path) -> None:
    vlm_empty = OpenRouterVlm(api_key="sk-test", cache_dir=tmp_path / "e", min_interval_s=0.0)
    with patch("droneguard.video.vlm.requests.post", return_value=_mock_resp(200, _ok_payload(""))):
        r_empty = vlm_empty.describe(b"j1", "s", "u")
    assert r_empty.error == "empty_response"

    vlm_nokey = OpenRouterVlm(api_key="", cache_dir=tmp_path / "nk")
    assert vlm_nokey.describe(b"j2", "s", "u").error == "no_api_key"

    vlm_replay = OpenRouterVlm(api_key="sk-test", cache_dir=tmp_path / "rep", replay=True)
    assert vlm_replay.describe(b"j3", "s", "u").error == "cache_miss"

    content = '{"scene":"OK","lighting":"day","objects":[],"hazards":{"fire_or_smoke":false,"reason":null},"notable":null}'
    vlm_cap = OpenRouterVlm(api_key="sk-test", cache_dir=tmp_path / "cap", min_interval_s=0.0, max_calls=1)
    with patch("droneguard.video.vlm.requests.post", return_value=_mock_resp(200, _ok_payload(content))):
        assert vlm_cap.describe(b"j4", "s", "u").error is None
        assert vlm_cap.describe(b"j5", "s", "u").error == "call_cap_reached"


def test_gemini_vlm_and_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from droneguard.video.vlm import GeminiVlm, create_vlm_client

    monkeypatch.setenv("VLM_BACKEND", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "g-test-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    client = create_vlm_client(cache_dir=tmp_path / "gcache")
    assert isinstance(client, GeminiVlm)
    assert client.model == "gemini-2.5-flash"

    fake_body = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "scene": "Person prying ATM with crowbar.",
                                    "lighting": "night",
                                    "objects": [
                                        {
                                            "label": "person",
                                            "color": "grey",
                                            "attire": "grey hoodie",
                                            "carried_items": ["backpack", "crowbar"],
                                            "posture": "crouching",
                                            "interacting_with": "atm",
                                            "body_part_contact": "crowbar_on_atm",
                                            "activity": "crouching",
                                            "zone": "unknown",
                                            "adjacent_to_vehicle": False,
                                            "confidence": 0.9,
                                        }
                                    ],
                                    "hazards": {"fire_or_smoke": False, "reason": None},
                                    "notable": None,
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    from unittest.mock import MagicMock
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = fake_body
    with patch("requests.post", return_value=mock_resp):
        res = client.describe(b"atm_jpg", "sys", "usr")
    assert res.error is None
    assert res.frame_state is not None
    assert "crowbar" in res.frame_state.objects[0].carried_items
    assert res.frame_state.objects[0].interacting_with == "atm"
