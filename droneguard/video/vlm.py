"""OpenRouter Vision-Language Model client for DroneGuard frame perception."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Literal, Optional

from PIL import Image
from pydantic import BaseModel, Field, ValidationError, field_validator
import requests
import yaml

from droneguard.config import default_config_dir
from droneguard.schema import ObservedObject


logger = logging.getLogger(__name__)

_OBJECT_LABELS = {"person", "car", "truck", "bus", "motorcycle", "bicycle", "animal", "other"}
_ANIMAL_SYNONYMS = {"dog", "cat", "bird"}
_ACTIVITIES = {
    "walking",
    "running",
    "standing",
    "crouching",
    "loitering",
    "entering",
    "leaving",
    "parked",
    "driving",
    "climbing",
    "other",
    "unknown",
}
_LIGHTING_VALUES = {"day", "night", "dusk_dawn", "unknown"}
_POSTURES = {
    "standing",
    "crouching",
    "kneeling",
    "sitting",
    "lying",
    "running",
    "walking",
    "unknown",
}


def load_env_file(path: str | Path = ".env", override: bool = False) -> None:
    """Load key=value pairs from .env into os.environ (no external deps)."""
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = clean_env_value(val)
        if key and (override or key not in os.environ):
            os.environ[key] = val


def clean_env_value(val: Optional[str]) -> str:
    """Strip whitespace and matching surrounding single/double quotes."""
    if not val:
        return ""
    cleaned = val.strip()
    if len(cleaned) >= 2 and (
        (cleaned[0] == '"' and cleaned[-1] == '"')
        or (cleaned[0] == "'" and cleaned[-1] == "'")
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


class ObjectState(BaseModel):
    """Structured object perceived by the VLM in a single frame."""

    label: Literal["person", "car", "truck", "bus", "motorcycle", "bicycle", "animal", "other"] = "other"
    color: Optional[str] = None
    make_model: Optional[str] = None
    description: Optional[str] = None
    attire: Optional[str] = None
    carried_items: list[str] = Field(default_factory=list)
    posture: Literal[
        "standing",
        "crouching",
        "kneeling",
        "sitting",
        "lying",
        "running",
        "walking",
        "unknown",
    ] = "unknown"
    interacting_with: Optional[str] = None
    body_part_contact: Optional[str] = None
    activity: Literal[
        "walking",
        "running",
        "standing",
        "crouching",
        "loitering",
        "entering",
        "leaving",
        "parked",
        "driving",
        "climbing",
        "other",
        "unknown",
    ] = "unknown"
    zone: str = "unknown"
    adjacent_to_vehicle: bool = False
    bbox: Optional[list[float]] = None
    track_id: Optional[int] = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("label", mode="before")
    @classmethod
    def _coerce_label(cls, value: Any) -> str:
        s = str(value or "").strip().lower()
        if s in _OBJECT_LABELS:
            return s
        if s in _ANIMAL_SYNONYMS:
            return "animal"
        return "other"

    @field_validator("activity", mode="before")
    @classmethod
    def _coerce_activity(cls, value: Any) -> str:
        s = str(value or "").strip().lower()
        return s if s in _ACTIVITIES else "unknown"

    @field_validator("zone", mode="before")
    @classmethod
    def _coerce_zone(cls, value: Any) -> str:
        s = str(value or "").strip()
        return s if s else "unknown"

    @field_validator("posture", mode="before")
    @classmethod
    def _coerce_posture(cls, value: Any) -> str:
        s = str(value or "").strip().lower()
        return s if s in _POSTURES else "unknown"

    @field_validator("carried_items", mode="before")
    @classmethod
    def _coerce_carried_items(cls, value: Any) -> list[str]:
        if not value:
            return []
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return []


class HazardState(BaseModel):
    """Fire or smoke hazard flag perceived by the VLM."""

    fire_or_smoke: bool = False
    reason: Optional[str] = None


class FrameState(BaseModel):
    """Complete structured VLM perception of a single frame."""

    scene: str
    lighting: Literal["day", "night", "dusk_dawn", "unknown"] = "unknown"
    objects: list[ObjectState] = Field(default_factory=list)
    hazards: HazardState = Field(default_factory=HazardState)
    notable: Optional[str] = None

    @field_validator("lighting", mode="before")
    @classmethod
    def _coerce_lighting(cls, value: Any) -> str:
        s = str(value or "").strip().lower()
        return s if s in _LIGHTING_VALUES else "unknown"


class VlmResult(BaseModel):
    """Result returned by OpenRouterVlm.describe()."""

    frame_state: Optional[FrameState] = None
    model_used: str = ""
    latency_s: float = 0.0
    from_cache: bool = False
    error: Optional[str] = None
    raw_text: Optional[str] = None


FRAME_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scene", "lighting", "objects", "hazards", "notable"],
    "properties": {
        "scene": {"type": "string"},
        "lighting": {"type": "string", "enum": sorted(_LIGHTING_VALUES)},
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "label",
                    "color",
                    "make_model",
                    "description",
                    "attire",
                    "carried_items",
                    "posture",
                    "interacting_with",
                    "body_part_contact",
                    "activity",
                    "zone",
                    "adjacent_to_vehicle",
                    "confidence",
                ],
                "properties": {
                    "label": {"type": "string", "enum": sorted(_OBJECT_LABELS)},
                    "color": {"type": ["string", "null"]},
                    "make_model": {"type": ["string", "null"]},
                    "description": {"type": ["string", "null"]},
                    "attire": {"type": ["string", "null"]},
                    "carried_items": {"type": "array", "items": {"type": "string"}},
                    "posture": {"type": "string", "enum": sorted(_POSTURES)},
                    "interacting_with": {"type": ["string", "null"]},
                    "body_part_contact": {"type": ["string", "null"]},
                    "activity": {"type": "string", "enum": sorted(_ACTIVITIES)},
                    "zone": {"type": "string"},
                    "adjacent_to_vehicle": {"type": "boolean"},
                    "confidence": {"type": "number"},
                },
            },
        },
        "hazards": {
            "type": "object",
            "additionalProperties": False,
            "required": ["fire_or_smoke", "reason"],
            "properties": {
                "fire_or_smoke": {"type": "boolean"},
                "reason": {"type": ["string", "null"]},
            },
        },
        "notable": {"type": ["string", "null"]},
    },
}


def strip_code_fences(raw_text: str) -> str:
    """Remove surrounding markdown ```json ... ``` fences if present."""
    text = raw_text.strip()
    fence_match = re.match(
        r"^```(?:json)?\s*\n?(.*?)\n?```$", text, flags=re.DOTALL | re.IGNORECASE
    )
    if fence_match:
        return fence_match.group(1).strip()
    return text


def _normalize_frame_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize object bboxes (0..1 or 0..1000) before Pydantic validation."""
    objs = data.get("objects")
    if isinstance(objs, list):
        for obj in objs:
            if not isinstance(obj, dict):
                continue
            bbox = obj.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                try:
                    nums = [float(v) for v in bbox]
                except (TypeError, ValueError):
                    obj["bbox"] = None
                    continue
                if max(abs(v) for v in nums) > 1.5:
                    if max(abs(v) for v in nums) <= 1000.5:
                        nums = [v / 1000.0 for v in nums]
                    else:
                        obj["bbox"] = None
                        continue
                x1, y1, x2, y2 = [round(max(0.0, min(1.0, v)), 4) for v in nums]
                obj["bbox"] = [x1, y1, x2, y2] if (x2 > x1 and y2 > y1) else None
    return data


def _parse_frame_state_json(raw_text: str) -> tuple[Optional[FrameState], Optional[str]]:
    """Strip fences, slice first '{' to last '}', parse JSON, and validate FrameState."""
    try:
        cleaned = strip_code_fences(raw_text)
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end < start:
            return None, "bad_json: no JSON object found"
        data = json.loads(cleaned[start : end + 1])
        if isinstance(data, dict):
            data = _normalize_frame_dict(data)
        return FrameState.model_validate(data), None
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
        return None, f"bad_json: {exc}"


def _parse_batch_frame_states_json(
    raw_text: str,
) -> tuple[dict[str, tuple[FrameState, dict[str, Any]]], Optional[str]]:
    """Parse a JSON array of frame entries keyed by frame_id."""
    try:
        cleaned = strip_code_fences(raw_text)
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start == -1 or end == -1 or end < start:
            # Fallback if model wrapped a single object in {}
            s_obj, e_obj = cleaned.find("{"), cleaned.rfind("}")
            if s_obj != -1 and e_obj > s_obj:
                single = json.loads(cleaned[s_obj : e_obj + 1])
                arr = [single] if isinstance(single, dict) else []
            else:
                return {}, "bad_json: no JSON array found"
        else:
            arr = json.loads(cleaned[start : end + 1])
        if not isinstance(arr, list):
            return {}, "bad_json: expected JSON array"
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return {}, f"bad_json: {exc}"

    out: dict[str, tuple[FrameState, dict[str, Any]]] = {}
    for entry in arr:
        if not isinstance(entry, dict):
            continue
        fid = str(entry.get("frame_id") or "").strip()
        if not fid:
            continue
        norm = _normalize_frame_dict(dict(entry))
        try:
            fs = FrameState.model_validate(norm)
            out[fid] = (fs, norm)
        except ValidationError:
            continue
    return out, None


class OpenRouterVlm:
    """OpenRouter Vision-Language Model client with caching, retries, and fallback."""

    ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        api_key: str = "",
        model: str = "nvidia/nemotron-3.5-super-vl:free",
        fallback_model: str = "nvidia/nemotron-nano-12b-v2-vl:free",
        cache_dir: str | Path = "data/vlm_cache",
        replay: bool = False,
        timeout_s: float = 60.0,
        min_interval_s: float = 3.0,
        max_calls: int = 200,
        max_retries: int = 3,
    ) -> None:
        self.api_key = clean_env_value(api_key)
        self.model = clean_env_value(model)
        self.fallback_model = clean_env_value(fallback_model)
        self.cache_dir = Path(cache_dir)
        self.replay = replay
        self.timeout_s = timeout_s
        self.min_interval_s = min_interval_s
        self.max_calls = max_calls
        self.max_retries = max(0, int(max_retries))
        self.dropped_fields: set[str] = set()

        self._calls = 0
        self._cache_hits = 0
        self._failures = 0
        self._last_usage: dict[str, int] = {}
        self._total_latency_s = 0.0
        self._last_call_monotonic: Optional[float] = None

    def stats(self) -> dict[str, Any]:
        return {
            "calls": self._calls,
            "cache_hits": self._cache_hits,
            "failures": self._failures,
            "total_latency_s": round(self._total_latency_s, 3),
        }

    def _cache_key(self, image_jpeg: bytes, system_prompt: str, user_text: str) -> str:
        h = hashlib.sha256()
        h.update(image_jpeg)
        h.update(system_prompt.encode("utf-8"))
        h.update(user_text.encode("utf-8"))
        h.update(self.model.encode("utf-8"))
        h.update(b"v1")
        return h.hexdigest()

    def _pace_request(self) -> None:
        if self._last_call_monotonic is not None and self.min_interval_s > 0:
            elapsed = time.monotonic() - self._last_call_monotonic
            if elapsed < self.min_interval_s:
                time.sleep(self.min_interval_s - elapsed)

    def _build_payload(
        self,
        model_id: str,
        b64_jpeg: str,
        system_prompt: str,
        user_text: str,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_jpeg}"},
                        },
                    ],
                },
            ],
            "temperature": 0,
            "max_tokens": 900,
        }
        if "response_format" not in self.dropped_fields:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "frame_state",
                    "strict": True,
                    "schema": FRAME_SCHEMA,
                },
            }
        if "reasoning" not in self.dropped_fields:
            payload["reasoning"] = {"enabled": False}
        return payload

    def _post_with_retries(
        self,
        model_id: str,
        b64_jpeg: str,
        system_prompt: str,
        user_text: str,
    ) -> VlmResult:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        retry_waits = [1.0, 2.0, 4.0][: self.max_retries]
        dropped_retried = False
        json_retried = False

        attempt = 0
        while True:
            self._pace_request()
            payload = self._build_payload(model_id, b64_jpeg, system_prompt, user_text)
            self._calls += 1
            t0 = time.perf_counter()
            self._last_call_monotonic = time.monotonic()

            try:
                resp = requests.post(
                    self.ENDPOINT,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_s,
                )
                latency = time.perf_counter() - t0
                self._total_latency_s += latency
            except (requests.Timeout, requests.ConnectionError, requests.RequestException) as exc:
                latency = time.perf_counter() - t0
                self._total_latency_s += latency
                if attempt < len(retry_waits):
                    time.sleep(retry_waits[attempt])
                    attempt += 1
                    continue
                return VlmResult(model_used=model_id, latency_s=latency, error=str(exc))

            if resp.status_code == 400 and not dropped_retried:
                err_lower = resp.text.lower()
                changed = False
                if "response_format" in err_lower and "response_format" not in self.dropped_fields:
                    self.dropped_fields.add("response_format")
                    logger.warning("Dropping unsupported field 'response_format' for OpenRouter VLM.")
                    changed = True
                if "reasoning" in err_lower and "reasoning" not in self.dropped_fields:
                    self.dropped_fields.add("reasoning")
                    logger.warning("Dropping unsupported field 'reasoning' for OpenRouter VLM.")
                    changed = True
                if changed:
                    dropped_retried = True
                    continue
                return VlmResult(
                    model_used=model_id,
                    latency_s=latency,
                    error=f"http_400: {resp.text[:200]}",
                )

            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt < len(retry_waits):
                    ra = resp.headers.get("Retry-After")
                    wait_s = (
                        float(ra)
                        if (ra and ra.replace(".", "", 1).isdigit())
                        else retry_waits[attempt]
                    )
                    time.sleep(wait_s)
                    attempt += 1
                    continue
                return VlmResult(
                    model_used=model_id,
                    latency_s=latency,
                    error=f"http_{resp.status_code}",
                )

            if resp.status_code >= 400:
                return VlmResult(
                    model_used=model_id,
                    latency_s=latency,
                    error=f"http_{resp.status_code}: {resp.text[:200]}",
                )

            body = resp.json()
            content = (body.get("choices") or [{}])[0].get("message", {}).get("content")
            if content is None or not str(content).strip():
                if not json_retried:
                    json_retried = True
                    continue
                return VlmResult(
                    model_used=model_id,
                    latency_s=latency,
                    error="empty_response",
                    raw_text=content,
                )

            raw_text = str(content)
            frame_state, parse_err = _parse_frame_state_json(raw_text)
            if parse_err is not None or frame_state is None:
                if not json_retried:
                    json_retried = True
                    continue
                return VlmResult(
                    model_used=model_id,
                    latency_s=latency,
                    error=parse_err or "bad_json",
                    raw_text=raw_text,
                )

            return VlmResult(
                frame_state=frame_state,
                model_used=model_id,
                latency_s=latency,
                from_cache=False,
                raw_text=raw_text,
            )

    def describe_window(
        self,
        frames_jpeg: list[bytes],
        question: str = "What is the person doing relative to the vehicle?",
    ) -> Optional[str]:
        """Run a multi-frame (up to 3 frames) window query for an entity. Returns None on failure."""
        if not frames_jpeg or self.replay or not self.api_key or self._calls >= self.max_calls:
            return None
        content_parts: list[dict[str, Any]] = [{"type": "text", "text": question}]
        for jb in frames_jpeg[:3]:
            b64 = base64.b64encode(jb).decode("ascii")
            content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content_parts}],
            "temperature": 0,
            "max_tokens": 180,
        }
        try:
            self._calls += 1
            resp = requests.post(self.ENDPOINT, headers=headers, json=payload, timeout=self.timeout_s)
            if resp.status_code != 200:
                return None
            txt = (resp.json().get("choices") or [{}])[0].get("message", {}).get("content")
            return str(txt).strip() if txt else None
        except Exception:
            return None

    def describe(
        self,
        image_jpeg: bytes,
        system_prompt: str,
        user_text: str,
    ) -> VlmResult:
        """Describe a JPEG image using cache, replay, primary model, and fallback."""
        key = self._cache_key(image_jpeg, system_prompt, user_text)
        cache_file = self.cache_dir / f"{key}.json"

        # 1. Cache lookup
        if cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                raw_text = str(cached.get("raw_text", ""))
                frame_state, parse_err = _parse_frame_state_json(raw_text)
                if frame_state is not None and parse_err is None:
                    self._cache_hits += 1
                    return VlmResult(
                        frame_state=frame_state,
                        model_used=str(cached.get("model_used", self.model)),
                        latency_s=0.0,
                        from_cache=True,
                        raw_text=raw_text,
                    )
            except Exception:
                pass

        # 2. Replay mode
        if self.replay:
            self._failures += 1
            return VlmResult(model_used=self.model, error="cache_miss")

        # 3. Missing API key
        if not self.api_key:
            self._failures += 1
            return VlmResult(model_used=self.model, error="no_api_key")

        # 4. Max calls cap
        if self._calls >= self.max_calls:
            self._failures += 1
            return VlmResult(model_used=self.model, error="call_cap_reached")

        b64_jpeg = base64.b64encode(image_jpeg).decode("ascii")
        res = self._post_with_retries(self.model, b64_jpeg, system_prompt, user_text)

        # 8. Fallback model once if primary still failed
        if (
            res.error is not None
            and self.fallback_model
            and self.fallback_model != self.model
            and self._calls < self.max_calls
        ):
            res = self._post_with_retries(self.fallback_model, b64_jpeg, system_prompt, user_text)

        if res.error is not None or res.frame_state is None:
            self._failures += 1
            return res

        # 11. Write cache on success only
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_payload = {
            "key": key,
            "model_used": res.model_used,
            "raw_text": res.raw_text,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        cache_file.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")
        return res


class GeminiVlm:
    """Google Gemini Vision REST client (free-tier quota-friendly) with per-frame disk cache and batching."""

    DEFAULT_MODEL = "gemini-3.5-flash-lite"

    def __init__(
        self,
        api_key: str = "",
        model: Optional[str] = None,
        cache_dir: str | Path = "data/vlm_cache",
        replay: bool = False,
        timeout_s: float = 30.0,
        max_retries: int = 1,
        prompt_version: str = "gemini_batch_v2",
        limits_config: Any = None,
        quota_db_path: Optional[str | Path] = None,
        sleep_fn: Any = None,
    ) -> None:
        from droneguard.video.gemini_limits import (
            DEFAULT_QUOTA_DB_PATH,
            load_gemini_config,
        )

        self.limits_config = limits_config if limits_config is not None else load_gemini_config()
        self.api_key = clean_env_value(api_key)
        self.model = clean_env_value(model) or self.limits_config.model or self.DEFAULT_MODEL
        self.cache_dir = Path(cache_dir)
        self.replay = replay
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.prompt_version = prompt_version
        self.quota_db_path = Path(quota_db_path) if quota_db_path is not None else DEFAULT_QUOTA_DB_PATH
        self._sleep_fn = sleep_fn or time.sleep
        self._calls = 0
        self._cache_hits = 0
        self._failures = 0
        self._last_usage: dict[str, int] = {}

    def stats(self) -> dict[str, int]:
        return {
            "calls": self._calls,
            "cache_hits": self._cache_hits,
            "failures": self._failures,
        }

    def _frame_cache_key(self, image_jpeg: bytes, prompt_version: Optional[str] = None) -> str:
        h = hashlib.sha256()
        h.update(image_jpeg)
        h.update(self.model.encode("utf-8"))
        h.update((prompt_version or self.prompt_version).encode("utf-8"))
        return h.hexdigest()

    def _read_cached_frame(
        self,
        image_jpeg: bytes,
        prompt_version: Optional[str] = None,
    ) -> Optional[VlmResult]:
        key = self._frame_cache_key(image_jpeg, prompt_version=prompt_version)
        cache_file = self.cache_dir / f"{key}.json"
        if not cache_file.exists():
            return None
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            raw_text = str(cached.get("raw_text", ""))
            fs, parse_err = _parse_frame_state_json(raw_text)
            if fs is not None and parse_err is None:
                self._cache_hits += 1
                return VlmResult(
                    frame_state=fs,
                    model_used=str(cached.get("model_used", self.model)),
                    latency_s=0.0,
                    from_cache=True,
                    raw_text=raw_text,
                )
        except Exception:
            pass
        return None

    def _write_cached_frame(
        self,
        image_jpeg: bytes,
        raw_text: str,
        prompt_version: Optional[str] = None,
    ) -> None:
        key = self._frame_cache_key(image_jpeg, prompt_version=prompt_version)
        cache_file = self.cache_dir / f"{key}.json"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {
                    "key": key,
                    "model_used": self.model,
                    "prompt_version": prompt_version or self.prompt_version,
                    "raw_text": raw_text,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _post_generate(
        self,
        system_prompt: str,
        parts: list[dict[str, Any]],
        max_output_tokens: int = 4096,
    ) -> tuple[Optional[str], float, Optional[str]]:
        """Send one generateContent POST via single in-flight queue with RPM/RPD enforcement."""
        from droneguard.video.gemini_limits import (
            _IN_FLIGHT_LOCK,
            is_daily_429,
            mark_daily_exhausted,
            parse_retry_delay_seconds,
            reserve_daily_slot,
            wait_for_rpm_slot,
        )

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "maxOutputTokens": max_output_tokens,
            },
        }
        max_rpm_retries = max(0, int(getattr(self.limits_config, "max_rpm_retries", 3)))
        with _IN_FLIGHT_LOCK:
            for rpm_attempt in range(max_rpm_retries + 1):
                ok, _ = reserve_daily_slot(self.limits_config, db_path=self.quota_db_path)
                if not ok:
                    return None, 0.0, "daily_free_limit_reached"
                wait_for_rpm_slot(self.limits_config.rpm_limit, sleep_fn=self._sleep_fn)

                self._calls += 1
                t0 = time.perf_counter()
                try:
                    resp = requests.post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout_s,
                    )
                    latency = time.perf_counter() - t0
                except Exception as exc:
                    err = str(exc).replace(self.api_key, "***") if self.api_key else str(exc)
                    return None, time.perf_counter() - t0, err

                if resp.status_code == 429:
                    if is_daily_429(resp.text):
                        mark_daily_exhausted(self.limits_config, db_path=self.quota_db_path)
                        return None, latency, "daily_free_limit_reached"
                    if rpm_attempt < max_rpm_retries:
                        delay_s = parse_retry_delay_seconds(resp.headers, resp.text, rpm_attempt + 1)
                        self._sleep_fn(delay_s)
                        continue
                    return None, latency, "rate_limited_429"

                if resp.status_code in {401, 403}:
                    return None, latency, f"auth_error_{resp.status_code}"
                if resp.status_code >= 400:
                    snippet = resp.text[:160].replace(self.api_key, "***") if self.api_key else resp.text[:160]
                    return None, latency, f"http_{resp.status_code}: {snippet}"

                body = resp.json()
                usage = body.get("usageMetadata") or {}
                if isinstance(usage, dict):
                    self._last_usage = {
                        "prompt_tokens": int(usage.get("promptTokenCount") or 0),
                        "candidate_tokens": int(usage.get("candidatesTokenCount") or 0),
                        "total_tokens": int(usage.get("totalTokenCount") or 0),
                    }
                cands = body.get("candidates") or []
                resp_parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                raw_text = "".join(str(p.get("text") or "") for p in resp_parts).strip()
                if not raw_text:
                    return None, latency, "empty_response"
                return raw_text, latency, None
        return None, 0.0, "rate_limited_429"

    def describe_batch(
        self,
        frames: list[tuple[str, float, bytes]],
        system_prompt: str,
        zones_text: str,
        *,
        batch_size: int = 10,
        prompt_version: Optional[str] = None,
    ) -> dict[str, VlmResult]:
        """Describe timestamped frames in batches of up to 10; cache per frame; retry missing/invalid once."""
        pver = prompt_version or self.prompt_version
        results: dict[str, VlmResult] = {}
        uncached: list[tuple[str, float, bytes]] = []

        for fid, t_s, jpeg in frames:
            cached = self._read_cached_frame(jpeg, prompt_version=pver)
            if cached is not None:
                results[fid] = cached
            else:
                uncached.append((fid, t_s, jpeg))

        if not uncached:
            return results

        if self.replay:
            for fid, _, _ in uncached:
                self._failures += 1
                results[fid] = VlmResult(model_used=self.model, error="cache_miss")
            return results

        if not self.api_key:
            for fid, _, _ in uncached:
                self._failures += 1
                results[fid] = VlmResult(model_used=self.model, error="no_api_key")
            return results

        chunk_sz = max(1, min(10, int(batch_size)))
        for start_i in range(0, len(uncached), chunk_sz):
            chunk = uncached[start_i : start_i + chunk_sz]
            self._last_batch_err = None
            missing = self._run_batch_once(chunk, system_prompt, zones_text, pver, results)
            # If daily free limit was hit, stop immediately, keep partial results, do not retry
            if any(
                results.get(fid) is not None and results[fid].error == "daily_free_limit_reached"
                for fid, _, _ in chunk
            ):
                for rem_fid, _, _ in uncached[start_i + chunk_sz :]:
                    if rem_fid not in results:
                        self._failures += 1
                        results[rem_fid] = VlmResult(model_used=self.model, error="daily_free_limit_reached")
                break
            # Retry ONLY missing or invalid frames, once
            if missing and self.max_retries >= 1:
                still_missing = self._run_batch_once(missing, system_prompt, zones_text, pver, results)
                err_msg = self._last_batch_err or "missing_or_invalid_frame"
                for fid, _, _ in still_missing:
                    if fid not in results:
                        self._failures += 1
                        results[fid] = VlmResult(model_used=self.model, error=err_msg)
            else:
                err_msg = self._last_batch_err or "missing_or_invalid_frame"
                for fid, _, _ in missing:
                    if fid not in results:
                        self._failures += 1
                        results[fid] = VlmResult(model_used=self.model, error=err_msg)
        return results

    def _run_batch_once(
        self,
        chunk: list[tuple[str, float, bytes]],
        system_prompt: str,
        zones_text: str,
        prompt_version: str,
        results: dict[str, VlmResult],
    ) -> list[tuple[str, float, bytes]]:
        parts: list[dict[str, Any]] = [
            {
                "text": (
                    f"{zones_text}\n"
                    f"Frames in this batch ({len(chunk)}): "
                    + ", ".join(f"{fid} ({t_s:.1f}s)" for fid, t_s, _ in chunk)
                )
            }
        ]
        for fid, t_s, jpeg in chunk:
            parts.append({"text": f"Frame {fid} at {t_s:.1f}s:"})
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(jpeg).decode("ascii"),
                    }
                }
            )

        raw_text, latency, err = self._post_generate(system_prompt, parts, max_output_tokens=8192)
        if err is not None or raw_text is None:
            if err == "daily_free_limit_reached" or (err and (err.startswith("auth_error_") or err.startswith("http_400"))):
                for fid, _, _ in chunk:
                    self._failures += 1
                    results[fid] = VlmResult(model_used=self.model, latency_s=latency, error=err)
                return []
            self._last_batch_err = err
            return list(chunk)

        parsed_map, parse_err = _parse_batch_frame_states_json(raw_text)
        if parse_err is not None:
            self._last_batch_err = parse_err
            return list(chunk)

        missing: list[tuple[str, float, bytes]] = []
        per_frame_lat = round(latency / max(1, len(chunk)), 4)
        for fid, t_s, jpeg in chunk:
            hit = parsed_map.get(fid)
            if hit is None:
                missing.append((fid, t_s, jpeg))
                continue
            fs, norm_dict = hit
            frame_raw = json.dumps(norm_dict, ensure_ascii=False)
            self._write_cached_frame(jpeg, frame_raw, prompt_version=prompt_version)
            results[fid] = VlmResult(
                frame_state=fs,
                model_used=self.model,
                latency_s=per_frame_lat,
                from_cache=False,
                raw_text=frame_raw,
            )
        return missing

    def describe(self, image_jpeg: bytes, system_prompt: str, user_text: str) -> VlmResult:
        """Describe a single JPEG image using Google Gemini generateContent REST API."""
        cached = self._read_cached_frame(image_jpeg, prompt_version=f"{self.prompt_version}_single")
        if cached is not None:
            return cached
        if self.replay:
            self._failures += 1
            return VlmResult(model_used=self.model, error="cache_miss")
        if not self.api_key:
            self._failures += 1
            return VlmResult(model_used=self.model, error="no_api_key")

        parts = [
            {"text": user_text},
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(image_jpeg).decode("ascii"),
                }
            },
        ]
        last_err = "unknown_error"
        last_lat = 0.0
        for attempt in range(self.max_retries + 1):
            raw_text, latency, err = self._post_generate(system_prompt, parts, max_output_tokens=1200)
            last_lat = latency
            if err is not None or raw_text is None:
                last_err = err or "unknown_error"
                if (
                    last_err == "daily_free_limit_reached"
                    or last_err.startswith("auth_error_")
                    or last_err.startswith("http_400")
                ):
                    break
                if attempt < self.max_retries:
                    self._sleep_fn(1.0)
                    continue
                break
            fs, parse_err = _parse_frame_state_json(raw_text)
            if fs is not None and parse_err is None:
                self._write_cached_frame(image_jpeg, raw_text, prompt_version=f"{self.prompt_version}_single")
                return VlmResult(
                    frame_state=fs,
                    model_used=self.model,
                    latency_s=latency,
                    from_cache=False,
                    raw_text=raw_text,
                )
            last_err = parse_err or "bad_json"
            if attempt >= self.max_retries:
                break
        self._failures += 1
        return VlmResult(model_used=self.model, latency_s=last_lat, error=last_err)


def create_vlm_client(
    cache_dir: Optional[str | Path] = None,
    timeout_s: float = 30.0,
    max_retries: int = 1,
    backend: Optional[str] = None,
    replay: Optional[bool] = None,
    zones_config: Any = None,
) -> Any:
    """Select GeminiVlm (default) or OpenRouterVlm via VLM_BACKEND."""
    del zones_config
    chosen = clean_env_value(backend or os.environ.get("VLM_BACKEND", "gemini")).lower() or "gemini"

    cdir = cache_dir if cache_dir is not None else "data/vlm_cache"
    gemini_key = clean_env_value(os.environ.get("GEMINI_API_KEY", ""))
    or_key = clean_env_value(os.environ.get("OPENROUTER_API_KEY", ""))
    provider = clean_env_value(os.environ.get("VLM_PROVIDER", "")).lower()
    gemini_model = clean_env_value(os.environ.get("GEMINI_MODEL", GeminiVlm.DEFAULT_MODEL)) or GeminiVlm.DEFAULT_MODEL
    or_model = clean_env_value(os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free"))

    if chosen == "gemini" or provider == "gemini" or not or_key:
        return GeminiVlm(
            api_key=gemini_key,
            model=gemini_model,
            cache_dir=cdir,
            replay=bool(replay) if replay is not None else False,
            timeout_s=timeout_s,
            max_retries=max_retries,
        )
    fallback = clean_env_value(os.environ.get("OPENROUTER_FALLBACK_MODEL", "nvidia/nemotron-nano-12b-v2-vl:free"))
    return OpenRouterVlm(
        api_key=or_key,
        model=or_model,
        fallback_model=fallback,
        cache_dir=cdir,
        replay=bool(replay) if replay is not None else False,
        timeout_s=timeout_s,
        min_interval_s=0.0,
        max_retries=max_retries,
    )


# ---------------------------------------------------------------------------
# Temporary compatibility layer for existing perception.py / check_vlm.py /
# legacy unit tests until Steps 2-6 replace perception.py and old tests.
# ---------------------------------------------------------------------------

PROMPT_VERSION = "v3"
VLM_SYSTEM_PROMPT = (
    "You describe security-camera frames. Describe ONLY what is clearly visible in the frame. "
    "Mention every visible person group and vehicle. Never guess intent or identity. "
    "Report fire or smoke in hazards ONLY if actually visible. "
    "Return ONLY valid JSON."
)
ErrorType = Literal[
    "no_key",
    "text_only_model",
    "http_4xx",
    "rate_limited",
    "timeout",
    "bad_json",
    "empty_response",
]


class VlmConfig(BaseModel):
    base_url: str = "https://openrouter.ai/api/v1"
    timeout_s: float = 45.0
    max_retries: int = 2
    backoff_seconds: list[float] = Field(default_factory=lambda: [2.0, 5.0])
    min_call_interval_s: float = 1.0
    max_image_side: int = 768
    jpeg_quality: int = 80
    max_completion_tokens: int = 800
    reasoning: dict[str, Any] = Field(default_factory=lambda: {"enabled": False})
    use_json_schema: bool = True
    cache_dir: str = "data/vlm_cache"


class ModelCheck(BaseModel):
    ok: Optional[bool] = None
    supports_images: bool = False
    supports_json_schema: bool = False
    message: str = ""


class VlmObject(BaseModel):
    label: str
    color: Optional[str] = None
    make_model: Optional[str] = None
    activity: Optional[str] = None
    zone_hint: Optional[str] = None


class VlmHazard(BaseModel):
    type: Literal["fire", "smoke", "none"]
    confidence: Literal["low", "medium", "high"] = "medium"
    where: Optional[str] = None


class VlmResponse(BaseModel):
    scene: str
    objects: list[VlmObject] = Field(default_factory=list)
    people_count: Optional[int] = None
    vehicle_count: Optional[int] = None
    hazards: list[VlmHazard] = Field(default_factory=list)
    emergency_vehicles_visible: bool = False
    notable: Optional[str] = None
    uncertainty: Optional[str] = None


class LegacyVlmResult(BaseModel):
    ok: bool
    data: Optional[VlmResponse] = None
    error_type: Optional[ErrorType] = None
    http_status: Optional[int] = None
    latency_s: float = 0.0
    model_used: str = ""
    tokens: Optional[int] = None
    message: str = ""
    from_cache: bool = False


class VlmRunStats(BaseModel):
    attempted: int = 0
    succeeded: int = 0
    failed_by_error: dict[str, int] = Field(default_factory=dict)
    cache_hits: int = 0
    total_latency_s: float = 0.0
    average_latency_s: float = 0.0
    circuit_breaker_tripped: bool = False


def load_dotenv_if_available() -> None:
    load_env_file(".env")


def load_vlm_config(path: Optional[Path | str] = None) -> VlmConfig:
    cfg_path = Path(path) if path is not None else default_config_dir() / "vlm.yaml"
    if not cfg_path.exists():
        return VlmConfig()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = VlmConfig.model_validate(raw)
    cfg.base_url = cfg.base_url.rstrip("/")
    return cfg


def extract_first_json_object(raw_text: str) -> str:
    text = strip_code_fences(raw_text)
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return text[start:]


def parse_vlm_json(raw_text: str) -> Optional[VlmResponse]:
    try:
        data = json.loads(extract_first_json_object(raw_text))
        return VlmResponse.model_validate(data)
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
        return None


def parse_vlm_message(message: dict[str, Any]) -> tuple[Optional[VlmResponse], Optional[ErrorType], str]:
    candidates = [message.get("content"), message.get("reasoning"), message.get("reasoning_content")]
    non_empty = [str(c).strip() for c in candidates if c is not None and str(c).strip()]
    if not non_empty:
        return None, "empty_response", "VLM returned empty content and reasoning."
    for text in non_empty:
        parsed = parse_vlm_json(text)
        if parsed is not None:
            return parsed, None, ""
    return None, "bad_json", f"Could not parse JSON from VLM response: {non_empty[0][:120]!r}"


def build_user_prompt(
    ts: Optional[str] = None,
    altitude_m: Optional[float] = None,
    yolo_objects: Optional[list[ObservedObject]] = None,
    zone_names: Optional[list[str]] = None,
) -> str:
    lines = ["Describe this security-camera frame in JSON."]
    if ts:
        lines.append(f"Timestamp: {ts}")
    if altitude_m is not None:
        lines.append(f"Drone altitude: {altitude_m} m")
    if zone_names:
        lines.append(f"Property zones: {', '.join(zone_names)}")
    return "\n".join(lines)


def template_scene_description(objects: list[ObservedObject]) -> str:
    if not objects:
        return "No objects visible."
    vehicle_labels = {"car", "truck", "bus", "motorcycle"}
    vehicles = [o for o in objects if o.label in vehicle_labels]
    persons = [o for o in objects if o.label == "person"]
    parts: list[str] = []
    if vehicles:
        parts.append(f"{len(vehicles)} vehicle{'s' if len(vehicles) != 1 else ''}")
    if persons:
        parts.append(f"{len(persons)} person{'s' if len(persons) != 1 else ''}")
    if not parts:
        parts.append(f"{len(objects)} object{'s' if len(objects) != 1 else ''}")
    return " and ".join(parts) + " visible; " + "; ".join(f"{o.label} in {o.zone}" for o in objects) + "."


def should_trigger_vlm_budget(
    sample_idx: int,
    last_vlm_sample_idx: Optional[int],
    current_tracks: dict[int, str],
    prev_tracks: dict[int, str],
    current_counts: tuple[int, int],
    prev_counts: tuple[int, int],
    current_hazards: set[str],
    prev_hazards: set[str],
    every_n_frames: int = 3,
) -> bool:
    if sample_idx == 0 or current_counts != prev_counts or current_hazards != prev_hazards:
        return True
    for tid, zone in current_tracks.items():
        if tid not in prev_tracks or prev_tracks[tid] != zone:
            return True
    return last_vlm_sample_idx is None or (sample_idx - last_vlm_sample_idx) >= every_n_frames


def should_trigger_vlm(
    current_tracks: dict[int, str],
    prev_tracks: dict[int, str],
    seconds_since_last: float,
    interval_s: float = 10.0,
) -> bool:
    if not current_tracks:
        return False
    for tid, zone in current_tracks.items():
        if tid not in prev_tracks or prev_tracks[tid] != zone:
            return True
    return seconds_since_last >= interval_s


def encode_jpeg_base64(
    image_bytes_or_pil: bytes | Image.Image,
    max_side: int = 768,
    quality: int = 80,
) -> tuple[bytes, str]:
    img = image_bytes_or_pil.convert("RGB") if isinstance(image_bytes_or_pil, Image.Image) else Image.open(BytesIO(image_bytes_or_pil)).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    jpeg_bytes = buf.getvalue()
    return jpeg_bytes, base64.b64encode(jpeg_bytes).decode("ascii")


def compute_cache_key(jpeg_bytes: bytes, model_id: str, prompt_version: str = PROMPT_VERSION) -> str:
    h = hashlib.sha256()
    h.update(jpeg_bytes)
    h.update(model_id.encode("utf-8"))
    h.update(prompt_version.encode("utf-8"))
    return h.hexdigest()


_MODELS_CACHE: dict[str, list[dict[str, Any]]] = {}


def validate_model(
    model_id: str,
    base_url: str = "https://openrouter.ai/api/v1",
    timeout_s: float = 15.0,
    use_cache: bool = True,
) -> ModelCheck:
    clean_url = base_url.rstrip("/")
    clean_id = clean_env_value(model_id)
    if not clean_id:
        return ModelCheck(ok=False, message="OPENROUTER_MODEL is empty.")
    try:
        models_list = _MODELS_CACHE.get(clean_url) if use_cache else None
        if models_list is None:
            resp = requests.get(f"{clean_url}/models", timeout=timeout_s)
            resp.raise_for_status()
            models_list = resp.json().get("data", [])
            if use_cache:
                _MODELS_CACHE[clean_url] = models_list
        entry = next((m for m in models_list if m.get("id") == clean_id), None)
        if entry is None:
            return ModelCheck(ok=None, message=f"Model {clean_id!r} not found; could not verify.")
        arch = entry.get("architecture") or {}
        modalities = [str(x).lower() for x in (arch.get("input_modalities") or [])]
        supported_params = [str(x).lower() for x in (entry.get("supported_parameters") or [])]
        supports_images = "image" in modalities
        supports_schema = "response_format" in supported_params
        if not supports_images:
            return ModelCheck(
                ok=False,
                supports_images=False,
                supports_json_schema=supports_schema,
                message=f"Model {clean_id} is text-only; set OPENROUTER_MODEL to a vision model such as nvidia/nemotron-3.5-super-vl:free",
            )
        return ModelCheck(ok=True, supports_images=True, supports_json_schema=supports_schema, message=f"Model {clean_id} verified.")
    except Exception:
        return ModelCheck(ok=None, message="could not verify")


class VlmClient:
    """Legacy wrapper retained temporarily until perception.py is updated."""

    def __init__(
        self,
        max_calls: int = 30,
        cache_dir: Optional[str | Path] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        config: Optional[VlmConfig] = None,
        verify_model: bool = True,
    ) -> None:
        load_env_file(".env")
        self.cfg = config if config is not None else load_vlm_config()
        self.max_calls = max_calls
        self.cache_dir = Path(cache_dir if cache_dir is not None else self.cfg.cache_dir)
        self.api_key = clean_env_value(api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY", ""))
        self.model = clean_env_value(model if model is not None else os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free"))
        self.fallback_model = clean_env_value(fallback_model if fallback_model is not None else os.environ.get("OPENROUTER_FALLBACK_MODEL", ""))
        self.verify_model = verify_model
        self._model_check: Optional[ModelCheck] = None
        self.stats = VlmRunStats()
        self._consecutive_rate_limits = 0
        self.calls_made = 0
        self.calls_failed = 0

    def _record_failure(self, frame_id: str, result: LegacyVlmResult) -> LegacyVlmResult:
        err = result.error_type or "bad_json"
        self.stats.failed_by_error[err] = self.stats.failed_by_error.get(err, 0) + 1
        self.calls_failed += 1
        logger.warning("VLM failure frame=%s error_type=%s http_status=%s msg=%s", frame_id, err, result.http_status, result.message)
        return result

    def _call_model_with_retries(self, model_id: str, b64: str, user_prompt: str, supports_schema: bool) -> LegacyVlmResult:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        include_reasoning = True
        include_schema = supports_schema and self.cfg.use_json_schema
        total_attempts = 1 + max(0, self.cfg.max_retries)
        for attempt in range(total_attempts):
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": VLM_SYSTEM_PROMPT},
                    {"role": "user", "content": [{"type": "text", "text": user_prompt}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]},
                ],
                "temperature": 0.0,
            }
            if include_reasoning and self.cfg.reasoning is not None:
                payload["reasoning"] = self.cfg.reasoning
            if include_schema:
                payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "drone_frame_description", "strict": True, "schema": VlmResponse.model_json_schema()}}
            t0 = time.perf_counter()
            try:
                resp = requests.post(f"{self.cfg.base_url}/chat/completions", headers=headers, json=payload, timeout=self.cfg.timeout_s)
                latency = time.perf_counter() - t0
            except requests.Timeout:
                latency = time.perf_counter() - t0
                if attempt < total_attempts - 1:
                    time.sleep(self.cfg.backoff_seconds[min(attempt, len(self.cfg.backoff_seconds) - 1)])
                    continue
                return LegacyVlmResult(ok=False, error_type="timeout", latency_s=latency, model_used=model_id, message="Request timed out")
            except requests.RequestException as exc:
                return LegacyVlmResult(ok=False, error_type="http_4xx", latency_s=time.perf_counter() - t0, model_used=model_id, message=str(exc))
            if resp.status_code == 429:
                if attempt < total_attempts - 1:
                    ra = resp.headers.get("Retry-After")
                    wait_s = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else self.cfg.backoff_seconds[min(attempt, len(self.cfg.backoff_seconds) - 1)]
                    time.sleep(wait_s)
                    continue
                return LegacyVlmResult(ok=False, error_type="rate_limited", http_status=429, latency_s=latency, model_used=model_id, message="Rate limited (429)")
            if resp.status_code == 400:
                body_lower = resp.text.lower()
                if include_reasoning and ("reasoning" in body_lower or "unsupported" in body_lower):
                    include_reasoning = False
                    continue
                if include_schema and ("response_format" in body_lower or "json_schema" in body_lower):
                    include_schema = False
                    continue
                return LegacyVlmResult(ok=False, error_type="http_4xx", http_status=400, latency_s=latency, model_used=model_id, message=resp.text[:200])
            if resp.status_code >= 400:
                return LegacyVlmResult(ok=False, error_type="http_4xx", http_status=resp.status_code, latency_s=latency, model_used=model_id, message=resp.text[:200])
            body = resp.json()
            msg = (body.get("choices") or [{}])[0].get("message", {})
            parsed, err_type, err_msg = parse_vlm_message(msg)
            if parsed is not None:
                return LegacyVlmResult(ok=True, data=parsed, http_status=resp.status_code, latency_s=latency, model_used=model_id)
            return LegacyVlmResult(ok=False, error_type=err_type, http_status=resp.status_code, latency_s=latency, model_used=model_id, message=err_msg)
        return LegacyVlmResult(ok=False, error_type="http_4xx", model_used=model_id, message="Exhausted retries")

    def describe_frame(self, image: bytes | Image.Image, frame_id: str = "F000", user_prompt: Optional[str] = None) -> LegacyVlmResult:
        jpeg_bytes, b64 = encode_jpeg_base64(image, max_side=self.cfg.max_image_side, quality=self.cfg.jpeg_quality)
        cache_key = compute_cache_key(jpeg_bytes, self.model, PROMPT_VERSION)
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            cached = parse_vlm_json(cache_file.read_text(encoding="utf-8"))
            if cached is not None:
                self.stats.cache_hits += 1
                return LegacyVlmResult(ok=True, data=cached, model_used=self.model, from_cache=True)
        if not self.api_key:
            return self._record_failure(frame_id, LegacyVlmResult(ok=False, error_type="no_key", model_used=self.model, message="OPENROUTER_API_KEY missing"))
        if self.stats.circuit_breaker_tripped or self.calls_made >= self.max_calls:
            return LegacyVlmResult(ok=False, error_type="rate_limited" if self.stats.circuit_breaker_tripped else "no_key", model_used=self.model, message="Circuit breaker open or max_calls reached")
        if self._model_check is None:
            self._model_check = validate_model(self.model, base_url=self.cfg.base_url) if self.verify_model else ModelCheck(ok=True, supports_images=True, supports_json_schema=True)
        if self._model_check.ok is False and not self._model_check.supports_images:
            return self._record_failure(frame_id, LegacyVlmResult(ok=False, error_type="text_only_model", model_used=self.model, message=self._model_check.message))
        self.calls_made += 1
        self.stats.attempted += 1
        result = self._call_model_with_retries(self.model, b64, user_prompt or build_user_prompt(), True)
        if not result.ok and self.fallback_model and self.fallback_model != self.model:
            result = self._call_model_with_retries(self.fallback_model, b64, user_prompt or build_user_prompt(), True)
        if result.ok and result.data is not None:
            self._consecutive_rate_limits = 0
            self.stats.succeeded += 1
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(result.data.model_dump_json(), encoding="utf-8")
            return result
        if result.error_type == "rate_limited":
            self._consecutive_rate_limits += 1
            if self._consecutive_rate_limits >= 3:
                self.stats.circuit_breaker_tripped = True
        else:
            self._consecutive_rate_limits = 0
        return self._record_failure(frame_id, result)
