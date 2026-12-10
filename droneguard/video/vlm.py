"""Event-triggered OpenRouter VLM enrichment with model validation, cache, and circuit breaker."""

from __future__ import annotations

import base64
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
from pydantic import BaseModel, Field, ValidationError
import requests
import yaml

from droneguard.config import default_config_dir
from droneguard.schema import ObservedObject


logger = logging.getLogger(__name__)

PROMPT_VERSION = "v3"

VLM_SYSTEM_PROMPT = (
    "You describe security-camera frames. Describe ONLY what is clearly visible in the frame. "
    "Mention every visible person group and vehicle. Never guess intent or identity. "
    "Report fire or smoke in hazards ONLY if actually visible. "
    "Return ONLY valid JSON matching the schema: "
    "{scene: str, objects: [{label, color, make_model, activity, zone_hint}], "
    "people_count: int|null, vehicle_count: int|null, "
    "hazards: [{type: 'fire'|'smoke'|'none', confidence: 'low'|'medium'|'high', where}], "
    "emergency_vehicles_visible: bool, notable: str|null, uncertainty: str|null}."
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


class VlmResult(BaseModel):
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


def load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def load_vlm_config(path: Optional[Path | str] = None) -> VlmConfig:
    cfg_path = Path(path) if path is not None else default_config_dir() / "vlm.yaml"
    if not cfg_path.exists():
        return VlmConfig()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = VlmConfig.model_validate(raw)
    cfg.base_url = cfg.base_url.rstrip("/")
    return cfg


def strip_code_fences(raw_text: str) -> str:
    """Remove surrounding markdown ```json ... ``` fences if present."""
    text = raw_text.strip()
    fence_match = re.match(
        r"^```(?:json)?\s*\n?(.*?)\n?```$", text, flags=re.DOTALL | re.IGNORECASE
    )
    if fence_match:
        return fence_match.group(1).strip()
    return text


def extract_first_json_object(raw_text: str) -> str:
    """Extract the first balanced {...} JSON object from text."""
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
    """Parse and Pydantic-validate VLM JSON output; return None on any error."""
    try:
        candidate = extract_first_json_object(raw_text)
        data = json.loads(candidate)
        return VlmResponse.model_validate(data)
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
        return None


def parse_vlm_message(message: dict[str, Any]) -> tuple[Optional[VlmResponse], Optional[ErrorType], str]:
    """Parse VLM chat message, checking content then reasoning/reasoning_content."""
    candidates = [
        message.get("content"),
        message.get("reasoning"),
        message.get("reasoning_content"),
    ]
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
    """Build context-rich user prompt for the VLM."""
    lines = ["Describe this security-camera frame in JSON."]
    if ts:
        lines.append(f"Timestamp: {ts}")
    if altitude_m is not None:
        lines.append(f"Drone altitude: {altitude_m} m")
    if zone_names:
        lines.append(f"Property zones: {', '.join(zone_names)}")
    if yolo_objects:
        hints = ", ".join(f"{o.color or ''} {o.label} in {o.zone}".strip() for o in yolo_objects)
        lines.append(f"YOLO hints (may be incomplete): {hints}")
    else:
        lines.append("YOLO hints (may be incomplete): none detected")
    return "\n".join(lines)


def template_scene_description(objects: list[ObservedObject]) -> str:
    """Deterministic fallback scene description generated from YOLO detections."""
    if not objects:
        return "No objects visible."

    vehicle_labels = {"car", "truck", "bus", "motorcycle"}
    vehicles = [o for o in objects if o.label in vehicle_labels]
    persons = [o for o in objects if o.label == "person"]
    others = [o for o in objects if o.label not in vehicle_labels and o.label != "person"]

    parts: list[str] = []
    if vehicles:
        parts.append(f"{len(vehicles)} vehicle{'s' if len(vehicles) != 1 else ''}")
    if persons:
        parts.append(f"{len(persons)} person{'s' if len(persons) != 1 else ''}")
    if others:
        parts.append(f"{len(others)} other object{'s' if len(others) != 1 else ''}")

    summary_head = " and ".join(parts) + " visible"
    details = "; ".join(f"{o.label} in {o.zone}" for o in objects)
    return f"{summary_head}; {details}."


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
    """Budget planner: first frame, count change, hazard change, zone change, or every Nth frame."""
    if sample_idx == 0:
        return True
    if current_counts != prev_counts:
        return True
    if current_hazards != prev_hazards:
        return True
    for tid, zone in current_tracks.items():
        if tid not in prev_tracks or prev_tracks[tid] != zone:
            return True
    if last_vlm_sample_idx is None or (sample_idx - last_vlm_sample_idx) >= every_n_frames:
        return True
    return False


def should_trigger_vlm(
    current_tracks: dict[int, str],
    prev_tracks: dict[int, str],
    seconds_since_last: float,
    interval_s: float = 10.0,
) -> bool:
    """Return True only when a new track appears, a track changes zone, or interval_s elapsed."""
    if not current_tracks:
        return False
    for tid, zone in current_tracks.items():
        if tid not in prev_tracks:
            return True
        if prev_tracks[tid] != zone:
            return True
    return seconds_since_last >= interval_s


def encode_jpeg_base64(
    image_bytes_or_pil: bytes | Image.Image,
    max_side: int = 768,
    quality: int = 80,
) -> tuple[bytes, str]:
    """Resize image to max_side and return (jpeg_bytes, base64_jpeg_str)."""
    if isinstance(image_bytes_or_pil, Image.Image):
        img = image_bytes_or_pil.convert("RGB")
    else:
        img = Image.open(BytesIO(image_bytes_or_pil)).convert("RGB")

    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    jpeg_bytes = buf.getvalue()
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    return jpeg_bytes, b64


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
    """Verify via OpenRouter /models that model_id supports image input and response_format."""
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
            return ModelCheck(
                ok=None,
                message=f"Model {clean_id!r} not found in /models list; could not verify.",
            )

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
                message=(
                    f"Model {clean_id} is text-only; set OPENROUTER_MODEL to a vision model "
                    "such as nvidia/nemotron-3.5-super-vl:free"
                ),
            )

        return ModelCheck(
            ok=True,
            supports_images=True,
            supports_json_schema=supports_schema,
            message=f"Model {clean_id} verified (images=True, json_schema={supports_schema}).",
        )
    except Exception:
        return ModelCheck(ok=None, message="could not verify")


class VlmClient:
    """OpenRouter VLM client with model check, disk cache, retry/backoff, fallback, and circuit breaker."""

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
        load_dotenv_if_available()
        self.cfg = config if config is not None else load_vlm_config()
        self.max_calls = max_calls
        self.cache_dir = Path(cache_dir if cache_dir is not None else self.cfg.cache_dir)
        self.api_key = clean_env_value(
            api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY", "")
        )
        self.model = clean_env_value(
            model
            if model is not None
            else os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
        )
        self.fallback_model = clean_env_value(
            fallback_model
            if fallback_model is not None
            else os.environ.get("OPENROUTER_FALLBACK_MODEL", "")
        )
        self.verify_model = verify_model
        self._model_check: Optional[ModelCheck] = None
        self.stats = VlmRunStats()
        self._consecutive_rate_limits = 0
        self._last_http_call_monotonic: Optional[float] = None
        self.calls_made = 0
        self.calls_failed = 0

    def _record_failure(self, frame_id: str, result: VlmResult) -> VlmResult:
        err = result.error_type or "bad_json"
        self.stats.failed_by_error[err] = self.stats.failed_by_error.get(err, 0) + 1
        self.calls_failed += 1
        logger.warning(
            "VLM failure frame=%s error_type=%s http_status=%s msg=%s",
            frame_id,
            err,
            result.http_status,
            result.message,
        )
        return result

    def _check_model_once(self) -> ModelCheck:
        if self._model_check is None:
            if self.verify_model:
                self._model_check = validate_model(self.model, base_url=self.cfg.base_url)
            else:
                self._model_check = ModelCheck(ok=True, supports_images=True, supports_json_schema=True)
        return self._model_check

    def _build_payload(
        self,
        model_id: str,
        b64: str,
        user_prompt: str,
        include_reasoning: bool,
        include_schema: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": VLM_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                },
            ],
            "max_completion_tokens": self.cfg.max_completion_tokens,
            "temperature": 0.0,
        }
        if include_reasoning and self.cfg.reasoning is not None:
            payload["reasoning"] = self.cfg.reasoning
        if include_schema and self.cfg.use_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "drone_frame_description",
                    "strict": True,
                    "schema": VlmResponse.model_json_schema(),
                },
            }
        return payload

    def _call_model_with_retries(
        self,
        model_id: str,
        b64: str,
        user_prompt: str,
        supports_schema: bool,
    ) -> VlmResult:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "DroneGuard",
            "X-Title": "DroneGuard",
        }
        include_reasoning = True
        include_schema = supports_schema and self.cfg.use_json_schema

        total_attempts = 1 + max(0, self.cfg.max_retries)
        for attempt in range(total_attempts):
            payload = self._build_payload(
                model_id, b64, user_prompt, include_reasoning, include_schema
            )
            t0 = time.perf_counter()
            try:
                resp = requests.post(
                    f"{self.cfg.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=self.cfg.timeout_s,
                )
                latency = time.perf_counter() - t0
            except requests.Timeout:
                latency = time.perf_counter() - t0
                if attempt < total_attempts - 1:
                    wait_s = self.cfg.backoff_seconds[min(attempt, len(self.cfg.backoff_seconds) - 1)]
                    time.sleep(wait_s)
                    continue
                return VlmResult(
                    ok=False,
                    error_type="timeout",
                    latency_s=latency,
                    model_used=model_id,
                    message="Request timed out",
                )
            except requests.RequestException as exc:
                latency = time.perf_counter() - t0
                return VlmResult(
                    ok=False,
                    error_type="http_4xx",
                    latency_s=latency,
                    model_used=model_id,
                    message=str(exc),
                )

            status = resp.status_code
            if status == 429:
                if attempt < total_attempts - 1:
                    ra = resp.headers.get("Retry-After")
                    wait_s = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else (
                        self.cfg.backoff_seconds[min(attempt, len(self.cfg.backoff_seconds) - 1)]
                    )
                    time.sleep(wait_s)
                    continue
                return VlmResult(
                    ok=False,
                    error_type="rate_limited",
                    http_status=429,
                    latency_s=latency,
                    model_used=model_id,
                    message="Rate limited (429)",
                )

            if status == 400:
                body_lower = resp.text.lower()
                if include_reasoning and ("reasoning" in body_lower or "unsupported" in body_lower):
                    include_reasoning = False
                    continue
                if include_schema and ("response_format" in body_lower or "json_schema" in body_lower):
                    include_schema = False
                    continue
                return VlmResult(
                    ok=False,
                    error_type="http_4xx",
                    http_status=status,
                    latency_s=latency,
                    model_used=model_id,
                    message=resp.text[:200],
                )

            if 400 <= status < 500:
                return VlmResult(
                    ok=False,
                    error_type="http_4xx",
                    http_status=status,
                    latency_s=latency,
                    model_used=model_id,
                    message=resp.text[:200],
                )

            if status >= 500:
                if attempt < total_attempts - 1:
                    wait_s = self.cfg.backoff_seconds[min(attempt, len(self.cfg.backoff_seconds) - 1)]
                    time.sleep(wait_s)
                    continue
                return VlmResult(
                    ok=False,
                    error_type="http_4xx",
                    http_status=status,
                    latency_s=latency,
                    model_used=model_id,
                    message=resp.text[:200],
                )

            body = resp.json()
            msg = (body.get("choices") or [{}])[0].get("message", {})
            usage = body.get("usage") or {}
            tokens = usage.get("total_tokens")
            parsed, err_type, err_msg = parse_vlm_message(msg)
            if parsed is not None:
                return VlmResult(
                    ok=True,
                    data=parsed,
                    http_status=status,
                    latency_s=latency,
                    model_used=model_id,
                    tokens=tokens,
                )
            return VlmResult(
                ok=False,
                error_type=err_type,
                http_status=status,
                latency_s=latency,
                model_used=model_id,
                tokens=tokens,
                message=err_msg,
            )

        return VlmResult(ok=False, error_type="http_4xx", model_used=model_id, message="Exhausted retries")

    def describe_frame(
        self,
        image: bytes | Image.Image,
        frame_id: str = "F000",
        user_prompt: Optional[str] = None,
    ) -> VlmResult:
        """Describe frame with caching, model validation, fallback, and circuit breaker."""
        jpeg_bytes, b64 = encode_jpeg_base64(
            image, max_side=self.cfg.max_image_side, quality=self.cfg.jpeg_quality
        )
        cache_key = compute_cache_key(jpeg_bytes, self.model, PROMPT_VERSION)
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            cached = parse_vlm_json(cache_file.read_text(encoding="utf-8"))
            if cached is not None:
                self.stats.cache_hits += 1
                return VlmResult(ok=True, data=cached, model_used=self.model, from_cache=True)

        if not self.api_key:
            return self._record_failure(
                frame_id,
                VlmResult(ok=False, error_type="no_key", model_used=self.model, message="OPENROUTER_API_KEY missing"),
            )

        if self.stats.circuit_breaker_tripped or self.calls_made >= self.max_calls:
            return VlmResult(
                ok=False,
                error_type="rate_limited" if self.stats.circuit_breaker_tripped else "no_key",
                model_used=self.model,
                message="Circuit breaker open or max_calls reached",
            )

        mcheck = self._check_model_once()
        if mcheck.ok is False and not mcheck.supports_images:
            logger.error(mcheck.message)
            return self._record_failure(
                frame_id,
                VlmResult(ok=False, error_type="text_only_model", model_used=self.model, message=mcheck.message),
            )

        if self._last_http_call_monotonic is not None and self.cfg.min_call_interval_s > 0:
            elapsed = time.monotonic() - self._last_http_call_monotonic
            if elapsed < self.cfg.min_call_interval_s:
                time.sleep(self.cfg.min_call_interval_s - elapsed)

        self.calls_made += 1
        self.stats.attempted += 1
        prompt_text = user_prompt or build_user_prompt()
        supports_schema = mcheck.supports_json_schema if mcheck.ok is True else True

        self._last_http_call_monotonic = time.monotonic()
        result = self._call_model_with_retries(self.model, b64, prompt_text, supports_schema)
        if not result.ok and self.fallback_model and self.fallback_model != self.model:
            result = self._call_model_with_retries(self.fallback_model, b64, prompt_text, True)

        self.stats.total_latency_s += result.latency_s
        if self.stats.attempted > 0:
            self.stats.average_latency_s = self.stats.total_latency_s / self.stats.attempted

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
