"""Local Florence-2-base perception backend with disk cache, replay, and triggered tasks."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional

from PIL import Image
from pydantic import BaseModel, Field
import yaml

from droneguard.config import ZonesConfig, default_config_dir
from droneguard.video.florence_parse import IoUBoxTracker, load_florence_vocab, parse_florence_outputs
from droneguard.video.vlm import FrameState, VlmResult


logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()
_SINGLETON_CACHE: dict[tuple[str, str, str], tuple[Any, Any, str, Any]] = {}


class FlorenceConfig(BaseModel):
    """Configuration for local Florence-2 perception loaded from config/florence.yaml."""

    model_id: str = "florence-community/Florence-2-base"
    model_revision: str = "main"
    config_version: str = "1"
    device: str = "auto"
    num_beams: int = Field(default=3, ge=1)
    max_new_tokens: int = Field(default=1024, ge=64)
    cache_dir: str = "data/florence_cache"
    always_tasks: list[str] = Field(default_factory=lambda: ["<OD>", "<MORE_DETAILED_CAPTION>"])
    trigger_tasks: list[str] = Field(
        default_factory=lambda: ["<DENSE_REGION_CAPTION>", "<OPEN_VOCABULARY_DETECTION>"]
    )
    ovd_targets: list[str] = Field(default_factory=lambda: ["backpack", "crowbar", "fire", "smoke"])
    trigger_person_labels: list[str] = Field(default_factory=lambda: ["person", "man", "woman"])
    trigger_caption_keywords: list[str] = Field(
        default_factory=lambda: [
            "fire",
            "smoke",
            "flame",
            "burning",
            "crowbar",
            "pry",
            "weapon",
            "tool",
            "backpack",
            "bag",
        ]
    )


def load_florence_config(path: Optional[str | Path] = None) -> FlorenceConfig:
    """Load config/florence.yaml into FlorenceConfig."""
    cfg_path = Path(path) if path is not None else default_config_dir() / "florence.yaml"
    if not cfg_path.exists():
        return FlorenceConfig()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return FlorenceConfig.model_validate(raw)


def _get_florence_model(model_id: str, revision: str, device_pref: str) -> tuple[Any, Any, str, Any]:
    """Lazy, thread-safe singleton loader for Florence2ForConditionalGeneration + AutoProcessor."""
    key = (model_id, revision, device_pref)
    if key in _SINGLETON_CACHE:
        return _SINGLETON_CACHE[key]
    with _MODEL_LOCK:
        if key in _SINGLETON_CACHE:
            return _SINGLETON_CACHE[key]
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        if device_pref == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = device_pref
        dtype = torch.float16 if device == "cuda" else torch.float32
        try:
            processor = AutoProcessor.from_pretrained(model_id, revision=revision, local_files_only=True)
            model = Florence2ForConditionalGeneration.from_pretrained(
                model_id, revision=revision, torch_dtype=dtype, local_files_only=True
            ).to(device)
        except Exception:
            processor = AutoProcessor.from_pretrained(model_id, revision=revision)
            model = Florence2ForConditionalGeneration.from_pretrained(
                model_id, revision=revision, torch_dtype=dtype
            ).to(device)
        model.eval()
        bundle = (model, processor, device, dtype)
        _SINGLETON_CACHE[key] = bundle
        return bundle


class FlorenceVlm:
    """Local Florence-2 perception client compatible with VlmResult / FrameState."""

    def __init__(
        self,
        config: Optional[FlorenceConfig] = None,
        config_path: Optional[str | Path] = None,
        cache_dir: Optional[str | Path] = None,
        replay: bool = False,
        backend: Optional[Callable[[bytes, str, str], dict[str, Any]]] = None,
        zones_config: Optional[ZonesConfig] = None,
        vocab: Optional[dict[str, Any]] = None,
    ) -> None:
        self.config = config if config is not None else load_florence_config(config_path)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path(self.config.cache_dir)
        self.replay = replay
        self._backend = backend
        self.zones_config = zones_config
        self.vocab = vocab if vocab is not None else load_florence_vocab()
        self.tracker = IoUBoxTracker()
        self._calls = 0
        self._cache_hits = 0
        self._failures = 0
        self._trigger_hits = 0
        self._total_latency_s = 0.0

    def stats(self) -> dict[str, Any]:
        """Return perception call statistics."""
        return {
            "calls": self._calls,
            "cache_hits": self._cache_hits,
            "failures": self._failures,
            "trigger_hits": self._trigger_hits,
            "total_latency_s": round(self._total_latency_s, 3),
        }

    def _task_signature(self) -> list[str]:
        tasks = list(self.config.always_tasks) + list(self.config.trigger_tasks)
        if "<OPEN_VOCABULARY_DETECTION>" in self.config.trigger_tasks:
            tasks.extend(f"ovd:{t}" for t in self.config.ovd_targets)
        return tasks

    def _cache_key(self, image_jpeg: bytes) -> str:
        h = hashlib.sha256()
        h.update(image_jpeg)
        h.update(self.config.model_id.encode("utf-8"))
        h.update(self.config.model_revision.encode("utf-8"))
        h.update(json.dumps(self._task_signature(), separators=(",", ":")).encode("utf-8"))
        h.update(self.config.config_version.encode("utf-8"))
        return h.hexdigest()

    def _run_single_task(self, image_jpeg: bytes, img: Optional[Image.Image], task: str, extra: str = "") -> dict[str, Any]:
        if self._backend is not None:
            return self._backend(image_jpeg, task, extra)
        import torch

        model, processor, device, dtype = _get_florence_model(
            self.config.model_id, self.config.model_revision, self.config.device
        )
        assert img is not None
        with _INFER_LOCK:
            inputs = processor(text=task + extra, images=img, return_tensors="pt").to(device, dtype)
            with torch.no_grad():
                ids = model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    num_beams=self.config.num_beams,
                    do_sample=False,
                )
            raw = processor.batch_decode(ids, skip_special_tokens=False)[0]
            return processor.post_process_generation(raw, task=task, image_size=img.size)

    def _should_trigger(self, od_out: dict[str, Any], cap_out: dict[str, Any]) -> bool:
        od_labels = [str(lbl).strip().lower() for lbl in ((od_out.get("<OD>") or {}).get("labels") or [])]
        person_set = {lbl.lower() for lbl in self.config.trigger_person_labels}
        if any(lbl in person_set for lbl in od_labels):
            return True
        caption = str(cap_out.get("<MORE_DETAILED_CAPTION>") or "").lower()
        return any(kw.lower() in caption for kw in self.config.trigger_caption_keywords)

    def _raw_to_frame_state(
        self,
        raw_outputs: dict[str, Any],
        image_size: tuple[int, int] = (768, 768),
        image_bytes: Optional[bytes] = None,
    ) -> FrameState:
        return parse_florence_outputs(
            raw_outputs,
            image_size=image_size,
            image_bytes=image_bytes,
            zones_config=self.zones_config,
            vocab=self.vocab,
            tracker=self.tracker,
        )

    def describe(
        self,
        image_jpeg: bytes,
        system_prompt: str = "",
        user_text: str = "",
    ) -> VlmResult:
        """Run Florence-2 perception (with disk cache and triggered tasks) returning VlmResult."""
        del system_prompt, user_text
        key = self._cache_key(image_jpeg)
        cache_file = self.cache_dir / f"{key}.json"

        if cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                raw_outputs = cached.get("raw_outputs")
                if isinstance(raw_outputs, dict):
                    self._cache_hits += 1
                    c_size = tuple(cached.get("image_size") or (768, 768))
                    return VlmResult(
                        frame_state=self._raw_to_frame_state(
                            raw_outputs,
                            image_size=(int(c_size[0]), int(c_size[1])),
                            image_bytes=image_jpeg,
                        ),
                        model_used=str(cached.get("model_id", self.config.model_id)),
                        latency_s=0.0,
                        from_cache=True,
                        raw_text=json.dumps(raw_outputs),
                    )
            except Exception:
                pass

        if self.replay:
            self._failures += 1
            return VlmResult(model_used=self.config.model_id, error="cache_miss")

        t0 = time.perf_counter()
        try:
            img: Optional[Image.Image] = None
            img_size: tuple[int, int] = (768, 768)
            if self._backend is None:
                img = Image.open(BytesIO(image_jpeg)).convert("RGB")
                img_size = img.size

            raw_outputs: dict[str, Any] = {}
            tasks_run: list[str] = []

            for task in self.config.always_tasks:
                res = self._run_single_task(image_jpeg, img, task)
                raw_outputs[task] = res
                tasks_run.append(task)

            od_out = raw_outputs.get("<OD>") or {}
            cap_out = raw_outputs.get("<MORE_DETAILED_CAPTION>") or {}
            if self._should_trigger(od_out, cap_out):
                self._trigger_hits += 1
                for task in self.config.trigger_tasks:
                    if task == "<OPEN_VOCABULARY_DETECTION>":
                        ovd_map: dict[str, Any] = {}
                        for tgt in self.config.ovd_targets:
                            ovd_map[tgt] = self._run_single_task(image_jpeg, img, task, extra=tgt)
                            tasks_run.append(f"{task}:{tgt}")
                        raw_outputs["ovd"] = ovd_map
                    else:
                        raw_outputs[task] = self._run_single_task(image_jpeg, img, task)
                        tasks_run.append(task)

            latency = time.perf_counter() - t0
            self._calls += 1
            self._total_latency_s += latency

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_payload = {
                "key": key,
                "model_id": self.config.model_id,
                "model_revision": self.config.model_revision,
                "config_version": self.config.config_version,
                "image_size": list(img_size),
                "tasks_run": tasks_run,
                "raw_outputs": raw_outputs,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            cache_file.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")

            return VlmResult(
                frame_state=self._raw_to_frame_state(raw_outputs, image_size=img_size, image_bytes=image_jpeg),
                model_used=self.config.model_id,
                latency_s=round(latency, 4),
                from_cache=False,
                raw_text=json.dumps(raw_outputs),
            )
        except Exception as exc:
            latency = time.perf_counter() - t0
            self._failures += 1
            logger.warning("FlorenceVlm inference failed: %s", exc)
            return VlmResult(
                model_used=self.config.model_id,
                latency_s=round(latency, 4),
                error=str(exc),
            )
