"""Optional local object detector and geometry helpers (graceful fallback if absent)."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import threading
from typing import Any, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle", "bicycle"}
_BAG_LABELS = {"backpack", "bag"}

# COCO class ids -> DroneGuard detector labels
_COCO_CLASS_MAP: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    24: "backpack",
    26: "bag",
    28: "bag",
}

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, Any] = {}
_LOAD_FAILED: set[str] = set()


class DetectedBox(BaseModel):
    """Single bounding-box detection in normalized [x1, y1, x2, y2] coordinates."""

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[float] = Field(min_length=4, max_length=4)
    raw_class_name: str = ""


def detector_enabled() -> bool:
    """Return True when the optional local detector feature flag is enabled."""
    raw = os.environ.get("DRONEGUARD_ENABLE_DETECTOR", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_box_distance(box_a: list[float], box_b: list[float]) -> float:
    """Compute shortest Euclidean distance between two [x1, y1, x2, y2] boxes (0.0 if overlapping)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    dx = max(0.0, max(ax1 - bx2, bx1 - ax2))
    dy = max(0.0, max(ay1 - by2, by1 - ay2))
    return math.hypot(dx, dy)


def is_near_vehicle(
    person_box: list[float],
    vehicle_boxes: list[list[float]],
    max_distance: float = 0.08,
    min_overlap: float = 0.0,
) -> tuple[bool, float, float]:
    """Return (near, min_distance, max_iou) from geometry alone."""
    if not vehicle_boxes:
        return False, 1.0, 0.0
    min_dist = min(compute_box_distance(person_box, vb) for vb in vehicle_boxes)
    max_iou = max(compute_iou(person_box, vb) for vb in vehicle_boxes)
    near = (min_dist <= max_distance) or (max_iou > min_overlap)
    return near, round(min_dist, 4), round(max_iou, 4)


def link_bags_to_persons(
    boxes: list[DetectedBox],
    max_distance: float = 0.08,
) -> dict[int, list[str]]:
    """Map person index in `boxes` -> list of nearby/overlapping bag labels ('backpack', 'bag')."""
    person_indices = [i for i, b in enumerate(boxes) if b.label == "person"]
    bag_boxes = [b for b in boxes if b.label in _BAG_LABELS]
    result: dict[int, list[str]] = {i: [] for i in person_indices}
    for pi in person_indices:
        pbox = boxes[pi].bbox
        for bb in bag_boxes:
            dist = compute_box_distance(pbox, bb.bbox)
            iou = compute_iou(pbox, bb.bbox)
            if dist <= max_distance or iou > 0.0:
                if bb.label not in result[pi]:
                    result[pi].append(bb.label)
    return result


def _load_yolo_model(model_path: str) -> Any:
    """Lazily load and cache YOLO model; returns None if unavailable."""
    if model_path in _LOAD_FAILED:
        return None
    with _MODEL_LOCK:
        if model_path in _MODEL_CACHE:
            return _MODEL_CACHE[model_path]
        if model_path in _LOAD_FAILED:
            return None
        if not Path(model_path).exists():
            logger.info("Local detector weights %s not found; falling back.", model_path)
            _LOAD_FAILED.add(model_path)
            return None
        try:
            from ultralytics import YOLO

            model = YOLO(model_path)
            _MODEL_CACHE[model_path] = model
            return model
        except Exception as exc:  # ImportError, PermissionError, OSError, etc.
            logger.warning("Local detector unavailable (%s); falling back.", exc)
            _LOAD_FAILED.add(model_path)
            return None


def detect_objects_in_frame(
    jpeg_bytes: bytes,
    model_path: str = "yolo11n.pt",
    conf: float = 0.25,
    enabled: Optional[bool] = None,
) -> list[DetectedBox]:
    """Detect persons, vehicles, and bags in a JPEG frame. Returns [] if disabled/unavailable."""
    use_det = detector_enabled() if enabled is None else enabled
    if not use_det or not jpeg_bytes:
        return []

    model = _load_yolo_model(model_path)
    if model is None:
        return []

    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return []
        h, w = bgr.shape[:2]
        if h <= 0 or w <= 0:
            return []

        results = model.predict(
            bgr,
            classes=sorted(_COCO_CLASS_MAP.keys()),
            conf=conf,
            device="cpu",
            verbose=False,
        )
        out: list[DetectedBox] = []
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                label = _COCO_CLASS_MAP.get(cls_id)
                if label is None:
                    continue
                score = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                nx1 = max(0.0, min(1.0, x1 / w))
                ny1 = max(0.0, min(1.0, y1 / h))
                nx2 = max(0.0, min(1.0, x2 / w))
                ny2 = max(0.0, min(1.0, y2 / h))
                if nx2 <= nx1 or ny2 <= ny1:
                    continue
                raw_name = str(res.names.get(cls_id, label)) if hasattr(res, "names") else label
                out.append(
                    DetectedBox(
                        label=label,
                        confidence=round(score, 4),
                        bbox=[round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)],
                        raw_class_name=raw_name,
                    )
                )
        return out
    except Exception as exc:
        logger.warning("Local detector inference failed (%s); falling back.", exc)
        return []
