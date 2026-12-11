"""Rule-based intent router and slot extractor for the DroneGuard Q&A agent."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from droneguard.config import load_zones_config


class Route(BaseModel):
    """Classified intent, extracted slots, and routing confidence."""

    intent: str
    slots: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0


_OBJECT_SYNONYMS: dict[str, str] = {
    "person": "person",
    "people": "person",
    "persons": "person",
    "man": "person",
    "woman": "person",
    "intruder": "person",
    "car": "car",
    "cars": "car",
    "sedan": "car",
    "vehicle": "car",
    "vehicles": "car",
    "truck": "truck",
    "trucks": "truck",
    "pickup": "truck",
    "bus": "bus",
    "buses": "bus",
    "motorcycle": "motorcycle",
    "motorcycles": "motorcycle",
    "scooter": "motorcycle",
    "bike": "bicycle",
    "bikes": "bicycle",
    "bicycle": "bicycle",
    "animal": "animal",
    "animals": "animal",
    "dog": "animal",
    "dogs": "animal",
    "drone": "drone",
}

_ZONE_KEYWORDS = {"gate", "parking", "parked", "zone", "where", "sidewalk", "road", "driveway", "garage", "yard", "perimeter"}
_SEVERITIES = ("critical", "high", "medium", "low")
_ORDINALS = ("first", "second", "last")


def _clean_text(question: str) -> str:
    lowered = question.lower().strip()
    # Keep colons for HH:MM timestamps, strip other punctuation
    return re.sub(r"[^\w\s:]", " ", lowered)


def _extract_slots(cleaned: str) -> dict[str, Any]:
    slots: dict[str, Any] = {}
    tokens = cleaned.split()

    labels: list[str] = []
    for tok in tokens:
        mapped = _OBJECT_SYNONYMS.get(tok)
        if mapped and mapped not in labels:
            labels.append(mapped)
    if labels:
        slots["labels"] = labels

    times = re.findall(r"\b(\d{1,2}:\d{2}(?::\d{2})?)\b", cleaned)
    if len(times) >= 2:
        slots["time_range"] = (times[0], times[1])
    elif len(times) == 1:
        slots["time"] = times[0]

    if "night" in tokens:
        slots["night"] = True
    if "morning" in tokens:
        slots["morning"] = True

    for sev in _SEVERITIES:
        if sev in tokens:
            slots["severity"] = sev
            break

    for ord_w in _ORDINALS:
        if ord_w in tokens:
            slots["ordinal"] = ord_w
            break

    for z_path in (None, "data/zones_footage1.yaml"):
        try:
            zcfg = load_zones_config(z_path) if z_path else load_zones_config()
        except Exception:
            continue
        for z in zcfg.zones:
            cands = [z.name.replace("_", " "), z.display_name, *z.aliases]
            if any(c.lower() in cleaned for c in cands):
                slots["zone"] = z.name
                break
        if "zone" in slots:
            break
    if "zone" not in slots and "parking" in tokens:
        slots["zone"] = "parked_car_area"

    return slots


def classify_route(question: str) -> Route:
    """Classify a user question into one grounded intent with extracted slots."""
    cleaned = " ".join(_clean_text(question).split())
    if not cleaned:
        return Route(intent="unknown", slots={}, confidence=0.0)

    tokens = set(cleaned.split())
    slots = _extract_slots(cleaned)

    # 1. summary
    if any(p in cleaned for p in ("what happened", "summarize", "summarise", "overview", "timeline")):
        return Route(intent="summary", slots=slots, confidence=0.95)

    # 2. count
    if "how many" in cleaned or "count" in tokens:
        return Route(intent="count", slots=slots, confidence=0.95)

    # 3. alerts
    if any(w in tokens for w in ("alert", "alerts", "danger", "critical", "suspicious", "fire", "smoke", "warning")):
        return Route(intent="alerts", slots=slots, confidence=0.92)

    # 4. object_detail
    if any(p in cleaned for p in ("tell me about", "describe", "details", "detail", "wearing", "was the person doing", "was he doing")):
        if "labels" not in slots:
            slots["labels"] = ["person"]
        return Route(intent="object_detail", slots=slots, confidence=0.9)

    # 5. time_query
    if (
        "time_range" in slots
        or "time" in slots
        or "between" in tokens
        or "when" in tokens
        or "night" in tokens
        or "morning" in tokens
        or ("ordinal" in slots and "labels" not in slots)
    ):
        return Route(intent="time_query", slots=slots, confidence=0.9)

    # 6. zone
    if "zone" in slots or any(w in tokens for w in _ZONE_KEYWORDS):
        return Route(intent="zone", slots=slots, confidence=0.88)

    # 7. object_search
    if "labels" in slots or any(w in tokens for w in ("show", "find", "any", "list", "bag", "backpack", "hoodie")):
        if "labels" not in slots:
            stop = {"show", "find", "any", "list", "all", "in", "the", "video", "frames", "frame", "with", "of", "a", "an", "there", "was", "were", "did", "he", "she", "have"}
            kws = [w for w in cleaned.split() if w not in stop and len(w) >= 3]
            if kws:
                slots["keyword"] = kws[0]
        conf = 0.88 if "labels" in slots else 0.7
        return Route(intent="object_search", slots=slots, confidence=conf)

    return Route(intent="unknown", slots=slots, confidence=0.2)
