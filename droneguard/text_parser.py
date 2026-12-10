"""Deterministic rule-based parser for text-described drone frames."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Optional

from droneguard.config import ZonesConfig, load_zones_config
from droneguard.schema import ObjectLabel, Observation, ObservedObject, Telemetry
from droneguard.timeutil import format_ts, parse_ts
from droneguard.zones import resolve_zone_alias


COLORS = {
    "blue",
    "white",
    "red",
    "black",
    "orange",
    "grey",
    "gray",
    "green",
    "yellow",
    "silver",
}

NOUN_TO_LABEL: dict[str, tuple[ObjectLabel, Optional[str]]] = {
    "person": ("person", None),
    "man": ("person", "man"),
    "woman": ("person", "woman"),
    "truck": ("truck", None),
    "car": ("car", None),
    "van": ("car", "van"),
    "bus": ("bus", None),
    "motorcycle": ("motorcycle", None),
    "bike": ("bicycle", None),
    "bicycle": ("bicycle", None),
}

MAKE_MODEL_MAP: list[tuple[re.Pattern[str], ObjectLabel, str]] = [
    (re.compile(r"\b(?:ford\s+)?f-?150\b", re.IGNORECASE), "truck", "Ford F150"),
    (re.compile(r"\b(?:toyota\s+)?camry\b", re.IGNORECASE), "car", "Toyota Camry"),
]

ACTIVITIES = {"standing", "walking", "loitering", "entering", "leaving", "parked"}

EMPTY_PHRASES = {"no objects", "no object", "empty", "nothing", "none", "clear"}

_FRAME_PREFIX_RE = re.compile(r"^\s*frame\s+\d+\s*:\s*", re.IGNORECASE)
_ZONE_PREP_RE = re.compile(r"\b(?:at|near|in|on)\s+([A-Za-z0-9_ ]+)$", re.IGNORECASE)


def _contains_object_noun(clause: str) -> bool:
    tokens = re.findall(r"[a-z0-9-]+", clause.lower())
    if any(tok in NOUN_TO_LABEL for tok in tokens):
        return True
    return any(pat.search(clause) for pat, _, _ in MAKE_MODEL_MAP)


def _split_clauses(text: str) -> list[str]:
    parts: list[str] = []
    for semi_part in text.split(";"):
        sub = semi_part.strip()
        if not sub:
            continue
        and_pieces = re.split(r"\s+and\s+", sub, flags=re.IGNORECASE)
        if len(and_pieces) > 1 and all(_contains_object_noun(p) for p in and_pieces):
            parts.extend(p.strip() for p in and_pieces if p.strip())
        else:
            parts.append(sub)
    return parts


def _extract_zone(clause: str, zones_cfg: ZonesConfig) -> tuple[str, Optional[str], str]:
    """Extract (zone_name, warning_or_none, remaining_clause_without_zone)."""
    # Try longest matching zone phrase after prepositions at/near/in/on
    prep_matches = list(re.finditer(r"\b(?:at|near|in|on)\s+", clause, flags=re.IGNORECASE))
    for match in reversed(prep_matches):
        tail = clause[match.end():].strip(" .")
        if not tail:
            continue
        # Check longest prefix of tail words against zone aliases
        words = tail.split()
        for end_idx in range(len(words), 0, -1):
            candidate = " ".join(words[:end_idx])
            resolved = resolve_zone_alias(candidate, zones_cfg)
            if resolved != "unknown":
                head = clause[:match.start()].strip()
                return resolved, None, head

        # If preposition was at/near (explicit location marker) and not resolved, warn
        prep_word = clause[match.start():match.end()].strip().lower()
        if prep_word in {"at", "near"}:
            return "unknown", f"Unknown zone {tail!r} mapped to 'unknown'.", clause[:match.start()].strip()

    return "unknown", None, clause


def _parse_single_clause(
    clause: str,
    zones_cfg: ZonesConfig,
) -> tuple[Optional[ObservedObject], list[str]]:
    warnings: list[str] = []
    zone, zone_warn, obj_text = _extract_zone(clause, zones_cfg)
    if zone_warn:
        warnings.append(zone_warn)

    lowered = obj_text.lower()
    tokens = re.findall(r"[a-z0-9-]+", lowered)

    label: Optional[ObjectLabel] = None
    subtype: Optional[str] = None
    make_model: Optional[str] = None

    for pat, mm_label, mm_name in MAKE_MODEL_MAP:
        if pat.search(obj_text):
            label = mm_label
            make_model = mm_name
            break

    if label is None:
        for tok in tokens:
            if tok in NOUN_TO_LABEL:
                label, subtype = NOUN_TO_LABEL[tok]
                break

    if label is None:
        return None, [f"Unrecognized frame text: {clause!r}"]

    color: Optional[str] = None
    for tok in tokens:
        if tok in COLORS:
            color = "grey" if tok == "gray" else tok
            break

    activity: Optional[str] = None
    for tok in tokens:
        if tok in ACTIVITIES:
            activity = tok
            break

    obj = ObservedObject(
        label=label,
        subtype=subtype,
        color=color,
        make_model=make_model,
        confidence=1.0,
        zone=zone,
        activity=activity,
    )
    return obj, warnings


def parse_frame_text(
    text: str,
    zones_cfg: Optional[ZonesConfig] = None,
) -> tuple[list[ObservedObject], list[str]]:
    """Deterministically parse a frame description into ObservedObjects and warnings."""
    cfg = zones_cfg if zones_cfg is not None else load_zones_config()
    cleaned = _FRAME_PREFIX_RE.sub("", text.strip()).strip().rstrip(".")
    if not cleaned or cleaned.lower() in EMPTY_PHRASES:
        return [], []

    objects: list[ObservedObject] = []
    warnings: list[str] = []
    for clause in _split_clauses(cleaned):
        obj, clause_warnings = _parse_single_clause(clause, cfg)
        warnings.extend(clause_warnings)
        if obj is not None:
            objects.append(obj)

    return objects, warnings


def parse_scenario(
    path: str | Path,
    zones_cfg: Optional[ZonesConfig] = None,
) -> list[Observation]:
    """Load a scenario JSON file into timestamp-sorted Observations."""
    cfg = zones_cfg if zones_cfg is not None else load_zones_config()
    scenario_path = Path(path)
    raw: dict[str, Any] = json.loads(scenario_path.read_text(encoding="utf-8"))

    scenario_id = str(raw.get("scenario_id", scenario_path.stem))
    date_str = str(raw.get("date", ""))
    frames = raw.get("frames", [])

    seen_ids: set[str] = set()
    observations: list[Observation] = []

    for item in frames:
        frame_id = str(item["frame_id"])
        if frame_id in seen_ids:
            raise ValueError(f"Duplicate frame_id {frame_id!r} in scenario {scenario_id!r}")
        seen_ids.add(frame_id)

        if "timestamp" in item:
            ts = format_ts(str(item["timestamp"]))
        else:
            ts = format_ts(f"{date_str}T{item['time']}")

        text = str(item.get("text", ""))
        objects, warnings = parse_frame_text(text, cfg)

        telemetry: Optional[Telemetry] = None
        if item.get("telemetry") is not None:
            tel_raw = dict(item["telemetry"])
            tel_raw.setdefault("timestamp", ts)
            telemetry = Telemetry.model_validate(tel_raw)

        observations.append(
            Observation(
                observation_id=f"obs_{frame_id}",
                session_id=scenario_id,
                source_type="text",
                frame_id=frame_id,
                timestamp=ts,
                objects=objects,
                scene_description=text,
                telemetry=telemetry,
                warnings=warnings,
            )
        )

    observations.sort(key=lambda o: (parse_ts(o.timestamp), o.frame_id))
    return observations
