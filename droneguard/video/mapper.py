"""Pure mapper converting VLM FrameState into DroneGuard Observation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional
import yaml

from droneguard.config import ZonesConfig, default_config_dir
from droneguard.schema import Observation, ObservedObject, Telemetry
from droneguard.video.detector import DetectedBox, is_near_vehicle, link_bags_to_persons
from droneguard.video.vlm import FrameState
from droneguard.zones import resolve_zone_alias


def load_video_vocab(path: Optional[Path | str] = None) -> dict[str, Any]:
    """Load config/vocab_video.yaml."""
    cfg_path = Path(path) if path is not None else default_config_dir() / "vocab_video.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def activity_phrase(obj: ObservedObject, vocab: Optional[dict[str, Any]] = None) -> str:
    """Return the human-readable log verb for an object's activity."""
    v = vocab if vocab is not None else load_video_vocab()
    verbs: dict[str, str] = v.get("activity_verbs", {})
    act = (obj.activity or "unknown").strip().lower()
    return str(verbs.get(act, "spotted"))


def map_frame(
    frame_state: Optional[FrameState],
    *,
    session_id: str,
    frame_id: str,
    timestamp: str,
    image_path: Optional[str] = None,
    telemetry: Optional[Telemetry] = None,
    zones_config: ZonesConfig,
    vocab: dict[str, Any],
    detected_boxes: Optional[list[DetectedBox]] = None,
) -> Observation:
    """Convert a VLM FrameState (or None) into a validated Observation."""
    if frame_state is None:
        fallback_objs: list[ObservedObject] = []
        det_boxes = list(detected_boxes or [])
        veh_bboxes = [b.bbox for b in det_boxes if b.label in {"car", "truck", "bus", "motorcycle", "bicycle"}]
        bag_links = link_bags_to_persons(det_boxes) if det_boxes else {}
        for idx, b in enumerate(det_boxes):
            if b.label in {"backpack", "bag"}:
                continue
            adj = False
            carried: list[str] = []
            if b.label == "person":
                adj, _, _ = is_near_vehicle(b.bbox, veh_bboxes)
                carried = bag_links.get(idx, [])
            z = "parked_car_area" if (adj or b.label in {"car", "truck", "bus", "motorcycle"}) and any(
                zn.name == "parked_car_area" for zn in zones_config.zones
            ) else (zones_config.zones[0].name if zones_config.zones else "monitored_area")
            fallback_objs.append(
                ObservedObject(
                    label=b.label,  # type: ignore[arg-type]
                    confidence=b.confidence,
                    bbox=list(b.bbox),
                    zone=z,
                    carried_items=carried,
                    adjacent_to_vehicle=adj,
                    description=(f"with {', '.join(carried)}" if carried else None),
                    source="detector",
                )
            )
        return Observation(
            observation_id=f"obs_{frame_id}",
            session_id=session_id,
            source_type="video",
            frame_id=frame_id,
            timestamp=timestamp,
            objects=fallback_objs,
            scene_description="",
            telemetry=telemetry,
            image_path=image_path,
            warnings=["vlm_unavailable"],
        )

    color_synonyms: dict[str, str] = {
        str(k).strip().lower(): str(v).strip().lower()
        for k, v in (vocab.get("color_synonyms") or {}).items()
    }
    fog_words: list[str] = [str(w).strip().lower() for w in (vocab.get("fog_words") or [])]

    warnings: list[str] = []
    mapped_objects: list[ObservedObject] = []

    det_boxes = list(detected_boxes or [])
    det_persons = [(i, b) for i, b in enumerate(det_boxes) if b.label == "person"]
    det_vehicles = [b for b in det_boxes if b.label in {"car", "truck", "bus", "motorcycle", "bicycle"}]
    veh_bboxes = [b.bbox for b in det_vehicles]
    bag_links = link_bags_to_persons(det_boxes) if det_boxes else {}
    p_cursor = 0
    v_cursor = 0

    for obj in frame_state.objects:
        raw_color = obj.color.strip().lower() if obj.color and obj.color.strip() else None
        norm_color = color_synonyms.get(raw_color, raw_color) if raw_color else None

        resolved_zone = resolve_zone_alias(obj.zone, zones_config)
        if resolved_zone == "unknown" and obj.zone.strip().lower() != "unknown":
            warnings.append(f"unknown zone '{obj.zone}' in {frame_id}")

        obj_bbox: Optional[list[float]] = list(obj.bbox) if obj.bbox is not None else None
        geom_near = False
        linked_bags: list[str] = []
        if obj_bbox is not None:
            if obj.label == "person" and veh_bboxes:
                geom_near, _, _ = is_near_vehicle(obj_bbox, veh_bboxes)
        elif obj.label == "person" and p_cursor < len(det_persons):
            det_idx, pbox = det_persons[p_cursor]
            p_cursor += 1
            obj_bbox = list(pbox.bbox)
            geom_near, _, _ = is_near_vehicle(pbox.bbox, veh_bboxes)
            linked_bags = bag_links.get(det_idx, [])
        elif obj.label in {"car", "truck", "bus", "motorcycle", "bicycle"} and v_cursor < len(det_vehicles):
            obj_bbox = list(det_vehicles[v_cursor].bbox)
            v_cursor += 1

        inter_l = (obj.interacting_with or "").strip().lower()
        contact_l = (obj.body_part_contact or "").strip().lower()
        vehicle_hit = any(
            kw in f"{inter_l} {contact_l}"
            for kw in ("door", "car", "vehicle", "truck", "handle", "window")
        )
        adjacent = bool(geom_near or obj.adjacent_to_vehicle or vehicle_hit)

        if resolved_zone == "unknown" and adjacent and zones_config is not None:
            for z in zones_config.zones:
                if "parked" in z.name.lower() or "car" in z.name.lower():
                    resolved_zone = z.name
                    break

        carried = list(obj.carried_items)
        for bag_lbl in linked_bags:
            if not any(bag_lbl in c.lower() for c in carried):
                carried.append(bag_lbl)

        desc = obj.description.strip() if obj.description and obj.description.strip() else None
        if obj.label == "person":
            parts: list[str] = []
            if obj.attire and obj.attire.strip():
                parts.append(obj.attire.strip())
            elif desc:
                parts.append(desc)
            if carried:
                items = [i.strip() for i in carried if i.strip()]
                if items:
                    joined_items = ", ".join(items)
                    if not parts or joined_items.lower() not in parts[0].lower():
                        parts.append(f"with {joined_items}")
            if obj.posture and obj.posture not in {"unknown", "standing"}:
                p_txt = obj.posture.strip()
                if not parts or p_txt.lower() not in " ".join(parts).lower():
                    parts.append(f", {p_txt}")
            if obj.body_part_contact and obj.body_part_contact.strip():
                c_txt = obj.body_part_contact.strip().replace("_", " ")
                if not parts or c_txt.lower() not in " ".join(parts).lower():
                    parts.append(f", {c_txt}")
            if parts:
                built = " ".join(parts).replace(" , ", ", ")
                if desc is None or len(built) > len(desc):
                    desc = built

        mapped_objects.append(
            ObservedObject(
                label=obj.label,
                color=norm_color,
                make_model=obj.make_model,
                track_id=obj.track_id,
                confidence=obj.confidence,
                bbox=obj_bbox,
                zone=resolved_zone,
                activity=obj.activity,
                description=desc,
                attire=obj.attire,
                carried_items=carried,
                posture=obj.posture if obj.posture != "unknown" else None,
                interacting_with=obj.interacting_with,
                body_part_contact=obj.body_part_contact,
                adjacent_to_vehicle=adjacent,
                source="vlm",
            )
        )

    # Ensure static/missed vehicles or persons found by local detector are not dropped
    while v_cursor < len(det_vehicles):
        vb = det_vehicles[v_cursor]
        v_cursor += 1
        v_zone = "parked_car_area" if any(z.name == "parked_car_area" for z in zones_config.zones) else "road"
        mapped_objects.append(
            ObservedObject(
                label=vb.label,  # type: ignore[arg-type]
                confidence=vb.confidence,
                bbox=list(vb.bbox),
                zone=v_zone,
                activity="parked",
                description=f"detected {vb.label}",
                source="detector",
            )
        )

    hazard_flag = bool(frame_state.hazards.fire_or_smoke)
    hazard_reason = frame_state.hazards.reason
    if hazard_flag:
        haystack = (hazard_reason or "").lower()
        if any(fw in haystack for fw in fog_words):
            hazard_flag = False
            warnings.append("hazard_downgraded_fog")

    return Observation(
        observation_id=f"obs_{frame_id}",
        session_id=session_id,
        source_type="video",
        frame_id=frame_id,
        timestamp=timestamp,
        objects=mapped_objects,
        scene_description=frame_state.scene,
        telemetry=telemetry,
        image_path=image_path,
        lighting=frame_state.lighting,
        hazard_fire_smoke=hazard_flag,
        hazard_reason=hazard_reason,
        warnings=warnings,
    )
