"""Pure functions converting raw Florence-2 task outputs into DroneGuard FrameState."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Optional

import cv2
import numpy as np
import yaml

from droneguard.config import ZonesConfig, default_config_dir
from droneguard.video.detector import compute_box_distance, compute_iou, is_near_vehicle
from droneguard.video.hazard_heuristic import detect_hazards_heuristic
from droneguard.video.vlm import FrameState, HazardState, ObjectState
from droneguard.zones import zone_for_point


_VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle", "bicycle"}
_UNCORROBORATED_HAND_CLAIMS = (
    "cigarette in hand",
    "with a cigarette",
    "with cigarette",
    "cigarette",
    "cell phone in hand",
    "phone in hand",
    "holding a phone",
    "holding phone",
    "knife",
    "gun",
    "weapon",
    "lighter",
)


def _sanitize_caption_text(
    text: str,
    *,
    corroborated: set[str],
    strip_person_prefix: bool = False,
) -> str:
    """Remove photo boilerplate and uncorroborated hand-held/small-object claims."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return ""
    cleaned = re.sub(
        r"^(?:the image is )?(?:a )?(?:black and white |grayscale |monochrome )?(?:photograph|photo|image) of\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    for phrase in _UNCORROBORATED_HAND_CLAIMS:
        if any(w in corroborated for w in phrase.split() if len(w) > 3):
            continue
        cleaned = re.sub(
            rf"(?:\s*(?:,|and|with)\s*)?\b{re.escape(phrase)}\b",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
    if strip_person_prefix:
        cleaned = re.sub(
            r"^(?:a\s+)?(?:person|man|woman|pedestrian|individual)\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;:-")
    return cleaned


def load_florence_vocab(path: Optional[str | Path] = None) -> dict[str, Any]:
    """Load config/florence_vocab.yaml."""
    cfg_path = Path(path) if path is not None else default_config_dir() / "florence_vocab.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def normalize_bbox(box: list[float], width: int, height: int) -> Optional[list[float]]:
    """Normalize pixel [x1, y1, x2, y2] to [0, 1]; pass through if already normalized."""
    if len(box) != 4 or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = [float(v) for v in box]
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
        x1, x2 = x1 / width, x2 / width
        y1, y2 = y1 / height, y2 / height
    nx1 = round(max(0.0, min(1.0, x1)), 4)
    ny1 = round(max(0.0, min(1.0, y1)), 4)
    nx2 = round(max(0.0, min(1.0, x2)), 4)
    ny2 = round(max(0.0, min(1.0, y2)), 4)
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return [nx1, ny1, nx2, ny2]


def first_sentence(text: str) -> str:
    """Return the first sentence of a caption."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return "Florence-2 frame analysis."
    parts = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)
    return parts[0]


def infer_lighting_from_bgr(bgr: Optional[np.ndarray], vocab: dict[str, Any]) -> str:
    """Derive lighting ('night' | 'dusk_dawn' | 'day' | 'unknown') from image brightness."""
    if bgr is None or bgr.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mean_v = float(np.mean(hsv[:, :, 2]))
    th = vocab.get("hsv_thresholds") or {}
    if mean_v < float(th.get("night_v_max", 85.0)):
        return "night"
    if mean_v >= float(th.get("day_v_min", 115.0)):
        return "day"
    return "dusk_dawn"


def infer_color_from_bgr(
    bgr: Optional[np.ndarray],
    norm_bbox: list[float],
    vocab: dict[str, Any],
) -> Optional[str]:
    """Derive dominant color from central crop HSV stats; return None for grey/IR night frames."""
    if bgr is None or bgr.size == 0:
        return None
    h_img, w_img = bgr.shape[:2]
    x1, y1, x2, y2 = norm_bbox
    px1 = max(0, int(x1 * w_img))
    py1 = max(0, int(y1 * h_img))
    px2 = min(w_img, int(x2 * w_img))
    py2 = min(h_img, int(y2 * h_img))
    if px2 <= px1 or py2 <= py1:
        return None

    # Central 50% crop
    cw = px2 - px1
    ch = py2 - py1
    cx1 = px1 + cw // 4
    cy1 = py1 + ch // 4
    cx2 = max(cx1 + 1, px2 - cw // 4)
    cy2 = max(cy1 + 1, py2 - ch // 4)
    crop = bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None

    hsv_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    th = vocab.get("hsv_thresholds") or {}
    grey_sat_max = float(th.get("grey_sat_max", 25.0))
    grey_chroma_max = float(th.get("grey_chroma_max", 8.0))
    full_chroma = float(np.mean(np.max(bgr, axis=2).astype(np.int16) - np.min(bgr, axis=2).astype(np.int16)))
    if float(np.mean(hsv_full[:, :, 1])) <= grey_sat_max or full_chroma <= grey_chroma_max:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mean_s = float(np.mean(hsv[:, :, 1]))
    mean_v = float(np.mean(hsv[:, :, 2]))
    crop_chroma = float(np.mean(np.max(crop, axis=2).astype(np.int16) - np.min(crop, axis=2).astype(np.int16)))

    # Grey/IR night footage -> None
    if mean_s <= grey_sat_max or crop_chroma <= grey_chroma_max:
        return None
    if mean_v <= float(th.get("dark_v_max", 55.0)):
        return "black"
    if mean_v >= float(th.get("white_v_min", 195.0)) and mean_s <= float(th.get("white_sat_max", 35.0)):
        return "white"
    if mean_s < float(th.get("color_sat_min", 35.0)):
        return "grey"

    mean_h = float(np.median(hsv[:, :, 0]))  # OpenCV H is [0, 179]
    if mean_h < 10 or mean_h >= 165:
        return "red"
    if mean_h < 22:
        return "orange"
    if mean_h < 35:
        return "yellow"
    if mean_h < 85:
        return "green"
    if mean_h < 130:
        return "blue"
    return "red"


def _dedup_detections(
    items: list[tuple[str, list[float]]],
    iou_thresh: float,
) -> list[tuple[str, list[float]]]:
    kept: list[tuple[str, list[float]]] = []
    for lbl, box in items:
        if any(kl == lbl and compute_iou(kb, box) >= iou_thresh for kl, kb in kept):
            continue
        kept.append((lbl, box))
    return kept


def _extract_attire(texts: list[str], vocab: dict[str, Any]) -> Optional[str]:
    kws = [str(k).lower() for k in (vocab.get("attire_keywords") or [])]
    for txt in texts:
        low = txt.lower()
        if any(k in low for k in kws):
            # Keep concise phrase
            m = re.search(r"(?:wearing|in)\s+([^,.]+)", low)
            if m:
                return m.group(1).strip()
            hits = [k for k in kws if k in low]
            if hits:
                return " ".join(dict.fromkeys(hits[:3]))
    return None


def _extract_posture(
    texts: list[str],
    norm_box: list[float],
    prev_aspect: Optional[float],
    vocab: dict[str, Any],
) -> str:
    pmap = vocab.get("posture_keywords") or {}
    combined = " ".join(texts).lower()
    for posture, words in pmap.items():
        if any(re.search(rf"\b{re.escape(str(w).lower())}\b", combined) for w in words):
            return str(posture)
    if prev_aspect and prev_aspect > 0:
        w = max(1e-4, norm_box[2] - norm_box[0])
        h = max(1e-4, norm_box[3] - norm_box[1])
        cur_aspect = h / w
        drop_ratio = float(vocab.get("crouch_aspect_drop_ratio", 0.75))
        if cur_aspect <= prev_aspect * drop_ratio:
            return "crouching"
    return "unknown"


def _extract_interaction(
    texts: list[str],
    adjacent: bool,
    vocab: dict[str, Any],
) -> tuple[Optional[str], Optional[str]]:
    """Only emit interacting_with / body_part_contact with explicit caption evidence."""
    combined = " ".join(texts).lower()
    ckws = [str(k).lower() for k in (vocab.get("contact_keywords") or [])]
    has_explicit = any(re.search(rf"\b{re.escape(k)}\b", combined) for k in ckws)
    if not has_explicit:
        return None, None
    if "atm" in combined or "crowbar" in combined:
        return "atm", ("crowbar_on_atm" if "crowbar" in combined else "hand_on_atm")
    if adjacent and any(w in combined for w in ("door", "handle", "window", "lean", "pull", "open")):
        return "car_door", "hand_on_door"
    return None, None


def parse_florence_outputs(
    raw_outputs: dict[str, Any],
    *,
    image_size: tuple[int, int],
    image_bytes: Optional[bytes] = None,
    zones_config: Optional[ZonesConfig] = None,
    vocab: Optional[dict[str, Any]] = None,
    prev_person_aspect: Optional[float] = None,
    tracker: Optional["IoUBoxTracker"] = None,
) -> FrameState:
    """Purely convert Florence-2 raw task outputs into a validated FrameState."""
    v = vocab if vocab is not None else load_florence_vocab()
    w, h = image_size
    bgr: Optional[np.ndarray] = None
    if image_bytes:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    full_caption = str(
        (raw_outputs.get("<MORE_DETAILED_CAPTION>") or {}).get("<MORE_DETAILED_CAPTION>") or ""
    ).strip()
    scene = first_sentence(full_caption)
    lighting = infer_lighting_from_bgr(bgr, v)

    label_map: dict[str, str] = {
        str(k).lower(): str(val).lower() for k, val in (v.get("label_map") or {}).items()
    }
    drop_set: set[str] = {str(x).lower() for x in (v.get("drop_labels") or [])}

    od_data = (raw_outputs.get("<OD>") or {}).get("<OD>") or {}
    od_raw_pairs = list(zip(od_data.get("labels") or [], od_data.get("bboxes") or []))

    mapped_boxes: list[tuple[str, list[float]]] = []
    od_all_labels_low: set[str] = set()
    for raw_lbl, raw_box in od_raw_pairs:
        lbl_l = str(raw_lbl).strip().lower()
        od_all_labels_low.add(lbl_l)
        if lbl_l in drop_set:
            continue
        mapped_lbl = label_map.get(lbl_l)
        if mapped_lbl is None:
            continue
        nbox = normalize_bbox(list(raw_box), w, h)
        if nbox is not None:
            mapped_boxes.append((mapped_lbl, nbox))

    deduped = _dedup_detections(mapped_boxes, float(v.get("dedup_iou", 0.5)))

    # Dense region captions normalized
    drc_data = (raw_outputs.get("<DENSE_REGION_CAPTION>") or {}).get("<DENSE_REGION_CAPTION>") or {}
    drc_entries: list[tuple[str, list[float]]] = []
    for dlbl, dbox in zip(drc_data.get("labels") or [], drc_data.get("bboxes") or []):
        nbox = normalize_bbox(list(dbox), w, h)
        if nbox is not None:
            drc_entries.append((str(dlbl).strip(), nbox))

    # Open-vocabulary boxes filtered against full-frame hallucinations
    max_area = float(v.get("ovd_max_box_area_frac", 0.65))
    ovd_entries: list[tuple[str, list[float]]] = []
    for tgt, ovd_res in (raw_outputs.get("ovd") or {}).items():
        odata = (ovd_res or {}).get("<OPEN_VOCABULARY_DETECTION>") or {}
        for olbl, obox in zip(odata.get("bboxes_labels") or [], odata.get("bboxes") or []):
            nbox = normalize_bbox(list(obox), w, h)
            if nbox is None:
                continue
            area_frac = (nbox[2] - nbox[0]) * (nbox[3] - nbox[1])
            if area_frac <= max_area:
                ovd_entries.append((str(olbl or tgt).strip().lower(), nbox))

    veh_boxes = [box for lbl, box in deduped if lbl in _VEHICLE_LABELS]
    drc_min_iou = float(v.get("drc_overlap_min_iou", 0.25))
    carry_min_iou = float(v.get("carry_overlap_min_iou", 0.02))
    near_dist = float(v.get("near_vehicle_max_distance", 0.08))
    near_iou = float(v.get("near_vehicle_min_iou", 0.0))
    conf_cfg = v.get("confidence_heuristic") or {}
    conf_one = float(conf_cfg.get("one_source", 0.5))
    conf_two = float(conf_cfg.get("two_sources", 0.75))

    objects: list[ObjectState] = []
    for lbl, nbox in deduped:
        bx = round((nbox[0] + nbox[2]) / 2.0, 4)
        by = round(nbox[3], 4)
        z_name = zone_for_point(bx, by, zones_config) if zones_config is not None else "unknown"
        color = infer_color_from_bgr(bgr, nbox, v)
        track_id: Optional[int] = None
        track_prev_aspect = prev_person_aspect
        if tracker is not None:
            track_id, matched_aspect = tracker.match_or_create(lbl, nbox)
            if matched_aspect is not None:
                track_prev_aspect = matched_aspect

        overlapping_drcs = [
            dlbl for dlbl, dbox in drc_entries if compute_iou(nbox, dbox) >= drc_min_iou
        ]
        # Person-specific derivations
        if lbl == "person":
            texts_for_person = overlapping_drcs + ([full_caption] if full_caption else [])
            attire = _extract_attire(texts_for_person, v)
            posture = _extract_posture(texts_for_person, nbox, track_prev_aspect, v)
            adjacent, _, _ = is_near_vehicle(nbox, veh_boxes, max_distance=near_dist, min_overlap=near_iou)
            interacting, contact = _extract_interaction(texts_for_person, adjacent, v)

            # Carried items: OVD overlap + explicit caption/OD/DRC confirmation
            carried: list[str] = []
            confirm_blob = " ".join(texts_for_person).lower()
            for item_lbl, obox in ovd_entries:
                if item_lbl in {"fire", "smoke"}:
                    continue
                if compute_iou(nbox, obox) >= carry_min_iou or compute_box_distance(nbox, obox) == 0.0:
                    if item_lbl in od_all_labels_low or item_lbl in confirm_blob:
                        if item_lbl not in carried:
                            carried.append(item_lbl)

            # Build clean structured person description without raw DRC boilerplate or uncorroborated claims
            corroborated = set(od_all_labels_low) | set(carried)
            if attire and carried:
                desc = f"{attire} with {', '.join(carried)}"
            elif attire:
                desc = attire
            elif carried:
                desc = f"with {', '.join(carried)}"
            elif overlapping_drcs:
                desc = _sanitize_caption_text(
                    overlapping_drcs[0],
                    corroborated=corroborated,
                    strip_person_prefix=True,
                )
            else:
                desc = None
            act = posture if posture in {"walking", "running", "standing", "crouching"} else "unknown"
            conf = conf_two if (overlapping_drcs or carried) else conf_one
            objects.append(
                ObjectState(
                    label="person",
                    color=color,
                    description=desc or None,
                    attire=attire,
                    carried_items=carried,
                    posture=posture,  # type: ignore[arg-type]
                    interacting_with=interacting,
                    body_part_contact=contact,
                    activity=act,  # type: ignore[arg-type]
                    zone=z_name,
                    adjacent_to_vehicle=adjacent,
                    bbox=nbox,
                    track_id=track_id,
                    confidence=conf,
                )
            )
        else:
            raw_desc = overlapping_drcs[0] if overlapping_drcs else f"{lbl}"
            desc = _sanitize_caption_text(raw_desc, corroborated=od_all_labels_low) or lbl
            act = "parked" if lbl in _VEHICLE_LABELS else "unknown"
            conf = conf_two if overlapping_drcs else conf_one
            objects.append(
                ObjectState(
                    label=lbl,  # type: ignore[arg-type]
                    color=color,
                    description=desc,
                    activity=act,  # type: ignore[arg-type]
                    zone=z_name,
                    bbox=nbox,
                    track_id=track_id,
                    confidence=conf,
                )
            )

    # Fire/smoke requires 2 of 3: caption words, OVD box (not full-frame), or hazard_heuristic
    hazard_blob = " ".join([full_caption, *[dl for dl, _ in drc_entries]]).lower()
    cap_hazard = bool(re.search(r"\b(fire|flames?|smoke|burning)\b", hazard_blob))
    ovd_hazard = any(lbl in {"fire", "smoke"} for lbl, _ in ovd_entries)
    heur_hazard = bool(bgr is not None and detect_hazards_heuristic(bgr, is_bgr=True))
    signals = [name for name, hit in (("caption", cap_hazard), ("ovd_box", ovd_hazard), ("heuristic", heur_hazard)) if hit]
    hazards = (
        HazardState(fire_or_smoke=True, reason=f"corroborated fire/smoke ({', '.join(signals)})")
        if len(signals) >= 2
        else HazardState(fire_or_smoke=False)
    )

    return FrameState(
        scene=scene,
        lighting=lighting,  # type: ignore[arg-type]
        objects=objects,
        hazards=hazards,
    )


class IoUBoxTracker:
    """Simple stateful IoU box linker for cross-frame track_id and aspect-ratio posture."""

    def __init__(self, min_iou: float = 0.2) -> None:
        self.min_iou = min_iou
        self._next_id = 1
        self._tracks: dict[int, tuple[str, list[float], float]] = {}

    def match_or_create(self, label: str, bbox: list[float]) -> tuple[int, Optional[float]]:
        w = max(1e-4, bbox[2] - bbox[0])
        h = max(1e-4, bbox[3] - bbox[1])
        cur_aspect = h / w

        best_tid: Optional[int] = None
        best_iou = self.min_iou
        prev_aspect: Optional[float] = None
        for tid, (tlbl, tbox, taspect) in self._tracks.items():
            if tlbl != label:
                continue
            iou = compute_iou(tbox, bbox)
            if iou >= best_iou:
                best_iou = iou
                best_tid = tid
                prev_aspect = taspect

        if best_tid is None:
            best_tid = self._next_id
            self._next_id += 1
        self._tracks[best_tid] = (label, list(bbox), cur_aspect)
        return best_tid, prev_aspect
