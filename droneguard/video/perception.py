"""Offline video perception pipeline using OpenCV + YOLOv11 + ByteTrack."""

from __future__ import annotations

from collections import Counter
from datetime import timedelta
import logging
import math
from pathlib import Path
from typing import Any, Iterator, Optional

from PIL import Image

from droneguard.config import (
    DetectionFilterConfig,
    HazardHeuristicConfig,
    RulesConfig,
    ZonesConfig,
    load_rules_config,
    load_zones_config,
)
from droneguard.schema import ObjectLabel, Observation, ObservedObject
from droneguard.timeutil import format_ts, parse_ts, seconds_between
from droneguard.video.colors import estimate_dominant_color
from droneguard.video.hazard_heuristic import detect_hazards_heuristic
from droneguard.video.telemetry_sim import generate_telemetry_stream, nearest_telemetry
from droneguard.video.vlm import (
    VlmClient,
    VlmResponse,
    build_user_prompt,
    should_trigger_vlm_budget,
    template_scene_description,
)
from droneguard.zones import resolve_zone_alias, zone_for_point


logger = logging.getLogger(__name__)

COCO_CLASS_MAP: dict[int, ObjectLabel] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

MAX_FRAMES_FOLDER_BYTES = 25 * 1024 * 1024


def resize_max_side(frame: Any, max_side: int = 960) -> Any:
    """Resize a BGR OpenCV frame so its longer side is at most max_side pixels."""
    import cv2

    h, w = frame.shape[:2]
    longer = max(w, h)
    if longer <= max_side:
        return frame
    scale = max_side / float(longer)
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))


def sample_video_frames(
    video_path: str | Path,
    fps: float = 1.0,
    max_side: int = 960,
) -> Iterator[tuple[int, float, Any]]:
    """Yield (sample_index, timestamp_offset_s, resized_bgr_frame) at target FPS."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if native_fps <= 0:
            native_fps = 30.0
        step_frames = max(1, int(round(native_fps / max(fps, 0.1))))

        raw_idx = 0
        sample_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if raw_idx % step_frames == 0:
                offset_s = raw_idx / native_fps
                yield sample_idx, offset_s, resize_max_side(frame, max_side=max_side)
                sample_idx += 1
            raw_idx += 1
    finally:
        cap.release()


def bbox_iou(b1: list[float], b2: list[float]) -> float:
    """Compute IoU between two normalized [x1, y1, x2, y2] boxes."""
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0.0 else 0.0


def bbox_center_dist(b1: list[float], b2: list[float]) -> float:
    """Euclidean distance between centers of two normalized boxes."""
    cx1, cy1 = (b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0
    cx2, cy2 = (b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0
    return math.hypot(cx1 - cx2, cy1 - cy2)


def generate_tiles(w: int, h: int, n: int, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """Generate N x N overlapping pixel tiles (x1, y1, x2, y2) covering a W x H image."""
    if n <= 1:
        return [(0, 0, w, h)]
    step_w = w / (n - (n - 1) * overlap)
    step_h = h / (n - (n - 1) * overlap)
    stride_x = step_w * (1.0 - overlap)
    stride_y = step_h * (1.0 - overlap)

    tiles: list[tuple[int, int, int, int]] = []
    for row in range(n):
        for col in range(n):
            x1 = int(round(col * stride_x))
            y1 = int(round(row * stride_y))
            x2 = min(w, int(round(x1 + step_w)))
            y2 = min(h, int(round(y1 + step_h)))
            tiles.append((x1, y1, x2, y2))
    return tiles


def nms_boxes(
    candidates: list[tuple[list[float], ObjectLabel, float, Optional[int]]],
    iou_thresh: float = 0.5,
) -> list[tuple[list[float], ObjectLabel, float, Optional[int]]]:
    """Class-aware Non-Maximum Suppression over normalized (bbox, label, conf, track_id)."""
    sorted_cands = sorted(candidates, key=lambda c: c[2], reverse=True)
    kept: list[tuple[list[float], ObjectLabel, float, Optional[int]]] = []
    for cand in sorted_cands:
        bbox, label, _, _ = cand
        if any(k_lbl == label and bbox_iou(bbox, k_box) > iou_thresh for k_box, k_lbl, _, _ in kept):
            continue
        kept.append(cand)
    return kept


def _folder_size_bytes(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(p.stat().st_size for p in folder.glob("*.jpg") if p.is_file())


def _save_annotated_keyframe(
    frame_bgr: Any,
    objects: list[ObservedObject],
    ts: str,
    out_path: Path,
    include_legend: bool = False,
) -> Optional[str]:
    import cv2

    if _folder_size_bytes(out_path.parent) >= MAX_FRAMES_FOLDER_BYTES:
        return None

    annotated = resize_max_side(frame_bgr.copy(), max_side=960)
    h, w = annotated.shape[:2]
    for obj in objects:
        if obj.bbox is None:
            continue
        x1 = int(obj.bbox[0] * w)
        y1 = int(obj.bbox[1] * h)
        x2 = int(obj.bbox[2] * w)
        y2 = int(obj.bbox[3] * h)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 120), 2)
        tag = f"{obj.color or ''} {obj.label}#{obj.track_id if obj.track_id is not None else '-'} [{obj.zone}]".strip()
        cv2.putText(
            annotated,
            tag,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 120),
            1,
        )

    cv2.putText(annotated, ts, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    if include_legend:
        cv2.putText(
            annotated,
            "Legend: [color label#track_id [zone]]",
            (10, max(46, h - 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return str(out_path)


def merge_vlm_into_objects(
    yolo_objects: list[ObservedObject],
    vlm_data: VlmResponse,
    zones_cfg: ZonesConfig,
) -> list[ObservedObject]:
    """Merge VLM refinements, missed objects (confidence=0.5, source='vlm'), and hazards."""
    merged: list[ObservedObject] = [
        obj.model_copy(update={"source": "yolo"}) for obj in yolo_objects
    ]
    matched_vlm_indices: set[int] = set()

    for idx, obj in enumerate(merged):
        for v_idx, vo in enumerate(vlm_data.objects):
            if v_idx in matched_vlm_indices:
                continue
            v_label = vo.label.strip().lower()
            if v_label != obj.label:
                continue
            v_zone = resolve_zone_alias(vo.zone_hint, zones_cfg) if vo.zone_hint else obj.zone
            if vo.zone_hint and v_zone != "unknown" and v_zone != obj.zone:
                continue
            matched_vlm_indices.add(v_idx)
            merged[idx] = obj.model_copy(
                update={
                    "make_model": obj.make_model or vo.make_model,
                    "activity": obj.activity or vo.activity,
                }
            )
            break

    allowed_labels = {"person", "car", "truck", "bus", "motorcycle", "bicycle"}
    for v_idx, vo in enumerate(vlm_data.objects):
        if v_idx in matched_vlm_indices:
            continue
        v_label = vo.label.strip().lower()
        if v_label not in allowed_labels:
            continue
        v_zone = resolve_zone_alias(vo.zone_hint, zones_cfg) if vo.zone_hint else "unknown"
        merged.append(
            ObservedObject(
                label=v_label,  # type: ignore[arg-type]
                color=vo.color,
                make_model=vo.make_model,
                zone=v_zone,
                activity=vo.activity,
                confidence=0.5,
                source="vlm",
            )
        )

    conf_map = {"low": 0.4, "medium": 0.65, "high": 0.9}
    for hz in vlm_data.hazards:
        if hz.type in {"fire", "smoke"}:
            hz_zone = resolve_zone_alias(hz.where, zones_cfg) if hz.where else "unknown"
            merged.append(
                ObservedObject(
                    label=hz.type,
                    zone=hz_zone,
                    activity=hz.where,
                    confidence=conf_map.get(hz.confidence, 0.65),
                    source="vlm",
                )
            )

    return merged


def merge_fragmented_tracks(
    observations: list[Observation],
    max_gap_s: float = 2.0,
    min_iou: float = 0.3,
    max_center_dist: float = 0.10,
) -> tuple[list[Observation], dict[str, int]]:
    """Merge fragmented same-label tracks separated by <= max_gap_s with spatial overlap."""
    spans: dict[int, dict[str, Any]] = {}
    for obs in observations:
        for obj in obs.objects:
            if obj.track_id is None or obj.bbox is None:
                continue
            tid = obj.track_id
            if tid not in spans:
                spans[tid] = {
                    "label": obj.label,
                    "start_ts": obs.timestamp,
                    "end_ts": obs.timestamp,
                    "first_box": obj.bbox,
                    "last_box": obj.bbox,
                }
            else:
                spans[tid]["end_ts"] = obs.timestamp
                spans[tid]["last_box"] = obj.bbox

    raw_tracks = len(spans)
    ordered_tids = sorted(spans.keys(), key=lambda t: (spans[t]["start_ts"], t))
    remap: dict[int, int] = {}

    def _resolve(t: int) -> int:
        while t in remap:
            t = remap[t]
        return t

    merges = 0
    for i, tid_b in enumerate(ordered_tids):
        sb = spans[tid_b]
        for tid_a in ordered_tids[:i]:
            root_a = _resolve(tid_a)
            sa = spans[root_a]
            if sa["label"] != sb["label"]:
                continue
            gap = seconds_between(sa["end_ts"], sb["start_ts"])
            if not (0.0 <= gap <= max_gap_s):
                continue
            iou = bbox_iou(sa["last_box"], sb["first_box"])
            dist = bbox_center_dist(sa["last_box"], sb["first_box"])
            if iou > min_iou or dist < max_center_dist:
                remap[tid_b] = root_a
                sa["end_ts"] = sb["end_ts"]
                sa["last_box"] = sb["last_box"]
                merges += 1
                logger.info("Merged fragmented track %s -> %s (%s, gap=%.2fs)", tid_b, root_a, sb["label"], gap)
                break

    if remap:
        for obs in observations:
            obs.objects = [
                obj.model_copy(update={"track_id": _resolve(obj.track_id)})
                if obj.track_id is not None
                else obj
                for obj in obs.objects
            ]

    merged_tracks = len({_resolve(t) for t in spans})
    return observations, {"raw_tracks": raw_tracks, "merged_tracks": merged_tracks, "merges": merges}


def stabilize_track_colors(observations: list[Observation]) -> list[Observation]:
    """Assign each track_id its majority color and confidence share across all frames."""
    votes: dict[int, list[str]] = {}
    for obs in observations:
        for obj in obs.objects:
            if obj.track_id is not None and obj.color:
                votes.setdefault(obj.track_id, []).append(obj.color)

    majority: dict[int, tuple[str, float]] = {}
    for tid, cols in votes.items():
        top_color, top_count = Counter(cols).most_common(1)[0]
        majority[tid] = (top_color, round(top_count / len(cols), 3))

    for obs in observations:
        obs.objects = [
            obj.model_copy(
                update={
                    "color": majority[obj.track_id][0],
                    "color_confidence": majority[obj.track_id][1],
                }
            )
            if (obj.track_id is not None and obj.track_id in majority)
            else obj
            for obj in obs.objects
        ]
    return observations


def _vlm_crosscheck_warnings(
    yolo_objects: list[ObservedObject],
    vlm_data: VlmResponse,
) -> list[str]:
    warnings: list[str] = []
    yolo_people = sum(1 for o in yolo_objects if o.label == "person")
    yolo_vehicles = sum(1 for o in yolo_objects if o.label in {"car", "truck", "bus", "motorcycle"})

    if vlm_data.people_count is not None and abs(vlm_data.people_count - yolo_people) >= 2:
        warnings.append(
            f"VLM cross-check: VLM counted {vlm_data.people_count} people vs {yolo_people} YOLO detections."
        )
    if vlm_data.vehicle_count is not None and abs(vlm_data.vehicle_count - yolo_vehicles) >= 2:
        warnings.append(
            f"VLM cross-check: VLM counted {vlm_data.vehicle_count} vehicles vs {yolo_vehicles} YOLO detections."
        )
    return warnings


def process_video(
    video_path: str | Path,
    session_id: str,
    video_start: str = "2026-12-10T12:00:00",
    fps: float = 1.0,
    max_vlm_calls: int = 30,
    enable_vlm: bool = True,
    zones_cfg: Optional[ZonesConfig] = None,
    rules_cfg: Optional[RulesConfig] = None,
    imgsz: int = 960,
    tile: int = 1,
    tile_every: int = 3,
    save_debug_frames: int = 0,
    telemetry_out_path: str | Path = "data/telemetry_video.json",
    frames_root: str | Path = "data/frames",
    model_weights: str = "yolo11n.pt",
) -> tuple[list[Observation], dict[str, Any]]:
    """Run YOLO+ByteTrack, filtering, tiling, track merging, majority color, and VLM enrichment."""
    from ultralytics import YOLO

    cfg = zones_cfg if zones_cfg is not None else load_zones_config()
    r_cfg = rules_cfg if rules_cfg is not None else load_rules_config()
    det_cfg: DetectionFilterConfig = r_cfg.detection
    model = YOLO(model_weights)
    vlm_client = VlmClient(max_calls=max_vlm_calls) if enable_vlm else None

    sampled = list(sample_video_frames(video_path, fps=fps, max_side=max(960, imgsz)))
    duration_s = sampled[-1][1] if sampled else 0.0
    tel_stream = generate_telemetry_stream(
        start_ts=video_start,
        duration_s=duration_s + 1.0,
        step_s=1.0 / max(fps, 0.1),
        seed=42,
        output_path=telemetry_out_path,
    )

    start_dt = parse_ts(video_start)
    ignored_zones = cfg.ignored_zone_names()
    counts: dict[str, int] = {
        "ignored_detections": 0,
        "filtered_low_conf": 0,
        "filtered_small_box": 0,
        "filtered_blocklist": 0,
        "persons_without_tiling": 0,
        "persons_with_tiling": 0,
        "frames_without_vlm": 0,
    }
    raw_detections_by_label: dict[str, int] = {}

    observations: list[Observation] = []
    sampled_bgrs: list[Any] = []
    prev_tracks: dict[int, str] = {}
    prev_counts: tuple[int, int] = (0, 0)
    prev_hazards: set[str] = set()
    last_vlm_sample_idx: Optional[int] = None

    for sample_idx, offset_s, frame_bgr in sampled:
        frame_id = f"F{sample_idx + 1:03d}"
        ts = format_ts(start_dt + timedelta(seconds=offset_s))
        h_img, w_img = frame_bgr.shape[:2]

        results = model.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0, 1, 2, 3, 5, 7],
            conf=det_cfg.min_conf,
            imgsz=imgsz,
            device="cpu",
            verbose=False,
        )

        raw_cands: list[tuple[list[float], ObjectLabel, float, Optional[int]]] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_list = boxes.xyxy.cpu().tolist()
            cls_list = boxes.cls.cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            id_list = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(xyxy_list)
            for xyxy, cls_id, conf, tid_raw in zip(xyxy_list, cls_list, conf_list, id_list):
                label = COCO_CLASS_MAP.get(int(cls_id))
                if label is None:
                    continue
                bbox_norm = [
                    max(0.0, min(1.0, float(xyxy[0]) / w_img)),
                    max(0.0, min(1.0, float(xyxy[1]) / h_img)),
                    max(0.0, min(1.0, float(xyxy[2]) / w_img)),
                    max(0.0, min(1.0, float(xyxy[3]) / h_img)),
                ]
                tid = int(tid_raw) if tid_raw is not None else None
                raw_cands.append((bbox_norm, label, float(conf), tid))

        counts["persons_without_tiling"] += sum(1 for _, lbl, _, _ in raw_cands if lbl == "person")

        if tile > 1 and (sample_idx % max(1, tile_every) == 0):
            for tx1, ty1, tx2, ty2 in generate_tiles(w_img, h_img, tile, overlap=0.2):
                crop = frame_bgr[ty1:ty2, tx1:tx2]
                t_res = model.predict(
                    crop,
                    classes=[0, 1, 2, 3, 5, 7],
                    conf=det_cfg.min_conf,
                    device="cpu",
                    verbose=False,
                )
                if t_res and t_res[0].boxes is not None:
                    t_boxes = t_res[0].boxes
                    for xyxy, cls_id, conf in zip(
                        t_boxes.xyxy.cpu().tolist(),
                        t_boxes.cls.cpu().tolist(),
                        t_boxes.conf.cpu().tolist(),
                    ):
                        label = COCO_CLASS_MAP.get(int(cls_id))
                        if label is None:
                            continue
                        gx1 = (tx1 + float(xyxy[0])) / w_img
                        gy1 = (ty1 + float(xyxy[1])) / h_img
                        gx2 = (tx1 + float(xyxy[2])) / w_img
                        gy2 = (ty1 + float(xyxy[3])) / h_img
                        raw_cands.append(
                            (
                                [
                                    max(0.0, min(1.0, gx1)),
                                    max(0.0, min(1.0, gy1)),
                                    max(0.0, min(1.0, gx2)),
                                    max(0.0, min(1.0, gy2)),
                                ],
                                label,
                                float(conf),
                                None,
                            )
                        )
            raw_cands = nms_boxes(raw_cands, iou_thresh=0.5)

        counts["persons_with_tiling"] += sum(1 for _, lbl, _, _ in raw_cands if lbl == "person")
        for _, lbl, _, _ in raw_cands:
            raw_detections_by_label[lbl] = raw_detections_by_label.get(lbl, 0) + 1

        objects: list[ObservedObject] = []
        current_tracks: dict[int, str] = {}
        for bbox_norm, label, conf, tid in raw_cands:
            if conf < det_cfg.min_conf:
                counts["filtered_low_conf"] += 1
                continue
            area = max(0.0, bbox_norm[2] - bbox_norm[0]) * max(0.0, bbox_norm[3] - bbox_norm[1])
            if area < det_cfg.min_box_area_frac:
                counts["filtered_small_box"] += 1
                continue

            zone = zone_for_point((bbox_norm[0] + bbox_norm[2]) / 2.0, bbox_norm[3], cfg)
            if zone in ignored_zones:
                counts["ignored_detections"] += 1
                continue
            if label in det_cfg.class_blocklist_zones.get(zone, []):
                counts["filtered_blocklist"] += 1
                continue

            color = estimate_dominant_color(frame_bgr, bbox_norm=bbox_norm, is_bgr=True, label=label)
            if tid is not None:
                current_tracks[tid] = zone

            objects.append(
                ObservedObject(
                    label=label,
                    color=color,
                    track_id=tid,
                    confidence=round(conf, 3),
                    bbox=bbox_norm,
                    zone=zone,
                    source="yolo",
                )
            )

        changed = current_tracks != prev_tracks
        image_path: Optional[str] = None
        if changed and objects:
            out_jpg = Path(frames_root) / session_id / f"{frame_id}.jpg"
            image_path = _save_annotated_keyframe(frame_bgr, objects, ts, out_jpg)

        scene_desc = template_scene_description(objects)
        tel = nearest_telemetry(tel_stream, ts)
        frame_warnings: list[str] = []

        # Run heuristic before budget check so hazard changes can trigger VLM
        heuristic_hazards = detect_hazards_heuristic(frame_bgr, r_cfg.hazard_heuristic, is_bgr=True)
        current_hazards = {h.label for h in heuristic_hazards}
        current_counts = (
            sum(1 for o in objects if o.label == "person"),
            sum(1 for o in objects if o.label in {"car", "truck", "bus", "motorcycle"}),
        )

        used_vlm = False
        if vlm_client is not None and should_trigger_vlm_budget(
            sample_idx=sample_idx,
            last_vlm_sample_idx=last_vlm_sample_idx,
            current_tracks=current_tracks,
            prev_tracks=prev_tracks,
            current_counts=current_counts,
            prev_counts=prev_counts,
            current_hazards=current_hazards,
            prev_hazards=prev_hazards,
            every_n_frames=3,
        ):
            rgb_pil = Image.fromarray(frame_bgr[..., ::-1])
            prompt_ctx = build_user_prompt(
                ts=ts,
                altitude_m=tel.altitude_m if tel else None,
                yolo_objects=objects,
                zone_names=sorted(cfg.zone_names()),
            )
            vlm_res = vlm_client.describe_frame(
                rgb_pil, frame_id=frame_id, user_prompt=prompt_ctx
            )
            last_vlm_sample_idx = sample_idx
            if vlm_res.ok and vlm_res.data is not None:
                used_vlm = True
                scene_desc = vlm_res.data.scene
                frame_warnings.extend(_vlm_crosscheck_warnings(objects, vlm_res.data))
                objects = merge_vlm_into_objects(objects, vlm_res.data, cfg)

        if not used_vlm:
            counts["frames_without_vlm"] += 1
            scene_desc = f"{scene_desc} [template description]"

        existing_hazards = {o.label for o in objects if o.label in {"fire", "smoke"}}
        for h_obj in heuristic_hazards:
            if h_obj.label not in existing_hazards:
                objects.append(h_obj)

        prev_tracks = current_tracks
        prev_counts = current_counts
        prev_hazards = current_hazards
        sampled_bgrs.append(frame_bgr)
        observations.append(
            Observation(
                observation_id=f"obs_{frame_id}",
                session_id=session_id,
                source_type="video",
                frame_id=frame_id,
                timestamp=ts,
                objects=objects,
                scene_description=scene_desc,
                telemetry=tel,
                image_path=image_path,
                warnings=frame_warnings,
            )
        )

    observations, merge_stats = merge_fragmented_tracks(observations)
    observations = stabilize_track_colors(observations)

    if save_debug_frames > 0 and observations:
        n_save = min(save_debug_frames, len(observations))
        indices = sorted({int(i * (len(observations) - 1) / max(1, n_save - 1)) for i in range(n_save)})
        for idx in indices:
            obs = observations[idx]
            dbg_path = Path(frames_root) / session_id / f"debug_{obs.frame_id}.jpg"
            _save_annotated_keyframe(sampled_bgrs[idx], obs.objects, obs.timestamp, dbg_path, include_legend=True)

    vlm_stats = vlm_client.stats.model_dump() if vlm_client else {
        "attempted": 0,
        "succeeded": 0,
        "failed_by_error": {},
        "cache_hits": 0,
        "total_latency_s": 0.0,
        "average_latency_s": 0.0,
        "circuit_breaker_tripped": False,
    }
    vlm_stats.update(counts)
    vlm_stats.update(merge_stats)
    vlm_stats["raw_detections_by_label"] = raw_detections_by_label
    return observations, vlm_stats
