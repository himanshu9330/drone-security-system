"""Deterministic log formatting and alert display grouping helpers."""

from __future__ import annotations

import json
from typing import Any, Optional

from droneguard.config import ZonesConfig, load_zones_config
from droneguard.rules import zone_display_name
from droneguard.schema import Alert, Observation
from droneguard.timeutil import fmt_hhmm
from droneguard.video.mapper import activity_phrase, load_video_vocab


def observation_log_lines(
    observation: Observation,
    zones_cfg: Optional[ZonesConfig] = None,
    vocab: Optional[dict[str, Any]] = None,
) -> list[str]:
    """Format one human-readable log line per detected object in an observation."""
    cfg = zones_cfg if zones_cfg is not None else load_zones_config()
    hhmm = fmt_hhmm(observation.timestamp)
    vid_vocab = vocab if (vocab is not None or observation.source_type != "video") else load_video_vocab()
    lines: list[str] = []
    for obj in observation.objects:
        z_disp = zone_display_name(obj.zone, cfg)
        verb = activity_phrase(obj, vid_vocab) if observation.source_type == "video" else "spotted"
        lines.append(f"{obj.display_name()} {verb} at {z_disp}, {hhmm}.")
    return lines


def alert_line(alert: Alert) -> str:
    """Format a single alert as its deterministic message line."""
    return alert.message


def group_alerts_for_display(alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group identical rule_id + HH:MM + zone alerts for clean UI display.

    Keeps individual DB rows untouched while summarizing e.g. '3 people in restricted zone ...'.
    """
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    order: list[tuple[str, str, str]] = []
    for al in alerts:
        key = (str(al["rule_id"]), fmt_hhmm(str(al["ts"])), str(al["zone"]))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(al)

    grouped: list[dict[str, Any]] = []
    for key in order:
        items = groups[key]
        first = dict(items[0])
        if len(items) == 1:
            first["group_count"] = 1
            first["grouped_alert_ids"] = [first["alert_id"]]
            grouped.append(first)
            continue

        all_fids: list[str] = []
        for it in items:
            for fid in json.loads(it.get("frame_ids_json") or "[]"):
                if fid not in all_fids:
                    all_fids.append(fid)

        rule_id, hhmm, zone = key
        zone_disp = zone.replace("_", " ")
        if rule_id == "restricted_zone":
            first["message"] = f"{len(items)} people in restricted zone {zone_disp}, {hhmm}."
        else:
            first["message"] = f"{len(items)}x {first['message']}"
        first["frame_ids_json"] = json.dumps(all_fids)
        first["group_count"] = len(items)
        first["grouped_alert_ids"] = [it["alert_id"] for it in items]
        grouped.append(first)

    return grouped
