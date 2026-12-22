"""Deterministic one-sentence session summary generator with facts-guarded LLM rewrite."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Optional

import requests

from droneguard import queries
from droneguard.timeutil import fmt_hhmm, seconds_between
from droneguard.video.vlm import clean_env_value, load_env_file


def summarize_session(
    stats: dict[str, Any],
    events: list[dict[str, Any]] | None = None,
    alerts: list[dict[str, Any]] | None = None,
) -> str:
    """Return a concise one-sentence deterministic summary of a monitored session."""
    frame_count = int(stats.get("frame_count", 0))
    if frame_count == 0:
        return "No frames recorded in this session."

    det_count = int(stats.get("detection_count", 0))
    ev_count = int(stats.get("event_count", 0))
    total_alerts = int(stats.get("total_alerts", 0))
    counts = stats.get("alert_counts", {})
    crit = int(counts.get("critical", 0))
    high = int(counts.get("high", 0))
    med = int(counts.get("medium", 0))
    low = int(counts.get("low", 0))

    return (
        f"Monitored {frame_count} frames with {det_count} detections across "
        f"{ev_count} presences, raising {total_alerts} alerts "
        f"({crit} critical, {high} high, {med} medium, {low} low)."
    )


def _collapse_activities(activities: list[str]) -> list[str]:
    collapsed: list[str] = []
    for act in activities:
        clean = act.strip().lower()
        if not clean or clean in {"unknown", "other"}:
            continue
        if not collapsed or collapsed[-1] != clean:
            collapsed.append(clean)
    return collapsed


def _build_facts(conn: sqlite3.Connection, session_id: str) -> dict[str, Any]:
    stats = queries.session_stats(conn, session_id)
    frames = queries.frames_between(
        conn, session_id, "2000-01-01T00:00:00", "2100-01-01T00:00:00"
    )
    entities_rows = queries.entity_entry_counts(conn, session_id)
    dets = queries.session_detections(conn, session_id)
    alerts_rows = queries.alerts(conn, session_id)

    duration_seconds = 0.0
    monitoring_windows = 1 if frames else 0
    if len(frames) >= 2:
        duration_seconds = max(0.0, seconds_between(frames[0]["ts"], frames[-1]["ts"]))
        for i in range(1, len(frames)):
            if seconds_between(frames[i - 1]["ts"], frames[i]["ts"]) > 3600.0:
                monitoring_windows += 1

    light_vals = [str(f["lighting"]) for f in frames if f.get("lighting") and f["lighting"] != "unknown"]
    majority_lighting = Counter(light_vals).most_common(1)[0][0] if light_vals else "unknown"

    acts_by_ent: dict[str, list[str]] = {}
    descs_by_ent: dict[str, str] = {}
    zones_by_ent: dict[str, list[str]] = {}
    animals: list[str] = []
    for d in dets:
        eid = d.get("entity_id") or d.get("label")
        if d.get("activity"):
            acts_by_ent.setdefault(str(eid), []).append(str(d["activity"]))
        if d.get("zone") and str(d["zone"]).lower() not in {"unknown", "monitored_area", "monitoring_position"}:
            z_clean = str(d["zone"]).replace("_", " ")
            z_list = zones_by_ent.setdefault(str(eid), [])
            if z_clean not in z_list:
                z_list.append(z_clean)
        if d.get("description") and str(eid) not in descs_by_ent:
            descs_by_ent[str(eid)] = str(d["description"])
        if d.get("label") == "animal":
            desc = d.get("description") or d.get("color") or "animal"
            if desc not in animals:
                animals.append(str(desc))

    entities_summary: list[dict[str, Any]] = []
    for ent in entities_rows:
        eid = str(ent["entity_id"])
        desc = descs_by_ent.get(eid) or ent.get("make_model") or ent.get("color") or ""
        entities_summary.append(
            {
                "label": ent["label"],
                "description": desc,
                "zones": zones_by_ent.get(eid, []),
                "first_seen": fmt_hhmm(ent["first_seen"]),
                "last_seen": fmt_hhmm(ent["last_seen"]),
                "activities": _collapse_activities(acts_by_ent.get(eid, [])),
            }
        )

    alerts_summary = [
        {
            "rule_id": a["rule_id"],
            "severity": a["severity"],
            "time": fmt_hhmm(a["ts"]),
        }
        for a in alerts_rows
    ]

    return {
        "session_id": session_id,
        "frame_count": int(stats["frame_count"]),
        "duration_seconds": round(duration_seconds, 1),
        "monitoring_windows": monitoring_windows,
        "lighting": majority_lighting,
        "entities": entities_summary,
        "animals": animals,
        "alert_count": int(stats["total_alerts"]),
        "alert_counts": stats["alert_counts"],
        "alerts": alerts_summary,
    }


def _clean_entity_desc(lbl: str, desc: str) -> str:
    cleaned = " ".join((desc or "").strip().split())
    cleaned = re.sub(
        r"^(?:the image is )?(?:a )?(?:black and white |grayscale |monochrome )?(?:photograph|photo|image) of\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    if lbl == "person":
        cleaned = re.sub(
            r"^(?:a\s+)?(?:person|man|woman|pedestrian|individual)\s+(?:in\s+)?",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
    return cleaned.strip(" ,.;:-")


def _deterministic_summary_from_facts(facts: dict[str, Any]) -> str:
    frame_count = int(facts["frame_count"])
    if frame_count == 0:
        return "No frames were logged in this session."

    windows = int(facts["monitoring_windows"])
    dur_s = float(facts["duration_seconds"])
    light = str(facts["lighting"])
    light_word = f"{light} " if light != "unknown" else ""

    first_time = ""
    if facts["entities"]:
        first_time = str(facts["entities"][0].get("first_seen") or "")
    elif facts["alerts"]:
        first_time = str(facts["alerts"][0].get("time") or "")
    when_clause = f" at {first_time}" if first_time else ""

    if windows > 1:
        lead = f"Across {windows} monitoring windows, the drone logged {frame_count} frames"
    elif dur_s < 120.0:
        sec_n = int(round(dur_s))
        lead = f"In a {sec_n}-second {light_word}clip{when_clause}, the drone logged {frame_count} frames"
    else:
        min_n = max(1, round(dur_s / 60.0))
        lead = f"In a {min_n}-minute {light_word}session{when_clause}, the drone logged {frame_count} frames"

    # Summarize unique subjects (who, where, what) without raw caption duplication
    ent_phrases: list[str] = []
    seen_subjects: set[str] = set()
    for ent in facts["entities"]:
        lbl = str(ent["label"])
        desc = _clean_entity_desc(lbl, str(ent.get("description") or ""))
        acts = [a for a in (ent.get("activities") or []) if a]
        zones = [z for z in (ent.get("zones") or []) if z]
        if lbl == "person":
            subj = f"a person ({desc})" if desc and len(desc) < 40 else "a person"
        elif lbl in {"car", "truck", "bus", "motorcycle"} and (
            not desc or "door" in desc.lower() or "handle" in desc.lower() or len(desc) >= 28
        ):
            subj = f"a {lbl}"
        elif desc and lbl not in desc.lower():
            subj = f"a {desc} {lbl}"
        elif desc and len(desc) < 32:
            subj = f"a {desc}"
        else:
            subj = f"a {lbl}"
        if acts:
            if lbl in {"car", "truck", "bus", "motorcycle"} and acts == ["parked"]:
                subj = f"a parked {lbl}"
            else:
                subj += f" {' and '.join(acts[:2])}"
        if zones:
            subj += f" in {zones[0]}"
        if subj not in seen_subjects:
            seen_subjects.add(subj)
            ent_phrases.append(subj)
        if len(ent_phrases) >= 3:
            break

    ent_clause = f" showing {', '.join(ent_phrases)}" if ent_phrases else ""

    total_alerts = int(facts["alert_count"])
    ac = facts["alert_counts"]
    sev_parts = [
        f"{ac[s]} {s}"
        for s in ("critical", "high", "medium", "low")
        if int(ac.get(s, 0)) > 0
    ]
    sev_text = f" ({', '.join(sev_parts)})" if sev_parts else ""
    alert_word = "alert" if total_alerts == 1 else "alerts"
    return f"{lead}{ent_clause}, raising {total_alerts} {alert_word}{sev_text}."


def _is_valid_one_sentence_rewrite(candidate: str, facts: dict[str, Any], fallback: str) -> bool:
    text = candidate.strip()
    if not text or len(text.split()) > 40:
        return False
    # Exactly one sentence: ends with '.', no internal sentence-ending punctuation followed by space
    if not text.endswith("."):
        return False
    body = text[:-1]
    if re.search(r"[.!?]\s+", body):
        return False

    facts_blob = json.dumps(facts) + " " + fallback
    allowed_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", facts_blob))
    cand_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", text))
    if not cand_nums.issubset(allowed_nums):
        return False

    allowed_times = set(re.findall(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", facts_blob))
    cand_times = set(re.findall(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", text))
    if not cand_times.issubset(allowed_times):
        return False

    return True


def video_summary(
    conn: sqlite3.Connection,
    session_id: str,
    llm: Any = None,
    cache_dir: str | Path = "data/vlm_cache",
    use_cloud_llm: bool = False,
) -> str:
    """Generate a single-sentence summary for a session from DB facts with guarded LLM rewrite."""
    facts = _build_facts(conn, session_id)
    template = _deterministic_summary_from_facts(facts)
    if int(facts["frame_count"]) == 0:
        return template

    facts_hash = hashlib.sha256(json.dumps(facts, sort_keys=True).encode("utf-8")).hexdigest()
    cache_file = Path(cache_dir) / f"summary_{facts_hash}.txt"
    if cache_file.exists():
        cached = cache_file.read_text(encoding="utf-8").strip()
        if _is_valid_one_sentence_rewrite(cached, facts, template):
            return cached

    load_env_file(".env")
    api_key = clean_env_value(os.environ.get("OPENROUTER_API_KEY", ""))
    if llm is None and (not use_cloud_llm or not api_key):
        return template

    rewritten: Optional[str] = None
    if llm is not None:
        try:
            rewritten = str(llm(facts)) if callable(llm) else str(llm.rewrite(facts))
        except Exception:
            rewritten = None
    else:
        model = clean_env_value(
            os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
        )
        prompt = (
            "Write ONE sentence of at most 40 words summarising this security video for a property owner. "
            "Use only these facts. Mention the most important event and the alert count.\n"
            f"Facts: {json.dumps(facts)}"
        )
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 120,
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            rewritten = str((resp.json().get("choices") or [{}])[0].get("message", {}).get("content") or "")
        except Exception:
            rewritten = None

    if rewritten and _is_valid_one_sentence_rewrite(rewritten, facts, template):
        clean_rewritten = rewritten.strip()
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cache_file.write_text(clean_rewritten, encoding="utf-8")
        return clean_rewritten

    return template
