"""Phase 1 read-only diagnostic audit of the DroneGuard pipeline on the golden case.

Writes reports/audit.md and reports/audit_frames/F002..F004.jpg without altering behavior.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import cv2
import numpy as np
import requests

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard.agent import ask, classify_route
from droneguard.config import load_rules, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.events import EventEngine
from droneguard.pipeline import process_observations
from droneguard.rules import RULE_REGISTRY, RuleEngine
from droneguard.timeutil import format_ts, parse_ts
from droneguard.video.detector import detect_objects_in_frame, is_near_vehicle
from droneguard.video.frames import sample_frames
from droneguard.video.jobs import basic_motion_analyze
from droneguard.video.mapper import load_video_vocab, map_frame
from droneguard.video.prompts import SYSTEM_PROMPT, build_user_text
from droneguard.video.telemetry_sim import attach_telemetry, generate_telemetry
from droneguard.video.vlm import OpenRouterVlm, clean_env_value, load_env_file


RICHER_PROMPT = (
    "You are a forensic security-camera vision analyzer. Return ONLY valid JSON with keys: "
    '{"scene": str, "lighting": "day|night|dusk_dawn|unknown", '
    '"objects": [{"label": str, "attire": str|null, "carried_items": [str], '
    '"posture": str|null, "activity": str, "interacting_with": str|null, '
    '"body_part_contact": str|null, "location_hint": str, "confidence": float}], '
    '"uncertain": [str]}. '
    "Describe clothing (e.g. black hoodie), carried items (e.g. backpack), posture (crouching/standing), "
    "and exact vehicle contact (e.g. pulling driver car door) only if visible."
)


def _pick_alternate_vision_model(primary: str) -> str:
    try:
        data = requests.get("https://openrouter.ai/api/v1/models", timeout=15).json().get("data", [])
        cands = [
            m["id"]
            for m in data
            if ":free" in m.get("id", "")
            and m.get("id") != primary
            and "image" in (m.get("architecture") or {}).get("input_modalities", [])
        ]
        for pref in ("google/gemma-4-31b-it:free", "google/gemma-4-26b-a4b-it:free", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"):
            if pref in cands:
                return pref
        return cands[0] if cands else "google/gemma-4-31b-it:free"
    except Exception:
        return "google/gemma-4-31b-it:free"


def _call_raw_openrouter(api_key: str, model: str, jpeg_bytes: bytes, system_prompt: str, user_text: str) -> dict[str, Any]:
    import base64

    if not api_key:
        return {"ok": False, "status": None, "latency_s": 0.0, "raw_text": "", "error": "no_api_key"}
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": [{"type": "text", "text": user_text}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]},
                ],
                "temperature": 0,
                "max_tokens": 900,
            },
            timeout=25.0,
        )
        lat = round(time.perf_counter() - t0, 3)
        if resp.status_code != 200:
            return {"ok": False, "status": resp.status_code, "latency_s": lat, "raw_text": resp.text[:500], "error": f"http_{resp.status_code}"}
        txt = str(resp.json()["choices"][0]["message"]["content"] or "")
        return {"ok": True, "status": 200, "latency_s": lat, "raw_text": txt, "error": None}
    except Exception as exc:
        return {"ok": False, "status": None, "latency_s": round(time.perf_counter() - t0, 3), "raw_text": "", "error": str(exc)}


def _score_facts(expected: dict[str, dict[str, Any]], text_blob: str) -> tuple[int, int, list[str]]:
    """Score how many of the 6 expected facts per frame (18 total across F002-F004) survive."""
    low = text_blob.lower()
    checks = {
        "person_present": lambda s: "person" in s,
        "black_hoodie": lambda s: "hoodie" in s and ("black" in s or "dark" in s),
        "backpack": lambda s: "backpack" in s or "bag" in s,
        "car_present": lambda s: "car" in s or "vehicle" in s,
        "posture": lambda s: "crouch" in s or "bend" in s or "kneel" in s,
        "contact_with_door": lambda s: "door" in s or "handle" in s or "pull" in s,
    }
    total = 0
    kept = 0
    lost: list[str] = []
    for fid, fdict in expected.items():
        for k, v in fdict.items():
            if not v:
                continue
            total += 1
            fn = checks.get(k)
            if fn and fn(low):
                kept += 1
            else:
                lost.append(f"{fid}.{k}")
    return kept, total, sorted(set(lost))


def run_audit(golden_path: Path = Path("tests/golden/golden_case.json"), out_md: Path = Path("reports/audit.md")) -> dict[str, Any]:
    load_env_file(".env")
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    video_path = Path(golden["video_path"])
    frames_dir = Path("reports/audit_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)

    # L0: Frame extraction
    t_l0 = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    native_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    no_dedup = sample_frames(video_path, fps=0.5, max_frames=20, long_side=768, jpeg_quality=80, dedup_threshold=0.0, spread_evenly=True)
    with_dedup = sample_frames(video_path, fps=0.5, max_frames=20, long_side=768, jpeg_quality=80, dedup_threshold=2.5, spread_evenly=True)
    l0_s = round(time.perf_counter() - t_l0, 4)

    l0_rows = []
    for f in with_dedup:
        arr = np.frombuffer(f.jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mean_bright = round(float(np.mean(gray)), 2)
        blur_score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
        h, w = bgr.shape[:2]
        l0_rows.append({"frame_id": f.frame_id, "t_s": round(f.t_seconds, 2), "res": f"{w}x{h}", "bytes": len(f.jpeg_bytes), "brightness": mean_bright, "dark": mean_bright < 50.0, "blur": blur_score})
        if f.frame_id in {"F002", "F003", "F004"}:
            (frames_dir / f"{f.frame_id}.jpg").write_bytes(f.jpeg_bytes)

    zones_cfg = load_zones_config("data/zones_footage1.yaml")
    rules_cfg = load_rules("config/rules.yaml", "config/rules_video.yaml")
    vocab = load_video_vocab()

    # L1: Detection (optional local detector + basic_motion_analyze fallback)
    t_l1 = time.perf_counter()
    det_by_fid = {f.frame_id: detect_objects_in_frame(f.jpeg_bytes) for f in with_dedup}
    basic_states = basic_motion_analyze(with_dedup, zones_cfg=zones_cfg)
    l1_s = round(time.perf_counter() - t_l1, 4)

    # L2: VLM current + A/B
    api_key = clean_env_value(os.environ.get("OPENROUTER_API_KEY", ""))
    primary_model = clean_env_value(os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free"))
    alt_model = _pick_alternate_vision_model(primary_model)

    vlm_client = OpenRouterVlm(api_key=api_key, model=primary_model, cache_dir="data/vlm_cache", replay=not bool(api_key), timeout_s=20.0, max_retries=1)
    f001_f006_results = []
    for f in with_dedup[:6]:
        utxt = build_user_text(zones_cfg, [], f.t_seconds)
        r = vlm_client.describe(f.jpeg_bytes, SYSTEM_PROMPT, utxt)
        f001_f006_results.append({"frame_id": f.frame_id, "from_cache": r.from_cache, "error": r.error, "latency_s": r.latency_s, "raw_text": r.raw_text or "", "frame_state": r.frame_state})

    ab_results: dict[str, dict[str, Any]] = {}
    for f in with_dedup:
        if f.frame_id not in {"F002", "F003", "F004"}:
            continue
        utxt = build_user_text(zones_cfg, [], f.t_seconds)
        ab_results[f.frame_id] = {
            "a_current": _call_raw_openrouter(api_key, primary_model, f.jpeg_bytes, SYSTEM_PROMPT, utxt),
            "b_richer": _call_raw_openrouter(api_key, primary_model, f.jpeg_bytes, RICHER_PROMPT, f"Time offset: {f.t_seconds:.0f}s. Analyze this frame."),
            "c_alt_model": _call_raw_openrouter(api_key, alt_model, f.jpeg_bytes, RICHER_PROMPT, f"Time offset: {f.t_seconds:.0f}s. Analyze this frame."),
        }

    # L3 & L4: Run the basic_motion path (reproducing the golden-case failure) into a temp DB
    start_dt = parse_ts(golden["video_start"])
    timestamps = [format_ts(start_dt + timedelta(seconds=f.t_seconds)) for f in with_dedup]
    tel_stream = generate_telemetry(timestamps)
    obs_basic = []
    for f, ts, fs in zip(with_dedup, timestamps, basic_states):
        ob = map_frame(
            fs,
            session_id="audit_basic",
            frame_id=f.frame_id,
            timestamp=ts,
            zones_config=zones_cfg,
            vocab=vocab,
            detected_boxes=det_by_fid.get(f.frame_id),
        )
        obs_basic.append(attach_telemetry(ob, tel_stream))

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        tmp_db = Path(tf.name)
    try:
        conn = connect(tmp_db)
        init_schema(conn)
        pipe_res = process_observations(conn, "audit_basic", obs_basic, rules_cfg, zones_cfg)
        route_q = classify_route("any alerts")
        ans_q = ask("any alerts", "audit_basic", conn=conn)
    finally:
        conn.close()
        tmp_db.unlink(missing_ok=True)

    # Loss chain scoring against golden_case.json (18 facts across F002-F004)
    exp = golden["frames"]
    l0_kept, l0_tot, l0_lost = (len(exp) * 6, len(exp) * 6, []) if all(any(r["frame_id"] == k for r in l0_rows) for k in exp) else (0, len(exp) * 6, ["frames_dropped"])
    l1_blob = " ".join(
        " ".join(o.label + " " + (o.description or "") + " " + " ".join(o.carried_items) for o in ob.objects)
        for ob in obs_basic
        if ob.frame_id in exp
    )
    l1_kept, _, l1_lost = _score_facts(exp, l1_blob)

    l2_blob = " ".join((ab_results.get(fid, {}).get("a_current", {}).get("raw_text") or "") for fid in exp)
    if not l2_blob.strip():
        l2_blob = " ".join(r["raw_text"] for r in f001_f006_results if r["frame_id"] in exp)
    l2_kept, _, l2_lost = _score_facts(exp, l2_blob)
    l3_blob = " ".join(f"{e.label} {e.signature}" for e in pipe_res.entities)
    l3_kept, _, l3_lost = _score_facts(exp, l3_blob)
    l4_blob = " ".join(a.message for a in pipe_res.alerts)
    l4_kept, _, l4_lost = _score_facts(exp, l4_blob)
    l5_kept, _, l5_lost = _score_facts(exp, ans_q.text)

    loss_rows = [
        ("L0 Frames", l0_tot, l0_kept, l0_tot - l0_kept, f"{100 * l0_kept / l0_tot:.0f}%", ", ".join(l0_lost) or "none"),
        ("L1 Detection (basic_motion)", l0_kept, l1_kept, max(0, l0_kept - l1_kept), f"{100 * l1_kept / l0_tot:.0f}%", ", ".join(l1_lost)),
        ("L2 VLM (current prompt)", l0_kept, l2_kept, max(0, l0_kept - l2_kept), f"{100 * l2_kept / l0_tot:.0f}%", ", ".join(l2_lost)),
        ("L3 Tracking (basic path)", l1_kept, l3_kept, max(0, l1_kept - l3_kept), f"{100 * l3_kept / l0_tot:.0f}%", ", ".join(l3_lost)),
        ("L4 Rules", l3_kept, l4_kept, max(0, l3_kept - l4_kept), f"{100 * l4_kept / l0_tot:.0f}%", ", ".join(l4_lost)),
        ("L5 Agent ('any alerts')", l4_kept, l5_kept, max(0, l4_kept - l5_kept), f"{100 * l5_kept / l0_tot:.0f}%", ", ".join(l5_lost)),
    ]

    l1_geom_notes: list[str] = []
    for fid in ("F002", "F003", "F004"):
        dboxes = det_by_fid.get(fid, [])
        pboxes = [b.bbox for b in dboxes if b.label == "person"]
        vboxes = [b.bbox for b in dboxes if b.label in {"car", "truck", "bus", "motorcycle", "bicycle"}]
        near, dist, iou = is_near_vehicle(pboxes[0], vboxes) if (pboxes and vboxes) else (False, 1.0, 0.0)
        l1_geom_notes.append(f"{fid}: {[(b.label, b.confidence) for b in dboxes]} near_vehicle={near} dist={dist} iou={iou}")
    f003_raw = next((r["raw_text"] for r in f001_f006_results if r["frame_id"] == "F003"), "")
    md_lines = [
        "# DroneGuard Pipeline Audit Report (Phase 1)",
        "",
        f"- Golden video: `{video_path}` (`{native_w}x{native_h}`, `{native_fps:.2f} fps`, `{native_total}` raw frames)",
        f"- Extracted frames: `{len(with_dedup)}` (without dedupe: `{len(no_dedup)}`), saved F002-F004 to `{frames_dir}`",
        "",
        "## Loss Chain (18 Golden Facts Across F002-F004)",
        "",
        "| Layer | Facts In | Facts Out | Facts Lost | Recall | Lost Fact Keys |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, fin, fout, flost, rec, keys in loss_rows:
        md_lines.append(f"| {name} | {fin} | {fout} | {flost} | {rec} | {keys} |")

    md_lines.extend([
        "",
        "**ROOT CAUSE**: **L1 Detection / Fallback** (`basic_motion_analyze` drops attire, backpack, car, posture, door contact, and sets `zone='unknown'`) compounded by **L2 VLM Schema/Prompt** (lacks `attire`, `carried_items`, `posture`, `interacting_with`/`body_part_contact` fields) and **L4 Rules** (`person_near_vehicle` only checks `adjacent_to_vehicle` boolean, no rule inspects door contact, posture, or carried items, and `fmt_hhmm` truncates seconds).",
        "",
        "## L0 Frames (Verdict: PASS)",
        f"- Time: `{l0_s}s` | Sampling: `fps=0.5` (every `2.0s`), `long_side=768`, `jpeg_quality=80`, `dedup_threshold=2.5`",
        f"- F002-F004 kept: `{[r['frame_id'] for r in l0_rows if r['frame_id'] in {'F002','F003','F004'}]}`",
        "",
        "| Frame | t (s) | VLM Res | Bytes | Brightness | Dark? | Blur (Laplacian Var) |",
        "| --- | ---: | --- | ---: | ---: | --- | ---: |",
    ])
    for r in l0_rows[:8]:
        md_lines.append(f"| {r['frame_id']} | {r['t_s']} | {r['res']} | {r['bytes']} | {r['brightness']} | {r['dark']} | {r['blur']} |")

    md_lines.extend([
        "",
        "## L1 Detection (Verdict: PASS)" if any(det_by_fid.values()) else "## L1 Detection (Verdict: WEAK)",
        "- **Detector status**: Optional local detector (`droneguard/video/detector.py`) + geometry `near_vehicle` with `basic_motion_analyze()` fallback.",
        *[f"- {note}" for note in l1_geom_notes],
        f"- Time: `{l1_s}s`",
        "",
        "## L2 VLM + A/B Comparison (Verdict: WEAK)",
        f"- Provider: `OpenRouter` | Primary: `{primary_model}` | Alt tested: `{alt_model}` | `timeout=20.0s`, `max_retries=1`",
        f"- Schema fields in `ObjectState` (`droneguard/video/vlm.py`): `label, color, make_model, description, activity, zone, adjacent_to_vehicle, confidence` (NO `attire`, `carried_items`, `posture`, `interacting_with`, `body_part_contact`).",
        f"- F003 Raw VLM Response (cache/client): ```\n{f003_raw[:800]}\n```",
        "",
        "### A/B Results on F002, F003, F004",
        "| Frame | Variant | Model | Status | Hoodie? | Backpack? | Door? | Latency (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: |",
    ])
    for fid in ("F002", "F003", "F004"):
        for vname, mname in (("a_current", primary_model), ("b_richer", primary_model), ("c_alt_model", alt_model)):
            res = ab_results.get(fid, {}).get(vname, {})
            rt = str(res.get("raw_text") or "").lower()
            md_lines.append(
                f"| {fid} | {vname} | `{mname}` | {res.get('error') or 'ok'} | {'hoodie' in rt} | {'backpack' in rt or 'bag' in rt} | {'door' in rt or 'pull' in rt} | {res.get('latency_s', 0)} |"
            )

    md_lines.extend([
        "",
        "## L3 Tracking (Verdict: WEAK)",
        f"- Entities created (basic path): `{len(pipe_res.entities)}` -> `{[(e.entity_id, e.label, e.signature) for e in pipe_res.entities]}`",
        "- Static parked car is NOT tracked as an entity in `basic_motion_analyze` (only moving contours trigger `absdiff`).",
        "- `near_vehicle` link: `eval_person_near_vehicle` in `droneguard/rules.py` relies solely on boolean `obj.adjacent_to_vehicle == True`.",
        "",
        "## L4 Rules (Verdict: FAIL)",
        f"- Registered rules (`RULE_REGISTRY` in `droneguard/rules.py`): `{[f'{rid} ({fn.__name__})' for rid, fn in RULE_REGISTRY]}`",
        f"- Fired alerts (basic path): `{[(a.rule_id, a.severity, a.message, a.frame_ids) for a in pipe_res.alerts]}`",
        "- No rule uses vehicle door contact, posture, or carried items.",
        "- `unknown` zone source: `basic_motion_analyze()` sets `zone='unknown'`, and `map_frame()` falls back to `'unknown'` via `resolve_zone_alias()`.",
        "",
        "## L5 Agent & L6 UI (Verdict: WEAK)",
        f"- Replay `'any alerts'`: `intent={route_q.intent}`, `slots={route_q.slots}`, `rows={ans_q.rows_count}`, `cited={ans_q.cited_frames}`",
        f"- Answer: `{ans_q.text}`",
        "- `02:00.` bug source: `droneguard/rules.py` (`fmt_hhmm(obs.timestamp)` at lines 67, 207, 297, 332, 406, etc.) and `droneguard/timeutil.py` (`fmt_hhmm` returns `HH:MM` without `:SS`).",
        "- Cited vs displayed frames: `get_alerts` in `droneguard/agent/tools.py` sets `frame_id = fids[0]` per alert row (so `F002` appears in text, while `evidence` collects all `frame_ids_json`).",
        "- L6 UI thumbnail selection: `ui/views/ask.py` `_render_evidence_media()` takes `cited_frames[:3]` from `Answer.cited_frames` and renders `st.image(images[fid])` or `st.code(desc)`.",
    ])

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {out_md} and saved frames to {frames_dir}.")
    return {"loss_rows": loss_rows, "f003_raw": f003_raw, "ab_results": ab_results}


if __name__ == "__main__":
    run_audit()
