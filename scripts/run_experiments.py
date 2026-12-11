"""Run VLM ablation experiments (Arms A-D) against ground-truth frame labels.

Never modifies data/demo.db; each arm runs in a temporary SQLite database.
Requires data/labels/footage1.json (written by the evaluator).
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Optional

from pydantic import BaseModel, Field

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard.config import load_rules, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import PipelineResult, process_observations
from droneguard.schema import Observation
from droneguard.timeutil import format_ts, parse_ts
from droneguard.video.frames import SampledFrame, sample_frames
from droneguard.video.mapper import load_video_vocab, map_frame
from droneguard.video.prompts import SYSTEM_PROMPT, build_user_text
from droneguard.video.scene_memory import SceneMemory
from droneguard.video.telemetry_sim import attach_telemetry, generate_telemetry
from droneguard.video.vlm import OpenRouterVlm, VlmResult, clean_env_value, load_env_file


ARM_NAMES = {
    "A": "no memory",
    "B": "with memory",
    "C": "reasoning on",
    "D": "fallback model",
}


class FrameLabel(BaseModel):
    """Ground-truth binary labels for a single frame."""

    frame_id: str
    person_present: bool = False
    person_near_car: bool = False
    animal_present: bool = False
    fire_smoke: bool = False
    note: str = ""


class ArmMetrics(BaseModel):
    """Evaluation metrics computed for a single experiment arm."""

    arm: str
    arm_name: str
    model_used: str
    frames_evaluated: int
    person_present_acc: float
    person_near_car_acc: float
    animal_present_acc: float
    fire_smoke_acc: float
    false_fire_frames: int
    fire_alert_raised: bool
    person_entities: int
    schema_failures: int
    hallucination_count: int
    calls: int
    cache_hits: int
    avg_latency_s: float
    max_latency_s: float
    frame_descriptions: dict[str, str] = Field(default_factory=dict)


def load_labels(path: str | Path) -> dict[str, FrameLabel]:
    """Load frame labels from JSON (supports list, {'frames': [...]}, or {frame_id: {...}})."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Labels file not found: {p}. Create it first (e.g. "
            '{"frames": [{"frame_id": "F001", "person_present": true, '
            '"person_near_car": false, "animal_present": false, "fire_smoke": false}]}).'
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict) and isinstance(raw.get("frames"), list):
        items = raw["frames"]
    elif isinstance(raw, dict):
        for fid, val in raw.items():
            if isinstance(val, dict):
                entry = dict(val)
                entry.setdefault("frame_id", fid)
                items.append(entry)
    else:
        raise ValueError(f"Unsupported labels JSON format in {p}")

    out: dict[str, FrameLabel] = {}
    for item in items:
        lbl = FrameLabel.model_validate(item)
        out[lbl.frame_id] = lbl
    return out


def count_hallucinations(
    observations: list[Observation],
    labels: dict[str, FrameLabel],
) -> int:
    """Count person or animal objects reported in frames where labels say they are absent."""
    hallucinations = 0
    for obs in observations:
        lbl = labels.get(obs.frame_id)
        if lbl is None:
            continue
        if not lbl.person_present:
            hallucinations += sum(1 for obj in obs.objects if obj.label == "person")
        if not lbl.animal_present:
            hallucinations += sum(1 for obj in obs.objects if obj.label == "animal")
    return hallucinations


def compute_arm_metrics(
    arm: str,
    model_used: str,
    observations: list[Observation],
    vlm_results: list[VlmResult],
    pipe_res: PipelineResult,
    person_entities: int,
    labels: dict[str, FrameLabel],
    vlm_stats: dict[str, Any],
) -> ArmMetrics:
    """Compute per-frame accuracy, false hazards, entities, schema failures, and hallucinations."""
    eval_pairs = [(obs, labels[obs.frame_id]) for obs in observations if obs.frame_id in labels]
    n = len(eval_pairs)

    person_ok = 0
    near_car_ok = 0
    animal_ok = 0
    fire_ok = 0
    false_fire = 0

    for obs, lbl in eval_pairs:
        pred_person = any(o.label == "person" for o in obs.objects)
        pred_near_car = any(o.label == "person" and o.adjacent_to_vehicle for o in obs.objects)
        pred_animal = any(o.label == "animal" for o in obs.objects)
        pred_fire = bool(obs.hazard_fire_smoke)

        if pred_person == lbl.person_present:
            person_ok += 1
        if pred_near_car == lbl.person_near_car:
            near_car_ok += 1
        if pred_animal == lbl.animal_present:
            animal_ok += 1
        if pred_fire == lbl.fire_smoke:
            fire_ok += 1
        if pred_fire and not lbl.fire_smoke:
            false_fire += 1

    schema_failures = sum(
        1
        for r in vlm_results
        if r.error and (r.error.startswith("bad_json") or r.error == "empty_response")
    )
    network_latencies = [r.latency_s for r in vlm_results if not r.from_cache]
    calls = int(vlm_stats.get("calls", 0))
    cache_hits = int(vlm_stats.get("cache_hits", 0))
    avg_lat = (sum(network_latencies) / len(network_latencies)) if network_latencies else 0.0
    max_lat = max(network_latencies) if network_latencies else 0.0

    fire_alert_raised = any(a.rule_id == "fire_smoke_hazard" for a in pipe_res.alerts)
    hallucinations = count_hallucinations(observations, labels)
    descriptions = {obs.frame_id: obs.scene_description for obs in observations}

    denom = n if n > 0 else 1
    return ArmMetrics(
        arm=arm,
        arm_name=ARM_NAMES.get(arm, arm),
        model_used=model_used,
        frames_evaluated=n,
        person_present_acc=round(person_ok / denom, 4) if n > 0 else 0.0,
        person_near_car_acc=round(near_car_ok / denom, 4) if n > 0 else 0.0,
        animal_present_acc=round(animal_ok / denom, 4) if n > 0 else 0.0,
        fire_smoke_acc=round(fire_ok / denom, 4) if n > 0 else 0.0,
        false_fire_frames=false_fire,
        fire_alert_raised=fire_alert_raised,
        person_entities=person_entities,
        schema_failures=schema_failures,
        hallucination_count=hallucinations,
        calls=calls,
        cache_hits=cache_hits,
        avg_latency_s=round(avg_lat, 3),
        max_latency_s=round(max_lat, 3),
        frame_descriptions=descriptions,
    )


def run_arm(
    arm: str,
    sampled: list[SampledFrame],
    timestamps: list[str],
    tel_stream: list[Any],
    zones_cfg: Any,
    rules_cfg: Any,
    vocab: dict[str, Any],
    labels: dict[str, FrameLabel],
    *,
    api_key: str,
    primary_model: str,
    fallback_model: str,
    cache_dir: str | Path,
    replay: bool,
    vlm_override: Any = None,
) -> ArmMetrics:
    """Execute one experiment arm against a temporary SQLite DB and return metrics."""
    model_for_arm = fallback_model if arm == "D" else primary_model
    use_memory = arm in {"B", "C", "D"}

    if vlm_override is not None:
        vlm = vlm_override
    else:
        vlm = OpenRouterVlm(
            api_key=api_key,
            model=model_for_arm,
            fallback_model="" if arm == "D" else fallback_model,
            cache_dir=cache_dir,
            replay=replay,
        )
        if arm == "C":
            # Omit reasoning field so model uses its default reasoning behavior,
            # and vary user prompt tag below so cache keys never collide with Arm B.
            vlm.dropped_fields.add("reasoning")

    memory = SceneMemory(max_items=3)
    observations: list[Observation] = []
    vlm_results: list[VlmResult] = []
    session_id = f"exp_arm_{arm}"

    for frame, ts in zip(sampled, timestamps):
        mem_lines = memory.lines() if use_memory else []
        user_text = build_user_text(zones_cfg, mem_lines, frame.t_seconds)
        if arm == "C":
            user_text = f"{user_text}\n[arm:C reasoning=default]"

        res = vlm.describe(frame.jpeg_bytes, SYSTEM_PROMPT, user_text)
        vlm_results.append(res)
        if use_memory:
            memory.add(frame.t_seconds, res.frame_state)

        obs = map_frame(
            res.frame_state,
            session_id=session_id,
            frame_id=frame.frame_id,
            timestamp=ts,
            image_path=None,
            telemetry=None,
            zones_config=zones_cfg,
            vocab=vocab,
        )
        if res.error and res.error not in obs.warnings:
            obs.warnings.append(res.error)
        obs = attach_telemetry(obs, tel_stream)
        observations.append(obs)

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        tmp_db = Path(tmp.name)
    try:
        conn = connect(tmp_db)
        try:
            init_schema(conn)
            pipe_res = process_observations(conn, session_id, observations, rules_cfg, zones_cfg)
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM entities WHERE session_id = ? AND label = 'person'",
                (session_id,),
            ).fetchone()
            person_entities = int(row["cnt"]) if row is not None else 0
        finally:
            conn.close()
    finally:
        tmp_db.unlink(missing_ok=True)

    return compute_arm_metrics(
        arm=arm,
        model_used=model_for_arm,
        observations=observations,
        vlm_results=vlm_results,
        pipe_res=pipe_res,
        person_entities=person_entities,
        labels=labels,
        vlm_stats=vlm.stats(),
    )


def render_experiments_markdown(
    metrics_list: list[ArmMetrics],
    labels: dict[str, FrameLabel],
    example_ids: list[str],
    primary_model: str,
    fallback_model: str,
) -> str:
    """Format experiment results as docs/EXPERIMENTS.md."""
    lines = [
        "# DroneGuard VLM Experiments",
        "",
        "## Model Slugs",
        f"- Primary model (Arms A, B, C): `{primary_model}`",
        f"- Fallback model (Arm D): `{fallback_model}`",
        "",
        "## Arm Comparison",
        "",
        "| Arm | Name | Model | Frames | Person Acc | Near-Car Acc | Animal Acc | Fire/Smoke Acc | False Fire | Fire Alert | Person Entities | Schema Failures | Hallucinations | Calls | Cache Hits | Avg Lat (s) | Max Lat (s) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics_list:
        lines.append(
            f"| {m.arm} | {m.arm_name} | `{m.model_used}` | {m.frames_evaluated} | "
            f"{m.person_present_acc:.2%} | {m.person_near_car_acc:.2%} | "
            f"{m.animal_present_acc:.2%} | {m.fire_smoke_acc:.2%} | "
            f"{m.false_fire_frames} | {m.fire_alert_raised} | {m.person_entities} | "
            f"{m.schema_failures} | {m.hallucination_count} | {m.calls} | {m.cache_hits} | "
            f"{m.avg_latency_s:.3f} | {m.max_latency_s:.3f} |"
        )

    by_arm = {m.arm: m for m in metrics_list}
    arm_a = by_arm.get("A")
    arm_b = by_arm.get("B")

    lines.extend([
        "",
        "## Example Frames",
        "",
        "| Frame ID | My Label | Arm A Description | Arm B Description | Where It Failed |",
        "| --- | --- | --- | --- | --- |",
    ])
    for fid in example_ids[:5]:
        lbl = labels.get(fid)
        if lbl is not None:
            lbl_str = (
                f"person={lbl.person_present}, near_car={lbl.person_near_car}, "
                f"animal={lbl.animal_present}, fire={lbl.fire_smoke}"
            )
            if lbl.note:
                lbl_str = f"{lbl_str} ({lbl.note})"
        else:
            lbl_str = "missing label"
        desc_a = arm_a.frame_descriptions.get(fid, "N/A") if arm_a else "not run"
        desc_b = arm_b.frame_descriptions.get(fid, "N/A") if arm_b else "not run"
        lines.append(
            f"| {fid} | {lbl_str} | {desc_a.replace('|', '/')} | {desc_b.replace('|', '/')} | TODO(me) |"
        )

    lines.extend([
        "",
        "## Exact System Prompt",
        "",
        "```text",
        SYSTEM_PROMPT,
        "```",
        "",
    ])
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run VLM ablation experiments on footage1.")
    parser.add_argument("--video", default="data/videos/footage1.mp4", help="Input video path")
    parser.add_argument("--labels", default="data/labels/footage1.json", help="Ground-truth labels JSON")
    parser.add_argument("--zones", default="data/zones_footage1.yaml", help="Zones YAML")
    parser.add_argument("--rules", default="config/rules_video.yaml", help="Rules override YAML")
    parser.add_argument("--arms", default="A,B,C,D", help="Comma-separated arms to run (e.g. A,B)")
    parser.add_argument("--examples", default="F001,F003,F005,F008,F011", help="5 example frame IDs")
    parser.add_argument("--fps", type=float, default=1.0, help="Sampling FPS")
    parser.add_argument("--max-frames", type=int, default=60, help="Max sampled frames")
    parser.add_argument("--video-start", default="2026-12-10T02:00:00", help="Simulated start ISO time")
    parser.add_argument("--replay", action="store_true", help="Use cache only (no network)")
    parser.add_argument("--cache-dir", default="data/vlm_cache", help="VLM cache directory")
    parser.add_argument("--out", default="docs/EXPERIMENTS.md", help="Output markdown report path")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_env_file(".env")
    args = build_arg_parser().parse_args(argv)

    labels_path = Path(args.labels)
    if not labels_path.exists():
        print(
            f"ERROR: Ground-truth labels file not found at {labels_path}.\n"
            "Create data/labels/footage1.json before running experiments.",
            file=sys.stderr,
        )
        return 1

    labels = load_labels(labels_path)
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    invalid = [a for a in arms if a not in ARM_NAMES]
    if invalid:
        print(f"ERROR: Unknown arm(s): {', '.join(invalid)}. Valid: A, B, C, D.", file=sys.stderr)
        return 1

    api_key = clean_env_value(os.environ.get("OPENROUTER_API_KEY", ""))
    replay = bool(args.replay or not api_key)
    primary_model = clean_env_value(
        os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
    )
    fallback_model = clean_env_value(
        os.environ.get("OPENROUTER_FALLBACK_MODEL", "nvidia/nemotron-nano-12b-v2-vl:free")
    )

    zones_cfg = load_zones_config(args.zones)
    override_path = None if str(args.rules).replace("\\", "/") == "config/rules.yaml" else args.rules
    rules_cfg = load_rules("config/rules.yaml", override_path)
    vocab = load_video_vocab()

    sampled = sample_frames(args.video, fps=args.fps, max_frames=args.max_frames, long_side=768, jpeg_quality=80)
    start_dt = parse_ts(args.video_start)
    timestamps = [format_ts(start_dt + timedelta(seconds=f.t_seconds)) for f in sampled]
    tel_stream = generate_telemetry(timestamps)

    metrics_list: list[ArmMetrics] = []
    for arm in arms:
        m = run_arm(
            arm=arm,
            sampled=sampled,
            timestamps=timestamps,
            tel_stream=tel_stream,
            zones_cfg=zones_cfg,
            rules_cfg=rules_cfg,
            vocab=vocab,
            labels=labels,
            api_key=api_key,
            primary_model=primary_model,
            fallback_model=fallback_model,
            cache_dir=args.cache_dir,
            replay=replay,
        )
        metrics_list.append(m)

    example_ids = [fid.strip() for fid in args.examples.split(",") if fid.strip()]
    md = render_experiments_markdown(
        metrics_list=metrics_list,
        labels=labels,
        example_ids=example_ids,
        primary_model=primary_model,
        fallback_model=fallback_model,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"Wrote {out_path} ({len(metrics_list)} arm(s), replay={replay}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
