"""Unit tests for scripts/run_experiments.py (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from droneguard.config import load_rules, load_zones_config
from droneguard.pipeline import PipelineResult
from droneguard.schema import Alert, Observation, ObservedObject
from droneguard.video.frames import SampledFrame
from droneguard.video.mapper import load_video_vocab
from droneguard.video.telemetry_sim import generate_telemetry
from droneguard.video.vlm import FrameState, HazardState, ObjectState, VlmResult
from scripts.run_experiments import (
    FrameLabel,
    compute_arm_metrics,
    count_hallucinations,
    load_labels,
    main,
    render_experiments_markdown,
    run_arm,
)


def _make_obs(
    frame_id: str,
    objects: list[ObservedObject],
    hazard_fire_smoke: bool = False,
    scene: str = "scene",
) -> Observation:
    return Observation(
        observation_id=f"obs_{frame_id}",
        session_id="exp_test",
        source_type="video",
        frame_id=frame_id,
        timestamp="2026-12-10T02:00:00",
        objects=objects,
        scene_description=scene,
        hazard_fire_smoke=hazard_fire_smoke,
    )


def test_count_hallucinations_and_metrics() -> None:
    labels = {
        "F001": FrameLabel(
            frame_id="F001",
            person_present=True,
            person_near_car=True,
            animal_present=False,
            fire_smoke=False,
        ),
        "F002": FrameLabel(
            frame_id="F002",
            person_present=False,
            person_near_car=False,
            animal_present=False,
            fire_smoke=False,
        ),
    }
    observations = [
        _make_obs(
            "F001",
            [
                ObservedObject(label="person", zone="sidewalk", adjacent_to_vehicle=True),
                ObservedObject(label="animal", zone="road"),
            ],
            hazard_fire_smoke=False,
            scene="person near car and dog",
        ),
        _make_obs(
            "F002",
            [
                ObservedObject(label="person", zone="road"),
            ],
            hazard_fire_smoke=True,
            scene="false fire and hallucinated person",
        ),
    ]
    # F001 has 1 hallucinated animal; F002 has 1 hallucinated person => 2
    assert count_hallucinations(observations, labels) == 2

    vlm_results = [
        VlmResult(frame_state=None, model_used="m", latency_s=1.2, from_cache=False, error=None),
        VlmResult(frame_state=None, model_used="m", latency_s=2.4, from_cache=False, error="bad_json: err"),
    ]
    pipe_res = PipelineResult(
        session_id="exp_test",
        observations=observations,
        alerts=[
            Alert(
                alert_id="A1",
                rule_id="fire_smoke_hazard",
                severity="critical",
                message="Fire or smoke detected, 02:00.",
                ts="2026-12-10T02:00:00",
                zone="unknown",
                frame_ids=["F002"],
            )
        ],
    )
    metrics = compute_arm_metrics(
        arm="B",
        model_used="m",
        observations=observations,
        vlm_results=vlm_results,
        pipe_res=pipe_res,
        person_entities=1,
        labels=labels,
        vlm_stats={"calls": 2, "cache_hits": 0, "failures": 1, "total_latency_s": 3.6},
    )
    assert metrics.frames_evaluated == 2
    assert metrics.person_present_acc == 0.5
    assert metrics.person_near_car_acc == 1.0
    assert metrics.animal_present_acc == 0.5
    assert metrics.fire_smoke_acc == 0.5
    assert metrics.false_fire_frames == 1
    assert metrics.fire_alert_raised is True
    assert metrics.person_entities == 1
    assert metrics.schema_failures == 1
    assert metrics.hallucination_count == 2
    assert metrics.calls == 2
    assert metrics.cache_hits == 0
    assert metrics.avg_latency_s == 1.8
    assert metrics.max_latency_s == 2.4


def test_missing_labels_exits_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "missing_labels.json"
    with pytest.raises(FileNotFoundError, match="Labels file not found"):
        load_labels(missing)

    code = main(["--labels", str(missing), "--out", str(tmp_path / "EXPERIMENTS.md")])
    assert code == 1
    err = capsys.readouterr().err
    assert "Ground-truth labels file not found" in err


def test_run_arm_memory_difference_and_markdown(tmp_path: Path) -> None:
    class _CaptureVlm:
        def __init__(self) -> None:
            self.user_texts: list[str] = []

        def describe(self, image_jpeg: bytes, system_prompt: str, user_text: str) -> VlmResult:
            self.user_texts.append(user_text)
            fs = FrameState(
                scene="Person in dark hoodie walking on sidewalk.",
                lighting="night",
                objects=[
                    ObjectState(
                        label="person",
                        color="black",
                        description="dark hoodie",
                        activity="walking",
                        zone="sidewalk",
                        adjacent_to_vehicle=False,
                    )
                ],
                hazards=HazardState(fire_or_smoke=False),
            )
            return VlmResult(frame_state=fs, model_used="stub-vl", latency_s=0.1, from_cache=True)

        def stats(self) -> dict[str, int | float]:
            return {"calls": 0, "cache_hits": len(self.user_texts), "failures": 0, "total_latency_s": 0.0}

    sampled = [
        SampledFrame(index=1, frame_id="F001", t_seconds=0.0, jpeg_bytes=b"\xff\xd8\xff"),
        SampledFrame(index=2, frame_id="F002", t_seconds=1.0, jpeg_bytes=b"\xff\xd8\xff"),
    ]
    timestamps = ["2026-12-10T02:00:00", "2026-12-10T02:00:01"]
    tel = generate_telemetry(timestamps)
    zones_cfg = load_zones_config("data/zones_footage1.yaml")
    rules_cfg = load_rules("config/rules.yaml", "config/rules_video.yaml")
    vocab = load_video_vocab()
    labels = {
        "F001": FrameLabel(frame_id="F001", person_present=True),
        "F002": FrameLabel(frame_id="F002", person_present=True),
    }

    cap_a = _CaptureVlm()
    m_a = run_arm(
        "A",
        sampled,
        timestamps,
        tel,
        zones_cfg,
        rules_cfg,
        vocab,
        labels,
        api_key="",
        primary_model="stub-primary",
        fallback_model="stub-fallback",
        cache_dir=tmp_path,
        replay=True,
        vlm_override=cap_a,
    )
    cap_b = _CaptureVlm()
    m_b = run_arm(
        "B",
        sampled,
        timestamps,
        tel,
        zones_cfg,
        rules_cfg,
        vocab,
        labels,
        api_key="",
        primary_model="stub-primary",
        fallback_model="stub-fallback",
        cache_dir=tmp_path,
        replay=True,
        vlm_override=cap_b,
    )

    # Arm A always has "Earlier frames (oldest first):\nnone"
    assert "Earlier frames (oldest first):\nnone" in cap_a.user_texts[1]
    # Arm B includes F001 memory note in frame 2
    assert "Earlier frames (oldest first):\nnone" not in cap_b.user_texts[1]
    assert m_a.person_entities == 1
    assert m_b.person_entities == 1

    md = render_experiments_markdown(
        [m_a, m_b],
        labels=labels,
        example_ids=["F001", "F002"],
        primary_model="stub-primary",
        fallback_model="stub-fallback",
    )
    assert "stub-primary" in md
    assert "TODO(me)" in md
    assert "You are the vision module of a security drone" in md
