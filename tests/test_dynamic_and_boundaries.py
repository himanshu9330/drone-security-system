"""Phase 7 tests: 50 seeded dynamic scenarios, midnight rollover, and config tampering."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import random
import pytest

from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import process_observations
from droneguard.schema import Observation, ObservedObject, Telemetry
from droneguard.timeutil import format_ts, is_night, seconds_between


_LABELS = ["person", "car", "truck", "bus", "motorcycle"]
_COLORS = ["black", "blue", "white", "red", "orange", None]
_ZONES = ["main_gate", "driveway", "garage", "back_yard", "perimeter"]


def _generate_random_observations(seed: int) -> list[Observation]:
    rng = random.Random(seed)
    n_frames = rng.randint(6, 25)
    base_dt = datetime(2026, 12, 10, rng.randint(0, 23), rng.randint(0, 50), 0)
    observations: list[Observation] = []

    current_dt = base_dt
    for idx in range(n_frames):
        if idx > 0:
            current_dt = current_dt + timedelta(seconds=rng.choice([10, 15, 20, 30, 45, 60, 90]))
        ts = format_ts(current_dt)
        frame_id = f"R{idx + 1:03d}"

        n_objs = rng.randint(0, 2)
        objs: list[ObservedObject] = []
        for _ in range(n_objs):
            label = rng.choice(_LABELS)
            color = rng.choice(_COLORS)
            zone = rng.choice(_ZONES)
            make_model = "Ford F150" if (label == "truck" and rng.random() < 0.5) else None
            objs.append(
                ObservedObject(
                    label=label,
                    color=color,
                    make_model=make_model,
                    zone=zone,
                )
            )

        tel = None
        if rng.random() < 0.85:
            tel = Telemetry(
                timestamp=ts,
                lat=20.2961,
                lon=85.8245,
                altitude_m=rng.choice([3.0, 5.0, 30.0, 80.0, 120.0, 145.0]),
                battery_pct=rng.choice([12.0, 19.0, 22.0, 30.0, 85.0]),
                location=rng.choice(_ZONES),
                status="monitoring",
                heading_deg=90.0,
            )

        observations.append(
            Observation(
                observation_id=f"obs_{frame_id}",
                session_id=f"dyn_{seed}",
                source_type="text",
                frame_id=frame_id,
                timestamp=ts,
                objects=objs,
                scene_description=f"synthetic frame {frame_id}",
                telemetry=tel,
            )
        )

    return observations


@pytest.mark.parametrize("seed", range(50))
def test_dynamic_seeded_scenarios_invariants(seed: int) -> None:
    zones_cfg = load_zones_config()
    rules_cfg = load_rules_config()
    observations = _generate_random_observations(seed)

    conn = connect(":memory:")
    try:
        init_schema(conn)
        result = process_observations(conn, f"dyn_{seed}", observations, rules_cfg, zones_cfg)

        frame_ids_in_db = {
            row["frame_id"]
            for row in conn.execute(
                "SELECT frame_id FROM frames WHERE session_id = ?", (f"dyn_{seed}",)
            ).fetchall()
        }
        assert len(frame_ids_in_db) == len(observations)

        # Every detection's frame_id exists in frames
        det_frames = conn.execute(
            "SELECT frame_id FROM detections WHERE session_id = ?", (f"dyn_{seed}",)
        ).fetchall()
        for row in det_frames:
            assert row["frame_id"] in frame_ids_in_db

        # Every event has start_ts <= end_ts
        for ev in result.events:
            assert seconds_between(ev.start_ts, ev.end_ts) >= 0.0

        # Alert timestamps are non-decreasing, frame_ids exist, and dedupe keys are unique
        prev_ts: str | None = None
        seen_dedupe: set[tuple[object, ...]] = set()
        for alert in result.alerts:
            if prev_ts is not None:
                assert seconds_between(prev_ts, alert.ts) >= 0.0
            prev_ts = alert.ts

            assert len(alert.frame_ids) >= 1
            for fid in alert.frame_ids:
                assert fid in frame_ids_in_db

            if alert.rule_id == "night_person":
                key = ("night_person", alert.entity_id)
            elif alert.rule_id in {"loitering", "restricted_zone"}:
                key = (alert.rule_id, alert.details.get("event_id"))
            elif alert.rule_id == "repeated_vehicle_entry":
                key = ("repeated_vehicle_entry", alert.entity_id, alert.details.get("entry_count"))
            else:
                # Hysteresis rules can fire multiple times only after re-arming, never same ts+frame
                key = (alert.rule_id, alert.ts, tuple(alert.frame_ids))

            assert key not in seen_dedupe, f"Duplicate alert key {key} in seed {seed}"
            seen_dedupe.add(key)
    finally:
        conn.close()


def test_midnight_date_rollover_continuous_presence() -> None:
    zones_cfg = load_zones_config()
    rules_cfg = load_rules_config()

    ts1 = "2026-12-10T23:59:30"
    ts2 = "2026-12-11T00:00:00"
    ts3 = "2026-12-11T00:00:30"

    assert all(is_night(ts, rules_cfg.night_hours.start, rules_cfg.night_hours.end) for ts in (ts1, ts2, ts3))
    assert seconds_between(ts1, ts3) == 60.0

    person = ObservedObject(label="person", color="black", zone="main_gate")
    observations = [
        Observation(
            observation_id="obs_M1",
            session_id="midnight",
            source_type="text",
            frame_id="M001",
            timestamp=ts1,
            objects=[person],
            scene_description="person at main gate",
        ),
        Observation(
            observation_id="obs_M2",
            session_id="midnight",
            source_type="text",
            frame_id="M002",
            timestamp=ts2,
            objects=[person],
            scene_description="person at main gate",
        ),
        Observation(
            observation_id="obs_M3",
            session_id="midnight",
            source_type="text",
            frame_id="M003",
            timestamp=ts3,
            objects=[person],
            scene_description="person at main gate",
        ),
    ]

    conn = connect(":memory:")
    try:
        init_schema(conn)
        result = process_observations(conn, "midnight", observations, rules_cfg, zones_cfg)
    finally:
        conn.close()

    assert len(result.events) == 1
    assert result.events[0].dwell_s == 60.0
    assert result.events[0].start_ts == ts1
    assert result.events[0].end_ts == ts3

    rule_ids = [a.rule_id for a in result.alerts]
    assert rule_ids == ["night_person", "loitering"]
    assert result.alerts[0].ts == ts1
    assert result.alerts[1].ts == ts3
    assert result.alerts[1].severity == "high"


def test_rules_yaml_threshold_tampering_changes_behavior(tmp_path: Path) -> None:
    zones_cfg = load_zones_config()
    default_rules = load_rules_config()

    tampered_yaml = tmp_path / "rules_tampered.yaml"
    original_text = Path("config/rules.yaml").read_text(encoding="utf-8")
    tampered_yaml.write_text(
        original_text.replace("dwell_seconds: 60", "dwell_seconds: 30"),
        encoding="utf-8",
    )
    tampered_rules = load_rules_config(tampered_yaml)
    assert tampered_rules.loitering.dwell_seconds == 30.0

    person = ObservedObject(label="person", color="black", zone="main_gate")
    observations = [
        Observation(
            observation_id="obs_T1",
            session_id="tamper",
            source_type="text",
            frame_id="T001",
            timestamp="2026-12-10T00:00:00",
            objects=[person],
        ),
        Observation(
            observation_id="obs_T2",
            session_id="tamper",
            source_type="text",
            frame_id="T002",
            timestamp="2026-12-10T00:00:30",
            objects=[person],
        ),
    ]

    conn1 = connect(":memory:")
    conn2 = connect(":memory:")
    try:
        init_schema(conn1)
        init_schema(conn2)
        res_default = process_observations(conn1, "tamper_def", observations, default_rules, zones_cfg)
        res_tampered = process_observations(conn2, "tamper_mod", observations, tampered_rules, zones_cfg)
    finally:
        conn1.close()
        conn2.close()

    assert [a.rule_id for a in res_default.alerts] == ["night_person"]
    assert [a.rule_id for a in res_tampered.alerts] == ["night_person", "loitering"]
    assert res_tampered.alerts[1].ts == "2026-12-10T00:00:30"
