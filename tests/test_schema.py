"""Tests for Phase 1 schema models and config validation."""

from __future__ import annotations

from pathlib import Path
import pytest
from pydantic import ValidationError

from droneguard.config import ConfigError, load_rules_config, load_zones_config
from droneguard.schema import Observation, ObservedObject, Telemetry


def test_telemetry_valid_and_bad_battery_rejected() -> None:
    valid = Telemetry(
        timestamp="2026-12-10T00:01:00",
        lat=20.2961,
        lon=85.8245,
        altitude_m=30.0,
        battery_pct=22,
        location="main_gate",
        status="monitoring",
        heading_deg=90,
    )
    assert valid.battery_pct == 22

    with pytest.raises(ValidationError):
        Telemetry(
            timestamp="2026-12-10T00:01:00",
            lat=20.2961,
            lon=85.8245,
            altitude_m=30.0,
            battery_pct=105,
            location="main_gate",
            status="monitoring",
            heading_deg=90,
        )

    with pytest.raises(ValidationError):
        Telemetry(
            timestamp="2026-12-10T00:01:00",
            lat=20.2961,
            lon=85.8245,
            altitude_m=30.0,
            battery_pct=-5,
            location="main_gate",
            status="monitoring",
            heading_deg=90,
        )


def test_observed_object_signature_and_display_name() -> None:
    truck = ObservedObject(
        label="truck",
        color="blue",
        make_model="Ford F150",
        zone="driveway",
    )
    assert truck.signature() == "truck|blue|ford f150"
    assert truck.display_name() == "Blue Ford F150"

    plain_truck = ObservedObject(label="truck", color="blue", zone="driveway")
    assert plain_truck.signature() == "truck|blue|-"
    assert plain_truck.display_name() == "Blue truck"

    person_black = ObservedObject(label="person", color="black", zone="main_gate")
    assert person_black.signature() == "person|black|-"
    assert person_black.display_name() == "Person in black"

    person_plain = ObservedObject(label="person", zone="main_gate")
    assert person_plain.signature() == "person|-|-"
    assert person_plain.display_name() == "Person"


def test_observation_model() -> None:
    obs = Observation(
        observation_id="obs_F001",
        session_id="sess_01",
        source_type="text",
        frame_id="F001",
        timestamp="2026-12-10T22:15:00",
        objects=[ObservedObject(label="car", color="red", zone="main_gate")],
        scene_description="Red car at main gate",
    )
    assert obs.camera_id == "drone_01"
    assert obs.objects[0].confidence == 1.0


def test_config_validation_names_bad_key(tmp_path: Path) -> None:
    bad_rules = tmp_path / "rules.yaml"
    bad_rules.write_text(
        """
night_hours:
  start: "22:00"
  end: "05:00"
presence_gap_seconds: 45
entry_zones: [main_gate]
loitering:
  dwell_seconds: 60
  labels: [person]
battery_low_pct: 150
battery_rearm_pct: 25
altitude:
  min_m: 5
  max_m: 120
repeated_entry:
  min_visits: 2
  labels: [car]
severities:
  night_presence: high
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="battery_low_pct"):
        load_rules_config(bad_rules)

    assert "back_yard" in load_zones_config().restricted_zone_names()
    assert load_rules_config().battery_low_pct == 20
