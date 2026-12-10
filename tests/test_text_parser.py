"""Tests for Phase 2/6 deterministic text_parser."""

from __future__ import annotations

from pathlib import Path
import pytest

from droneguard.config import load_zones_config
from droneguard.text_parser import parse_frame_text, parse_scenario


def test_parse_frame_text_prefixes_empty_and_objects() -> None:
    zones = load_zones_config()

    for empty in ["no objects", "empty", "nothing", "Frame 1: no objects."]:
        objs, warns = parse_frame_text(empty, zones)
        assert objs == []
        assert warns == []

    objs, warns = parse_frame_text("Frame 7: blue Ford F150 parked at driveway", zones)
    assert warns == []
    assert len(objs) == 1
    assert objs[0].label == "truck"
    assert objs[0].color == "blue"
    assert objs[0].make_model == "Ford F150"
    assert objs[0].zone == "driveway"
    assert objs[0].activity == "parked"

    objs2, warns2 = parse_frame_text(
        "person in black hoodie at main gate and white Toyota Camry near garage",
        zones,
    )
    assert warns2 == []
    assert len(objs2) == 2
    assert objs2[0].label == "person"
    assert objs2[0].color == "black"
    assert objs2[0].zone == "main_gate"
    assert objs2[1].label == "car"
    assert objs2[1].color == "white"
    assert objs2[1].make_model == "Toyota Camry"
    assert objs2[1].zone == "garage"


def test_parse_frame_text_semicolon_typo_zone_and_gibberish() -> None:
    zones = load_zones_config()

    objs, warns = parse_frame_text("red car at helipad; man walking at back yard", zones)
    assert len(objs) == 2
    assert objs[0].zone == "unknown"
    assert objs[1].label == "person"
    assert objs[1].subtype == "man"
    assert objs[1].zone == "back_yard"
    assert objs[1].activity == "walking"
    assert any("unknown" in w.lower() for w in warns)

    gib_objs, gib_warns = parse_frame_text("blorpity zzz 12345", zones)
    assert gib_objs == []
    assert len(gib_warns) == 1
    assert "blorpity" in gib_warns[0]


def test_parse_scenario_sorting_and_duplicate_id_rejection(tmp_path: Path) -> None:
    zones = load_zones_config()

    ooo = tmp_path / "ooo.json"
    ooo.write_text(
        """{
  "scenario_id": "ooo",
  "date": "2026-12-10",
  "frames": [
    {"frame_id": "F002", "time": "12:01:00", "text": "no objects"},
    {"frame_id": "F001", "time": "12:00:00", "text": "person at main gate"}
  ]
}""",
        encoding="utf-8",
    )
    obs = parse_scenario(ooo, zones)
    assert [o.frame_id for o in obs] == ["F001", "F002"]

    dup = tmp_path / "dup.json"
    dup.write_text(
        """{
  "scenario_id": "dup",
  "date": "2026-12-10",
  "frames": [
    {"frame_id": "F001", "time": "12:00:00", "text": "no objects"},
    {"frame_id": "F001", "time": "12:01:00", "text": "no objects"}
  ]
}""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="F001"):
        parse_scenario(dup, zones)
