"""Unit tests for Stage A pure-Streamlit UI helpers (no Streamlit runtime)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

import ui.compat as compat
from ui.charts import entity_presence, severity_counts, telemetry_frame
from ui.native import fmt_clock, fmt_duration, label_icon, md_safe, sev_md, worst_severity


def test_md_safe_escapes_markdown_and_handles_none() -> None:
    assert md_safe(None) == ""
    assert md_safe("<b>hi</b>") == "\\<b\\>hi\\</b\\>"
    assert md_safe("*bold*") == "\\*bold\\*"
    assert md_safe("$5 and $6") == "\\$5 and \\$6"
    assert md_safe("# heading") == "\\# heading"
    assert md_safe("[link](x)") == "\\[link\\](x)"
    assert md_safe("a|b") == "a\\|b"


def test_sev_md_and_worst_severity() -> None:
    crit = sev_md("critical")
    assert "🔴" in crit and "CRITICAL" in crit and ":red[" in crit

    unk = sev_md("something_unknown")
    assert "⚪" in unk and "INFO" in unk and ":gray[" in unk

    assert worst_severity([]) == "info"
    assert worst_severity(["low", "medium"]) == "medium"
    assert worst_severity(["low", "critical", "high"]) == "critical"


def test_fmt_duration_fmt_clock_and_label_icon() -> None:
    assert fmt_duration(12) == "12 s"
    assert fmt_duration(185) == "3 min 5 s"
    assert fmt_duration(3725) == "1 h 2 min"

    assert fmt_clock(None) == "--:--:--"
    assert fmt_clock("2026-12-10T02:03:04") == "02:03:04"

    assert label_icon("person") == "🧍"
    assert label_icon("truck") == "🚚"
    assert label_icon("unknown_object") == "📦"


def test_charts_empty_and_thresholds() -> None:
    ep_empty = entity_presence(pd.DataFrame())
    assert list(ep_empty.columns) == ["entity", "label", "first seen", "last seen", "seconds in view"]
    assert ep_empty.empty

    ep_df = entity_presence(
        pd.DataFrame(
            [
                {
                    "entity": "person_b",
                    "label": "person",
                    "start": "2026-12-10T02:00:05",
                    "end": "2026-12-10T02:00:05",
                },
                {
                    "entity": "person_a",
                    "label": "person",
                    "start": "2026-12-10T02:00:00",
                    "end": "2026-12-10T02:00:12",
                },
            ]
        )
    )
    assert ep_df["entity"].tolist() == ["person_a", "person_b"]
    assert ep_df["seconds in view"].tolist() == [12, 1]

    alt_empty, bat_empty = telemetry_frame(None)
    assert alt_empty.empty and bat_empty.empty

    tel_in = pd.DataFrame(
        [
            {"ts": "2026-12-10T02:00:00", "altitude_m": 30.0, "battery_pct": 95.0},
            {"ts": "2026-12-10T02:00:10", "altitude_m": 32.0, "battery_pct": 94.0},
        ]
    )
    alt_no_th, bat_no_th = telemetry_frame(tel_in)
    assert list(alt_no_th.columns) == ["altitude (m)"]
    assert list(bat_no_th.columns) == ["battery (%)"]

    alt_th, bat_th = telemetry_frame(tel_in, altitude_range=(5.0, 120.0), battery_threshold=20.0)
    assert list(alt_th.columns) == ["altitude (m)", "min altitude", "max altitude"]
    assert list(bat_th.columns) == ["battery (%)", "battery threshold"]

    sev_empty = severity_counts(pd.DataFrame())
    assert sev_empty["severity"].tolist() == ["critical", "high", "medium", "low"]
    assert sev_empty["count"].tolist() == [0, 0, 0, 0]

    sev_pop = severity_counts(pd.DataFrame([{"severity": "high"}, {"severity": "high"}, {"severity": "low"}]))
    assert dict(zip(sev_pop["severity"], sev_pop["count"])) == {
        "critical": 0,
        "high": 2,
        "medium": 0,
        "low": 1,
    }


def test_choice_filter_falls_back_to_multiselect_when_pills_missing() -> None:
    calls: list[str] = []

    def fake_multiselect(label: str, options: list[str], default: list[str], key: str, help=None):
        calls.append(key)
        return list(default)

    fake_st = SimpleNamespace(multiselect=fake_multiselect)
    with patch.object(compat, "st", fake_st):
        res = compat.choice_filter("Severity", ["critical", "high"], ["critical"], key="sev_filter")
    assert res == ["critical"]
    assert calls == ["sev_filter"]
