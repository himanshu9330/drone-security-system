"""Phase 8 Streamlit AppTest smoke tests."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_app_runs_on_demo_db() -> None:
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    assert not at.exception
    assert len(at.metric) == 4
    # Overview metrics show frames, detections, events, alerts
    assert int(at.metric[0].value) > 0
    assert int(at.metric[3].value) > 0


def test_app_custom_emergency_scenario_run() -> None:
    at = AppTest.from_file("app.py")
    at.run(timeout=10)
    assert not at.exception

    # Switch dataset radio to "Run my own scenario"
    at.radio[0].set_value("Run my own scenario").run(timeout=10)
    assert not at.exception

    emergency_json = Path("data/scenario_emergency.json").read_text(encoding="utf-8")
    at.text_area[0].set_value(emergency_json).run(timeout=10)

    # Click "Run" button
    run_btn = next(b for b in at.button if b.label == "Run")
    run_btn.click().run(timeout=10)
    assert not at.exception

    # Emergency scenario has 10 frames and 4 expected alerts
    assert len(at.metric) == 4
    assert int(at.metric[0].value) == 10
    assert int(at.metric[3].value) == 4
