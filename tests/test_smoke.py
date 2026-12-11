"""Phase 0 smoke test: verify every module in droneguard imports cleanly."""

from __future__ import annotations

import importlib
import pytest


DRONEGUARD_MODULES = [
    "droneguard",
    "droneguard.schema",
    "droneguard.config",
    "droneguard.timeutil",
    "droneguard.zones",
    "droneguard.text_parser",
    "droneguard.events",
    "droneguard.rules",
    "droneguard.db",
    "droneguard.queries",
    "droneguard.pipeline",
    "droneguard.logfmt",
    "droneguard.agent",
    "droneguard.summary",
    "droneguard.video",
    "droneguard.video.frames",
    "droneguard.video.prompts",
    "droneguard.video.scene_memory",
    "droneguard.video.mapper",
    "droneguard.video.vlm",
    "droneguard.video.telemetry_sim",
]


@pytest.mark.parametrize("module_name", DRONEGUARD_MODULES)
def test_import_droneguard_module(module_name: str) -> None:
    mod = importlib.import_module(module_name)
    assert mod is not None
