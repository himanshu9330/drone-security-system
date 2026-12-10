"""CLI script to evaluate DroneGuard alerts against an expected alerts JSON file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import process_observations
from droneguard.text_parser import parse_scenario


def _alert_key(item: dict[str, Any]) -> tuple[str, str, str, str]:
    ts = str(item.get("ts") or item.get("time"))
    return (ts, str(item["rule_id"]), str(item["severity"]), str(item["message"]))


def evaluate_scenario(
    scenario_path: str | Path,
    expected_path: str | Path,
) -> tuple[float, float, list[tuple[str, str, str, str]], list[tuple[str, str, str, str]]]:
    """Run scenario in an in-memory DB and compare alerts to expected JSON."""
    zones_cfg = load_zones_config()
    rules_cfg = load_rules_config()
    observations = parse_scenario(scenario_path, zones_cfg)
    expected_raw: list[dict[str, Any]] = json.loads(
        Path(expected_path).read_text(encoding="utf-8")
    )

    conn = connect(":memory:")
    try:
        init_schema(conn)
        session_id = observations[0].session_id if observations else "eval"
        result = process_observations(conn, session_id, observations, rules_cfg, zones_cfg)
    finally:
        conn.close()

    actual_set = {_alert_key(a.model_dump()) for a in result.alerts}
    expected_set = {_alert_key(e) for e in expected_raw}

    tp = len(actual_set & expected_set)
    precision = tp / len(actual_set) if actual_set else (1.0 if not expected_set else 0.0)
    recall = tp / len(expected_set) if expected_set else (1.0 if not actual_set else 0.0)

    missing = sorted(expected_set - actual_set)
    unexpected = sorted(actual_set - expected_set)
    return precision, recall, missing, unexpected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate DroneGuard alerts against expected JSON.")
    parser.add_argument("--scenario", default="data/scenario_main.json", help="Scenario JSON path")
    parser.add_argument("--expected", default="data/expected_alerts.json", help="Expected alerts JSON path")
    args = parser.parse_args(argv)

    precision, recall, missing, unexpected = evaluate_scenario(args.scenario, args.expected)
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")

    if missing:
        print("\nMissing expected alerts:")
        for item in missing:
            print(f"  - {item}")
    if unexpected:
        print("\nUnexpected alerts:")
        for item in unexpected:
            print(f"  + {item}")

    if precision < 1.0 or recall < 1.0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
