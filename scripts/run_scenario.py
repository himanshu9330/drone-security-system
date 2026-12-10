"""CLI script to run a text-described scenario through the DroneGuard pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.logfmt import alert_line
from droneguard.pipeline import process_observations
from droneguard.text_parser import parse_scenario


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a DroneGuard scenario into SQLite.")
    parser.add_argument("--scenario", required=True, help="Path to scenario JSON file")
    parser.add_argument("--db", default="data/demo.db", help="Path to SQLite database")
    parser.add_argument("--session-id", default=None, help="Session ID override")
    parser.add_argument("--rules", default="config/rules.yaml", help="Path to rules.yaml")
    args = parser.parse_args(argv)

    try:
        zones_cfg = load_zones_config()
        rules_cfg = load_rules_config(args.rules)
        observations = parse_scenario(args.scenario, zones_cfg)
    except Exception as exc:
        print(f"Error loading scenario: {exc}", file=sys.stderr)
        return 1

    session_id = args.session_id or (observations[0].session_id if observations else "default")
    conn = connect(args.db)
    try:
        init_schema(conn)
        result = process_observations(conn, session_id, observations, rules_cfg, zones_cfg)
    except Exception as exc:
        print(f"Error processing scenario: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()

    print("=== LOG LINES ===")
    for line in result.log_lines:
        print(line)

    print("\n=== ALERTS ===")
    for alert in result.alerts:
        print(f"[{alert.severity.upper()}] {alert.rule_id}: {alert_line(alert)}")

    print("\n=== STATS ===")
    for key, val in result.stats.items():
        print(f"{key}: {val}")

    if result.warnings:
        print("\n=== WARNINGS ===")
        for warn in result.warnings:
            print(f"- {warn}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
