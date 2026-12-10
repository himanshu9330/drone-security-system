"""End-to-end verification script printing PASS/FAIL for every DroneGuard check."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard import queries, summary
from droneguard.db import connect
from droneguard.video.vlm import clean_env_value, load_dotenv_if_available
from scripts.evaluate import evaluate_scenario


def _record(results: list[tuple[str, str, str]], name: str, status: str, detail: str = "") -> None:
    results.append((name, status, detail))
    suffix = f" ({detail})" if detail else ""
    print(f"[{status}] {name}{suffix}")


def main() -> int:
    load_dotenv_if_available()
    results: list[tuple[str, str, str]] = []

    # 1. pytest passes
    p_test = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
    if p_test.returncode == 0:
        _record(results, "pytest", "PASS", p_test.stdout.strip().splitlines()[-1] if p_test.stdout.strip() else "ok")
    else:
        _record(results, "pytest", "FAIL", p_test.stdout[-200:] + p_test.stderr[-200:])

    # 2. Text scenario evaluation
    if Path("data/scenario_main.json").exists() and Path("data/expected_alerts.json").exists():
        prec, rec, missing, unexpected = evaluate_scenario("data/scenario_main.json", "data/expected_alerts.json")
        ok_txt = prec == 1.0 and rec == 1.0 and not missing and not unexpected
        _record(results, "text_scenario_main", "PASS" if ok_txt else "FAIL", f"P={prec:.2f}, R={rec:.2f}")
    else:
        prec, rec, _, _ = evaluate_scenario("data/scenario_emergency.json", "data/expected_emergency.json")
        ok_em = prec == 1.0 and rec == 1.0
        _record(results, "text_scenario_emergency", "PASS" if ok_em else "FAIL", f"P={prec:.2f}, R={rec:.2f}")

    # 3. check_vlm.py
    if clean_env_value(os.environ.get("OPENROUTER_API_KEY", "")):
        p_vlm = subprocess.run([sys.executable, "scripts/check_vlm.py"], capture_output=True, text=True)
        _record(results, "check_vlm", "PASS" if p_vlm.returncode == 0 else "FAIL")
    else:
        _record(results, "check_vlm", "SKIP", "OPENROUTER_API_KEY not set")

    db_path = Path("data/demo.db")
    if not db_path.exists():
        _record(results, "demo_db_exists", "FAIL", "data/demo.db missing")
        return 1

    conn = connect(db_path, read_only=True)
    try:
        sessions = {
            r["session_id"]
            for r in conn.execute("SELECT session_id FROM sessions").fetchall()
        }

        # 4. drone_2 DB checks
        if "video_drone_2" in sessions:
            alerts_d2 = queries.alerts(conn, "video_drone_2")
            frame_ids_d2 = {
                r["frame_id"]
                for r in conn.execute(
                    "SELECT frame_id FROM frames WHERE session_id = ?", ("video_drone_2",)
                ).fetchall()
            }
            veh_rz = [
                a for a in alerts_d2
                if a["rule_id"] == "restricted_zone" and not a["message"].lower().startswith("person")
            ]
            has_fire = any(a["rule_id"] == "fire_smoke_hazard" and a["severity"] == "critical" for a in alerts_d2)
            has_resp = any(a["rule_id"] == "probable_responder" for a in alerts_d2)
            all_ev_ok = all(
                all(fid in frame_ids_d2 for fid in json.loads(a.get("frame_ids_json") or "[]"))
                for a in alerts_d2
            )
            summ_d2 = summary.video_summary(conn, "video_drone_2")
            p_show = subprocess.run(
                [sys.executable, "scripts/show_results.py", "--db", str(db_path), "--session", "video_drone_2"],
                capture_output=True,
                text=True,
            )
            show_ok = p_show.returncode == 0 and all(
                s in p_show.stdout for s in ("=== LOGS ===", "=== ALERTS ===", "=== INDEXED FRAMES ===", "=== SUMMARY ===", "=== Q&A ===")
            )

            _record(results, "drone_2_no_vehicle_restricted_zone", "PASS" if not veh_rz else "FAIL", f"found={len(veh_rz)}")
            _record(results, "drone_2_fire_smoke_hazard", "PASS" if has_fire else "FAIL")
            _record(results, "drone_2_probable_responder", "PASS" if has_resp else "FAIL")
            _record(results, "drone_2_evidence_frames_valid", "PASS" if all_ev_ok else "FAIL")
            _record(results, "drone_2_show_results", "PASS" if show_ok else "FAIL")
            _record(results, "drone_2_summary_generated", "PASS" if len(summ_d2) > 10 else "FAIL")
        else:
            _record(results, "drone_2_session", "FAIL", "video_drone_2 not in demo.db")

        # 5. grass clip DB checks
        if "video_recording" in sessions:
            alerts_rec = queries.alerts(conn, "video_recording")
            rz_rec = [a for a in alerts_rec if a["rule_id"] == "restricted_zone"]
            _record(results, "clip1_no_false_restricted_zone", "PASS" if not rz_rec else "FAIL", f"found={len(rz_rec)}")
        else:
            _record(results, "clip1_session", "FAIL", "video_recording not in demo.db")
    finally:
        conn.close()

    # 6. Dashboard AppTest smoke
    p_app = subprocess.run([sys.executable, "-m", "pytest", "tests/test_app_smoke.py", "-q"], capture_output=True, text=True)
    _record(results, "dashboard_apptest", "PASS" if p_app.returncode == 0 else "FAIL")

    failed = [r for r in results if r[1] == "FAIL"]
    print(f"\nSummary: {len(results) - len(failed)}/{len(results)} checks passed/skipped, {len(failed)} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
