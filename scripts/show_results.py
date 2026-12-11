"""CLI script to print required DroneGuard outputs (logs, alerts, queries, summary, Q&A)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard import agent, queries, summary
from droneguard.config import load_zones_config
from droneguard.db import connect
from droneguard.rules import zone_display_name
from droneguard.schema import ObservedObject
from droneguard.timeutil import fmt_hhmm


def _build_presence_logs(conn, session_id: str) -> list[str]:
    zones_cfg = load_zones_config()
    rows = conn.execute(
        """
        SELECT e.start_ts, e.zone, e.label, ent.color, ent.make_model
        FROM events e
        LEFT JOIN entities ent
          ON e.entity_id = ent.entity_id AND e.session_id = ent.session_id
        WHERE e.session_id = ?
        ORDER BY e.start_ts ASC, e.event_id ASC
        """,
        (session_id,),
    ).fetchall()
    lines: list[str] = []
    for r in rows:
        obj = ObservedObject(
            label=r["label"],
            color=r["color"],
            make_model=r["make_model"],
            zone=r["zone"],
        )
        z_disp = zone_display_name(r["zone"], zones_cfg)
        lines.append(f"{obj.display_name()} spotted at {z_disp}, {fmt_hhmm(r['start_ts'])}.")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print DroneGuard session results.")
    parser.add_argument("--db", default="data/demo.db", help="Path to SQLite DB")
    parser.add_argument("--session", "--session-id", dest="session", required=True, help="Session ID to display")
    parser.add_argument("--all", action="store_true", help="Show all log lines (default max 40)")
    args = parser.parse_args(argv)

    conn = connect(args.db, read_only=True)
    try:
        print("=== LOGS ===")
        logs = _build_presence_logs(conn, args.session)
        display_logs = logs if args.all else logs[:40]
        if display_logs:
            for line in display_logs:
                print(line)
            if not args.all and len(logs) > 40:
                print(f"... ({len(logs) - 40} more lines; pass --all to view all)")
        else:
            print("No presence logs recorded.")

        print("\n=== ALERTS ===")
        alerts_list = queries.alerts(conn, args.session)
        if alerts_list:
            for al in alerts_list:
                fids = json.loads(al.get("frame_ids_json") or "[]")
                rec = al.get("recommendation") or ""
                print(f"[{al['severity'].upper()}] {al['message']} | Evidence: {fids}")
                if rec:
                    print(f"  Recommendation: {rec}")
        else:
            print("No alerts raised.")

        print("\n=== INDEXED FRAMES ===")
        truck_events = queries.events_for_object(conn, args.session, label="truck")
        print(f"1) Truck events ({len(truck_events)}):")
        for ev in truck_events[:10]:
            print(f"   {ev['event_id']} {ev['start_ts']}->{ev['end_ts']} {ev['zone']} ({ev['summary']})")

        all_frames = queries.frames_between(
            conn, args.session, "2000-01-01T00:00:00", "2100-01-01T00:00:00"
        )
        if all_frames:
            t_start = all_frames[0]["ts"]
            t_end = all_frames[min(len(all_frames) - 1, max(1, len(all_frames) // 2))]["ts"]
            win_frames = queries.frames_between(conn, args.session, t_start, t_end)
            print(f"2) Frames between {t_start} and {t_end} ({len(win_frames)}):")
            for fr in win_frames[:10]:
                print(f"   {fr['frame_id']} {fr['ts']}: {fr['description']}")
        else:
            print("2) Frames between two times: (none)")

        person_frames = queries.frames_with_object(conn, args.session, label="person")
        print(f"3) Person sightings ({len(person_frames)}):")
        for fr in person_frames[:10]:
            print(f"   {fr['frame_id']} {fr['ts']}: {fr['description']}")

        print("\n=== SUMMARY ===")
        print(summary.video_summary(conn, args.session))

        print("\n=== Q&A ===")
        questions = [
            "What objects were in the video?",
            "Was there a fire?",
            "How many vehicles were on site?",
            "Any alerts?",
        ]
        for q in questions:
            ans = agent.answer_question(q, conn, args.session)
            print(f"Q: {q}\nA: {ans}\n")
    finally:
        conn.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
