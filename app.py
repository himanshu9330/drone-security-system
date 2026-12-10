"""DroneGuard Streamlit Dashboard."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from droneguard import agent, queries, summary
from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema, transaction
from droneguard.logfmt import group_alerts_for_display
from droneguard.pipeline import process_observations
from droneguard.rules import zone_display_name
from droneguard.schema import ObservedObject
from droneguard.text_parser import parse_scenario
from droneguard.timeutil import fmt_hhmm


DEMO_DB_PATH = Path(__file__).resolve().parent / "data" / "demo.db"

SEVERITY_COLORS = {
    "critical": "#ef4444",
    "high": "#f97316",
    "medium": "#eab308",
    "low": "#3b82f6",
}

SAMPLE_CUSTOM_SCENARIO = json.dumps(
    {
        "scenario_id": "custom_demo",
        "date": "2026-12-10",
        "frames": [
            {
                "frame_id": "C001",
                "time": "23:10:00",
                "text": "Frame 1: person in black hoodie at main gate",
                "telemetry": {
                    "lat": 20.2961,
                    "lon": 85.8245,
                    "altitude_m": 25.0,
                    "battery_pct": 85,
                    "location": "main_gate",
                    "status": "monitoring",
                    "heading_deg": 90,
                },
            },
            {
                "frame_id": "C002",
                "time": "23:11:00",
                "text": "Frame 2: person in black hoodie at main gate",
                "telemetry": {
                    "lat": 20.2961,
                    "lon": 85.8245,
                    "altitude_m": 25.0,
                    "battery_pct": 18,
                    "location": "main_gate",
                    "status": "monitoring",
                    "heading_deg": 90,
                },
            },
        ],
    },
    indent=2,
)


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        .dg-card {
            background: rgba(30, 41, 59, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .dg-badge {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            color: #ffffff;
            margin-right: 0.45rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _sync_openrouter_secrets() -> bool:
    """Read OPENROUTER_API_KEY from st.secrets or env; return True if AI mode is enabled."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        try:
            key = str(st.secrets.get("OPENROUTER_API_KEY", "")).strip()
            if key:
                os.environ["OPENROUTER_API_KEY"] = key
            model = str(st.secrets.get("OPENROUTER_MODEL", "")).strip()
            if model and not os.environ.get("OPENROUTER_MODEL"):
                os.environ["OPENROUTER_MODEL"] = model
        except Exception:
            pass
    return bool(os.environ.get("OPENROUTER_API_KEY", "").strip())


def _check_demo_db_ready(db_path: Path) -> tuple[bool, str]:
    """Startup self-check verifying demo.db exists and has indexed frame data."""
    if not db_path.exists():
        return False, f"Demo database not found at {db_path.name}. Run `python scripts/build_demo_db.py`."
    try:
        conn = _get_demo_conn(str(db_path))
        row = conn.execute("SELECT COUNT(*) AS cnt FROM frames").fetchone()
        cnt = int(row["cnt"]) if row is not None else 0
        if cnt == 0:
            return False, "Demo database exists but contains no frames. Run `python scripts/build_demo_db.py`."
        return True, ""
    except Exception as exc:
        return False, f"Demo database check failed: {exc}"


@st.cache_resource
def _get_demo_conn(db_path_str: str) -> sqlite3.Connection:
    resolved = Path(db_path_str).resolve().as_posix()
    conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _list_sessions(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT session_id FROM sessions ORDER BY created_at DESC, session_id ASC"
    ).fetchall()
    return [str(r["session_id"]) for r in rows]


def _load_frames(conn: sqlite3.Connection, session_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM frames WHERE session_id = ? ORDER BY ts_epoch ASC, frame_id ASC",
        (session_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def _load_detections_for_session(
    conn: sqlite3.Connection, session_id: str
) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT d.*, f.ts
        FROM detections d
        JOIN frames f ON d.session_id = f.session_id AND d.frame_id = f.frame_id
        WHERE d.session_id = ?
        ORDER BY f.ts_epoch ASC, d.id ASC
        """,
        (session_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def _load_events(conn: sqlite3.Connection, session_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM events WHERE session_id = ? ORDER BY start_ts ASC, event_id ASC",
        (session_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def _run_custom_scenario_to_temp_db(raw_json_text: str) -> tuple[str, str, list[str]]:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as tmp_json:
        tmp_json.write(raw_json_text)
        tmp_json_path = Path(tmp_json.name)

    try:
        zones_cfg = load_zones_config()
        rules_cfg = load_rules_config()
        observations = parse_scenario(tmp_json_path, zones_cfg)
    finally:
        tmp_json_path.unlink(missing_ok=True)

    session_id = observations[0].session_id if observations else "custom"
    tmp_db_file = Path(tempfile.gettempdir()) / f"droneguard_{session_id}.db"
    if tmp_db_file.exists():
        tmp_db_file.unlink()
    conn = connect(tmp_db_file)
    try:
        init_schema(conn)
        result = process_observations(conn, session_id, observations, rules_cfg, zones_cfg)
    finally:
        conn.close()

    return str(tmp_db_file), session_id, result.warnings


def _validate_custom_scenario(raw_json_text: str) -> tuple[int, list[str]]:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as tmp_json:
        tmp_json.write(raw_json_text)
        tmp_json_path = Path(tmp_json.name)

    try:
        zones_cfg = load_zones_config()
        observations = parse_scenario(tmp_json_path, zones_cfg)
    finally:
        tmp_json_path.unlink(missing_ok=True)

    warnings: list[str] = []
    for obs in observations:
        warnings.extend(obs.warnings)
    return len(observations), warnings


def _render_overview_tab(
    conn: sqlite3.Connection,
    session_id: str,
) -> None:
    stats = queries.session_stats(conn, session_id)
    events = _load_events(conn, session_id)
    alerts_list = queries.alerts(conn, session_id)
    frames = _load_frames(conn, session_id)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frames", stats["frame_count"])
    c2.metric("Detections", stats["detection_count"])
    c3.metric("Events", stats["event_count"])
    c4.metric("Alerts", stats["total_alerts"])

    ac = stats["alert_counts"]
    st.caption(
        f"Severity breakdown — Critical: {ac.get('critical', 0)} | "
        f"High: {ac.get('high', 0)} | Medium: {ac.get('medium', 0)} | Low: {ac.get('low', 0)}"
    )
    hazard_alerts = [a for a in alerts_list if a["rule_id"] == "fire_smoke_hazard"]
    if hazard_alerts:
        st.error(
            f"ACTIVE INCIDENT: {hazard_alerts[0]['message']} "
            f"Recommendation: {hazard_alerts[0].get('recommendation') or 'Notify emergency services.'}"
        )
    st.info(summary.video_summary(conn, session_id))

    st.subheader("Presence Timeline")
    if events:
        ev_df = pd.DataFrame(events)
        ev_df["start_dt"] = pd.to_datetime(ev_df["start_ts"])
        # Ensure zero-dwell point events are still visible as short bars
        ev_df["end_dt"] = pd.to_datetime(ev_df["end_ts"])
        mask_zero = ev_df["end_dt"] <= ev_df["start_dt"]
        ev_df.loc[mask_zero, "end_dt"] = ev_df.loc[mask_zero, "start_dt"] + pd.Timedelta(seconds=10)

        timeline_chart = (
            alt.Chart(ev_df)
            .mark_bar(cornerRadius=4)
            .encode(
                x=alt.X("start_dt:T", title="Time"),
                x2="end_dt:T",
                y=alt.Y("zone:N", title="Zone"),
                color=alt.Color("label:N", title="Object"),
                tooltip=["label", "zone", "start_ts", "end_ts", "dwell_s"],
            )
            .properties(height=240)
        )
        st.altair_chart(timeline_chart, use_container_width=True)
    else:
        st.info("No presence events recorded in this session.")

    st.subheader("Drone Telemetry (Battery & Altitude)")
    tel_rows = [
        {
            "ts": f["ts"],
            "battery_pct": f["battery_pct"],
            "altitude_m": f["altitude_m"],
        }
        for f in frames
        if f["battery_pct"] is not None or f["altitude_m"] is not None
    ]
    if tel_rows:
        tel_df = pd.DataFrame(tel_rows)
        tel_df["dt"] = pd.to_datetime(tel_df["ts"])
        melted = tel_df.melt(
            id_vars=["dt"],
            value_vars=["battery_pct", "altitude_m"],
            var_name="metric",
            value_name="value",
        )
        tel_chart = (
            alt.Chart(melted)
            .mark_line(point=True)
            .encode(
                x=alt.X("dt:T", title="Time"),
                y=alt.Y("value:Q", title="Value (% / m)"),
                color=alt.Color("metric:N", title="Metric"),
                tooltip=["dt:T", "metric:N", "value:Q"],
            )
            .properties(height=220)
        )
        st.altair_chart(tel_chart, use_container_width=True)
    else:
        st.info("No telemetry data available in this session.")


def _render_logs_tab(conn: sqlite3.Connection, session_id: str) -> None:
    detections = _load_detections_for_session(conn, session_id)
    if not detections:
        st.info("No observation logs in this session.")
        return

    zones_cfg = load_zones_config()
    labels = sorted({d["label"] for d in detections})
    zones = sorted({d["zone"] for d in detections})

    f1, f2 = st.columns(2)
    selected_labels = f1.multiselect("Filter by object label", labels, default=labels)
    selected_zones = f2.multiselect("Filter by zone", zones, default=zones)

    times = sorted({d["ts"] for d in detections})
    start_t, end_t = st.select_slider(
        "Time range",
        options=times,
        value=(times[0], times[-1]),
        key="logs_time_slider",
    ) if len(times) > 1 else (times[0], times[0])

    rows: list[dict[str, str]] = []
    for d in detections:
        if d["label"] not in selected_labels or d["zone"] not in selected_zones:
            continue
        if not (start_t <= d["ts"] <= end_t):
            continue
        obj = ObservedObject(
            label=d["label"],
            subtype=d["subtype"],
            color=d["color"],
            make_model=d["make_model"],
            zone=d["zone"],
        )
        z_disp = zone_display_name(d["zone"], zones_cfg)
        line = f"{obj.display_name()} spotted at {z_disp}, {fmt_hhmm(d['ts'])}."
        rows.append(
            {
                "Time": d["ts"],
                "Frame": d["frame_id"],
                "Zone": d["zone"],
                "Object": d["label"],
                "Log": line,
            }
        )

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No logs match the selected filters.")


def _render_alerts_tab(
    conn: sqlite3.Connection,
    session_id: str,
    is_read_only: bool,
) -> None:
    alerts_list = group_alerts_for_display(queries.alerts(conn, session_id))
    if not alerts_list:
        st.info("No alerts in this range.")
        return

    for alert in alerts_list:
        sev = str(alert["severity"]).lower()
        color = SEVERITY_COLORS.get(sev, "#64748b")
        frame_ids = json.loads(alert.get("frame_ids_json") or "[]")
        st.markdown(
            f"""
            <div class="dg-card">
                <span class="dg-badge" style="background:{color};">{sev}</span>
                <strong>{alert['rule_id']}</strong> &mdash; {alert['ts']} &mdash; Zone: <code>{alert['zone']}</code>
                <div style="margin-top:0.4rem;">{alert['message']}</div>
                <div style="margin-top:0.25rem; font-size:0.88rem; color:#cbd5e1;">
                    <em>Recommendation:</em> {alert.get('recommendation') or 'Monitor situation.'}
                </div>
                <div style="margin-top:0.3rem; font-size:0.85rem; opacity:0.8;">
                    Status: <strong>{alert['status']}</strong> | Evidence frames: {', '.join(frame_ids) or 'none'}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not is_read_only:
            b1, b2, _ = st.columns([1, 1, 6])
            if b1.button("Acknowledge", key=f"ack_{alert['alert_id']}"):
                with transaction(conn):
                    conn.execute(
                        "UPDATE alerts SET status = 'acknowledged' WHERE alert_id = ? AND session_id = ?",
                        (alert["alert_id"], session_id),
                    )
                st.rerun()
            if b2.button("Resolve", key=f"res_{alert['alert_id']}"):
                with transaction(conn):
                    conn.execute(
                        "UPDATE alerts SET status = 'resolved' WHERE alert_id = ? AND session_id = ?",
                        (alert["alert_id"], session_id),
                    )
                st.rerun()

    if is_read_only:
        st.caption("Demo DB is read-only. Run your own scenario to acknowledge or resolve alerts.")

    all_evidence_frames = sorted(
        {
            fid
            for a in alerts_list
            for fid in json.loads(a.get("frame_ids_json") or "[]")
        }
    )
    if all_evidence_frames:
        chosen_fid = st.selectbox("Inspect evidence frame", all_evidence_frames)
        row = conn.execute(
            "SELECT * FROM frames WHERE session_id = ? AND frame_id = ?",
            (session_id, chosen_fid),
        ).fetchone()
        if row is not None:
            frame = dict(row)
            img_path = frame.get("image_path")
            if img_path and Path(img_path).exists():
                st.image(img_path, caption=f"{chosen_fid} ({frame['ts']})")
            else:
                st.write(f"**Description:** {frame['description'] or 'N/A'}")
                st.json(
                    {
                        "timestamp": frame["ts"],
                        "altitude_m": frame["altitude_m"],
                        "battery_pct": frame["battery_pct"],
                        "location": frame["location"],
                        "status": frame["status"],
                    }
                )


def _render_explorer_tab(conn: sqlite3.Connection, session_id: str) -> None:
    frames = _load_frames(conn, session_id)
    if not frames:
        st.info("No frames in this session.")
        return

    detections = _load_detections_for_session(conn, session_id)
    all_labels = ["All"] + sorted({d["label"] for d in detections})
    all_colors = ["All"] + sorted({d["color"] for d in detections if d["color"]})
    all_zones = ["All"] + sorted({d["zone"] for d in detections})

    c1, c2, c3, c4 = st.columns(4)
    label_f = c1.selectbox("Object", all_labels)
    color_f = c2.selectbox("Color", all_colors)
    zone_f = c3.selectbox("Zone", all_zones)
    fts_q = c4.text_input("Free-text search (FTS5)", value="")

    times = [f["ts"] for f in frames]
    t_start, t_end = (
        st.select_slider("Time window", options=times, value=(times[0], times[-1]), key="exp_slider")
        if len(times) > 1
        else (times[0], times[0])
    )

    candidate_ids = {f["frame_id"] for f in frames if t_start <= f["ts"] <= t_end}

    if any(x != "All" for x in (label_f, color_f, zone_f)):
        matched = queries.frames_with_object(
            conn,
            session_id,
            label=None if label_f == "All" else label_f,
            color=None if color_f == "All" else color_f,
            zone=None if zone_f == "All" else zone_f,
        )
        candidate_ids &= {m["frame_id"] for m in matched}

    if fts_q.strip():
        fts_hits = queries.search_text(conn, session_id, fts_q.strip())
        candidate_ids &= {h["frame_id"] for h in fts_hits}

    filtered_frames = [f for f in frames if f["frame_id"] in candidate_ids]
    st.caption(f"Results: {len(filtered_frames)} frame(s)")

    if not filtered_frames:
        st.info("No frames match the current filters.")
        return

    df = pd.DataFrame(
        [
            {
                "frame_id": f["frame_id"],
                "timestamp": f["ts"],
                "description": f["description"],
                "location": f["location"],
                "altitude_m": f["altitude_m"],
                "battery_pct": f["battery_pct"],
            }
            for f in filtered_frames
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    selected_fid = st.selectbox(
        "Frame details", [f["frame_id"] for f in filtered_frames], key="exp_detail_fid"
    )
    sel_frame = next(f for f in filtered_frames if f["frame_id"] == selected_fid)
    st.markdown(f"**Description:** {sel_frame['description'] or 'N/A'}")
    frame_warnings = json.loads(sel_frame.get("warnings") or "[]")
    for fw in frame_warnings:
        st.warning(fw)

    frame_dets = [d for d in detections if d["frame_id"] == selected_fid]
    st.markdown("**Detections:**")
    if frame_dets:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "label": d["label"],
                        "color": d["color"],
                        "make_model": d["make_model"],
                        "zone": d["zone"],
                        "confidence": d["confidence"],
                    }
                    for d in frame_dets
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.write("No objects detected in this frame.")

    st.markdown("**Telemetry:**")
    st.json(
        {
            "lat": sel_frame["lat"],
            "lon": sel_frame["lon"],
            "altitude_m": sel_frame["altitude_m"],
            "battery_pct": sel_frame["battery_pct"],
            "location": sel_frame["location"],
            "status": sel_frame["status"],
        }
    )

    events = _load_events(conn, session_id)
    matching_events = [
        ev for ev in events if selected_fid in json.loads(ev.get("frame_ids_json") or "[]")
    ]
    st.markdown("**Events containing this frame:**")
    if matching_events:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "event_id": ev["event_id"],
                        "label": ev["label"],
                        "zone": ev["zone"],
                        "start_ts": ev["start_ts"],
                        "end_ts": ev["end_ts"],
                        "dwell_s": ev["dwell_s"],
                    }
                    for ev in matching_events
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.write("No events associated with this frame.")


def _render_assistant_tab(conn: sqlite3.Connection, session_id: str) -> None:
    st.subheader("Security Analyst Assistant")
    examples = [
        "What alerts fired?",
        "When was the truck seen?",
        "Any activity in restricted zones?",
        "Summarize drone battery and altitude.",
    ]
    cols = st.columns(4)
    clicked_q: str | None = None
    for idx, q in enumerate(examples):
        if cols[idx].button(q, key=f"ex_q_{idx}"):
            clicked_q = q

    user_q = st.text_input("Ask a question about this session", value=clicked_q or "")
    if user_q.strip():
        reply = agent.answer_question(user_q.strip(), conn, session_id)
        st.write(reply)


def main() -> None:
    st.set_page_config(page_title="DroneGuard", layout="wide")
    _inject_css()
    ai_enabled = _sync_openrouter_secrets()

    with st.sidebar:
        st.title("DroneGuard")
        ai_badge_color = "#16a34a" if ai_enabled else "#64748b"
        ai_label = "AI mode: on" if ai_enabled else "AI mode: off"
        st.markdown(
            f'<span class="dg-badge" style="background:{ai_badge_color};">{ai_label}</span>',
            unsafe_allow_html=True,
        )
        dataset_mode = st.radio(
            "Dataset",
            ["Demo (main scenario)", "Run my own scenario"],
        )
        st.markdown("**Severity Legend**")
        for sev, col in SEVERITY_COLORS.items():
            st.markdown(
                f'<span class="dg-badge" style="background:{col};">{sev}</span>',
                unsafe_allow_html=True,
            )

    active_conn: sqlite3.Connection | None = None
    active_session_id: str | None = None
    is_read_only = True
    close_after_render = False

    if dataset_mode == "Demo (main scenario)":
        ok, err_msg = _check_demo_db_ready(DEMO_DB_PATH)
        if not ok:
            st.error(err_msg)
            return
        active_conn = _get_demo_conn(str(DEMO_DB_PATH))
        sessions = _list_sessions(active_conn)
        if not sessions:
            st.info("No sessions found in demo.db.")
            return
        with st.sidebar:
            active_session_id = st.selectbox("Session", sessions)
    else:
        is_read_only = False
        st.subheader("Run Your Own Scenario")
        raw_input = st.text_area(
            "Scenario JSON",
            value=st.session_state.get("custom_scenario_text", SAMPLE_CUSTOM_SCENARIO),
            height=220,
            key="custom_scenario_input",
        )
        st.session_state["custom_scenario_text"] = raw_input

        col_val, col_run, _ = st.columns([1, 1, 6])
        if col_val.button("Validate"):
            try:
                count, warns = _validate_custom_scenario(raw_input)
                st.success(f"Valid scenario with {count} frame(s).")
                for w in warns:
                    st.warning(w)
            except Exception as exc:
                st.error(f"Validation failed: {exc}")

        if col_run.button("Run"):
            try:
                db_path, sid, warns = _run_custom_scenario_to_temp_db(raw_input)
                st.session_state["custom_db_path"] = db_path
                st.session_state["custom_session_id"] = sid
                st.success(f"Processed session '{sid}' into temporary database.")
                for w in warns:
                    st.warning(w)
            except Exception as exc:
                st.error(f"Failed to run scenario: {exc}")

        custom_db = st.session_state.get("custom_db_path")
        if not custom_db or not Path(custom_db).exists():
            st.info("Click Run to process your scenario and inspect results below.")
            return

        active_conn = connect(custom_db, read_only=False)
        close_after_render = True
        sessions = _list_sessions(active_conn)
        with st.sidebar:
            default_idx = 0
            saved_sid = st.session_state.get("custom_session_id")
            if saved_sid in sessions:
                default_idx = sessions.index(saved_sid)
            active_session_id = st.selectbox("Session", sessions, index=default_idx)

    assert active_conn is not None and active_session_id is not None
    try:
        tab_overview, tab_logs, tab_alerts, tab_explorer, tab_assistant = st.tabs(
            ["Overview", "Logs", "Alerts", "Frame explorer", "Assistant"]
        )
        with tab_overview:
            _render_overview_tab(active_conn, active_session_id)
        with tab_logs:
            _render_logs_tab(active_conn, active_session_id)
        with tab_alerts:
            _render_alerts_tab(active_conn, active_session_id, is_read_only=is_read_only)
        with tab_explorer:
            _render_explorer_tab(active_conn, active_session_id)
        with tab_assistant:
            _render_assistant_tab(active_conn, active_session_id)
    finally:
        if close_after_render:
            active_conn.close()


if __name__ == "__main__":
    main()
