"""Sidebar Upload / Ingest expander for video files and text scenario JSONs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

import streamlit as st

from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import process_observations
from droneguard.text_parser import parse_scenario
from droneguard.video.jobs import VideoJob, cancel_job, get_job, start_video_job
from droneguard.video.vlm import clean_env_value, florence_available, load_env_file
from ui.native import fmt_duration, md_safe


SAMPLE_SCENARIO_JSON = json.dumps(
    {
        "scenario_id": "custom_upload",
        "date": "2026-12-10",
        "frames": [
            {
                "frame_id": "C001", "time": "23:10:00", "text": "Frame 1: person in black hoodie at main gate",
                "telemetry": {"lat": 20.2961, "lon": 85.8245, "altitude_m": 25.0, "battery_pct": 85, "location": "main_gate", "status": "monitoring", "heading_deg": 90},
            },
            {
                "frame_id": "C002", "time": "23:11:05", "text": "Frame 2: person in black hoodie at back yard",
                "telemetry": {"lat": 20.2961, "lon": 85.8245, "altitude_m": 25.0, "battery_pct": 18, "location": "back_yard", "status": "monitoring", "heading_deg": 90},
            },
        ],
    },
    indent=2,
)


def _cv2_available() -> bool:
    try:
        import cv2  # noqa: F401

        return True
    except ImportError:
        return False


def run_text_scenario(raw_json_text: str) -> tuple[str, str, list[str]]:
    """Parse scenario JSON and ingest into a temporary SQLite DB."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        tmp.write(raw_json_text)
        tmp_json = Path(tmp.name)
    try:
        zones_cfg = load_zones_config()
        rules_cfg = load_rules_config()
        observations = parse_scenario(tmp_json, zones_cfg)
    finally:
        tmp_json.unlink(missing_ok=True)

    session_id = observations[0].session_id if observations else "custom_text"
    tmp_db = Path(tempfile.gettempdir()) / f"droneguard_upload_{session_id}.db"
    if tmp_db.exists():
        tmp_db.unlink()

    conn = connect(tmp_db)
    try:
        init_schema(conn)
        result = process_observations(conn, session_id, observations, rules_cfg, zones_cfg)
    finally:
        conn.close()
    return str(tmp_db), session_id, list(result.warnings)


def _render_job_status(job: VideoJob) -> None:
    elapsed_s = max(0.0, time.monotonic() - job.started_at)
    total = max(1, job.total_frames)
    frac = min(1.0, job.frames_done / total) if job.total_frames > 0 else 0.0

    st.caption(f"{md_safe(job.stage)} · {fmt_duration(elapsed_s)}")
    st.progress(frac, text=f"{job.frames_done} / {job.total_frames or '?'} frames")

    if job.status in {"queued", "running"}:
        if job.frames_done > 0 and Path(job.db_path).exists():
            st.session_state["custom_db_path"] = job.db_path
            st.session_state["custom_session_id"] = job.session_id
            st.session_state["data_source"] = "Uploaded / Custom"
            st.session_state["sidebar_session"] = job.session_id
        if st.button("Cancel", icon="🛑", key=f"cancel_{job.job_id}"):
            cancel_job(job.job_id)
            st.toast("Cancellation requested")
    elif job.status == "error":
        err_line = str(job.error_message or "Video processing failed.").splitlines()[0]
        st.error(md_safe(err_line))
        if st.button("Try again", icon="🔁", key=f"retry_{job.job_id}"):
            st.session_state.pop("active_job_id", None)
            st.rerun()
    elif job.status == "cancelled":
        st.warning(f"Cancelled after {job.frames_done}/{job.total_frames} frames.")
    elif job.status == "done":
        switched: set[str] = st.session_state.setdefault("switched_jobs", set())
        if job.job_id not in switched:
            switched.add(job.job_id)
            st.session_state["custom_db_path"] = job.db_path
            st.session_state["custom_session_id"] = job.session_id
            st.session_state["data_source"] = "Uploaded / Custom"
            st.session_state["sidebar_session"] = job.session_id
            st.toast("Analysis complete")
            st.rerun()
        st.success(f"Ready: {job.session_id} ({job.frames_done} frames)")


@st.fragment(run_every=2)
def _render_polling_job_status(job_id: str) -> None:
    job = get_job(job_id)
    if job is not None:
        _render_job_status(job)


def render_upload_expander() -> None:
    """Render compact video + JSON upload controls inside a sidebar expander."""
    job_id = st.session_state.get("active_job_id")
    active_job = get_job(str(job_id)) if job_id else None
    is_running = active_job is not None and active_job.status in {"queued", "running"}

    with st.expander("Upload video or JSON", expanded=is_running):
        if active_job is not None:
            if is_running:
                _render_polling_job_status(str(job_id))
            else:
                _render_job_status(active_job)

        load_env_file(".env")
        has_cv2 = _cv2_available()
        backend = clean_env_value(os.environ.get("VLM_BACKEND", "florence")).lower() or "florence"
        florence_installed, florence_cached = florence_available()
        has_florence = florence_installed or florence_cached
        if backend == "florence" and not florence_installed:
            st.caption("Live video upload requires local Florence-2 (torch + transformers). Streamlit Cloud serves the prebuilt demo DB.")
        has_key = (
            has_florence
            if backend == "florence"
            else bool(
                clean_env_value(os.environ.get("OPENROUTER_API_KEY", ""))
                or clean_env_value(os.environ.get("GEMINI_API_KEY", ""))
            )
        )
        uploaded_vid = st.file_uploader(
            "Video (mp4, mov, avi · max 60 s / 50 MB)",
            type=["mp4", "mov", "avi"],
            key="ingest_video_file",
            help="Samples 1 frame every 2 s (max 20 frames).",
        )
        chosen_mode = st.radio(
            "Mode",
            options=["Quick", "Detailed"],
            index=1 if has_key else 0,
            horizontal=True,
            key="ingest_vid_mode",
            help="Quick: local motion heuristic. Detailed: local Florence-2 (or configured VLM).",
        )
        vid_sid = st.text_input("Session name (optional)", value="", placeholder="Auto from video filename", key="ingest_vid_sid")
        if st.button(
            "Analyze video",
            icon="🎬",
            type="primary",
            disabled=(uploaded_vid is None or not has_cv2),
            key="ingest_run_video_btn",
        ):
            assert uploaded_vid is not None
            job_mode = "basic" if chosen_mode == "Quick" else "vlm"
            raw_bytes = uploaded_vid.getvalue()
            clean_sid = vid_sid.strip()
            if not clean_sid or clean_sid == "uploaded_video":
                stem = re.sub(r"[^a-zA-Z0-9_]+", "_", Path(uploaded_vid.name).stem).strip("_")[:20] or "video"
                short_h = hashlib.sha256(raw_bytes).hexdigest()[:6]
                clean_sid = f"{stem}_{short_h}"
            try:
                job = start_video_job(
                    raw_bytes,
                    uploaded_vid.name,
                    clean_sid,
                    fps=0.5,
                    max_frames=20,
                    mode=job_mode,
                )
                st.session_state["active_job_id"] = job.job_id
                if job.from_file_cache:
                    st.toast("Analysis complete")
                st.rerun()
            except Exception as exc:
                st.error(md_safe(str(exc).splitlines()[0]))

        st.divider()
        uploaded_json = st.file_uploader("Scenario JSON", type=["json"], key="ingest_json_file")
        default_txt = st.session_state.get("ingest_json_text", SAMPLE_SCENARIO_JSON)
        if uploaded_json is not None:
            default_txt = uploaded_json.getvalue().decode("utf-8", errors="replace")
        raw_json = st.text_area("Or paste JSON", value=default_txt, height=120, key="ingest_json_area")
        st.session_state["ingest_json_text"] = raw_json

        if st.button("Run JSON", icon="▶️", key="ingest_run_json_btn"):
            try:
                db_path, sid, _ = run_text_scenario(raw_json)
                st.session_state["custom_db_path"] = db_path
                st.session_state["custom_session_id"] = sid
                st.session_state["data_source"] = "Uploaded / Custom"
                st.session_state["sidebar_session"] = sid
                st.toast("Analysis complete")
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid JSON: {md_safe(exc)}")
