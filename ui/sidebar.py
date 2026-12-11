"""Sidebar navigation, session selector, severity filter, upload, and About expander."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ui.compat import choice_filter
from ui.data import _db_cache_key, load_sessions, session_display_label, sync_openrouter_secrets
from ui.ingest import render_upload_expander
from ui.native import empty_state
from ui.sidebar_chats import render_chats_sidebar


SEVERITY_OPTIONS = ["critical", "high", "medium", "low"]


def render_sidebar() -> tuple[str, str, list[str], bool, str]:
    """Render sidebar controls and return (session_id, source_type, severity_filter, ai_enabled, model_name)."""
    ai_enabled, model_name = sync_openrouter_secrets()

    with st.sidebar:
        st.subheader("🛰️ DroneGuard")
        st.caption("Drone security analyst")
        st.divider()

        custom_db = st.session_state.get("custom_db_path")
        if custom_db and Path(custom_db).exists():
            st.radio(
                "Source",
                options=["Demo database", "Uploaded / Custom"],
                key="data_source",
                horizontal=True,
                help="Switch between demo database and uploaded runs.",
            )

    db_str, db_mt = _db_cache_key()
    sessions = load_sessions(db_str, db_mt)
    if not sessions:
        empty_state("📭", "No sessions found", "Run: python scripts/build_demo_db.py")
        st.stop()

    session_ids = [str(s["session_id"]) for s in sessions]
    source_map = {str(s["session_id"]): str(s.get("source_type") or "text") for s in sessions}

    with st.sidebar:
        if "sidebar_session" not in st.session_state or st.session_state["sidebar_session"] not in session_ids:
            st.session_state["sidebar_session"] = session_ids[0]

        selected_id = st.selectbox(
            "Session",
            options=session_ids,
            format_func=session_display_label,
            key="sidebar_session",
            help="Switch between text scenarios and video sessions.",
        )

        sev_filter = choice_filter(
            "Severity filter",
            options=SEVERITY_OPTIONS,
            default=list(SEVERITY_OPTIONS),
            key="sidebar_severity",
            help="Show only these alert levels.",
        )

        render_chats_sidebar(selected_id)
        render_upload_expander()

        st.divider()
        st.caption(f"AI assistant: {'on' if ai_enabled else 'off'}")
        st.caption(f"Vision model: {model_name}")
        st.caption("Telemetry & clock: simulated")

        with st.expander("About", expanded=False):
            st.markdown(
                "**How it works**\n"
                "1. Frames are sampled or parsed.\n"
                "2. Vision model extracts objects & hazards.\n"
                "3. Deterministic rules raise alerts.\n"
                "4. SQLite FTS5 indexes every frame.\n\n"
                "**Simulated**\n"
                "Telemetry, clock, and fixed-camera view.\n\n"
                "**Limits**\n"
                "Vision models can make mistakes; appearance matching is not identity."
            )

    return selected_id, source_map.get(selected_id, "text"), sev_filter, ai_enabled, model_name
