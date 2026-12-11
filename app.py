"""DroneGuard Streamlit Dashboard (3-tab simplified console)."""

from __future__ import annotations

import streamlit as st

from ui.data import build_session_context
from ui.sidebar import render_sidebar
from ui.views import ask, frames, overview


def main() -> None:
    st.set_page_config(
        page_title="DroneGuard",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    session_id, source_type, severity_filter, ai_enabled, model_name = render_sidebar()
    ctx = build_session_context(
        session_id=session_id,
        source_type=source_type,
        severity_filter=severity_filter,
        ai_enabled=ai_enabled,
        model_name=model_name,
    )

    st.title("DroneGuard")
    st.caption(f"{ctx.session_label} · simulated telemetry and clock")

    tab_summary, tab_evidence, tab_ask = st.tabs(["Summary", "Evidence", "Ask"])
    with tab_summary:
        overview.render(ctx)
    with tab_evidence:
        frames.render(ctx)
    with tab_ask:
        ask.render(ctx)


if __name__ == "__main__":
    main()
