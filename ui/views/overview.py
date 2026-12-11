"""Summary tab view for DroneGuard (hero, 3 metrics, and top 5 alerts)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from droneguard.timeutil import seconds_between
from ui.data import SessionContext
from ui.native import (
    alert_card,
    empty_state,
    fmt_duration,
    hero,
    kpi_row,
    section,
    worst_severity,
)


_SEV_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


def _session_duration_text(frames: pd.DataFrame) -> str:
    if frames.empty or "ts" not in frames.columns or len(frames) < 2:
        return "0 s"
    secs = seconds_between(str(frames["ts"].iloc[0]), str(frames["ts"].iloc[-1]))
    return fmt_duration(max(0.0, secs))


def _alert_breakdown_help(stats: dict[str, Any]) -> str:
    ac = stats.get("alert_counts") or {}
    parts = [
        f"{int(ac[sev])} {sev}"
        for sev in ("critical", "high", "medium", "low")
        if int(ac.get(sev, 0)) > 0
    ]
    return " · ".join(parts) if parts else "No alerts triggered"


def _top_recommendation(alerts_df: pd.DataFrame) -> tuple[str, str]:
    if alerts_df.empty:
        return "ok", "No action needed. All monitored areas are clear."
    ranked = alerts_df.copy()
    ranked["_rank"] = ranked["severity"].astype(str).str.lower().map(lambda s: _SEV_RANK.get(s, 9))
    ranked = ranked.sort_values(["_rank", "ts"], ascending=[True, False])
    top = ranked.iloc[0]
    sev = worst_severity(alerts_df["severity"].astype(str).tolist())
    reco = str(top.get("recommendation") or "Open Evidence to inspect flagged frames.")
    return sev, reco


def _is_basic_only(ctx: SessionContext) -> bool:
    if ctx.source_type != "video" or ctx.frames.empty:
        return False
    warns = ctx.frames.get("warnings", pd.Series([""] * len(ctx.frames))).astype(str).str.lower().tolist()
    descs = ctx.frames.get("description", pd.Series([""] * len(ctx.frames))).astype(str).str.lower().tolist()
    return all(("vlm_unavailable" in w or "basic:" in d or not d.strip()) for w, d in zip(warns, descs))


def render(ctx: SessionContext) -> None:
    """Render the Summary tab."""
    if _is_basic_only(ctx):
        st.warning("Basic analysis only, vision model did not run.")
    n_frames = int(ctx.stats.get("frame_count", 0))
    meta = f"{n_frames} frames · {_session_duration_text(ctx.frames)} · {ctx.model_name}"
    worst_sev, top_reco = _top_recommendation(ctx.alerts)
    if ctx.summary:
        hero(ctx.summary, meta, worst_sev=worst_sev, recommended_action=top_reco)
    else:
        empty_state("🛰️", "No summary yet", "Upload a video or scenario in the sidebar to begin.")

    if not ctx.presences.empty and "entity" in ctx.presences.columns:
        unique_objects = int(ctx.presences["entity"].nunique())
    elif not ctx.detections.empty and "entity_id" in ctx.detections.columns:
        unique_objects = int(ctx.detections["entity_id"].dropna().nunique())
    else:
        unique_objects = 0
    total_sightings = int(ctx.stats.get("detection_count", 0))

    kpi_row(
        [
            {"label": "Frames", "value": n_frames, "help": "Sampled or parsed frames in this session."},
            {
                "label": "Objects",
                "value": unique_objects,
                "help": f"Unique objects ({total_sightings} total frame sightings).",
            },
            {
                "label": "Alerts",
                "value": int(ctx.stats.get("total_alerts", 0)),
                "help": _alert_breakdown_help(ctx.stats),
            },
        ]
    )

    section("Alerts")
    if ctx.alerts.empty:
        empty_state("✅", "No alerts raised", "All rules remained within safe limits.")
        return

    allowed = {s.lower() for s in ctx.severity_filter}
    filtered = ctx.alerts[ctx.alerts["severity"].astype(str).str.lower().isin(allowed)].copy()
    if filtered.empty:
        empty_state("✅", "No alerts match filters", "Adjust the severity filter in the sidebar.")
        return

    filtered["_rank"] = filtered["severity"].astype(str).str.lower().map(lambda s: _SEV_RANK.get(s, 9))
    filtered = filtered.sort_values(["_rank", "ts"], ascending=[True, False])

    ack_map: dict[str, bool] = st.session_state.setdefault("ack_alerts", {})
    top_rows = filtered.head(5)
    for _, row in top_rows.iterrows():
        aid = str(row["alert_id"])
        skey = f"{ctx.session_id}:{aid}"
        prev = bool(ack_map.get(skey, False))
        new_val = alert_card(
            dict(row),
            key=f"sum_ack_{ctx.session_id}_{aid}",
            images=ctx.images,
            acknowledged=prev,
        )
        if new_val != prev:
            ack_map[skey] = new_val
            if new_val:
                st.toast("Alert acknowledged")

    extra = filtered.iloc[5:]
    if not extra.empty:
        with st.expander(f"Show all ({len(filtered)} alerts)", expanded=False):
            for _, row in extra.iterrows():
                aid = str(row["alert_id"])
                skey = f"{ctx.session_id}:{aid}"
                prev = bool(ack_map.get(skey, False))
                new_val = alert_card(
                    dict(row),
                    key=f"sum_all_ack_{ctx.session_id}_{aid}",
                    images=ctx.images,
                    acknowledged=prev,
                )
                if new_val != prev:
                    ack_map[skey] = new_val
                    if new_val:
                        st.toast("Alert acknowledged")
