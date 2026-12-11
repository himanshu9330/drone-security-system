"""Evidence tab view: frame slider + large image + objects table + 3 collapsed expanders."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from ui.charts import entity_presence, telemetry_frame
from ui.compat import container, fragment_if_available, safe_line_chart, stretch
from ui.data import SessionContext
from ui.native import alert_card, empty_state, fmt_clock, label_icon, log_line, md_safe, section


def _friendly_warning(raw: str) -> str:
    low = raw.strip().lower()
    if low == "unconfirmed_hazard":
        return "Possible fire or smoke in one frame only, not confirmed"
    if low == "hazard_downgraded_fog":
        return "Fog or glare ignored"
    if low == "vlm_unavailable":
        return "Vision model was unavailable for this frame"
    if low.startswith("unknown zone"):
        return "Location could not be matched to a known zone"
    return md_safe(raw)


def _step_frame(delta: int, max_idx: int, slider_key: str, frame_ids: list[str]) -> None:
    cur = int(st.session_state.get("frame_idx", 0))
    nxt = max(0, min(max_idx, cur + delta))
    st.session_state["frame_idx"] = nxt
    st.session_state[slider_key] = frame_ids[nxt]


def _sync_from_slider(slider_key: str, frame_ids: list[str]) -> None:
    val = st.session_state.get(slider_key)
    if val in frame_ids:
        st.session_state["frame_idx"] = frame_ids.index(val)


@fragment_if_available
def _render_evidence_fragment(ctx: SessionContext) -> None:
    if ctx.frames.empty:
        empty_state("🎞️", "No frames in this session", "Select another session in the sidebar.")
        return

    frame_rows = ctx.frames.to_dict(orient="records")
    frame_ids = [str(r["frame_id"]) for r in frame_rows]
    ts_map = {str(r["frame_id"]): fmt_clock(str(r.get("ts") or "")) for r in frame_rows}
    max_idx = len(frame_ids) - 1

    if st.session_state.get("frame_session") != ctx.session_id:
        st.session_state["frame_session"] = ctx.session_id
        st.session_state["frame_idx"] = 0

    idx = max(0, min(max_idx, int(st.session_state.get("frame_idx", 0))))
    st.session_state["frame_idx"] = idx
    slider_key = f"frame_slider_{ctx.session_id}"
    st.session_state[slider_key] = frame_ids[idx]

    chosen_fid = st.select_slider(
        "Frame",
        options=frame_ids,
        key=slider_key,
        format_func=lambda fid: f"{fid} · {ts_map.get(fid, '--:--:--')}",
        on_change=_sync_from_slider,
        args=(slider_key, frame_ids),
        help="Scrub through frames in time order.",
    )
    c_prev, c_next = st.columns(2)
    with c_prev:
        st.button(
            "Previous frame",
            icon="⬅️",
            key=f"frame_prev_{ctx.session_id}",
            disabled=(idx <= 0),
            on_click=_step_frame,
            args=(-1, max_idx, slider_key, frame_ids),
        )
    with c_next:
        st.button(
            "Next frame",
            icon="➡️",
            type="primary",
            key=f"frame_next_{ctx.session_id}",
            disabled=(idx >= max_idx),
            on_click=_step_frame,
            args=(1, max_idx, slider_key, frame_ids),
        )

    idx = frame_ids.index(chosen_fid)
    st.session_state["frame_idx"] = idx
    sel = frame_rows[idx]

    frame_alerts: list[dict[str, Any]] = []
    if not ctx.alerts.empty:
        for _, arow in ctx.alerts.iterrows():
            if chosen_fid in list(arow.get("frame_ids") or []):
                frame_alerts.append(dict(arow))

    col_left, col_right = st.columns([3, 2])
    with col_left:
        img_path = ctx.images.get(chosen_fid)
        if img_path:
            st.image(img_path, caption=f"{chosen_fid} · {ts_map[chosen_fid]}", **stretch())
        else:
            with container():
                st.code(str(sel.get("description") or "No description recorded."), language=None)
            st.caption("Image not available for this frame.")

    with col_right:
        with container():
            section("Scene")
            st.markdown(md_safe(sel.get("description") or "No scene description."))

            section("Objects")
            if ctx.detections.empty:
                st.caption("No objects detected in this frame.")
            else:
                f_dets = ctx.detections[ctx.detections["frame_id"] == chosen_fid]
                if f_dets.empty:
                    st.caption("No objects detected in this frame.")
                else:
                    obj_df = pd.DataFrame(
                        {
                            "Object": [f"{label_icon(str(l))} {l}" for l in f_dets["label"]],
                            "Details": [
                                str(r.get("description") or r.get("make_model") or r.get("color") or "")
                                for _, r in f_dets.iterrows()
                            ],
                            "Activity": [str(r.get("activity") or "") for _, r in f_dets.iterrows()],
                            "Zone": [str(r.get("zone") or "unknown") for _, r in f_dets.iterrows()],
                            "Near vehicle": [bool(r.get("adjacent_to_vehicle")) for _, r in f_dets.iterrows()],
                            "Confidence": [round(float(r.get("confidence") or 0.0) * 100.0, 1) for _, r in f_dets.iterrows()],
                        }
                    )
                    st.dataframe(
                        obj_df,
                        hide_index=True,
                        **stretch(),
                        column_config={
                            "Object": st.column_config.TextColumn("Object", width="small"),
                            "Details": st.column_config.TextColumn("Details", width="medium"),
                            "Activity": st.column_config.TextColumn("Activity", width="small"),
                            "Zone": st.column_config.TextColumn("Zone", width="small"),
                            "Near vehicle": st.column_config.CheckboxColumn("Near vehicle", disabled=True, width="small"),
                            "Confidence": st.column_config.ProgressColumn(
                                "Confidence", min_value=0.0, max_value=100.0, format="%.0f%%", width="small"
                            ),
                        },
                    )

            section("Warnings")
            try:
                raw_warns = json.loads(sel.get("warnings") or "[]")
            except Exception:
                raw_warns = []
            if not raw_warns:
                st.caption("No warnings on this frame.")
            else:
                for w in raw_warns:
                    st.warning(_friendly_warning(str(w)))

        if frame_alerts:
            ack_map: dict[str, bool] = st.session_state.setdefault("ack_alerts", {})
            for a in frame_alerts:
                aid = str(a["alert_id"])
                skey = f"{ctx.session_id}:{aid}"
                prev = bool(ack_map.get(skey, False))
                new_val = alert_card(
                    a, key=f"ev_ack_{ctx.session_id}_{chosen_fid}_{aid}", images=ctx.images, acknowledged=prev
                )
                if new_val != prev:
                    ack_map[skey] = new_val
                    if new_val:
                        st.toast("Alert acknowledged")

    with st.expander("Activity log", expanded=False):
        if ctx.detections.empty:
            st.caption("No activity logged.")
        else:
            for _, d in ctx.detections.iterrows():
                desc = d.get("description") or d.get("make_model") or d.get("color") or d.get("label")
                zone = d.get("zone") or "unknown"
                act = d.get("activity") or "spotted"
                log_line(fmt_clock(str(d.get("ts") or "")), str(d.get("label") or "other"), f"{desc} ({act}) at {zone}")

    with st.expander("Drone telemetry (simulated)", expanded=False):
        if ctx.frames.empty or "altitude_m" not in ctx.frames.columns:
            st.caption("No telemetry available.")
        else:
            alt_range = (float(ctx.rules_cfg.altitude.min_m), float(ctx.rules_cfg.altitude.max_m))
            bat_low = float(ctx.rules_cfg.battery_low_pct)
            alt_df, bat_df = telemetry_frame(ctx.frames, altitude_range=alt_range, battery_threshold=bat_low)
            t1, t2 = st.columns(2)
            with t1:
                safe_line_chart(alt_df, height=160, color=["#3B82F6", "#8B93A7", "#8B93A7"][: len(alt_df.columns)])
            with t2:
                safe_line_chart(bat_df, height=160, color=["#3B82F6", "#FF4D5E"][: len(bat_df.columns)])

    with st.expander("Time in view", expanded=False):
        pres = entity_presence(ctx.presences)
        if pres.empty:
            st.caption("No object time-in-view records.")
        else:
            display_df = pres.rename(
                columns={"entity": "Object", "label": "Type", "seconds in view": "Time in view (s)"}
            )
            max_sec = float(max(1, int(display_df["Time in view (s)"].max())))
            st.dataframe(
                display_df,
                hide_index=True,
                **stretch(),
                column_config={
                    "Time in view (s)": st.column_config.ProgressColumn(
                        "Time in view (s)", min_value=0, max_value=max_sec, format="%.0f s"
                    )
                },
            )


def render(ctx: SessionContext) -> None:
    """Render the Evidence tab."""
    _render_evidence_fragment(ctx)
