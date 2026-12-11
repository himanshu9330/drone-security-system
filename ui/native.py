"""Pure formatting helpers and native Streamlit UI building blocks."""

from __future__ import annotations

import re
from typing import Any, Optional

import streamlit as st

from ui.compat import container, metric_card


SEVERITY: dict[str, tuple[str, str]] = {
    "critical": ("🔴", "red"),
    "high": ("🟠", "orange"),
    "medium": ("🟡", "orange"),
    "low": ("🔵", "blue"),
    "info": ("⚪", "gray"),
    "needs_review": ("🟣", "violet"),
    "ok": ("🟢", "green"),
}

_SEVERITY_ORDER: dict[str, int] = {
    "critical": 5,
    "high": 4,
    "medium": 3,
    "low": 2,
    "info": 1,
}

_LABEL_ICONS: dict[str, str] = {
    "person": "🧍",
    "car": "🚗",
    "truck": "🚚",
    "bus": "🚌",
    "motorcycle": "🏍️",
    "bicycle": "🚲",
    "animal": "🐕",
    "drone": "🛸",
    "other": "📦",
}

_MD_SPECIAL_RE = re.compile(r"([\\*_`\[\]<>|~$\n])")
_LEADING_MD_RE = re.compile(r"^(\s*)(#{1,6}\s+|[-+]\s+|\d+\.\s+)")


def md_safe(text: Any) -> str:
    """Escape markdown-significant characters and leading block markers so text renders literally."""
    if text is None:
        return ""
    s = str(text)
    lines: list[str] = []
    for raw_line in s.splitlines():
        escaped = _MD_SPECIAL_RE.sub(lambda m: " " if m.group(1) == "\n" else f"\\{m.group(1)}", raw_line)
        escaped = _LEADING_MD_RE.sub(lambda m: f"{m.group(1)}\\{m.group(2)}", escaped)
        lines.append(escaped)
    return " ".join(lines)


def sev_md(sev: str) -> str:
    """Return colored Streamlit markdown severity badge with emoji + uppercase word."""
    norm = str(sev or "").strip().lower()
    emoji, color = SEVERITY.get(norm, SEVERITY["info"])
    label = norm.upper() if norm in SEVERITY else "INFO"
    return f":{color}[**{emoji} {label}**]"


def label_icon(label: str) -> str:
    """Map an object label to a domain emoji icon."""
    return _LABEL_ICONS.get(str(label or "").strip().lower(), _LABEL_ICONS["other"])


def fmt_clock(ts_iso: Optional[str]) -> str:
    """Format an ISO timestamp string as HH:MM:SS (None-safe)."""
    if not ts_iso:
        return "--:--:--"
    s = str(ts_iso).strip()
    if "T" in s:
        time_part = s.split("T", 1)[1]
    elif " " in s:
        time_part = s.split(" ", 1)[1]
    else:
        time_part = s
    core = time_part.split(".", 1)[0]
    return core[:8] if len(core) >= 8 else core


def fmt_duration(seconds: float | int) -> str:
    """Format duration in seconds as '12 s', '3 min 5 s', or '1 h 2 min'."""
    total = max(0, int(round(float(seconds))))
    if total < 60:
        return f"{total} s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes} min {secs} s" if secs else f"{minutes} min"
    hours, rem_mins = divmod(minutes, 60)
    return f"{hours} h {rem_mins} min" if rem_mins else f"{hours} h"


def worst_severity(severities: list[str]) -> str:
    """Return highest severity from critical > high > medium > low > info; empty -> 'info'."""
    if not severities:
        return "info"
    best = "info"
    best_rank = 0
    for s in severities:
        norm = str(s or "").strip().lower()
        rank = _SEVERITY_ORDER.get(norm, 1)
        if rank > best_rank:
            best_rank = rank
            best = norm if norm in _SEVERITY_ORDER else "info"
    return best


def section(title: str, caption: Optional[str] = None) -> None:
    """Render a consistent section header with optional muted caption."""
    st.subheader(title)
    if caption:
        st.caption(caption)


def empty_state(icon: str, title: str, hint: str) -> None:
    """Render a clean bordered empty-state panel."""
    with container():
        st.markdown(f"**{icon} {md_safe(title)}**")
        st.caption(md_safe(hint))


def hero(
    summary: str,
    meta: str,
    worst_sev: str = "info",
    recommended_action: str = "",
) -> None:
    """Render the top AI summary hero card with severity and recommended action."""
    with container():
        st.caption("AI SUMMARY")
        c_sum, c_sev = st.columns([4, 1])
        with c_sum:
            st.markdown(f"### {md_safe(summary)}")
        with c_sev:
            st.markdown(sev_md(worst_sev))
        if recommended_action:
            msg = f"**Recommended action:** {md_safe(recommended_action)}"
            if str(worst_sev).strip().lower() == "critical":
                st.error(msg)
            else:
                st.info(msg)
        st.caption(md_safe(meta))


def kpi_row(items: list[dict[str, Any]]) -> None:
    """Render up to 4 metric cards in equal columns."""
    if not items:
        return
    cols = st.columns(min(4, len(items)))
    for col, item in zip(cols, items[:4]):
        with col:
            metric_card(
                label=str(item.get("label", "")),
                value=item.get("value", 0),
                help=item.get("help"),
                delta=item.get("delta"),
            )


def alert_card(
    alert: dict[str, Any],
    key: str,
    images: dict[str, str],
    acknowledged: bool,
) -> bool:
    """Render an alert inside a bordered container and return the toggle state."""
    frame_ids = list(alert.get("frame_ids") or [])
    if frame_ids:
        frame_span = f"frames {frame_ids[0]}" if len(frame_ids) == 1 else f"frames {frame_ids[0]}-{frame_ids[-1]}"
    else:
        frame_span = "no frames"
    time_str = fmt_clock(alert.get("ts"))
    zone_str = str(alert.get("zone") or "unknown")
    reco = str(alert.get("recommendation") or "Review the evidence frames and monitor the zone.")

    norm_sev = str(alert.get("severity", "info")).strip().lower()
    with container():
        col_msg, col_sev = st.columns([4, 1])
        with col_msg:
            st.markdown(f"**{md_safe(alert.get('message', ''))}**")
        with col_sev:
            st.markdown(sev_md(norm_sev))
        st.caption(md_safe(f"{time_str} · {zone_str} · {frame_span}"))
        reco_msg = f"**Recommended action:** {md_safe(reco)}"
        if norm_sev == "critical":
            st.error(reco_msg)
        else:
            st.info(reco_msg)
        toggled = st.toggle(
            "Acknowledged",
            value=acknowledged,
            key=key,
            help="Session-only acknowledgement; demo DB is read-only.",
        )
        if frame_ids:
            with st.expander("Evidence frames", expanded=False):
                shown = frame_ids[:4]
                cols = st.columns(len(shown))
                for col, fid in zip(cols, shown):
                    with col:
                        img_path = images.get(fid)
                        if img_path:
                            st.image(img_path, caption=fid)
                        else:
                            st.code(f"{fid}: {alert.get('message', '')}", language=None)
    return bool(toggled)


def log_line(time_str: str, label: str, text: str) -> None:
    """Render a compact single activity log line."""
    st.markdown(f"`{md_safe(time_str)}` {label_icon(label)} {md_safe(text)}")
