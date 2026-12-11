"""Pure pandas data-shaping helpers for DroneGuard native Streamlit charts."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from ui.native import fmt_clock


_PRESENCE_COLS = ["entity", "label", "first seen", "last seen", "seconds in view"]
_SEVERITY_ORDER = ["critical", "high", "medium", "low"]


def entity_presence(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Shape presence rows into a sorted summary DataFrame.

    Input columns: entity, label, start, end.
    Output columns: entity, label, first seen (HH:MM:SS), last seen, seconds in view (>=1).
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=_PRESENCE_COLS)

    work = df.copy()
    work["_start_dt"] = pd.to_datetime(work["start"])
    work["_end_dt"] = pd.to_datetime(work["end"])

    grouped = (
        work.groupby(["entity", "label"], as_index=False)
        .agg(
            start_min=("_start_dt", "min"),
            end_max=("_end_dt", "max"),
            start_iso=("start", "min"),
            end_iso=("end", "max"),
        )
        .sort_values("start_min", ascending=True)
    )

    durations = (
        (grouped["end_max"] - grouped["start_min"])
        .dt.total_seconds()
        .fillna(0.0)
        .round()
        .astype(int)
        .clip(lower=1)
    )

    out = pd.DataFrame(
        {
            "entity": grouped["entity"].astype(str).tolist(),
            "label": grouped["label"].astype(str).tolist(),
            "first seen": [fmt_clock(v) for v in grouped["start_iso"].tolist()],
            "last seen": [fmt_clock(v) for v in grouped["end_iso"].tolist()],
            "seconds in view": durations.tolist(),
        }
    )
    return out


def telemetry_frame(
    df: Optional[pd.DataFrame],
    altitude_range: Optional[tuple[float, float]] = None,
    battery_threshold: Optional[float] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (altitude_df, battery_df) indexed by time with optional threshold columns."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["altitude_m"]), pd.DataFrame(columns=["battery_pct"])

    work = df.copy()
    time_col = "dt" if "dt" in work.columns else "ts"
    work["_dt"] = pd.to_datetime(work[time_col])
    work = work.sort_values("_dt").set_index("_dt")
    work.index.name = "time"

    alt_df = pd.DataFrame({"altitude (m)": pd.to_numeric(work["altitude_m"], errors="coerce")}, index=work.index)
    if altitude_range is not None:
        alt_df["min altitude"] = float(altitude_range[0])
        alt_df["max altitude"] = float(altitude_range[1])

    bat_df = pd.DataFrame({"battery (%)": pd.to_numeric(work["battery_pct"], errors="coerce")}, index=work.index)
    if battery_threshold is not None:
        bat_df["battery threshold"] = float(battery_threshold)

    return alt_df, bat_df


def severity_counts(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Return a zero-filled severity count DataFrame ordered critical..low."""
    counts = {sev: 0 for sev in _SEVERITY_ORDER}
    if df is not None and not df.empty and "severity" in df.columns:
        for val in df["severity"].astype(str).str.lower():
            if val in counts:
                counts[val] += 1
    return pd.DataFrame(
        {
            "severity": _SEVERITY_ORDER,
            "count": [counts[s] for s in _SEVERITY_ORDER],
        }
    )
