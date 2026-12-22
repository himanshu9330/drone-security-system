"""Cached read-only SQLite data loaders and SessionContext for DroneGuard UI."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Optional

import pandas as pd
import streamlit as st

from droneguard import agent, chat_store, queries, summary
from droneguard.config import RulesConfig, load_rules_config
from ui.native import empty_state


DEMO_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "demo.db"

SESSION_LABELS = {
    "text_main": "Text scenario: normal day/night",
    "text_emergency": "Text scenario: emergency",
    "video_footage1": "Real video: footage1",
}


@dataclass
class SessionContext:
    """All data and filter state for the active session."""

    session_id: str
    session_label: str
    source_type: str
    summary: str
    stats: dict[str, Any]
    frames: pd.DataFrame
    detections: pd.DataFrame
    presences: pd.DataFrame
    alerts: pd.DataFrame
    images: dict[str, str]
    severity_filter: list[str]
    rules_cfg: RulesConfig
    model_name: str
    ai_enabled: bool


def sync_openrouter_secrets() -> tuple[bool, str]:
    """Read VLM backend / keys from env or st.secrets safely."""
    for env_key in (
        "VLM_BACKEND",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "VLM_PROVIDER",
    ):
        if not os.environ.get(env_key, "").strip():
            try:
                val = str(st.secrets.get(env_key, "")).strip().strip('"').strip("'")
                if val:
                    os.environ[env_key] = val
            except Exception:
                pass
    backend = os.environ.get("VLM_BACKEND", "florence").strip().lower() or "florence"
    if backend == "florence":
        from droneguard.video.vlm import florence_available

        installed, has_cache = florence_available()
        if installed or has_cache:
            return True, "Florence-2-base (local)"
    g_key = os.environ.get("GEMINI_API_KEY", "").strip()
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    g_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
    or_model = os.environ.get("OPENROUTER_MODEL", "").strip()
    if g_key and (os.environ.get("VLM_PROVIDER", "").strip().lower() == "gemini" or not or_key):
        return True, g_model
    return bool(or_key or g_key), (or_model or g_model or "n/a")


@st.cache_resource
def _get_conn_for_path(db_path_str: str) -> sqlite3.Connection:
    resolved = Path(db_path_str).resolve().as_posix()
    conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def active_db_path() -> Path:
    """Return the active SQLite database path (custom upload DB or data/demo.db)."""
    custom = st.session_state.get("custom_db_path")
    if st.session_state.get("data_source") == "Uploaded / Custom" and custom and Path(custom).exists():
        return Path(custom)
    return DEMO_DB_PATH


def get_conn() -> sqlite3.Connection:
    """Return a cached read-only SQLite connection to the active database."""
    target = active_db_path()
    if not target.exists():
        empty_state(
            "🗄️",
            "Demo database not found",
            "Run: python scripts/build_demo_db.py",
        )
        st.stop()
    return _get_conn_for_path(str(target))


def frame_image(path: Any) -> Optional[str]:
    """Return path if the image file exists on disk, else None (never raises)."""
    if not path or not isinstance(path, str):
        return None
    try:
        p = Path(path)
        return str(p) if p.is_file() else None
    except Exception:
        return None


def session_display_label(session_id: str) -> str:
    """Return human-readable label for known sessions, or raw ID."""
    return SESSION_LABELS.get(session_id, session_id)


def _db_cache_key() -> tuple[str, float]:
    p = active_db_path()
    mtime = p.stat().st_mtime if p.exists() else 0.0
    wal = Path(f"{p}-wal")
    if wal.exists():
        st_w = wal.stat()
        mtime += st_w.st_mtime + float(st_w.st_size) * 1e-6
    return str(p), mtime


@st.cache_data
def load_sessions(db_path_str: str = "", db_mtime: float = 0.0) -> list[dict[str, Any]]:
    rows = queries.list_sessions(get_conn())
    preferred = ["text_main", "text_emergency", "video_footage1"]
    by_id = {r["session_id"]: r for r in rows}
    ordered = [by_id[s] for s in preferred if s in by_id]
    ordered.extend(r for r in rows if r["session_id"] not in preferred)
    return ordered


@st.cache_data
def load_stats(session_id: str, db_path_str: str = "", db_mtime: float = 0.0) -> dict[str, Any]:
    return queries.session_stats(get_conn(), session_id)


@st.cache_data
def load_summary(session_id: str, db_path_str: str = "", db_mtime: float = 0.0) -> str:
    return summary.video_summary(get_conn(), session_id)


@st.cache_data
def load_frames_df(session_id: str, db_path_str: str = "", db_mtime: float = 0.0) -> pd.DataFrame:
    rows = queries.frames_between(
        get_conn(), session_id, "2000-01-01T00:00:00", "2037-12-31T23:59:59"
    )
    return pd.DataFrame(rows)


@st.cache_data
def load_detections_df(session_id: str, db_path_str: str = "", db_mtime: float = 0.0) -> pd.DataFrame:
    rows = queries.session_detections(get_conn(), session_id)
    return pd.DataFrame(rows)


@st.cache_data
def load_events_df(session_id: str, db_path_str: str = "", db_mtime: float = 0.0) -> pd.DataFrame:
    rows = queries.session_events(get_conn(), session_id)
    if not rows:
        return pd.DataFrame(columns=["entity", "label", "start", "end", "zone", "dwell_s"])
    df = pd.DataFrame(rows)
    return pd.DataFrame(
        {
            "entity": df["entity_id"].astype(str),
            "label": df["label"].astype(str),
            "start": df["start_ts"].astype(str),
            "end": df["end_ts"].astype(str),
            "zone": df["zone"].astype(str),
            "dwell_s": df["dwell_s"],
        }
    )


@st.cache_data
def load_alerts_df(session_id: str, db_path_str: str = "", db_mtime: float = 0.0) -> pd.DataFrame:
    rows = queries.alerts(get_conn(), session_id)
    if not rows:
        return pd.DataFrame(
            columns=["alert_id", "rule_id", "severity", "message", "ts", "zone", "recommendation", "frame_ids"]
        )
    for r in rows:
        try:
            r["frame_ids"] = json.loads(r.get("frame_ids_json") or "[]")
        except Exception:
            r["frame_ids"] = []
    return pd.DataFrame(rows)


@st.cache_data
def load_rules_cached() -> RulesConfig:
    return load_rules_config()


def search_frames_fts(session_id: str, query_text: str) -> list[str]:
    """Run FTS5 search via queries.search_text and return matching frame IDs."""
    rows = queries.search_text(get_conn(), session_id, query_text)
    return [str(r["frame_id"]) for r in rows]


def ask_agent(question: str, session_id: str, thread_id: Optional[str] = None) -> dict[str, Any]:
    """Ask the LangGraph analyst agent with persistent thread memory in data/chat.db."""
    return agent.answer_in_thread(
        question=question,
        demo_conn=get_conn(),
        session_id=session_id,
        chat_db_path=chat_store.DEFAULT_CHAT_DB_PATH,
        thread_id=thread_id,
    )


def build_session_context(
    session_id: str,
    source_type: str,
    severity_filter: list[str],
    ai_enabled: bool,
    model_name: str,
) -> SessionContext:
    """Assemble cached datasets for the active session."""
    db_str, db_mt = _db_cache_key()
    frames_df = load_frames_df(session_id, db_str, db_mt)
    images: dict[str, str] = {}
    if not frames_df.empty and "image_path" in frames_df.columns:
        for fid, ipath in zip(frames_df["frame_id"], frames_df["image_path"]):
            resolved = frame_image(ipath)
            if resolved:
                images[str(fid)] = resolved

    return SessionContext(
        session_id=session_id,
        session_label=session_display_label(session_id),
        source_type=source_type,
        summary=load_summary(session_id, db_str, db_mt),
        stats=load_stats(session_id, db_str, db_mt),
        frames=frames_df,
        detections=load_detections_df(session_id, db_str, db_mt),
        presences=load_events_df(session_id, db_str, db_mt),
        alerts=load_alerts_df(session_id, db_str, db_mt),
        images=images,
        severity_filter=severity_filter,
        rules_cfg=load_rules_cached(),
        model_name=model_name,
        ai_enabled=ai_enabled,
    )
