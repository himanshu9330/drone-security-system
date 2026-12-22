"""Persistent Gemini free-tier RPM/RPD quota limiter (resets at midnight Pacific) & single in-flight queue."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Optional
from zoneinfo import ZoneInfo

import yaml

from droneguard.config import default_config_dir

PACIFIC_TZ = ZoneInfo("America/Los_Angeles")
DEFAULT_QUOTA_DB_PATH = Path("data/gemini_quota.db")

_IN_FLIGHT_LOCK = threading.Lock()
_RPM_LOCK = threading.Lock()
_RPM_TIMESTAMPS: deque[float] = deque()


@dataclass
class GeminiLimitsConfig:
    model: str = "gemini-3.5-flash-lite"
    rpm_limit: int = 15
    rpd_limit: int = 1000
    batch_size: int = 10
    max_rpm_retries: int = 3


def load_gemini_config(path: Optional[str | Path] = None) -> GeminiLimitsConfig:
    """Load config/gemini.yaml with optional GEMINI_RPM / GEMINI_RPD / GEMINI_MODEL env overrides."""
    cfg_path = Path(path) if path is not None else default_config_dir() / "gemini.yaml"
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    model = os.environ.get("GEMINI_MODEL", "").strip() or str(raw.get("model") or "gemini-3.5-flash-lite")
    rpm = int(os.environ.get("GEMINI_RPM", "") or raw.get("rpm_limit", 15))
    rpd = int(os.environ.get("GEMINI_RPD", "") or raw.get("rpd_limit", 1000))
    batch_size = max(1, min(10, int(raw.get("batch_size", 10))))
    max_rpm_retries = max(0, min(3, int(raw.get("max_rpm_retries", 3))))
    return GeminiLimitsConfig(
        model=model,
        rpm_limit=max(1, rpm),
        rpd_limit=max(1, rpd),
        batch_size=batch_size,
        max_rpm_retries=max_rpm_retries,
    )


def pacific_date_str(now: Optional[datetime] = None) -> str:
    """Return YYYY-MM-DD in America/Los_Angeles (resets at midnight Pacific)."""
    dt = now.astimezone(PACIFIC_TZ) if now is not None else datetime.now(PACIFIC_TZ)
    return dt.date().isoformat()


def _connect_quota(db_path: Path = DEFAULT_QUOTA_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS daily_quota (
            date_pt TEXT NOT NULL,
            model TEXT NOT NULL,
            used_count INTEGER NOT NULL DEFAULT 0,
            exhausted INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (date_pt, model)
        );
        """
    )
    conn.commit()
    return conn


def get_quota_status(
    cfg: Optional[GeminiLimitsConfig] = None,
    *,
    db_path: Path = DEFAULT_QUOTA_DB_PATH,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Read current Pacific-day Gemini quota usage without making network calls."""
    c = cfg or load_gemini_config()
    day = pacific_date_str(now)
    conn = _connect_quota(db_path)
    try:
        row = conn.execute(
            "SELECT used_count, exhausted FROM daily_quota WHERE date_pt = ? AND model = ?",
            (day, c.model),
        ).fetchone()
        used = int(row["used_count"]) if row else 0
        exhausted_flag = bool(row["exhausted"]) if row else False
    finally:
        conn.close()
    remaining = 0 if exhausted_flag else max(0, c.rpd_limit - used)
    return {
        "date_pt": day,
        "model": c.model,
        "rpm_limit": c.rpm_limit,
        "rpd_limit": c.rpd_limit,
        "requests_used_today": used,
        "requests_remaining_today": remaining,
        "daily_limit_reached": exhausted_flag or used >= c.rpd_limit,
    }


def reserve_daily_slot(
    cfg: GeminiLimitsConfig,
    *,
    db_path: Path = DEFAULT_QUOTA_DB_PATH,
    now: Optional[datetime] = None,
) -> tuple[bool, dict[str, Any]]:
    """Atomically check and increment today's Pacific-day request count."""
    day = pacific_date_str(now)
    with _RPM_LOCK:
        conn = _connect_quota(db_path)
        try:
            row = conn.execute(
                "SELECT used_count, exhausted FROM daily_quota WHERE date_pt = ? AND model = ?",
                (day, cfg.model),
            ).fetchone()
            used = int(row["used_count"]) if row else 0
            exhausted = bool(row["exhausted"]) if row else False
            if exhausted or used >= cfg.rpd_limit:
                return False, {
                    "date_pt": day,
                    "model": cfg.model,
                    "rpm_limit": cfg.rpm_limit,
                    "rpd_limit": cfg.rpd_limit,
                    "requests_used_today": used,
                    "requests_remaining_today": 0,
                    "daily_limit_reached": True,
                }
            new_used = used + 1
            conn.execute(
                """
                INSERT INTO daily_quota(date_pt, model, used_count, exhausted)
                VALUES (?, ?, ?, 0)
                ON CONFLICT(date_pt, model) DO UPDATE SET used_count = excluded.used_count
                """,
                (day, cfg.model, new_used),
            )
            conn.commit()
        finally:
            conn.close()
    return True, {
        "date_pt": day,
        "model": cfg.model,
        "rpm_limit": cfg.rpm_limit,
        "rpd_limit": cfg.rpd_limit,
        "requests_used_today": new_used,
        "requests_remaining_today": max(0, cfg.rpd_limit - new_used),
        "daily_limit_reached": new_used >= cfg.rpd_limit,
    }


def mark_daily_exhausted(
    cfg: GeminiLimitsConfig,
    *,
    db_path: Path = DEFAULT_QUOTA_DB_PATH,
    now: Optional[datetime] = None,
) -> None:
    """Mark today's Pacific-day quota as exhausted on a per-day 429."""
    day = pacific_date_str(now)
    with _RPM_LOCK:
        conn = _connect_quota(db_path)
        try:
            conn.execute(
                """
                INSERT INTO daily_quota(date_pt, model, used_count, exhausted)
                VALUES (?, ?, ?, 1)
                ON CONFLICT(date_pt, model) DO UPDATE SET exhausted = 1
                """,
                (day, cfg.model, cfg.rpd_limit),
            )
            conn.commit()
        finally:
            conn.close()


def wait_for_rpm_slot(rpm_limit: int, *, sleep_fn=time.sleep) -> None:
    """Wait if needed so at most rpm_limit requests occur in any 60-second window."""
    while True:
        wait_s = 0.0
        with _RPM_LOCK:
            now = time.monotonic()
            while _RPM_TIMESTAMPS and now - _RPM_TIMESTAMPS[0] >= 60.0:
                _RPM_TIMESTAMPS.popleft()
            if len(_RPM_TIMESTAMPS) < max(1, rpm_limit):
                _RPM_TIMESTAMPS.append(now)
                return
            wait_s = max(0.1, 60.0 - (now - _RPM_TIMESTAMPS[0]) + 0.05)
        sleep_fn(wait_s)


def reset_rpm_window() -> None:
    """Clear in-memory RPM timestamps (for unit tests)."""
    with _RPM_LOCK:
        _RPM_TIMESTAMPS.clear()


def is_daily_429(body_text: str) -> bool:
    """Return True if a 429 response indicates a per-day (RPD) quota exhaustion."""
    low = (body_text or "").lower()
    return any(
        tok in low
        for tok in (
            "perday",
            "per_day",
            "per day",
            "requestsperday",
            "generaterequestsperday",
            "daily",
            "rpd",
        )
    )


def parse_retry_delay_seconds(headers: Any, body_text: str, attempt: int) -> float:
    """Extract suggested retry delay from Retry-After header or Gemini error JSON/text."""
    if headers:
        ra = headers.get("Retry-After") or headers.get("retry-after")
        if ra:
            try:
                return max(0.5, min(60.0, float(str(ra).strip())))
            except ValueError:
                pass
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body_text or "")
    if m:
        return max(0.5, min(60.0, float(m.group(1))))
    m2 = re.search(r"retry in (\d+(?:\.\d+)?)\s*s", body_text or "", flags=re.IGNORECASE)
    if m2:
        return max(0.5, min(60.0, float(m2.group(1))))
    return min(30.0, 2.0 * max(1, attempt))
