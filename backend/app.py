"""FastAPI application wrapping the DroneGuard core package."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import threading
import time
from typing import Any, Optional
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse

from droneguard import chat_store, queries, summary
from droneguard.agent import ask as agent_ask
from droneguard.config import load_rules_config, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import process_observations
from droneguard.text_parser import parse_scenario
from droneguard.video.frames import DEFAULT_MAX_FILE_BYTES
from droneguard.video.jobs import cancel_job, get_job, start_video_job
from droneguard.video.vlm import clean_env_value, load_env_file
from backend.schemas import (
    AckRequest,
    AckResponse,
    AlertItem,
    AskRequest,
    AskResponse,
    ChatCreateRequest,
    ChatInfo,
    ChatMessageItem,
    ChatPatchRequest,
    DetectionItem,
    EventItem,
    FactItem,
    FrameItem,
    HealthResponse,
    ScenarioUploadRequest,
    ScenarioUploadResponse,
    SessionInfo,
    SessionSummaryResponse,
    TelemetryPoint,
    UploadAcceptedResponse,
)
from backend.state import (
    DEFAULT_DEMO_DB_PATH,
    DEFAULT_STATE_DB_PATH,
    DEFAULT_UPLOADS_DIR,
    cleanup_expired_uploads,
    delete_uploaded_session,
    get_alert_acks,
    is_job_owned_by,
    list_uploaded_sessions,
    register_job_owner,
    register_uploaded_session,
    reserve_visitor_daily_upload,
    resolve_session_db,
    set_alert_ack,
)


_SEV_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
_ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi"}
_COOKIE_NAME = "dg_visitor_id"
_COOKIE_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")


def _visitor_id(request: Request) -> str:
    return str(getattr(request.state, "visitor_id", "") or "")


def _open_session_conn(
    session_id: str,
    visitor_id: str,
    demo_db: Path,
    state_db: Path,
) -> tuple[sqlite3.Connection, bool]:
    db_path = resolve_session_db(
        session_id,
        visitor_id=visitor_id,
        demo_db=demo_db,
        state_db=state_db,
    )
    if db_path is None or not db_path.exists():
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
    is_sample = demo_db.exists() and db_path.resolve() == demo_db.resolve()
    return connect(db_path, read_only=True), is_sample


def create_app(
    *,
    demo_db: Path = DEFAULT_DEMO_DB_PATH,
    state_db: Path = DEFAULT_STATE_DB_PATH,
    chat_db: Path = chat_store.DEFAULT_CHAT_DB_PATH,
    uploads_dir: Path = DEFAULT_UPLOADS_DIR,
) -> FastAPI:
    load_env_file(".env")
    app = FastAPI(title="DroneGuard API", version="1.0.0")

    max_upload_mb = max(1, int(os.environ.get("DRONEGUARD_MAX_UPLOAD_MB", "50")))
    max_upload_bytes = min(DEFAULT_MAX_FILE_BYTES, max_upload_mb * 1024 * 1024)
    rate_limit_per_min = max(1, int(os.environ.get("DRONEGUARD_RATE_LIMIT_PER_MIN", "30")))
    upload_ttl_hours = float(os.environ.get("DRONEGUARD_UPLOAD_TTL_HOURS", "24"))
    visitor_daily_uploads = int(os.environ.get("DRONEGUARD_VISITOR_DAILY_UPLOADS", "5"))

    _rate_lock = threading.Lock()
    _rate_hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    def _enforce_rate_limit(vid: str, bucket: str) -> None:
        now = time.monotonic()
        with _rate_lock:
            q = _rate_hits[(vid, bucket)]
            while q and now - q[0] > 60.0:
                q.popleft()
            if len(q) >= rate_limit_per_min:
                raise HTTPException(
                    status_code=429,
                    detail="Too many requests. Please wait a moment and try again.",
                )
            q.append(now)

    cleanup_expired_uploads(
        ttl_hours=upload_ttl_hours,
        uploads_dir=uploads_dir,
        state_db=state_db,
    )

    raw_origins = os.environ.get("FRONTEND_ORIGIN", "http://localhost:3000")
    extra_origins = [o.strip().rstrip("/") for o in raw_origins.split(",") if o.strip()]
    allowed_origins = sorted({*extra_origins, "http://localhost:3000", "http://127.0.0.1:3000"})
    is_https_origin = any(o.startswith("https://") for o in extra_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def visitor_cookie_middleware(request: Request, call_next):
        raw = request.cookies.get(_COOKIE_NAME, "")
        needs_cookie = not bool(_COOKIE_RE.fullmatch(raw))
        vid = f"v_{uuid.uuid4().hex[:24]}" if needs_cookie else raw
        request.state.visitor_id = vid
        response = await call_next(request)
        if needs_cookie:
            response.set_cookie(
                key=_COOKIE_NAME,
                value=vid,
                httponly=True,
                samesite="none" if is_https_origin else "lax",
                secure=is_https_origin,
                path="/",
                max_age=60 * 60 * 24 * 365,
            )
        return response

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        load_env_file(".env")
        from droneguard.video.gemini_limits import get_quota_status, load_gemini_config

        backend = clean_env_value(os.environ.get("VLM_BACKEND", "gemini")).lower() or "gemini"
        g_cfg = load_gemini_config()
        q = get_quota_status(g_cfg)
        if backend == "openrouter":
            ready = bool(clean_env_value(os.environ.get("OPENROUTER_API_KEY", "")))
            model_name = clean_env_value(os.environ.get("OPENROUTER_MODEL", "")) or "openrouter"
        else:
            backend = "gemini"
            ready = bool(clean_env_value(os.environ.get("GEMINI_API_KEY", ""))) and not bool(
                q["daily_limit_reached"]
            )
            model_name = g_cfg.model
        return HealthResponse(
            vision_backend=backend,
            model_ready=ready,
            ai_enabled=ready,
            model_name=model_name,
            rpm_limit=int(q["rpm_limit"]),
            rpd_limit=int(q["rpd_limit"]),
            requests_used_today=int(q["requests_used_today"]),
            requests_remaining_today=int(q["requests_remaining_today"]),
            daily_limit_reached=bool(q["daily_limit_reached"]),
        )

    @app.get("/sessions", response_model=list[SessionInfo])
    def get_sessions(request: Request) -> list[SessionInfo]:
        """Return only this visitor's uploaded/scenario analyses (never demo data)."""
        vid = _visitor_id(request)
        return [
            SessionInfo(
                session_id=u["session_id"],
                source_type=u["source_type"],
                created_at=u["created_at"],
                is_demo=False,
            )
            for u in list_uploaded_sessions(visitor_id=vid, state_db=state_db)
        ]

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str, request: Request) -> dict[str, bool]:
        vid = _visitor_id(request)
        ok = delete_uploaded_session(
            session_id,
            visitor_id=vid,
            uploads_dir=uploads_dir,
            state_db=state_db,
        )
        if not ok:
            raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
        chat_store.clear_all_chats(session_id=session_id, db_path=chat_db, visitor_id=vid)
        chat_store.clear_facts(session_id=session_id, db_path=chat_db, visitor_id=vid)
        return {"deleted": True}

    @app.get("/sessions/{session_id}/summary", response_model=SessionSummaryResponse)
    def get_session_summary(session_id: str, request: Request) -> SessionSummaryResponse:
        vid = _visitor_id(request)
        conn, is_sample = _open_session_conn(session_id, vid, demo_db, state_db)
        try:
            sess = conn.execute(
                "SELECT source_type FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            source_type = str(sess["source_type"]) if sess else "text"
            stats = queries.session_stats(conn, session_id)
            sum_text = summary.video_summary(conn, session_id)
            alerts = queries.alerts(conn, session_id)
            frames = queries.frames_between(conn, session_id, "2000-01-01T00:00:00", "2037-12-31T23:59:59")
        finally:
            conn.close()

        basic_only = False
        if source_type == "video" and frames:
            basic_only = all(
                ("vlm_unavailable" in str(f.get("warnings") or "").lower())
                or ("basic:" in str(f.get("description") or "").lower())
                or not str(f.get("description") or "").strip()
                for f in frames
            )

        if alerts:
            ranked = sorted(
                alerts,
                key=lambda a: (_SEV_RANK.get(str(a.get("severity") or "").lower(), 9), str(a.get("ts") or "")),
            )
            top = ranked[0]
            worst_sev = str(top.get("severity") or "low").lower()
            top_reco = str(top.get("recommendation") or "Inspect flagged frames.")
        else:
            worst_sev = "ok"
            top_reco = "No action needed. All monitored areas are clear."

        return SessionSummaryResponse(
            session_id=session_id,
            source_type=source_type,
            summary=sum_text,
            top_recommendation=top_reco,
            worst_severity=worst_sev,
            basic_only=basic_only,
            is_sample=is_sample,
            stats=stats,
        )

    @app.get("/sessions/{session_id}/frames", response_model=list[FrameItem])
    def get_frames(
        session_id: str,
        request: Request,
        start_ts: Optional[str] = Query(default=None),
        end_ts: Optional[str] = Query(default=None),
        q: Optional[str] = Query(default=None),
    ) -> list[FrameItem]:
        vid = _visitor_id(request)
        conn, _ = _open_session_conn(session_id, vid, demo_db, state_db)
        try:
            if q and q.strip():
                rows = queries.search_text(conn, session_id, q.strip())
            else:
                rows = queries.frames_between(
                    conn,
                    session_id,
                    start_ts or "2000-01-01T00:00:00",
                    end_ts or "2037-12-31T23:59:59",
                )
        finally:
            conn.close()

        items: list[FrameItem] = []
        for r in rows:
            img_p = r.get("image_path")
            has_img = bool(img_p and Path(str(img_p)).is_file())
            try:
                warns = json.loads(r.get("warnings") or "[]")
            except Exception:
                warns = []
            items.append(
                FrameItem(
                    frame_id=str(r["frame_id"]),
                    session_id=str(r["session_id"]),
                    ts=str(r["ts"]),
                    ts_epoch=float(r.get("ts_epoch") or 0.0),
                    source_type=str(r.get("source_type") or "text"),
                    has_image=has_img,
                    description=str(r.get("description") or ""),
                    lat=r.get("lat"),
                    lon=r.get("lon"),
                    altitude_m=r.get("altitude_m"),
                    battery_pct=r.get("battery_pct"),
                    location=r.get("location"),
                    status=r.get("status"),
                    lighting=r.get("lighting"),
                    warnings=[str(w) for w in warns],
                )
            )
        return items

    @app.get("/sessions/{session_id}/detections", response_model=list[DetectionItem])
    def get_detections(session_id: str, request: Request) -> list[DetectionItem]:
        vid = _visitor_id(request)
        conn, _ = _open_session_conn(session_id, vid, demo_db, state_db)
        try:
            rows = queries.session_detections(conn, session_id)
        finally:
            conn.close()
        out: list[DetectionItem] = []
        for r in rows:
            try:
                bbox = json.loads(r["bbox_json"]) if r.get("bbox_json") else None
            except Exception:
                bbox = None
            out.append(
                DetectionItem(
                    id=int(r["id"]),
                    frame_id=str(r["frame_id"]),
                    label=str(r["label"]),
                    color=r.get("color"),
                    make_model=r.get("make_model"),
                    track_id=r.get("track_id"),
                    confidence=float(r.get("confidence") or 0.0),
                    zone=str(r.get("zone") or "monitored_area"),
                    activity=r.get("activity"),
                    description=r.get("description"),
                    adjacent_to_vehicle=bool(r.get("adjacent_to_vehicle")),
                    bbox=bbox,
                    entity_id=r.get("entity_id"),
                )
            )
        return out

    @app.get("/sessions/{session_id}/alerts", response_model=list[AlertItem])
    def get_alerts(
        session_id: str,
        request: Request,
        severity: Optional[str] = Query(default=None),
    ) -> list[AlertItem]:
        vid = _visitor_id(request)
        conn, _ = _open_session_conn(session_id, vid, demo_db, state_db)
        try:
            rows = queries.alerts(conn, session_id, severity=severity)
        finally:
            conn.close()
        acks = get_alert_acks(session_id, visitor_id=vid, state_db=state_db)
        out: list[AlertItem] = []
        for r in rows:
            try:
                fids = [str(f) for f in json.loads(r.get("frame_ids_json") or "[]")]
            except Exception:
                fids = []
            aid = str(r["alert_id"])
            out.append(
                AlertItem(
                    alert_id=aid,
                    session_id=str(r["session_id"]),
                    rule_id=str(r["rule_id"]),
                    severity=str(r["severity"]),
                    message=str(r["message"]),
                    ts=str(r["ts"]),
                    zone=r.get("zone"),
                    entity_id=r.get("entity_id"),
                    frame_ids=fids,
                    recommendation=str(r.get("recommendation") or ""),
                    acknowledged=acks.get(aid, False),
                )
            )
        out.sort(key=lambda a: (_SEV_RANK.get(a.severity.lower(), 9), a.ts))
        return out

    @app.get("/sessions/{session_id}/events", response_model=list[EventItem])
    def get_events(session_id: str, request: Request) -> list[EventItem]:
        vid = _visitor_id(request)
        conn, _ = _open_session_conn(session_id, vid, demo_db, state_db)
        try:
            rows = queries.session_events(conn, session_id)
        finally:
            conn.close()
        out: list[EventItem] = []
        for r in rows:
            try:
                fids = [str(f) for f in json.loads(r.get("frame_ids_json") or "[]")]
            except Exception:
                fids = []
            out.append(
                EventItem(
                    event_id=str(r["event_id"]),
                    event_type=str(r["event_type"]),
                    entity_id=str(r["entity_id"]),
                    label=str(r["label"]),
                    zone=str(r["zone"]),
                    start_ts=str(r["start_ts"]),
                    end_ts=str(r["end_ts"]),
                    dwell_s=float(r.get("dwell_s") or 0.0),
                    is_entry=bool(r.get("is_entry")),
                    frame_ids=fids,
                    summary=str(r.get("summary") or ""),
                )
            )
        return out

    @app.get("/sessions/{session_id}/telemetry", response_model=list[TelemetryPoint])
    def get_telemetry(session_id: str, request: Request) -> list[TelemetryPoint]:
        vid = _visitor_id(request)
        conn, _ = _open_session_conn(session_id, vid, demo_db, state_db)
        try:
            rows = queries.frames_between(conn, session_id, "2000-01-01T00:00:00", "2037-12-31T23:59:59")
        finally:
            conn.close()
        return [
            TelemetryPoint(
                frame_id=str(r["frame_id"]),
                ts=str(r["ts"]),
                lat=r.get("lat"),
                lon=r.get("lon"),
                altitude_m=r.get("altitude_m"),
                battery_pct=r.get("battery_pct"),
                location=r.get("location"),
                status=r.get("status"),
            )
            for r in rows
        ]

    @app.get("/frames/{session_id}/{frame_id}/image")
    def get_frame_image(session_id: str, frame_id: str, request: Request) -> FileResponse:
        vid = _visitor_id(request)
        conn, _ = _open_session_conn(session_id, vid, demo_db, state_db)
        try:
            row = conn.execute(
                "SELECT image_path FROM frames WHERE session_id = ? AND frame_id = ?",
                (session_id, frame_id),
            ).fetchone()
        finally:
            conn.close()
        if not row or not row["image_path"]:
            raise HTTPException(status_code=404, detail="Frame image not available")
        img_path = Path(str(row["image_path"]))
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Frame image file missing on disk")
        return FileResponse(str(img_path), media_type="image/jpeg")

    @app.post("/alerts/{alert_id}/ack", response_model=AckResponse)
    def ack_alert(alert_id: str, body: AckRequest, request: Request) -> AckResponse:
        vid = _visitor_id(request)
        conn, _ = _open_session_conn(body.session_id, vid, demo_db, state_db)
        conn.close()
        val = set_alert_ack(
            body.session_id,
            alert_id,
            body.acknowledged,
            visitor_id=vid,
            state_db=state_db,
        )
        return AckResponse(session_id=body.session_id, alert_id=alert_id, acknowledged=val)

    @app.post("/uploads/video", response_model=UploadAcceptedResponse)
    async def upload_video(
        request: Request,
        file: UploadFile = File(...),
        session_id: Optional[str] = Form(default=None),
        mode: str = Form(default="auto"),
    ) -> UploadAcceptedResponse:
        vid = _visitor_id(request)
        _enforce_rate_limit(vid, "upload")
        from droneguard.video.gemini_limits import pacific_date_str
        if not reserve_visitor_daily_upload(vid, visitor_daily_uploads, pacific_date_str(), state_db=state_db):
            raise HTTPException(
                status_code=429,
                detail="Daily upload limit reached for your session. Try again tomorrow.",
            )
        cleanup_expired_uploads(ttl_hours=upload_ttl_hours, uploads_dir=uploads_dir, state_db=state_db)
        filename = file.filename or "upload.mp4"
        ext = Path(filename).suffix.lower()
        if ext not in _ALLOWED_VIDEO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video format {ext!r}. Allowed: .mp4, .mov, .avi",
            )
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty")
        if len(raw_bytes) > max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Video exceeds {max_upload_bytes // (1024 * 1024)} MB limit",
            )

        clean_sid = (session_id or "").strip()
        if not clean_sid or clean_sid == "uploaded_video":
            stem = re.sub(r"[^a-zA-Z0-9_]+", "_", Path(filename).stem).strip("_")[:20] or "video"
            short_h = hashlib.sha256(raw_bytes).hexdigest()[:6]
            clean_sid = f"{stem}_{short_h}"
        # Namespace session_id per visitor if another visitor already owns that exact name
        existing = resolve_session_db(clean_sid, visitor_id=None, demo_db=demo_db, state_db=state_db)
        owned = resolve_session_db(clean_sid, visitor_id=vid, demo_db=demo_db, state_db=state_db)
        if existing is not None and owned is None:
            clean_sid = f"{clean_sid}_{vid[2:8]}"

        uploads_dir.mkdir(parents=True, exist_ok=True)
        target_db = uploads_dir / f"{clean_sid}.db"
        frames_dir = uploads_dir / "frames"
        try:
            job = start_video_job(
                raw_bytes,
                filename,
                clean_sid,
                fps=0.5,
                max_frames=20,
                mode=mode if mode in {"auto", "basic", "vlm"} else "auto",
                zones_path="config/zones_footage1.yaml",
                frames_root=frames_dir,
                db_path=target_db,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        register_uploaded_session(clean_sid, target_db, "video", visitor_id=vid, state_db=state_db)
        register_job_owner(job.job_id, vid, job.session_id, state_db=state_db)
        return UploadAcceptedResponse(
            job_id=job.job_id,
            session_id=job.session_id,
            mode=job.mode,
            from_file_cache=job.from_file_cache,
        )

    @app.get("/jobs/{job_id}")
    def get_job_status(job_id: str, request: Request) -> dict[str, Any]:
        vid = _visitor_id(request)
        j = get_job(job_id)
        if j is None or not is_job_owned_by(job_id, vid, state_db=state_db):
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
        return {
            "job_id": j.job_id,
            "session_id": j.session_id,
            "status": j.status,
            "stage": j.stage,
            "frames_done": j.frames_done,
            "total_frames": j.total_frames,
            "elapsed_s": round(max(0.0, time.monotonic() - j.started_at), 1),
            "error_message": j.error_message,
        }

    @app.get("/jobs/{job_id}/events")
    async def job_events(job_id: str, request: Request) -> StreamingResponse:
        vid = _visitor_id(request)
        if get_job(job_id) is None or not is_job_owned_by(job_id, vid, state_db=state_db):
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")

        async def _stream():
            while True:
                j = get_job(job_id)
                if j is None:
                    break
                payload = {
                    "job_id": j.job_id,
                    "session_id": j.session_id,
                    "status": j.status,
                    "stage": j.stage,
                    "frames_done": j.frames_done,
                    "total_frames": j.total_frames,
                    "elapsed_s": round(max(0.0, time.monotonic() - j.started_at), 1),
                    "error_message": j.error_message,
                }
                yield f"data: {json.dumps(payload)}\n\n"
                if j.status in {"done", "cancelled", "error"}:
                    break
                await asyncio.sleep(0.5)

        return StreamingResponse(_stream(), media_type="text/event-stream")

    @app.post("/jobs/{job_id}/cancel")
    def cancel_video_job(job_id: str, request: Request) -> dict[str, Any]:
        vid = _visitor_id(request)
        if not is_job_owned_by(job_id, vid, state_db=state_db):
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
        ok = cancel_job(job_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
        return {"job_id": job_id, "cancelled": True}

    @app.post("/uploads/scenario", response_model=ScenarioUploadResponse)
    def upload_scenario(body: ScenarioUploadRequest, request: Request) -> ScenarioUploadResponse:
        vid = _visitor_id(request)
        _enforce_rate_limit(vid, "upload")
        from droneguard.video.gemini_limits import pacific_date_str
        if not reserve_visitor_daily_upload(vid, visitor_daily_uploads, pacific_date_str(), state_db=state_db):
            raise HTTPException(
                status_code=429,
                detail="Daily upload limit reached for your session. Try again tomorrow.",
            )
        cleanup_expired_uploads(ttl_hours=upload_ttl_hours, uploads_dir=uploads_dir, state_db=state_db)
        raw_json = body.scenario_json.strip()
        if not raw_json:
            raise HTTPException(status_code=400, detail="Scenario JSON cannot be empty")
        if len(raw_json.encode("utf-8")) > max_upload_bytes:
            raise HTTPException(status_code=413, detail="Scenario JSON exceeds size limit")

        zones_cfg = load_zones_config()
        rules_cfg = load_rules_config()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            tmp.write(raw_json)
            tmp_path = Path(tmp.name)
        try:
            obs = parse_scenario(tmp_path, zones_cfg)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid scenario JSON format.")
        finally:
            tmp_path.unlink(missing_ok=True)

        sid = (body.session_id or "").strip() or (obs[0].session_id if obs else "custom_scenario")
        existing = resolve_session_db(sid, visitor_id=None, demo_db=demo_db, state_db=state_db)
        owned = resolve_session_db(sid, visitor_id=vid, demo_db=demo_db, state_db=state_db)
        if existing is not None and owned is None:
            sid = f"{sid}_{vid[2:8]}"
        for o in obs:
            o.session_id = sid

        uploads_dir.mkdir(parents=True, exist_ok=True)
        target_db = uploads_dir / f"{sid}.db"
        conn = connect(target_db)
        try:
            init_schema(conn)
            res = process_observations(conn, sid, obs, rules_cfg, zones_cfg)
        finally:
            conn.close()

        register_uploaded_session(sid, target_db, "text", visitor_id=vid, state_db=state_db)
        return ScenarioUploadResponse(
            session_id=sid,
            frame_count=int(res.stats.get("frame_count", 0)),
            total_alerts=int(res.stats.get("total_alerts", 0)),
            warnings=res.warnings,
        )

    @app.post("/sessions/{session_id}/ask", response_model=AskResponse)
    def ask_session(session_id: str, body: AskRequest, request: Request) -> AskResponse:
        vid = _visitor_id(request)
        _enforce_rate_limit(vid, "ask")
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        conn, _ = _open_session_conn(session_id, vid, demo_db, state_db)
        try:
            cid = (body.chat_id or "").strip()
            if cid:
                chat = chat_store.get_chat(cid, db_path=chat_db)
                if chat is None or str(chat.get("visitor_id") or "") != vid or chat.get("session_id") != session_id:
                    raise HTTPException(status_code=404, detail="Chat not found")
            else:
                cid = chat_store.create_chat(session_id, db_path=chat_db, visitor_id=vid)
            chat_store.add_message(cid, "user", question, db_path=chat_db)
            ans = agent_ask(
                question,
                session_id,
                context={"chat_id": cid, "chat_db_path": chat_db, "visitor_id": vid},
                conn=conn,
            )
            chat_store.add_message(
                cid,
                "assistant",
                ans.text,
                cited_frames=ans.cited_frames,
                intent=ans.intent,
                db_path=chat_db,
            )
        finally:
            conn.close()
        return AskResponse(
            chat_id=cid,
            answer=ans.text,
            cited_frames=ans.cited_frames,
            intent=ans.intent,
            used_llm=ans.used_llm,
            rows_count=ans.rows_count,
            original_question=ans.original_question,
            rewritten_question=ans.rewritten_question,
        )

    @app.get("/sessions/{session_id}/chats", response_model=list[ChatInfo])
    def list_session_chats(session_id: str, request: Request) -> list[ChatInfo]:
        vid = _visitor_id(request)
        conn, _ = _open_session_conn(session_id, vid, demo_db, state_db)
        conn.close()
        return [ChatInfo(**c) for c in chat_store.list_chats(session_id, db_path=chat_db, visitor_id=vid)]

    @app.post("/sessions/{session_id}/chats", response_model=ChatInfo)
    def create_session_chat(session_id: str, body: ChatCreateRequest, request: Request) -> ChatInfo:
        vid = _visitor_id(request)
        conn, _ = _open_session_conn(session_id, vid, demo_db, state_db)
        conn.close()
        cid = chat_store.create_chat(session_id, db_path=chat_db, visitor_id=vid)
        if body.title:
            chat_store.rename_chat(cid, body.title, db_path=chat_db)
        chat = chat_store.get_chat(cid, db_path=chat_db)
        assert chat is not None
        return ChatInfo(**chat)

    def _require_owned_chat(chat_id: str, vid: str) -> dict[str, Any]:
        chat = chat_store.get_chat(chat_id, db_path=chat_db)
        if chat is None or str(chat.get("visitor_id") or "") != vid:
            raise HTTPException(status_code=404, detail="Chat not found")
        return chat

    @app.get("/chats/{chat_id}/messages", response_model=list[ChatMessageItem])
    def get_chat_messages(chat_id: str, request: Request) -> list[ChatMessageItem]:
        _require_owned_chat(chat_id, _visitor_id(request))
        return [ChatMessageItem(**m) for m in chat_store.get_messages(chat_id, db_path=chat_db)]

    @app.patch("/chats/{chat_id}", response_model=ChatInfo)
    def patch_chat(chat_id: str, body: ChatPatchRequest, request: Request) -> ChatInfo:
        _require_owned_chat(chat_id, _visitor_id(request))
        if body.title is not None:
            chat_store.rename_chat(chat_id, body.title, db_path=chat_db)
        if body.pinned is not None:
            chat_store.pin_chat(chat_id, body.pinned, db_path=chat_db)
        updated = chat_store.get_chat(chat_id, db_path=chat_db)
        assert updated is not None
        return ChatInfo(**updated)

    @app.delete("/chats/{chat_id}")
    def delete_one_chat(chat_id: str, request: Request) -> dict[str, bool]:
        _require_owned_chat(chat_id, _visitor_id(request))
        chat_store.delete_chat(chat_id, db_path=chat_db)
        return {"deleted": True}

    @app.delete("/sessions/{session_id}/chats")
    def clear_session_chats(session_id: str, request: Request) -> dict[str, bool]:
        vid = _visitor_id(request)
        chat_store.clear_all_chats(session_id=session_id, db_path=chat_db, visitor_id=vid)
        return {"cleared": True}

    @app.get("/chats/{chat_id}/export", response_class=PlainTextResponse)
    def export_chat_md(chat_id: str, request: Request) -> Response:
        _require_owned_chat(chat_id, _visitor_id(request))
        md = chat_store.export_markdown(chat_id, db_path=chat_db)
        return PlainTextResponse(
            content=md,
            headers={"Content-Disposition": f'attachment; filename="{chat_id}.md"'},
        )

    @app.get("/sessions/{session_id}/facts", response_model=list[FactItem])
    def list_session_facts(session_id: str, request: Request) -> list[FactItem]:
        vid = _visitor_id(request)
        conn, _ = _open_session_conn(session_id, vid, demo_db, state_db)
        conn.close()
        return [FactItem(**f) for f in chat_store.list_facts(session_id, db_path=chat_db, visitor_id=vid)]

    @app.delete("/facts/{fact_id}")
    def delete_one_fact(fact_id: int, request: Request) -> dict[str, bool]:
        vid = _visitor_id(request)
        ok = chat_store.delete_fact(fact_id, db_path=chat_db, visitor_id=vid)
        if not ok:
            raise HTTPException(status_code=404, detail="Fact not found")
        return {"deleted": True}

    @app.delete("/sessions/{session_id}/facts")
    def clear_session_facts(session_id: str, request: Request) -> dict[str, bool]:
        vid = _visitor_id(request)
        chat_store.clear_facts(session_id, db_path=chat_db, visitor_id=vid)
        return {"cleared": True}

    return app


app = create_app()
