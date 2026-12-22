"""Pydantic v2 request and response models for the DroneGuard FastAPI backend."""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    vision_backend: str
    model_ready: bool
    ai_enabled: bool
    model_name: str
    rpm_limit: int = 15
    rpd_limit: int = 1000
    requests_used_today: int = 0
    requests_remaining_today: int = 1000
    daily_limit_reached: bool = False


class SessionInfo(BaseModel):
    session_id: str
    source_type: str
    created_at: Optional[str] = None
    notes: Optional[str] = None
    is_demo: bool = True


class SessionSummaryResponse(BaseModel):
    session_id: str
    source_type: str
    summary: str
    top_recommendation: str
    worst_severity: str
    basic_only: bool
    is_sample: bool = False
    stats: dict[str, Any]
    simulated_notice: str = "Telemetry, clock, and fixed-camera view are simulated."


class FrameItem(BaseModel):
    frame_id: str
    session_id: str
    ts: str
    ts_epoch: float
    source_type: str
    has_image: bool
    description: str
    lat: Optional[float] = None
    lon: Optional[float] = None
    altitude_m: Optional[float] = None
    battery_pct: Optional[float] = None
    location: Optional[str] = None
    status: Optional[str] = None
    lighting: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)


class DetectionItem(BaseModel):
    id: int
    frame_id: str
    label: str
    color: Optional[str] = None
    make_model: Optional[str] = None
    track_id: Optional[int] = None
    confidence: float
    zone: str
    activity: Optional[str] = None
    description: Optional[str] = None
    adjacent_to_vehicle: bool = False
    bbox: Optional[list[float]] = None
    entity_id: Optional[str] = None


class AlertItem(BaseModel):
    alert_id: str
    session_id: str
    rule_id: str
    severity: str
    message: str
    ts: str
    zone: Optional[str] = None
    entity_id: Optional[str] = None
    frame_ids: list[str] = Field(default_factory=list)
    recommendation: str = ""
    acknowledged: bool = False


class EventItem(BaseModel):
    event_id: str
    event_type: str
    entity_id: str
    label: str
    zone: str
    start_ts: str
    end_ts: str
    dwell_s: float
    is_entry: bool = False
    frame_ids: list[str] = Field(default_factory=list)
    summary: str = ""


class TelemetryPoint(BaseModel):
    frame_id: str
    ts: str
    lat: Optional[float] = None
    lon: Optional[float] = None
    altitude_m: Optional[float] = None
    battery_pct: Optional[float] = None
    location: Optional[str] = None
    status: Optional[str] = None


class AckRequest(BaseModel):
    session_id: str
    acknowledged: bool = True


class AckResponse(BaseModel):
    session_id: str
    alert_id: str
    acknowledged: bool


class UploadAcceptedResponse(BaseModel):
    job_id: str
    session_id: str
    mode: str
    from_file_cache: bool = False


class ScenarioUploadRequest(BaseModel):
    scenario_json: str
    session_id: Optional[str] = None


class ScenarioUploadResponse(BaseModel):
    session_id: str
    frame_count: int
    total_alerts: int
    warnings: list[str] = Field(default_factory=list)


class AskRequest(BaseModel):
    question: str
    chat_id: Optional[str] = None


class AskResponse(BaseModel):
    chat_id: str
    answer: str
    cited_frames: list[str] = Field(default_factory=list)
    intent: str
    used_llm: bool = False
    rows_count: int = 0
    original_question: str = ""
    rewritten_question: str = ""


class ChatCreateRequest(BaseModel):
    title: Optional[str] = None


class ChatPatchRequest(BaseModel):
    title: Optional[str] = None
    pinned: Optional[bool] = None


class ChatInfo(BaseModel):
    id: str
    title: str
    session_id: str
    created_at: str
    updated_at: str
    summary: str = ""
    pinned: bool = False


class ChatMessageItem(BaseModel):
    id: int
    chat_id: str
    role: str
    content: str
    cited_frames: list[str] = Field(default_factory=list)
    intent: Optional[str] = None
    created_at: str


class FactItem(BaseModel):
    id: int
    session_id: str
    key: str
    value: str
    evidence: list[str] = Field(default_factory=list)
    source_chat_id: Optional[str] = None
    created_at: str
