"""Pydantic v2 domain models for DroneGuard."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


DroneStatus = Literal["docked", "taking_off", "monitoring", "returning", "landing"]
ObjectLabel = Literal[
    "person",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "animal",
    "other",
    "fire",
    "smoke",
]
SourceType = Literal["text", "video"]
Severity = Literal["low", "medium", "high", "critical"]
EventType = Literal[
    "presence_start",
    "presence_continue",
    "presence_end",
    "loitering",
    "zone_entry",
]


class Telemetry(BaseModel):
    """Simulated or real drone telemetry at a frame timestamp."""

    model_config = ConfigDict(frozen=True)

    timestamp: str
    lat: float
    lon: float
    altitude_m: float = Field(ge=0.0)
    battery_pct: float = Field(ge=0.0, le=100.0)
    location: str
    status: DroneStatus
    heading_deg: float = Field(ge=0.0, le=360.0)


class ObservedObject(BaseModel):
    """Single detected entity within an observation."""

    model_config = ConfigDict(frozen=True)

    label: ObjectLabel
    subtype: Optional[str] = None
    color: Optional[str] = None
    color_confidence: Optional[float] = None
    make_model: Optional[str] = None
    track_id: Optional[int] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    bbox: Optional[list[float]] = None
    zone: str = "unknown"
    activity: Optional[str] = None
    description: Optional[str] = None
    attire: Optional[str] = None
    carried_items: list[str] = Field(default_factory=list)
    posture: Optional[str] = None
    interacting_with: Optional[str] = None
    body_part_contact: Optional[str] = None
    adjacent_to_vehicle: bool = False
    source: str = "text"
    role: Optional[str] = None

    @field_validator("label", mode="before")
    @classmethod
    def _normalize_label(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("bbox")
    @classmethod
    def _validate_bbox(cls, value: Optional[list[float]]) -> Optional[list[float]]:
        if value is None:
            return None
        if len(value) != 4:
            raise ValueError("bbox must contain exactly 4 coordinates [x1, y1, x2, y2]")
        for coord in value:
            if not (0.0 <= coord <= 1.0):
                raise ValueError(f"bbox coordinates must be normalized in [0, 1], got {coord}")
        return value

    def signature(self) -> str:
        """Return 'label|color|make_model_or_subtype' using '-' for missing parts, lowercased."""
        color_part = self.color.strip().lower() if self.color and self.color.strip() else "-"
        detail_raw = self.make_model if (self.make_model and self.make_model.strip()) else self.subtype
        detail_part = detail_raw.strip().lower() if detail_raw and detail_raw.strip() else "-"
        return f"{self.label.lower()}|{color_part}|{detail_part}"

    def display_name(self) -> str:
        """Return human-readable entity description."""
        color_clean = self.color.strip() if self.color and self.color.strip() else None
        make_clean = self.make_model.strip() if self.make_model and self.make_model.strip() else None

        if make_clean:
            if color_clean:
                return f"{color_clean.capitalize()} {make_clean}"
            return make_clean

        if self.label == "person":
            if self.description and self.description.strip():
                return f"Person in {self.description.strip()}"
            if self.attire and self.attire.strip():
                items = [str(i).strip() for i in self.carried_items if str(i).strip()]
                if items:
                    return f"Person in {self.attire.strip()} with {', '.join(items)}"
                return f"Person in {self.attire.strip()}"
            if color_clean:
                return f"Person in {color_clean.lower()}"
            return "Person"

        if color_clean:
            return f"{color_clean.capitalize()} {self.label}"
        return self.label.capitalize()


class Observation(BaseModel):
    """Single indexed frame observation with telemetry and detected objects."""

    observation_id: str
    session_id: str
    source_type: SourceType
    frame_id: str
    timestamp: str
    camera_id: str = "drone_01"
    objects: list[ObservedObject] = Field(default_factory=list)
    scene_description: str = ""
    telemetry: Optional[Telemetry] = None
    image_path: Optional[str] = None
    lighting: Optional[str] = None
    hazard_fire_smoke: bool = False
    hazard_reason: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)


class Event(BaseModel):
    """Domain event extracted from a sequence of observations."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    event_type: EventType
    timestamp: str
    start_time: str
    end_time: str
    duration_seconds: float = Field(ge=0.0)
    zone: str
    entity_label: str
    entity_signature: str = ""
    frame_ids: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class Alert(BaseModel):
    """Deterministic security alert raised by a rule."""

    model_config = ConfigDict(frozen=True)

    alert_id: str
    rule_id: str
    severity: Severity
    message: str
    ts: str
    zone: str
    entity_id: Optional[str] = None
    frame_ids: list[str] = Field(default_factory=list)
    recommendation: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
