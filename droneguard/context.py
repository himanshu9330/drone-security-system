"""Incident context tracking and probable-responder classification."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field

from droneguard.schema import ObservedObject


_EMERGENCY_KEYWORDS = ("fire truck", "firetruck", "fire engine", "ambulance", "rescue", "police")
_VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle"}


class SuppressedAlertRecord(BaseModel):
    rule_id: str
    entity_id: Optional[str] = None
    ts: str
    reason: str


class IncidentContext(BaseModel):
    """Tracks whether an active fire/smoke incident is in progress."""

    active: bool = False
    type: Optional[str] = None
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    responder_entities: set[str] = Field(default_factory=set)
    suppressed_alerts: list[SuppressedAlertRecord] = Field(default_factory=list)


def is_probable_responder(
    obj: ObservedObject,
    incident: IncidentContext,
    scene_description: str = "",
    emergency_vehicles_visible: bool = False,
) -> bool:
    """Return True if a vehicle is a probable emergency responder during an active incident.

    Never claims certainty; used only to assign role='probable_responder'.
    """
    if not incident.active:
        return False
    if obj.label not in _VEHICLE_LABELS:
        return False
    if (obj.color or "").strip().lower() == "red":
        return True
    if emergency_vehicles_visible:
        return True
    desc_lower = scene_description.lower()
    return any(kw in desc_lower for kw in _EMERGENCY_KEYWORDS)
