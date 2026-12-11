"""Deterministic stateful EventEngine for entity and presence tracking."""

from __future__ import annotations

from collections import Counter
from typing import Literal, Optional
from pydantic import BaseModel, Field

from droneguard.config import RulesConfig
from droneguard.schema import Observation, ObservedObject
from droneguard.timeutil import seconds_between


EngineUpdateType = Literal[
    "presence_started",
    "presence_updated",
    "presence_closed",
    "entry_counted",
]


class EntityRecord(BaseModel):
    """Tracked entity state within a session."""

    entity_id: str
    session_id: str
    signature: str
    label: str
    color: Optional[str] = None
    color_confidence: Optional[float] = None
    make_model: Optional[str] = None
    first_seen: str
    last_seen: str
    entry_count: int = 0


class PresenceEvent(BaseModel):
    """Continuous stay of one entity in one zone."""

    event_id: str
    session_id: str
    event_type: Literal["presence"] = "presence"
    entity_id: str
    label: str
    zone: str
    start_ts: str
    end_ts: str
    dwell_s: float = 0.0
    is_entry: bool = False
    frame_ids: list[str] = Field(default_factory=list)
    summary: str = ""
    is_open: bool = True


class EngineUpdate(BaseModel):
    """Incremental update emitted by EventEngine.process() and finalize()."""

    update_type: EngineUpdateType
    ts: str
    event_id: str
    entity_id: str
    label: str
    zone: str
    dwell_s: float = 0.0
    is_entry: bool = False
    frame_ids: list[str] = Field(default_factory=list)
    entry_count: int = 0


def entity_key_for_object(obj: ObservedObject) -> str:
    """Return deterministic entity key: track:{track_id} if present, else signature()."""
    if obj.track_id is not None:
        return f"track:{obj.track_id}"
    return obj.signature()


class EventEngine:
    """Stateful, deterministic engine consuming time-ordered Observations."""

    def __init__(self, rules_cfg: RulesConfig, session_id: str = "default") -> None:
        self.rules_cfg = rules_cfg
        self.session_id = session_id
        self._last_ts: Optional[str] = None
        self._entities: dict[str, EntityRecord] = {}
        self._open_presences: dict[tuple[str, str], PresenceEvent] = {}
        self._closed_presences: list[PresenceEvent] = []
        self._event_seq = 0

    @property
    def entities(self) -> list[EntityRecord]:
        return sorted(self._entities.values(), key=lambda e: (e.first_seen, e.entity_id))

    @property
    def events(self) -> list[PresenceEvent]:
        all_events = [*self._closed_presences, *self._open_presences.values()]
        return sorted(all_events, key=lambda ev: (ev.start_ts, ev.event_id))

    def _close_presence(
        self,
        key: tuple[str, str],
        close_ts: str,
    ) -> EngineUpdate:
        presence = self._open_presences.pop(key)
        presence.is_open = False
        presence.dwell_s = seconds_between(presence.start_ts, presence.end_ts)
        self._closed_presences.append(presence)
        entity = self._entities[presence.entity_id]
        return EngineUpdate(
            update_type="presence_closed",
            ts=close_ts,
            event_id=presence.event_id,
            entity_id=presence.entity_id,
            label=presence.label,
            zone=presence.zone,
            dwell_s=presence.dwell_s,
            is_entry=presence.is_entry,
            frame_ids=list(presence.frame_ids),
            entry_count=entity.entry_count,
        )

    def _close_stale_presences(self, current_ts: str) -> list[EngineUpdate]:
        gap = self.rules_cfg.presence_gap_seconds
        stale_keys = [
            key
            for key, presence in sorted(
                self._open_presences.items(),
                key=lambda item: (item[1].start_ts, item[0][0], item[0][1]),
            )
            if seconds_between(presence.end_ts, current_ts) > gap
        ]
        return [self._close_presence(key, current_ts) for key in stale_keys]

    def _resolve_entity_id(
        self,
        obj: ObservedObject,
        obs_ts: str,
        label_count_in_frame: int,
    ) -> str:
        """Resolve entity_id with optional single-entity merge across color flicker.

        Assumptions:
        - When track_id is present, always use track:{track_id}.
        - Only merge when obj.label is in entity_merge.labels and gap_seconds > 0.
        - Only merge when the current frame has exactly ONE object of that label
          and there is exactly ONE existing entity of that label seen within gap_seconds.
        - Otherwise fall back to obj.signature().
        """
        if obj.track_id is not None:
            return f"track:{obj.track_id}"

        merge_cfg = self.rules_cfg.entity_merge
        if (
            merge_cfg.gap_seconds > 0
            and obj.label in merge_cfg.labels
            and label_count_in_frame == 1
        ):
            candidates = [
                ent
                for ent in self._entities.values()
                if ent.label == obj.label
                and 0.0 <= seconds_between(ent.last_seen, obs_ts) <= merge_cfg.gap_seconds
            ]
            if len(candidates) == 1:
                return candidates[0].entity_id

        return obj.signature()

    def process(self, obs: Observation) -> list[EngineUpdate]:
        """Process one Observation in strictly non-decreasing timestamp order."""
        if self._last_ts is not None and seconds_between(self._last_ts, obs.timestamp) < 0:
            raise ValueError(
                f"Out-of-order observation {obs.frame_id!r} at {obs.timestamp} "
                f"(previous timestamp was {self._last_ts})"
            )
        self._last_ts = obs.timestamp

        updates = self._close_stale_presences(obs.timestamp)

        label_counts = Counter(o.label for o in obs.objects)
        # Assumption: two objects with the same (entity_id, zone) in a single frame
        # represent the same entity in that zone and are coalesced into one update.
        seen_in_frame: set[tuple[str, str]] = set()
        for obj in obs.objects:
            entity_id = self._resolve_entity_id(obj, obs.timestamp, label_counts[obj.label])
            key = (entity_id, obj.zone)
            if key in seen_in_frame:
                continue
            seen_in_frame.add(key)

            entity = self._entities.get(entity_id)
            if entity is None:
                entity = EntityRecord(
                    entity_id=entity_id,
                    session_id=self.session_id,
                    signature=obj.signature(),
                    label=obj.label,
                    color=obj.color,
                    color_confidence=obj.color_confidence,
                    make_model=obj.make_model,
                    first_seen=obs.timestamp,
                    last_seen=obs.timestamp,
                    entry_count=0,
                )
                self._entities[entity_id] = entity
            else:
                entity.last_seen = obs.timestamp

            presence = self._open_presences.get(key)
            if presence is not None:
                presence.end_ts = obs.timestamp
                presence.dwell_s = seconds_between(presence.start_ts, presence.end_ts)
                if obs.frame_id not in presence.frame_ids:
                    presence.frame_ids.append(obs.frame_id)
                updates.append(
                    EngineUpdate(
                        update_type="presence_updated",
                        ts=obs.timestamp,
                        event_id=presence.event_id,
                        entity_id=entity_id,
                        label=obj.label,
                        zone=obj.zone,
                        dwell_s=presence.dwell_s,
                        is_entry=presence.is_entry,
                        frame_ids=list(presence.frame_ids),
                        entry_count=entity.entry_count,
                    )
                )
            else:
                self._event_seq += 1
                is_entry = (
                    obj.zone in self.rules_cfg.entry_zones
                    and obj.label in self.rules_cfg.repeated_entry.labels
                )
                if is_entry:
                    entity.entry_count += 1

                presence = PresenceEvent(
                    event_id=f"ev_{self._event_seq:04d}",
                    session_id=self.session_id,
                    entity_id=entity_id,
                    label=obj.label,
                    zone=obj.zone,
                    start_ts=obs.timestamp,
                    end_ts=obs.timestamp,
                    dwell_s=0.0,
                    is_entry=is_entry,
                    frame_ids=[obs.frame_id],
                    summary=f"{obj.display_name()} in {obj.zone}",
                    is_open=True,
                )
                self._open_presences[key] = presence
                updates.append(
                    EngineUpdate(
                        update_type="presence_started",
                        ts=obs.timestamp,
                        event_id=presence.event_id,
                        entity_id=entity_id,
                        label=obj.label,
                        zone=obj.zone,
                        dwell_s=0.0,
                        is_entry=is_entry,
                        frame_ids=list(presence.frame_ids),
                        entry_count=entity.entry_count,
                    )
                )
                if is_entry:
                    updates.append(
                        EngineUpdate(
                            update_type="entry_counted",
                            ts=obs.timestamp,
                            event_id=presence.event_id,
                            entity_id=entity_id,
                            label=obj.label,
                            zone=obj.zone,
                            dwell_s=0.0,
                            is_entry=True,
                            frame_ids=list(presence.frame_ids),
                            entry_count=entity.entry_count,
                        )
                    )

        return updates

    def finalize(self) -> list[EngineUpdate]:
        """Idempotently close all remaining open presences."""
        if not self._open_presences:
            return []

        open_keys = [
            key
            for key, _ in sorted(
                self._open_presences.items(),
                key=lambda item: (item[1].start_ts, item[0][0], item[0][1]),
            )
        ]
        return [
            self._close_presence(key, self._open_presences[key].end_ts)
            for key in open_keys
        ]
