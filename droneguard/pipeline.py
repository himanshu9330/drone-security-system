"""End-to-end deterministic ingestion pipeline for DroneGuard."""

from __future__ import annotations

import json
import sqlite3
from typing import Any
from pydantic import BaseModel, Field

from droneguard.config import RulesConfig, ZonesConfig
from droneguard.db import reset_session, transaction
from droneguard.events import EntityRecord, EventEngine, PresenceEvent, entity_key_for_object
from droneguard.logfmt import observation_log_lines
from droneguard.queries import session_stats
from droneguard.rules import RuleEngine
from droneguard.schema import Alert, Observation
from droneguard.timeutil import format_ts, parse_ts


class PipelineResult(BaseModel):
    """Complete output of processing a session's observations."""

    session_id: str
    log_lines: list[str] = Field(default_factory=list)
    entities: list[EntityRecord] = Field(default_factory=list)
    events: list[PresenceEvent] = Field(default_factory=list)
    alerts: list[Alert] = Field(default_factory=list)
    suppressed_alerts: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)


def _prepare_observations(observations: list[Observation]) -> tuple[list[Observation], list[str]]:
    seen_ids: set[str] = set()
    for obs in observations:
        if obs.frame_id in seen_ids:
            raise ValueError(f"Duplicate frame_id {obs.frame_id!r} in observation stream")
        seen_ids.add(obs.frame_id)

    sorted_obs = sorted(observations, key=lambda o: (parse_ts(o.timestamp), o.frame_id))
    warnings: list[str] = []
    if [o.frame_id for o in sorted_obs] != [o.frame_id for o in observations]:
        warnings.append("Out-of-order observations were sorted by timestamp.")
    return sorted_obs, warnings


def process_observations(
    conn: sqlite3.Connection,
    session_id: str,
    observations: list[Observation],
    rules_config: RulesConfig,
    zones_config: ZonesConfig,
) -> PipelineResult:
    """Idempotently ingest observations into SQLite, extract events, and evaluate rules."""
    sorted_obs, prep_warnings = _prepare_observations(observations)

    reset_session(conn, session_id)
    source_type = sorted_obs[0].source_type if sorted_obs else "text"
    created_at = format_ts(sorted_obs[0].timestamp) if sorted_obs else "1970-01-01T00:00:00"

    with transaction(conn):
        conn.execute(
            "INSERT INTO sessions(session_id, source_type, created_at, notes) VALUES (?, ?, ?, ?)",
            (session_id, source_type, created_at, None),
        )

    event_engine = EventEngine(rules_config, session_id=session_id)
    rule_engine = RuleEngine(rules_config, zones_config)

    log_lines: list[str] = []
    all_alerts: list[Alert] = []
    all_warnings: list[str] = list(prep_warnings)

    for obs in sorted_obs:
        all_warnings.extend(obs.warnings)
        log_lines.extend(observation_log_lines(obs, zones_config))

        with transaction(conn):
            tel = obs.telemetry
            conn.execute(
                """
                INSERT INTO frames(
                    frame_id, session_id, ts, ts_epoch, source_type, image_path,
                    description, lat, lon, altitude_m, battery_pct, location, status, warnings
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    obs.frame_id,
                    session_id,
                    obs.timestamp,
                    parse_ts(obs.timestamp).timestamp(),
                    obs.source_type,
                    obs.image_path,
                    obs.scene_description,
                    tel.lat if tel else None,
                    tel.lon if tel else None,
                    tel.altitude_m if tel else None,
                    tel.battery_pct if tel else None,
                    tel.location if tel else None,
                    tel.status if tel else None,
                    json.dumps(obs.warnings),
                ),
            )

            labels_tokens: list[str] = []
            for obj in obs.objects:
                ent_id = entity_key_for_object(obj)
                conn.execute(
                    """
                    INSERT INTO detections(
                        session_id, frame_id, label, subtype, color, make_model,
                        track_id, confidence, zone, activity, bbox_json, entity_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        obs.frame_id,
                        obj.label,
                        obj.subtype,
                        obj.color,
                        obj.make_model,
                        obj.track_id,
                        obj.confidence,
                        obj.zone,
                        obj.activity,
                        json.dumps(obj.bbox) if obj.bbox is not None else None,
                        ent_id,
                    ),
                )
                labels_tokens.append(obj.label)
                if obj.color:
                    labels_tokens.append(obj.color)
                if obj.make_model:
                    labels_tokens.append(obj.make_model)

            conn.execute(
                "INSERT INTO frames_fts(frame_id, description, labels_text) VALUES (?, ?, ?)",
                (obs.frame_id, obs.scene_description, " ".join(labels_tokens)),
            )

            updates = event_engine.process(obs)
            new_alerts = rule_engine.evaluate(obs, updates)
            all_alerts.extend(new_alerts)

            for alert in new_alerts:
                conn.execute(
                    """
                    INSERT INTO alerts(
                        alert_id, session_id, rule_id, severity, message, ts,
                        zone, entity_id, frame_ids_json, recommendation, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open')
                    """,
                    (
                        alert.alert_id,
                        session_id,
                        alert.rule_id,
                        alert.severity,
                        alert.message,
                        alert.ts,
                        alert.zone,
                        alert.entity_id,
                        json.dumps(alert.frame_ids),
                        alert.recommendation,
                    ),
                )

    event_engine.finalize()
    entities = event_engine.entities
    events = event_engine.events

    with transaction(conn):
        for ent in entities:
            conn.execute(
                """
                INSERT INTO entities(
                    entity_id, session_id, signature, label, color, color_confidence, make_model,
                    first_seen, last_seen, entry_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ent.entity_id,
                    session_id,
                    ent.signature,
                    ent.label,
                    ent.color,
                    ent.color_confidence,
                    ent.make_model,
                    ent.first_seen,
                    ent.last_seen,
                    ent.entry_count,
                ),
            )
        for ev in events:
            conn.execute(
                """
                INSERT INTO events(
                    event_id, session_id, event_type, entity_id, label, zone,
                    start_ts, end_ts, dwell_s, is_entry, frame_ids_json, summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev.event_id,
                    session_id,
                    ev.event_type,
                    ev.entity_id,
                    ev.label,
                    ev.zone,
                    ev.start_ts,
                    ev.end_ts,
                    ev.dwell_s,
                    1 if ev.is_entry else 0,
                    json.dumps(ev.frame_ids),
                    ev.summary,
                ),
            )

    stats = session_stats(conn, session_id)
    return PipelineResult(
        session_id=session_id,
        log_lines=log_lines,
        entities=entities,
        events=events,
        alerts=all_alerts,
        suppressed_alerts=[s.model_dump() for s in rule_engine.state.incident.suppressed_alerts],
        warnings=all_warnings,
        stats=stats,
    )
