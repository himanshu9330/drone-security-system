"""End-to-end deterministic ingestion pipeline for DroneGuard."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from typing import Any, Optional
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


_TAMPER_SUPPRESSED_RULES = ("night_person", "loitering", "person_near_vehicle")


def _store_alerts_with_supersede(
    conn: sqlite3.Connection,
    session_id: str,
    new_alerts: list[Alert],
    all_alerts: list[Alert],
    rules_config: Optional[RulesConfig] = None,
    zones_config: Optional[ZonesConfig] = None,
) -> None:
    """Persist new alerts; supersede lower-severity person alerts and merge repeated zone/rule alerts."""
    from droneguard.rules import _render_recommendation
    from droneguard.timeutil import fmt_hhmm, seconds_between

    cooldown = rules_config.alert_cooldown_seconds if rules_config is not None else 0
    tampered_entities = {
        a.entity_id for a in all_alerts if a.rule_id == "vehicle_tampering" and a.entity_id
    }
    for alert in new_alerts:
        if alert.rule_id in _TAMPER_SUPPRESSED_RULES and alert.entity_id in tampered_entities:
            continue
        if alert.rule_id == "vehicle_tampering" and alert.entity_id:
            tampered_entities.add(alert.entity_id)
            conn.execute(
                """
                DELETE FROM alerts
                WHERE session_id = ? AND entity_id = ?
                  AND rule_id IN ('night_person', 'loitering', 'person_near_vehicle')
                """,
                (session_id, alert.entity_id),
            )
            all_alerts[:] = [
                a
                for a in all_alerts
                if not (a.entity_id == alert.entity_id and a.rule_id in _TAMPER_SUPPRESSED_RULES)
            ]

        if (
            cooldown > 0
            and alert.rule_id in {"night_person", "loitering", "restricted_zone", "person_near_vehicle"}
        ):
            existing_idx = next(
                (
                    i
                    for i in range(len(all_alerts) - 1, -1, -1)
                    if all_alerts[i].rule_id == alert.rule_id
                    and (all_alerts[i].zone or "") == (alert.zone or "")
                    and abs(seconds_between(all_alerts[i].ts, alert.ts)) <= cooldown
                ),
                None,
            )
            if existing_idx is not None:
                prev = all_alerts[existing_idx]
                merged_frames = list(prev.frame_ids)
                for fid in alert.frame_ids:
                    if fid not in merged_frames:
                        merged_frames.append(fid)
                start_t = prev.ts.split("T")[-1][:8] if "T" in prev.ts else fmt_hhmm(prev.ts)
                end_t = alert.ts.split("T")[-1][:8] if "T" in alert.ts else fmt_hhmm(alert.ts)
                merged_msg = prev.message
                if start_t and end_t and start_t != end_t:
                    base_msg = re.sub(
                        r",?\s*\d{2}:\d{2}(?::\d{2})?(?:[–-]\d{2}:\d{2}(?::\d{2})?)?\.?$",
                        "",
                        prev.message,
                    )
                    merged_msg = f"{base_msg}, {start_t}–{end_t}."
                merged = prev.model_copy(update={"frame_ids": merged_frames, "message": merged_msg})
                if rules_config is not None and zones_config is not None:
                    merged = merged.model_copy(
                        update={"recommendation": _render_recommendation(merged, rules_config, zones_config)}
                    )
                all_alerts[existing_idx] = merged
                conn.execute(
                    "UPDATE alerts SET frame_ids_json = ?, message = ?, recommendation = ? WHERE alert_id = ?",
                    (json.dumps(merged.frame_ids), merged.message, merged.recommendation, merged.alert_id),
                )
                continue

        all_alerts.append(alert)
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


class IncrementalSessionWriter:
    """Write observations frame-by-frame to SQLite so UI can read partial results."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        rules_config: RulesConfig,
        zones_config: ZonesConfig,
    ) -> None:
        self.conn = conn
        self.session_id = session_id
        self.rules_config = rules_config
        self.zones_config = zones_config
        self.event_engine = EventEngine(rules_config, session_id=session_id)
        self.rule_engine = RuleEngine(rules_config, zones_config)
        self.log_lines: list[str] = []
        self.all_alerts: list[Alert] = []
        self.all_warnings: list[str] = []
        self.t_db_s = 0.0
        self.t_fts_s = 0.0
        self.t_track_s = 0.0
        self.t_rules_s = 0.0
        self.frames_written = 0

    def start(self, source_type: str, created_at: str, notes: str | None = None) -> None:
        reset_session(self.conn, self.session_id)
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO sessions(session_id, source_type, created_at, notes) VALUES (?, ?, ?, ?)",
                (self.session_id, source_type, created_at, notes),
            )

    def write_observation(self, obs: Observation) -> None:
        self.all_warnings.extend(obs.warnings)
        self.log_lines.extend(observation_log_lines(obs, self.zones_config))

        with transaction(self.conn):
            t0 = time.perf_counter()
            tel = obs.telemetry
            self.conn.execute(
                """
                INSERT INTO frames(
                    frame_id, session_id, ts, ts_epoch, source_type, image_path,
                    description, lat, lon, altitude_m, battery_pct, location, status, lighting, warnings
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    obs.frame_id,
                    self.session_id,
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
                    obs.lighting,
                    json.dumps(obs.warnings),
                ),
            )

            labels_tokens: list[str] = []
            for obj in obs.objects:
                ent_id = entity_key_for_object(obj)
                self.conn.execute(
                    """
                    INSERT INTO detections(
                        session_id, frame_id, label, subtype, color, make_model,
                        track_id, confidence, zone, activity, description, adjacent_to_vehicle,
                        bbox_json, entity_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.session_id,
                        obs.frame_id,
                        obj.label,
                        obj.subtype,
                        obj.color,
                        obj.make_model,
                        obj.track_id,
                        obj.confidence,
                        obj.zone,
                        obj.activity,
                        obj.description,
                        1 if obj.adjacent_to_vehicle else 0,
                        json.dumps(obj.bbox) if obj.bbox is not None else None,
                        ent_id,
                    ),
                )
                labels_tokens.append(obj.label)
                if obj.color:
                    labels_tokens.append(obj.color)
                if obj.make_model:
                    labels_tokens.append(obj.make_model)
            self.t_db_s += time.perf_counter() - t0

            t_fts0 = time.perf_counter()
            self.conn.execute(
                "INSERT INTO frames_fts(frame_id, description, labels_text) VALUES (?, ?, ?)",
                (obs.frame_id, obs.scene_description, " ".join(labels_tokens)),
            )
            self.t_fts_s += time.perf_counter() - t_fts0

            prev_warn_len = len(obs.warnings)
            t_tr0 = time.perf_counter()
            updates = self.event_engine.process(obs)
            self.t_track_s += time.perf_counter() - t_tr0

            t_ru0 = time.perf_counter()
            new_alerts = self.rule_engine.evaluate(obs, updates)
            self.t_rules_s += time.perf_counter() - t_ru0

            t_db2 = time.perf_counter()
            if len(obs.warnings) > prev_warn_len:
                self.all_warnings.extend(obs.warnings[prev_warn_len:])
                self.conn.execute(
                    "UPDATE frames SET warnings = ? WHERE session_id = ? AND frame_id = ?",
                    (json.dumps(obs.warnings), self.session_id, obs.frame_id),
                )
            _store_alerts_with_supersede(
                self.conn,
                self.session_id,
                new_alerts,
                self.all_alerts,
                rules_config=self.rules_config,
                zones_config=self.zones_config,
            )
            self.t_db_s += time.perf_counter() - t_db2
        self.frames_written += 1

    def finalize(self) -> PipelineResult:
        t_fin0 = time.perf_counter()
        self.event_engine.finalize()
        entities = self.event_engine.entities
        events = self.event_engine.events
        self.t_track_s += time.perf_counter() - t_fin0

        t_db3 = time.perf_counter()
        with transaction(self.conn):
            for ent in entities:
                self.conn.execute(
                    """
                    INSERT INTO entities(
                        entity_id, session_id, signature, label, color, color_confidence, make_model,
                        first_seen, last_seen, entry_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ent.entity_id,
                        self.session_id,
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
                self.conn.execute(
                    """
                    INSERT INTO events(
                        event_id, session_id, event_type, entity_id, label, zone,
                        start_ts, end_ts, dwell_s, is_entry, frame_ids_json, summary
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev.event_id,
                        self.session_id,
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

        stats = session_stats(self.conn, self.session_id)
        self.t_db_s += time.perf_counter() - t_db3
        print(
            f"[TIMING] entity_tracking: {self.t_track_s:.4f}s (calls={self.frames_written + 1}); "
            f"rules: {self.t_rules_s:.4f}s (calls={self.frames_written}); "
            f"db_write: {self.t_db_s:.4f}s; index_build: {self.t_fts_s:.4f}s (calls={self.frames_written})"
        )
        return PipelineResult(
            session_id=self.session_id,
            log_lines=self.log_lines,
            entities=entities,
            events=events,
            alerts=self.all_alerts,
            suppressed_alerts=[s.model_dump() for s in self.rule_engine.state.incident.suppressed_alerts],
            warnings=self.all_warnings,
            stats=stats,
        )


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
    t_db_s = 0.0
    t_fts_s = 0.0
    t_track_s = 0.0
    t_rules_s = 0.0

    for obs in sorted_obs:
        all_warnings.extend(obs.warnings)
        log_lines.extend(observation_log_lines(obs, zones_config))

        with transaction(conn):
            t0 = time.perf_counter()
            tel = obs.telemetry
            conn.execute(
                """
                INSERT INTO frames(
                    frame_id, session_id, ts, ts_epoch, source_type, image_path,
                    description, lat, lon, altitude_m, battery_pct, location, status, lighting, warnings
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    obs.lighting,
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
                        track_id, confidence, zone, activity, description, adjacent_to_vehicle,
                        bbox_json, entity_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        obj.description,
                        1 if obj.adjacent_to_vehicle else 0,
                        json.dumps(obj.bbox) if obj.bbox is not None else None,
                        ent_id,
                    ),
                )
                labels_tokens.append(obj.label)
                if obj.color:
                    labels_tokens.append(obj.color)
                if obj.make_model:
                    labels_tokens.append(obj.make_model)
            t_db_s += time.perf_counter() - t0

            t_fts0 = time.perf_counter()
            conn.execute(
                "INSERT INTO frames_fts(frame_id, description, labels_text) VALUES (?, ?, ?)",
                (obs.frame_id, obs.scene_description, " ".join(labels_tokens)),
            )
            t_fts_s += time.perf_counter() - t_fts0

            prev_warn_len = len(obs.warnings)
            t_tr0 = time.perf_counter()
            updates = event_engine.process(obs)
            t_track_s += time.perf_counter() - t_tr0

            t_ru0 = time.perf_counter()
            new_alerts = rule_engine.evaluate(obs, updates)
            t_rules_s += time.perf_counter() - t_ru0

            t_db2 = time.perf_counter()
            if len(obs.warnings) > prev_warn_len:
                all_warnings.extend(obs.warnings[prev_warn_len:])
                conn.execute(
                    "UPDATE frames SET warnings = ? WHERE session_id = ? AND frame_id = ?",
                    (json.dumps(obs.warnings), session_id, obs.frame_id),
                )
            _store_alerts_with_supersede(
                conn,
                session_id,
                new_alerts,
                all_alerts,
                rules_config=rules_config,
                zones_config=zones_config,
            )
            t_db_s += time.perf_counter() - t_db2

    t_fin0 = time.perf_counter()
    event_engine.finalize()
    entities = event_engine.entities
    events = event_engine.events
    t_track_s += time.perf_counter() - t_fin0

    t_db3 = time.perf_counter()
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
    t_db_s += time.perf_counter() - t_db3
    print(
        f"[TIMING] entity_tracking: {t_track_s:.4f}s (calls={len(sorted_obs) + 1}); "
        f"rules: {t_rules_s:.4f}s (calls={len(sorted_obs)}); "
        f"db_write: {t_db_s:.4f}s; index_build: {t_fts_s:.4f}s (calls={len(sorted_obs)})"
    )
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
