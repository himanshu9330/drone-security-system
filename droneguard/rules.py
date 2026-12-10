"""Deterministic security rule engine in plain Python (no LLM decisions)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from droneguard.config import RulesConfig, ZonesConfig
from droneguard.context import IncidentContext, SuppressedAlertRecord, is_probable_responder
from droneguard.events import EngineUpdate, entity_key_for_object
from droneguard.schema import Alert, Observation, ObservedObject, Severity
from droneguard.timeutil import fmt_hhmm, is_night
from droneguard.zones import is_restricted


_VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle"}


@dataclass
class RuleState:
    """Internal deduplication, hysteresis, and incident state for RuleEngine."""

    alert_counter: int = 0
    night_person_entities: set[str] = field(default_factory=set)
    loitering_presences: set[str] = field(default_factory=set)
    restricted_presences: set[str] = field(default_factory=set)
    battery_low_armed: bool = True
    altitude_armed: bool = True
    hazard_window: list[tuple[str, str, float]] = field(default_factory=list)
    hazard_armed: bool = True
    clear_streak: int = 0
    incident: IncidentContext = field(default_factory=IncidentContext)
    responder_alerted: set[str] = field(default_factory=set)
    summary_emitted: bool = False


def zone_display_name(zone_name: str, zones_cfg: ZonesConfig) -> str:
    """Return human-readable display_name for a zone, falling back to space-separated name."""
    for zone in zones_cfg.zones:
        if zone.name == zone_name:
            return zone.display_name
    return zone_name.replace("_", " ")


def _next_alert(
    state: RuleState,
    rule_id: str,
    severity: Severity,
    message: str,
    ts: str,
    zone: str,
    entity_id: Optional[str],
    frame_ids: list[str],
    recommendation: str = "",
    details: Optional[dict[str, Any]] = None,
) -> Alert:
    state.alert_counter += 1
    alert_id = f"A-{rule_id}-{ts}-{state.alert_counter:03d}"
    return Alert(
        alert_id=alert_id,
        rule_id=rule_id,
        severity=severity,
        message=message,
        ts=ts,
        zone=zone,
        entity_id=entity_id,
        frame_ids=frame_ids,
        recommendation=recommendation,
        details=details or {},
    )


def _find_object_for_entity(obs: Observation, entity_id: Optional[str]) -> Optional[ObservedObject]:
    if entity_id is None:
        return None
    for obj in obs.objects:
        if entity_key_for_object(obj) == entity_id:
            return obj
    return None


def eval_fire_smoke_hazard(
    obs: Observation,
    updates: list[EngineUpdate],
    rules_cfg: RulesConfig,
    zones_cfg: ZonesConfig,
    state: RuleState,
) -> list[Alert]:
    """Fire/smoke hazard rule: 2 of last 3 frames OR single high-confidence frame; re-arm after 5 clear frames."""
    h_cfg = rules_cfg.fire_smoke_hazard
    hazards = [o for o in obs.objects if o.label in {"fire", "smoke"}]
    max_conf = max((h.confidence for h in hazards), default=0.0)
    hz_zone = hazards[0].zone if hazards else "unknown"

    state.hazard_window.append((obs.frame_id, hz_zone, max_conf))
    if len(state.hazard_window) > h_cfg.window_frames:
        state.hazard_window = state.hazard_window[-h_cfg.window_frames :]

    if hazards:
        state.clear_streak = 0
    else:
        state.clear_streak += 1
        if state.clear_streak >= h_cfg.rearm_clear_frames:
            state.hazard_armed = True
            if state.incident.active:
                state.incident.active = False
                state.incident.ended_at = obs.timestamp
        return []

    high_conf = max_conf >= h_cfg.high_confidence_threshold
    window_hits = [(fid, z) for fid, z, conf in state.hazard_window if conf > 0.0]

    if state.hazard_armed and (high_conf or len(window_hits) >= h_cfg.min_hazard_frames):
        state.hazard_armed = False
        state.incident.active = True
        state.incident.type = "fire_smoke"
        state.incident.started_at = obs.timestamp
        state.incident.ended_at = None

        severity = rules_cfg.severities.get("fire_smoke_hazard", "critical")
        hhmm = fmt_hhmm(obs.timestamp)
        return [
            _next_alert(
                state,
                rule_id="fire_smoke_hazard",
                severity=severity,
                message=f"Fire or smoke detected, {hhmm}.",
                ts=obs.timestamp,
                zone=hz_zone,
                entity_id=None,
                frame_ids=[fid for fid, _ in window_hits],
                recommendation=(
                    "Notify emergency services; keep the drone at a safe distance and altitude."
                ),
                details={"max_confidence": max_conf},
            )
        ]
    return []


def eval_night_person(
    obs: Observation,
    updates: list[EngineUpdate],
    rules_cfg: RulesConfig,
    zones_cfg: ZonesConfig,
    state: RuleState,
) -> list[Alert]:
    """Rule 1: Person seen in any zone during night hours (once per entity per session)."""
    if not is_night(obs.timestamp, rules_cfg.night_hours.start, rules_cfg.night_hours.end):
        return []

    alerts: list[Alert] = []
    severity = rules_cfg.severities.get("night_person", "high")
    hhmm = fmt_hhmm(obs.timestamp)

    for obj in obs.objects:
        if obj.label != "person":
            continue
        entity_id = entity_key_for_object(obj)
        if entity_id in state.night_person_entities:
            continue
        state.night_person_entities.add(entity_id)
        z_disp = zone_display_name(obj.zone, zones_cfg)
        msg = f"Person detected at {z_disp} during night hours, {hhmm}."
        alerts.append(
            _next_alert(
                state,
                rule_id="night_person",
                severity=severity,
                message=msg,
                ts=obs.timestamp,
                zone=obj.zone,
                entity_id=entity_id,
                frame_ids=[obs.frame_id],
                recommendation="Verify if authorized personnel are expected; monitor movement.",
                details={"label": obj.label},
            )
        )
    return alerts


def eval_loitering(
    obs: Observation,
    updates: list[EngineUpdate],
    rules_cfg: RulesConfig,
    zones_cfg: ZonesConfig,
    state: RuleState,
) -> list[Alert]:
    """Rule 2: Open presence of configured label with dwell_s >= dwell_seconds."""
    alerts: list[Alert] = []
    threshold = rules_cfg.loitering.dwell_seconds
    allowed_labels = set(rules_cfg.loitering.labels)
    night = is_night(obs.timestamp, rules_cfg.night_hours.start, rules_cfg.night_hours.end)
    severity: Severity = "high" if night else "medium"
    hhmm = fmt_hhmm(obs.timestamp)

    for upd in updates:
        if upd.update_type not in {"presence_started", "presence_updated"}:
            continue
        if upd.label not in allowed_labels:
            continue
        if upd.dwell_s < threshold:
            continue
        if upd.event_id in state.loitering_presences:
            continue
        state.loitering_presences.add(upd.event_id)
        z_disp = zone_display_name(upd.zone, zones_cfg)
        subject = "Person" if upd.label == "person" else upd.label.capitalize()
        msg = f"{subject} loitering at {z_disp}, {hhmm}."
        alerts.append(
            _next_alert(
                state,
                rule_id="loitering",
                severity=severity,
                message=msg,
                ts=obs.timestamp,
                zone=upd.zone,
                entity_id=upd.entity_id,
                frame_ids=list(upd.frame_ids),
                recommendation="Keep camera focused on the zone and dispatch security check if unrecognized.",
                details={"dwell_s": upd.dwell_s, "event_id": upd.event_id},
            )
        )
    return alerts


def eval_restricted_zone(
    obs: Observation,
    updates: list[EngineUpdate],
    rules_cfg: RulesConfig,
    zones_cfg: ZonesConfig,
    state: RuleState,
) -> list[Alert]:
    """Rule 3: Configured labels in a restricted zone for >= min_frames consecutive frames."""
    alerts: list[Alert] = []
    base_severity: Severity = rules_cfg.severities.get("restricted_zone", "critical")
    hhmm = fmt_hhmm(obs.timestamp)
    monitored = {lbl.lower() for lbl in rules_cfg.restricted_zone.labels}
    min_frames = rules_cfg.restricted_zone.min_frames

    for upd in updates:
        if upd.update_type not in {"presence_started", "presence_updated"}:
            continue
        if upd.label.lower() not in monitored:
            continue
        if not is_restricted(upd.zone, zones_cfg):
            continue
        if upd.entity_id in state.incident.responder_entities:
            state.incident.suppressed_alerts.append(
                SuppressedAlertRecord(
                    rule_id="restricted_zone",
                    entity_id=upd.entity_id,
                    ts=obs.timestamp,
                    reason="probable_responder_during_active_incident",
                )
            )
            continue
        if len(upd.frame_ids) < min_frames:
            continue
        if upd.event_id in state.restricted_presences:
            continue
        state.restricted_presences.add(upd.event_id)
        z_disp = zone_display_name(upd.zone, zones_cfg)
        obj = _find_object_for_entity(obs, upd.entity_id)
        subject = obj.display_name() if obj is not None else upd.label.capitalize()

        # Rule: During an active fire/smoke incident with probable responders on site,
        # people in a restricted zone still alert, but severity is downgraded from critical to high.
        severity: Severity = (
            "high"
            if (state.incident.active and state.incident.responder_entities and upd.label == "person")
            else base_severity
        )
        msg = f"{subject} in restricted zone {z_disp}, {hhmm}."
        alerts.append(
            _next_alert(
                state,
                rule_id="restricted_zone",
                severity=severity,
                message=msg,
                ts=obs.timestamp,
                zone=upd.zone,
                entity_id=upd.entity_id,
                frame_ids=list(upd.frame_ids),
                recommendation="Inspect restricted zone feed and verify authorization immediately.",
                details={"event_id": upd.event_id, "label": upd.label, "display_name": subject},
            )
        )
    return alerts


def eval_low_battery(
    obs: Observation,
    updates: list[EngineUpdate],
    rules_cfg: RulesConfig,
    zones_cfg: ZonesConfig,
    state: RuleState,
) -> list[Alert]:
    """Rule 4: Telemetry battery_pct < battery_low_pct, re-arming at >= battery_rearm_pct."""
    if obs.telemetry is None:
        return []

    pct = obs.telemetry.battery_pct
    if pct >= rules_cfg.battery_rearm_pct:
        state.battery_low_armed = True
        return []

    if pct < rules_cfg.battery_low_pct and state.battery_low_armed:
        state.battery_low_armed = False
        severity = rules_cfg.severities.get("low_battery", "medium")
        hhmm = fmt_hhmm(obs.timestamp)
        msg = f"Drone battery low ({pct:g}%), {hhmm}."
        return [
            _next_alert(
                state,
                rule_id="low_battery",
                severity=severity,
                message=msg,
                ts=obs.timestamp,
                zone=obs.telemetry.location,
                entity_id=None,
                frame_ids=[obs.frame_id],
                recommendation="Command drone to return to dock for recharging.",
                details={"battery_pct": pct},
            )
        ]
    return []


def eval_altitude_violation(
    obs: Observation,
    updates: list[EngineUpdate],
    rules_cfg: RulesConfig,
    zones_cfg: ZonesConfig,
    state: RuleState,
) -> list[Alert]:
    """Rule 5: Telemetry altitude_m outside [min_m, max_m], re-arming inside range."""
    if obs.telemetry is None:
        return []

    alt = obs.telemetry.altitude_m
    min_m = rules_cfg.altitude.min_m
    max_m = rules_cfg.altitude.max_m

    if min_m <= alt <= max_m:
        state.altitude_armed = True
        return []

    if state.altitude_armed:
        state.altitude_armed = False
        severity = rules_cfg.severities.get("altitude_violation", "medium")
        hhmm = fmt_hhmm(obs.timestamp)
        msg = f"Drone altitude {alt:g} m outside limits ({min_m:g}-{max_m:g} m), {hhmm}."
        return [
            _next_alert(
                state,
                rule_id="altitude_violation",
                severity=severity,
                message=msg,
                ts=obs.timestamp,
                zone=obs.telemetry.location,
                entity_id=None,
                frame_ids=[obs.frame_id],
                recommendation="Adjust drone altitude back within configured operational limits.",
                details={"altitude_m": alt, "min_m": min_m, "max_m": max_m},
            )
        ]
    return []


def eval_repeated_vehicle_entry(
    obs: Observation,
    updates: list[EngineUpdate],
    rules_cfg: RulesConfig,
    zones_cfg: ZonesConfig,
    state: RuleState,
) -> list[Alert]:
    """Rule 6: Vehicle entry_count >= min_visits fires at each new count (2, 3, ...)."""
    alerts: list[Alert] = []
    min_visits = rules_cfg.repeated_entry.min_visits
    allowed = set(rules_cfg.repeated_entry.labels)
    severity = rules_cfg.severities.get("repeated_vehicle_entry", "medium")
    hhmm = fmt_hhmm(obs.timestamp)

    for upd in updates:
        if upd.update_type != "entry_counted":
            continue
        if upd.label not in allowed:
            continue
        if upd.entity_id in state.incident.responder_entities:
            state.incident.suppressed_alerts.append(
                SuppressedAlertRecord(
                    rule_id="repeated_vehicle_entry",
                    entity_id=upd.entity_id,
                    ts=obs.timestamp,
                    reason="probable_responder_during_active_incident",
                )
            )
            continue
        if upd.entry_count < min_visits:
            continue

        obj = _find_object_for_entity(obs, upd.entity_id)
        name = obj.display_name() if obj is not None else upd.label.capitalize()
        z_disp = zone_display_name(upd.zone, zones_cfg)
        msg = f"{name} entered {z_disp} {upd.entry_count} times, {hhmm}."
        alerts.append(
            _next_alert(
                state,
                rule_id="repeated_vehicle_entry",
                severity=severity,
                message=msg,
                ts=obs.timestamp,
                zone=upd.zone,
                entity_id=upd.entity_id,
                frame_ids=list(upd.frame_ids),
                recommendation="Review gate logs for recurring vehicle visits.",
                details={"entry_count": upd.entry_count},
            )
        )
    return alerts


def _evaluate_probable_responders(
    obs: Observation,
    rules_cfg: RulesConfig,
    state: RuleState,
) -> list[Alert]:
    """Tag probable emergency responders during an active incident and emit info alerts."""
    if not state.incident.active:
        return []

    alerts: list[Alert] = []
    hhmm = fmt_hhmm(obs.timestamp)
    severity = rules_cfg.severities.get("probable_responder", "low")

    for obj in obs.objects:
        if obj.role == "probable_responder" or is_probable_responder(
            obj, state.incident, obs.scene_description
        ):
            ent_id = entity_key_for_object(obj)
            state.incident.responder_entities.add(ent_id)
            if ent_id not in state.responder_alerted:
                state.responder_alerted.add(ent_id)
                alerts.append(
                    _next_alert(
                        state,
                        rule_id="probable_responder",
                        severity=severity,
                        message=f"Probable emergency vehicle on site, {hhmm}.",
                        ts=obs.timestamp,
                        zone=obj.zone,
                        entity_id=ent_id,
                        frame_ids=[obs.frame_id],
                        recommendation="Keep airspace clear for emergency responders.",
                        details={"role": "probable_responder"},
                    )
                )

    if state.incident.responder_entities and not state.summary_emitted:
        state.summary_emitted = True
        n_veh = sum(1 for o in obs.objects if o.label in _VEHICLE_LABELS)
        n_ppl = sum(1 for o in obs.objects if o.label == "person")
        alerts.append(
            _next_alert(
                state,
                rule_id="probable_responder",
                severity=severity,
                message=f"Emergency response in progress: {n_veh} vehicles, {n_ppl} people.",
                ts=obs.timestamp,
                zone=obs.objects[0].zone if obs.objects else "unknown",
                entity_id=None,
                frame_ids=[obs.frame_id],
                recommendation="Continue monitoring incident perimeter from safe altitude.",
                details={"vehicles": n_veh, "people": n_ppl},
            )
        )

    return alerts


RuleFn = Callable[
    [Observation, list[EngineUpdate], RulesConfig, ZonesConfig, RuleState],
    list[Alert],
]

RULE_REGISTRY: list[tuple[str, RuleFn]] = [
    ("fire_smoke_hazard", eval_fire_smoke_hazard),
    ("night_person", eval_night_person),
    ("loitering", eval_loitering),
    ("restricted_zone", eval_restricted_zone),
    ("low_battery", eval_low_battery),
    ("altitude_violation", eval_altitude_violation),
    ("repeated_vehicle_entry", eval_repeated_vehicle_entry),
]


class RuleEngine:
    """Deterministic rule evaluator maintaining per-session deduplication and incident state."""

    def __init__(self, rules_config: RulesConfig, zones_config: ZonesConfig) -> None:
        self.rules_config = rules_config
        self.zones_config = zones_config
        self.state = RuleState()

    def evaluate(self, observation: Observation, updates: list[EngineUpdate]) -> list[Alert]:
        """Evaluate all registered rules deterministically for one observation."""
        raised: list[Alert] = []
        # 1. Evaluate fire/smoke hazard first so incident context is up-to-date
        raised.extend(
            eval_fire_smoke_hazard(
                observation, updates, self.rules_config, self.zones_config, self.state
            )
        )
        # 2. Tag probable responders & emit info-level responder notices
        raised.extend(_evaluate_probable_responders(observation, self.rules_config, self.state))
        # 3. Evaluate remaining security & telemetry rules
        for rule_id, rule_fn in RULE_REGISTRY:
            if rule_id == "fire_smoke_hazard":
                continue
            raised.extend(
                rule_fn(
                    observation,
                    updates,
                    self.rules_config,
                    self.zones_config,
                    self.state,
                )
            )
        return raised
