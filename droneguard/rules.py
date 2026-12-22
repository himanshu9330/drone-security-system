"""Deterministic security rule engine in plain Python (no LLM decisions)."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Optional

from droneguard.config import RulesConfig, ZonesConfig
from droneguard.context import IncidentContext, SuppressedAlertRecord, is_probable_responder
from droneguard.events import EngineUpdate, entity_key_for_object
from droneguard.schema import Alert, Observation, ObservedObject, Severity
from droneguard.timeutil import fmt_hhmm, is_night, seconds_between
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
    hazard_streak_frames: list[str] = field(default_factory=list)
    hazard_armed: bool = True
    clear_streak: int = 0
    near_vehicle_episodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    incident: IncidentContext = field(default_factory=IncidentContext)
    responder_alerted: set[str] = field(default_factory=set)
    summary_emitted: bool = False
    last_alert_ts: dict[tuple[str, Optional[str]], str] = field(default_factory=dict)


def zone_display_name(zone_name: str, zones_cfg: ZonesConfig) -> str:
    """Return human-readable display_name for a zone, falling back to 'monitored area'."""
    cleaned = (zone_name or "").strip()
    if not cleaned or cleaned.lower() == "unknown":
        return "monitored area"
    for zone in zones_cfg.zones:
        if zone.name == cleaned:
            return zone.display_name
    return cleaned.replace("_", " ")


class _SafeDict(dict):
    """Dict returning '' for missing format placeholders."""

    def __missing__(self, key: str) -> str:
        return ""


def _render_recommendation(
    alert: Alert,
    rules_cfg: RulesConfig,
    zones_cfg: ZonesConfig,
) -> str:
    tmpl = rules_cfg.recommendations.get(alert.rule_id, "")
    if not tmpl:
        return alert.recommendation
    first_frame = alert.frame_ids[0] if alert.frame_ids else ""
    last_frame = alert.frame_ids[-1] if alert.frame_ids else first_frame
    ctx = _SafeDict(
        zone=zone_display_name(alert.zone, zones_cfg),
        time=fmt_hhmm(alert.ts),
        first_frame=first_frame,
        last_frame=last_frame,
    )
    rendered = tmpl.format_map(ctx)
    if first_frame and first_frame == last_frame:
        rendered = rendered.replace(f"frames {first_frame}-{last_frame}", f"frame {first_frame}")
        rendered = rendered.replace(f"{first_frame}-{last_frame}", first_frame)
    elif first_frame and last_frame and first_frame != last_frame:
        rendered = rendered.replace(f"{first_frame}-{last_frame}", f"{first_frame}–{last_frame}")
    return rendered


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
    """Fire/smoke hazard rule: confirm_frames consecutive observations; re-arm after rearm_clear_frames."""
    fs_cfg = rules_cfg.fire_smoke
    is_fog = "hazard_downgraded_fog" in obs.warnings
    flag = bool(obs.hazard_fire_smoke) and not is_fog

    if not flag:
        state.hazard_streak_frames.clear()
        state.clear_streak += 1
        if state.clear_streak >= fs_cfg.rearm_clear_frames:
            state.hazard_armed = True
            if state.incident.active:
                state.incident.active = False
                state.incident.ended_at = obs.timestamp
        return []

    state.clear_streak = 0
    state.hazard_streak_frames.append(obs.frame_id)

    if state.hazard_armed and len(state.hazard_streak_frames) >= fs_cfg.confirm_frames:
        state.hazard_armed = False
        state.incident.active = True
        state.incident.type = "fire_smoke"
        state.incident.started_at = obs.timestamp
        state.incident.ended_at = None

        severity = rules_cfg.severities.get("fire_smoke_hazard", "critical")
        hhmm = fmt_hhmm(obs.timestamp)
        zone = obs.telemetry.location if obs.telemetry else "unknown"
        return [
            _next_alert(
                state,
                rule_id="fire_smoke_hazard",
                severity=severity,
                message=f"Fire or smoke detected, {hhmm}.",
                ts=obs.timestamp,
                zone=zone,
                entity_id=None,
                frame_ids=list(state.hazard_streak_frames),
            )
        ]

    if state.hazard_armed and "unconfirmed_hazard" not in obs.warnings:
        obs.warnings.append("unconfirmed_hazard")
    return []


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def _tampering_signals(obj: ObservedObject) -> tuple[bool, bool, bool]:
    """Return (is_tampering, mentions_door, is_property_atm) from structured object interaction/posture/tools."""
    inter = (obj.interacting_with or "").strip().lower()
    contact = (obj.body_part_contact or "").strip().lower()
    items = " ".join(obj.carried_items).lower()
    desc = (obj.description or "").strip().lower()
    ic_blob = f"{inter} {contact}".strip()
    combined = f"{ic_blob} {items} {desc}".strip()
    mentions_door = _has_word(ic_blob, ("door", "handle", "window", "trunk", "car_door", "hand_on_door"))
    mentions_vehicle = mentions_door or _has_word(ic_blob, ("car", "vehicle", "truck"))
    crouching = (obj.posture or "").strip().lower() in {"crouching", "kneeling", "bending"} or (
        (obj.activity or "").strip().lower() in {"crouching", "bending"}
    )
    property_tamper = _has_word(
        combined, ("crowbar", "pry", "prying", "atm", "safe", "kiosk", "bolt_cutter", "bolt cutter")
    )
    is_tampering = bool(property_tamper or (obj.adjacent_to_vehicle and (mentions_vehicle or crouching)))
    return is_tampering, mentions_door, property_tamper


def eval_person_near_vehicle(
    obs: Observation,
    updates: list[EngineUpdate],
    rules_cfg: RulesConfig,
    zones_cfg: ZonesConfig,
    state: RuleState,
) -> list[Alert]:
    """Person adjacent to a vehicle for >= dwell_seconds fires once per episode (critical if tampering)."""
    pv_cfg = rules_cfg.person_near_vehicle
    gap = rules_cfg.presence_gap_seconds

    # Reset stale episodes that exceeded presence_gap_seconds
    stale = [
        eid
        for eid, ep in state.near_vehicle_episodes.items()
        if seconds_between(ep["last_ts"], obs.timestamp) > gap
    ]
    for eid in stale:
        del state.near_vehicle_episodes[eid]

    # Map (label, zone) -> entity_id from EventEngine updates so entity_merge stays aligned
    upd_entity_by_lz: dict[tuple[str, str], str] = {
        (u.label, u.zone): u.entity_id
        for u in updates
        if u.update_type in {"presence_started", "presence_updated"}
    }

    alerts: list[Alert] = []
    night = is_night(obs.timestamp, rules_cfg.night_hours.start, rules_cfg.night_hours.end)
    severity: Severity = "high" if night else "medium"
    hhmm = fmt_hhmm(obs.timestamp)
    allowed = {lbl.lower() for lbl in pv_cfg.labels}

    for obj in obs.objects:
        is_tamper, has_door, is_prop = _tampering_signals(obj)
        if obj.label.lower() not in allowed or (not obj.adjacent_to_vehicle and not is_prop):
            continue
        eid = upd_entity_by_lz.get((obj.label, obj.zone)) or entity_key_for_object(obj)
        subject = obj.display_name()
        ep = state.near_vehicle_episodes.get(eid)
        if ep is None:
            ep = {
                "first_ts": obs.timestamp,
                "last_ts": obs.timestamp,
                "frame_ids": [obs.frame_id],
                "fired": False,
                "fired_tampering": False,
                "zone": obj.zone,
                "tampering": is_tamper,
                "tamper_frames": 1 if is_tamper else 0,
                "door": has_door,
                "prop": is_prop,
                "crouching": (obj.posture or obj.activity or "").lower() in {"crouching", "kneeling"},
                "subject": subject,
            }
            state.near_vehicle_episodes[eid] = ep
        else:
            ep["last_ts"] = obs.timestamp
            if obj.zone and obj.zone != "unknown":
                ep["zone"] = obj.zone
            if obs.frame_id not in ep["frame_ids"]:
                ep["frame_ids"].append(obs.frame_id)
            ep["tampering"] = ep["tampering"] or is_tamper
            if is_tamper:
                ep["tamper_frames"] = int(ep.get("tamper_frames", 0)) + 1
            ep["door"] = ep["door"] or has_door
            ep["prop"] = ep.get("prop", False) or is_prop
            if (obj.posture or obj.activity or "").lower() in {"crouching", "kneeling"}:
                ep["crouching"] = True
            if len(subject) > len(ep["subject"]):
                ep["subject"] = subject

        dwell = seconds_between(ep["first_ts"], ep["last_ts"])
        if (
            ep["tampering"]
            and int(ep.get("tamper_frames", 0)) >= 2
            and dwell >= pv_cfg.dwell_seconds
            and not ep["fired_tampering"]
        ):
            ep["fired_tampering"] = True
            ep["fired"] = True
            z_disp = zone_display_name(ep["zone"], zones_cfg)
            if not z_disp or z_disp.lower() == "unknown":
                z_disp = "parked vehicle area"
            prefix = "Possible property/ATM tampering" if ep.get("prop") else "Possible vehicle tampering"
            action_desc = "prying/tampering" if ep.get("prop") else (
                "crouching at parked car door" if (ep["crouching"] and ep["door"]) else (
                    "interacting with parked car door" if ep["door"] else "crouching at parked vehicle"
                )
            )
            t_start = ep["first_ts"][11:19]
            t_end = obs.timestamp[11:19]
            t_span = t_start if t_start == t_end else f"{t_start}-{t_end}"
            tamper_sev: Severity = (
                rules_cfg.severities.get("vehicle_tampering", "critical") if night else "high"
            )
            alerts.append(
                _next_alert(
                    state,
                    rule_id="vehicle_tampering",
                    severity=tamper_sev,
                    message=f"{prefix}: {ep['subject']} {action_desc} in {z_disp}, {t_span}.",
                    ts=obs.timestamp,
                    zone=ep["zone"],
                    entity_id=eid,
                    frame_ids=list(ep["frame_ids"]),
                    details={"dwell_s": dwell, "door_contact": ep["door"], "crouching": ep["crouching"]},
                )
            )
        elif dwell >= pv_cfg.dwell_seconds and not ep["fired"]:
            ep["fired"] = True
            alerts.append(
                _next_alert(
                    state,
                    rule_id="person_near_vehicle",
                    severity=severity,
                    message=f"Person lingering at parked vehicle, {hhmm}.",
                    ts=obs.timestamp,
                    zone=ep["zone"],
                    entity_id=eid,
                    frame_ids=list(ep["frame_ids"]),
                    details={"dwell_s": dwell},
                )
            )
    return alerts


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
    ("person_near_vehicle", eval_person_near_vehicle),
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

        cooldown = self.rules_config.alert_cooldown_seconds
        kept: list[Alert] = []
        for al in raised:
            if (
                cooldown > 0
                and al.rule_id not in {"low_battery", "altitude_violation"}
            ):
                key = (al.rule_id, al.entity_id)
                prev_ts = self.state.last_alert_ts.get(key)
                if prev_ts is not None and seconds_between(prev_ts, al.ts) < cooldown:
                    continue
                self.state.last_alert_ts[key] = al.ts
            rec = _render_recommendation(al, self.rules_config, self.zones_config)
            if rec != al.recommendation:
                al = al.model_copy(update={"recommendation": rec})
            kept.append(al)
        return kept
