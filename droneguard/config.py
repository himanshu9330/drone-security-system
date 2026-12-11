"""Typed configuration models and YAML loaders for DroneGuard."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from droneguard.schema import Severity


class ConfigError(ValueError):
    """Raised when a YAML configuration file fails validation."""


class ZoneDefinition(BaseModel):
    """Configured property zone."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    display_name: str
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    restricted: bool = False
    ignore: bool = False
    polygon: Optional[list[tuple[float, float]]] = None


class ZonesConfig(BaseModel):
    """Typed zones configuration loaded from config/zones.yaml."""

    model_config = ConfigDict(extra="forbid")

    zones: list[ZoneDefinition] = Field(default_factory=list)

    def zone_names(self) -> set[str]:
        return {z.name for z in self.zones}

    def restricted_zone_names(self) -> set[str]:
        return {z.name for z in self.zones if z.restricted}

    def ignored_zone_names(self) -> set[str]:
        return {z.name for z in self.zones if z.ignore}


class NightHoursConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: str
    end: str


class LoiteringConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dwell_seconds: float = Field(ge=0.0)
    labels: list[str] = Field(default_factory=lambda: ["person"])


class PersonNearVehicleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dwell_seconds: float = Field(default=3.0, ge=0.0)
    labels: list[str] = Field(default_factory=lambda: ["person"])


class FireSmokeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm_frames: int = Field(default=2, ge=1)
    rearm_clear_frames: int = Field(default=3, ge=1)


class RestrictedZoneConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    labels: list[str] = Field(default_factory=lambda: ["person"])
    min_frames: int = Field(default=2, ge=1)


class FireSmokeHazardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_frames: int = Field(default=3, ge=1)
    min_hazard_frames: int = Field(default=2, ge=1)
    high_confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    rearm_clear_frames: int = Field(default=5, ge=1)


class HazardHeuristicConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flame_min_fraction: float = Field(default=0.04, ge=0.0, le=1.0)
    flame_max_hue: float = Field(default=28.0, ge=0.0, le=360.0)
    flame_min_sat: float = Field(default=0.65, ge=0.0, le=1.0)
    flame_min_val: float = Field(default=0.75, ge=0.0, le=1.0)
    smoke_min_fraction: float = Field(default=0.25, ge=0.0, le=1.0)
    smoke_max_sat: float = Field(default=0.18, ge=0.0, le=1.0)
    smoke_min_val: float = Field(default=0.35, ge=0.0, le=1.0)
    smoke_max_val: float = Field(default=0.85, ge=0.0, le=1.0)
    max_confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class DetectionFilterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_conf: float = Field(default=0.35, ge=0.0, le=1.0)
    min_box_area_frac: float = Field(default=0.0005, ge=0.0, le=1.0)
    class_blocklist_zones: dict[str, list[str]] = Field(default_factory=dict)


class AltitudeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_m: float = Field(ge=0.0)
    max_m: float = Field(gt=0.0)


class RepeatedEntryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_visits: int = Field(ge=2)
    labels: list[str] = Field(default_factory=lambda: ["car", "truck", "bus", "motorcycle"])


class EntityMergeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    labels: list[str] = Field(default_factory=list)
    gap_seconds: float = Field(default=0.0, ge=0.0)


class RulesConfig(BaseModel):
    """Typed rules configuration loaded from config/rules.yaml."""

    model_config = ConfigDict(extra="forbid")

    night_hours: NightHoursConfig
    presence_gap_seconds: float = Field(ge=0.0)
    entity_merge: EntityMergeConfig = Field(default_factory=EntityMergeConfig)
    alert_cooldown_seconds: float = Field(default=0.0, ge=0.0)
    entry_zones: list[str] = Field(default_factory=list)
    loitering: LoiteringConfig
    person_near_vehicle: PersonNearVehicleConfig = Field(default_factory=PersonNearVehicleConfig)
    fire_smoke: FireSmokeConfig = Field(default_factory=FireSmokeConfig)
    restricted_zone: RestrictedZoneConfig = Field(default_factory=RestrictedZoneConfig)
    fire_smoke_hazard: FireSmokeHazardConfig = Field(default_factory=FireSmokeHazardConfig)
    hazard_heuristic: HazardHeuristicConfig = Field(default_factory=HazardHeuristicConfig)
    detection: DetectionFilterConfig = Field(default_factory=DetectionFilterConfig)
    battery_low_pct: float = Field(ge=0.0, le=100.0)
    battery_rearm_pct: float = Field(ge=0.0, le=100.0)
    altitude: AltitudeConfig
    repeated_entry: RepeatedEntryConfig
    severities: dict[str, Severity] = Field(default_factory=dict)
    recommendations: dict[str, str] = Field(default_factory=dict)


def get_project_root() -> Path:
    """Return the repository root directory relative to this module."""
    return Path(__file__).resolve().parent.parent


def default_config_dir() -> Path:
    """Return the default config directory."""
    return get_project_root() / "config"


def _format_validation_error(exc: ValidationError, source: Path) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ())) or "<root>"
        msg = err.get("msg", "invalid value")
        parts.append(f"{loc}: {msg}")
    return f"Invalid config in {source.name}: " + "; ".join(parts)


def load_zones_config(path: Optional[Path | str] = None) -> ZonesConfig:
    """Load and validate zones configuration from YAML."""
    cfg_path = Path(path) if path is not None else default_config_dir() / "zones.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ConfigError(f"Invalid config in {cfg_path.name}: root must be a mapping")
    try:
        return ZonesConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc, cfg_path)) from exc


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_rules(
    base_path: Optional[Path | str] = None,
    override_path: Optional[Path | str] = None,
) -> RulesConfig:
    """Load rules.yaml and optionally deep-merge an override YAML file on top."""
    cfg_path = Path(base_path) if base_path is not None else default_config_dir() / "rules.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ConfigError(f"Invalid config in {cfg_path.name}: root must be a mapping")

    source_for_err = cfg_path
    if override_path is not None:
        ov_path = Path(override_path)
        with ov_path.open("r", encoding="utf-8") as fh:
            ov_raw = yaml.safe_load(fh)
        if not isinstance(ov_raw, dict):
            raise ConfigError(f"Invalid config in {ov_path.name}: root must be a mapping")
        raw = _deep_merge(raw, ov_raw)
        source_for_err = ov_path

    try:
        return RulesConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc, source_for_err)) from exc


def load_rules_config(path: Optional[Path | str] = None) -> RulesConfig:
    """Load and validate rules configuration from YAML."""
    return load_rules(base_path=path)
