# DroneGuard Repository Map (Step 0 Orientation)

## a) Modules & Public Functions / Classes

| Module | Public Functions / Classes (One-Line Purpose) |
| --- | --- |
| `droneguard/__init__.py` | `__version__` — package version string (`"0.1.0"`). |
| `droneguard/schema.py` | `Telemetry`, `ObservedObject`, `Observation`, `Event`, `Alert` — Pydantic v2 domain models; `ObservedObject.signature()`, `ObservedObject.display_name()`. |
| `droneguard/config.py` | `ConfigError`, `ZoneDefinition`, `ZonesConfig`, `NightHoursConfig`, `LoiteringConfig`, `RestrictedZoneConfig`, `FireSmokeHazardConfig`, `HazardHeuristicConfig`, `DetectionFilterConfig`, `AltitudeConfig`, `RepeatedEntryConfig`, `RulesConfig`, `get_project_root()`, `default_config_dir()`, `load_zones_config()`, `load_rules_config()`. |
| `droneguard/timeutil.py` | `parse_ts()`, `format_ts()`, `fmt_hhmm()`, `is_night()`, `seconds_between()` — timezone-naive ISO timestamp helpers and midnight-wrapping night checks. |
| `droneguard/zones.py` | `load_zones()`, `resolve_zone_alias()`, `point_in_polygon()`, `zone_for_point()`, `is_restricted()` — zone alias resolution and ray-casting polygon lookup. |
| `droneguard/text_parser.py` | `parse_frame_text()`, `parse_scenario()` — deterministic rule-based parser for text-described frames and scenario JSONs. |
| `droneguard/events.py` | `EntityRecord`, `PresenceEvent`, `EngineUpdate`, `entity_key_for_object()`, `EventEngine` (`process()`, `finalize()`) — deterministic entity/presence/entry state machine. |
| `droneguard/context.py` | `SuppressedAlertRecord`, `IncidentContext`, `is_probable_responder()` — active fire/smoke incident tracking and probable-responder classification. |
| `droneguard/rules.py` | `RuleState`, `zone_display_name()`, `eval_fire_smoke_hazard()`, `eval_night_person()`, `eval_loitering()`, `eval_restricted_zone()`, `eval_low_battery()`, `eval_altitude_violation()`, `eval_repeated_vehicle_entry()`, `RULE_REGISTRY`, `RuleEngine.evaluate()` — deterministic rule evaluation. |
| `droneguard/db.py` | `SCHEMA_SQL`, `connect()`, `transaction()`, `init_schema()`, `reset_session()` — SQLite schema, parameterized connection/transaction helpers, and column migration. |
| `droneguard/queries.py` | `frames_between()`, `frames_with_object()`, `events_for_object()`, `entity_entry_counts()`, `alerts()`, `search_text()`, `object_inventory()`, `session_stats()` — read-only parameterized SQLite/FTS5 queries. |
| `droneguard/pipeline.py` | `PipelineResult`, `process_observations()` — idempotent per-frame transactional ingestion into SQLite + `EventEngine` + `RuleEngine`. |
| `droneguard/logfmt.py` | `observation_log_lines()`, `alert_line()`, `group_alerts_for_display()` — deterministic log formatting and UI alert grouping. |
| `droneguard/agent.py` | `AgentState`, `optional_llm_rephrase()`, `build_agent_graph()`, `run_agent()`, `answer_question()` — 4-node LangGraph analyst backed by `queries.py` with facts-only LLM guard. |
| `droneguard/summary.py` | `summarize_session()`, `video_summary()` — deterministic one-sentence summary with optional facts-guarded LLM rewrite. |
| `droneguard/video/colors.py` | `estimate_dominant_color()` — HSV median color estimation (upper 50% for `person`, central 50% for vehicles). |
| `droneguard/video/hazard_heuristic.py` | `detect_hazards_heuristic()` — HSV flame/smoke second-opinion detector (`confidence <= 0.5`). |
| `droneguard/video/telemetry_sim.py` | `generate_telemetry_stream()`, `nearest_telemetry()` — deterministic simulated drone telemetry generator. |
| `droneguard/video/vlm.py` | `VlmConfig`, `ModelCheck`, `VlmObject`, `VlmHazard`, `VlmResponse`, `VlmResult`, `VlmRunStats`, `clean_env_value()`, `load_dotenv_if_available()`, `load_vlm_config()`, `strip_code_fences()`, `extract_first_json_object()`, `parse_vlm_json()`, `parse_vlm_message()`, `build_user_prompt()`, `template_scene_description()`, `should_trigger_vlm_budget()`, `should_trigger_vlm()`, `encode_jpeg_base64()`, `compute_cache_key()`, `validate_model()`, `VlmClient`. |
| `droneguard/video/perception.py` | `COCO_CLASS_MAP`, `resize_max_side()`, `sample_video_frames()`, `bbox_iou()`, `bbox_center_dist()`, `generate_tiles()`, `nms_boxes()`, `merge_vlm_into_objects()`, `merge_fragmented_tracks()`, `stabilize_track_colors()`, `process_video()` — YOLO11 + ByteTrack + tiling + color/track stabilization + VLM enrichment. |
| `scripts/run_scenario.py` | `main()` — CLI to ingest a text scenario JSON into SQLite and print logs/alerts/stats. |
| `scripts/evaluate.py` | `evaluate_scenario()`, `main()` — CLI to compute precision/recall against expected alerts JSON. |
| `scripts/build_demo_db.py` | `main()` — CLI to reproducibly build `data/demo.db`. |
| `scripts/draw_zones.py` | `main()` — CLI using `cv2`/`numpy` to draw `zones.yaml` polygons onto frame 1. |
| `scripts/check_vlm.py` | `main()` — CLI to validate `OPENROUTER_MODEL` and run a synthetic/image VLM smoke check. |
| `scripts/process_video.py` | `main()` — CLI to run `perception.process_video` + `pipeline.process_observations` and write `data/run_report.json`. |
| `scripts/show_results.py` | `main()` — CLI to print LOGS, ALERTS, INDEXED FRAMES, SUMMARY, and Q&A for a DB session. |
| `scripts/verify_all.py` | `main()` — CLI running end-to-end PASS/FAIL checks across tests, scenarios, DB, and `AppTest`. |
| `app.py` | `main()` — Streamlit dashboard (Overview, Logs, Alerts, Frame explorer, Assistant, Run-my-own-scenario). |

---

## b) Video Path vs Text Mode vs Shared Core

- **Video path** (uses `ultralytics`, `cv2`, YOLO, ByteTrack, colors, tracks, hazard heuristic, or OpenRouter `vlm.py`):
  - `droneguard/video/__init__.py`
  - `droneguard/video/perception.py` (imports `ultralytics.YOLO`, `cv2`, `ByteTrack`)
  - `droneguard/video/vlm.py` (OpenRouter VLM client + cache + circuit breaker)
  - `droneguard/video/colors.py` (HSV crop color estimation)
  - `droneguard/video/hazard_heuristic.py` (HSV flame/smoke heuristic)
  - `droneguard/video/telemetry_sim.py` (simulated telemetry for video frames)
  - `scripts/process_video.py`
  - `scripts/draw_zones.py` (uses `cv2` + `numpy`)
  - `scripts/check_vlm.py`
  - `config/vlm.yaml`, `config/zones_clip1.yaml`, `config/zones_drone2.yaml`
- **Text mode**:
  - `droneguard/text_parser.py`
  - `scripts/run_scenario.py`
  - `scripts/evaluate.py`
  - `data/scenario_emergency.json`, `data/expected_emergency.json`
- **Shared core (both text and video)**:
  - `droneguard/{schema,config,timeutil,zones,events,context,rules,db,queries,pipeline,logfmt,agent,summary}.py`
  - `config/{zones,rules,rules_demo}.yaml`
  - `scripts/{build_demo_db,show_results,verify_all}.py`
  - `app.py`

---

## c) Exact Current Model Fields, Rule IDs, CLI Arguments, and SQL Schema

### `Alert` (`droneguard/schema.py`)
`alert_id: str`, `rule_id: str`, `severity: Literal["low","medium","high","critical"]`, `message: str`, `ts: str`, `zone: str`, `entity_id: Optional[str] = None`, `frame_ids: list[str]`, `recommendation: str = ""`, `details: dict[str, Any]`

### `Observation` (`droneguard/schema.py`)
`observation_id: str`, `session_id: str`, `source_type: Literal["text","video"]`, `frame_id: str`, `timestamp: str`, `camera_id: str = "drone_01"`, `objects: list[ObservedObject]`, `scene_description: str = ""`, `telemetry: Optional[Telemetry] = None`, `image_path: Optional[str] = None`, `warnings: list[str]`

### `ObservedObject` (`droneguard/schema.py`)
`label: Literal["person","car","truck","bus","motorcycle","bicycle","fire","smoke"]`, `subtype: Optional[str] = None`, `color: Optional[str] = None`, `color_confidence: Optional[float] = None`, `make_model: Optional[str] = None`, `track_id: Optional[int] = None`, `confidence: float = 1.0`, `bbox: Optional[list[float]] = None`, `zone: str = "unknown"`, `activity: Optional[str] = None`, `source: str = "text"`, `role: Optional[str] = None`

### Rule IDs (`droneguard/rules.py`)
1. `fire_smoke_hazard`
2. `probable_responder`
3. `night_person`
4. `loitering`
5. `restricted_zone`
6. `low_battery`
7. `altitude_violation`
8. `repeated_vehicle_entry`

### CLI Arguments
- `scripts/process_video.py`: `--video` (required), `--db` (default `data/demo.db`), `--session-id` (default `video_session`), `--video-start` (default `2026-12-10T12:00:00`), `--zones` (default `config/zones.yaml`), `--rules` (default `config/rules.yaml`), `--fps` (default `1.0`), `--imgsz` (default `960`), `--tile` (default `1`), `--tile-every` (default `3`), `--save-debug-frames` (default `0`), `--max-vlm-calls` (default `30`), `--no-vlm` (flag)
- `scripts/show_results.py`: `--db` (default `data/demo.db`), `--session` (required), `--all` (flag)

### SQL Tables & Columns (`droneguard/db.py`)
- `sessions`: `session_id` (PK), `source_type`, `created_at`, `notes`
- `frames`: `frame_id`, `session_id`, `ts`, `ts_epoch`, `source_type`, `image_path`, `description`, `lat`, `lon`, `altitude_m`, `battery_pct`, `location`, `status`, `warnings` — PK `(session_id, frame_id)`
- `detections`: `id` (PK), `session_id`, `frame_id`, `label`, `subtype`, `color`, `make_model`, `track_id`, `confidence`, `zone`, `activity`, `bbox_json`, `entity_id`
- `entities`: `entity_id`, `session_id`, `signature`, `label`, `color`, `color_confidence`, `make_model`, `first_seen`, `last_seen`, `entry_count` — PK `(session_id, entity_id)`
- `events`: `event_id`, `session_id`, `event_type`, `entity_id`, `label`, `zone`, `start_ts`, `end_ts`, `dwell_s`, `is_entry`, `frame_ids_json`, `summary` — PK `(session_id, event_id)`
- `alerts`: `alert_id`, `session_id`, `rule_id`, `severity`, `message`, `ts`, `zone`, `entity_id`, `frame_ids_json`, `recommendation`, `status` — PK `(session_id, alert_id)`
- `frames_fts` (FTS5 virtual table): `frame_id`, `description`, `labels_text`

---

## d) How Entities Are Keyed Today
- In `droneguard/events.py`, function `entity_key_for_object(obj: ObservedObject) -> str`:
  - Returns `f"track:{obj.track_id}"` when `obj.track_id is not None`.
  - Otherwise returns `obj.signature()` (`"label|color|make_model_or_subtype"`, lowercased with `"-"` for missing parts).
- Used by `EventEngine.process()` (`droneguard/events.py`), `RuleEngine` (`droneguard/rules.py` via `_find_object_for_entity` and `_evaluate_probable_responders`), and `process_observations()` (`droneguard/pipeline.py` when writing `detections.entity_id`).

---

## e) Every Place Reading `config/zones.yaml` & Polygon Requirement
- `droneguard/config.py`: `load_zones_config(path=None)` reads `config/zones.yaml` by default; `ZoneDefinition.polygon` defaults to `[]` (NOT required by Pydantic).
- `droneguard/zones.py`: `load_zones()` calls `load_zones_config()`; `zone_for_point()` checks `if zone.polygon and point_in_polygon(...)` (polygons only used when non-empty).
- `droneguard/text_parser.py`: `parse_frame_text()` / `parse_scenario()` call `load_zones_config()` if `zones_cfg` is None; uses `name`, `display_name`, `aliases` only (no polygons needed).
- `droneguard/pipeline.py` & `droneguard/rules.py` & `droneguard/logfmt.py` & `droneguard/agent.py`: receive `ZonesConfig` or call `load_zones_config()` for `display_name` and `restricted` checks (no polygons needed).
- `droneguard/video/perception.py`: `process_video()` uses `zone_for_point()` (requires polygons for spatial bbox->zone mapping) and `ignored_zone_names()`.
- `scripts/draw_zones.py`: reads `--zones` (`config/zones.yaml` default) to draw `zone.polygon`.
- `scripts/{run_scenario,evaluate,build_demo_db,process_video,show_results}.py` and `app.py`: call `load_zones_config()`.

---

## f) Differences Between Current Repo and Expected Layout

Expected layout:
`droneguard/{schema,config,timeutil,zones,text_parser,events,rules,db,queries,pipeline,logfmt,agent,summary}.py`, `droneguard/video/{perception,vlm,colors,telemetry_sim}.py`, `config/{zones,rules}.yaml`, `scripts/{run_scenario,process_video,draw_zones,evaluate,show_results}.py`.

Extra files currently present beyond that list:
- `AGENT_RULES_VLM.md`: **missing** from repo root.
- `droneguard/context.py` (extra module: `IncidentContext`, `is_probable_responder`)
- `droneguard/video/hazard_heuristic.py` (extra module: `detect_hazards_heuristic`)
- `config/vlm.yaml`, `config/rules_demo.yaml`, `config/zones_clip1.yaml`, `config/zones_drone2.yaml` (extra config files)
- `scripts/build_demo_db.py`, `scripts/check_vlm.py`, `scripts/verify_all.py` (extra scripts)
- `data/scenario_main.json` and `data/expected_alerts.json` are **absent** (so `python scripts/evaluate.py` without `--scenario`/`--expected` fails with `FileNotFoundError: 'data\\scenario_main.json'`).
