# DroneGuard Codebase Audit (Step 0)

Audit of current implementation status against the stabilization and incident-awareness requirements. No code was modified in this step.

| # | Item | Status | File & Function / Symbol | Notes |
| --- | --- | --- | --- | --- |
| 1 | `fire` and `smoke` labels in schema | **IMPLEMENTED** | `droneguard/schema.py` (`ObjectLabel`, `ObservedObject`) | `ObjectLabel` includes `"fire"` and `"smoke"`, plus `source` field on `ObservedObject`. |
| 2 | `fire_smoke_hazard` rule | **MISSING** | `droneguard/rules.py` (`RULE_REGISTRY`) | No `eval_fire_smoke_hazard` rule exists; `fire`/`smoke` `ObservedObject`s do not raise alerts. |
| 3 | `restricted_zone.labels` and `min_frames` in `rules.yaml` | **MISSING** | `config/rules.yaml`, `droneguard/config.py` (`RulesConfig`), `droneguard/rules.py` (`eval_restricted_zone`) | `rules.yaml` only has `severities.restricted_zone`; `eval_restricted_zone` hardcodes `monitored = {"person", *_VEHICLE_LABELS}` and fires on 1 frame. |
| 4 | `--zones`, `--rules`, `--imgsz`, `--tile`, `--video-start`, `--max-vlm-calls` CLI options | **PARTIAL** | `scripts/process_video.py` (`main`), `droneguard/video/perception.py` (`process_video`) | `--video-start` and `--max-vlm-calls` are implemented; `--zones`, `--rules`, `--imgsz`, and `--tile` are missing. |
| 5 | Track-level majority color | **MISSING** | `droneguard/video/colors.py` (`estimate_dominant_color`), `droneguard/video/perception.py` (`process_video`) | Color is estimated per-frame per detection, causing color flickering across frames for the same `track_id`. |
| 6 | Track merging | **MISSING** | `droneguard/video/perception.py` (`process_video`), `droneguard/events.py` (`EventEngine`) | Relies on raw ByteTrack `track_id` without spatial/temporal tracklet merging when tracker IDs fragment. |
| 7 | VLM `validate_model` and `check_vlm.py` | **IMPLEMENTED** | `droneguard/video/vlm.py` (`validate_model`), `scripts/check_vlm.py` (`main`) | Checks `/models` for `"image"` in `input_modalities` and `"response_format"` in `supported_parameters`; diagnostic CLI exits 0/1. |
| 8 | VLM error types, circuit breaker and cache | **IMPLEMENTED** | `droneguard/video/vlm.py` (`ErrorType`, `VlmResult`, `VlmRunStats`, `VlmClient.describe_frame`, `compute_cache_key`) | Tracks `no_key`, `text_only_model`, `http_4xx`, `rate_limited`, `timeout`, `bad_json`, `empty_response`; 3-strike 429 circuit breaker; SHA-256 disk cache. |
| 9 | `recommendation` field on alerts | **MISSING** | `droneguard/schema.py` (`Alert`), `droneguard/rules.py` (`_next_alert`) | `Alert` has no `recommendation` field. |
| 10 | Incident context | **MISSING** | `droneguard/rules.py` (`RuleEngine`), `droneguard/events.py` (`EventEngine`), `droneguard/video/perception.py` | No incident context (e.g., active fire/smoke + emergency vehicles) to contextualize or suppress false intruder alerts. |
| 11 | `show_results.py` | **MISSING** | `scripts/show_results.py` | Script does not exist yet. |
| 12 | Dashboard tabs | **IMPLEMENTED** | `app.py` (`main`, `_render_overview_tab`, `_render_logs_tab`, `_render_alerts_tab`, `_render_explorer_tab`, `_render_assistant_tab`) | All 5 tabs are implemented and read from SQLite via `queries.py` (`recommendation` / incident context display not yet added). |
| 13 | Hazard heuristic | **MISSING** | `droneguard/video/perception.py`, `droneguard/video/colors.py` | No deterministic pixel/color/smoke heuristic exists for frames when VLM is disabled or outside VLM budget. |
