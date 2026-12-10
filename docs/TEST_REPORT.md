# DroneGuard Test Report

## Test Suites

| Test File | What It Proves |
| --- | --- |
| `tests/test_smoke.py` | Every module in `droneguard` and `droneguard.video` imports cleanly without optional video/API dependencies. |
| `tests/test_schema.py` | `Telemetry`, `ObservedObject`, `Observation` validation, `signature()`/`display_name()` formatting, and `ConfigError` reporting the invalid key. |
| `tests/test_timeutil.py` | Timezone-naive ISO parsing, `HH:MM` formatting, elapsed seconds, same-day and midnight-wrapping `is_night()` windows. |
| `tests/test_zones.py` | Zone alias resolution (including `"unknown"` fallback), ray-casting `point_in_polygon` (inside, outside, edge, vertex), `zone_for_point`, and `is_restricted`. |
| `tests/test_text_parser.py` | Deterministic parsing of `"Frame N:"` prefixes, empty phrases, multi-object `;`/`and` clauses, make/model mapping, unknown zones, gibberish warnings, timestamp sorting, and duplicate `frame_id` rejection. |
| `tests/test_db.py` | Parameterized SQLite queries (`frames_between`, `frames_with_object`, `events_for_object`, `object_inventory`, `session_stats`), FTS5 sanitization, read-only enforcement, SQL injection safety, and `reset_session`. |
| `tests/test_events.py` | `EventEngine` entity keying, `presence_gap_seconds` strict-greater boundary, empty frames closing stale presences, multi-zone transitions, same-signature coalescing, out-of-order rejection, idempotent `finalize()`, and vehicle entry counting. |
| `tests/test_rules.py` | Core deterministic rules (`night_person`, `loitering`, `restricted_zone`, `low_battery`, `altitude_violation`, `repeated_vehicle_entry`), hysteresis/re-arming, missing telemetry safety, `logfmt.py`, and determinism. |
| `tests/test_pipeline.py` | End-to-end `process_observations` idempotency, corrupt frame warning handling, `run_scenario.py` CLI, and `evaluate.py`. |
| `tests/test_dynamic_and_boundaries.py` | 50 seeded random scenarios asserting structural/dedupe invariants, midnight date-rollover, and `rules.yaml` threshold tampering. |
| `tests/test_video_units.py` | HSV color estimation, `zone_for_point`, 1 FPS OpenCV sampler, VLM JSON parser/timeout handling, VLM trigger logic, and seeded `telemetry_sim`. |
| `tests/test_vlm.py` | Model validation (`text_only_model` rejection), JSON/reasoning parsing, 429 `Retry-After` + 3-strike circuit breaker, 400 fallback retries, disk cache, and VLM budget planner. |
| `tests/test_step2_zones_rules.py` | `restricted_zone.labels` + `min_frames=2`, zone templates, and alert display grouping. |
| `tests/test_step3_hazard_context.py` | HSV flame/smoke heuristic (ignoring small orange vests), `fire_smoke_hazard` episode/re-arming + recommendations, and `IncidentContext` probable-responder suppression + severity downgrade. |
| `tests/test_step4_detection_quality.py` | Person upper-50% color, track-level majority color + confidence share, `merge_fragmented_tracks`, tiling + NMS, and VLM count cross-check warnings. |
| `tests/test_step6_outputs.py` | `scripts/show_results.py` required sections and `agent.py` DB-only fire/vehicle Q&A. |
| `tests/test_step7_rules_demo.py` | `config/rules_demo.yaml` triggers `loitering` at 5 s for short clips. |
| `tests/test_step8_comprehensive.py` | 1-in-5 color flicker stabilization, distant track non-merging, and VLM call cap enforcement. |
| `tests/test_agent.py` | All LangGraph analyst intents, typo classification, no-invented-times property, one-sentence `video_summary`, and facts-only guard. |
| `tests/test_app_smoke.py` | Streamlit `AppTest` smoke tests on `data/demo.db` and custom emergency scenario run. |

## Before / After Real-Video Metrics

| Clip | Metric | Before (Initial Baseline) | After (Stabilized Pipeline) |
| --- | --- | --- | --- |
| `drone_2.mp4` (`video_drone_2`) | Alerts | `13` false `restricted_zone` criticals (trucks/cars) | Re-run with edited `zones_drone2.yaml` to record (`0` vehicle `restricted_zone`, `fire_smoke_hazard` + `probable_responder`) |
| `drone_2.mp4` (`video_drone_2`) | Detections / Entities | `301` detections (`1` person), `29` presences | Re-run with `--tile 2 --tile-every 3` to record |
| `recording_2026_12_11.mp4` (`video_recording`) | Alerts | `5` false `restricted_zone` criticals (people on grass) | Re-run with edited `zones_clip1.yaml` + `rules_demo.yaml` to record |
| `recording_2026_12_11.mp4` (`video_recording`) | Detections / Entities | `16` detections, `8` presences | Re-run with track merging & majority color to record |

## Evaluation Results (`scripts/evaluate.py`)

| Scenario | Expected File | Precision | Recall |
| --- | --- | --- | --- |
| `data/scenario_emergency.json` | `data/expected_emergency.json` | `1.000` | `1.000` |
| `data/scenario_main.json` | `data/expected_alerts.json` | Pending | Pending |
