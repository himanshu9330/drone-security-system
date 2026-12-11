# DroneGuard Issue Register

## Summary Table

| ID | Symptom | Suspected Layer | Status | Evidence | Fix | Test | Gate Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **I-01** | Video upload is slow or never finishes; page freezes while processing | `L1/L2` (`droneguard/video/jobs.py`, `ui/ingest.py`) | **FIXED** | `jobs.py` runs in background `threading.Thread` + 3-worker pool; live `footage1.mp4` finished in `16.04s` (`6` frames) / `39.37s` (`13` frames). | Background worker, 3-worker pool, incremental DB writes, `sha256` cache (only caching non-all-failed VLM runs). | `tests/test_video_jobs.py` | **PASS** (`207 passed`) |
| **I-02** | Frames: sampling, resolution, JPEG quality, dark/blurred night frames, dedupe | `L0` (`droneguard/video/frames.py`) | **FIXED / PASS** | `reports/audit.md` L0: `18/18` golden facts kept (`F002`–`F004`, `462x748`, brightness `67.26–69.47`, blur `51.48–56.62`, `0.74s`). | Verified `F002`–`F004` saved to `reports/audit_frames/` clearly show hoodie, backpack, and car door. | `scripts/audit_pipeline.py` (L0) | **PASS** (`100%` L0 recall) |
| **I-03** | No real detector (`basic_motion` heuristics only); no boxes; `near_vehicle` from text | `L1` (`droneguard/video/detector.py`, `mapper.py`, `jobs.py`) | **FIXED** | `reports/audit.md` L1 improved from `17%` (`3/18`, FAIL) to `33%` (`6/18`, PASS) with `F004` `near_vehicle=True dist=0.0 iou=0.0783`. | Optional CPU detector in `requirements-detect.txt` + `detector.py` geometry (`compute_iou`, `compute_box_distance`, `is_near_vehicle`, `link_bags_to_persons`) with graceful fallback. | `tests/test_detector.py` | **PASS** (`207 passed`) |
| **I-04** | VLM did not run / rate-limited; prompt missed attire/bag/posture/contact; no bad-JSON retry; basic output not flagged | `L2` (`droneguard/video/vlm.py`, `prompts.py`, `ui/views/overview.py`, `ask.py`) | **FIXED** | Live `qwen/qwen3.8-27b` returned `error: None` with `attire`, `carried_items=['backpack']`, `posture='crouching'`, `body_part_contact='hand_on_door'`. | Extended `ObjectState`, `FRAME_SCHEMA`, `ObservedObject`, `SYSTEM_PROMPT`, `map_frame()`; added 1-retry on `bad_json`/`empty_response`, `describe_window()`, and basic-only UI banner. | `tests/test_vlm_client.py`, `tests/test_mapper.py` | **PASS** (`process_video.py`: `0` failures) |
| **I-05** | One person split into several entities; static vehicles not tracked | `L3` (`droneguard/events.py`, `droneguard/video/mapper.py`) | **FIXED** | `rules_video.yaml` merges `person` within `10s`; `map_frame()` retains static detector cars (`5` entities in `demo.db` `video_footage1`). | `entity_merge` in `events.py` + static vehicle retention in `mapper.py`. | `tests/test_events.py`, `tests/test_video_regression.py` | **PASS** (`207 passed`) |
| **I-06** | No vehicle-interaction rule; duplicate lower alerts; zone `"unknown"` | `L4` (`droneguard/rules.py`, `pipeline.py`, `config/rules.yaml`, `jobs.py`) | **FIXED** | `demo.db` `video_footage1` raises 1 `[CRITICAL] vehicle_tampering` alert with `hoodie`, `backpack`, `door`, no `"unknown"`. | Added `_tampering_signals()` + `vehicle_tampering` in `eval_person_near_vehicle()`, `_store_alerts_with_supersede()` in `pipeline.py`, `_infer_basic_zone()` in `jobs.py`. | `tests/test_rules.py` (`test_golden_vehicle_tampering_end_to_end`, `test_phase3_negative_and_false_alarm_sets`) | **PASS** (`1` critical on golden; `0` critical on 3 negative sets) |
| **I-07** | Agent answers raw/un-sorted; `"02:00."` bug; stale follow-ups; weak attire/bag routing; hallucination guard | `L5` (`droneguard/agent/router.py`, `tools.py`, `answer.py`) | **FIXED** | `ask("any alerts?", "video_footage1")` returns `[CRITICAL] Possible vehicle tampering... 02:00:00-02:00:03. Frames: F001, F003, F004`. | Severity-sorted `get_alerts()`, `HH:MM:SS` on `vehicle_tampering`, attire/bag routing + `bag`→`backpack` fallback, `activity` in `answer.py`. | `tests/eval_questions.py` (`25/25` + `6/6` golden Q&A) | **PASS** (`25/25`, `0` hallucinated IDs) |
| **I-08** | Persistent chat history & memory per video session | `L5/L6` (`droneguard/chat_store.py`, `agent/memory.py`, `ui/sidebar_chats.py`) | **FIXED / VERIFIED** | `data/chat.db` WAL store persists `chats`, `messages`, `facts` per `session_id`; `st.query_params["chat"]` restores active chat. | Verified concurrent writes, cascade delete, pin ordering, summary, and template facts. | `tests/test_chat_store.py`, `tests/test_agent_memory.py` | **PASS** (`207 passed`) |
| **I-09** | UI messy / too many tabs & charts / not pure-black Streamlit-native | `L6` (`.streamlit/config.toml`, `app.py`, `ui/views/*.py`) | **FIXED / VERIFIED** | Streamlit `1.52.2` pure-black theme (`#000000`/`#0B0B0F`/`#3B82F6`), 3 tabs (`Summary`, `Evidence`, `Ask`), 0 forbidden matches. | Native Streamlit widgets only (`ui/native.py`, `ui/views/overview.py`, `frames.py`, `ask.py`). | `tests/test_ui_native.py`, `tests/test_app_smoke.py` | **PASS** (`0` forbidden grep matches) |
| **I-10** | `.env` not loaded before Mode radio; `"uploaded_video"` session collided in `chat.db` & keyframes; WAL mtime ignored | `L6` (`ui/ingest.py`, `ui/data.py`, `jobs.py`, `vlm.py`) | **FIXED** | Screenshots showed burning-house frames paired with old `footage2` / `basic motion` chat text. | Auto-unique `<stem>_<sha256[:6]>` session IDs in `ui/ingest.py`, `load_env_file(..., override=True)` in `jobs.py`, `-wal` mtime/size in `ui/data.py`. | `pytest -q`, live `start_video_job` with `qwen/qwen3.8-27b` | **PASS** (`207 passed`, `0` live VLM failures) |
| **I-11** | `get_summary()` omitted `fire_smoke_hazard` and `vehicle_tampering` alerts when events existed | `L5` (`droneguard/agent/tools.py`) | **FIXED** | `get_summary()` only queried `session_events()`. | Appended `fire_smoke_hazard` and `vehicle_tampering` alerts to `get_summary()`. | `tests/eval_questions.py` | **PASS** (`25/25`) |

---

## Per-Issue Working Protocol (A–H)

### I-01 — Background Video Processing & UI Responsiveness
- **A. ANALYZE**: Synchronous video VLM calls previously blocked the Streamlit script thread. `scripts/audit_pipeline.py` and `droneguard/video/jobs.py` timing logs show 6–20 frames require ~16–40s of VLM network I/O.
- **B. ROOT CAUSE**: Running VLM inference sequentially on the UI thread froze Streamlit; additionally, caching a 100%-failed VLM run by `sha256` caused re-uploads to reuse failed results.
- **C. PLAN**: Keep processing in `threading.Thread` + `ThreadPoolExecutor(max_workers=3)` in `droneguard/video/jobs.py`, poll via `@st.fragment(run_every=2)` in `ui/ingest.py`, and cache `(video_sha256, mode)` only when `vlm_calls == 0 or vlm_failures < vlm_calls`.
- **D. FIX**: Implemented in `droneguard/video/jobs.py` (`_run_job`, `start_video_job`, `cancel_job`) and `ui/ingest.py` (`_render_polling_job_status`).
- **E. TEST**: `tests/test_video_jobs.py::test_fake_vlm_30s_cap_20_frames_one_failure_and_sha256_cache` (fake VLM, 20-frame cap, 1 failure tolerance, cancel, sha256 cache).
- **F. GATE / G. REGRESSION / H. LOG**: `pytest -q` **207 passed**; live `footage1.mp4` finished in `16.04s` (6 frames) / `39.37s` (13 frames). Status: **FIXED**.

### I-02 — Frame Extraction (`L0`)
- **A. ANALYZE**: Audited `droneguard/video/frames.py` via `scripts/audit_pipeline.py` on `data/videos/footage1.mp4` (`462x748`, `30.00 fps`, `364` raw frames).
- **B. ROOT CAUSE**: No information lost at L0 (`18/18` golden facts preserved; `F002`–`F004` saved in `reports/audit_frames/F002.jpg`–`F004.jpg` clearly show black hoodie, backpack, and car door; brightness `67.26–69.47`, blur `51.48–56.62`).
- **C. PLAN / D. FIX**: No production change required (`L0` Verdict: **PASS**).
- **E. TEST / F. GATE / G. REGRESSION / H. LOG**: `scripts/audit_pipeline.py` L0 = `100%` recall (`0.7429s`). Status: **FIXED / PASS**.

### I-03 — Local Object Detection & Geometry (`L1`)
- **A. ANALYZE**: `reports/audit.md` showed `basic_motion_analyze()` (`cv2.absdiff` + contours) achieved only `17%` recall (`3/18` golden facts, **FAIL**), dropped static parked cars, emitted no bounding boxes, and relied on text for `near_vehicle`.
- **B. ROOT CAUSE**: Information was never captured at L1 (`no detector: labels come from VLM or heuristics`).
- **C. PLAN**: Add optional CPU detector in `requirements-detect.txt` (`ultralytics>=8.3.0`) and `droneguard/video/detector.py` behind `DRONEGUARD_ENABLE_DETECTOR` with graceful fallback; wire `detected_boxes` into `droneguard/video/mapper.py` and `droneguard/video/jobs.py`.
- **D. FIX**: Created `requirements-detect.txt` and `droneguard/video/detector.py`; updated `mapper.py` and `jobs.py`.
- **E. TEST**: Added `tests/test_detector.py` (geometry distance, IoU, `is_near_vehicle`, `link_bags_to_persons`, disabled/missing weights fallback, mapper retention).
- **F. GATE / G. REGRESSION / H. LOG**: `reports/audit.md` L1 improved `17%` → `33%` (`Verdict: PASS`, `F004` `near_vehicle=True dist=0.0 iou=0.0783`); `requirements.txt` unchanged; `pytest -q` **207 passed**. Status: **FIXED**.

### I-04 — VLM Schema, Prompt, Retry & Basic Banner (`L2`)
- **A. ANALYZE**: `ObjectState` in `droneguard/video/vlm.py` lacked `attire`, `carried_items`, `posture`, `interacting_with`, `body_part_contact`; OpenRouter free models returned `503`/`429` in audit; bad JSON was not retried; UI could hide basic-only fallback.
- **B. ROOT CAUSE**: Information was never requested/captured in the VLM schema and prompt, and transient JSON/API errors were not retried once.
- **C. PLAN**: Extend `ObjectState`, `FRAME_SCHEMA`, `ObservedObject` (`droneguard/schema.py`), `SYSTEM_PROMPT` (`droneguard/video/prompts.py`), and `map_frame()` (`droneguard/video/mapper.py`); add 1-retry on `empty_response`/`bad_json` and `describe_window()` in `vlm.py`; show `"Basic analysis only, vision model did not run."` in `ui/views/overview.py` and `ui/views/ask.py`.
- **D. FIX**: Applied across `schema.py`, `vlm.py`, `prompts.py`, `mapper.py`, `overview.py`, `ask.py`.
- **E. TEST**: `tests/test_vlm_client.py`, `tests/test_mapper.py`, `tests/test_rules.py::test_golden_vehicle_tampering_end_to_end`.
- **F. GATE / G. REGRESSION / H. LOG**: Live `process_video.py` on `footage1.mp4` with `qwen/qwen3.8-27b`: `13` frames, `0` failures, `2.61s` avg latency. Status: **FIXED**.

### I-05 — Entity Tracking & Vehicle Retention (`L3`)
- **A. ANALYZE**: Without tracking/merging, clothing wording variations split one person across frames, and static cars disappeared in motion-only fallback.
- **B. ROOT CAUSE**: Signature-only entity keys split on minor attire variations, and motion-only detection dropped static vehicles.
- **C. PLAN**: Use `entity_merge` (`labels: [person], gap_seconds: 10`) in `config/rules_video.yaml` / `droneguard/events.py` and retain detector vehicles in `droneguard/video/mapper.py`.
- **D. FIX**: Verified `events.py` + `mapper.py` integration (`5` entities in `demo.db` `video_footage1`).
- **E. TEST**: `tests/test_events.py`, `tests/test_video_regression.py`.
- **F. GATE / G. REGRESSION / H. LOG**: `pytest -q` **207 passed**. Status: **FIXED**.

### I-06 — Vehicle Tampering Rule, Alert Superseding & Zone Fallback (`L4`)
- **A. ANALYZE**: Golden case previously fired `[HIGH] Person detected at unknown during night hours, 02:00. ... | [HIGH] Person loitering at unknown` because `eval_person_near_vehicle` only checked `adjacent_to_vehicle` and lower alerts were never superseded.
- **B. ROOT CAUSE**: Captured VLM/detector context was lost at L4 due to no tampering rule, `fmt_hhmm` truncating seconds, and `unknown` zone fallback.
- **C. PLAN**: Add `_tampering_signals()` and `vehicle_tampering` (`critical` at night, `high` by day, `HH:MM:SS` span, no `"unknown"`) in `droneguard/rules.py` + `config/rules.yaml`; add `_store_alerts_with_supersede()` in `droneguard/pipeline.py`; add `_infer_basic_zone()` in `droneguard/video/jobs.py`.
- **D. FIX**: Implemented in `rules.py`, `config/rules.yaml`, `pipeline.py`, and `jobs.py`.
- **E. TEST**: Added `test_golden_vehicle_tampering_end_to_end` and `test_phase3_negative_and_false_alarm_sets` (walking past car at night, 2 people by day, empty street) in `tests/test_rules.py`.
- **F. GATE / G. REGRESSION / H. LOG**: `demo.db` `video_footage1` emits 1 `[CRITICAL] vehicle_tampering` alert (`F001, F003, F004`); `evaluate.py` on `scenario_emergency.json` = `Precision 1.000, Recall 1.000`. Status: **FIXED**.

### I-07 — Grounded Agent Routing, Sorting & Golden Q&A (`L5`)
- **A. ANALYZE**: Questions like `"what was he wearing"` and `"did he have a bag"` fell through to `unknown`; `get_alerts()` was not sorted by severity; `object_search` omitted `activity` when not in `description`.
- **B. ROOT CAUSE**: Router lacked attire/bag/action triggers and `tools.py` did not sort alerts by severity rank or alias `bag` → `backpack`.
- **C. PLAN**: Update `droneguard/agent/router.py`, `droneguard/agent/tools.py` (`_SEV_ORDER` + `bag`/`backpack` fallback), and `droneguard/agent/answer.py` (include `activity`).
- **D. FIX**: Applied to `router.py`, `tools.py`, `answer.py`.
- **E. TEST**: `tests/eval_questions.py` (`25/25` + `test_eval_golden_case_questions` `6/6` checking `hoodie`, `backpack`, `car`/`door`, `F002`–`F004`, and forbidding `"unknown"`, `"basic motion"`, `"02:00."`).
- **F. GATE / G. REGRESSION / H. LOG**: `python tests/eval_questions.py` = **25/25** deterministic & simulated LLM, `0` hallucinated frame IDs. Status: **FIXED**.

### I-08 — Persistent Chat History & Memory (`L5/L6`)
- **A. ANALYZE**: Inspected `droneguard/chat_store.py`, `droneguard/agent/memory.py`, and `ui/sidebar_chats.py`.
- **B. ROOT CAUSE / C. PLAN / D. FIX**: Already implemented with SQLite WAL (`data/chat.db`), per-session chat listing, `st.query_params["chat"]` restoration, rule-first follow-up resolution, and template-only fact extraction.
- **E. TEST / F. GATE / G. REGRESSION / H. LOG**: `tests/test_chat_store.py`, `tests/test_agent_memory.py`, `tests/test_chat_memory.py` all pass in `pytest -q` (**207 passed**). Status: **FIXED / VERIFIED**.

### I-09 — Pure-Black Streamlit-Native UI (`L6`)
- **A. ANALYZE**: Checked `pip show streamlit` (`1.52.2`), `.streamlit/config.toml`, `app.py`, and `ui/`.
- **B. ROOT CAUSE / C. PLAN / D. FIX**: Configured pure-black theme in `.streamlit/config.toml` and 3-tab native layout (`Summary`, `Evidence`, `Ask`) in `ui/views/`.
- **E. TEST / F. GATE / G. REGRESSION / H. LOG**: `tests/test_ui_native.py` and `tests/test_app_smoke.py` pass; forbidden grep (`unsafe_allow_html|st\.html|<style|altair|plotly|matplotlib`) returns **0 matches**. Status: **FIXED / VERIFIED**.

### I-10 — Upload Session Collision, `.env` Reload & WAL Cache (`L6`, Newly Discovered)
- **A. ANALYZE**: User screenshots showed burning-house frames (`F001`–`F003`) paired with old `footage2` (`motorcycle`) / `basic motion` chat answers, and `.env` model edits did not take effect without restarting Streamlit.
- **B. ROOT CAUSE**: `ui/ingest.py` defaulted every upload to `session_id="uploaded_video"` and checked `os.environ` without `load_env_file(".env")`; `jobs.py` used `override=False` and left old `*.jpg`s; `ui/data.py` ignored SQLite `-wal` mtime/size.
- **C. PLAN / D. FIX**: Auto-generate `<stem>_<sha256[:6]>` session IDs and call `load_env_file(".env")` in `ui/ingest.py`; use `load_env_file(..., override=True)` and clean old session `*.jpg`s in `droneguard/video/jobs.py`; include `-wal` mtime/size in `_db_cache_key()` in `ui/data.py`.
- **E. TEST / F. GATE / G. REGRESSION / H. LOG**: `pytest -q` **207 passed**; live `start_video_job` with `qwen/qwen3.8-27b` succeeded with `0` failures. Status: **FIXED**.

### I-11 — `get_summary()` Missing Hazard & Tampering Alerts (`L5`, Newly Discovered)
- **A. ANALYZE**: `get_summary()` in `droneguard/agent/tools.py` only queried `session_events()`, omitting critical `fire_smoke_hazard` and `vehicle_tampering` alerts.
- **B. ROOT CAUSE**: Captured alert rows were not included in `get_summary()`.
- **C. PLAN / D. FIX**: Appended `fire_smoke_hazard` and `vehicle_tampering` alert rows in `droneguard/agent/tools.py` `get_summary()`.
- **E. TEST / F. GATE / G. REGRESSION / H. LOG**: `tests/eval_questions.py` **25/25**; `pytest -q` **207 passed**. Status: **FIXED**.
