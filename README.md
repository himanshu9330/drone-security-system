# DroneGuard

**DroneGuard** is a prototype Drone Security Analyst Agent for fixed-property monitoring. It ingests simulated drone telemetry alongside either text-described frames or real video frames perceived by a Vision-Language Model (VLM), indexes every frame into SQLite + FTS5, tracks entity presences deterministically in Python, and raises alerts strictly from YAML-configured rules.

**Design in one line:** VLM perceives (JSON per frame) -> Python remembers (entities, presences) -> Rules decide (alerts + recommendations) -> SQLite FTS5 stores (frame-by-frame index).

## Architecture

```text
+--------------------+     +-----------------------+     +---------------------+
| Text Scenario JSON | --> | text_parser.py        | --+ |                     |
+--------------------+     +-----------------------+   | |   EventEngine       |
                                                       +-> (events.py)         |
+--------------------+     +-----------------------+   | |   RuleEngine        |
| Video (.mp4)       | --> | frames.py -> vlm.py   | --+ |   (rules.py)        |
| + telemetry_sim.py |     | (OpenRouter + cache)  |     +----------+----------+
+--------------------+     | -> mapper.py          |                |
                           +-----------------------+                v
                                                         +---------------------+
+--------------------+     +-----------------------+     | SQLite + FTS5       |
| Streamlit UI       | <-- | queries.py            | <-- | (db.py / pipeline)  |
| (app.py)           |     | agent.py / summary.py |     +---------------------+
+--------------------+     +-----------------------+
```

- **Schemas & Config (`droneguard/schema.py`, `config.py`, `timeutil.py`, `zones.py`)**: Pydantic v2 models, timezone-naive ISO timestamps with midnight-wrapping night windows, YAML-driven zones (`config/zones.yaml`, `data/zones_footage1.yaml`), and rule thresholds/recommendations (`config/rules.yaml`, `config/rules_video.yaml`).
- **VLM-First Video Path (`droneguard/video/frames.py`, `prompts.py`, `scene_memory.py`, `vlm.py`, `mapper.py`, `telemetry_sim.py`)**: Samples video frames with OpenCV (`opencv-python-headless` in `requirements-video.txt` only), builds rolling 3-frame scene memory prompts, calls OpenRouter (`OpenRouterVlm` with disk cache in `data/vlm_cache/` and `--replay` offline mode), and maps `FrameState` JSON into `Observation` objects.
- **Deterministic Core (`events.py`, `rules.py`, `pipeline.py`, `db.py`, `queries.py`, `logfmt.py`)**: Tracks entity presences, counts vehicle entries, evaluates deterministic rules (`night_person`, `loitering`, `restricted_zone`, `low_battery`, `altitude_violation`, `repeated_vehicle_entry`, `person_near_vehicle`, `fire_smoke_hazard`), and indexes frames/detections/events/alerts into SQLite + FTS5.
- **Analyst & Summary (`agent.py`, `summary.py`)**: LangGraph Q&A workflow backed strictly by `queries.py` plus one-sentence session summaries with a facts-only guard.
- **Dashboard (`app.py`)**: Streamlit UI with Overview, Logs, Alerts, Frames / Frame explorer, Assistant, and Run-my-own-scenario mode.

## Setup & Environment (`.env`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` if you want to run live OpenRouter VLM calls or optional LLM answer rephrasing:

```ini
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_MODEL=nvidia/nemotron-3.5-super-vl:free
OPENROUTER_FALLBACK_MODEL=nvidia/nemotron-nano-12b-v2-vl:free
```

For offline video frame sampling (`cv2`), install video-only dependencies on top of `requirements.txt`:

```powershell
pip install -r requirements-video.txt
```

## Running Tests & Evaluations

```powershell
pytest -q
python scripts/evaluate.py --scenario data/scenario_emergency.json --expected data/expected_emergency.json
```

## Processing a Video Clip

```powershell
# Live OpenRouter VLM run (uses and populates data/vlm_cache/)
python scripts/process_video.py --video data/videos/footage1.mp4 --db data/demo.db --session-id video_footage1 --video-start 2026-12-10T02:00:00

# Offline replay from cached VLM responses (no API key or network needed)
python scripts/process_video.py --video data/videos/footage1.mp4 --db data/demo.db --session-id video_footage1 --video-start 2026-12-10T02:00:00 --replay

# Print CLI report (logs, alerts, indexed queries, summary, Q&A)
python scripts/show_results.py --db data/demo.db --session video_footage1
```

## Rebuilding `data/demo.db` (Offline Replay)

`scripts/build_demo_db.py` rebuilds `data/demo.db` deterministically offline using `--replay` from `data/vlm_cache/` (no API key or network required):

```powershell
python scripts/build_demo_db.py
```

## Running the Dashboard & Deployment (Streamlit Community Cloud)

Run locally:

```powershell
streamlit run app.py
```

Deploy to Streamlit Community Cloud:
1. Push this repository to GitHub (ensure `requirements.txt`, `data/demo.db`, `data/frames/`, `config/`, and `data/zones_footage1.yaml` are committed).
2. `requirements.txt` contains only light pure-Python/data dependencies (`streamlit`, `pydantic`, `pyyaml`, `pandas`, `altair`, `requests`, `langgraph`, `pytest`) with no `torch`, `ultralytics`, `transformers`, or `opencv`.
3. Create a new app on Streamlit Community Cloud pointing to `app.py`.
4. Optionally add `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` in **App settings -> Secrets**. Without any secret, the dashboard runs cleanly in deterministic `AI mode: off` using the prebuilt `data/demo.db`.

## Known Limitations

- **Simulated telemetry**: Video telemetry (`droneguard/video/telemetry_sim.py`) is synthetically generated, not read from a live drone flight controller.
- **Simulated clock**: Video timestamps are anchored to the user-supplied `--video-start` argument rather than embedded GPS/RTC metadata.
- **Free-tier rate limits and data logging**: Free OpenRouter endpoints impose rate limits and may log prompts/images; **do not upload private or sensitive footage** to free-tier endpoints.
- **VLM hallucinations**: Vision-language models can hallucinate objects, clothing details, or hazards; deterministic rules (`fire_smoke_hazard` multi-frame confirmation, fog-word downgrade) mitigate but do not eliminate upstream VLM errors.
- **Appearance matching is not identity**: Without persistent biometric/plate tracking, entity matching across frames (`label|color|make_model` and optional `entity_merge`) is appearance-based and never proves identity.
- **Sample clip is a fixed camera**: `data/videos/footage1.mp4` is a stationary camera clip used to prototype fixed-zone monitoring rather than a moving airborne drone feed.
