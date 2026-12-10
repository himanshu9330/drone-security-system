# DroneGuard

**DroneGuard** is a deterministic Drone Security Analyst Agent prototype. It ingests simulated drone telemetry alongside either text-described frames or offline video detections, builds a frame-by-frame searchable SQLite + FTS5 index, and raises security alerts strictly from deterministic Python rules configured in YAML.

## Architecture Summary

- **Schemas & Config (`droneguard/schema.py`, `config.py`, `timeutil.py`, `zones.py`)**: Pydantic v2 models, timezone-naive ISO timestamps with midnight-wrapping night windows, ray-casting zone polygons, and YAML-driven thresholds (`config/zones.yaml`, `config/rules.yaml`).
- **Ingestion & Indexing (`text_parser.py`, `events.py`, `rules.py`, `pipeline.py`, `db.py`, `queries.py`)**: Rule-based text parser, stateful `EventEngine` (presence tracking + vehicle entry counting), `RuleEngine` (6 deterministic rules with hysteresis/dedupe), and parameterized SQLite + FTS5 queries.
- **Analyst & Summary (`agent.py`, `summary.py`)**: 4-node LangGraph workflow (`classify_intent -> plan_query -> run_query -> compose_answer`) backed exclusively by `queries.py`, with optional OpenRouter rephrasing guarded by a facts-only number/time check.
- **Offline Video Path (`droneguard/video/`)**: Optional YOLOv11 + ByteTrack + HSV color estimation + event-triggered VLM enrichment (`requirements-video.txt`).
- **Dashboard (`app.py`)**: Streamlit UI with Overview, Logs, Alerts, Frame Explorer, Assistant, and a custom scenario runner using temporary SQLite databases.

## Setup & Running Locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

For optional offline video processing (CPU-only):

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-video.txt
```

### Processing a Video Clip

Always pass `--video-start` to set the clip's property-local timestamp (defaults to `2026-12-10T12:00:00`; use `2026-12-10T00:00:00` for night demos). For short clips (10–15 s), pass `--rules config/rules_demo.yaml` (`dwell_seconds: 5`, `min_frames: 2`) so loitering can be demonstrated with the exact same deterministic rule engine without changing code:

```powershell
# Daytime incident clip
python scripts/process_video.py --video data/videos/drone_2.mp4 --zones config/zones_drone2.yaml --video-start 2026-12-10T12:00:00 --db data/demo.db --session-id video_drone_2 --max-vlm-calls 30

# Short night demo clip with rules_demo.yaml
python scripts/process_video.py --video data/videos/recording_2026_12_11.mp4 --zones config/zones_clip1.yaml --rules config/rules_demo.yaml --video-start 2026-12-10T00:00:00 --db data/demo.db --session-id video_recording --max-vlm-calls 30

# Print CLI report (logs, alerts, indexed queries, summary, Q&A)
python scripts/show_results.py --db data/demo.db --session video_drone_2
```

## Rebuilding `data/demo.db`

```powershell
python scripts/build_demo_db.py
```

## Running Tests

```powershell
pytest
```

## Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (ensure `data/demo.db` and `requirements.txt` are committed).
2. Connect the repository in Streamlit Community Cloud with main file `app.py`.
3. Optionally add `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` under **App settings -> Secrets**. Without a key, the app runs in deterministic `AI mode: off`.

## Known Limitations

- Telemetry in video mode (`telemetry_sim.py`) is simulated, not from a live flight controller.
- Entity matching across gaps without `track_id` is appearance-based (`label|color|make_model`) and does not prove identity.
- Heavy video libraries (`ultralytics`, `torch`, `opencv-python-headless`) are excluded from `requirements.txt` and run offline only.
