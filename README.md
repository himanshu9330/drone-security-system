# DroneGuard

**DroneGuard** is a prototype Drone Security Analyst Agent for fixed-property monitoring. It ingests simulated drone telemetry alongside either text-described frames or real video frames perceived locally by **Florence-2-base** (`florence-community/Florence-2-base`), indexes every frame into SQLite + FTS5, tracks entities deterministically in Python, and raises alerts strictly from YAML-configured rules.

**Design in one line:** Florence-2 perceives (fixed tasks per frame) -> Python derives attributes & tracks over time -> Rules decide (alerts + recommendations) -> SQLite FTS5 stores (frame-by-frame index).

## Architecture

```text
+--------------------+     +--------------------------+     +---------------------+
| Text Scenario JSON | --> | text_parser.py           | --+ |                     |
+--------------------+     +--------------------------+   | |   EventEngine       |
                                                          +-> (events.py)         |
+--------------------+     +--------------------------+   | |   RuleEngine        |
| Video (.mp4)       | --> | frames.py -> florence.py | --+ |   (rules.py)        |
| + telemetry_sim.py |     | (Florence-2-base+cache)  |     +----------+----------+
+--------------------+     | -> florence_parse.py     |                |
                           | -> mapper.py             |                v
                           +--------------------------+     +---------------------+
                                                            | SQLite + FTS5       |
+--------------------+     +--------------------------+     | (db.py / pipeline)  |
| Streamlit UI       | <-- | queries.py               | <-- +---------------------+
| (app.py, ui/)      |     | agent/ & summary.py      |
+--------------------+     +--------------------------+
```

- **Local Florence-2 Perception (`droneguard/video/florence.py`, `florence_parse.py`, `config/florence.yaml`, `config/florence_vocab.yaml`)**: Runs `<OD>` and `<MORE_DETAILED_CAPTION>` on every frame, triggering `<DENSE_REGION_CAPTION>` and `<OPEN_VOCABULARY_DETECTION>` only when a person or hazard/tool keyword appears. Disk cache (`data/florence_cache/`) stores raw task outputs so `--replay` runs offline without `torch`.
- **Deterministic Core (`events.py`, `rules.py`, `pipeline.py`, `db.py`, `queries.py`)**: IoU box linking across frames, entity merging, deterministic rule evaluation (`vehicle_tampering`, `night_person`, `loitering`, `restricted_zone`, `fire_smoke_hazard`, `low_battery`, `altitude_violation`, `repeated_vehicle_entry`), and SQLite + FTS5 indexing.
- **Grounded Q&A & Summary (`droneguard/agent/`, `summary.py`, `chat_store.py`)**: Deterministic intent routing + SQLite queries + persistent per-session chat & facts in `data/chat.db`. Cloud LLM rephrasing is off by default.
- **Streamlit UI (`app.py`, `ui/`)**: Pure-black Streamlit-native UI with 3 tabs (**Summary**, **Evidence**, **Ask**).

## Setup

### 1. Dashboard / Replay / CI (lightweight, no `torch`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Local Video Perception with Florence-2-base
```powershell
pip install -r requirements-florence.txt
```
Set `VLM_BACKEND=florence` (default). Cloud backends (`openrouter`, `gemini`) remain selectable via `VLM_BACKEND` if needed.

## Rebuilding `data/demo.db` & Running Tests

```powershell
# Rebuild demo.db from replay cache (offline) or pass --live with original videos
python scripts/build_demo_db.py

# Run full test suite (uses fake backends; requires no torch or network)
pytest -q
python tests/eval_questions.py
```

## Deployment (Streamlit Community Cloud)
- Streamlit Community Cloud installs `requirements.txt` (no `torch` or `transformers`) and serves the prebuilt `data/demo.db` + `data/frames/` cleanly.
- Live video upload in the sidebar is a **local feature** when `torch` + `transformers` (`requirements-florence.txt`) are installed; on Streamlit Cloud, users explore the prebuilt demo sessions.
- CI (`.github/workflows/ci.yml`) installs `requirements.txt` (cached by `requirements.txt` hash) and runs `pytest -v` using fake backends.

## Known Limitations
- **CPU latency**: `Florence-2-base` on CPU (`float32`, `num_beams=3`) averages ~46 s/frame on triggered frames; CUDA `float16` is used automatically when a GPU is available.
- **Open-vocabulary false positives**: `<OPEN_VOCABULARY_DETECTION>` returns a box for every queried target; `florence_parse.py` filters full-frame boxes and requires caption/OD corroboration, and `fire_smoke_hazard` requires 2-of-3 signals (though night concrete + shadow OVD can still trigger false smoke flags without caption gating).
- **Simulated clock & telemetry**: Drone GPS, battery, altitude, and timestamps are simulated (`telemetry_sim.py`).
- **Appearance/box matching is not identity**: Cross-frame IoU linking and clothing descriptors are appearance-based, not biometric identity.
