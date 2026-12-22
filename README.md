# DroneGuard

**DroneGuard** is a prototype Drone Security Analyst Agent for fixed-property monitoring. It ingests simulated drone telemetry alongside either text-described frames or real video frames perceived by the **Google Gemini API** (`gemini-3.5-flash-lite`), indexes every frame into SQLite + FTS5, tracks entities deterministically in Python, and raises alerts strictly from YAML-configured rules.

**Design in one line:** Gemini perceives (up to 10 timestamped frames per request) -> Python tracks & merges over time -> Rules decide (alerts + recommendations) -> SQLite FTS5 stores (frame-by-frame index).

## Architecture

```text
+--------------------+     +--------------------------+     +---------------------+
| Text Scenario JSON | --> | text_parser.py           | --+ |                     |
+--------------------+     +--------------------------+   | |   EventEngine       |
                                                          +-> (events.py)         |
+--------------------+     +--------------------------+   | |   RuleEngine        |
| Video (.mp4/.mov)  | --> | frames.py -> vlm.py      | --+ |   (rules.py)        |
| + telemetry_sim.py |     | (Gemini batch + cache)   |     +----------+----------+
+--------------------+     | -> mapper.py             |                |
                           +--------------------------+                v
                                                            +---------------------+
                                                            | SQLite + FTS5       |
+--------------------+     +--------------------------+     | (db.py / pipeline)  |
| Next.js Frontend   | <-- | FastAPI Backend          | <-- +---------------------+
| (frontend/)        |     | (backend/)               |
+--------------------+     +--------------------------+
```

- **Quota-Friendly Gemini Vision (`droneguard/video/vlm.py`, `gemini_limits.py`, `config/gemini.yaml`)**: Samples 1 frame every 2 s (max 20 frames, resized to 768 px, skipping near-identical frames), sends up to 10 timestamped frames in ONE request (at most 2 requests for a 20-frame clip), caches every frame individually on disk (`data/vlm_cache/`), enforces RPM/RPD limits (resetting at midnight Pacific), and retries only missing/invalid frames once.
- **Deterministic Core (`events.py`, `rules.py`, `pipeline.py`, `db.py`, `queries.py`)**: Entity merging, deterministic rule evaluation (`vehicle_tampering`, `night_person`, `loitering`, `restricted_zone`, `fire_smoke_hazard`, `low_battery`, `altitude_violation`, `repeated_vehicle_entry`), and SQLite + FTS5 indexing.
- **Grounded Q&A & Summary (`droneguard/agent/`, `summary.py`, `chat_store.py`)**: Deterministic intent routing + SQLite queries + persistent per-visitor chat & facts in `data/chat.db`. Cloud LLM chat/summary rephrasing is off.
- **FastAPI Backend (`backend/`) & Next.js Frontend (`frontend/`)**: Anonymous `HttpOnly` cookie per visitor (`dg_visitor_id`), clean start screen (`/`), visitor history (`/analyses`), investigation desk (`/analyses/[id]`), and prebuilt sample (`/analyses/video_footage1`, served with 0 API calls).

## Setup

### 1. Backend & Core
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your free-tier `GEMINI_API_KEY`:
```env
VLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```
Set your real free-tier RPM/RPD values from Google AI Studio in `config/gemini.yaml` (or `GEMINI_RPM` / `GEMINI_RPD` in `.env`).

### 2. Frontend
```powershell
cd frontend
npm ci
npm run build
```

## Running Locally

Start both the FastAPI backend (port `8000`) and the Next.js production frontend (port `3000`) with one command:

```powershell
python scripts/dev.py --prod
```

Open `http://localhost:3000`. See [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for the 2-minute walkthrough.

## Verifying Gemini & Running Tests

```powershell
# Manual 3-frame Gemini check (sends 1 request with 3 saved frames; prints output, time, tokens)
python scripts/gemini_check.py

# Backend + core tests (uses fake clients; 0 real API calls)
pytest -q
python tests/eval_questions.py

# Frontend lint, production build, and Playwright E2E tests
cd frontend
npm run lint
npm run build
npx playwright test
```

## Deployment (Vercel Hosted Demo)

- Deploy `frontend/` on **Vercel** with:
  - `NEXT_PUBLIC_API_URL` pointing to a hosted read-only FastAPI instance serving `data/demo.db` + `data/frames/`
  - `NEXT_PUBLIC_DEMO_MODE=true` so video upload is disabled and clearly labelled `Upload (local only)`.
- On public deployments with live uploads enabled, configure `DRONEGUARD_VISITOR_DAILY_UPLOADS` (default `5`), `DRONEGUARD_RATE_LIMIT_PER_MIN` (default `30`), and `DRONEGUARD_UPLOAD_TTL_HOURS` (default `24`) so one visitor cannot exhaust your daily quota.

## Known Limitations
- **Free-tier rate limits & privacy**: Frames are sent to Google's Gemini API (`x-goog-api-key` header). Do not upload sensitive or private footage on the free tier. Requests per minute (RPM) and per day (RPD) are limited; per-day 429s stop immediately and keep partial results.
- **Temporal gaps**: Sampling 1 frame every 2 s (max 20) and skipping near-identical frames can leave unanalysed gaps, which are shown explicitly on the timeline.
- **Simulated clock & telemetry**: Drone GPS, battery, altitude, and timestamps are simulated (`telemetry_sim.py`).
- **Appearance matching is not identity**: Cross-frame matching and clothing descriptors are appearance-based, not biometric identity.
