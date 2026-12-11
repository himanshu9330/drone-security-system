# DroneGuard Pipeline Audit Report (Phase 1)

- Golden video: `data\videos\footage1.mp4` (`462x748`, `30.00 fps`, `364` raw frames)
- Extracted frames: `6` (without dedupe: `7`), saved F002-F004 to `reports\audit_frames`

## Loss Chain (18 Golden Facts Across F002-F004)

| Layer | Facts In | Facts Out | Facts Lost | Recall | Lost Fact Keys |
| --- | ---: | ---: | ---: | ---: | --- |
| L0 Frames | 18 | 18 | 0 | 100% | none |
| L1 Detection (basic_motion) | 18 | 6 | 12 | 33% | F002.backpack, F002.black_hoodie, F002.contact_with_door, F002.posture, F003.backpack, F003.black_hoodie, F003.contact_with_door, F003.posture, F004.backpack, F004.black_hoodie, F004.contact_with_door, F004.posture |
| L2 VLM (current prompt) | 18 | 15 | 3 | 83% | F002.black_hoodie, F003.black_hoodie, F004.black_hoodie |
| L3 Tracking (basic path) | 6 | 6 | 0 | 33% | F002.backpack, F002.black_hoodie, F002.contact_with_door, F002.posture, F003.backpack, F003.black_hoodie, F003.contact_with_door, F003.posture, F004.backpack, F004.black_hoodie, F004.contact_with_door, F004.posture |
| L4 Rules | 6 | 6 | 0 | 33% | F002.backpack, F002.black_hoodie, F002.contact_with_door, F002.posture, F003.backpack, F003.black_hoodie, F003.contact_with_door, F003.posture, F004.backpack, F004.black_hoodie, F004.contact_with_door, F004.posture |
| L5 Agent ('any alerts') | 6 | 6 | 0 | 33% | F002.backpack, F002.black_hoodie, F002.contact_with_door, F002.posture, F003.backpack, F003.black_hoodie, F003.contact_with_door, F003.posture, F004.backpack, F004.black_hoodie, F004.contact_with_door, F004.posture |

**ROOT CAUSE**: **L1 Detection / Fallback** (`basic_motion_analyze` drops attire, backpack, car, posture, door contact, and sets `zone='unknown'`) compounded by **L2 VLM Schema/Prompt** (lacks `attire`, `carried_items`, `posture`, `interacting_with`/`body_part_contact` fields) and **L4 Rules** (`person_near_vehicle` only checks `adjacent_to_vehicle` boolean, no rule inspects door contact, posture, or carried items, and `fmt_hhmm` truncates seconds).

## L0 Frames (Verdict: PASS)
- Time: `0.4872s` | Sampling: `fps=0.5` (every `2.0s`), `long_side=768`, `jpeg_quality=80`, `dedup_threshold=2.5`
- F002-F004 kept: `['F002', 'F003', 'F004']`

| Frame | t (s) | VLM Res | Bytes | Brightness | Dark? | Blur (Laplacian Var) |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| F001 | 0.0 | 462x748 | 27630 | 68.25 | False | 52.24 |
| F002 | 2.0 | 462x748 | 27556 | 67.85 | False | 53.33 |
| F003 | 4.0 | 462x748 | 26421 | 69.47 | False | 51.48 |
| F004 | 6.0 | 462x748 | 27232 | 67.26 | False | 56.62 |
| F005 | 8.0 | 462x748 | 27018 | 73.69 | False | 55.33 |
| F006 | 12.0 | 462x748 | 27674 | 67.81 | False | 53.07 |

## L1 Detection (Verdict: PASS)
- **Detector status**: Optional local detector (`droneguard/video/detector.py`) + geometry `near_vehicle` with `basic_motion_analyze()` fallback.
- F002: [('person', 0.5549)] near_vehicle=False dist=1.0 iou=0.0
- F003: [('motorcycle', 0.2815)] near_vehicle=False dist=1.0 iou=0.0
- F004: [('car', 0.4254), ('person', 0.4229)] near_vehicle=True dist=0.0 iou=0.0783
- Time: `12.6855s`

## L2 VLM + A/B Comparison (Verdict: WEAK)
- Provider: `OpenRouter` | Primary: `qwen/qwen3.8-27b` | Alt tested: `google/gemma-4-31b-it:free` | `timeout=20.0s`, `max_retries=1`
- Schema fields in `ObjectState` (`droneguard/video/vlm.py`): `label, color, make_model, description, activity, zone, adjacent_to_vehicle, confidence` (NO `attire`, `carried_items`, `posture`, `interacting_with`, `body_part_contact`).
- F003 Raw VLM Response (cache/client): ```
{
  "scene": "A person with a backpack is crouching beside a parked car on a dimly lit street at night.",
  "lighting": "night",
  "objects": [
    {
      "label": "person",
      "color": "black",
      "make_model": null,
      "description": "black jacket with backpack",
      "attire": "black jacket",
      "carried_items": [
        "backpack"
      ],
      "posture": "crouching",
      "interacting_with": "vehicle",
      "body_part_contact": "hand_on_door",
      "activity": "crouching",
      "zone": "parked_car_area",
      "adjacent_to_vehicle": true
    ,
    "confidence": 0.9
    },
    {
      "label": "car",
      "color": "silver",
      "make_model": null,
      "description": "silver sedan parked",
      "attire": null,
      "carried_items": [],
      "posture": "unknow
```

### A/B Results on F002, F003, F004
| Frame | Variant | Model | Status | Hoodie? | Backpack? | Door? | Latency (s) |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| F002 | a_current | `qwen/qwen3.8-27b` | ok | False | True | True | 6.049 |
| F002 | b_richer | `qwen/qwen3.8-27b` | ok | False | True | True | 5.96 |
| F002 | c_alt_model | `google/gemma-4-31b-it:free` | http_429 | False | False | False | 0.787 |
| F003 | a_current | `qwen/qwen3.8-27b` | ok | False | True | False | 5.098 |
| F003 | b_richer | `qwen/qwen3.8-27b` | ok | False | True | True | 5.532 |
| F003 | c_alt_model | `google/gemma-4-31b-it:free` | http_429 | False | False | False | 0.7 |
| F004 | a_current | `qwen/qwen3.8-27b` | ok | False | True | True | 5.46 |
| F004 | b_richer | `qwen/qwen3.8-27b` | ok | False | True | True | 4.393 |
| F004 | c_alt_model | `google/gemma-4-31b-it:free` | http_429 | False | False | False | 0.838 |

## L3 Tracking (Verdict: WEAK)
- Entities created (basic path): `4` -> `[('car|-|-', 'car', 'car|-|-'), ('other|-|-', 'other', 'other|-|-'), ('person|-|-', 'person', 'person|-|-'), ('motorcycle|-|-', 'motorcycle', 'motorcycle|-|-')]`
- Static parked car is NOT tracked as an entity in `basic_motion_analyze` (only moving contours trigger `absdiff`).
- `near_vehicle` link: `eval_person_near_vehicle` in `droneguard/rules.py` relies solely on boolean `obj.adjacent_to_vehicle == True`.

## L4 Rules (Verdict: FAIL)
- Registered rules (`RULE_REGISTRY` in `droneguard/rules.py`): `['fire_smoke_hazard (eval_fire_smoke_hazard)', 'night_person (eval_night_person)', 'loitering (eval_loitering)', 'person_near_vehicle (eval_person_near_vehicle)', 'restricted_zone (eval_restricted_zone)', 'low_battery (eval_low_battery)', 'altitude_violation (eval_altitude_violation)', 'repeated_vehicle_entry (eval_repeated_vehicle_entry)']`
- Fired alerts (basic path): `[('night_person', 'high', 'Person detected at parked car during night hours, 02:00.', ['F002']), ('loitering', 'high', 'Person loitering at road, 02:00.', ['F003', 'F004', 'F005'])]`
- No rule uses vehicle door contact, posture, or carried items.
- `unknown` zone source: `basic_motion_analyze()` sets `zone='unknown'`, and `map_frame()` falls back to `'unknown'` via `resolve_zone_alias()`.

## L5 Agent & L6 UI (Verdict: WEAK)
- Replay `'any alerts'`: `intent=alerts`, `slots={}`, `rows=2`, `cited=['F002', 'F003', 'F004', 'F005']`
- Answer: `Found 2 alert(s): [HIGH] Person detected at parked car during night hours, 02:00. at 02:00:02 (F002) | [HIGH] Person loitering at road, 02:00. at 02:00:08 (F003). Frames: F002, F003, F004, F005`
- `02:00.` bug source: `droneguard/rules.py` (`fmt_hhmm(obs.timestamp)` at lines 67, 207, 297, 332, 406, etc.) and `droneguard/timeutil.py` (`fmt_hhmm` returns `HH:MM` without `:SS`).
- Cited vs displayed frames: `get_alerts` in `droneguard/agent/tools.py` sets `frame_id = fids[0]` per alert row (so `F002` appears in text, while `evidence` collects all `frame_ids_json`).
- L6 UI thumbnail selection: `ui/views/ask.py` `_render_evidence_media()` takes `cited_frames[:3]` from `Answer.cited_frames` and renders `st.image(images[fid])` or `st.code(desc)`.