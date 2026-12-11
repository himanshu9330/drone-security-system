# DroneGuard Scale Benchmark

## Synthetic Index Summary
- Frames indexed: **100,000**
- Events indexed: **5,000**
- Alerts indexed: **1,000**
- Build time: **5.02 s**
- SQLite DB size: **41.05 MB** (43,048,960 bytes)

## Query Latency (Median of 20 Runs)

| Query | Median Latency (ms, 20 runs) | Rows Returned |
| --- | ---: | ---: |
| `frames_between (10-min window)` | 52.888 | 600 |
| `frames_with_object(label="truck")` | 119.697 | 5000 |
| `search_text("person near vehicle")` | 482.915 | 15000 |
| `alerts(severity="high")` | 5.453 | 250 |

## Daily VLM Call Volume & Latency Calculations (Per Drone)

- Unfiltered 1 FPS stream (`86,400 s/day * 1 fps`): **86,400 calls/day**
- After 10% change gating (`86,400 * 0.10`): **8,640 calls/day**
- After change gating + cheap pixel-diff/motion pre-filter at 2% (`86,400 * 0.02`): **1,728 calls/day**
- Disk cache (`sha256(image + system_prompt + user_text + model + v1)`): static/unchanged scenes or replayed segments hit cache with ~0 ms network latency; at a 50% cache hit rate on 2% filtered frames, network calls drop to **864 calls/day**.
- Measured per-call VLM latency (from `data/vlm_run_stats.json`): **1.620 s/call** -> **2,799.0 s/day** at 2% (1,399.5 s/day with 50% cache hits).

## Reflection

TODO(me)
