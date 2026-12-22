# DroneGuard 2-Minute Demo Script

Start both apps with one command:

```powershell
python scripts/dev.py
```

Open `http://localhost:3000` in your browser.

---

## 1. Open Session (0:00 – 0:20)
- Confirm the header session picker is on **`video_footage1 (video · demo)`**.
- Point out the **Incident Summary** banner at the top:
  - Severity badge (`CRITICAL`), one-sentence summary, and top recommended action.
  - Exact database counts: **13 Frames**, **25 Detections**, **6 Alerts**, **9 Events**.
  - Simulated-telemetry notice (`Telemetry, clock, and fixed-camera view are simulated.`).

## 2. Critical Alert (0:20 – 0:45)
- In the right-hand **Alerts** tab, click the **Critical** filter pill.
- Highlight the **`Possible vehicle tampering`** alert with its plain-language recommendation and evidence frame chips (`F003`, `F004`, `F005`, `F006`).
- Click **`Acknowledge`** to show persistent alert state outside the read-only demo DB.

## 3. Scrub the Evidence (0:45 – 1:15)
- Click frame chip **`F003`** or drag the **Incident Timeline** playhead below the video stage.
- Point out the SVG bounding boxes (`person` + `car`) aligned directly on the frame, and switch to the **Objects** tab to see `near vehicle` flagged from box geometry.
- Press **`→`** / **`←`** to step frames and **`Space`** to play/pause.
- Briefly click **Telemetry** and **Time in view** in the bottom strip to show battery/altitude thresholds and entity dwell bars.

## 4. Ask a Grounded Question (1:15 – 1:40)
- Click **`Ask`** in the top bar to open the slide-over drawer.
- Click **`Any alerts?`** (or **`What was the person wearing?`**).
- Show the working indicator, the grounded answer, and click one of the **cited frame chips / thumbnails** to jump the playhead directly to that evidence frame.
- Switch to **Chats & Facts** to show saved chat history, Markdown export, and automatically extracted facts.

## 5. Upload a Clip (1:40 – 2:00)
- Click **`Upload`** in the top bar.
- Show drag-and-drop (`.mp4` / `.mov` / `.avi`, 50 MB / 60 s cap), mode choice (**Detailed AI Vision** vs **Quick Basic**), and real SSE progress + Cancel.
- *(Note for hosted Vercel demo: `NEXT_PUBLIC_DEMO_MODE=true` disables Upload and labels it `Upload (local only)` because local Florence-2 requires a machine capable of running the model.)*
