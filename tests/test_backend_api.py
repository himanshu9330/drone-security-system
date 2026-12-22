"""FastAPI backend endpoint tests using TestClient and isolated temp DBs."""

from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np

from backend.app import create_app


def _make_client(tmp_path: Path) -> tuple[TestClient, Path, Path, Path, Path]:
    demo_db = Path("data/demo.db")
    state_db = tmp_path / "app_state.db"
    chat_db = tmp_path / "chat.db"
    uploads_dir = tmp_path / "uploads"
    app = create_app(
        demo_db=demo_db,
        state_db=state_db,
        chat_db=chat_db,
        uploads_dir=uploads_dir,
    )
    return TestClient(app), demo_db, state_db, chat_db, uploads_dir


def test_health_docs_and_cors(tmp_path: Path) -> None:
    client, *_ = _make_client(tmp_path)
    r_h = client.get("/health")
    assert r_h.status_code == 200
    body = r_h.json()
    assert body["status"] == "ok"
    assert "vision_backend" in body

    r_docs = client.get("/docs")
    assert r_docs.status_code == 200

    r_cors = client.options(
        "/health",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    assert r_cors.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_sessions_frames_detections_alerts_events_telemetry_and_ack(tmp_path: Path) -> None:
    client, demo_db, state_db, chat_db, uploads_dir = _make_client(tmp_path)
    r_sess = client.get("/sessions")
    assert r_sess.status_code == 200
    # Demo data is never listed in visitor history
    assert r_sess.json() == []
    assert "dg_visitor_id" in client.cookies

    r_sum = client.get("/sessions/video_footage1/summary")
    assert r_sum.status_code == 200
    assert r_sum.json()["session_id"] == "video_footage1"
    assert "simulated" in r_sum.json()["simulated_notice"].lower()

    r_frames = client.get("/sessions/video_footage1/frames")
    assert r_frames.status_code == 200
    frames = r_frames.json()
    assert len(frames) >= 1

    # FTS search query
    r_fts = client.get("/sessions/video_footage1/frames", params={"q": "car"})
    assert r_fts.status_code == 200

    r_det = client.get("/sessions/video_footage1/detections")
    assert r_det.status_code == 200
    r_ev = client.get("/sessions/video_footage1/events")
    assert r_ev.status_code == 200
    r_tel = client.get("/sessions/video_footage1/telemetry")
    assert r_tel.status_code == 200
    assert len(r_tel.json()) == len(frames)

    # Frame image served by DB lookup (no client path)
    img_fid = next((f["frame_id"] for f in frames if f["has_image"]), None)
    if img_fid:
        r_img = client.get(f"/frames/video_footage1/{img_fid}/image")
        assert r_img.status_code == 200
        assert r_img.headers["content-type"].startswith("image/")

    assert client.get("/frames/video_footage1/NO_SUCH_FRAME/image").status_code == 404

    # Alerts + persisted Ack outside demo.db
    r_al = client.get("/sessions/video_footage1/alerts")
    assert r_al.status_code == 200
    alerts = r_al.json()
    assert len(alerts) >= 1
    aid = alerts[0]["alert_id"]
    assert alerts[0]["acknowledged"] is False

    r_ack = client.post(f"/alerts/{aid}/ack", json={"session_id": "video_footage1", "acknowledged": True})
    assert r_ack.status_code == 200
    assert r_ack.json()["acknowledged"] is True

    # Survives app restart for the same visitor
    client2 = TestClient(
        create_app(demo_db=demo_db, state_db=state_db, chat_db=chat_db, uploads_dir=uploads_dir)
    )
    client2.cookies.update(client.cookies)
    alerts2 = client2.get("/sessions/video_footage1/alerts").json()
    assert next(a for a in alerts2 if a["alert_id"] == aid)["acknowledged"] is True


def test_scenario_upload_survives_restart_and_validation(tmp_path: Path) -> None:
    client, demo_db, state_db, chat_db, uploads_dir = _make_client(tmp_path)

    bad = client.post("/uploads/scenario", json={"scenario_json": "{bad json"})
    assert bad.status_code == 400

    scen = {
        "scenario_id": "api_scen",
        "date": "2026-12-10",
        "frames": [
            {
                "frame_id": "S001",
                "time": "23:15:00",
                "text": "person in black hoodie at back yard",
                "telemetry": {
                    "lat": 20.2961,
                    "lon": 85.8245,
                    "altitude_m": 25.0,
                    "battery_pct": 80,
                    "location": "back_yard",
                    "status": "monitoring",
                    "heading_deg": 90,
                },
            }
        ],
    }
    ok = client.post("/uploads/scenario", json={"scenario_json": json.dumps(scen), "session_id": "api_scen_1"})
    assert ok.status_code == 200
    assert ok.json()["frame_count"] == 1

    # Recreate app to prove session registry persists across restart for the same visitor cookie
    client2 = TestClient(
        create_app(demo_db=demo_db, state_db=state_db, chat_db=chat_db, uploads_dir=uploads_dir)
    )
    client2.cookies.update(client.cookies)
    sids = {s["session_id"] for s in client2.get("/sessions").json()}
    assert "api_scen_1" in sids

    # A different visitor without the cookie does not see Visitor 1's session
    stranger = TestClient(
        create_app(demo_db=demo_db, state_db=state_db, chat_db=chat_db, uploads_dir=uploads_dir)
    )
    assert stranger.get("/sessions").json() == []
    assert stranger.get("/sessions/api_scen_1/summary").status_code == 404
    assert stranger.delete("/sessions/api_scen_1").status_code == 404

    # Owner can delete their own session
    assert client2.delete("/sessions/api_scen_1").status_code == 200
    assert client2.get("/sessions").json() == []
    assert client2.get("/sessions/api_scen_1/summary").status_code == 404


def test_video_upload_validation_sse_and_cancel(tmp_path: Path) -> None:
    client, *_ = _make_client(tmp_path)

    # Unsupported extension
    r_bad = client.post(
        "/uploads/video",
        files={"file": ("bad.txt", b"hello", "text/plain")},
    )
    assert r_bad.status_code == 400

    # Valid tiny mp4 in basic mode
    mp4 = tmp_path / "tiny.mp4"
    w = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (120, 90))
    for i in range(6):
        fr = np.full((90, 120, 3), i * 30, dtype=np.uint8)
        w.write(fr)
    w.release()

    r_up = client.post(
        "/uploads/video",
        files={"file": ("tiny.mp4", mp4.read_bytes(), "video/mp4")},
        data={"session_id": "tiny_api_vid", "mode": "basic"},
    )
    assert r_up.status_code == 200
    jid = r_up.json()["job_id"]

    # SSE stream completes
    with client.stream("GET", f"/jobs/{jid}/events") as resp:
        assert resp.status_code == 200
        lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]
        assert len(lines) >= 1
        last_evt = json.loads(lines[-1][6:])
        assert last_evt["status"] in {"done", "cancelled", "error"}

    # Cancel endpoint works on active or known job
    r_cancel = client.post(f"/jobs/{jid}/cancel")
    assert r_cancel.status_code == 200


def test_ask_chats_export_and_facts_endpoints(tmp_path: Path) -> None:
    client, *_ = _make_client(tmp_path)
    r_ask = client.post(
        "/sessions/text_emergency/ask",
        json={"question": "Any alerts?"},
    )
    assert r_ask.status_code == 200
    ans = r_ask.json()
    cid = ans["chat_id"]
    assert "alert" in ans["answer"].lower()

    # Chats list, messages, rename, pin, export
    chats = client.get("/sessions/text_emergency/chats").json()
    assert any(c["id"] == cid for c in chats)
    msgs = client.get(f"/chats/{cid}/messages").json()
    assert len(msgs) == 2

    patched = client.patch(f"/chats/{cid}", json={"title": "Emergency Check", "pinned": True}).json()
    assert patched["title"] == "Emergency Check"
    assert patched["pinned"] is True

    exp = client.get(f"/chats/{cid}/export")
    assert exp.status_code == 200
    assert "Emergency Check" in exp.text

    # Facts list & delete & clear
    facts = client.get("/sessions/text_emergency/facts").json()
    if facts:
        fid = facts[0]["id"]
        assert client.delete(f"/facts/{fid}").status_code == 200
    assert client.delete("/sessions/text_emergency/facts").status_code == 200

    # Delete & clear chats
    assert client.delete(f"/chats/{cid}").status_code == 200
    assert client.delete("/sessions/text_emergency/chats").status_code == 200
