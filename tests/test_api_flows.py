"""API parity and end-to-end flow tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from droneguard import queries
from droneguard.db import connect


def _client(tmp_path: Path) -> TestClient:
    app = create_app(
        demo_db=Path("data/demo.db"),
        state_db=tmp_path / "app_state.db",
        chat_db=tmp_path / "chat.db",
        uploads_dir=tmp_path / "uploads",
    )
    return TestClient(app)


def test_video_footage1_numbers_match_demo_db(tmp_path: Path) -> None:
    client = _client(tmp_path)
    conn = connect(Path("data/demo.db"), read_only=True)
    try:
        db_stats = queries.session_stats(conn, "video_footage1")
    finally:
        conn.close()

    summary = client.get("/sessions/video_footage1/summary").json()
    frames = client.get("/sessions/video_footage1/frames").json()
    detections = client.get("/sessions/video_footage1/detections").json()
    alerts = client.get("/sessions/video_footage1/alerts").json()
    events = client.get("/sessions/video_footage1/events").json()
    telemetry = client.get("/sessions/video_footage1/telemetry").json()

    assert summary["stats"] == db_stats
    assert len(frames) == db_stats["frame_count"]
    assert len(detections) == db_stats["detection_count"]
    assert len(alerts) == db_stats["total_alerts"]
    assert len(events) == db_stats["event_count"]
    assert len(telemetry) == len(frames)
    assert summary["worst_severity"] == "critical"


def test_alert_ack_persists_outside_demo_db(tmp_path: Path) -> None:
    client = _client(tmp_path)
    alerts = client.get("/sessions/video_footage1/alerts").json()
    assert alerts
    aid = alerts[0]["alert_id"]
    assert alerts[0]["acknowledged"] is False

    r_ack = client.post(
        f"/alerts/{aid}/ack",
        json={"session_id": "video_footage1", "acknowledged": True},
    )
    assert r_ack.status_code == 200
    assert r_ack.json()["acknowledged"] is True

    alerts_after = client.get("/sessions/video_footage1/alerts").json()
    matched = next(a for a in alerts_after if a["alert_id"] == aid)
    assert matched["acknowledged"] is True


def test_ask_chat_and_fact_lifecycle(tmp_path: Path) -> None:
    client = _client(tmp_path)
    r_ask = client.post(
        "/sessions/video_footage1/ask",
        json={"question": "Any alerts?"},
    )
    assert r_ask.status_code == 200
    ans = r_ask.json()
    assert ans["chat_id"]
    assert len(ans["cited_frames"]) >= 1
    assert "Found 4 alert" in ans["answer"]
    assert "Frames:" in ans["answer"]

    cid = ans["chat_id"]
    r_msgs = client.get(f"/chats/{cid}/messages")
    assert r_msgs.status_code == 200
    assert len(r_msgs.json()) == 2

    r_patch = client.patch(f"/chats/{cid}", json={"title": "Night audit", "pinned": True})
    assert r_patch.status_code == 200
    assert r_patch.json()["title"] == "Night audit"
    assert r_patch.json()["pinned"] is True

    r_exp = client.get(f"/chats/{cid}/export")
    assert r_exp.status_code == 200
    assert "Night audit" in r_exp.text

    r_facts = client.get("/sessions/video_footage1/facts")
    assert r_facts.status_code == 200

    assert client.delete(f"/chats/{cid}").status_code == 200
    assert client.delete("/sessions/video_footage1/facts").status_code == 200


def test_upload_validation_rejects_bad_inputs(tmp_path: Path) -> None:
    client = _client(tmp_path)
    r_bad_ext = client.post(
        "/uploads/video",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        data={"mode": "basic"},
    )
    assert r_bad_ext.status_code == 400

    r_empty_scen = client.post(
        "/uploads/scenario",
        json={"scenario_json": "   "},
    )
    assert r_empty_scen.status_code == 400


def test_visitor_cookie_is_httponly_and_isolates_chats(tmp_path: Path) -> None:
    app = create_app(
        demo_db=Path("data/demo.db"),
        state_db=tmp_path / "app_state.db",
        chat_db=tmp_path / "chat.db",
        uploads_dir=tmp_path / "uploads",
    )
    v1 = TestClient(app)
    v2 = TestClient(app)

    r_init = v1.get("/sessions")
    assert r_init.status_code == 200
    assert r_init.json() == []
    set_cookie = r_init.headers.get("set-cookie", "").lower()
    assert "dg_visitor_id=" in set_cookie
    assert "httponly" in set_cookie

    r_ask = v1.post("/sessions/video_footage1/ask", json={"question": "Any alerts?"})
    assert r_ask.status_code == 200
    cid = r_ask.json()["chat_id"]

    # Visitor 2 cannot see Visitor 1's chat or messages on the shared sample
    assert v2.get("/sessions/video_footage1/chats").json() == []
    assert v2.get(f"/chats/{cid}/messages").status_code == 404
    assert v2.get(f"/chats/{cid}/export").status_code == 404
    assert v2.delete(f"/chats/{cid}").status_code == 404


def test_job_status_endpoint_is_owner_scoped(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    app = create_app(
        demo_db=Path("data/demo.db"),
        state_db=tmp_path / "app_state.db",
        chat_db=tmp_path / "chat.db",
        uploads_dir=tmp_path / "uploads",
    )
    v1 = TestClient(app)
    v2 = TestClient(app)

    vid_path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (160, 120))
    for i in range(4):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:, :] = (i * 40, i * 20, 20)
        writer.write(frame)
    writer.release()

    r_up = v1.post(
        "/uploads/video",
        files={"file": ("tiny.mp4", vid_path.read_bytes(), "video/mp4")},
        data={"mode": "basic", "session_id": "v1_tiny"},
    )
    assert r_up.status_code == 200
    job_id = r_up.json()["job_id"]

    # Owner can poll job status; stranger gets 404
    r_job = v1.get(f"/jobs/{job_id}")
    assert r_job.status_code == 200
    assert r_job.json()["session_id"] == "v1_tiny"
    assert v2.get(f"/jobs/{job_id}").status_code == 404
    assert v2.post(f"/jobs/{job_id}/cancel").status_code == 404


def test_rate_limit_and_ttl_cleanup(tmp_path: Path, monkeypatch) -> None:
    from datetime import datetime, timedelta, timezone
    from backend.state import _connect_state, cleanup_expired_uploads, register_uploaded_session

    monkeypatch.setenv("DRONEGUARD_RATE_LIMIT_PER_MIN", "2")
    app = create_app(
        demo_db=Path("data/demo.db"),
        state_db=tmp_path / "app_state.db",
        chat_db=tmp_path / "chat.db",
        uploads_dir=tmp_path / "uploads",
    )
    client = TestClient(app)
    assert client.post("/sessions/video_footage1/ask", json={"question": "Any alerts?"}).status_code == 200
    assert client.post("/sessions/video_footage1/ask", json={"question": "Any alerts?"}).status_code == 200
    r3 = client.post("/sessions/video_footage1/ask", json={"question": "Any alerts?"})
    assert r3.status_code == 429

    # TTL cleanup removes expired uploads
    old_db = tmp_path / "uploads" / "old_sess.db"
    old_db.parent.mkdir(parents=True, exist_ok=True)
    old_db.write_bytes(b"sqlite")
    register_uploaded_session("old_sess", old_db, "text", visitor_id="v_1", state_db=tmp_path / "app_state.db")
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat()
    conn = _connect_state(tmp_path / "app_state.db")
    conn.execute("UPDATE uploaded_sessions SET created_at = ? WHERE session_id = 'old_sess'", (old_ts,))
    conn.commit()
    conn.close()

    removed = cleanup_expired_uploads(ttl_hours=24.0, uploads_dir=tmp_path / "uploads", state_db=tmp_path / "app_state.db")
    assert removed == 1
    assert not old_db.exists()



