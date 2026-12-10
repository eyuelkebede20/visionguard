"""Automated tests for GPU device selection, multi-camera coordinator, DbWriter, config validation, and APIs."""

import os
import sys
import threading

import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from camera_engine.coordinator import OccupancyCoordinator
from camera_engine.manager import MultiCameraManager
from database.db_manager import (
    DatabaseManager,
    _translate_sql_for_postgres,
    mask_camera_source,
    validate_camera_configs,
)
from database.db_writer import DbWriter
from inference.device import get_gpu_status, resolve_device
from inference.engine import InferenceEngine
from occupancy_tracker import OccupancyTracker, TrackState


def test_device_resolution_and_gpu_status():
    dev, half = resolve_device("cpu", half=True)
    assert dev == "cpu"
    assert half is False

    status = get_gpu_status(PROJECT_ROOT)
    assert "cuda_available" in status
    assert "device_name" in status
    assert "torch_version" in status


def test_inference_engine_oom_fallback(monkeypatch):
    eng = InferenceEngine(model_path=os.path.join(PROJECT_ROOT, "yolov8n.pt"), device="cpu", half=False, imgsz=640)
    # Simulate CUDA device stepping down imgsz and falling back to CPU on OOM
    eng.device = "cuda:0"
    eng.half = True
    calls = []

    def fake_invoke(dev, use_half, sz):
        calls.append((dev, use_half, sz))
        if dev != "cpu":
            raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
        return ["ok"]

    res = eng._run_with_oom_fallback(fake_invoke, 640)
    assert res == ["ok"]
    assert calls[0] == ("cuda:0", True, 640)
    assert calls[1] == ("cuda:0", True, 480)
    assert calls[2] == ("cpu", False, 480)
    assert eng.device == "cpu"
    assert eng.half is False


def test_config_validation_and_credential_masking(monkeypatch):
    assert mask_camera_source("rtsp://admin:SuperSecret99@192.168.1.51:554/stream") == "rtsp://***@192.168.1.51:554/stream"

    # Missing env var on enabled camera fails loudly
    monkeypatch.delenv("TEST_MISSING_CAM_URL", raising=False)
    with pytest.raises(ValueError, match="TEST_MISSING_CAM_URL"):
        validate_camera_configs({
            "cameras": [{"id": "c1", "source": "${TEST_MISSING_CAM_URL}", "enabled": True}]
        }, strict=True)

    # Duplicate camera ids fail loudly
    with pytest.raises(ValueError, match="Duplicate camera id"):
        validate_camera_configs({
            "cameras": [
                {"id": "dup", "source": 0, "enabled": True},
                {"id": "dup", "source": 1, "enabled": True},
            ]
        }, strict=True)

    # entry_line_ratio >= exit_line_ratio fails
    with pytest.raises(ValueError, match="entry_line_ratio"):
        validate_camera_configs({
            "cameras": [
                {"id": "c1", "source": 0, "entry_line_ratio": 0.7, "exit_line_ratio": 0.5}
            ]
        }, strict=True)

    # Valid env var substitution + masking
    monkeypatch.setenv("TEST_CAM_URL", "rtsp://guard:Pass123@10.0.0.15:554/h264")
    cams = validate_camera_configs({
        "cameras": [{"id": "gate", "name": "Gate", "source": "${TEST_CAM_URL}", "enabled": True}]
    }, strict=True)
    assert cams[0]["source"] == "rtsp://guard:Pass123@10.0.0.15:554/h264"
    assert "Pass123" not in cams[0]["masked_source"]
    assert cams[0]["masked_source"] == "rtsp://***@10.0.0.15:554/h264"


def test_db_writer_concurrent_writes_and_migrations(tmp_path):
    db_file = str(tmp_path / "writer.db")
    db = DatabaseManager(db_path=db_file)
    # Calling migrations a second time must be idempotent
    db._ensure_schema_migrations()

    pg_blob, wants_id = _translate_sql_for_postgres(
        "CREATE TABLE face_embeddings (id INTEGER PRIMARY KEY AUTOINCREMENT, embedding BLOB)"
    )
    assert "BYTEA" in pg_blob
    assert "SERIAL PRIMARY KEY" in pg_blob
    assert wants_id is False

    writer = DbWriter(db_path=db_file)
    writer.start()

    errors = []

    def worker(idx):
        try:
            for j in range(10):
                writer.enqueue(
                    "record_occupancy_event",
                    track_id=idx * 100 + j,
                    person_type="UNKNOWN",
                    person_id="UNKNOWN",
                    person_name="Unknown Person",
                    event_type="ENTRY",
                    current_occupancy=1,
                    confidence=0.0,
                    camera_id=f"cam_{idx % 2}",
                    camera_name=f"Cam {idx % 2}",
                )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert writer.flush(timeout=10.0)
    writer.stop()
    assert not errors
    assert writer.writes_failed == 0
    events = db.get_recent_events(limit=100)
    assert len(events) == 60
    assert {e.get("camera_id") for e in events} == {"cam_0", "cam_1"}


def test_coordinator_identity_set_directions_and_concurrency(tmp_path):
    db_file = str(tmp_path / "coord.db")
    db = DatabaseManager(db_path=db_file)
    db.upsert_employee("Emp001", "Alice", department="ICT", position="Eng")
    writer = DbWriter(db_path=db_file)
    writer.start()
    coord = OccupancyCoordinator(db=db, db_writer=writer, capacity_limit=20)

    # 1. Enter on cam_0, exit on cam_1 -> returns to 0
    e1 = coord.handle_entry("cam_0", "Front", "entry_exit", 1, "KNOWN", "Emp001", "Alice", 35.0)
    assert e1["current_occupancy"] == 1
    assert coord.get_metrics()["known_inside"] == 1

    # Duplicate entry anomaly does not double-count
    e_dup = coord.handle_entry("cam_0", "Front", "entry_exit", 2, "KNOWN", "Emp001", "Alice", 35.0)
    assert e_dup.get("duplicate_anomaly") is True
    assert coord.get_metrics()["current_occupancy"] == 1

    # Exit on cam_1 removes Alice from inside set
    ex1 = coord.handle_exit("cam_1", "Back", "entry_exit", 9, "KNOWN", "Emp001", "Alice", 35.0)
    assert ex1["current_occupancy"] == 0
    assert coord.get_metrics()["known_inside"] == 0

    # 2. Monitor-only never changes counts
    assert coord.handle_entry("cam_2", "Hall", "monitor_only", 3, "UNKNOWN", "UNKNOWN", "Unknown", 0.0) is None
    assert coord.get_metrics()["current_occupancy"] == 0

    # 3. Attendance-only marks attendance without changing occupancy
    db.upsert_employee("Emp002", "Bob", department="HR", position="Lead")
    att_ev = coord.handle_entry("cam_3", "Desk", "attendance_only", 4, "KNOWN", "Emp002", "Bob", 30.0)
    assert att_ev is not None
    assert coord.get_metrics()["current_occupancy"] == 0

    # 4. Concurrent unknown entries & exits maintain invariant and non-negative bounds
    def burst():
        for i in range(15):
            coord.handle_entry("cam_0", "Front", "entry_exit", 100 + i, "UNKNOWN", "UNKNOWN", "Unknown", 0.0)
        for i in range(20):
            coord.handle_exit("cam_1", "Back", "entry_exit", 200 + i, "UNKNOWN", "UNKNOWN", "Unknown", 0.0)

    ts = [threading.Thread(target=burst) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    m = coord.get_metrics()
    assert m["current_occupancy"] == m["known_inside"] + m["unknown_inside"]
    assert m["current_occupancy"] >= 0
    writer.flush(timeout=10.0)
    writer.stop()


def test_direction_mode_and_track_isolation(tmp_path):
    db_file = str(tmp_path / "iso.db")
    t_entry_only = OccupancyTracker(
        db_path=db_file,
        enable_face_recognition=False,
        camera_id="cam_a",
        direction_mode="entry_only",
        device="cpu",
        half_precision=False,
    )
    t_exit_only = OccupancyTracker(
        db_path=db_file,
        enable_face_recognition=False,
        camera_id="cam_b",
        direction_mode="exit_only",
        device="cpu",
        half_precision=False,
    )

    entry_y = t_entry_only.entry_line[0][1]
    exit_y = t_entry_only.exit_line[0][1]

    tr_a = TrackState(1, (200, entry_y - 20), timestamp=10.0)
    # entry_only accepts entry
    ev_in = t_entry_only._evaluate_crossing(tr_a, (200, entry_y - 20), (200, entry_y + 25), curr_time=11.0)
    assert ev_in is not None and ev_in["event_type"] == "ENTRY"
    # entry_only ignores exit
    ev_out_blocked = t_entry_only._evaluate_crossing(tr_a, (200, exit_y + 25), (200, exit_y - 25), curr_time=15.0)
    assert ev_out_blocked is None

    tr_b = TrackState(1, (200, entry_y - 20), timestamp=10.0)
    # exit_only ignores entry
    assert t_exit_only._evaluate_crossing(tr_b, (200, entry_y - 20), (200, entry_y + 25), curr_time=11.0) is None
    # exit_only allows exit
    ev_out_ok = t_exit_only._evaluate_crossing(tr_b, (200, exit_y + 25), (200, exit_y - 25), curr_time=15.0)
    assert ev_out_ok is not None and ev_out_ok["event_type"] == "EXIT"


def test_multicam_lock_prevents_second_owner(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "lock.db"))
    settings = {
        "runtime": {"multi_camera_enabled": True},
        "inference": {"device": "cpu", "half_precision": False, "target_fps_per_camera": 5},
        "cameras": [{"id": "c0", "name": "Test", "source": 999, "enabled": True, "enable_simulated_fallback": True}],
        "capacity": {"limit": 10},
    }
    m1 = MultiCameraManager(db=db, settings=settings, project_root=str(tmp_path))
    m2 = MultiCameraManager(db=db, settings=settings, project_root=str(tmp_path))
    m1.start()
    try:
        with pytest.raises(RuntimeError, match="already owns the cameras"):
            m2.start()
    finally:
        m1.shutdown()


def test_new_api_endpoints_and_rbac(isolated_app):
    from tests.test_web_security_and_rbac import _extract_csrf_token, _setup_and_login

    client = isolated_app.app.test_client()
    _setup_and_login(client)

    # Admin can inspect /api/cameras, snapshot, /api/live-status, and /api/health/gpu
    r_cams = client.get("/api/cameras")
    assert r_cams.status_code == 200
    assert r_cams.get_json()["ok"] is True

    r_snap = client.get("/api/cameras/cam_0/snapshot.jpg")
    assert r_snap.status_code == 200
    assert r_snap.mimetype == "image/jpeg"
    assert "no-store" in r_snap.headers.get("Cache-Control", "")

    r_live = client.get("/api/live-status")
    assert r_live.status_code == 200
    assert r_live.get_json()["ok"] is True

    r_gpu = client.get("/api/health/gpu")
    assert r_gpu.status_code == 200
    assert "gpu" in r_gpu.get_json()

    # Create Viewer and confirm RBAC blocks /api/health/gpu and /api/recognition/re-embed
    dash = client.get("/dashboard")
    tok = _extract_csrf_token(dash.data)
    client.post(
        "/system-health/users/create",
        data={"csrf_token": tok, "username": "v_gpu", "password": "ViewerPass123", "role": "Viewer"},
    )
    client.get("/logout")
    with isolated_app.db.get_connection() as conn:
        conn.execute("UPDATE app_users SET must_change_password = 0 WHERE username = 'v_gpu'")

    lp = client.get("/login")
    ltok = _extract_csrf_token(lp.data)
    client.post("/login", data={"csrf_token": ltok, "username": "v_gpu", "password": "ViewerPass123"})

    assert client.get("/api/cameras").status_code == 200
    assert client.get("/api/health/gpu").status_code == 403
    vtok = _extract_csrf_token(client.get("/dashboard").data)
    assert client.post("/api/recognition/re-embed", data={"csrf_token": vtok}).status_code == 403


def test_coordinator_seeded_restart_preserves_counts(tmp_path):
    db_file = str(tmp_path / "seeded_coord.db")
    db = DatabaseManager(db_path=db_file)
    db.update_daily_summary(
        total_entries=2, total_exits=0, peak_occupancy=2, current_occupancy=2, known_inside=2, unknown_inside=0
    )
    coord = OccupancyCoordinator(db=db, db_writer=None, capacity_limit=20)
    assert coord.get_metrics()["known_inside"] == 2

    ev = coord.handle_entry("cam_0", "Front", "entry_exit", 11, "KNOWN", "Emp003", "Carol", 40.0)
    assert ev["current_occupancy"] == 3
    assert coord.get_metrics()["known_inside"] == 3

    # Unknown enters then upgrades -> total occupancy must remain constant (4 -> 4)
    coord.handle_entry("cam_0", "Front", "entry_exit", 12, "UNKNOWN", "UNKNOWN", "Unknown", 0.0)
    assert coord.get_metrics()["current_occupancy"] == 4
    coord.upgrade_identity("cam_0", 12, "Emp004", "Dave", 38.0)
    m = coord.get_metrics()
    assert m["known_inside"] == 4
    assert m["unknown_inside"] == 0
    assert m["current_occupancy"] == 4
