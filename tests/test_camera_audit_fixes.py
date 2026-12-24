"""Automated tests for Camera Engine, Shared Pipeline, Concurrency, and Anti-Spoof Gating audit fixes."""

import os
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from camera_engine.manager import MultiCameraManager
from camera_engine.reader import CameraReader
from database.db_manager import DatabaseManager
from inference.engine import InferenceEngine
from occupancy_tracker import OccupancyTracker, TrackState


class _FakeDbWriter:
    """In-memory DbWriter double capturing enqueued calls for assertions."""

    def __init__(self):
        self.calls = []
        self._lock = threading.Lock()

    def enqueue(self, method_name, *args, **kwargs):
        with self._lock:
            self.calls.append((method_name, args, kwargs))
        return True

    def enqueue_critical(self, method_name, *args, **kwargs):
        return self.enqueue(method_name, *args, **kwargs)


class _FakeBox:
    def __init__(self, track_id, xyxy, cls_id=0):
        self.id = [track_id] if track_id is not None else None
        self.xyxy = [xyxy]
        self.cls = [cls_id]


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


def test_camera_reader_simulated_failover_reminder_and_recovery(monkeypatch):
    writer = _FakeDbWriter()
    hw_state = {"available": False, "read_ok": False, "released": []}
    live_frame = np.full((560, 1040, 3), 90, dtype=np.uint8)

    class FakeVideoCapture:
        def __init__(self, source, *args, **kwargs):
            self.source = source
            self.opened = bool(hw_state["available"])
            self.released = False

        def isOpened(self):
            return self.opened and not self.released

        def set(self, prop, val):
            return True

        def read(self):
            if self.isOpened() and hw_state["read_ok"]:
                return True, live_frame.copy()
            return False, None

        def release(self):
            self.released = True
            hw_state["released"].append(self.source)

    monkeypatch.setattr(cv2, "VideoCapture", FakeVideoCapture)

    reader = CameraReader(
        {
            "id": "cam_p1",
            "name": "Gate Probe",
            "source": 99,
            "masked_source": "99",
            "capture_width": 640,
            "capture_height": 360,
            "enable_simulated_fallback": True,
            "reprobe_interval_sec": 0.05,
            "simulated_reminder_sec": 0.05,
        },
        db_writer=writer,
    )

    assert reader._open_source() is True
    assert reader.using_simulated is True
    assert reader.status == "SIMULATED"
    assert reader.simulated_since is not None
    assert any(c[2].get("alert_type") == "CAMERA_OFFLINE" for c in writer.calls)

    # Failed reprobe keeps SimulatedCamera intact and populates last_reprobe_at
    sim_cap = reader._cap
    ok_sim, sim_frame = sim_cap.read()
    assert ok_sim is True and sim_frame is not None

    assert reader._reprobe_real_source(now=reader.simulated_since + 1.0) is False
    assert reader.using_simulated is True
    assert reader.status == "SIMULATED"
    assert reader._cap is sim_cap
    assert sim_cap.isOpened() is True
    assert reader.get_status()["last_reprobe_at"] is not None

    # Reminder fires once simulated_reminder_sec elapses
    reader._check_simulated_maintenance(now=reader.simulated_since + 1.5)
    assert any(c[2].get("alert_type") == "CAMERA_OFFLINE_REMINDER" for c in writer.calls)

    # Hardware comes back online -> reprobe swaps back to real capture and emits CAMERA_RECOVERED
    hw_state["available"] = True
    hw_state["read_ok"] = True
    assert reader._reprobe_real_source(now=reader.simulated_since + 2.0) is True
    assert reader.using_simulated is False
    assert reader.status == "ONLINE"
    assert reader.last_error == ""
    assert reader._offline_alerted is False
    assert reader.simulated_since is None
    assert sim_cap.isOpened() is False
    assert any(c[2].get("alert_type") == "CAMERA_RECOVERED" for c in writer.calls)
    st = reader.get_status()
    assert st["simulated_since"] is None
    assert st["hardware_online"] is True
    reader.stop()


def test_multicam_shares_engine_and_recognizer_and_checks_vram_budget(tmp_path, monkeypatch):
    db = DatabaseManager(db_path=str(tmp_path / "shared_mc.db"))
    settings = {
        "runtime": {"multi_camera_enabled": True},
        "inference": {"device": "auto", "half_precision": False, "target_fps_per_camera": 5},
        "recognition": {"backend": "lbph"},
        "cameras": [
            {"id": "c0", "name": "Cam 0", "source": 990, "enabled": True, "enable_simulated_fallback": True},
            {"id": "c1", "name": "Cam 1", "source": 991, "enabled": True, "enable_simulated_fallback": True},
        ],
        "capacity": {"limit": 20},
    }

    monkeypatch.setattr(
        "camera_engine.manager.get_gpu_status",
        lambda project_root=None: {
            "cuda_available": True,
            "device_name": "NVIDIA GeForce RTX 3050 Laptop GPU",
            "vram_total_mb": 4096.0,
        },
    )

    mgr = MultiCameraManager(db=db, settings=settings, project_root=str(tmp_path))
    mgr.start()
    try:
        assert len(mgr.pipelines) == 2
        t0 = mgr.pipelines["c0"].tracker
        t1 = mgr.pipelines["c1"].tracker

        # Single shared InferenceEngine & StagedFaceRecognizer across pipelines
        assert t0.engine is mgr.shared_engine
        assert t1.engine is mgr.shared_engine
        assert t0.staged_recognizer is mgr.shared_face_recognizer
        assert t1.staged_recognizer is mgr.shared_face_recognizer

        # P3: Low-VRAM budget warning populated for >1 GPU camera on <= 4096 MB GPU
        assert mgr.vram_budget_warning is not None
        assert "4096" in mgr.vram_budget_warning

        # reload_face_model refreshes the shared recognizer exactly once
        refresh_calls = []
        orig_refresh = mgr.shared_face_recognizer.refresh_gallery

        def counting_refresh():
            refresh_calls.append(1)
            return orig_refresh()

        monkeypatch.setattr(mgr.shared_face_recognizer, "refresh_gallery", counting_refresh)
        mgr.reload_face_model()
        assert len(refresh_calls) == 1
    finally:
        mgr.shutdown()


def test_inference_engine_isolates_trackers_per_key():
    eng = InferenceEngine(model_path=os.path.join(PROJECT_ROOT, "yolov8n.pt"), device="cpu", half=False, imgsz=320)
    predictor = SimpleNamespace(trackers=["tracker_init"], vid_path=[""])
    seen_before = []

    def fake_track(**kwargs):
        seen_before.append(list(predictor.trackers))
        if not predictor.trackers:
            predictor.trackers = [f"fresh_{len(seen_before)}"]
        return []

    eng.model = SimpleNamespace(predictor=predictor, track=fake_track)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    eng.track(frame, tracker_key="cam_a")
    eng.track(frame, tracker_key="cam_b")
    eng.track(frame, tracker_key="cam_a")

    assert seen_before[0] == []
    assert seen_before[1] == []
    assert seen_before[2] == ["fresh_1"]
    assert eng._trackers_by_key["cam_a"] == ["fresh_1"]
    assert eng._trackers_by_key["cam_b"] == ["fresh_2"]


def test_occupancy_tracker_concurrent_process_frame_and_async_writer(tmp_path):
    db_file = str(tmp_path / "concurrent.db")
    tracker = OccupancyTracker(
        db_path=db_file,
        enable_face_recognition=False,
        device="cpu",
        half_precision=False,
        flow_counting_enabled=True,
    )

    frame_counter = {"n": 0}
    counter_lock = threading.Lock()

    def fake_track(frame, **kwargs):
        with counter_lock:
            frame_counter["n"] += 1
            step = frame_counter["n"]
        y = 100 + (step % 4) * 90
        return [_FakeResult([_FakeBox(10 + (step % 3), (100, y, 220, y + 120))])]

    tracker.engine.track = fake_track
    frame = np.full((560, 1040, 3), 40, dtype=np.uint8)
    errors = []

    def worker(worker_id):
        try:
            for i in range(15):
                tracker.process_frame(frame, custom_timestamp=1000.0 + worker_id * 100 + i, annotate=False)
                if i % 5 == 0:
                    tracker.reconcile_occupancy(persist=False)
                    tracker.set_flow_counting_enabled(True)
                    tracker.get_latest_recognized_employee()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(idx,)) for idx in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)

    assert not errors, f"Concurrency errors: {errors}"
    m = tracker.get_metrics()
    assert m["current_occupancy"] == m["known_inside"] + m["unknown_inside"]
    assert m["current_occupancy"] >= 0

    # Queue an async snapshot and verify flush_image_writer + shutdown persist it
    async_path = str(tmp_path / "async_snap" / "test.jpg")
    assert tracker._enqueue_image_write(async_path, frame) is True
    assert tracker.flush_image_writer(timeout=2.0) is True
    assert os.path.isfile(async_path)
    assert tracker.shutdown(timeout=2.0) is True


def test_anti_spoofing_gates_attendance_and_autocollect_and_tracks_metadata(tmp_path, monkeypatch):
    db_file = str(tmp_path / "spoof_gate.db")
    cap_dir = tmp_path / "captured_photos"
    face_dir = tmp_path / "face_db"
    db = DatabaseManager(db_path=db_file)
    db.upsert_employee("Emp001", "Alice", department="ICT", position="Engineer")

    tracker = OccupancyTracker(
        db_path=db_file,
        enable_face_recognition=True,
        device="cpu",
        half_precision=False,
        flow_counting_enabled=False,
        captured_photos_dir=str(cap_dir),
        face_db_dir=str(face_dir),
    )
    tracker.auto_collect_enabled = True
    tracker.detection_target_mode = "face_and_body"  # independent of the local settings.yaml

    try:
        # Pretend face recognizer matched Emp001 with high confidence
        monkeypatch.setattr(
            tracker,
            "_attempt_face_recognition",
            lambda frame, bbox: ("KNOWN", "Emp001", "Alice", 0.85),
        )
        monkeypatch.setattr(
            tracker.engine,
            "track",
            lambda frame, **kwargs: [_FakeResult([_FakeBox(77, (50, 50, 250, 350))])],
        )

        # Pure white glare spoof frame -> check_face_liveness returns False
        glare_frame = np.full((480, 640, 3), 255, dtype=np.uint8)
        for step in range(3):
            tracker.process_frame(glare_frame, custom_timestamp=200.0 + step, annotate=False)

        track = tracker.tracks[77]
        assert track.spoof_rejected is True
        assert track.liveness_ok is False
        assert track.person_type == "UNKNOWN"
        assert track.attendance_marked is False

        # Attendance must NOT be marked for spoofed frame
        assert len(db.get_attendance_records()) == 0
        # Auto-collect must NOT write photos for spoofed frame
        assert not (cap_dir / "Emp001").exists() or len(os.listdir(cap_dir / "Emp001")) == 0
        # SPOOF_SUSPECTED alert must be emitted
        alerts = db.get_security_alerts(limit=50)
        assert any(a["alert_type"] == "SPOOF_SUSPECTED" for a in alerts)

        # Even if a track was previously KNOWN, spoofed frame must block _maybe_collect_verified_photo
        live_track = TrackState(88, (150, 200), timestamp=300.0)
        live_track.person_type = "KNOWN"
        live_track.person_id = "Emp001"
        live_track.person_name = "Alice"
        live_track.confidence = 0.85
        assert tracker._maybe_collect_verified_photo(glare_frame, (50, 50, 250, 350), live_track) is False
        assert live_track.spoof_rejected is True
        assert live_track.liveness_ok is False

        # ML-5 & ML-9: Verify recognition_backend, person_type (UNCERTAIN/KNOWN), and liveness_ok
        # appear in crossing events and latest_detection
        tracker.set_flow_counting_enabled(True)
        entry_y = tracker.entry_line[0][1]
        now_ts = time.time()
        uncertain_track = TrackState(99, (200, entry_y - 25), timestamp=now_ts - 1.0)
        uncertain_track.person_type = "UNCERTAIN"
        uncertain_track.recognition_backend = "sface"
        uncertain_track.confidence = 0.39
        uncertain_track.liveness_ok = True
        tracker.tracks[99] = uncertain_track

        ev = tracker._evaluate_crossing(
            uncertain_track, (200, entry_y - 25), (200, entry_y + 25), curr_time=now_ts
        )
        assert ev is not None
        assert ev["person_type"] == "UNCERTAIN"
        assert ev["recognition_backend"] == "sface"
        assert ev["liveness_ok"] is True

        latest = tracker.get_latest_recognized_employee(max_age_sec=30.0)
        assert latest is not None
        assert latest["person_type"] == "UNCERTAIN"
        assert latest["recognition_backend"] == "sface"
        assert latest["liveness_ok"] is True
    finally:
        tracker.shutdown(timeout=2.0)
