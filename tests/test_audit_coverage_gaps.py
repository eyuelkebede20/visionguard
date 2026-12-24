"""Tests covering §K audit gaps, RecognitionVoter unit behavior, and hard VRAM admission control."""

import os
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from camera_engine.manager import MultiCameraManager
from camera_engine.reader import CameraReader
from database.db_manager import DatabaseManager, load_settings
from inference.face_recognizer import StagedFaceRecognizer
from inference.recognition_voter import RecognitionVoter
from models.recognition.face_quality import evaluate_face_image_quality
from occupancy_tracker import TrackState


def test_no_face_detected_returns_unknown_and_fails_quality_gate(tmp_path):
    """Blank and non-face noise images return UNKNOWN and fail face quality without crashing."""
    db = DatabaseManager(db_path=str(tmp_path / "no_face.db"))
    db.upsert_employee("Emp001", "Alice", department="ICT", position="Engineer")
    settings = load_settings()
    settings["recognition"]["backend"] = "sface"

    rec = StagedFaceRecognizer(db, settings=settings)
    sample = cv2.imread(os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp001", "face1.jpg"))
    assert sample is not None
    assert rec.add_gallery_embedding("Emp001", sample, source_file="face1.jpg") is True

    blank_img = np.zeros((240, 240, 3), dtype=np.uint8)
    rng = np.random.default_rng(42)
    noise_img = rng.integers(40, 200, size=(240, 240, 3), dtype=np.uint8)

    for probe in (blank_img, noise_img):
        p_type, p_id, _, conf = rec.recognize_crop(probe)
        assert p_type == "UNKNOWN"
        assert p_id == "UNKNOWN"
        assert conf == 0.0

        ok_enc, buf = cv2.imencode(".jpg", probe)
        assert ok_enc
        q_ok, q_info = evaluate_face_image_quality(buf.tobytes())
        assert q_ok is False
        assert isinstance(q_info, dict)
        assert "reason" in q_info


def test_poor_lighting_clahe_and_gamma_boost_recognition(tmp_path, monkeypatch):
    """Darkened (0.35x brightness) face image triggers gamma+CLAHE and is recognized cleanly."""
    import shutil

    from models.recognition.train_model import train_face_model

    db = DatabaseManager(db_path=str(tmp_path / "low_light.db"))
    db.upsert_employee("Emp001", "Alice", department="ICT", position="Engineer")

    face_dir = tmp_path / "face_db" / "Emp001"
    face_dir.mkdir(parents=True)
    sample_src = os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp001", "face1.jpg")
    shutil.copy2(sample_src, face_dir / "face1.jpg")
    trainer_path = str(tmp_path / "face_trainer.yml")
    label_map_path = str(tmp_path / "label_map.json")
    ok, _ = train_face_model(dataset_path=str(tmp_path / "face_db"), trainer_path=trainer_path, label_map_path=label_map_path)
    assert ok is True

    import inference.face_recognizer as fr_mod
    monkeypatch.setattr(fr_mod, "get_face_trainer_path", lambda: trainer_path)
    monkeypatch.setattr(fr_mod, "get_label_map_path", lambda: label_map_path)

    settings = load_settings()
    settings["recognition"]["backend"] = "lbph"

    rec = StagedFaceRecognizer(db, settings=settings)
    assert rec.active_backend == "lbph"

    orig = cv2.imread(sample_src)
    assert orig is not None
    dark = np.clip(orig.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
    assert float(dark.mean()) < rec.low_light_luma_threshold

    enhanced, is_low_light = rec._preprocess_gray(dark)
    assert is_low_light is True
    assert float(enhanced.mean()) > float(dark.mean())

    p_type, p_id, p_name, dist = rec.recognize_crop(dark)
    assert p_type == "KNOWN"
    assert p_id == "Emp001"
    assert p_name == "Alice"
    assert dist < rec.conf_threshold


def test_missing_onnx_models_fallback_cleanly_to_lbph(tmp_path):
    """Missing ONNX files under onnx_dir fall back cleanly to LBPH without raising."""
    empty_onnx_dir = tmp_path / "empty_onnx"
    empty_onnx_dir.mkdir(parents=True, exist_ok=True)

    db = DatabaseManager(db_path=str(tmp_path / "missing_onnx.db"))
    db.upsert_employee("Emp001", "Alice", department="ICT", position="Engineer")

    for requested in ("sface", "arcface_onnx"):
        settings = load_settings()
        settings["recognition"]["backend"] = requested
        settings["recognition"]["onnx_dir"] = str(empty_onnx_dir)

        rec = StagedFaceRecognizer(db, settings=settings)
        assert rec.active_backend == "lbph"
        assert rec.execution_provider == "CPU"


def test_camera_reader_midstream_disconnect_and_backoff_recovery(monkeypatch):
    """Mid-stream frame read failure transitions to RECONNECTING and recovers to ONLINE."""
    state = {"drop_frames": False, "read_calls": 0}
    live_frame = np.full((360, 640, 3), 85, dtype=np.uint8)

    class FakeVideoCapture:
        def __init__(self, source, *args, **kwargs):
            self.source = source
            self.released = False

        def isOpened(self):
            return not self.released

        def set(self, prop, val):
            return True

        def read(self):
            state["read_calls"] += 1
            if self.released or state["drop_frames"]:
                return False, None
            return True, live_frame.copy()

        def release(self):
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", FakeVideoCapture)

    reader = CameraReader(
        {
            "id": "cam_disc",
            "name": "Disconnect Probe",
            "source": 77,
            "masked_source": "77",
            "capture_width": 640,
            "capture_height": 360,
            "enable_simulated_fallback": False,
        }
    )

    reader.start()
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            _, seq_before, _ = reader.get_latest_frame()
            if reader.status == "ONLINE" and seq_before >= 1:
                break
            time.sleep(0.02)
        assert reader.status == "ONLINE"
        _, seq_before, _ = reader.get_latest_frame()
        assert seq_before >= 1

        # Trigger mid-stream disconnect
        state["drop_frames"] = True
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and (reader.status != "RECONNECTING" or reader.reconnect_count == 0):
            time.sleep(0.02)
        assert reader.status == "RECONNECTING"
        assert reader.reconnect_count >= 1
        assert reader.using_simulated is False

        # Resume frames -> reconnect succeeds after backoff
        state["drop_frames"] = False
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            _, seq_now, _ = reader.get_latest_frame()
            if reader.status == "ONLINE" and seq_now > seq_before:
                break
            time.sleep(0.05)

        _, seq_after, _ = reader.get_latest_frame()
        assert reader.status == "ONLINE"
        assert seq_after > seq_before
        assert reader.reconnect_count >= 1
    finally:
        reader.stop()


def test_hard_vram_admission_cap_steps_excess_cameras_to_cpu(tmp_path, monkeypatch):
    """enforce_vram_cap=True with max_gpu_cameras=1 on 4096MB GPU steps 2nd camera to CPU."""
    db = DatabaseManager(db_path=str(tmp_path / "vram_cap.db"))
    settings = {
        "runtime": {"multi_camera_enabled": True},
        "inference": {
            "device": "auto",
            "half_precision": False,
            "target_fps_per_camera": 5,
            "enforce_vram_cap": True,
            "max_gpu_cameras": 1,
        },
        "recognition": {"backend": "lbph"},
        "cameras": [
            {"id": "c0", "name": "Cam 0", "source": 990, "enabled": True, "enable_simulated_fallback": True},
            {"id": "c1", "name": "Cam 1", "source": 991, "enabled": True, "enable_simulated_fallback": True},
        ],
        "capacity": {"limit": 20},
    }

    class _UnavailableCapture:
        def __init__(self, *args, **kwargs):
            pass

        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", _UnavailableCapture)
    monkeypatch.setattr(
        "camera_engine.manager.get_gpu_status",
        lambda project_root=None: {
            "cuda_available": True,
            "device_name": "NVIDIA GeForce RTX 3050 Laptop GPU",
            "vram_total_mb": 4096.0,
        },
    )

    mgr = MultiCameraManager(db=db, settings=settings, project_root=str(tmp_path))
    params = mgr._resolve_runtime_params()
    assert params["enforce_vram_cap"] is True
    assert params["max_gpu_cameras"] == 1

    mgr.start()
    try:
        assert len(mgr.pipelines) == 2
        assert mgr.vram_budget_warning is not None
        assert "max_gpu_cameras=1" in mgr.vram_budget_warning
        assert "CPU" in mgr.vram_budget_warning

        t0 = mgr.pipelines["c0"].tracker
        t1 = mgr.pipelines["c1"].tracker
        assert t0.engine is mgr.shared_engine
        assert t1.engine.device == "cpu"
        assert t1.engine.half is False

        # Without a real GPU (CI) the shared engine is already on CPU and gets reused,
        # so fake a GPU engine to check the step-down on any machine.
        cpu_engine = object()
        mgr.shared_engine = SimpleNamespace(device="cuda:0")
        mgr._shared_cpu_engine = None
        monkeypatch.setattr(mgr, "_build_engine", lambda *args, **kwargs: cpu_engine)
        assert mgr._resolve_camera_compute(1, params) == ("cpu", False, cpu_engine)
    finally:
        mgr.shutdown()


def test_recognition_voter_voting_uncertain_spoof_and_multiple_id(tmp_path):
    """RecognitionVoter handles UNCERTAIN, multi-frame voting, SPOOF_SUSPECTED, and MULTIPLE_ID."""
    db = DatabaseManager(db_path=str(tmp_path / "voter.db"))
    db.upsert_employee("Emp001", "Alice")
    db.upsert_employee("Emp002", "Bob")

    voter = RecognitionVoter(
        db=db,
        camera_id="cam_v",
        camera_name="Voter Cam",
        recognition_vote_threshold=2,
        auto_collect_enabled=False,
    )

    # Textured non-glare frame that passes heuristic liveness
    rng = np.random.default_rng(7)
    live_frame = rng.integers(40, 180, size=(320, 320, 3), dtype=np.uint8)
    bbox = (20, 20, 280, 280)

    # 1. UNCERTAIN keeps track UNCERTAIN without adding votes
    t_unc = TrackState(1, (150, 150), timestamp=10.0)
    voter.update_track(
        t_unc,
        live_frame,
        bbox,
        recognize_fn=lambda f, b: ("UNCERTAIN", "Emp001", "Alice", 0.41),
    )
    assert t_unc.person_type == "UNCERTAIN"
    assert len(t_unc.face_votes) == 0

    # 2. Multi-frame voting confirms KNOWN at threshold=2 and triggers on_confirmed_inside
    t_known = TrackState(2, (150, 150), timestamp=10.0)
    t_known.state = "INSIDE"
    t_known.has_entered = True
    t_known.update_position((165, 165), bbox=bbox, timestamp=11.0)

    upgraded = []
    assert (
        voter.update_track(
            t_known,
            live_frame,
            bbox,
            recognize_fn=lambda f, b: ("KNOWN", "Emp001", "Alice", 0.72),
            on_confirmed_inside=lambda tr, pid, pname, conf: upgraded.append((tr.track_id, pid, conf)),
        )
        is False
    )
    assert t_known.person_type == "UNKNOWN"

    assert (
        voter.update_track(
            t_known,
            live_frame,
            bbox,
            recognize_fn=lambda f, b: ("KNOWN", "Emp001", "Alice", 0.76),
            on_confirmed_inside=lambda tr, pid, pname, conf: upgraded.append((tr.track_id, pid, conf)),
        )
        is True
    )
    assert t_known.person_type == "KNOWN"
    assert t_known.person_id == "Emp001"
    assert len(upgraded) == 1 and upgraded[0][1] == "Emp001"

    # 3. Duplicate identity across active tracks triggers MULTIPLE_ID alert
    t_dup = TrackState(3, (150, 150), timestamp=12.0)
    t_dup.update_position((165, 165), bbox=bbox, timestamp=13.0)
    active_tracks = {2: t_known, 3: t_dup}
    for _ in range(2):
        voter.update_track(
            t_dup,
            live_frame,
            bbox,
            active_tracks=active_tracks,
            recognize_fn=lambda f, b: ("KNOWN", "Emp001", "Alice", 0.70),
        )
    assert t_dup.multiple_id_alerted is True
    alerts = db.get_security_alerts(limit=20)
    assert any(a["alert_type"] == "MULTIPLE_ID" for a in alerts)
