"""Tests for SFace neural recognition, confidence calibration, and verified per-person auto-collection."""

import os
import shutil

import cv2

from database.db_manager import DatabaseManager, load_settings
from inference.face_recognizer import StagedFaceRecognizer
from occupancy_tracker import OccupancyTracker, TrackState


def _has_sface_models():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.isfile(os.path.join(root, "models", "onnx", "face_detection_yunet_2023mar.onnx")) and os.path.isfile(
        os.path.join(root, "models", "onnx", "face_recognition_sface_2021dec.onnx")
    )


def test_sface_embedding_match_and_auto_collect_folder(tmp_path):
    assert _has_sface_models(), "YuNet + SFace ONNX models must be present in models/onnx/"

    db_file = str(tmp_path / "sface_test.db")
    face_dir = tmp_path / "face_db"
    cap_dir = tmp_path / "captured_photos"
    emp_dir = face_dir / "Emp001"
    emp_dir.mkdir(parents=True, exist_ok=True)

    sample_src = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "face_database",
        "Emp001",
        "face1.jpg",
    )
    sample_query = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "face_database",
        "Emp001",
        "face2.jpg",
    )
    shutil.copy2(sample_src, emp_dir / "face1.jpg")

    db = DatabaseManager(db_path=db_file)
    db.upsert_employee("Emp001", "Alice", department="ICT", position="Engineer")
    settings = load_settings()
    settings["recognition"]["backend"] = "sface"

    rec = StagedFaceRecognizer(db, settings=settings)
    assert rec.active_backend == "sface"
    saved = rec.rebuild_embeddings(face_db_dir=str(face_dir))
    assert saved == 1

    img = cv2.imread(sample_query)
    assert img is not None
    p_type, pid, name, sim = rec.recognize_crop(img)
    assert p_type == "KNOWN"
    assert pid == "Emp001"
    assert name == "Alice"
    assert sim >= 0.45

    # Verify OccupancyTracker verified photo auto-collection populates captured_photos/<emp_id>/ and face_db
    tracker = OccupancyTracker(
        db_path=db_file,
        enable_face_recognition=True,
        device="cpu",
        half_precision=False,
        captured_photos_dir=str(cap_dir),
        face_db_dir=str(face_dir),
    )
    tracker.staged_recognizer = rec
    tracker.auto_collect_enabled = True
    tracker.auto_collect_min_similarity = 0.35  # low enough to cover sample test crop variation safely

    # Embed a larger canvas holding the clear sample face crop + motion history for liveness
    canvas = cv2.imread(sample_query)
    if min(canvas.shape[:2]) < 180:
        canvas = cv2.resize(canvas, (220, 220))
    ch, cw = canvas.shape[:2]

    track = TrackState(7, (cw // 2, ch // 2), timestamp=100.0)
    track.update_position((cw // 2 + 12, ch // 2 + 8), bbox=(0, 0, cw, ch), timestamp=101.0)
    track.person_type = "KNOWN"
    track.person_id = "Emp001"
    track.person_name = "Alice"
    track.confidence = float(sim)

    collected = tracker._maybe_collect_verified_photo(canvas, (0, 0, cw, ch), track)
    assert collected is True
    assert len(os.listdir(cap_dir / "Emp001")) == 1
    assert any(f.startswith("auto_") for f in os.listdir(emp_dir))
    assert len(db.get_face_embeddings(model_name="sface", employee_id="Emp001")) == 2


def test_confidence_calibration_for_sface_and_lbph(isolated_app, monkeypatch):
    monkeypatch.setitem(isolated_app.SETTINGS.setdefault("recognition", {}), "backend", "sface")
    monkeypatch.setitem(isolated_app.SETTINGS["recognition"], "similarity_threshold", 0.38)

    assert isolated_app._to_confidence_pct(0.0, "UNKNOWN") == 0.0
    assert isolated_app._to_confidence_pct(0.25, "KNOWN") < 68.0
    assert isolated_app._to_confidence_pct(0.38, "KNOWN") == 72.0
    assert isolated_app._to_confidence_pct(0.50, "KNOWN") >= 80.0
    assert isolated_app._to_confidence_pct(0.75, "KNOWN") >= 95.0
