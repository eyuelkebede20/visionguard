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
        os.path.dirname(os.path.abspath(__file__)),
        "fixtures",
        "face_samples",
        "Emp001",
        "face1.jpg",
    )
    sample_query = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "fixtures",
        "face_samples",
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


def test_incremental_embedding_sync_and_gpu_provider(tmp_path):
    assert _has_sface_models()
    db_file = str(tmp_path / "inc_test.db")
    face_dir = tmp_path / "face_db"
    emp_dir = face_dir / "Emp001"
    emp_dir.mkdir(parents=True, exist_ok=True)

    root = os.path.dirname(os.path.abspath(__file__))
    s1 = os.path.join(root, "fixtures", "face_samples", "Emp001", "face1.jpg")
    s2 = os.path.join(root, "fixtures", "face_samples", "Emp001", "face2.jpg")
    shutil.copy2(s1, emp_dir / "face1.jpg")

    db = DatabaseManager(db_path=db_file)
    db.upsert_employee("Emp001", "Alice", department="ICT", position="Engineer")
    settings = load_settings()
    settings["recognition"]["backend"] = "sface"

    rec = StagedFaceRecognizer(db, settings=settings)
    assert rec.rebuild_embeddings(face_db_dir=str(face_dir), incremental=True) == 1
    first_id = db.get_face_embeddings(model_name="sface", employee_id="Emp001")[0]["id"]

    # Add a second file and verify incremental sync reuses the existing row ID
    shutil.copy2(s2, emp_dir / "face2.jpg")
    assert rec.rebuild_embeddings(face_db_dir=str(face_dir), incremental=True) == 2
    rows = db.get_face_embeddings(model_name="sface", employee_id="Emp001")
    assert len(rows) == 2
    assert rows[0]["id"] == first_id

    # Delete a file and verify incremental sync prunes stale rows
    os.remove(emp_dir / "face1.jpg")
    assert rec.rebuild_embeddings(face_db_dir=str(face_dir), incremental=True) == 1
    assert rec.refresh_gallery() == 1
    assert rec.execution_provider in ("CUDAExecutionProvider", "OpenCV CPU", "CPUExecutionProvider")


def test_concurrent_yunet_mixed_crop_sizes(tmp_path):
    """Concurrent extract_embedding / detect_largest_face across instances must not hit OpenCV graph shape errors."""
    import threading

    import cv2

    assert _has_sface_models()
    root = os.path.dirname(os.path.abspath(__file__))
    sample = cv2.imread(os.path.join(root, "fixtures", "face_samples", "Emp001", "face1.jpg"))
    assert sample is not None

    db1 = DatabaseManager(db_path=str(tmp_path / "c1.db"))
    db2 = DatabaseManager(db_path=str(tmp_path / "c2.db"))
    settings = load_settings()
    settings["recognition"]["backend"] = "sface"
    rec1 = StagedFaceRecognizer(db1, settings=settings)
    rec2 = StagedFaceRecognizer(db2, settings=settings)

    variants = [
        cv2.resize(sample, (48, 240)),
        cv2.resize(sample, (240, 48)),
        cv2.resize(sample, (66, 376)),
        sample,
    ]
    errors = []

    def _worker(rec):
        try:
            for _ in range(4):
                for img in variants:
                    rec.detect_largest_face(img)
                    rec.extract_embedding(img, allow_unaligned=False)
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_worker, args=(rec1,)),
        threading.Thread(target=_worker, args=(rec2,)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert not errors, f"Concurrent YuNet errors: {errors}"

