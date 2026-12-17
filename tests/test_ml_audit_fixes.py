"""Tests for AI/ML & Face Recognition audit fixes (ML-1..ML-10, D7..D9, Q5, Q14)."""

import json
import logging
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.db_manager import DatabaseManager, load_settings  # noqa: E402
from inference.face_recognizer import StagedFaceRecognizer  # noqa: E402
from models.recognition import anti_spoofing, face_quality, real_time_recognition  # noqa: E402
from tools.eval_recognition import evaluate_directory, sweep_thresholds  # noqa: E402


def _make_recognizer(tmp_path, backend="sface", extra_cfg=None):
    db = DatabaseManager(db_path=str(tmp_path / "rec.db"))
    settings = load_settings()
    rec_cfg = settings.setdefault("recognition", {})
    rec_cfg["backend"] = backend
    if extra_cfg:
        rec_cfg.update(extra_cfg)
    rec = StagedFaceRecognizer(db, settings=settings)
    return db, rec


def _unit_vec(values, dim=128):
    vec = np.zeros(dim, dtype=np.float32)
    for idx, val in enumerate(values):
        vec[idx] = float(val)
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32)


def test_small_gallery_false_accept_floor(tmp_path):
    """ML-3: Fewer than 2 enrolled employees enforces small_gallery_similarity_threshold."""
    db, rec = _make_recognizer(
        tmp_path,
        backend="sface",
        extra_cfg={"similarity_threshold": 0.38, "small_gallery_similarity_threshold": 0.52, "margin_threshold": 0.05},
    )
    assert rec.active_backend == "sface"
    db.upsert_employee("Emp1", "Alice")

    v1 = _unit_vec([1.0, 0.0])
    db.save_face_embedding("Emp1", "sface", "v1", v1.tobytes(), 1.0, "a.jpg")
    rec._load_gallery("sface")

    # Cosine similarity ~0.45 passes 0.38 but must be rejected by 0.52 small-gallery floor
    q_mid = _unit_vec([0.45, np.sqrt(1.0 - 0.45**2)])
    p_type, _, _, score = rec.match_embedding(q_mid)
    assert p_type == "UNKNOWN"
    assert 0.44 <= score <= 0.46

    # Cosine similarity ~0.65 clears 0.52 floor
    q_high = _unit_vec([0.65, np.sqrt(1.0 - 0.65**2)])
    p_type2, p_id2, p_name2, score2 = rec.match_embedding(q_high)
    assert p_type2 == "KNOWN"
    assert p_id2 == "Emp1"
    assert p_name2 == "Alice"
    assert score2 >= 0.64

    # Adding a 2nd distinct employee re-enables the standard 0.38 threshold + margin check
    db.upsert_employee("Emp2", "Bob")
    v2 = _unit_vec([0.0, 0.0, 1.0])
    db.save_face_embedding("Emp2", "sface", "v1", v2.tobytes(), 1.0, "b.jpg")
    rec._load_gallery("sface")
    p_type3, p_id3, _, _ = rec.match_embedding(q_mid)
    assert p_type3 == "KNOWN"
    assert p_id3 == "Emp1"


def test_uncertain_state_on_small_margin_and_inactive_guard(tmp_path):
    """ML-9: Threshold pass with margin < margin_threshold returns UNCERTAIN for active employees."""
    db, rec = _make_recognizer(
        tmp_path,
        backend="sface",
        extra_cfg={"similarity_threshold": 0.38, "margin_threshold": 0.05},
    )
    db.upsert_employee("Emp1", "Alice")
    db.upsert_employee("Emp2", "Bob")

    v1 = _unit_vec([0.90, 0.4358899, 0.0])
    v2 = _unit_vec([0.88, 0.4749737, 0.0])
    db.save_face_embedding("Emp1", "sface", "v1", v1.tobytes(), 1.0, "a.jpg")
    db.save_face_embedding("Emp2", "sface", "v1", v2.tobytes(), 1.0, "b.jpg")
    rec._load_gallery("sface")

    # Query aligned to [1, 0, 0] gives 0.90 vs 0.88 (gap 0.02 < 0.05) -> UNCERTAIN
    q = _unit_vec([1.0, 0.0, 0.0])
    p_type, p_id, p_name, score = rec.match_embedding(q)
    assert p_type == "UNCERTAIN"
    assert p_id == "Emp1"
    assert p_name == "Alice"
    assert abs(score - 0.90) < 0.01

    # Inactive top-match must still collapse to UNKNOWN (never UNCERTAIN)
    db.soft_delete_employee("Emp1")
    p_type_inact, p_id_inact, _, score_inact = rec.match_embedding(q)
    assert p_type_inact == "UNKNOWN"
    assert p_id_inact == "UNKNOWN"
    assert score_inact == 0.0


def test_corrupted_and_wrong_dim_embedding_isolation(tmp_path, caplog):
    """D7: Corrupted, non-finite, zero-norm, and wrong-dim BLOBs are skipped safely with warnings."""
    db, rec = _make_recognizer(tmp_path, backend="sface")
    db.upsert_employee("EmpValid", "Valid User")
    db.upsert_employee("EmpWrongDim", "Wrong Dim")
    db.upsert_employee("EmpNaN", "NaN User")
    db.upsert_employee("EmpBadBytes", "Bad Bytes")
    db.upsert_employee("EmpZero", "Zero Norm")

    valid = _unit_vec([1.0, 0.2])
    wrong_dim = np.ones(64, dtype=np.float32)
    nan_vec = np.full(128, np.nan, dtype=np.float32)
    zero_vec = np.zeros(128, dtype=np.float32)

    db.save_face_embedding("EmpValid", "sface", "v1", valid.tobytes(), 1.0, "ok.jpg")
    db.save_face_embedding("EmpWrongDim", "sface", "v1", wrong_dim.tobytes(), 1.0, "wrong.jpg")
    db.save_face_embedding("EmpNaN", "sface", "v1", nan_vec.tobytes(), 1.0, "nan.jpg")
    db.save_face_embedding("EmpBadBytes", "sface", "v1", b"\x01\x02\x03\x04\x05", 1.0, "bad.jpg")
    db.save_face_embedding("EmpZero", "sface", "v1", zero_vec.tobytes(), 1.0, "zero.jpg")

    with caplog.at_level(logging.WARNING, logger="visionguard.recognition"):
        rec._load_gallery("sface")

    assert list(rec._gallery.keys()) == ["EmpValid"]
    assert rec._gallery_matrix is not None
    assert rec._gallery_matrix.shape == (1, 128)
    assert "Skipping" in caplog.text

    # Querying with a mismatched dim must return UNKNOWN safely without crashing matmul
    assert rec.match_embedding(np.ones(64, dtype=np.float32))[0] == "UNKNOWN"
    # Querying with valid dim still works
    assert rec.match_embedding(valid)[0] == "KNOWN"


def test_vectorized_match_and_detailed_backend_attribution(tmp_path):
    """D9 & ML-5: Vectorized matmul + recognize_crop_detailed returns backend & margin while keeping 4-tuple API."""
    db, rec = _make_recognizer(tmp_path, backend="sface", extra_cfg={"similarity_threshold": 0.38})
    db.upsert_employee("Emp001", "Alice")
    db.upsert_employee("Emp100", "Bob")

    img_alice = cv2.imread(os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp001", "face1.jpg"))
    img_alice_q = cv2.imread(os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp001", "face2.jpg"))
    img_bob = cv2.imread(
        os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp100", "alert_197_20261210_190458_717.jpg")
    )
    assert img_alice is not None and img_alice_q is not None and img_bob is not None

    assert rec.add_gallery_embedding("Emp001", img_alice, source_file="face1.jpg") is True
    assert rec.add_gallery_embedding("Emp100", img_bob, source_file="bob.jpg") is True
    assert rec._gallery_matrix is not None
    assert rec._gallery_matrix.shape == (2, 128)

    # Backwards-compatible 4-tuple
    tup = rec.recognize_crop(img_alice_q)
    assert isinstance(tup, tuple) and len(tup) == 4
    assert tup[0] == "KNOWN" and tup[1] == "Emp001"

    # Detailed dict with backend & margin
    detail = rec.recognize_crop_detailed(img_alice_q)
    assert detail["person_type"] == "KNOWN"
    assert detail["person_id"] == "Emp001"
    assert detail["person_name"] == "Alice"
    assert detail["backend"] == "sface"
    assert isinstance(detail["margin"], float) and detail["margin"] >= rec.margin_threshold

    # LBPH backend attribution
    _, lbph_rec = _make_recognizer(tmp_path, backend="lbph")
    lbph_detail = lbph_rec.recognize_crop_detailed(np.zeros((64, 64, 3), dtype=np.uint8))
    assert lbph_detail["backend"] == "lbph"
    assert lbph_detail["margin"] is None


def test_multiface_frame_selects_largest_face(tmp_path):
    """Q14: Multi-face crop selects and recognizes the largest detected face."""
    db, rec = _make_recognizer(tmp_path, backend="sface")
    db.upsert_employee("Emp001", "Alice")
    db.upsert_employee("Emp100", "Bob")

    img_alice = cv2.imread(os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp001", "face1.jpg"))
    img_bob = cv2.imread(
        os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp100", "alert_197_20261210_190458_717.jpg")
    )
    assert img_alice is not None and img_bob is not None
    assert rec.add_gallery_embedding("Emp001", img_alice, source_file="a.jpg") is True
    assert rec.add_gallery_embedding("Emp100", img_bob, source_file="b.jpg") is True

    # Place a large Alice portrait on the left and a noticeably smaller Bob portrait on the right
    large_alice = cv2.resize(img_alice, (320, 240))
    small_bob = cv2.resize(img_bob, (140, 120))
    canvas = np.full((260, 500, 3), 120, dtype=np.uint8)
    canvas[10:250, 10:330] = large_alice
    canvas[70:190, 350:490] = small_bob

    face_row, _ = rec.detect_largest_face(canvas)
    assert face_row is not None
    # Largest face center X must lie inside Alice's left-side region (x < 330)
    assert float(face_row[0]) + float(face_row[2]) * 0.5 < 330.0
    p_type, p_id, _, _ = rec.recognize_crop(canvas)
    assert p_type == "KNOWN"
    assert p_id == "Emp001"


def test_stale_label_map_warning_on_lbph_init(tmp_path, caplog, monkeypatch):
    """D8: LBPH init logs a warning listing orphaned labels missing from DB."""
    import json

    from models.recognition.train_model import train_face_model

    db = DatabaseManager(db_path=str(tmp_path / "lbph_stale.db"))
    db.upsert_employee("Emp001", "Alice")

    face_dir = tmp_path / "face_db" / "Emp001"
    face_dir.mkdir(parents=True)
    shutil.copy2(
        os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp001", "face1.jpg"),
        face_dir / "face1.jpg",
    )
    trainer_path = str(tmp_path / "face_trainer.yml")
    label_map_path = str(tmp_path / "label_map.json")
    ok, _ = train_face_model(dataset_path=str(tmp_path / "face_db"), trainer_path=trainer_path, label_map_path=label_map_path)
    assert ok is True
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump({"0": "Emp001", "1": "GhostStale"}, f)

    import inference.face_recognizer as fr_mod
    monkeypatch.setattr(fr_mod, "get_face_trainer_path", lambda: trainer_path)
    monkeypatch.setattr(fr_mod, "get_label_map_path", lambda: label_map_path)

    settings = load_settings()
    settings["recognition"]["backend"] = "lbph"

    with caplog.at_level(logging.WARNING, logger="visionguard.recognition"):
        StagedFaceRecognizer(db, settings=settings)

    assert "Stale LBPH label_map entries" in caplog.text


def test_face_quality_yunet_multiface_and_haar_fallback(monkeypatch):
    """ML-8: face_quality prefers YuNet (catching multi-face images) and falls back cleanly to Haar."""
    sample_path = os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp001", "face1.jpg")
    with open(sample_path, "rb") as f:
        sample_bytes = f.read()

    # 1. Single face passes via YuNet
    ok, info = face_quality.evaluate_face_image_quality(sample_bytes)
    assert ok is True
    assert info["reason"] == "OK"
    assert "face_box" in info and "sharpness" in info and "brightness" in info

    # 2. Two faces side-by-side rejected cleanly
    img = cv2.imread(sample_path)
    face_crop = img[200:460, 230:480]
    two_faces = np.hstack([face_crop, face_crop])
    ok_enc, buf = cv2.imencode(".jpg", two_faces)
    assert ok_enc
    ok_multi, info_multi = face_quality.evaluate_face_image_quality(buf.tobytes())
    assert ok_multi is False
    assert "Multiple faces detected" in info_multi["reason"]

    # 3. Haar fallback when YuNet unavailable
    monkeypatch.setattr(face_quality, "_get_yunet", lambda: None)
    ok_haar, info_haar = face_quality.evaluate_face_image_quality(sample_bytes)
    assert ok_haar is True
    assert info_haar["reason"] == "OK"


def test_anti_spoofing_disclosure_and_deprecated_cli_import():
    """ML-1 & ML-10: Disclosed heuristic docstrings and side-effect-free deprecated CLI module."""
    mod_doc = (anti_spoofing.__doc__ or "").lower()
    fn_doc = (anti_spoofing.check_face_liveness.__doc__ or "").lower()
    assert "heuristic" in mod_doc and "not certified" in mod_doc
    assert "heuristic" in fn_doc and "not certified" in fn_doc

    # Importing real_time_recognition must not execute a camera loop or crash
    assert hasattr(real_time_recognition, "run_deprecated_realtime_loop")


def test_eval_recognition_threshold_sweep_and_subgroups(tmp_path):
    """ML-6 & ML-7: Threshold sweep computes precision/recall/F1/FAR/FRR/EER and subgroup breakdown."""
    eval_dir = tmp_path / "eval_set"
    gallery_dir = tmp_path / "gallery_set"
    (eval_dir / "Emp001").mkdir(parents=True)
    (eval_dir / "Emp100").mkdir(parents=True)
    (eval_dir / "_unknown").mkdir(parents=True)
    (gallery_dir / "Emp001").mkdir(parents=True)
    (gallery_dir / "Emp100").mkdir(parents=True)

    shutil.copy2(os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp001", "face1.jpg"), gallery_dir / "Emp001" / "face1.jpg")
    shutil.copy2(os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp001", "face2.jpg"), eval_dir / "Emp001" / "face2.jpg")
    shutil.copy2(
        os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp100", "alert_197_20261210_190458_717.jpg"),
        gallery_dir / "Emp100" / "bob1.jpg",
    )
    shutil.copy2(
        os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp100", "bulk_108_20261210_212247_477.jpg"),
        eval_dir / "Emp100" / "bob2.jpg",
    )
    # Distinct unknown subject image (Emp1011) placed under _unknown/
    shutil.copy2(
        os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp1011", "bulk_100_20261210_212116_516.jpg"),
        eval_dir / "_unknown" / "impostor.jpg",
    )

    meta_csv = tmp_path / "metadata.csv"
    meta_csv.write_text(
        "employee_id,filename,lighting,cohort\n"
        "Emp001,face2.jpg,bright,group_a\n"
        "Emp100,bob2.jpg,low_light,group_b\n"
        "_unknown,impostor.jpg,bright,impostor\n",
        encoding="utf-8",
    )

    single = evaluate_directory(str(eval_dir), backend="sface", gallery_dir=str(gallery_dir), metadata_csv=str(meta_csv))
    assert single["total"] == 3
    for key in ("precision", "recall", "f1", "far", "frr"):
        assert key in single
    assert "lighting=bright" in single["subgroups"]
    assert "lighting=low_light" in single["subgroups"]

    sweep_res = sweep_thresholds(
        str(eval_dir),
        backend="sface",
        gallery_dir=str(gallery_dir),
        min_thresh=0.20,
        max_thresh=0.80,
        step=0.10,
        metadata_csv=str(meta_csv),
    )
    assert sweep_res["active_backend"] == "sface"
    assert len(sweep_res["sweep"]) == 7
    assert sweep_res["eer"] is not None and 0.0 <= sweep_res["eer"] <= 1.0
    assert sweep_res["eer_threshold"] is not None
    assert all({"threshold", "precision", "recall", "f1", "far", "frr"} <= set(r) for r in sweep_res["sweep"])

    # Verify CLI --sweep --json-out works end-to-end
    json_out = tmp_path / "eval_report.json"
    proc = subprocess.run(
        [
            sys.executable,
            os.path.join(PROJECT_ROOT, "tools", "eval_recognition.py"),
            "--test-dir",
            str(eval_dir),
            "--gallery-dir",
            str(gallery_dir),
            "--backend",
            "sface",
            "--sweep",
            "--min-thresh",
            "0.20",
            "--max-thresh",
            "0.60",
            "--step",
            "0.20",
            "--metadata-csv",
            str(meta_csv),
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "estimated_eer" in proc.stdout
    assert "Subgroup Breakdown" in proc.stdout
    loaded = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(loaded["sweep"]) == 3
