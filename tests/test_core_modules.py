"""Unit tests for core modules: face_quality, anti_spoofing, backup_manager, Postgres SQL, and settings wiring."""

import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.backup_manager import BackupManager
from database.db_manager import DatabaseManager, _translate_sql_for_postgres
from models.recognition.anti_spoofing import check_face_liveness
from models.recognition.face_quality import evaluate_face_image_quality
from utils.runtime_config import get_port


def test_face_quality_rejects_blank_and_accepts_valid_sample():
    # Blank image should be rejected
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    ok_buf, buf = cv2.imencode(".jpg", blank)
    assert ok_buf
    passed, info = evaluate_face_image_quality(buf.tobytes())
    assert passed is False
    assert "reason" in info

    # Valid sample Emp001/face1.jpg should pass
    sample_path = os.path.join(PROJECT_ROOT, "tests", "fixtures", "face_samples", "Emp001", "face1.jpg")
    with open(sample_path, "rb") as f:
        passed_real, info_real = evaluate_face_image_quality(f.read())
    assert passed_real is True
    assert info_real["sharpness"] >= 30.0


def test_anti_spoofing_blocks_empty_and_glare_frames():
    ok_empty, score_empty, _ = check_face_liveness(None)
    assert ok_empty is False
    assert score_empty == 0.0

    # Pure white over-saturated glare frame should fail liveness
    glare = np.full((128, 128, 3), 255, dtype=np.uint8)
    ok_glare, _, reason = check_face_liveness(glare)
    assert ok_glare is False
    assert "glare" in reason.lower() or "sharpness" in reason.lower()


def test_backup_verify_and_restore_roundtrip(tmp_path):
    db_file = str(tmp_path / "live.db")
    backup_dir = str(tmp_path / "backups")

    db = DatabaseManager(db_path=db_file)
    db.register_employee("Original Person", department="ICT", position="Analyst")

    bm = BackupManager(db_path=db_file, backup_dir=backup_dir)
    res = bm.backup_database(tag="pytest")
    assert res["status"] == "SUCCESS"
    backup_path = res["backup_path"]

    ok_ver, detail = bm.verify_backup(backup_path)
    assert ok_ver is True, detail

    # Mutate live DB, then restore and confirm original state returns
    db.register_employee("Temporary Person", department="HR", position="Intern")
    assert len(db.get_all_employees()) == 2

    restored = bm.restore_database(backup_path)
    assert restored["status"] == "SUCCESS"
    emps_after = db.get_all_employees()
    assert len(emps_after) == 1
    assert emps_after[0]["name"] == "Original Person"


def test_postgres_sql_translation():
    ddl = "CREATE TABLE t (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at DATETIME)"
    pg_ddl, wants_id = _translate_sql_for_postgres(ddl)
    assert "SERIAL PRIMARY KEY" in pg_ddl
    assert "TIMESTAMP" in pg_ddl
    assert wants_id is False

    ins = "INSERT INTO attendance (employee_id, date, time) VALUES (?, ?, ?)"
    pg_ins, wants_id2 = _translate_sql_for_postgres(ins)
    assert "%s, %s, %s" in pg_ins
    assert pg_ins.endswith("RETURNING id")
    assert wants_id2 is True

    upsert = "INSERT INTO occupancy_events (track_id) VALUES (?) ON CONFLICT(edge_site_id, edge_row_id) DO NOTHING"
    pg_up, wants_id3 = _translate_sql_for_postgres(upsert)
    assert pg_up.rstrip().endswith("RETURNING id")
    assert wants_id3 is True

    # Tables without an `id` column must never receive RETURNING id.
    summary_upsert = "INSERT INTO occupancy_daily_summary (date) VALUES (?) ON CONFLICT(date) DO UPDATE SET date = excluded.date"
    pg_sum, wants_sum = _translate_sql_for_postgres(summary_upsert)
    assert "RETURNING" not in pg_sum
    assert wants_sum is False

    employee_upsert = "INSERT INTO employees (employee_id, name) VALUES (?, ?) ON CONFLICT(employee_id) DO UPDATE SET name = excluded.name"
    pg_emp, wants_emp = _translate_sql_for_postgres(employee_upsert)
    assert "RETURNING" not in pg_emp
    assert wants_emp is False


def test_occupancy_tracker_reads_settings_and_guards_unknown_employee(tmp_path):
    from database.db_manager import load_settings
    from occupancy_tracker import OccupancyTracker

    cfg = load_settings()
    db_file = str(tmp_path / "trk.db")
    tracker = OccupancyTracker(db_path=db_file, enable_face_recognition=True)
    # Effective values match runtime config/settings.yaml
    expected_conf = float(cfg.get("inference", {}).get("conf", cfg.get("yolo", {}).get("conf", 0.35)))
    assert tracker.yolo_conf == expected_conf
    assert tracker.hysteresis_px == int(cfg.get("tracking", {}).get("hysteresis_px", 6))
    assert tracker.crossing_cooldown_seconds == float(cfg.get("tracking", {}).get("crossing_cooldown_sec", 2.0))

    # If label_map maps label 0 -> Emp001, but Emp001 does NOT exist in this fresh DB,
    # _resolve_predicted_label must return None (preventing attendance for non-existent staff).
    tracker.label_map = {"0": "Emp001"}
    assert tracker._resolve_predicted_label(0, 40.0) is None


def test_get_port_helper(monkeypatch):
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.delenv("FLASK_PORT", raising=False)
    assert get_port(5000) == 5000

    monkeypatch.setenv("FLASK_PORT", "8080")
    assert get_port(5000) == 8080

    monkeypatch.setenv("PORT", "9090")
    assert get_port(5000) == 9090
