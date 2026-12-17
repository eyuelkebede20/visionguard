"""Tests for app.py blueprint refactoring, security hardening, and audit fixes."""

import io
import os
import re

import cv2
import numpy as np

from database.db_manager import DatabaseConnectionError


def _extract_csrf_token(html_bytes):
    html = html_bytes.decode("utf-8", errors="ignore")
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    if not m:
        m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html)
    assert m, "CSRF token not found in HTML response"
    return m.group(1)


def _setup_and_login(client, username="admin_sec", password="StrongPassword123"):
    setup_page = client.get("/setup")
    if setup_page.status_code == 200:
        tok = _extract_csrf_token(setup_page.data)
        client.post(
            "/setup",
            data={
                "csrf_token": tok,
                "username": username,
                "password": password,
                "confirm_password": password,
            },
            follow_redirects=True,
        )
    login_page = client.get("/login")
    tok = _extract_csrf_token(login_page.data)
    r = client.post(
        "/login",
        data={"csrf_token": tok, "username": username, "password": password},
        follow_redirects=False,
    )
    assert r.status_code == 302
    return _extract_csrf_token(client.get("/dashboard").data)


def test_sec1_analyze_frame_rbac_and_isolated_tracker(isolated_app, monkeypatch):
    """SEC-1 & Q7: Viewer is blocked (403); Admin succeeds via isolated browser tracker."""
    client = isolated_app.app.test_client()
    csrf_tok = _setup_and_login(client)

    # Create a Viewer account
    r_user = client.post(
        "/system-health/users/create",
        data={
            "csrf_token": csrf_tok,
            "username": "viewer_af",
            "password": "ViewerPass123",
            "role": "Viewer",
        },
        follow_redirects=False,
    )
    assert r_user.status_code == 302
    with isolated_app.db.get_connection() as conn:
        conn.execute("UPDATE app_users SET must_change_password = 0 WHERE username = 'viewer_af'")

    # Verify Admin succeeds with a mocked isolated browser analysis function
    called = {}

    def _fake_analyze(frame):
        called["shape"] = frame.shape
        return {"ok": True, "events": [], "latest_detection": None}

    monkeypatch.setattr(isolated_app, "_analyze_browser_frame_safe", _fake_analyze)

    sample = np.full((120, 160, 3), 80, dtype=np.uint8)
    ok_enc, buf = cv2.imencode(".jpg", sample)
    assert ok_enc

    r_admin = client.post(
        "/api/recognition/analyze-frame",
        headers={"X-CSRFToken": csrf_tok},
        data={"frame": (io.BytesIO(buf.tobytes()), "cam.jpg")},
        content_type="multipart/form-data",
    )
    assert r_admin.status_code == 200
    assert r_admin.get_json()["ok"] is True
    assert called["shape"] == (120, 160, 3)

    # Switch to Viewer -> 403 Forbidden
    client.get("/logout")
    v_tok = _extract_csrf_token(client.get("/login").data)
    client.post(
        "/login",
        data={"csrf_token": v_tok, "username": "viewer_af", "password": "ViewerPass123"},
        follow_redirects=False,
    )
    v_dash_tok = _extract_csrf_token(client.get("/dashboard").data)
    r_viewer = client.post(
        "/api/recognition/analyze-frame",
        headers={"X-CSRFToken": v_dash_tok},
        data={"frame": (io.BytesIO(buf.tobytes()), "cam.jpg")},
        content_type="multipart/form-data",
    )
    assert r_viewer.status_code == 403


def test_sec2_client_ip_proxy_trust(isolated_app, monkeypatch):
    """SEC-2: Ignore X-Forwarded-For unless TRUSTED_PROXY_COUNT > 0."""
    monkeypatch.setattr(isolated_app, "TRUSTED_PROXY_COUNT", 0)
    with isolated_app.app.test_request_context(
        "/",
        environ_base={"REMOTE_ADDR": "192.168.1.50"},
        headers={"X-Forwarded-For": "203.0.113.99"},
    ):
        assert isolated_app._get_client_ip() == "192.168.1.50"

    monkeypatch.setattr(isolated_app, "TRUSTED_PROXY_COUNT", 1)
    with isolated_app.app.test_request_context(
        "/",
        environ_base={"REMOTE_ADDR": "10.0.0.2"},
        headers={"X-Forwarded-For": "203.0.113.99"},
    ):
        assert isolated_app._get_client_ip() == "203.0.113.99"


def test_sec7_audit_logs_warning_on_db_error(isolated_app, monkeypatch, caplog):
    """SEC-7: _audit logs a warning when DB audit write fails instead of silent pass."""
    def _boom(**_kwargs):
        raise RuntimeError("audit write locked")

    monkeypatch.setattr(isolated_app.db, "record_audit_log", _boom)
    with caplog.at_level("WARNING"):
        isolated_app._audit("TEST_ACTION", target="unit", details="boom")
    assert any("Audit write failed" in rec.message for rec in caplog.records)


def test_q9_re_embed_reuses_shared_recognizer(isolated_app, monkeypatch):
    """Q9: /api/recognition/re-embed uses _get_shared_face_recognizer()."""
    client = isolated_app.app.test_client()
    csrf_tok = _setup_and_login(client)

    class _DummyRec:
        active_backend = "sface"
        called = 0

        def rebuild_embeddings(self, face_db_dir=None):
            _DummyRec.called += 1
            return 3

    dummy = _DummyRec()
    monkeypatch.setattr(isolated_app, "_get_shared_face_recognizer", lambda: dummy)
    monkeypatch.setattr(isolated_app.stream_manager, "reload_face_model", lambda: None)

    resp = client.post("/api/recognition/re-embed", headers={"X-CSRFToken": csrf_tok})
    assert resp.status_code == 200
    assert resp.get_json()["embeddings_saved"] == 3
    assert _DummyRec.called == 1


def test_p5_cloud_upload_requires_persistent_storage(isolated_app, monkeypatch):
    """P5: Biometric uploads in CLOUD_DASHBOARD_ONLY fail cleanly without PERSISTENT_STORAGE_DIR."""
    client = isolated_app.app.test_client()
    csrf_tok = _setup_and_login(client)
    monkeypatch.setattr(isolated_app, "CLOUD_DASHBOARD_ONLY", True)
    monkeypatch.delenv("PERSISTENT_STORAGE_DIR", raising=False)

    resp = client.post(
        "/api/employees/complete-auto-capture",
        headers={"X-CSRFToken": csrf_tok},
        json={"capture_session_id": "abc", "name": "Cloud User"},
    )
    assert resp.status_code == 400
    assert "PERSISTENT_STORAGE_DIR" in resp.get_json()["error"]


def test_d2_biometric_duplicate_blocks_re_enrollment(isolated_app):
    """D2: Enrolling a second employee with the same person's face is blocked by embedding similarity."""
    sample_face = os.path.join(
        os.path.dirname(__file__), "fixtures", "face_samples", "Emp001", "face1.jpg"
    )
    if not os.path.isfile(sample_face):
        return

    client = isolated_app.app.test_client()
    csrf_tok = _setup_and_login(client)

    with open(sample_face, "rb") as f:
        face_bytes = f.read()

    # Enroll first employee with face1.jpg
    r1 = client.post(
        "/employees/add",
        data={
            "csrf_token": csrf_tok,
            "employee_id": "Emp001",
            "name": "Original Person",
            "department": "ICT",
            "position": "Engineer",
            "face_images": (io.BytesIO(face_bytes), "face1.jpg"),
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert r1.status_code == 302
    assert isolated_app.db.employee_exists("Emp001")

    # Populate SFace embeddings in isolated DB (isolated_app stubs _safe_retrain_face_model to LBPH-only)
    rec = isolated_app._get_shared_face_recognizer()
    if rec.active_backend in ("sface", "arcface_onnx"):
        assert rec.rebuild_embeddings(face_db_dir=isolated_app.get_face_database_dir()) >= 1

        # Attempt to enroll a different name/ID with the same face
        r2 = client.post(
            "/employees/add",
            data={
                "csrf_token": csrf_tok,
                "employee_id": "Emp002",
                "name": "Different Name",
                "department": "ICT",
                "position": "Engineer",
                "face_images": (io.BytesIO(face_bytes), "face1.jpg"),
            },
            content_type="multipart/form-data",
            follow_redirects=False,
        )
        assert r2.status_code == 302
        assert isolated_app.db.employee_exists("Emp002") is False


def test_d14_backup_drill_route_and_q15_db_outage_handler(isolated_app, monkeypatch):
    """D14 & Q15: Backup drill route works, and DatabaseConnectionError renders 503 cleanly."""
    client = isolated_app.app.test_client()
    csrf_tok = _setup_and_login(client)

    # Create a backup first, then run verify drill via AJAX endpoint
    isolated_app.backup_manager = isolated_app.BackupManager(db_path=isolated_app.db.db_path)
    b_res = isolated_app.backup_manager.backup_database(tag="drill_test")
    assert b_res["status"] == "SUCCESS"

    r_drill = client.post(
        "/system-health/backup-drill",
        headers={"X-CSRFToken": csrf_tok, "X-Requested-With": "XMLHttpRequest"},
    )
    assert r_drill.status_code == 200
    assert r_drill.get_json()["ok"] is True

    # Simulate DB connection failure on API route -> controlled 503
    def _fail_conn():
        raise DatabaseConnectionError("Simulated DB outage")

    monkeypatch.setattr(isolated_app.db, "get_connection", _fail_conn)
    r_503 = client.get("/api/live-status")
    assert r_503.status_code == 503
    assert r_503.get_json()["ok"] is False


def test_d1_integrity_audit_route_and_sec5_consent_renewal(isolated_app):
    """D1 & SEC-5: Referential integrity audit route and biometric consent renewal endpoint work."""
    client = isolated_app.app.test_client()
    csrf_tok = _setup_and_login(client)

    isolated_app.db.register_employee("Consent User", department="IT", position="Ops", employee_id="Emp501")
    with isolated_app.db.get_connection() as conn:
        conn.execute(
            "UPDATE employees SET consent_recorded_at = '2020-01-01 00:00:00', retention_days = 30 WHERE employee_id = 'Emp501'"
        )
        # Insert an orphan attendance row to verify integrity audit detects it
        conn.execute(
            "INSERT INTO attendance (employee_id, date, time, site_id) VALUES ('Ghost999', '2026-12-13', '09:00:00', 'local')"
        )

    r_audit = client.post(
        "/system-health/integrity-audit",
        headers={"X-CSRFToken": csrf_tok, "X-Requested-With": "XMLHttpRequest"},
    )
    assert r_audit.status_code == 200
    audit_body = r_audit.get_json()
    assert audit_body["clean"] is False
    assert audit_body["orphaned_attendance"] >= 1

    # Stale employee is listed on /system-health, then renewed via /employees/<id>/renew-consent
    assert len(isolated_app.db.get_stale_biometric_employees()) >= 1
    r_renew = client.post(
        "/employees/Emp501/renew-consent",
        data={"csrf_token": csrf_tok},
        follow_redirects=False,
    )
    assert r_renew.status_code == 302
    assert all(e["employee_id"] != "Emp501" for e in isolated_app.db.get_stale_biometric_employees())


def test_sec4_auto_capture_rejects_spoof_frame(isolated_app, monkeypatch):
    """SEC-4: /api/employees/auto-capture-frame rejects frames that fail anti-spoof heuristic."""
    client = isolated_app.app.test_client()
    csrf_tok = _setup_and_login(client)

    sample_face = os.path.join(
        os.path.dirname(__file__), "fixtures", "face_samples", "Emp001", "face1.jpg"
    )
    if not os.path.isfile(sample_face):
        return
    with open(sample_face, "rb") as f:
        face_bytes = f.read()

    import blueprints.employees as emp_bp

    monkeypatch.setattr(
        emp_bp,
        "check_face_liveness",
        lambda _frame: (False, 0.21, "excessive screen glare (0.50)"),
    )
    r = client.post(
        "/api/employees/auto-capture-frame",
        headers={"X-CSRFToken": csrf_tok},
        data={
            "capture_session_id": "spoof_sess",
            "target_count": "3",
            "source": "browser",
            "frame": (io.BytesIO(face_bytes), "spoof.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    body = r.get_json()
    assert body["accepted"] is False
    assert body["spoof_rejected"] is True


def test_full_data_cleanse_requires_admin_and_phrase(isolated_app):
    """Full data cleanse rejects invalid confirmation phrase and non-Admin roles."""
    client = isolated_app.app.test_client()
    csrf_tok = _setup_and_login(client)

    isolated_app.db.register_employee("Keep Me", department="Eng", position="Dev", employee_id="EMP_SAFE")

    # Wrong confirmation phrase must abort without deleting rows
    r_bad = client.post(
        "/system-health/data-cleanse",
        headers={"X-CSRFToken": csrf_tok, "X-Requested-With": "XMLHttpRequest"},
        data={"form_submitted": "1", "confirm_phrase": "wrong phrase"},
    )
    assert r_bad.status_code == 400
    assert r_bad.get_json()["ok"] is False
    assert len(isolated_app.db.get_all_employees(include_inactive=True)) == 1

    # Security Officer role must receive 403 Forbidden
    r_user = client.post(
        "/system-health/users/create",
        data={
            "csrf_token": csrf_tok,
            "username": "sec_cleanse",
            "password": "SecPassword123",
            "role": "Security Officer",
        },
        follow_redirects=False,
    )
    assert r_user.status_code == 302
    with isolated_app.db.get_connection() as conn:
        conn.execute("UPDATE app_users SET must_change_password = 0 WHERE username = 'sec_cleanse'")

    client.get("/logout")
    s_tok = _extract_csrf_token(client.get("/login").data)
    client.post(
        "/login",
        data={"csrf_token": s_tok, "username": "sec_cleanse", "password": "SecPassword123"},
        follow_redirects=False,
    )
    s_dash_tok = _extract_csrf_token(client.get("/system-health").data)
    r_sec = client.post(
        "/system-health/data-cleanse",
        headers={"X-CSRFToken": s_dash_tok, "X-Requested-With": "XMLHttpRequest"},
        data={"form_submitted": "1", "confirm_phrase": "DELETE ALL DATA"},
    )
    assert r_sec.status_code == 403
    assert len(isolated_app.db.get_all_employees(include_inactive=True)) == 1


def test_full_data_cleanse_erases_operational_data_and_preserves_users(isolated_app, tmp_path, monkeypatch):
    """Full data cleanse wipes DB operational tables, face files, snapshots, and optional backups while keeping app_users."""
    snap_dir = str(tmp_path / "pending_snapshots")
    temp_dir = str(tmp_path / "temp")
    vid_uploads = str(tmp_path / "video_uploads")
    cap_photos = str(tmp_path / "captured_photos")
    backup_dir = str(tmp_path / "backups")
    os.makedirs(snap_dir, exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(backup_dir, exist_ok=True)

    monkeypatch.setattr(isolated_app, "PENDING_SNAPSHOTS_DIR", snap_dir, raising=False)
    monkeypatch.setattr(isolated_app, "TEMP_DIR", temp_dir)
    monkeypatch.setattr(isolated_app, "VIDEO_UPLOADS_DIR", vid_uploads)
    monkeypatch.setattr(isolated_app, "CAPTURED_PHOTOS_DIR", cap_photos)
    isolated_app.backup_manager = isolated_app.BackupManager(
        db_path=isolated_app.db.db_path,
        backup_dir=backup_dir,
        face_db_dir=isolated_app.get_face_database_dir(),
    )

    client = isolated_app.app.test_client()
    csrf_tok = _setup_and_login(client)

    isolated_app.db.register_employee("Cleanse Target", department="Ops", position="Analyst", employee_id="EMP_CLN")
    isolated_app.db.mark_attendance("EMP_CLN", camera_id="cam_0")
    isolated_app.db.record_occupancy_event(1, "KNOWN", "EMP_CLN", "Cleanse Target", "ENTRY", 1)
    isolated_app.db.record_security_alert("UNKNOWN_VISITOR", "HIGH", "Alert", track_id=9)
    isolated_app.db.record_pending_snapshot(9, "reports/pending_snapshots/cleanse_snap.jpg")
    isolated_app.db.save_face_embedding(
        "EMP_CLN",
        "sface",
        "v1",
        np.ones(128, dtype=np.float32).tobytes(),
        source_file="cleanse.jpg",
    )

    face_dir = os.path.join(isolated_app.get_face_database_dir(), "EMP_CLN")
    os.makedirs(face_dir, exist_ok=True)
    with open(os.path.join(face_dir, "face.jpg"), "wb") as f:
        f.write(b"fake-jpg")

    with open(os.path.join(snap_dir, "cleanse_snap.jpg"), "wb") as f:
        f.write(b"fake-snap")

    cap_dir = os.path.join(isolated_app.TEMP_DIR, "capture_sessions", "sess_cln")
    os.makedirs(cap_dir, exist_ok=True)
    with open(os.path.join(cap_dir, "cap.jpg"), "wb") as f:
        f.write(b"fake-cap")

    trainer_path = isolated_app.get_face_trainer_path()
    label_path = isolated_app.get_label_map_path()
    os.makedirs(os.path.dirname(trainer_path), exist_ok=True)
    with open(trainer_path, "w", encoding="utf-8") as f:
        f.write("dummy-lbph")
    with open(label_path, "w", encoding="utf-8") as f:
        f.write('{"0": "EMP_CLN"}')

    # First cleanse: create safety backup and keep audit trail reset to single cleanse record
    r1 = client.post(
        "/system-health/data-cleanse",
        headers={"X-CSRFToken": csrf_tok, "X-Requested-With": "XMLHttpRequest"},
        data={
            "form_submitted": "1",
            "confirm_phrase": "DELETE ALL DATA",
            "create_safety_backup": "1",
            "clear_audit_logs": "1",
        },
    )
    assert r1.status_code == 200
    payload = r1.get_json()
    assert payload["ok"] is True
    assert payload["safety_backup"]
    assert os.listdir(isolated_app.get_face_database_dir()) == []
    assert os.listdir(snap_dir) == []
    assert os.listdir(os.path.join(isolated_app.TEMP_DIR, "capture_sessions")) == []
    assert not os.path.exists(trainer_path)
    assert not os.path.exists(label_path)

    counts = isolated_app.db.get_system_table_counts()
    assert counts["employees"] == 0
    assert counts["attendance"] == 0
    assert counts["occupancy_events"] == 0
    assert counts["security_alerts"] == 0
    assert counts["pending_snapshots"] == 0
    assert counts["app_users"] == 1
    assert counts["audit_logs"] == 1
    assert isolated_app.db.get_audit_logs()[0]["action"] == "SYSTEM_DATA_CLEANSE"
    assert len(isolated_app.backup_manager.list_backups()) >= 1

    # Second cleanse: clear backups as well
    r2 = client.post(
        "/system-health/data-cleanse",
        headers={"X-CSRFToken": csrf_tok, "X-Requested-With": "XMLHttpRequest"},
        data={
            "form_submitted": "1",
            "confirm_phrase": "delete all data",
            "clear_audit_logs": "1",
            "clear_backups": "1",
        },
    )
    assert r2.status_code == 200
    assert r2.get_json()["safety_backup"] is None
    assert isolated_app.backup_manager.list_backups() == []


def test_live_status_includes_alerts_and_flow_disabled_recognition_feed(isolated_app):
    """Live telemetry returns active alert flags/list and feeds Recognition Log even with flow counting disabled."""
    client = isolated_app.app.test_client()
    _setup_and_login(client)

    isolated_app.db.register_employee("Eyuel Kebede", department="Eng", position="Lead", employee_id="Emp701")
    isolated_app.db.mark_attendance("Emp701", camera_id="cam_0")
    isolated_app.db.record_security_alert(
        alert_type="UNKNOWN_PERSON",
        severity="MEDIUM",
        message="Unknown visitor detected on Main Entrance (Track #4)",
        track_id=4,
        camera_id="cam_0",
        camera_name="Main Entrance",
    )

    r_live = client.get("/api/live-status")
    assert r_live.status_code == 200
    data = r_live.get_json()
    assert data["active_alert_count"] == 1
    assert len(data["recent_alerts"]) == 1
    assert data["recent_alerts"][0]["alert_type"] == "UNKNOWN_PERSON"

    person_ids = {item["person_id"] for item in data["recent_detections"]}
    assert "Emp701" in person_ids
    assert "UNKNOWN" in person_ids

    r_page = client.get("/recognition")
    assert r_page.status_code == 200
    html = r_page.data.decode("utf-8", errors="ignore")
    assert 'id="recognitionLiveAlertBanner"' in html
    assert 'id="navbarAlertBadge"' in html
    assert 'id="sidebarAlertBadge"' in html
    assert "Unknown visitor detected on Main Entrance (Track #4)" in html


def test_reset_unknown_tracks_unlocks_stuck_track_after_enrollment(tmp_path, monkeypatch):
    """Refreshing gallery re-arms locked UNKNOWN tracks so newly enrolled faces switch to KNOWN."""
    from occupancy_tracker import OccupancyTracker, TrackState

    db_file = str(tmp_path / "unlock_track.db")
    tracker = OccupancyTracker(
        db_path=db_file,
        enable_face_recognition=True,
        device="cpu",
        half_precision=False,
        flow_counting_enabled=False,
    )
    try:
        t = TrackState(5, (200, 200))
        t.face_checked = True
        t.face_attempts = t.max_face_attempts
        t.person_type = "UNKNOWN"
        t.person_id = "UNKNOWN"
        t.person_name = "Unknown Person"
        tracker.tracks[5] = t

        assert tracker.get_latest_recognized_employee(include_unknown=False) is None
        unk = tracker.get_latest_recognized_employee(include_unknown=True)
        assert unk is not None and unk["person_type"] == "UNKNOWN"

        monkeypatch.setattr(tracker.recognition_voter, "refresh_gallery", lambda settings=None: None)
        tracker.refresh_face_gallery()

        assert t.face_checked is False
        assert t.face_attempts == 0
    finally:
        tracker.shutdown(timeout=2.0)


def test_detection_targeting_api_rbac_and_tracker_filters(isolated_app, tmp_path, monkeypatch):
    """Admin can configure detection target mode, confidence floor, and box area; tracker filters non-matching boxes."""
    import copy
    import shutil

    from occupancy_tracker import OccupancyTracker

    temp_cfg = tmp_path / "settings.yaml"
    shutil.copy2(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "settings.yaml"), temp_cfg)
    monkeypatch.setattr(isolated_app, "get_settings_path", lambda: str(temp_cfg))
    monkeypatch.setattr(isolated_app, "SETTINGS", copy.deepcopy(isolated_app.SETTINGS))

    client = isolated_app.app.test_client()
    csrf_tok = _setup_and_login(client)

    # Admin updates targeting mode to face_focused with raised confidence and box area
    r_ok = client.post(
        "/api/settings/detection-targeting",
        headers={"X-CSRFToken": csrf_tok, "X-Requested-With": "XMLHttpRequest"},
        json={
            "target_mode": "face_focused",
            "yolo_conf": 0.55,
            "min_box_area_pct": 2.5,
            "similarity_threshold": 0.42,
        },
    )
    assert r_ok.status_code == 200
    body = r_ok.get_json()
    assert body["target_mode"] == "face_focused"
    assert body["yolo_conf"] == 0.55
    assert body["min_box_area_pct"] == 2.5
    assert body["similarity_threshold"] == 0.42
    assert 'detection_target_mode: "face_focused"' in temp_cfg.read_text(encoding="utf-8")

    # Invalid threshold rejected
    r_bad = client.post(
        "/api/settings/detection-targeting",
        headers={"X-CSRFToken": csrf_tok, "X-Requested-With": "XMLHttpRequest"},
        json={"target_mode": "invalid_mode"},
    )
    assert r_bad.status_code == 400

    # Pages render Admin targeting controls
    assert 'id="detectionTargetingForm"' in client.get("/system-health").get_data(as_text=True)
    assert 'id="recTargetModeSelect"' in client.get("/recognition").get_data(as_text=True)

    # Non-Admin (Security Officer) blocked on POST
    client.post(
        "/system-health/users/create",
        data={"csrf_token": csrf_tok, "username": "sec_tgt", "password": "SecPassword123", "role": "Security Officer"},
    )
    with isolated_app.db.get_connection() as conn:
        conn.execute("UPDATE app_users SET must_change_password = 0 WHERE username = 'sec_tgt'")
    client.get("/logout")
    ltok = _extract_csrf_token(client.get("/login").data)
    client.post("/login", data={"csrf_token": ltok, "username": "sec_tgt", "password": "SecPassword123"})
    stok = _extract_csrf_token(client.get("/recognition").data)
    r_forbid = client.post(
        "/api/settings/detection-targeting",
        headers={"X-CSRFToken": stok, "X-Requested-With": "XMLHttpRequest"},
        json={"target_mode": "body_only"},
    )
    assert r_forbid.status_code == 403

    # Verify OccupancyTracker confidence, box-area, face_focused, and body_only behavior
    tracker = OccupancyTracker(
        db_path=str(tmp_path / "filter_trk.db"),
        enable_face_recognition=True,
        device="cpu",
        half_precision=False,
        flow_counting_enabled=False,
    )
    try:
        frame = np.full((400, 600, 3), 60, dtype=np.uint8)

        class _Box:
            def __init__(self, tid, xyxy, conf_val):
                self.cls = [0]
                self.id = [tid]
                self.xyxy = [xyxy]
                self.conf = [conf_val]

        class _Res:
            def __init__(self, boxes):
                self.boxes = boxes

        # Small box (20x20 = 400px = 0.16%) and low conf box (< 0.55) filtered out
        tracker.set_detection_targeting(target_mode="face_and_body", yolo_conf=0.55, min_box_area_pct=2.0)
        monkeypatch.setattr(
            tracker.engine,
            "track",
            lambda frame, **kw: [_Res([_Box(1, (10, 10, 30, 30), 0.90), _Box(2, (50, 50, 250, 300), 0.40)])],
        )
        tracker.process_frame(frame, annotate=False)
        assert len(tracker.tracks) == 0

        # face_focused skips faceless box
        tracker.set_detection_targeting(target_mode="face_focused", yolo_conf=0.50, min_box_area_pct=1.0)
        monkeypatch.setattr(tracker, "_box_has_detectable_face", lambda f, b: False)
        monkeypatch.setattr(
            tracker.engine,
            "track",
            lambda frame, **kw: [_Res([_Box(3, (50, 50, 250, 300), 0.85)])],
        )
        tracker.process_frame(frame, annotate=False)
        assert len(tracker.tracks) == 0

        # body_only tracks box cleanly without running face recognition or emitting unknown alerts
        tracker.set_detection_targeting(target_mode="body_only", yolo_conf=0.50, min_box_area_pct=1.0)
        assert tracker.enable_face_recognition is False
        tracker.process_frame(frame, annotate=False)
        assert 3 in tracker.tracks
        assert tracker.db.get_security_alerts(limit=10) == []
    finally:
        tracker.shutdown(timeout=2.0)
