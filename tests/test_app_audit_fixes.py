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
        os.path.dirname(os.path.dirname(__file__)), "face_database", "Emp001", "face1.jpg"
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
        os.path.dirname(os.path.dirname(__file__)), "face_database", "Emp001", "face1.jpg"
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
