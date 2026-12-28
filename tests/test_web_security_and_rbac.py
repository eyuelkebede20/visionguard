"""Tests for Flask security hardening, RBAC, edge sync idempotency, and auto-capture enrollment."""

import io
import os
import re


def _extract_csrf_token(html_bytes):
    text = html_bytes.decode("utf-8", errors="ignore")
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', text)
    if m:
        return m.group(1)
    m2 = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', text)
    return m2.group(1) if m2 else ""


def _setup_and_login(client, username="admin1", password="StrongPassword1"):
    setup_page = client.get("/setup")
    assert setup_page.status_code == 200
    token = _extract_csrf_token(setup_page.data)
    resp = client.post(
        "/setup",
        data={
            "csrf_token": token,
            "username": username,
            "password": password,
            "confirm_password": password,
        },
        follow_redirects=False,
    )
    assert resp.status_code == 302

    login_page = client.get("/login")
    login_token = _extract_csrf_token(login_page.data)
    resp_login = client.post(
        "/login",
        data={"csrf_token": login_token, "username": username, "password": password},
        follow_redirects=False,
    )
    assert resp_login.status_code == 302
    assert "/dashboard" in resp_login.headers["Location"]


def test_security_headers_and_csrf_enforcement(isolated_app):
    client = isolated_app.app.test_client()

    # Security headers present on responses even without Nginx
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert health_resp.headers.get("X-Frame-Options") == "DENY"
    assert health_resp.headers.get("Referrer-Policy") == "same-origin"
    assert "Content-Security-Policy" in health_resp.headers

    # POST without CSRF token returns 400 Bad Request
    bad_post = client.post(
        "/setup",
        data={"username": "admin1", "password": "StrongPassword1", "confirm_password": "StrongPassword1"},
    )
    assert bad_post.status_code == 400


def test_login_rate_limiting_and_rbac(isolated_app):
    client = isolated_app.app.test_client()
    _setup_and_login(client)

    # Create a Viewer account via /system-health/users/create
    dash = client.get("/dashboard")
    csrf_tok = _extract_csrf_token(dash.data)
    create_resp = client.post(
        "/system-health/users/create",
        data={
            "csrf_token": csrf_tok,
            "username": "viewer1",
            "password": "ViewerPass123",
            "role": "Viewer",
        },
        follow_redirects=False,
    )
    assert create_resp.status_code == 302

    # Sign out admin, sign in as Viewer (clear forced password change first)
    client.get("/logout")
    with isolated_app.db.get_connection() as conn:
        conn.execute("UPDATE app_users SET must_change_password = 0 WHERE username = 'viewer1'")

    login_page = client.get("/login")
    login_tok = _extract_csrf_token(login_page.data)
    r_v = client.post(
        "/login",
        data={"csrf_token": login_tok, "username": "viewer1", "password": "ViewerPass123"},
        follow_redirects=False,
    )
    assert r_v.status_code == 302

    # Viewer allowed on /dashboard, /employees, /occupancy, /attendance -> 200
    for path in ("/dashboard", "/employees", "/occupancy", "/attendance", "/security-alerts"):
        assert client.get(path).status_code == 200

    # Viewer denied on Admin/Security routes -> 403
    assert client.get("/system-health").status_code == 403
    v_tok = _extract_csrf_token(client.get("/employees").data)
    assert client.post("/employees/add", data={"csrf_token": v_tok, "name": "Test"}).status_code == 403
    assert client.post("/occupancy/reset", data={"csrf_token": v_tok}).status_code == 403

    # Verify login rate limit triggers 429 on 6th POST attempt within 1 minute
    client.get("/logout")
    isolated_app.limiter.reset()
    lp = client.get("/login")
    ltok = _extract_csrf_token(lp.data)
    codes = []
    for _ in range(6):
        r = client.post("/login", data={"csrf_token": ltok, "username": "nobody", "password": "Wrong1234"})
        codes.append(r.status_code)
    assert codes[-1] == 429


def test_edge_sync_idempotency_across_repeated_cycles(isolated_app):
    client = isolated_app.app.test_client()

    # Unauthorized without key -> 401
    assert client.post("/api/edge/sync", json={}).status_code == 401

    payload = {
        "site_id": "door-east-1",
        "employees": [
            {"employee_id": "Emp010", "name": "Abebe Bikila", "department": "Operations", "position": "Lead"}
        ],
        "occupancy_events": [
            {
                "edge_row_id": 101,
                "track_id": 7,
                "person_type": "KNOWN",
                "person_id": "Emp010",
                "person_name": "Abebe Bikila",
                "event_type": "ENTRY",
                "current_occupancy": 1,
                "confidence": 42.5,
                "date": "2026-12-09",
                "time": "08:55:00",
            }
        ],
        "security_alerts": [
            {
                "edge_row_id": 55,
                "alert_type": "UNKNOWN_PERSON",
                "severity": "MEDIUM",
                "message": "Visitor at door",
                "track_id": 9,
                "date": "2026-12-09",
                "time": "08:56:00",
            }
        ],
        "daily_summary": {
            "date": "2026-12-09",
            "total_entries": 1,
            "total_exits": 0,
            "peak_occupancy": 1,
            "current_occupancy": 1,
            "known_inside": 1,
            "unknown_inside": 0,
        },
    }

    headers = {"X-Edge-Api-Key": "test-edge-secret-key"}
    for _ in range(3):
        r = client.post("/api/edge/sync", headers=headers, json=payload)
        assert r.status_code == 200
        assert r.get_json()["ok"] is True

    # Row counts must remain 1 after 3 consecutive sync cycles
    counts = isolated_app.db.get_system_table_counts()
    assert counts["employees"] == 1
    assert counts["occupancy_events"] == 1
    assert counts["security_alerts"] == 1
    assert counts["attendance"] == 1


def test_auto_face_capture_and_end_naming_workflow(isolated_app):
    client = isolated_app.app.test_client()
    _setup_and_login(client)

    emp_page = client.get("/employees")
    csrf_tok = _extract_csrf_token(emp_page.data)

    sample_face = os.path.join(
        os.path.dirname(__file__), "fixtures", "face_samples", "Emp001", "face1.jpg"
    )
    with open(sample_face, "rb") as f:
        face_bytes = f.read()

    # Step 1: Auto-capture 2 frames into session
    sid = "pytest_cap_session_1"
    for _ in range(2):
        r_cap = client.post(
            "/api/employees/auto-capture-frame",
            headers={"X-CSRFToken": csrf_tok},
            data={
                "capture_session_id": sid,
                "target_count": "3",
                "source": "browser",
                "frame": (io.BytesIO(face_bytes), "frame.jpg"),
            },
            content_type="multipart/form-data",
        )
        assert r_cap.status_code == 200
        body = r_cap.get_json()
        assert body["ok"] is True
        assert body["accepted"] is True

    # Step 2: Set name at the end of capture, register employee, and train LBPH
    r_done = client.post(
        "/api/employees/complete-auto-capture",
        headers={"X-CSRFToken": csrf_tok},
        json={
            "capture_session_id": sid,
            "name": "Mekdes Tadesse",
            "department": "Engineering",
            "position": "CV Engineer",
        },
    )
    assert r_done.status_code == 200
    done_json = r_done.get_json()
    assert done_json["ok"] is True
    assert done_json["saved_count"] == 2
    assert done_json["retrain_ok"] is True
    assert isolated_app.db.employee_exists(done_json["employee_id"]) is True


def test_employee_management_ui_and_upload_workflows(isolated_app):
    client = isolated_app.app.test_client()
    _setup_and_login(client)

    emp_page = client.get("/employees")
    assert emp_page.status_code == 200
    csrf_tok = _extract_csrf_token(emp_page.data)

    # Register an employee with empty department to verify Unassigned filter attribute
    r_add = client.post(
        "/employees/add",
        data={
            "csrf_token": csrf_tok,
            "employee_id": "Emp099",
            "name": "Hanna Tesfaye",
            "department": "",
            "position": "",
        },
        follow_redirects=False,
    )
    assert r_add.status_code == 302

    html = client.get("/employees").get_data(as_text=True)
    assert 'data-department="Unassigned"' in html
    assert 'data-default-action="/employees/upload-faces"' in html
    assert 'data-purge-url="/employees/Emp099/purge"' in html
    assert "data-empty-row" in html
    assert "Registered Staff" in html
    assert "Needs Photos" in html

    # Upload via default route (modal top-toolbar path)
    sample_face = os.path.join(
        os.path.dirname(__file__), "fixtures", "face_samples", "Emp001", "face1.jpg"
    )
    with open(sample_face, "rb") as f:
        r_up = client.post(
            "/employees/upload-faces",
            headers={"X-CSRFToken": csrf_tok},
            data={
                "csrf_token": csrf_tok,
                "employee_id": "Emp099",
                "retrain_model": "1",
                "face_images": (io.BytesIO(f.read()), "face1.jpg"),
            },
            content_type="multipart/form-data",
            follow_redirects=False,
        )
    assert r_up.status_code == 302

    # Create a Viewer account and confirm read-only rendering on /employees
    r_user = client.post(
        "/system-health/users/create",
        data={
            "csrf_token": csrf_tok,
            "username": "viewer_ui",
            "password": "ViewerPass123",
            "role": "Viewer",
        },
        follow_redirects=False,
    )
    assert r_user.status_code == 302
    client.get("/logout")
    with isolated_app.db.get_connection() as conn:
        conn.execute("UPDATE app_users SET must_change_password = 0 WHERE username = 'viewer_ui'")

    login_tok = _extract_csrf_token(client.get("/login").data)
    r_vlogin = client.post(
        "/login",
        data={"csrf_token": login_tok, "username": "viewer_ui", "password": "ViewerPass123"},
        follow_redirects=False,
    )
    assert r_vlogin.status_code == 302

    viewer_html = client.get("/employees").get_data(as_text=True)
    assert "Hanna Tesfaye" in viewer_html
    assert 'id="employeePhotoModal"' in viewer_html
    assert 'id="addEmployeeModal"' not in viewer_html
    assert 'id="deleteEmployeeModal"' not in viewer_html


def test_security_alert_tick_approve_and_assign_workflow(isolated_app):
    import shutil

    client = isolated_app.app.test_client()
    _setup_and_login(client)

    alerts_page = client.get("/security-alerts")
    assert alerts_page.status_code == 200
    csrf_tok = _extract_csrf_token(alerts_page.data)

    # Register an existing employee so we can assign an alert directly to them
    r_emp = client.post(
        "/employees/add",
        data={
            "csrf_token": csrf_tok,
            "employee_id": "Emp050",
            "name": "Dawit Bekele",
            "department": "Operations",
            "position": "Lead",
        },
        follow_redirects=False,
    )
    assert r_emp.status_code == 302

    sample_face = os.path.join(
        os.path.dirname(__file__), "fixtures", "face_samples", "Emp001", "face1.jpg"
    )
    snap_dir = os.path.join(isolated_app.PROJECT_ROOT, "reports", "pending_snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    snap_filename = "pytest_alert_assign_sample.jpg"
    snap_abs = os.path.join(snap_dir, snap_filename)
    snap_rel = f"reports/pending_snapshots/{snap_filename}"
    shutil.copy2(sample_face, snap_abs)

    try:
        snap_id = isolated_app.db.record_pending_snapshot(
            track_id=77,
            snapshot_path=snap_rel,
            camera_id="cam_0",
            camera_name="Main Entrance",
        )
        alert1_id = isolated_app.db.record_security_alert(
            alert_type="UNKNOWN_PERSON",
            severity="MEDIUM",
            message="Unknown visitor detected on Main Entrance (Track #77)",
            track_id=77,
            snapshot_path=snap_rel,
            camera_id="cam_0",
            camera_name="Main Entrance",
        )
        alert2_id = isolated_app.db.record_security_alert(
            alert_type="UNKNOWN_PERSON",
            severity="MEDIUM",
            message="Unknown visitor detected (Track #78)",
            track_id=78,
            snapshot_path=snap_rel,
        )

        # Render /security-alerts and verify inline thumbnail + Approve & Add modal button render cleanly
        html = client.get("/security-alerts").get_data(as_text=True)
        assert f'src="/snapshots/{snap_filename}"' in html
        assert "Approve &amp; Add" in html
        assert 'id="alertsBulkViewBtn"' in html
        assert 'id="alertsListViewBtn"' in html
        assert 'id="alertsSplitViewBtn"' in html
        assert f'data-enroll-url="/security-alerts/{alert1_id}/approve-assign"' in html
        assert f'data-acknowledge-url="/security-alerts/{alert1_id}/acknowledge"' in html
        assert 'id="enrollExistingEmpSelect"' in html
        assert "Dawit Bekele (Emp050)" in html

        # Step 1-click flow: Approve Alert #1 and assign to existing employee Emp050
        r_assign = client.post(
            f"/security-alerts/{alert1_id}/approve-assign",
            data={
                "csrf_token": csrf_tok,
                "assign_mode": "existing",
                "existing_employee_id": "Emp050",
            },
            follow_redirects=False,
        )
        assert r_assign.status_code == 302

        updated_alert = isolated_app.db.get_security_alert(alert1_id)
        assert updated_alert["status"] == "ACKNOWLEDGED"
        assert "Approved & assigned to Dawit Bekele (Emp050)" in updated_alert["details"]

        enrolled_snaps = [s for s in isolated_app.db.get_pending_snapshots(status="ENROLLED") if int(s["id"]) == int(snap_id)]
        assert len(enrolled_snaps) == 1

        emp50_faces = isolated_app._list_employee_face_files("Emp050")
        assert len(emp50_faces) >= 1

        # Step 1-click flow: Approve Alert #2 by creating a new employee directly
        r_new = client.post(
            f"/security-alerts/{alert2_id}/approve-assign",
            data={
                "csrf_token": csrf_tok,
                "assign_mode": "new",
                "name": "Selamawit Girma",
                "department": "Security",
                "position": "Officer",
            },
            follow_redirects=False,
        )
        assert r_new.status_code == 302
        new_alert = isolated_app.db.get_security_alert(alert2_id)
        assert new_alert["status"] == "ACKNOWLEDGED"
        assert "Approved & assigned to Selamawit Girma" in new_alert["details"]
    finally:
        if os.path.isfile(snap_abs):
            os.remove(snap_abs)


def test_session_revocation_on_deactivate_and_delete(isolated_app):
    """Deactivating or deleting a user must invalidate their existing session immediately."""
    admin = isolated_app.app.test_client()
    _setup_and_login(admin)

    admin_tok = _extract_csrf_token(admin.get("/system-health").data)
    r_create = admin.post(
        "/system-health/users/create",
        data={
            "csrf_token": admin_tok,
            "username": "revoke_viewer",
            "password": "ViewerPass123",
            "role": "Viewer",
        },
        follow_redirects=False,
    )
    assert r_create.status_code == 302

    with isolated_app.db.get_connection() as conn:
        conn.execute("UPDATE app_users SET must_change_password = 0 WHERE username = 'revoke_viewer'")
        uid = int(conn.execute("SELECT id FROM app_users WHERE username = 'revoke_viewer'").fetchone()[0])

    viewer = isolated_app.app.test_client()
    login_tok = _extract_csrf_token(viewer.get("/login").data)
    r_login = viewer.post(
        "/login",
        data={"csrf_token": login_tok, "username": "revoke_viewer", "password": "ViewerPass123"},
        follow_redirects=False,
    )
    assert r_login.status_code == 302
    assert viewer.get("/dashboard").status_code == 200

    # Deactivate while the session is live -> the next request must not be authenticated.
    admin_tok = _extract_csrf_token(admin.get("/system-health").data)
    r_toggle = admin.post(
        f"/system-health/users/{uid}/toggle-active",
        data={"csrf_token": admin_tok},
        follow_redirects=False,
    )
    assert r_toggle.status_code == 302
    resp = viewer.get("/dashboard", follow_redirects=False)
    assert resp.status_code == 302
    assert "/login" in resp.headers["Location"]

    # Reactivate, sign in again, then delete -> session revoked again.
    admin_tok = _extract_csrf_token(admin.get("/system-health").data)
    admin.post(
        f"/system-health/users/{uid}/toggle-active",
        data={"csrf_token": admin_tok},
        follow_redirects=False,
    )
    login_tok = _extract_csrf_token(viewer.get("/login").data)
    r_login2 = viewer.post(
        "/login",
        data={"csrf_token": login_tok, "username": "revoke_viewer", "password": "ViewerPass123"},
        follow_redirects=False,
    )
    assert r_login2.status_code == 302
    assert viewer.get("/dashboard").status_code == 200

    admin_tok = _extract_csrf_token(admin.get("/system-health").data)
    r_delete = admin.post(
        f"/system-health/users/{uid}/delete",
        data={"csrf_token": admin_tok},
        follow_redirects=False,
    )
    assert r_delete.status_code == 302
    resp = viewer.get("/dashboard", follow_redirects=False)
    assert resp.status_code == 302
    assert "/login" in resp.headers["Location"]


def test_edge_snapshot_upload_validation_and_no_overwrite(isolated_app):
    """Snapshot uploads must be authenticated, validated as images, and never silently overwritten."""
    import uuid

    client = isolated_app.app.test_client()
    headers = {"X-Edge-Api-Key": "test-edge-secret-key"}
    name = f"pytest_edge_snap_{uuid.uuid4().hex}.jpg"
    snap_dir = os.path.join(isolated_app.PROJECT_ROOT, "reports", "pending_snapshots")
    dest = os.path.join(snap_dir, name)
    face_dir = os.path.join(os.path.dirname(__file__), "fixtures", "face_samples", "Emp001")
    with open(os.path.join(face_dir, "face1.jpg"), "rb") as f:
        first_bytes = f.read()
    with open(os.path.join(face_dir, "face2.jpg"), "rb") as f:
        second_bytes = f.read()

    try:
        assert client.post("/api/edge/snapshot", data={}).status_code == 401
        assert client.post("/api/edge/snapshot", headers=headers, data={}).status_code == 400

        r_invalid = client.post(
            "/api/edge/snapshot",
            headers=headers,
            data={"snapshot": (io.BytesIO(b"definitely not an image"), name)},
            content_type="multipart/form-data",
        )
        assert r_invalid.status_code == 400

        r_ok = client.post(
            "/api/edge/snapshot",
            headers=headers,
            data={"snapshot": (io.BytesIO(first_bytes), name)},
            content_type="multipart/form-data",
        )
        assert r_ok.status_code == 200
        assert r_ok.get_json()["ok"] is True
        assert os.path.isfile(dest)
        with open(dest, "rb") as f:
            stored = f.read()

        # Replaying the same snapshot is idempotent.
        r_replay = client.post(
            "/api/edge/snapshot",
            headers=headers,
            data={"snapshot": (io.BytesIO(first_bytes), name)},
            content_type="multipart/form-data",
        )
        assert r_replay.status_code == 200
        assert r_replay.get_json().get("duplicate") is True

        # Reusing the filename with different content must be rejected, and the stored file must not change.
        r_conflict = client.post(
            "/api/edge/snapshot",
            headers=headers,
            data={"snapshot": (io.BytesIO(second_bytes), name)},
            content_type="multipart/form-data",
        )
        assert r_conflict.status_code == 409
        with open(dest, "rb") as f:
            assert f.read() == stored
    finally:
        if os.path.isfile(dest):
            os.remove(dest)


def test_employee_reference_photo_gallery_and_single_delete(isolated_app):
    """Admins can list, view, and delete individual employee reference photos before retraining."""
    client = isolated_app.app.test_client()
    _setup_and_login(client)
    csrf_tok = _extract_csrf_token(client.get("/employees").data)

    face_dir = os.path.join(os.path.dirname(__file__), "fixtures", "face_samples", "Emp001")
    with open(os.path.join(face_dir, "face1.jpg"), "rb") as f1, open(os.path.join(face_dir, "face2.jpg"), "rb") as f2:
        b1, b2 = f1.read(), f2.read()

    r_add = client.post(
        "/employees/add",
        data={
            "csrf_token": csrf_tok,
            "employee_id": "Emp099",
            "name": "Photo Gallery User",
            "department": "QA",
            "position": "Tester",
        },
        follow_redirects=False,
    )
    assert r_add.status_code == 302

    emp_dir = os.path.join(isolated_app.get_face_database_dir(), "Emp099")
    os.makedirs(emp_dir, exist_ok=True)
    with open(os.path.join(emp_dir, "ref_good.jpg"), "wb") as out1:
        out1.write(b1)
    with open(os.path.join(emp_dir, "ref_bad.jpg"), "wb") as out2:
        out2.write(b2)

    list_resp = client.get("/api/employees/Emp099/photos")
    assert list_resp.status_code == 200
    payload = list_resp.get_json()
    assert payload["ok"] is True
    assert payload["face_count"] == 2
    names = [p["filename"] for p in payload["photos"]]
    assert names == ["ref_bad.jpg", "ref_good.jpg"]

    # Individual photo URL serves the image
    img_resp = client.get(payload["photos"][0]["url"])
    assert img_resp.status_code == 200
    img_resp.close()

    # Path traversal is rejected
    bad_del = client.post(
        "/api/employees/Emp099/photos/delete",
        headers={"X-CSRFToken": csrf_tok},
        json={"filename": "../secret.jpg"},
    )
    assert bad_del.status_code == 400

    # Delete the wrong photo, verify 1 remains, and retrain succeeds
    del_resp = client.post(
        "/api/employees/Emp099/photos/delete",
        headers={"X-CSRFToken": csrf_tok},
        json={"filename": "ref_bad.jpg"},
    )
    assert del_resp.status_code == 200
    d_json = del_resp.get_json()
    assert d_json["ok"] is True
    assert d_json["remaining_count"] == 1
    assert not os.path.exists(os.path.join(emp_dir, "ref_bad.jpg"))
    assert os.path.exists(os.path.join(emp_dir, "ref_good.jpg"))

    retrain_resp = client.post(
        "/employees/retrain",
        data={"csrf_token": csrf_tok},
        follow_redirects=False,
    )
    assert retrain_resp.status_code == 302


def test_predictive_employee_search_controls_rendered(isolated_app):
    """Employee selection controls in alerts, employees, and live track panel opt into predictive search."""
    client = isolated_app.app.test_client()
    _setup_and_login(client)

    alerts_html = client.get("/security-alerts").get_data(as_text=True)
    assert 'id="enrollExistingEmpSelect"' in alerts_html
    assert 'id="clusterExistingEmpSelect"' in alerts_html
    assert 'id="trackExisting"' in alerts_html
    assert alerts_html.count("data-employee-search") >= 3

    employees_html = client.get("/employees").get_data(as_text=True)
    assert 'id="uploadEmpSelect"' in employees_html
    assert 'id="autoEnrollExistingSelect"' in employees_html
    assert employees_html.count("data-employee-search") >= 3

