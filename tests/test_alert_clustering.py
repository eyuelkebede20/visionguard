"""Tests for unknown-person alert clustering, wrong-photo deletion, and bulk approve-assign."""

import os
import shutil

import cv2
import numpy as np

from tests.test_web_security_and_rbac import _extract_csrf_token, _setup_and_login
from utils import snapshot_clusters


def test_cluster_grouping_wrong_photo_delete_and_bulk_approve(isolated_app):
    client = isolated_app.app.test_client()
    _setup_and_login(client)

    snap_dir = os.path.join(isolated_app.PROJECT_ROOT, "reports", "pending_snapshots")
    os.makedirs(snap_dir, exist_ok=True)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    f1 = os.path.join(root, "tests", "fixtures", "face_samples", "Emp001", "face1.jpg")
    f2 = os.path.join(root, "tests", "fixtures", "face_samples", "Emp001", "face2.jpg")

    s1_name = "pytest_cluster_a1.jpg"
    s2_name = "pytest_cluster_a2.jpg"
    s3_name = "pytest_cluster_wrong.jpg"
    created_files = [
        os.path.join(snap_dir, s1_name),
        os.path.join(snap_dir, s2_name),
        os.path.join(snap_dir, s3_name),
    ]

    try:
        shutil.copy2(f1, created_files[0])
        shutil.copy2(f2, created_files[1])
        # Synthetic non-face / distinct distractor image
        noise = np.full((200, 200, 3), 40, dtype=np.uint8)
        cv2.rectangle(noise, (20, 20), (180, 180), (0, 120, 220), -1)
        cv2.imwrite(created_files[2], noise)

        a1 = isolated_app.db.record_security_alert(
            alert_type="UNKNOWN_PERSON",
            severity="MEDIUM",
            message="Unknown Track #11",
            track_id=11,
            snapshot_path=f"reports/pending_snapshots/{s1_name}",
        )
        a2 = isolated_app.db.record_security_alert(
            alert_type="UNKNOWN_PERSON",
            severity="MEDIUM",
            message="Unknown Track #12",
            track_id=12,
            snapshot_path=f"reports/pending_snapshots/{s2_name}",
        )
        a3 = isolated_app.db.record_security_alert(
            alert_type="UNKNOWN_PERSON",
            severity="MEDIUM",
            message="Unknown Track #13",
            track_id=13,
            snapshot_path=f"reports/pending_snapshots/{s3_name}",
        )
        isolated_app.db.record_pending_snapshot(11, f"reports/pending_snapshots/{s1_name}")
        isolated_app.db.record_pending_snapshot(12, f"reports/pending_snapshots/{s2_name}")
        isolated_app.db.record_pending_snapshot(13, f"reports/pending_snapshots/{s3_name}")

        page = client.get("/security-alerts")
        assert page.status_code == 200
        html = page.get_data(as_text=True)
        assert "Unrecognized People &mdash; Bulk Review" in html
        assert "clusterReviewModal" in html
        assert "alertClustersData" in html
        csrf_tok = _extract_csrf_token(page.data)

        # Delete the non-matching image (#a3) -> dismisses alert and removes file from disk
        rm_resp = client.post(
            "/security-alerts/snapshot/remove",
            headers={"X-CSRFToken": csrf_tok},
            json={"alert_id": a3},
        )
        assert rm_resp.status_code == 200
        assert rm_resp.get_json()["deleted_file"] is True
        assert not os.path.exists(created_files[2])
        assert isolated_app.db.get_security_alert(a3)["status"] == "DISMISSED"

        # Bulk approve & assign remaining 2 alerts (#a1, #a2) as a new employee
        bulk_resp = client.post(
            "/security-alerts/bulk-approve-assign",
            headers={"X-CSRFToken": csrf_tok},
            json={
                "alert_ids": [a1, a2],
                "assign_mode": "new",
                "name": "Bulk Reviewed Person",
                "department": "Engineering",
                "position": "Analyst",
            },
        )
        assert bulk_resp.status_code == 200, bulk_resp.get_data(as_text=True)
        b_json = bulk_resp.get_json()
        assert b_json["ok"] is True
        assert b_json["resolved_count"] == 2
        assert b_json["saved_photos"] == 2
        assert isolated_app.db.get_security_alert(a1)["status"] == "ACKNOWLEDGED"
        assert isolated_app.db.get_security_alert(a2)["status"] == "ACKNOWLEDGED"
        assert isolated_app.db.employee_exists(b_json["employee_id"]) is True
    finally:
        for fp in created_files:
            if os.path.isfile(fp):
                os.remove(fp)


def test_bulk_dismiss_and_rbac_on_cluster_routes(isolated_app):
    client = isolated_app.app.test_client()
    _setup_and_login(client)

    a1 = isolated_app.db.record_security_alert(
        alert_type="UNKNOWN_PERSON", severity="LOW", message="Unknown #901", track_id=901
    )
    a2 = isolated_app.db.record_security_alert(
        alert_type="UNKNOWN_PERSON", severity="LOW", message="Unknown #902", track_id=902
    )
    csrf_tok = _extract_csrf_token(client.get("/security-alerts").data)

    d_resp = client.post(
        "/security-alerts/bulk-dismiss",
        headers={"X-CSRFToken": csrf_tok},
        json={"alert_ids": [a1, a2]},
    )
    assert d_resp.status_code == 200
    assert d_resp.get_json()["dismissed_count"] == 2
    assert isolated_app.db.get_security_alert(a1)["status"] == "DISMISSED"
    assert isolated_app.db.get_security_alert(a2)["status"] == "DISMISSED"

    # Viewer blocked (403)
    client.post(
        "/system-health/users/create",
        data={"csrf_token": csrf_tok, "username": "viewer_blk", "password": "ViewerPassword1", "role": "Viewer"},
    )
    client.get("/logout")
    with isolated_app.db.get_connection() as conn:
        conn.execute("UPDATE app_users SET must_change_password = 0 WHERE username = 'viewer_blk'")
    ltok = _extract_csrf_token(client.get("/login").data)
    client.post("/login", data={"csrf_token": ltok, "username": "viewer_blk", "password": "ViewerPassword1"})
    vtok = _extract_csrf_token(client.get("/security-alerts").data)

    assert client.post("/security-alerts/bulk-approve-assign", headers={"X-CSRFToken": vtok}, json={"alert_ids": [a1]}).status_code == 403
    assert client.post("/security-alerts/snapshot/remove", headers={"X-CSRFToken": vtok}, json={"alert_id": a1}).status_code == 403
    assert client.post("/security-alerts/bulk-dismiss", headers={"X-CSRFToken": vtok}, json={"alert_ids": [a1]}).status_code == 403


def test_bulk_routes_ignore_already_resolved_alerts(isolated_app):
    client = isolated_app.app.test_client()
    _setup_and_login(client)
    a1 = isolated_app.db.record_security_alert(
        alert_type="UNKNOWN_PERSON", severity="LOW", message="Unknown #903", track_id=903
    )
    isolated_app.db.dismiss_security_alert(a1, acknowledged_by="tester")
    csrf_tok = _extract_csrf_token(client.get("/security-alerts").data)
    headers = {"X-CSRFToken": csrf_tok}
    before = len(isolated_app.db.get_all_employees())

    resp = client.post(
        "/security-alerts/bulk-approve-assign",
        headers=headers,
        json={"alert_ids": [a1], "assign_mode": "new", "name": "Should Not Exist"},
    )
    assert resp.status_code == 409
    assert len(isolated_app.db.get_all_employees()) == before

    d_resp = client.post("/security-alerts/bulk-dismiss", headers=headers, json={"alert_ids": [a1]})
    assert d_resp.get_json()["dismissed_count"] == 0


def test_clustering_matches_against_any_group_member(monkeypatch):
    vectors = {
        "a": np.array([1.0, 0.0], dtype=np.float32),
        "b": np.array([0.8, 0.6], dtype=np.float32),
        # Close to "b" but below threshold against "a" (the group's first capture).
        "c": np.array([0.28, 0.96], dtype=np.float32),
    }
    monkeypatch.setattr(snapshot_clusters, "_extract_feature", lambda path, recognizer=None: ("emb", vectors[path]))
    alerts = [
        {"id": i, "status": "ACTIVE", "alert_type": "UNKNOWN_PERSON", "snapshot_path": p}
        for i, p in enumerate("abc", start=1)
    ]
    clusters, _ = snapshot_clusters.cluster_active_identity_alerts(
        alerts, [], resolve_path_fn=lambda p: p, build_url_fn=lambda p: f"/s/{p}", emb_threshold=0.7
    )
    assert [c["alert_ids"] for c in clusters] == [[1, 2, 3]]
