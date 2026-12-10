"""Tests for video file import, validation, RBAC, and replay lifecycle."""

import io
import os
import time

import cv2
import numpy as np

from tests.test_web_security_and_rbac import _extract_csrf_token, _setup_and_login


def _make_sample_video(path, num_frames=8, width=320, height=240):
    """Create a minimal readable AVI video file using OpenCV."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    assert writer.isOpened(), f"Failed to initialize VideoWriter at {path}"
    for idx in range(num_frames):
        frame = np.full((height, width, 3), 30, dtype=np.uint8)
        cv2.rectangle(frame, (20 + idx * 10, 40), (90 + idx * 10, 180), (0, 200, 120), -1)
        writer.write(frame)
    writer.release()


def test_video_import_list_and_stop_flow(isolated_app, tmp_path, monkeypatch):
    videos_dir = tmp_path / "videos"
    uploads_dir = videos_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(isolated_app, "VIDEOS_DIR", str(videos_dir))
    monkeypatch.setattr(isolated_app, "VIDEO_UPLOADS_DIR", str(uploads_dir))
    monkeypatch.setattr(isolated_app, "CLOUD_DASHBOARD_ONLY", False)

    sample_video = tmp_path / "sample_entry.avi"
    _make_sample_video(sample_video)

    client = isolated_app.app.test_client()
    _setup_and_login(client)

    try:
        rec_page = client.get("/recognition")
        assert rec_page.status_code == 200
        assert b"Import Video" in rec_page.data
        csrf_tok = _extract_csrf_token(rec_page.data)

        create_viewer = client.post(
            "/system-health/users/create",
            data={
                "csrf_token": csrf_tok,
                "username": "viewer_vid",
                "password": "ViewerPassword1",
                "role": "Viewer",
            },
            follow_redirects=False,
        )
        assert create_viewer.status_code == 302

        # Upload unsupported format -> 400
        bad_ext = client.post(
            "/api/videos/import",
            headers={"X-CSRFToken": csrf_tok},
            data={"video_file": (io.BytesIO(b"not a video"), "bad.txt")},
            content_type="multipart/form-data",
        )
        assert bad_ext.status_code == 400

        # Upload real synthetic video -> 200 & activates cam_video
        with open(sample_video, "rb") as vf:
            imp_resp = client.post(
                "/api/videos/import",
                headers={"X-CSRFToken": csrf_tok},
                data={"video_file": (vf, "sample_entry.avi"), "loop": "1"},
                content_type="multipart/form-data",
            )
        assert imp_resp.status_code == 200, imp_resp.get_data(as_text=True)
        payload = imp_resp.get_json()
        assert payload["ok"] is True
        assert payload["camera_id"] == "cam_video"
        assert "camera=cam_video" in payload["stream_url"]
        assert any(c.get("id", c.get("index")) == "cam_video" for c in payload["cameras"])

        # Listing endpoint shows saved video and active_video metadata
        list_resp = client.get("/api/videos")
        assert list_resp.status_code == 200
        list_json = list_resp.get_json()
        assert list_json["ok"] is True
        assert list_json["active_video"] is not None
        assert len(list_json["videos"]) == 1
        rel_path = list_json["videos"][0]["path_rel"]
        assert rel_path.startswith("uploads/")

        # Give reader/pipeline a moment to produce a frame from cam_video
        raw_frame = None
        for _ in range(30):
            raw_frame = isolated_app.stream_manager.get_latest_raw_frame(camera_index="cam_video")
            if raw_frame is not None:
                break
            time.sleep(0.1)
        assert raw_frame is not None

        # Stop replay -> removes cam_video
        stop_resp = client.post(
            "/api/videos/stop",
            headers={"X-CSRFToken": csrf_tok},
        )
        assert stop_resp.status_code == 200
        stop_json = stop_resp.get_json()
        assert stop_json["ok"] is True
        assert stop_json["stopped"] is True
        assert not any(c.get("id", c.get("index")) == "cam_video" for c in stop_json["cameras"])

        # Re-activate from existing_video in videos/ without re-uploading
        reuse_resp = client.post(
            "/api/videos/import",
            headers={"X-CSRFToken": csrf_tok},
            data={"existing_video": rel_path, "loop": "1"},
        )
        assert reuse_resp.status_code == 200
        assert reuse_resp.get_json()["camera_id"] == "cam_video"

        # RBAC check: Viewer cannot import or stop videos
        client.get("/logout")
        with isolated_app.db.get_connection() as conn:
            conn.execute("UPDATE app_users SET must_change_password = 0 WHERE username = 'viewer_vid'")
        login_page = client.get("/login")
        login_tok = _extract_csrf_token(login_page.data)
        client.post(
            "/login",
            data={"csrf_token": login_tok, "username": "viewer_vid", "password": "ViewerPassword1"},
        )
        v_rec = client.get("/recognition")
        v_csrf = _extract_csrf_token(v_rec.data)
        assert client.post("/api/videos/stop", headers={"X-CSRFToken": v_csrf}).status_code == 403
        assert (
            client.post(
                "/api/videos/import",
                headers={"X-CSRFToken": v_csrf},
                data={"existing_video": rel_path},
            ).status_code
            == 403
        )
    finally:
        if hasattr(isolated_app.stream_manager, "stop_video_source"):
            isolated_app.stream_manager.stop_video_source()
        if hasattr(isolated_app.stream_manager, "shutdown"):
            isolated_app.stream_manager.shutdown()


def test_legacy_stream_manager_video_replay(isolated_app, tmp_path):
    """Ensure fallback VideoStreamManager also supports activate_video_source/stop_video_source."""
    sample_video = tmp_path / "legacy_test.avi"
    _make_sample_video(sample_video)

    mgr = isolated_app.VideoStreamManager()
    try:
        info = mgr.activate_video_source(os.fspath(sample_video), name="Legacy Test Video", loop=True)
        assert info["id"] == "cam_video"
        assert any(c.get("id") == "cam_video" for c in mgr.get_camera_list())

        frame = mgr.get_latest_raw_frame(camera_index="cam_video")
        assert frame is not None
        assert frame.shape[0] > 0
        assert mgr.stop_video_source() is True
    finally:
        for w in list(mgr._workers.values()):
            w.stop()
