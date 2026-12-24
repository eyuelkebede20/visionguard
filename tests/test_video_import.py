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

        # Upload real synthetic video in live_replay mode (keeping temp file to test reuse) -> 200 & activates cam_video
        with open(sample_video, "rb") as vf:
            imp_resp = client.post(
                "/api/videos/import",
                headers={"X-CSRFToken": csrf_tok},
                data={
                    "video_file": (vf, "sample_entry.avi"),
                    "mode": "live_replay",
                    "loop": "1",
                    "auto_delete": "0",
                },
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
            data={"existing_video": rel_path, "mode": "live_replay", "loop": "1", "auto_delete": "0"},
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


def test_process_once_extracts_and_deletes_video(isolated_app, tmp_path, monkeypatch):
    """Default process_once mode scans frames once and immediately deletes the uploaded video."""
    videos_dir = tmp_path / "videos_once"
    uploads_dir = videos_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(isolated_app, "VIDEOS_DIR", str(videos_dir))
    monkeypatch.setattr(isolated_app, "VIDEO_UPLOADS_DIR", str(uploads_dir))
    monkeypatch.setattr(isolated_app, "CLOUD_DASHBOARD_ONLY", False)

    sample_video = tmp_path / "once_clip.avi"
    _make_sample_video(sample_video, num_frames=10)

    client = isolated_app.app.test_client()
    _setup_and_login(client)
    csrf_tok = _extract_csrf_token(client.get("/recognition").data)

    with open(sample_video, "rb") as vf:
        resp = client.post(
            "/api/videos/import",
            headers={"X-CSRFToken": csrf_tok},
            data={"video_file": (vf, "once_clip.avi"), "mode": "process_once", "auto_delete": "1"},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200, resp.get_data(as_text=True)
    body = resp.get_json()
    assert body["ok"] is True
    assert body["mode"] == "process_once"
    assert body["deleted_file"] is True
    assert body["summary"]["frames_analyzed"] >= 1
    assert os.listdir(uploads_dir) == []


def test_extract_faces_from_video_and_auto_delete(isolated_app, tmp_path, monkeypatch):
    """Uploading a face video extracts diverse cropped samples into session and deletes the video."""
    videos_dir = tmp_path / "videos_extract"
    uploads_dir = videos_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(isolated_app, "VIDEOS_DIR", str(videos_dir))
    monkeypatch.setattr(isolated_app, "VIDEO_UPLOADS_DIR", str(uploads_dir))

    root = os.path.dirname(os.path.abspath(__file__))
    f1 = cv2.imread(os.path.join(root, "fixtures", "face_samples", "Emp001", "face1.jpg"))
    f2 = cv2.imread(os.path.join(root, "fixtures", "face_samples", "Emp001", "face2.jpg"))
    assert f1 is not None and f2 is not None

    face_vid = tmp_path / "face_sample.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(face_vid), fourcc, 5.0, (480, 360))
    assert writer.isOpened()
    for idx, src in enumerate((f1, cv2.flip(f2, 1), cv2.convertScaleAbs(f1, alpha=1.15, beta=12), f2)):
        canvas = np.full((360, 480, 3), 180, dtype=np.uint8)
        resized = cv2.resize(src, (200, 200))
        x_off = 80 + idx * 35
        canvas[70:270, x_off : x_off + 200] = resized
        writer.write(canvas)
    writer.release()

    client = isolated_app.app.test_client()
    _setup_and_login(client)
    csrf_tok = _extract_csrf_token(client.get("/employees").data)

    sid = f"pytest_vid_extract_{os.getpid()}_{int(time.time() * 1000)}"
    with open(face_vid, "rb") as vf:
        ext_resp = client.post(
            "/api/employees/extract-faces-from-video",
            headers={"X-CSRFToken": csrf_tok},
            data={"capture_session_id": sid, "target_count": "5", "video_file": (vf, "face_sample.avi")},
            content_type="multipart/form-data",
        )
    assert ext_resp.status_code == 200, ext_resp.get_data(as_text=True)
    ext_json = ext_resp.get_json()
    assert ext_json["ok"] is True
    assert ext_json["deleted_video"] is True
    assert ext_json["count"] >= 2
    assert os.listdir(uploads_dir) == []

    # Complete enrollment with extracted crops
    comp = client.post(
        "/api/employees/complete-auto-capture",
        headers={"X-CSRFToken": csrf_tok},
        json={"capture_session_id": sid, "name": "Video Enrolled User"},
    )
    assert comp.status_code == 200
    assert comp.get_json()["saved_count"] == ext_json["count"]


def test_stop_and_start_live_webcam_feeds_and_video_autopause(isolated_app, tmp_path, monkeypatch):
    """Admin/Security can stop and resume live webcam pipelines to free GPU/CPU; process_once respects pause."""
    videos_dir = tmp_path / "videos_pause"
    uploads_dir = videos_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(isolated_app, "VIDEOS_DIR", str(videos_dir))
    monkeypatch.setattr(isolated_app, "VIDEO_UPLOADS_DIR", str(uploads_dir))
    monkeypatch.setattr(isolated_app, "CLOUD_DASHBOARD_ONLY", False)

    sample_video = tmp_path / "pause_test.avi"
    _make_sample_video(sample_video, num_frames=4)

    client = isolated_app.app.test_client()
    _setup_and_login(client)
    csrf_tok = _extract_csrf_token(client.get("/recognition").data)

    sm = isolated_app.stream_manager
    sm.start()
    try:
        assert sm.is_live_feeds_paused() is False
        assert "cam_0" in sm.pipelines

        # Stop webcam feed -> halts live pipeline/reader and exposes PAUSED status
        r_stop = client.post("/api/cameras/stop-live", headers={"X-CSRFToken": csrf_tok}, json={})
        assert r_stop.status_code == 200
        stop_data = r_stop.get_json()
        assert stop_data["ok"] is True
        assert stop_data["live_feeds_paused"] is True
        assert "cam_0" in stop_data["stopped_ids"]
        assert "cam_0" not in sm.pipelines
        assert any(c.get("id") == "cam_0" and c.get("status") == "PAUSED" for c in stop_data["cameras"])

        # process_once while already paused keeps webcam paused afterward
        with open(sample_video, "rb") as vf:
            r_proc = client.post(
                "/api/videos/import",
                headers={"X-CSRFToken": csrf_tok},
                data={"video_file": (vf, "pause_test.avi"), "mode": "process_once", "auto_delete": "1"},
                content_type="multipart/form-data",
            )
        assert r_proc.status_code == 200
        assert sm.is_live_feeds_paused() is True

        # Start webcam feed -> resumes live pipeline cleanly
        r_start = client.post("/api/cameras/start-live", headers={"X-CSRFToken": csrf_tok}, json={})
        assert r_start.status_code == 200
        start_data = r_start.get_json()
        assert start_data["ok"] is True
        assert start_data["live_feeds_paused"] is False
        assert "cam_0" in start_data["started_ids"]
        assert "cam_0" in sm.pipelines

        # Replay video with pause_webcam=0 then stop video -> cam_0 stays in _camera_order & active pipelines
        with open(sample_video, "rb") as vf:
            r_rep = client.post(
                "/api/videos/import",
                headers={"X-CSRFToken": csrf_tok},
                data={"video_file": (vf, "replay_keep_cam.avi"), "mode": "replay", "pause_webcam": "0", "auto_delete": "1"},
                content_type="multipart/form-data",
            )
        assert r_rep.status_code == 200
        assert "cam_video" in sm.pipelines
        r_stop_vid = client.post("/api/videos/stop", headers={"X-CSRFToken": csrf_tok})
        assert r_stop_vid.status_code == 200
        assert "cam_0" in sm._camera_order
        assert "cam_0" in sm.pipelines

        # Viewer RBAC check
        client.post(
            "/system-health/users/create",
            data={"csrf_token": csrf_tok, "username": "viewer_cam", "password": "ViewerPassword1", "role": "Viewer"},
        )
        with isolated_app.db.get_connection() as conn:
            conn.execute("UPDATE app_users SET must_change_password = 0 WHERE username = 'viewer_cam'")
        client.get("/logout")
        ltok = _extract_csrf_token(client.get("/login").data)
        client.post("/login", data={"csrf_token": ltok, "username": "viewer_cam", "password": "ViewerPassword1"})
        vtok = _extract_csrf_token(client.get("/recognition").data)
        assert client.post("/api/cameras/stop-live", headers={"X-CSRFToken": vtok}, json={}).status_code == 403
        assert client.post("/api/cameras/start-live", headers={"X-CSRFToken": vtok}, json={}).status_code == 403
    finally:
        sm.shutdown()


def test_processing_a_video_reports_percent_done(isolated_app, tmp_path, monkeypatch):
    monkeypatch.setattr(isolated_app, "CLOUD_DASHBOARD_ONLY", False)
    clip = tmp_path / "clip.avi"
    _make_sample_video(clip)
    seen = []

    class FakeTracker:
        def __init__(self, **_):
            self.tracks = {}

        def process_frame(self, frame, **_):
            seen.append(dict(isolated_app.VIDEO_PROGRESS))
            return frame, []

    monkeypatch.setattr("occupancy_tracker.OccupancyTracker", FakeTracker)
    monkeypatch.setattr(isolated_app.stream_manager, "pause_live_cameras", lambda: [])

    isolated_app._process_video_once_and_cleanup(str(clip), "clip.avi", delete_after=False)

    percents = [p["percent"] for p in seen]
    assert seen[0]["active"] and percents == sorted(percents)
    assert percents[0] < percents[-1] <= 99
    assert isolated_app.VIDEO_PROGRESS["active"] is False

    client = isolated_app.app.test_client()
    _setup_and_login(client)
    body = client.get("/api/videos/progress").get_json()
    assert body["ok"] and body["active"] is False
