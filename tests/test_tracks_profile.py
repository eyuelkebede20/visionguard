"""Extra visitor photos, and the click-a-person profile endpoints."""

import os
import shutil
from types import SimpleNamespace

import numpy as np

from occupancy_tracker import MAX_EXTRA_PHOTOS, OccupancyTracker, TrackState
from tests.test_web_security_and_rbac import _extract_csrf_token, _setup_and_login
from utils.snapshot_clusters import cluster_active_identity_alerts, extra_photo_paths, owner_face

FACE = os.path.join(os.path.dirname(__file__), "fixtures", "face_samples", "Emp001", "face1.jpg")


def test_extra_photos_are_capped_and_grouped_under_one_alert(tmp_path):
    primary = str(tmp_path / "pending_track_5.jpg")
    shutil.copy2(FACE, primary)

    tracker = OccupancyTracker.__new__(OccupancyTracker)
    tracker.recognition_voter = SimpleNamespace(staged_recognizer=None)
    tracker.enable_face_recognition = True
    tracker.detection_target_mode = "face_and_body"
    tracker._box_has_detectable_face = lambda frame, bbox: True
    track = TrackState(5, (50, 50), timestamp=0.0)
    track.bbox = (10, 10, 90, 90)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    # Two photos are taken before the alert exists, the rest afterwards, at most one per interval.
    tracker._collect_extra_photo(frame, track, 0.0)
    tracker._collect_extra_photo(frame, track, 0.2)
    tracker._collect_extra_photo(frame, track, 1.5)
    assert len(track.pending_crops) == 2 and not extra_photo_paths(primary)
    track.snapshot_file = primary
    for step in range(2, 20):
        tracker._collect_extra_photo(frame, track, step * 2.0)
    assert len(extra_photo_paths(primary)) == MAX_EXTRA_PHOTOS

    alert = {"id": 1, "status": "ACTIVE", "alert_type": "UNKNOWN_PERSON", "snapshot_path": primary}
    clusters, _ = cluster_active_identity_alerts(
        [alert], [], resolve_path_fn=lambda p: p, build_url_fn=lambda p: f"/s/{os.path.basename(p)}"
    )
    assert clusters[0]["count"] == 1 + MAX_EXTRA_PHOTOS
    assert clusters[0]["alert_ids"] == [1]


def test_click_a_box_then_enroll_that_person(isolated_app, monkeypatch):
    client = isolated_app.app.test_client()
    _setup_and_login(client)
    csrf = _extract_csrf_token(client.get("/security-alerts").data)

    import cv2

    frame = cv2.resize(cv2.imread(FACE), (200, 200))
    track = TrackState(7, (100, 100))
    track.bbox = (0, 0, 200, 200)
    tracker = SimpleNamespace(
        tracks={7: track},
        frame_width=400,
        frame_height=200,
        _state_lock=__import__("threading").RLock(),
        person_crop=OccupancyTracker.person_crop,
    )
    pipeline = SimpleNamespace(
        camera_id="cam_0",
        camera_name="Door",
        tracker=tracker,
        frame_store=SimpleNamespace(get_raw_frame=lambda: frame),
    )
    monkeypatch.setattr(isolated_app.stream_manager, "pipelines", {"cam_0": pipeline}, raising=False)

    assert client.get("/api/cameras/cam_0/track-at?x=0.9&y=0.5").status_code == 404  # outside the box
    hit = client.get("/api/cameras/cam_0/track-at?x=0.2&y=0.5").get_json()
    assert hit["profile"]["track_id"] == 7 and hit["profile"]["employee"] is None

    resp = client.post(
        "/api/cameras/cam_0/tracks/7/assign",
        headers={"X-CSRFToken": csrf},
        json={"assign_mode": "new", "name": "Clicked Person", "department": "QA"},
    )
    body = resp.get_json()
    assert resp.status_code == 200, body
    assert body["employee"]["department"] == "QA"
    assert body["employee"]["photo_count"] >= 1


def test_only_the_persons_own_clear_face_is_accepted():
    image = np.zeros((300, 200, 3), dtype=np.uint8)

    def accepted(left, right_eye, left_eye, nose):
        row = [left, 30, 40, 50, right_eye, 45, left_eye, 45, nose, 55, 0, 0, 0, 0, 0.9]
        rec = SimpleNamespace(_yunet=object(), detect_largest_face=lambda img: (row, img))
        return owner_face(rec, image) is not None

    assert accepted(80, 90, 110, 100)  # facing the camera, top centre
    assert not accepted(165, 175, 195, 185)  # at the edge: someone behind
    assert not accepted(80, 110, 112, 118)  # profile or back of head
