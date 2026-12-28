"""Live track profiles: click a person in the video to see, edit or enroll them."""

import os
from datetime import datetime

import cv2
from flask import Response, abort, jsonify, request, session, url_for

from blueprints import bind_routes
from database.db_manager import DuplicatePersonError
from utils.snapshot_clusters import extra_photo_paths, owner_face, same_person


def employee_details(m, employee_id):
    """Directory and attendance facts shown beside a recognised person."""
    emp = m.db.get_employee(employee_id)
    if not emp:
        return None
    today = datetime.now().strftime("%Y-%m-%d")
    records = m.db.get_attendance_records(date_str=today, employee_id=employee_id, late_threshold=m.LATE_THRESHOLD)
    record = next((r for r in records if str(r.get("employee_id")) == str(employee_id)), None)
    with m.db.get_connection() as conn:
        days = conn.execute(
            "SELECT COUNT(DISTINCT date) FROM attendance WHERE employee_id = ?", (employee_id,)
        ).fetchone()[0]
    photos = m._list_employee_face_files(employee_id)
    return {
        "employee_id": emp["employee_id"],
        "name": emp.get("name") or "",
        "department": emp.get("department") or "",
        "position": emp.get("position") or "",
        "photo_url": url_for("employee_face_photo", employee_id=emp["employee_id"]) if photos else "",
        "photo_count": len(photos),
        "check_in": record.get("time", "") if record else "",
        "days_present": int(days or 0),
        "consent_date": str(emp.get("consent_recorded_at") or "")[:10],
    }


def _find_track(m, camera_id, track_id=None, point=None):
    """Return (pipeline, track) by id, or the smallest visible box containing a relative (x, y) point."""
    pipeline = getattr(m.stream_manager, "pipelines", {}).get(camera_id)
    if pipeline is None:
        return None, None
    tracker = pipeline.tracker
    with tracker._state_lock:
        tracks = [t for t in tracker.tracks.values() if t.bbox is not None]
    if track_id is not None:
        return pipeline, next((t for t in tracks if t.track_id == track_id), None)

    x, y = point[0] * tracker.frame_width, point[1] * tracker.frame_height
    newest = max((t.last_seen for t in tracks), default=0.0)
    hits = [
        t for t in tracks
        if newest - t.last_seen <= 1.5 and t.bbox[0] <= x <= t.bbox[2] and t.bbox[1] <= y <= t.bbox[3]
    ]
    return pipeline, min(hits, key=lambda t: (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]), default=None)


def _track_profile(m, pipeline, track):
    known = track.person_type == "KNOWN" and track.person_id not in ("", "UNKNOWN")
    return {
        "camera_id": pipeline.camera_id,
        "camera_name": pipeline.camera_name,
        "track_id": track.track_id,
        "person_type": track.person_type,
        "person_name": track.person_name,
        "confidence": m._to_confidence_pct(track.confidence, track.person_type, backend=track.recognition_backend),
        "first_seen": datetime.fromtimestamp(track.first_seen).strftime("%H:%M:%S"),
        "seconds_visible": max(0, int(track.last_seen - track.first_seen)),
        "live_photo_url": url_for("track_photo", camera_id=pipeline.camera_id, track_id=track.track_id, clicked=1),
        "employee": employee_details(m, track.person_id) if known else None,
    }


def _api_track_at(camera_id):
    import app as m

    try:
        point = (float(request.args["x"]), float(request.args["y"]))
    except (KeyError, ValueError):
        return jsonify({"ok": False, "error": "x and y are required."}), 400
    pipeline, track = _find_track(m, camera_id, point=point)
    if track is None:
        return jsonify({"ok": False, "error": "No person at that point."}), 404
    crop = _current_crop(pipeline, track)
    track.clicked_crop = None if crop is None else crop.copy()
    profile = _track_profile(m, pipeline, track)
    can_enroll = session.get("role") in (m.ROLE_ADMIN, m.ROLE_SECURITY)
    employees = []
    if can_enroll and profile["employee"] is None:
        employees = [
            {
                "employee_id": e["employee_id"],
                "name": e["name"],
                "department": e.get("department") or "",
            }
            for e in m.db.get_all_employees()
        ]
    return jsonify({"ok": True, "profile": profile, "employees": employees})


def _current_crop(pipeline, track):
    frame = pipeline.frame_store.get_raw_frame()
    return None if frame is None else pipeline.tracker.person_crop(frame, track.bbox)


def _track_photo(camera_id, track_id):
    import app as m

    pipeline, track = _find_track(m, camera_id, track_id=track_id)
    crop = None
    if track is not None:
        crop = track.clicked_crop if request.args.get("clicked") else None
        if crop is None:
            crop = _current_crop(pipeline, track)
    if crop is None:
        abort(404)
    ok, buf = cv2.imencode(".jpg", crop)
    if not ok:
        abort(404)
    return Response(buf.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


def _face_candidates(m, pipeline, track):
    """Face crops of the person who was clicked: that moment first, then other photos that match it."""
    recognizer = m._get_shared_face_recognizer()
    reference = owner_face(recognizer, track.clicked_crop)
    if reference is None:
        return []
    paths = [track.snapshot_file, *extra_photo_paths(track.snapshot_file)] if track.snapshot_file else []
    others = [cv2.imread(p) for p in paths if os.path.isfile(p)] + [_current_crop(pipeline, track)]
    faces = [owner_face(recognizer, image) for image in others]
    return [reference] + [f for f in faces if f is not None and same_person(recognizer, reference, f)]


def _api_track_assign(camera_id, track_id):
    import app as m

    pipeline, track = _find_track(m, camera_id, track_id=track_id)
    if track is None:
        return jsonify({"ok": False, "error": "That person has left the frame. Click them again."}), 404
    if track.spoof_rejected:
        return jsonify({"ok": False, "error": "This track failed the liveness check and cannot be enrolled."}), 400
    ok_store, store_err = m._check_persistent_biometric_storage()
    if not ok_store:
        return jsonify({"ok": False, "error": store_err}), 400

    # Check for a usable face before creating anyone, so a failure leaves no orphan employee behind.
    images = _face_candidates(m, pipeline, track)
    if not images:
        return jsonify({"ok": False, "error": "No clear face in that click. Click them again while they face the camera."}), 400
    try:
        emp, _, _, _ = m._assign_snapshot_to_employee(
            abs_snap=None, form_data=request.get_json(silent=True) or {}, file_tag="live"
        )
    except (DuplicatePersonError, ValueError, LookupError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    emp_id = emp["employee_id"]
    dest_dir = os.path.join(m.get_face_database_dir(), emp_id)
    os.makedirs(dest_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for number, img in enumerate(images):
        cv2.imwrite(os.path.join(dest_dir, f"live_{stamp}_{number}.jpg"), img)
    m.db.record_employee_consent(emp_id)
    retrain_ok, retrain_msg = m._safe_retrain_face_model()

    # The visitor alert is only theirs if its photo shows the same face.
    recognizer = m._get_shared_face_recognizer()
    saved_face = owner_face(recognizer, cv2.imread(track.snapshot_file)) if track.snapshot_file else None
    if saved_face is not None and same_person(recognizer, images[0], saved_face):
        name = os.path.basename(track.snapshot_file)
        for alert in m.db.get_security_alerts(status="ACTIVE", limit=500):
            if os.path.basename(str(alert.get("snapshot_path") or "")) == name:
                m.db.mark_alert_and_snapshot_assigned(
                    alert_id=alert["id"],
                    snapshot_path=alert.get("snapshot_path"),
                    acknowledged_by=session.get("username", "Security Admin"),
                    assignment_note=f"Assigned from live view to {emp['name']} ({emp_id})",
                )

    # Let recognition look at this track again straight away with the new photos.
    track.face_attempts = 0
    track.face_checked = False
    track.face_votes.clear()

    m._audit("LIVE_TRACK_ASSIGNED", target=emp_id, details=f"camera={camera_id}, track={track_id}, photos={len(images)}")
    message = f"Saved {len(images)} photo(s) for {emp['name']} ({emp_id})."
    if not retrain_ok:
        message += f" {retrain_msg}"
    return jsonify({"ok": True, "message": message, "employee": employee_details(m, emp_id)})


def register_tracks_routes(app, login_required, role_required, role_admin, role_security):
    routes = [
        ("/api/cameras/<camera_id>/track-at", "api_track_at", _api_track_at, {}),
        ("/api/cameras/<camera_id>/tracks/<int:track_id>/photo.jpg", "track_photo", _track_photo, {}),
        ("/api/cameras/<camera_id>/tracks/<int:track_id>/assign", "api_track_assign", _api_track_assign,
         {"roles": (role_admin, role_security), "methods": ("POST",)}),
    ]
    bind_routes(app, routes, login_required=login_required, role_required=role_required)
