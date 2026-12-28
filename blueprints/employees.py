"""Employee management, face enrollment, auto-capture, and re-embedding routes."""

import base64
import os
import secrets
import shutil
from datetime import datetime

import cv2
import numpy as np
from flask import abort, flash, jsonify, redirect, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from blueprints import bind_routes
from database.db_manager import DuplicatePersonError
from models.recognition.anti_spoofing import check_face_liveness

# Route registration below preserves legacy endpoint names.


def _check_duplicate_embedding_bytes(m, raw_bytes_list, exclude_employee_id=None, threshold=0.62):
    """Check candidate image bytes against existing gallery embeddings to prevent duplicate identities."""
    try:
        rec = m._get_shared_face_recognizer()
    except Exception as exc:
        m.app.logger.debug("Shared recognizer unavailable for duplicate embedding check: %s", exc)
        return None
    if rec is None or getattr(rec, "active_backend", "lbph") not in ("sface", "arcface_onnx"):
        return None
    if not hasattr(m.db, "find_similar_employee_embedding"):
        return None
    for raw_bytes in raw_bytes_list or []:
        if not raw_bytes:
            continue
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or getattr(img, "size", 0) == 0:
            continue
        vec = rec.extract_embedding(img, allow_unaligned=True)
        if vec is None:
            continue
        matches = m.db.find_similar_employee_embedding(
            vec,
            model_name=rec.active_backend,
            threshold=threshold,
            exclude_employee_id=exclude_employee_id,
        )
        if matches:
            return matches[0]
    return None


def _employees_view():
    import app as m

    search_query = request.args.get("search", "").strip()
    raw_employees = m.db.get_all_employees()
    enriched = []
    for emp in raw_employees:
        face_files = m._list_employee_face_files(emp["employee_id"])
        cap_dir = os.path.join(m.CAPTURED_PHOTOS_DIR, str(emp["employee_id"]))
        cap_files = (
            [f for f in os.listdir(cap_dir) if os.path.splitext(f)[1].lower() in m.ALLOWED_IMAGE_EXTENSIONS]
            if os.path.isdir(cap_dir)
            else []
        )
        item = dict(emp)
        item["face_count"] = len(face_files)
        item["captured_count"] = len(cap_files)
        item["photo_url"] = (
            url_for("employee_face_photo", employee_id=emp["employee_id"])
            if face_files
            else None
        )
        enriched.append(item)

    return render_template(
        "employees.html",
        employees=enriched,
        departments=m._get_departments(enriched),
        next_employee_id=m.db.generate_next_employee_id(),
        search_query=search_query,
        cameras=m.stream_manager.get_camera_list(),
        active_video=getattr(m.stream_manager, "active_video_info", None),
    )


def _add_employee():
    import app as m

    employee_id = request.form.get("employee_id", "").strip() or None
    name = request.form.get("name", "").strip()
    department = request.form.get("department", "").strip()
    position = request.form.get("position", "").strip()
    face_files = [f for f in request.files.getlist("face_images") if f and f.filename]
    allow_dup_face = request.form.get("allow_duplicate_face") in ("1", "true", "on", "yes")

    if face_files:
        ok_store, store_err = m._check_persistent_biometric_storage()
        if not ok_store:
            flash(store_err, "danger")
            return redirect(url_for("employees"))

    buffered_files = []
    for storage in face_files:
        raw = storage.read()
        buffered_files.append((storage.filename, raw))
        storage.stream.seek(0)

    if buffered_files and not allow_dup_face:
        dup_match = _check_duplicate_embedding_bytes(
            m, [raw for _, raw in buffered_files], exclude_employee_id=employee_id
        )
        if dup_match:
            msg = (
                f"Biometric duplicate detected: uploaded face strongly matches existing employee "
                f"{dup_match['name']} ({dup_match['employee_id']}, similarity={dup_match['similarity']:.2f})."
            )
            m._audit("EMPLOYEE_CREATE_BIOMETRIC_DUPLICATE", target=name, details=msg, status="DENIED")
            flash(msg, "warning")
            return redirect(url_for("employees"))

    try:
        created = m.db.register_employee(
            name=name,
            department=department,
            position=position,
            employee_id=employee_id,
        )
        saved_count, rejected = m._save_uploaded_faces(created["employee_id"], face_files)
        if rejected:
            flash("Some uploaded photos failed quality checks: " + "; ".join(rejected), "warning")

        if saved_count > 0:
            if hasattr(m.db, "record_employee_consent"):
                m.db.record_employee_consent(created["employee_id"])
            ok, msg = m._safe_retrain_face_model()
            if ok:
                flash(
                    f"Added {created['name']} ({created['employee_id']}) with {saved_count} quality-verified face image(s) and retrained model.",
                    "success",
                )
            else:
                flash(
                    f"Added {created['name']} ({created['employee_id']}) with {saved_count} image(s), training note: {msg}",
                    "warning",
                )
        else:
            flash(f"Employee {created['name']} ({created['employee_id']}) registered successfully.", "success")

        m._audit(
            "EMPLOYEE_CREATED",
            target=created["employee_id"],
            details=f"name={created['name']}, faces_saved={saved_count}, rejected={len(rejected)}",
        )
    except DuplicatePersonError as exc:
        m._audit("EMPLOYEE_CREATE_DUPLICATE", target=name, details=str(exc), status="FAILED")
        flash(str(exc), "warning")
    except ValueError as exc:
        m._audit("EMPLOYEE_CREATE_ERROR", target=name, details=str(exc), status="FAILED")
        flash(str(exc), "danger")

    return redirect(url_for("employees"))


def _edit_employee(employee_id):
    import app as m

    name = request.form.get("name", "").strip()
    department = request.form.get("department", "").strip()
    position = request.form.get("position", "").strip()

    wants_json = request.headers.get("X-Requested-With") == "XMLHttpRequest"
    try:
        updated = m.db.update_employee(
            employee_id=employee_id,
            name=name,
            department=department,
            position=position,
        )
        m._audit(
            "EMPLOYEE_UPDATED",
            target=updated["employee_id"],
            details=f"name={updated['name']}, dept={updated['department']}",
        )
        # Reload the gallery and relabel anyone currently on screen.
        m.stream_manager.reload_face_model()
        for pipeline in getattr(m.stream_manager, "pipelines", {}).values():
            for track in list(pipeline.tracker.tracks.values()):
                if track.person_id == updated["employee_id"]:
                    track.person_name = updated["name"]
        if wants_json:
            return jsonify({"ok": True, "message": f"Updated profile for {updated['name']}."})
        flash(f"Updated profile for {updated['name']} ({updated['employee_id']}).", "success")
    except ValueError as exc:
        m._audit("EMPLOYEE_UPDATE_ERROR", target=employee_id, details=str(exc), status="FAILED")
        if wants_json:
            return jsonify({"ok": False, "error": str(exc)}), 400
        flash(str(exc), "danger")

    return redirect(url_for("employees"))


def _delete_employee(employee_id):
    import app as m

    clean_id = (employee_id or "").strip()
    if not clean_id:
        flash("Employee ID is required.", "danger")
        return redirect(url_for("employees"))

    removed = m.db.soft_delete_employee(clean_id)
    if not removed:
        flash(f"Employee '{clean_id}' not found.", "warning")
        return redirect(url_for("employees"))

    canonical_id = removed["employee_id"]
    emp_name = removed["name"]

    face_root = os.path.abspath(m.get_face_database_dir())
    emp_folder = os.path.abspath(os.path.join(face_root, canonical_id))
    if emp_folder.startswith(face_root + os.sep) and os.path.isdir(emp_folder):
        shutil.rmtree(emp_folder, ignore_errors=True)

    m._retrain_after_erasure()
    m._audit("EMPLOYEE_SOFT_DELETED", target=canonical_id, details=f"Deactivated {emp_name} (history preserved)")
    flash(f"Deactivated employee {emp_name} ({canonical_id}); attendance & occupancy history preserved.", "info")
    return redirect(url_for("employees"))


def _purge_employee(employee_id):
    import app as m

    clean_id = (employee_id or "").strip()
    removed = m.db.purge_employee(clean_id)
    if not removed:
        flash(f"Employee '{clean_id}' not found.", "warning")
        return redirect(url_for("employees"))

    face_root = os.path.abspath(m.get_face_database_dir())
    emp_folder = os.path.abspath(os.path.join(face_root, removed["employee_id"]))
    if emp_folder.startswith(face_root + os.sep) and os.path.isdir(emp_folder):
        shutil.rmtree(emp_folder, ignore_errors=True)

    # D19: Run synchronous retrain on purge so no deleted biometric template remains live.
    m._retrain_after_erasure()
    m._audit("EMPLOYEE_PURGED", target=removed["employee_id"], details=f"Permanently erased {removed['name']}")
    flash(f"Permanently erased {removed['name']} ({removed['employee_id']}) and associated records.", "warning")
    return redirect(url_for("employees"))


def _retrain_face_model_route():
    import app as m

    ok, msg = m._safe_retrain_face_model()
    m._audit("LBPH_RETRAINED", target="face_trainer.yml", details=str(msg), status="SUCCESS" if ok else "FAILED")
    if ok:
        if isinstance(msg, dict) and "embeddings" in msg:
            count = int(msg.get("employees", 0))
            flash(
                f"Face recognition updated ({msg.get('backend', 'sface')} on {msg.get('provider', 'CPU')}: "
                f"{count} employee(s), {msg['embeddings']} embedding(s)).",
                "success",
            )
        else:
            count = len(msg) if isinstance(msg, dict) else 0
            flash(f"Face recognition model retrained successfully ({count} enrolled employee(s)).", "success")
    else:
        flash(f"Model retraining skipped: {msg}", "warning")
    return redirect(url_for("employees"))


def _api_auto_capture_frame():
    import app as m

    raw_sid = request.form.get("capture_session_id") or (request.get_json(silent=True) or {}).get("capture_session_id")
    session_id, session_dir = m._get_capture_session_dir(raw_sid)
    target_count = int(request.form.get("target_count") or (request.get_json(silent=True) or {}).get("target_count") or 10)
    target_count = max(3, min(25, target_count))
    source_mode = (request.form.get("source") or (request.get_json(silent=True) or {}).get("source") or "server").strip().lower()
    cam_index = request.form.get("camera_index")

    raw_bytes = None
    frame_bgr = None
    file_storage = request.files.get("frame")
    if file_storage and file_storage.filename:
        raw_bytes = file_storage.read()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    elif source_mode in ("server", "video"):
        if source_mode == "video":
            cam_ref = "cam_video"
        elif cam_index is not None and str(cam_index).strip():
            cam_ref = int(cam_index) if str(cam_index).lstrip("-").isdigit() else str(cam_index).strip()
        else:
            cam_ref = None
        frame_bgr = m.stream_manager.get_latest_raw_frame(camera_index=cam_ref)
        if frame_bgr is not None:
            ok_enc, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok_enc:
                raw_bytes = buf.tobytes()

    if raw_bytes is None or frame_bgr is None:
        return jsonify({"ok": False, "accepted": False, "capture_session_id": session_id, "reason": "No camera frame available."}), 400

    existing_files = sorted(
        f for f in os.listdir(session_dir) if os.path.splitext(f)[1].lower() in m.ALLOWED_IMAGE_EXTENSIONS
    )
    if len(existing_files) >= target_count:
        return jsonify({
            "ok": True,
            "accepted": False,
            "completed": True,
            "capture_session_id": session_id,
            "count": len(existing_files),
            "target": target_count,
            "reason": "Target sample count reached. Ready to name and save.",
        })

    q_ok, q_info = m.evaluate_face_image_quality(raw_bytes)
    if not q_ok:
        return jsonify({
            "ok": True,
            "accepted": False,
            "completed": False,
            "capture_session_id": session_id,
            "count": len(existing_files),
            "target": target_count,
            "reason": q_info.get("reason", "Face quality check did not pass."),
        })

    is_live, liveness_score, liveness_reason = check_face_liveness(frame_bgr)
    if not is_live:
        m._audit("AUTO_CAPTURE_SPOOF_REJECTED", target=session_id, details=liveness_reason, status="DENIED")
        return jsonify({
            "ok": True,
            "accepted": False,
            "spoof_rejected": True,
            "completed": False,
            "capture_session_id": session_id,
            "count": len(existing_files),
            "target": target_count,
            "liveness_score": liveness_score,
            "reason": f"Spoof-resistance check failed: {liveness_reason}",
        })

    fx, fy, fw, fh = q_info["face_box"]
    pad = max(16, int(max(fw, fh) * 0.25))
    h, w = frame_bgr.shape[:2]
    crop = frame_bgr[max(0, fy - pad) : min(h, fy + fh + pad), max(0, fx - pad) : min(w, fx + fw + pad)]
    if crop.size == 0:
        crop = frame_bgr

    save_bytes = raw_bytes
    ok_save, save_buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if ok_save:
        save_bytes = save_buf.tobytes()

    next_idx = len(existing_files) + 1
    fname = f"auto_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}_{next_idx:02d}.jpg"
    with open(os.path.join(session_dir, fname), "wb") as out_f:
        out_f.write(save_bytes)

    thumb = cv2.resize(crop, (96, 96))
    ok_th, th_buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    preview_url = "data:image/jpeg;base64," + base64.b64encode(th_buf.tobytes()).decode("ascii") if ok_th else ""

    new_count = next_idx
    return jsonify({
        "ok": True,
        "accepted": True,
        "completed": new_count >= target_count,
        "capture_session_id": session_id,
        "count": new_count,
        "target": target_count,
        "reason": f"Captured sample {new_count}/{target_count}",
        "preview_data_url": preview_url,
        "quality": {
            "sharpness": q_info.get("sharpness"),
            "brightness": q_info.get("brightness"),
        },
    })


def _api_extract_faces_from_video():
    import app as m

    raw_sid = request.form.get("capture_session_id")
    session_id, session_dir = m._get_capture_session_dir(raw_sid)
    target_count = int(request.form.get("target_count") or 10)
    target_count = max(3, min(25, target_count))

    uploaded = request.files.get("video_file")
    if not uploaded or not uploaded.filename:
        return jsonify({"ok": False, "error": "Please select a video file to extract faces from."}), 400

    raw_name = secure_filename(uploaded.filename)
    ext = os.path.splitext(raw_name)[1].lower()
    if ext not in m.ALLOWED_VIDEO_EXTENSIONS:
        return jsonify({"ok": False, "error": f"Unsupported video format '{ext or 'unknown'}'."}), 400

    os.makedirs(m.VIDEO_UPLOADS_DIR, exist_ok=True)
    tmp_video = os.path.abspath(
        os.path.join(m.VIDEO_UPLOADS_DIR, f"tmp_extract_{secrets.token_hex(6)}{ext}")
    )
    uploaded.save(tmp_video)

    try:
        res = m._extract_diverse_faces_from_video(tmp_video, session_dir, target_count=target_count)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Unable to extract faces: {exc}"}), 400
    finally:
        if os.path.isfile(tmp_video):
            try:
                os.remove(tmp_video)
            except OSError as exc:
                m.app.logger.debug("Failed to delete temp extract video %s: %s", tmp_video, exc)

    if res["captured_count"] == 0:
        return jsonify({
            "ok": False,
            "capture_session_id": session_id,
            "deleted_video": True,
            "error": "No clear front-facing faces passed biometric quality checks in that clip.",
        }), 400

    m._audit(
        "VIDEO_FACES_EXTRACTED",
        target=raw_name,
        details=f"samples={res['captured_count']}, sampled={res['frames_sampled']}, video_deleted=True",
    )
    return jsonify({
        "ok": True,
        "capture_session_id": session_id,
        "count": res["total_count"],
        "captured_now": res["captured_count"],
        "target": target_count,
        "previews": res["previews"],
        "frames_sampled": res["frames_sampled"],
        "deleted_video": True,
    })


def _api_complete_auto_capture():
    import app as m

    ok_store, store_err = m._check_persistent_biometric_storage()
    if not ok_store:
        return jsonify({"ok": False, "error": store_err}), 400

    data = request.get_json(silent=True) or request.form
    raw_sid = (data.get("capture_session_id") or "").strip()
    if not raw_sid:
        return jsonify({"ok": False, "error": "Missing capture_session_id."}), 400

    session_id, session_dir = m._get_capture_session_dir(raw_sid)
    captured_files = sorted(
        f for f in os.listdir(session_dir) if os.path.splitext(f)[1].lower() in m.ALLOWED_IMAGE_EXTENSIONS
    )
    if not captured_files:
        return jsonify({"ok": False, "error": "No captured face images found in this session."}), 400

    existing_emp_id = (data.get("existing_employee_id") or "").strip()
    name = (data.get("name") or "").strip()
    department = (data.get("department") or "").strip()
    position = (data.get("position") or "").strip()
    requested_emp_id = (data.get("employee_id") or "").strip() or None
    allow_dup_face = str(data.get("allow_duplicate_face", "")).lower() in ("1", "true", "on", "yes")

    if not existing_emp_id and not allow_dup_face:
        sample_bytes = []
        for fn in captured_files[:3]:
            try:
                with open(os.path.join(session_dir, fn), "rb") as sf:
                    sample_bytes.append(sf.read())
            except OSError:
                continue
        dup_match = _check_duplicate_embedding_bytes(m, sample_bytes, exclude_employee_id=requested_emp_id)
        if dup_match:
            return jsonify({
                "ok": False,
                "error": (
                    f"Biometric duplicate detected: captured face matches existing employee "
                    f"{dup_match['name']} ({dup_match['employee_id']}, similarity={dup_match['similarity']:.2f})."
                ),
            }), 409

    try:
        if existing_emp_id:
            emp = m.db.get_employee(existing_emp_id)
            if not emp:
                return jsonify({"ok": False, "error": f"Employee '{existing_emp_id}' not found."}), 404
            target_id = emp["employee_id"]
            target_name = emp["name"]
            action_name = "AUTO_FACE_CAPTURE_APPENDED"
        else:
            created = m.db.register_employee(
                name=name,
                department=department,
                position=position,
                employee_id=requested_emp_id,
            )
            target_id = created["employee_id"]
            target_name = created["name"]
            action_name = "AUTO_FACE_CAPTURE_ENROLLED"
    except DuplicatePersonError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 409
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    dest_folder = os.path.join(m.get_face_database_dir(), target_id)
    os.makedirs(dest_folder, exist_ok=True)
    saved = 0
    for fn in captured_files:
        src = os.path.join(session_dir, fn)
        dst = os.path.join(dest_folder, fn)
        shutil.move(src, dst)
        saved += 1
    shutil.rmtree(session_dir, ignore_errors=True)

    if hasattr(m.db, "record_employee_consent"):
        m.db.record_employee_consent(target_id)

    retrain_ok, retrain_msg = m._safe_retrain_face_model()
    m._audit(
        action_name,
        target=target_id,
        details=f"name={target_name}, samples={saved}, retrained={retrain_ok}",
    )
    flash(
        f"Enrolled {target_name} ({target_id}) with {saved} auto-captured face image(s)"
        + (" and updated recognition model." if retrain_ok else f" (training note: {retrain_msg})."),
        "success" if retrain_ok else "warning",
    )
    return jsonify({
        "ok": True,
        "employee_id": target_id,
        "name": target_name,
        "saved_count": saved,
        "retrain_ok": retrain_ok,
        "redirect": url_for("employees"),
    })


def _upload_face_images(employee_id=None):
    import app as m

    ok_store, store_err = m._check_persistent_biometric_storage()
    if not ok_store:
        flash(store_err, "danger")
        return redirect(url_for("employees"))

    target_id = (employee_id or request.form.get("employee_id", "")).strip()
    if not target_id or not m.db.employee_exists(target_id):
        flash("Please select a valid registered employee.", "danger")
        return redirect(url_for("employees"))

    face_files = request.files.getlist("face_images")
    saved_count, rejected = m._save_uploaded_faces(target_id, face_files)
    if rejected:
        flash("Rejected low-quality face image(s): " + "; ".join(rejected), "warning")
    if saved_count == 0:
        m._audit("FACE_UPLOAD_REJECTED", target=target_id, details="; ".join(rejected), status="FAILED")
        flash("No valid high-quality face images were accepted.", "danger")
        return redirect(url_for("employees"))

    if hasattr(m.db, "record_employee_consent"):
        m.db.record_employee_consent(target_id)

    retrain = request.form.get("retrain_model") in ("1", "true", "on", "yes")
    if retrain:
        ok, msg = m._safe_retrain_face_model()
        if ok:
            flash(f"Uploaded {saved_count} quality-verified face image(s) for {target_id} and retrained recognizer.", "success")
        else:
            flash(f"Uploaded {saved_count} image(s) for {target_id}, training note: {msg}", "warning")
    else:
        flash(f"Uploaded {saved_count} quality-verified face image(s) for {target_id}.", "success")

    m._audit(
        "FACE_IMAGES_UPLOADED",
        target=target_id,
        details=f"saved={saved_count}, rejected={len(rejected)}, retrain={retrain}",
    )
    return redirect(url_for("employees"))


def _resolve_employee_photo_folder(m, employee_id):
    """Return (canonical_emp_id, abs_emp_folder) if safe, else (None, None)."""
    safe_id = secure_filename(str(employee_id or "").strip())
    if not safe_id:
        return None, None
    face_root = os.path.abspath(m.get_face_database_dir())
    emp_folder = os.path.abspath(os.path.join(face_root, safe_id))
    if not emp_folder.startswith(face_root + os.sep):
        return None, None
    return safe_id, emp_folder


def _employee_face_photo(employee_id):
    import app as m

    safe_id, emp_folder = _resolve_employee_photo_folder(m, employee_id)
    if not safe_id or not os.path.isdir(emp_folder):
        abort(404)
    files = m._list_employee_face_files(safe_id)
    if not files:
        abort(404)
    return send_from_directory(emp_folder, files[0])


def _employee_face_photo_file(employee_id, filename):
    import app as m

    safe_id, emp_folder = _resolve_employee_photo_folder(m, employee_id)
    if not safe_id or not os.path.isdir(emp_folder):
        abort(404)
    safe_name = secure_filename(str(filename or "").strip())
    if not safe_name or os.path.splitext(safe_name)[1].lower() not in m.ALLOWED_IMAGE_EXTENSIONS:
        abort(404)
    target = os.path.abspath(os.path.join(emp_folder, safe_name))
    if not target.startswith(emp_folder + os.sep) or not os.path.isfile(target):
        abort(404)
    return send_from_directory(emp_folder, safe_name)


def _api_employee_photos(employee_id):
    """List all enrolled reference photos used to train a specific employee."""
    import app as m

    clean_id = str(employee_id or "").strip()
    emp = m.db.get_employee(clean_id)
    if not emp:
        return jsonify({"ok": False, "error": "Employee not found."}), 404

    canonical_id = emp["employee_id"]
    files = m._list_employee_face_files(canonical_id)
    _, emp_folder = _resolve_employee_photo_folder(m, canonical_id)
    photos = []
    for fname in files:
        size_bytes = 0
        if emp_folder:
            fp = os.path.join(emp_folder, fname)
            try:
                size_bytes = os.path.getsize(fp)
            except OSError:
                size_bytes = 0
        photos.append({
            "filename": fname,
            "url": url_for("employee_face_photo_file", employee_id=canonical_id, filename=fname),
            "size_bytes": size_bytes,
        })

    return jsonify({
        "ok": True,
        "employee_id": canonical_id,
        "name": emp.get("name", ""),
        "department": emp.get("department") or "Unassigned",
        "position": emp.get("position") or "Staff",
        "face_count": len(photos),
        "photos": photos,
    })


def _api_delete_employee_photo(employee_id):
    """Remove a single reference training photo for an employee from face_database/."""
    import app as m

    clean_id = str(employee_id or "").strip()
    emp = m.db.get_employee(clean_id)
    if not emp:
        return jsonify({"ok": False, "error": "Employee not found."}), 404

    canonical_id = emp["employee_id"]
    payload = request.get_json(silent=True) or request.form
    raw_name = str(payload.get("filename") or "").strip()
    safe_name = secure_filename(raw_name)
    if not safe_name or safe_name != raw_name or os.path.splitext(safe_name)[1].lower() not in m.ALLOWED_IMAGE_EXTENSIONS:
        return jsonify({"ok": False, "error": "Invalid photo filename."}), 400

    _, emp_folder = _resolve_employee_photo_folder(m, canonical_id)
    if not emp_folder or not os.path.isdir(emp_folder):
        return jsonify({"ok": False, "error": "Photo directory not found."}), 404

    target = os.path.abspath(os.path.join(emp_folder, safe_name))
    if not target.startswith(emp_folder + os.sep) or not os.path.isfile(target):
        return jsonify({"ok": False, "error": "Reference photo not found."}), 404

    try:
        os.remove(target)
    except OSError as exc:
        return jsonify({"ok": False, "error": f"Unable to delete photo: {exc}"}), 500

    if hasattr(m.db, "clear_face_embeddings"):
        try:
            m.db.clear_face_embeddings(employee_id=canonical_id, source_file=safe_name)
        except Exception as exc:
            m.app.logger.debug("Failed clearing embedding for %s/%s: %s", canonical_id, safe_name, exc)

    remaining = m._list_employee_face_files(canonical_id)
    new_cover_url = (
        url_for("employee_face_photo_file", employee_id=canonical_id, filename=remaining[0])
        if remaining
        else None
    )
    m._audit(
        "EMPLOYEE_PHOTO_DELETED",
        target=canonical_id,
        details=f"filename={safe_name}, remaining={len(remaining)}",
    )
    return jsonify({
        "ok": True,
        "employee_id": canonical_id,
        "deleted": safe_name,
        "remaining_count": len(remaining),
        "new_cover_url": new_cover_url,
        "message": f"Removed {safe_name}. Click 'Retrain Model' to update live recognition.",
    })


def _api_re_embed_faces():
    """Rebuild face_embeddings table using the shared cached recognizer (Q9)."""
    import app as m

    rec = m._get_shared_face_recognizer()
    if rec.active_backend not in ("sface", "arcface_onnx"):
        return jsonify({
            "ok": False,
            "backend": rec.active_backend,
            "error": "Active recognition backend is 'lbph'. Configure recognition.backend to 'sface' or 'arcface_onnx' to build embeddings.",
        }), 400
    count = rec.rebuild_embeddings(face_db_dir=m.get_face_database_dir())
    m.stream_manager.reload_face_model()
    m._audit("FACE_EMBEDDINGS_REBUILT", target=rec.active_backend, details=f"embeddings={count}")
    return jsonify({"ok": True, "backend": rec.active_backend, "embeddings_saved": count})


def _renew_employee_consent(employee_id):
    """Record renewed biometric enrollment consent for an employee (SEC-5)."""
    import app as m

    clean_id = (employee_id or "").strip()
    if not clean_id or not m.db.employee_exists(clean_id):
        flash(f"Employee '{clean_id}' not found.", "warning")
        return redirect(url_for("system_health"))
    if hasattr(m.db, "record_employee_consent"):
        m.db.record_employee_consent(clean_id)
    m._audit("BIOMETRIC_CONSENT_RENEWED", target=clean_id, details="Biometric consent timestamp renewed")
    flash(f"Renewed biometric consent for employee {clean_id}.", "success")
    return redirect(request.referrer or url_for("system_health"))


def register_employees_routes(app, login_required, role_required, role_admin):
    admin = (role_admin,)
    routes = [
        ("/employees", "employees", _employees_view, {}),
        ("/employees/add", "add_employee", _add_employee, {"roles": admin, "methods": ("POST",)}),
        ("/employees/<employee_id>/edit", "edit_employee", _edit_employee, {"roles": admin, "methods": ("POST",)}),
        ("/employees/<employee_id>/delete", "delete_employee", _delete_employee, {"roles": admin, "methods": ("POST",)}),
        ("/employees/<employee_id>/purge", "purge_employee", _purge_employee, {"roles": admin, "methods": ("POST",)}),
        ("/employees/<employee_id>/renew-consent", "renew_employee_consent", _renew_employee_consent, {"roles": admin, "methods": ("POST",)}),
        ("/employees/retrain", "retrain_face_model_route", _retrain_face_model_route, {"roles": admin, "methods": ("POST",)}),
        ("/api/employees/auto-capture-frame", "api_auto_capture_frame", _api_auto_capture_frame, {"roles": admin, "methods": ("POST",)}),
        ("/api/employees/extract-faces-from-video", "api_extract_faces_from_video", _api_extract_faces_from_video, {"roles": admin, "methods": ("POST",)}),
        ("/api/employees/complete-auto-capture", "api_complete_auto_capture", _api_complete_auto_capture, {"roles": admin, "methods": ("POST",)}),
        ("/employees/upload-faces", "upload_face_images", _upload_face_images, {"roles": admin, "methods": ("POST",), "defaults": {"employee_id": None}}),
        ("/employees/<employee_id>/upload-faces", "upload_face_images", _upload_face_images, {"roles": admin, "methods": ("POST",)}),
        ("/employee-photo/<employee_id>", "employee_face_photo", _employee_face_photo, {}),
        ("/employee-photo/<employee_id>/<filename>", "employee_face_photo_file", _employee_face_photo_file, {}),
        ("/api/employees/<employee_id>/photos", "api_employee_photos", _api_employee_photos, {}),
        ("/api/employees/<employee_id>/photos/delete", "api_delete_employee_photo", _api_delete_employee_photo, {"roles": admin, "methods": ("POST",)}),
        ("/api/recognition/re-embed", "api_re_embed_faces", _api_re_embed_faces, {"roles": admin, "methods": ("POST",)}),
    ]
    bind_routes(app, routes, login_required=login_required, role_required=role_required)
