"""Dashboard, attendance, recognition, live cameras, video import, and occupancy blueprint."""

import io
import os
from datetime import datetime

import cv2
import numpy as np
from flask import (
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.utils import secure_filename

from camera_engine.manager import MultiCameraManager


def _dashboard_view():
    import app as m

    today = datetime.now().strftime("%Y-%m-%d")
    kpis = m.db.get_management_kpis(date_str=today, late_threshold=m.LATE_THRESHOLD)
    cameras = m.stream_manager.get_camera_list()
    kpis["active_cameras"] = sum(1 for c in cameras if c.get("online"))
    kpis["total_cameras"] = len(cameras)
    kpis["unknown_faces"] = kpis.get("unknown_inside", 0)

    recent_attendance = m.db.get_attendance_records(
        date_str=today,
        late_threshold=m.LATE_THRESHOLD,
    )[:10]

    return render_template(
        "dashboard.html",
        kpis=kpis,
        recent_attendance=recent_attendance,
        cameras=cameras,
        camera_stream_url=url_for("video_feed"),
        network_status=m._get_network_status(),
    )


def _api_network_status():
    import app as m

    return jsonify(m._get_network_status())


def _attendance_view():
    import app as m

    today = datetime.now().strftime("%Y-%m-%d")
    selected_date = request.args.get("date", today).strip()
    search_query = request.args.get("search", "").strip()
    selected_department = request.args.get("department", "ALL").strip() or "ALL"
    selected_status = request.args.get("status", "ALL").strip() or "ALL"

    summary_date = today if not selected_date or selected_date.upper() == "ALL" else selected_date
    attendance_summary = m.db.get_daily_attendance_summary(
        date_str=summary_date,
        late_threshold=m.LATE_THRESHOLD,
    )
    records = m.db.get_attendance_records(
        date_str=selected_date or "ALL",
        search_query=search_query,
        department=selected_department,
        status_filter=selected_status,
        late_threshold=m.LATE_THRESHOLD,
    )
    all_emps = m.db.get_all_employees()

    return render_template(
        "attendance.html",
        attendance_summary=attendance_summary,
        attendance_records=records,
        departments=m._get_departments(all_emps),
        selected_date=selected_date,
        selected_department=selected_department,
        selected_status=selected_status,
        search_query=search_query,
        late_threshold=m.LATE_THRESHOLD,
    )


def _export_attendance_excel():
    import app as m

    today = datetime.now().strftime("%Y-%m-%d")
    selected_date = request.args.get("date", today).strip() or "ALL"
    search_query = request.args.get("search", "").strip()
    selected_department = request.args.get("department", "ALL").strip() or "ALL"
    selected_status = request.args.get("status", "ALL").strip() or "ALL"

    records = m.db.get_attendance_records(
        date_str=selected_date,
        search_query=search_query,
        department=selected_department,
        status_filter=selected_status,
        late_threshold=m.LATE_THRESHOLD,
    )

    headers = [
        "Employee ID",
        "Employee Name",
        "Department",
        "Position",
        "Date",
        "Check-In Time",
        "Late Minutes",
        "Status",
    ]
    rows_data = [
        [
            rec.get("employee_id", ""),
            rec.get("name", ""),
            rec.get("department", "") or "Unassigned",
            rec.get("position", "") or "Staff",
            rec.get("date", ""),
            rec.get("time", ""),
            int(rec.get("late_minutes", 0) or 0),
            rec.get("status", ""),
        ]
        for rec in records
    ]

    output = io.BytesIO()
    try:
        import xlsxwriter

        wb = xlsxwriter.Workbook(output, {"in_memory": True})
        ws = wb.add_worksheet("Daily Attendance")
        header_fmt = wb.add_format(
            {"bold": True, "font_color": "#FFFFFF", "bg_color": "#1E3A8A", "align": "center", "valign": "vcenter"}
        )
        for col_idx, title in enumerate(headers):
            ws.write(0, col_idx, title, header_fmt)
        for row_idx, row_vals in enumerate(rows_data, start=1):
            for col_idx, val in enumerate(row_vals):
                ws.write(row_idx, col_idx, val)
        for col_idx, title in enumerate(headers):
            max_len = max([len(str(title))] + [len(str(r[col_idx])) for r in rows_data])
            ws.set_column(col_idx, col_idx, min(max_len + 4, 36))
        wb.close()
    except ImportError:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill

        wb = Workbook()
        ws = wb.active
        ws.title = "Daily Attendance"
        ws.append(headers)
        header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for row_vals in rows_data:
            ws.append(row_vals)
        for col in ws.columns:
            max_len = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 36)
        wb.save(output)

    output.seek(0)
    m._audit(
        "ATTENDANCE_EXPORTED",
        target=selected_date,
        details=f"Exported {len(rows_data)} attendance record(s) to Excel",
    )

    fname_date = selected_date if selected_date.upper() != "ALL" else "all_dates"
    return send_file(
        output,
        as_attachment=True,
        download_name=f"attendance_report_{fname_date}.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def _recognition_view():
    import app as m

    default_backend = str(m.SETTINGS.get("recognition", {}).get("backend", "sface")).lower()
    raw_events = m.db.get_recognition_events(limit=200)
    events = []
    for ev in raw_events:
        item = dict(ev)
        ev_backend = item.get("backend") or item.get("recognition_backend") or default_backend
        item["backend"] = ev_backend
        item["confidence"] = m._to_confidence_pct(
            item.get("confidence", 0.0),
            item.get("person_type", "UNKNOWN"),
            backend=ev_backend,
        )
        events.append(item)

    live_det = m.stream_manager.get_latest_detection()
    current_detection = events[0] if events else {}
    if live_det:
        current_detection = m._format_live_detection_payload(live_det)

    cam_param = request.args.get("camera")
    stream_url = url_for("video_feed", camera=cam_param) if cam_param else url_for("video_feed")
    return render_template(
        "recognition.html",
        recognition_events=events,
        current_detection=current_detection,
        cameras=m.stream_manager.get_camera_list(),
        camera_stream_url=stream_url,
        active_video=getattr(m.stream_manager, "active_video_info", None),
        selected_camera=cam_param,
    )


def _video_feed():
    import app as m

    cam_param = request.args.get("camera")
    if cam_param is not None and cam_param.lstrip("-").isdigit() and not isinstance(m.stream_manager, MultiCameraManager):
        cam_ref = int(cam_param)
    else:
        cam_ref = cam_param
    return Response(
        m.stream_manager.generate_mjpeg(camera_index=cam_ref),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


def _api_cameras():
    import app as m

    return jsonify({
        "ok": True,
        "multi_camera_enabled": m.MULTI_CAMERA_ENABLED,
        "cameras": m.stream_manager.get_camera_list(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    })


def _api_camera_snapshot(camera_id):
    import app as m

    if (
        isinstance(m.stream_manager, MultiCameraManager)
        and not m.stream_manager._started
        and not m.CLOUD_DASHBOARD_ONLY
        and not m.app.config.get("TESTING")
        and not os.environ.get("PYTEST_CURRENT_TEST")
    ):
        try:
            m.stream_manager.start()
        except Exception as exc:
            m.app.logger.warning("Snapshot auto-start skipped: %s", exc)
    cam_ref = int(camera_id) if camera_id.lstrip("-").isdigit() and not isinstance(m.stream_manager, MultiCameraManager) else camera_id
    jpeg_bytes = m.stream_manager.get_latest_jpeg(camera_index=cam_ref)
    if not jpeg_bytes:
        blank = np.full((270, 480, 3), 24, dtype=np.uint8)
        cv2.putText(blank, f"Camera {camera_id}: initializing...", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (148, 163, 184), 2)
        ok, buf = cv2.imencode(".jpg", blank, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        jpeg_bytes = buf.tobytes() if ok else b""
    return Response(
        jpeg_bytes,
        mimetype="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


def _api_list_videos():
    import app as m

    return jsonify({
        "ok": True,
        "cloud_dashboard_only": m.CLOUD_DASHBOARD_ONLY,
        "active_video": getattr(m.stream_manager, "active_video_info", None),
        "videos": m._list_available_videos(),
        "cameras": m.stream_manager.get_camera_list(),
    })


def _api_import_video():
    import app as m

    if m.CLOUD_DASHBOARD_ONLY:
        return jsonify({"ok": False, "error": "Video replay is unavailable in CLOUD_DASHBOARD_ONLY mode."}), 400

    uploaded = request.files.get("video_file")
    existing_rel = request.form.get("existing_video") or (request.get_json(silent=True) or {}).get("existing_video")
    mode = (request.form.get("mode") or (request.get_json(silent=True) or {}).get("mode") or "process_once").strip().lower()
    loop_flag = str(request.form.get("loop", "1")).strip().lower() not in ("0", "false", "no")
    auto_delete = str(request.form.get("auto_delete", "1")).strip().lower() not in ("0", "false", "no")

    target_path = None
    newly_saved = False
    display_name = None

    if uploaded and uploaded.filename:
        raw_name = secure_filename(uploaded.filename)
        ext = os.path.splitext(raw_name)[1].lower()
        if ext not in m.ALLOWED_VIDEO_EXTENSIONS:
            return jsonify({
                "ok": False,
                "error": f"Unsupported video format '{ext or 'unknown'}'. Allowed: {', '.join(sorted(m.ALLOWED_VIDEO_EXTENSIONS))}",
            }), 400
        os.makedirs(m.VIDEO_UPLOADS_DIR, exist_ok=True)
        stem = os.path.splitext(raw_name)[0][:64] or "imported_video"
        stored_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{stem}{ext}"
        target_path = os.path.abspath(os.path.join(m.VIDEO_UPLOADS_DIR, stored_name))
        uploaded.save(target_path)
        newly_saved = True
        display_name = raw_name
    elif existing_rel:
        target_path = m._resolve_existing_video(existing_rel)
        if not target_path:
            return jsonify({"ok": False, "error": "Selected video file was not found in videos/."}), 404
        display_name = os.path.basename(target_path)
    else:
        return jsonify({"ok": False, "error": "Please upload a video file or pick an existing file from videos/."}), 400

    probe = cv2.VideoCapture(target_path)
    readable = bool(probe is not None and probe.isOpened())
    ok_frame = False
    if readable:
        ok_frame, frame = probe.read()
        ok_frame = bool(ok_frame and frame is not None)
    if probe is not None:
        probe.release()

    if not readable or not ok_frame:
        if newly_saved and target_path and os.path.isfile(target_path):
            try:
                os.remove(target_path)
            except OSError as exc:
                m.app.logger.debug("Failed to delete unreadable video %s: %s", target_path, exc)
        return jsonify({"ok": False, "error": "Unable to decode video file with OpenCV. Try H.264 MP4 or AVI."}), 400

    abs_uploads = os.path.abspath(m.VIDEO_UPLOADS_DIR)
    is_inside_uploads = os.path.abspath(target_path).startswith(abs_uploads + os.sep)
    should_delete_temp = bool(auto_delete and (newly_saved or is_inside_uploads))

    if mode == "process_once":
        try:
            summary = m._process_video_once_and_cleanup(
                target_path,
                display_name=display_name,
                delete_after=should_delete_temp,
            )
        except Exception as exc:
            if should_delete_temp and os.path.isfile(target_path):
                try:
                    os.remove(target_path)
                except OSError as rm_exc:
                    m.app.logger.debug("Failed to clean temp video %s: %s", target_path, rm_exc)
            m._audit("VIDEO_PROCESS_ERROR", target=display_name, details=str(exc), status="FAILED")
            return jsonify({"ok": False, "error": f"Failed to process video: {exc}"}), 500

        m._audit(
            "VIDEO_PROCESSED_ONCE",
            target=display_name,
            details=f"analyzed={summary['frames_analyzed']}, recognized={summary['recognized_count']}, deleted={summary['deleted_file']}",
        )
        return jsonify({
            "ok": True,
            "mode": "process_once",
            "summary": summary,
            "deleted_file": summary["deleted_file"],
            "videos": m._list_available_videos(),
            "cameras": m.stream_manager.get_camera_list(),
        })

    try:
        info = m.stream_manager.activate_video_source(
            target_path,
            name=f"Video Replay: {display_name}",
            loop=loop_flag,
            auto_delete_on_stop=should_delete_temp,
        )
    except Exception as exc:
        m._audit("VIDEO_SOURCE_IMPORT_ERROR", target=display_name, details=str(exc), status="FAILED")
        return jsonify({"ok": False, "error": f"Failed to start video replay: {exc}"}), 500

    m._audit(
        "VIDEO_SOURCE_IMPORTED",
        target=display_name,
        details=f"loop={loop_flag}, auto_delete={should_delete_temp}, path={info.get('filename')}",
    )
    return jsonify({
        "ok": True,
        "mode": "live_replay",
        "camera_id": "cam_video",
        "video": info,
        "stream_url": url_for("video_feed", camera="cam_video"),
        "cameras": m.stream_manager.get_camera_list(),
    })


def _api_stop_video():
    import app as m

    stopped = m.stream_manager.stop_video_source()
    m._audit("VIDEO_SOURCE_STOPPED", target="cam_video", details=f"stopped={stopped}")
    return jsonify({
        "ok": True,
        "stopped": stopped,
        "videos": m._list_available_videos(),
        "cameras": m.stream_manager.get_camera_list(),
    })


def _api_cleanup_uploaded_videos():
    import app as m

    active_path = (getattr(m.stream_manager, "active_video_info", None) or {}).get("path")
    removed_count = 0
    freed_bytes = 0
    if os.path.isdir(m.VIDEO_UPLOADS_DIR):
        for fname in os.listdir(m.VIDEO_UPLOADS_DIR):
            fpath = os.path.abspath(os.path.join(m.VIDEO_UPLOADS_DIR, fname))
            if not os.path.isfile(fpath) or (active_path and os.path.abspath(active_path) == fpath):
                continue
            try:
                sz = os.path.getsize(fpath)
                os.remove(fpath)
                removed_count += 1
                freed_bytes += sz
            except OSError as exc:
                m.app.logger.debug("Failed to remove uploaded video %s: %s", fpath, exc)
    m._audit("VIDEOS_UPLOADS_CLEANED", target="videos/uploads", details=f"removed={removed_count}, bytes={freed_bytes}")
    return jsonify({
        "ok": True,
        "removed_count": removed_count,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        "videos": m._list_available_videos(),
    })


def _analyze_browser_frame():
    """Analyze a single JPEG/PNG frame using a dedicated bounded worker + isolated tracker (SEC-1, Q7)."""
    import app as m

    if m.CLOUD_DASHBOARD_ONLY:
        return jsonify({"ok": False, "error": "Frame inference is disabled in CLOUD_DASHBOARD_ONLY mode."}), 400

    file_storage = request.files.get("frame")
    if not file_storage:
        return jsonify({"ok": False, "error": "Missing frame image"}), 400
    raw = file_storage.read(m.EDGE_SNAPSHOT_MAX_BYTES + 1)
    if not raw or len(raw) > m.EDGE_SNAPSHOT_MAX_BYTES:
        return jsonify({"ok": False, "error": "Frame image missing or exceeds 8 MB limit"}), 400

    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return jsonify({"ok": False, "error": "Invalid frame image"}), 400

    result = m._analyze_browser_frame_safe(frame)
    if result is None:
        return jsonify({"ok": False, "error": "Tracker unavailable"}), 503
    return jsonify(result)


def _api_live_telemetry():
    import app as m

    today = datetime.now().strftime("%Y-%m-%d")
    kpis = m.db.get_management_kpis(date_str=today, late_threshold=m.LATE_THRESHOLD)
    cameras = m.stream_manager.get_camera_list()
    live_det = m.stream_manager.get_latest_detection()
    latest_det_payload = m._format_live_detection_payload(live_det) if live_det else None

    default_backend = str(m.SETTINGS.get("recognition", {}).get("backend", "sface")).lower()
    recent_raw = m.db.get_recognition_events(limit=15)
    recent_detections = []
    for ev in recent_raw:
        item = dict(ev)
        ev_backend = item.get("backend") or item.get("recognition_backend") or default_backend
        recent_detections.append({
            "person_id": item.get("person_id", "UNKNOWN"),
            "person_name": item.get("person_name", "Unknown Person"),
            "department": item.get("department", ""),
            "position": item.get("position", ""),
            "person_type": item.get("person_type", "UNKNOWN"),
            "confidence": m._to_confidence_pct(
                item.get("confidence", 0.0),
                item.get("person_type", "UNKNOWN"),
                backend=ev_backend,
            ),
            "backend": ev_backend,
            "event_type": item.get("event_type", "ENTRY"),
            "track_id": item.get("track_id", "-"),
            "camera_id": item.get("camera_id"),
            "camera_name": item.get("camera_name"),
            "time": item.get("time", ""),
        })

    return jsonify({
        "ok": True,
        "kpis": kpis,
        "cameras": cameras,
        "active_cameras": sum(1 for c in cameras if c.get("online")),
        "total_cameras": len(cameras),
        "any_simulated": any(c.get("using_simulated") or c.get("simulated") or c.get("status") == "SIMULATED" for c in cameras),
        "latest_detection": latest_det_payload,
        "recent_detections": recent_detections,
        "flow_counting_enabled": m._is_flow_counting_enabled(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    })


def _api_flow_counting_setting():
    import app as m

    if request.method == "GET":
        return jsonify({"ok": True, "flow_counting_enabled": m._is_flow_counting_enabled()})

    if session.get("role", m.ROLE_VIEWER) not in (m.ROLE_ADMIN, m.ROLE_SECURITY):
        abort(403)

    payload = request.get_json(silent=True) or {}
    raw_val = request.form.get("enabled") if "enabled" in request.form else payload.get("enabled")
    if raw_val is None:
        new_val = not m._is_flow_counting_enabled()
    elif isinstance(raw_val, bool):
        new_val = raw_val
    else:
        new_val = str(raw_val).strip().lower() in ("1", "true", "yes", "on")

    m._persist_flow_counting_setting(new_val)
    if hasattr(m.stream_manager, "set_flow_counting_enabled"):
        m.stream_manager.set_flow_counting_enabled(new_val)
    m._audit("FLOW_COUNTING_TOGGLED", target="tracking.flow_counting_enabled", details=f"enabled={new_val}")
    return jsonify({"ok": True, "flow_counting_enabled": new_val})


def _occupancy_view():
    import app as m

    today = datetime.now().strftime("%Y-%m-%d")
    selected_date = request.args.get("date", today).strip() or today
    occupancy_summary = m.db.get_daily_summary(date_str=selected_date)
    raw_events = m.db.get_recent_events(limit=150, date_str=selected_date)
    occupancy_events = []
    for ev in raw_events:
        item = dict(ev)
        item["confidence"] = m._to_confidence_pct(item.get("confidence", 0.0), item.get("person_type", "UNKNOWN"))
        occupancy_events.append(item)
    hourly_stats = m._compute_hourly_occupancy_stats(occupancy_events)

    return render_template(
        "occupancy.html",
        occupancy_summary=occupancy_summary,
        occupancy_events=occupancy_events,
        hourly_stats=hourly_stats,
        capacity_limit=m.CAPACITY_LIMIT,
    )


def _reset_occupancy_counts():
    import app as m

    m.stream_manager.reset_counts()
    m._audit("OCCUPANCY_RESET", target=datetime.now().strftime("%Y-%m-%d"), details="Reset daily occupancy counters to 0")
    flash("Today's occupancy counters have been reset to 0.", "info")
    return redirect(url_for("occupancy"))


def register_cameras_routes(app, limiter, login_required, role_required, role_admin, role_security):
    app.add_url_rule("/dashboard", endpoint="dashboard", view_func=login_required(_dashboard_view))
    app.add_url_rule("/api/network-status", endpoint="api_network_status", view_func=login_required(_api_network_status))
    app.add_url_rule("/attendance", endpoint="attendance", view_func=login_required(_attendance_view))
    app.add_url_rule("/attendance/export/excel", endpoint="export_attendance_excel", view_func=login_required(_export_attendance_excel))
    app.add_url_rule("/recognition", endpoint="recognition", view_func=login_required(_recognition_view))
    app.add_url_rule("/video_feed", endpoint="video_feed", view_func=login_required(_video_feed))
    app.add_url_rule("/api/cameras", endpoint="api_cameras", view_func=login_required(_api_cameras))
    app.add_url_rule("/api/cameras/<camera_id>/snapshot.jpg", endpoint="api_camera_snapshot", view_func=login_required(_api_camera_snapshot))
    app.add_url_rule("/api/videos", endpoint="api_list_videos", view_func=login_required(_api_list_videos))
    app.add_url_rule(
        "/api/videos/import",
        endpoint="api_import_video",
        view_func=login_required(role_required(role_admin, role_security)(_api_import_video)),
        methods=["POST"],
    )
    app.add_url_rule(
        "/api/videos/stop",
        endpoint="api_stop_video",
        view_func=login_required(role_required(role_admin, role_security)(_api_stop_video)),
        methods=["POST"],
    )
    app.add_url_rule(
        "/api/videos/cleanup",
        endpoint="api_cleanup_uploaded_videos",
        view_func=login_required(role_required(role_admin, role_security)(_api_cleanup_uploaded_videos)),
        methods=["POST"],
    )
    app.add_url_rule(
        "/api/recognition/analyze-frame",
        endpoint="analyze_browser_frame",
        view_func=limiter.limit("30 per minute")(login_required(role_required(role_admin, role_security)(_analyze_browser_frame))),
        methods=["POST"],
    )
    live_tel_view = login_required(_api_live_telemetry)
    app.add_url_rule("/api/live-status", endpoint="api_live_telemetry", view_func=live_tel_view)
    app.add_url_rule("/api/live-telemetry", endpoint="api_live_telemetry", view_func=live_tel_view)
    app.add_url_rule(
        "/api/settings/flow-counting",
        endpoint="api_flow_counting_setting",
        view_func=login_required(_api_flow_counting_setting),
        methods=["GET", "POST"],
    )
    app.add_url_rule("/occupancy", endpoint="occupancy", view_func=login_required(_occupancy_view))
    app.add_url_rule(
        "/occupancy/reset",
        endpoint="reset_occupancy_counts",
        view_func=login_required(role_required(role_admin)(_reset_occupancy_counts)),
        methods=["POST"],
    )
