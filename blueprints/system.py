"""System health, edge-to-cloud sync, backups, user management, and audit export blueprint."""

import csv
import io
import os
import secrets
import shutil
import time
from datetime import datetime

import cv2
import numpy as np
import psutil
from flask import (
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.security import generate_password_hash
from werkzeug.utils import secure_filename

from blueprints import bind_routes
from inference.device import get_gpu_status


def health():
    """Deployment readiness & liveness probe endpoint."""
    import app as m

    try:
        emp_count = len(m.db.get_all_employees())
        db_ok = True
    except Exception as exc:
        m.app.logger.warning("Health probe DB check failed: %s", exc)
        emp_count = 0
        db_ok = False
    return jsonify(
        {
            "status": "ok" if db_ok else "degraded",
            "database": db_ok,
            "db_backend": m.db.backend_name,
            "ai_mode": "cloud_dashboard_edge_sync" if m.CLOUD_DASHBOARD_ONLY else "local_yolo",
            "cloud_dashboard_only": m.CLOUD_DASHBOARD_ONLY,
            "employees": emp_count,
            "camera_online": m.stream_manager.is_camera_online(),
            "backup_scheduler": m.backup_scheduler.get_status().get("running", False),
            "db_writer": (
                m.stream_manager.db_writer.stats()
                if getattr(m.stream_manager, "db_writer", None) is not None
                and hasattr(m.stream_manager.db_writer, "stats")
                else None
            ),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
    ), (200 if db_ok else 503)


def _api_health_gpu():
    import app as m

    return jsonify({"ok": True, "gpu": get_gpu_status(m.PROJECT_ROOT)})


def _edge_snapshot_upload():
    import app as m

    ok, msg = m._verify_edge_api_key()
    if not ok:
        return jsonify({"ok": False, "error": msg}), 401

    storage = request.files.get("snapshot") or request.files.get("file")
    if not storage or not storage.filename:
        return jsonify({"ok": False, "error": "Missing snapshot file"}), 400

    clean_name = secure_filename(storage.filename)
    ext = os.path.splitext(clean_name)[1].lower()
    if not clean_name or ext not in m.ALLOWED_IMAGE_EXTENSIONS:
        return jsonify({"ok": False, "error": "Unsupported image type"}), 400

    data = storage.stream.read(m.EDGE_SNAPSHOT_MAX_BYTES + 1)
    if not data:
        return jsonify({"ok": False, "error": "Empty snapshot file"}), 400
    if len(data) > m.EDGE_SNAPSHOT_MAX_BYTES:
        return jsonify({"ok": False, "error": "Snapshot file too large"}), 413

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or getattr(img, "size", 0) == 0:
        return jsonify({"ok": False, "error": "Invalid image content"}), 400
    if int(img.shape[0]) * int(img.shape[1]) > m.EDGE_SNAPSHOT_MAX_PIXELS:
        return jsonify({"ok": False, "error": "Snapshot dimensions too large"}), 413

    encode_ext = ".png" if ext == ".png" else ".jpg"
    encoded_ok, encoded_buf = cv2.imencode(encode_ext, img)
    if not encoded_ok:
        return jsonify({"ok": False, "error": "Could not process image"}), 400
    payload = encoded_buf.tobytes()

    snap_dir = os.path.abspath(os.path.join(m.PROJECT_ROOT, "reports", "pending_snapshots"))
    os.makedirs(snap_dir, exist_ok=True)
    dest = os.path.abspath(os.path.join(snap_dir, clean_name))
    if not dest.startswith(snap_dir + os.sep):
        return jsonify({"ok": False, "error": "Invalid snapshot path"}), 400

    with m._EDGE_SNAPSHOT_LOCK:
        if os.path.isfile(dest):
            try:
                with open(dest, "rb") as f:
                    existing = f.read()
            except OSError:
                existing = None
            if existing == payload:
                return jsonify({"ok": True, "filename": clean_name, "duplicate": True})
            return jsonify(
                {"ok": False, "error": "Snapshot filename already exists with different content"}
            ), 409

        tmp = os.path.join(snap_dir, f".{clean_name}.{secrets.token_hex(8)}.part")
        try:
            with open(tmp, "wb") as f:
                f.write(payload)
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError as exc:
                    m.app.logger.debug("Failed to remove temp snapshot %s: %s", tmp, exc)

    return jsonify({"ok": True, "filename": clean_name})


def _edge_sync():
    import app as m

    ok, msg = m._verify_edge_api_key()
    if not ok:
        return jsonify({"ok": False, "error": msg}), 401

    payload = request.get_json(silent=True) or {}
    site_id = (payload.get("site_id") or "edge-default").strip()[:100]
    counts = {
        "employees": 0,
        "occupancy_events": 0,
        "occupancy_events_skipped": 0,
        "occupancy_events_rejected": 0,
        "attendance": 0,
        "attendance_rejected": 0,
        "security_alerts": 0,
        "security_alerts_skipped": 0,
        "security_alerts_rejected": 0,
        "daily_summary": 0,
        "daily_summary_rejected": 0,
    }

    for emp in payload.get("employees") or []:
        if emp.get("employee_id"):
            m.db.upsert_employee(
                employee_id=emp["employee_id"],
                name=emp.get("name", emp["employee_id"]),
                department=emp.get("department", ""),
                position=emp.get("position", ""),
                is_active=emp.get("is_active", 1),
            )
            counts["employees"] += 1

    for ev in payload.get("occupancy_events") or []:
        edge_row_id = ev.get("edge_row_id", ev.get("id"))
        event_date = m._valid_iso_date(ev.get("date"))
        if not event_date:
            counts["occupancy_events_rejected"] += 1
            continue
        inserted_id = m.db.record_occupancy_event(
            track_id=ev.get("track_id", 0),
            person_type=ev.get("person_type", "UNKNOWN"),
            person_id=ev.get("person_id", "UNKNOWN"),
            person_name=ev.get("person_name", "Unknown Person"),
            event_type=ev.get("event_type", "ENTRY"),
            current_occupancy=ev.get("current_occupancy", 0),
            confidence=ev.get("confidence", 0.0),
            date_str=event_date,
            time_str=ev.get("time"),
            edge_site_id=site_id if edge_row_id is not None else None,
            edge_row_id=edge_row_id,
            camera_id=ev.get("camera_id"),
            camera_name=ev.get("camera_name"),
        )
        if inserted_id is None and edge_row_id is not None:
            counts["occupancy_events_skipped"] += 1
        else:
            counts["occupancy_events"] += 1

    for att in payload.get("attendance") or []:
        att_date = m._valid_iso_date(att.get("date"))
        if not att.get("employee_id") or not att_date:
            counts["attendance_rejected"] += 1
            continue
        created, _ = m.db.mark_attendance(
            employee_id=att["employee_id"],
            date_str=att_date,
            time_str=att.get("time"),
            camera_id=att.get("camera_id"),
            site_id=site_id,
        )
        if created:
            counts["attendance"] += 1

    for alert in payload.get("security_alerts") or []:
        edge_row_id = alert.get("edge_row_id", alert.get("id"))
        alert_date = m._valid_iso_date(alert.get("date"))
        if not alert_date:
            counts["security_alerts_rejected"] += 1
            continue
        inserted_id = m.db.record_security_alert(
            alert_type=alert.get("alert_type", "EDGE_ALERT"),
            severity=alert.get("severity", "MEDIUM"),
            message=alert.get("message", "Security alert from edge node"),
            track_id=alert.get("track_id"),
            details=alert.get("details", ""),
            snapshot_path=alert.get("snapshot_path"),
            date_str=alert_date,
            time_str=alert.get("time"),
            edge_site_id=site_id if edge_row_id is not None else None,
            edge_row_id=edge_row_id,
            camera_id=alert.get("camera_id"),
            camera_name=alert.get("camera_name"),
        )
        if inserted_id is None and edge_row_id is not None:
            counts["security_alerts_skipped"] += 1
        else:
            counts["security_alerts"] += 1

    summary = payload.get("daily_summary")
    if isinstance(summary, dict) and summary:
        summary_date = m._valid_iso_date(summary.get("date"))
        if summary_date:
            m.db.update_daily_summary(
                total_entries=summary.get("total_entries", 0),
                total_exits=summary.get("total_exits", 0),
                peak_occupancy=summary.get("peak_occupancy", 0),
                current_occupancy=summary.get("current_occupancy", 0),
                known_inside=summary.get("known_inside", 0),
                unknown_inside=summary.get("unknown_inside", 0),
                date_str=summary_date,
                site_id=site_id,
            )
            counts["daily_summary"] = 1
        else:
            counts["daily_summary_rejected"] += 1

    return jsonify({"ok": True, "site_id": site_id, "synced": counts, "timestamp": datetime.now().isoformat(timespec="seconds")})


def _system_health_view():
    import app as m

    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(m.PROJECT_ROOT)
    proc_mem_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    cpu_pct = round(psutil.cpu_percent(interval=0.1), 1)

    if m.db.is_postgres:
        db_display_path = "PostgreSQL (DATABASE_URL)"
        try:
            with m.db.get_connection() as conn:
                sz = conn.execute("SELECT pg_database_size(current_database()) / 1024.0").fetchone()[0]
                db_size_kb = round(float(sz or 0.0), 1)
        except Exception as exc:
            m.app.logger.debug("Could not query PostgreSQL size: %s", exc)
            db_size_kb = 0.0
    else:
        db_display_path = m.db.db_path
        db_size_kb = round(os.path.getsize(m.db.db_path) / 1024.0, 1) if os.path.exists(m.db.db_path) else 0.0
    table_counts = m.db.get_system_table_counts()
    yolo_path = os.path.join(m.PROJECT_ROOT, "yolov8n.pt")
    trainer_path = m.get_face_trainer_path()
    label_map_path = m.get_label_map_path()

    with m.db.get_connection() as conn:
        users = [
            dict(r)
            for r in conn.execute(
                "SELECT id, username, role, must_change_password, COALESCE(is_active, 1) AS is_active, last_login, created_at FROM app_users ORDER BY id ASC"
            ).fetchall()
        ]

    audit_action = request.args.get("audit_action", "ALL").strip()
    audit_user = request.args.get("audit_user", "").strip()
    audit_logs = m.db.get_audit_logs(
        action=audit_action or "ALL",
        username=audit_user or None,
        limit=150,
    )

    stale_biometrics = []
    if hasattr(m.db, "get_stale_biometric_employees"):
        try:
            stale_biometrics = m.db.get_stale_biometric_employees()
        except Exception as exc:
            m.app.logger.debug("Could not query stale biometrics: %s", exc)

    integrity_audit = _compute_integrity_summary(m)

    health_metrics = {
        "cpu_pct": cpu_pct,
        "ram_pct": round(vm.percent, 1),
        "ram_used_gb": round(vm.used / (1024 ** 3), 2),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "process_mem_mb": proc_mem_mb,
        "disk_pct": round(disk.percent, 1),
        "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        "db_path": db_display_path,
        "db_backend": m.db.backend_name,
        "db_size_kb": db_size_kb,
        "table_counts": table_counts,
        "models": {
            "yolo_present": os.path.exists(yolo_path),
            "lbph_present": os.path.exists(trainer_path),
            "label_map_present": os.path.exists(label_map_path),
        },
        "gpu": get_gpu_status(m.PROJECT_ROOT),
        "multi_camera_enabled": m.MULTI_CAMERA_ENABLED,
        "cameras": m.stream_manager.get_camera_list(),
        "stale_biometrics_count": len(stale_biometrics),
    }

    return render_template(
        "system_health.html",
        health=health_metrics,
        scheduler=m.backup_scheduler.get_status(),
        users=users,
        valid_roles=m.VALID_ROLES,
        audit_logs=audit_logs,
        audit_action=audit_action,
        audit_user=audit_user,
        stale_biometrics=stale_biometrics,
        integrity_audit=integrity_audit,
    )


def _compute_integrity_summary(m):
    """Run DatabaseManager.audit_referential_integrity() and flatten counts for System Health."""
    summary = {
        "clean": True,
        "orphaned_attendance": 0,
        "orphaned_embeddings": 0,
        "orphaned_occupancy_events": 0,
        "total_orphaned": 0,
    }
    if hasattr(m.db, "audit_referential_integrity"):
        try:
            raw = m.db.audit_referential_integrity()
            counts = raw.get("counts") or {}
            att = int(counts.get("attendance", 0))
            emb = int(counts.get("face_embeddings", 0))
            occ = int(counts.get("occupancy_events", 0))
            summary = {
                "clean": bool(raw.get("clean", (att + emb + occ) == 0)),
                "orphaned_attendance": att,
                "orphaned_embeddings": emb,
                "orphaned_occupancy_events": occ,
                "total_orphaned": att + emb + occ,
            }
        except Exception as exc:
            m.app.logger.debug("Referential integrity audit skipped: %s", exc)
    return summary


def _run_integrity_audit():
    """On-demand referential integrity check endpoint (D1)."""
    import app as m

    summary = _compute_integrity_summary(m)
    m._audit(
        "REFERENTIAL_INTEGRITY_AUDIT",
        target="database",
        details=f"clean={summary['clean']}, total_orphaned={summary['total_orphaned']}",
        status="SUCCESS" if summary["clean"] else "WARNING",
    )
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"ok": True, **summary}), 200
    if summary["clean"]:
        flash("Referential integrity check passed: 0 orphaned employee references found.", "success")
    else:
        flash(
            f"Referential integrity check found {summary['total_orphaned']} orphaned reference(s) "
            f"(attendance={summary['orphaned_attendance']}, embeddings={summary['orphaned_embeddings']}, "
            f"occupancy={summary['orphaned_occupancy_events']}).",
            "warning",
        )
    return redirect(url_for("system_health"))


def _trigger_backup():
    import app as m

    res = m.backup_scheduler.trigger_now(tag="manual")
    ok = res.get("status") == "SUCCESS"
    m._audit(
        "BACKUP_CREATED",
        target=os.path.basename(res.get("backup_path") or ""),
        details=f"status={res.get('status')}, size={res.get('size_bytes', 0)}",
        status="SUCCESS" if ok else "FAILED",
    )
    flash(
        f"Database backup created: {os.path.basename(res['backup_path'])}" if ok else f"Backup failed: {res.get('error')}",
        "success" if ok else "danger",
    )
    return redirect(url_for("system_health"))


def _trigger_backup_drill():
    """Run an isolated restore-into-scratch verification drill (D14)."""
    import app as m

    res = m.backup_manager.verify_restore_drill()
    ok = res.get("status") == "SUCCESS"
    m._audit(
        "BACKUP_DRILL_VERIFIED",
        target=os.path.basename(res.get("backup_path") or ""),
        details=f"status={res.get('status')}, detail={res.get('integrity') or res.get('error', '')}",
        status="SUCCESS" if ok else "FAILED",
    )
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"ok": ok, **res}), (200 if ok else 400)
    flash(
        f"Restore drill passed for {os.path.basename(res.get('backup_path') or '')}." if ok else f"Restore drill failed: {res.get('error')}",
        "success" if ok else "danger",
    )
    return redirect(url_for("system_health"))


def _restore_backup():
    import app as m

    filename = secure_filename(request.form.get("backup_filename", "").strip())
    if not filename:
        flash("Please choose a valid backup file to restore.", "warning")
        return redirect(url_for("system_health"))

    backup_dir = os.path.abspath(m.backup_manager.backup_dir)
    target_path = os.path.abspath(os.path.join(backup_dir, filename))
    if not target_path.startswith(backup_dir + os.sep) or not os.path.isfile(target_path):
        flash("Selected backup file was not found.", "danger")
        return redirect(url_for("system_health"))

    paused_runtime = False
    scheduler_was_running = False
    if not getattr(m.db, "is_postgres", False):
        m.MAINTENANCE_MODE.set()
        try:
            time.sleep(0.05)
            m._drain_inflight(timeout=30.0)
        except Exception:
            m.app.logger.exception("Timed out waiting for in-flight requests before restore")
        try:
            scheduler_was_running = bool(m.backup_scheduler.get_status().get("running"))
            if scheduler_was_running:
                m.backup_scheduler.stop()
        except Exception as exc:
            m.app.logger.warning("Failed to stop backup scheduler before restore: %s", exc)
        if hasattr(m.stream_manager, "shutdown") and hasattr(m.stream_manager, "start"):
            try:
                m.stream_manager.shutdown()
                paused_runtime = True
            except Exception:
                m.app.logger.exception("Failed to pause camera runtime before restore")

    try:
        res = m.backup_manager.restore_database(target_path)
    finally:
        if paused_runtime:
            try:
                m.stream_manager.start()
            except Exception:
                m.app.logger.exception("Failed to restart camera runtime after restore")
        if scheduler_was_running:
            try:
                m.backup_scheduler.start()
            except Exception:
                m.app.logger.exception("Failed to restart backup scheduler after restore")
        m.MAINTENANCE_MODE.clear()

    ok = res.get("status") == "SUCCESS"
    m._audit(
        "BACKUP_RESTORED",
        target=filename,
        details=f"safety_backup={os.path.basename(res.get('safety_backup') or '')}",
        status="SUCCESS" if ok else "FAILED",
    )
    flash(
        f"Database restored from {filename}." if ok else f"Restore failed: {res.get('error')}",
        "success" if ok else "danger",
    )
    return redirect(url_for("system_health"))


def _clear_directory_contents(dir_path):
    """Remove all files and subdirectories inside dir_path without deleting dir_path itself."""
    if not dir_path:
        return 0
    abs_root = os.path.abspath(dir_path)
    if not os.path.isdir(abs_root):
        return 0
    removed = 0
    for entry in os.listdir(abs_root):
        target = os.path.abspath(os.path.join(abs_root, entry))
        if not target.startswith(abs_root + os.sep):
            continue
        try:
            if os.path.isdir(target) and not os.path.islink(target):
                shutil.rmtree(target, ignore_errors=True)
            else:
                os.remove(target)
            removed += 1
        except OSError:
            pass
    return removed


def _clean_cleanse_filesystem(m, clear_backups=False):
    """Erase enrolled faces, LBPH artifacts, snapshots, capture sessions, and optional backups."""
    removed_items = 0
    for folder in (
        m.get_face_database_dir(),
        getattr(m, "PENDING_SNAPSHOTS_DIR", os.path.join(m.PROJECT_ROOT, "reports", "pending_snapshots")),
        os.path.join(m.TEMP_DIR, "capture_sessions"),
        getattr(m, "VIDEO_UPLOADS_DIR", None),
        getattr(m, "CAPTURED_PHOTOS_DIR", None),
    ):
        removed_items += _clear_directory_contents(folder)

    for artifact in (m.get_face_trainer_path(), m.get_label_map_path()):
        if artifact and os.path.isfile(artifact):
            try:
                os.remove(artifact)
                removed_items += 1
            except OSError as exc:
                m.app.logger.warning("Failed removing model artifact %s during cleanse: %s", artifact, exc)

    if clear_backups and hasattr(m, "backup_manager"):
        removed_items += _clear_directory_contents(m.backup_manager.backup_dir)
        sched = getattr(m, "backup_scheduler", None)
        if sched is not None and hasattr(sched, "_lock"):
            with sched._lock:
                sched.last_run = None
                sched.last_result = None
                sched.last_drill_at = None
                sched.last_drill_result = None
                sched._last_drill_ts = None
    return removed_items


def _reset_runtime_caches_after_cleanse(m):
    """Clear in-memory recognition galleries, browser tracker state, and occupancy counters."""
    try:
        m.stream_manager.reset_counts()
    except Exception as exc:
        m.app.logger.warning("Failed resetting stream_manager counts during cleanse: %s", exc)

    shared_rec = getattr(m, "_SHARED_REC_INSTANCE", None)
    if shared_rec is not None and hasattr(shared_rec, "refresh_gallery"):
        try:
            shared_rec.refresh_gallery()
        except Exception as exc:
            m.app.logger.warning("Failed refreshing shared face recognizer during cleanse: %s", exc)

    browser_tracker = getattr(m, "_BROWSER_TRACKER", None)
    if browser_tracker is not None:
        try:
            if hasattr(browser_tracker, "clear_tracks_and_sync"):
                browser_tracker.clear_tracks_and_sync()
            elif hasattr(browser_tracker, "tracks"):
                browser_tracker.tracks.clear()
            if hasattr(browser_tracker, "_sync_face_recognizer_attrs"):
                browser_tracker._sync_face_recognizer_attrs()
        except Exception as exc:
            m.app.logger.warning("Failed clearing browser analysis tracker during cleanse: %s", exc)

    try:
        m.stream_manager.reload_face_model()
    except Exception as exc:
        m.app.logger.warning("Failed reloading stream_manager face model during cleanse: %s", exc)


def _full_data_cleanse():
    """Administrator-only full cleanse of biometric, attendance, occupancy, alert, and temp files."""
    import app as m

    confirm_phrase = (request.form.get("confirm_phrase") or "").strip().upper()
    if confirm_phrase != "DELETE ALL DATA":
        msg = "Confirmation phrase did not match 'DELETE ALL DATA'. Full data cleanse aborted."
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": False, "error": msg}), 400
        flash(msg, "warning")
        return redirect(url_for("system_health"))

    form_submitted = "form_submitted" in request.form

    def _truthy(name, default=False):
        raw = request.form.get(name)
        if raw is None:
            return False if form_submitted else default
        return str(raw).strip().lower() in ("1", "true", "yes", "on")

    clear_backups = _truthy("clear_backups", False)
    create_safety_backup = _truthy("create_safety_backup", False) and not clear_backups
    clear_audit_logs = _truthy("clear_audit_logs", True)

    paused_runtime = False
    scheduler_was_running = False
    safety_backup_name = ""

    m.MAINTENANCE_MODE.set()
    try:
        try:
            time.sleep(0.05)
            m._drain_inflight(timeout=30.0)
        except Exception:
            m.app.logger.exception("Timed out waiting for in-flight requests before full data cleanse")

        try:
            scheduler_was_running = bool(m.backup_scheduler.get_status().get("running"))
            if scheduler_was_running:
                m.backup_scheduler.stop()
        except Exception as exc:
            m.app.logger.warning("Failed to stop backup scheduler before full data cleanse: %s", exc)

        if hasattr(m.stream_manager, "shutdown") and hasattr(m.stream_manager, "start"):
            try:
                m.stream_manager.shutdown()
                paused_runtime = True
            except Exception:
                m.app.logger.exception("Failed to pause camera runtime before full data cleanse")

        if create_safety_backup and hasattr(m, "backup_manager"):
            pre = m.backup_manager.backup_database(tag="pre_cleanse")
            if pre.get("status") != "SUCCESS":
                err = pre.get("error") or "Pre-cleanse safety backup failed."
                m._audit("SYSTEM_DATA_CLEANSE", target="all_operational_data", details=err, status="FAILED")
                if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                    return jsonify({"ok": False, "error": err}), 500
                flash(f"Full data cleanse aborted: {err}", "danger")
                return redirect(url_for("system_health"))
            safety_backup_name = os.path.basename(pre.get("backup_path") or "")

        deleted_rows = m.db.purge_all_operational_data(clear_audit_logs=clear_audit_logs)
        removed_files = _clean_cleanse_filesystem(m, clear_backups=clear_backups)
        _reset_runtime_caches_after_cleanse(m)
    finally:
        if paused_runtime:
            try:
                m.stream_manager.start()
            except Exception:
                m.app.logger.exception("Failed to restart camera runtime after full data cleanse")
        if scheduler_was_running:
            try:
                m.backup_scheduler.start()
            except Exception:
                m.app.logger.exception("Failed to restart backup scheduler after full data cleanse")
        m.MAINTENANCE_MODE.clear()

    total_rows = sum(deleted_rows.values())
    details = (
        f"rows_deleted={total_rows}, files_removed={removed_files}, "
        f"clear_audit_logs={clear_audit_logs}, clear_backups={clear_backups}, "
        f"safety_backup={safety_backup_name or 'none'}"
    )
    m._audit("SYSTEM_DATA_CLEANSE", target="all_operational_data", details=details, status="SUCCESS")

    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({
            "ok": True,
            "deleted_rows": deleted_rows,
            "total_rows_deleted": total_rows,
            "removed_files": removed_files,
            "safety_backup": safety_backup_name or None,
        }), 200

    flash(
        f"Full data cleanse completed ({total_rows} DB record(s) and {removed_files} file/folder artifact(s) removed; console accounts preserved)."
        + (f" Pre-cleanse backup: {safety_backup_name}." if safety_backup_name else ""),
        "warning",
    )
    return redirect(url_for("system_health"))


def _download_backup(filename):
    import app as m

    safe_name = secure_filename(filename)
    backup_dir = os.path.abspath(m.backup_manager.backup_dir)
    target = os.path.abspath(os.path.join(backup_dir, safe_name))
    if not target.startswith(backup_dir + os.sep) or not os.path.isfile(target):
        abort(404)
    m._audit("BACKUP_DOWNLOADED", target=safe_name)
    return send_from_directory(backup_dir, safe_name, as_attachment=True)


def _create_user():
    import app as m

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    role = request.form.get("role", m.ROLE_VIEWER).strip()

    if len(username) < 3:
        flash("Username must be at least 3 characters.", "danger")
        return redirect(url_for("system_health"))
    if role not in m.VALID_ROLES:
        flash("Invalid role selected.", "danger")
        return redirect(url_for("system_health"))

    strong_ok, msg = m._validate_password_strength(password)
    if not strong_ok:
        flash(msg, "danger")
        return redirect(url_for("system_health"))

    try:
        with m.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO app_users (username, password_hash, role, must_change_password)
                VALUES (?, ?, ?, 1)
                """,
                (username, generate_password_hash(password), role),
            )
        m._audit("USER_CREATED", target=username, details=f"role={role}, force_password_change=True")
        flash(f"User '{username}' ({role}) created. Password change will be required on first login.", "success")
    except Exception as exc:
        m._audit("USER_CREATE_ERROR", target=username, details=str(exc), status="FAILED")
        flash(f"Could not create user: {exc}", "danger")

    return redirect(url_for("system_health"))


def _reset_user_password(user_id):
    import app as m

    temp_password = request.form.get("temp_password", "")
    strong_ok, msg = m._validate_password_strength(temp_password)
    if not strong_ok:
        flash(msg, "danger")
        return redirect(url_for("system_health"))

    with m.db.get_connection() as conn:
        user = conn.execute("SELECT username FROM app_users WHERE id = ?", (user_id,)).fetchone()
        if not user:
            flash("User not found.", "warning")
            return redirect(url_for("system_health"))
        conn.execute(
            "UPDATE app_users SET password_hash = ?, must_change_password = 1, "
            "session_version = COALESCE(session_version, 1) + 1 WHERE id = ?",
            (generate_password_hash(temp_password), user_id),
        )

    m._audit("USER_PASSWORD_RESET", target=user["username"], details="Forced change on next login")
    flash(f"Temporary password set for '{user['username']}'. Password change will be required on next login.", "success")
    return redirect(url_for("system_health"))


def _active_admin_count(m, conn, exclude_user_id=None):
    sql = "SELECT COUNT(*) FROM app_users WHERE role = ? AND COALESCE(is_active, 1) = 1"
    params = [m.ROLE_ADMIN]
    if exclude_user_id is not None:
        sql += " AND id != ?"
        params.append(int(exclude_user_id))
    return conn.execute(sql, params).fetchone()[0]


def _update_user_role(user_id):
    import app as m

    new_role = (request.form.get("role") or "").strip()
    if new_role not in m.VALID_ROLES:
        flash("Invalid role selected.", "danger")
        return redirect(url_for("system_health"))

    with m.db.get_connection() as conn:
        user = conn.execute("SELECT id, username, role FROM app_users WHERE id = ?", (user_id,)).fetchone()
        if not user:
            flash("User not found.", "warning")
            return redirect(url_for("system_health"))
        if user["role"] == m.ROLE_ADMIN and new_role != m.ROLE_ADMIN and _active_admin_count(m, conn, exclude_user_id=user_id) == 0:
            flash("Cannot demote the last active Administrator account.", "danger")
            return redirect(url_for("system_health"))
        conn.execute(
            "UPDATE app_users SET role = ?, session_version = COALESCE(session_version, 1) + 1 WHERE id = ?",
            (new_role, user_id),
        )
        new_sv_row = conn.execute("SELECT session_version FROM app_users WHERE id = ?", (user_id,)).fetchone()
        new_sv = int(new_sv_row["session_version"]) if new_sv_row else 1

    if int(session.get("user_id", -1)) == int(user_id):
        session["role"] = new_role
        session["sv"] = new_sv
    m._audit("USER_ROLE_UPDATED", target=user["username"], details=f"role={user['role']} -> {new_role}")
    flash(f"Updated role for '{user['username']}' to {new_role}.", "success")
    return redirect(url_for("system_health"))


def _toggle_user_active(user_id):
    import app as m

    with m.db.get_connection() as conn:
        user = conn.execute(
            "SELECT id, username, role, COALESCE(is_active, 1) AS is_active FROM app_users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if not user:
            flash("User not found.", "warning")
            return redirect(url_for("system_health"))

        new_state = 0 if int(user["is_active"]) == 1 else 1
        if new_state == 0 and user["role"] == m.ROLE_ADMIN and _active_admin_count(m, conn, exclude_user_id=user_id) == 0:
            flash("Cannot deactivate the last active Administrator account.", "danger")
            return redirect(url_for("system_health"))
        conn.execute(
            "UPDATE app_users SET is_active = ?, session_version = COALESCE(session_version, 1) + 1 WHERE id = ?",
            (new_state, user_id),
        )

    m._audit("USER_STATUS_UPDATED", target=user["username"], details=f"is_active={new_state}")
    flash(f"User '{user['username']}' {'activated' if new_state == 1 else 'deactivated'}.", "info")
    return redirect(url_for("system_health"))


def _delete_user_account(user_id):
    import app as m

    with m.db.get_connection() as conn:
        user = conn.execute("SELECT id, username, role FROM app_users WHERE id = ?", (user_id,)).fetchone()
        if not user:
            flash("User not found.", "warning")
            return redirect(url_for("system_health"))
        if int(session.get("user_id", -1)) == int(user_id):
            flash("You cannot delete your own active session account.", "warning")
            return redirect(url_for("system_health"))
        if user["role"] == m.ROLE_ADMIN and _active_admin_count(m, conn, exclude_user_id=user_id) == 0:
            flash("Cannot delete the last active Administrator account.", "danger")
            return redirect(url_for("system_health"))
        conn.execute("DELETE FROM app_users WHERE id = ?", (user_id,))

    m._audit("USER_DELETED", target=user["username"], details=f"Deleted role={user['role']}")
    flash(f"Deleted user account '{user['username']}'.", "info")
    return redirect(url_for("system_health"))


def _export_audit_logs():
    import app as m

    logs = m.db.get_audit_logs(limit=1000)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Date", "Time", "Username", "Role", "Action", "Target", "Status", "IP Address", "Details"])
    for row in logs:
        writer.writerow([
            row.get("id", ""),
            row.get("date", ""),
            row.get("time", ""),
            row.get("username", ""),
            row.get("role", ""),
            row.get("action", ""),
            row.get("target", ""),
            row.get("status", ""),
            row.get("ip_address", ""),
            row.get("details", ""),
        ])
    m._audit("AUDIT_LOGS_EXPORTED", details=f"Exported {len(logs)} audit entries")
    mem = io.BytesIO(output.getvalue().encode("utf-8"))
    return send_file(
        mem,
        as_attachment=True,
        download_name=f"audit_logs_{datetime.now().strftime('%Y%m%d')}.csv",
        mimetype="text/csv",
    )


def register_system_routes(app, csrf, limiter, login_required, role_required, role_admin, role_security):
    admin = (role_admin,)
    ops = (role_admin, role_security)
    routes = [
        ("/health", "health", health, {"auth": False}),
        ("/api/health/gpu", "api_health_gpu", _api_health_gpu, {"roles": ops}),
        ("/api/edge/snapshot", "edge_snapshot_upload", _edge_snapshot_upload, {"auth": False, "csrf_exempt": True, "limit": "120/minute", "methods": ("POST",)}),
        ("/api/edge/sync", "edge_sync", _edge_sync, {"auth": False, "csrf_exempt": True, "limit": "120/minute", "methods": ("POST",)}),
        ("/system-health", "system_health", _system_health_view, {"roles": ops}),
        ("/system-health/backup-now", "trigger_backup", _trigger_backup, {"roles": admin, "methods": ("POST",)}),
        ("/system-health/backup-drill", "trigger_backup_drill", _trigger_backup_drill, {"roles": admin, "methods": ("POST",)}),
        ("/system-health/integrity-audit", "run_integrity_audit", _run_integrity_audit, {"roles": admin, "methods": ("POST",)}),
        ("/system-health/data-cleanse", "full_data_cleanse", _full_data_cleanse, {"roles": admin, "methods": ("POST",)}),
        ("/system-health/restore", "restore_backup", _restore_backup, {"roles": admin, "methods": ("POST",)}),
        ("/system-health/backup/<filename>/download", "download_backup", _download_backup, {"roles": admin}),
        ("/system-health/users/create", "create_user", _create_user, {"roles": admin, "methods": ("POST",)}),
        ("/system-health/users/<int:user_id>/reset-password", "reset_user_password", _reset_user_password, {"roles": admin, "methods": ("POST",)}),
        ("/system-health/users/<int:user_id>/role", "update_user_role", _update_user_role, {"roles": admin, "methods": ("POST",)}),
        ("/system-health/users/<int:user_id>/toggle-active", "toggle_user_active", _toggle_user_active, {"roles": admin, "methods": ("POST",)}),
        ("/system-health/users/<int:user_id>/delete", "delete_user_account", _delete_user_account, {"roles": admin, "methods": ("POST",)}),
        ("/system-health/audit-logs/export", "export_audit_logs", _export_audit_logs, {"roles": admin}),
    ]
    bind_routes(app, routes, login_required=login_required, role_required=role_required, limiter=limiter, csrf=csrf)
