"""Security alerts, snapshot clustering review, and snapshot serving blueprint."""

import os

from flask import (
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)

from blueprints import bind_routes
from database.db_manager import DuplicatePersonError
from utils.snapshot_clusters import (
    cluster_active_identity_alerts,
    extra_photo_paths,
    group_active_non_photo_alerts,
    is_identity_alert,
)


def _security_alerts_view():
    import app as m

    alerts = m.db.get_security_alerts(limit=300)
    raw_pending = m.db.get_pending_snapshots(status="ALL")
    pending_snapshots = []
    pending_url_by_track_date = {}
    for snap in raw_pending[:100]:
        s_item = dict(snap)
        s_url = m._build_snapshot_url(s_item.get("snapshot_path"))
        s_item["snapshot_url"] = s_url
        pending_snapshots.append(s_item)
        if s_url and s_item.get("track_id") is not None and s_item.get("date"):
            tkey = (str(s_item.get("track_id")), str(s_item.get("date")))
            pending_url_by_track_date.setdefault(tkey, (s_url, s_item.get("snapshot_path")))

    enriched_alerts = []
    stats = {"unknown_person": 0, "camera_offline": 0, "multiple_id": 0, "spoof_attempt": 0, "active": 0}

    for alert in alerts:
        item = dict(alert)
        snap_path = item.get("snapshot_path")
        snap_url = m._build_snapshot_url(snap_path)
        if not snap_url and item.get("track_id") is not None and item.get("date"):
            fallback = pending_url_by_track_date.get((str(item.get("track_id")), str(item.get("date"))))
            if fallback:
                snap_url, snap_path = fallback
                item["snapshot_path"] = snap_path
        item["snapshot_url"] = snap_url
        abs_snap = m._resolve_snapshot_file_path(snap_path) if snap_url else None
        item["extra_count"] = len(extra_photo_paths(abs_snap)) if abs_snap else 0
        enriched_alerts.append(item)

        a_type = str(item.get("alert_type", "")).upper()
        if a_type == "UNKNOWN_PERSON":
            stats["unknown_person"] += 1
        elif a_type in ("CAMERA_OFFLINE", "CAMERA_OFFLINE_REMINDER", "CAMERA_FROZEN"):
            stats["camera_offline"] += 1
        elif "MULTIPLE" in a_type:
            stats["multiple_id"] += 1
        elif "SPOOF" in a_type:
            stats["spoof_attempt"] += 1
        if str(item.get("status", "")).upper() == "ACTIVE":
            stats["active"] += 1

    cluster_rec = None
    try:
        tracker_ref = getattr(m.stream_manager, "_get_tracker", lambda: None)()
        if tracker_ref is not None and getattr(tracker_ref, "staged_recognizer", None) is not None:
            cluster_rec = tracker_ref.staged_recognizer
        elif str(m.SETTINGS.get("recognition", {}).get("backend", "lbph")).lower() in ("sface", "arcface_onnx"):
            cluster_rec = m._get_shared_face_recognizer()
    except Exception as exc:
        m.app.logger.debug("Cluster recognizer init fallback: %s", exc)
        cluster_rec = None

    active_alerts = []
    for a in m.db.get_security_alerts(status="ACTIVE", limit=500):
        ad = dict(a)
        sp = ad.get("snapshot_path")
        su = m._build_snapshot_url(sp)
        if not su and ad.get("track_id") is not None and ad.get("date"):
            fallback = pending_url_by_track_date.get((str(ad.get("track_id")), str(ad.get("date"))))
            if fallback:
                su, sp = fallback
                ad["snapshot_path"] = sp
        ad["snapshot_url"] = su
        active_alerts.append(ad)

    alert_clusters, grouped_alert_ids = cluster_active_identity_alerts(
        alerts=active_alerts,
        pending_snapshots=pending_snapshots,
        resolve_path_fn=m._resolve_snapshot_file_path,
        build_url_fn=m._build_snapshot_url,
        recognizer=cluster_rec,
    )
    non_photo_groups = group_active_non_photo_alerts(active_alerts, grouped_alert_ids)
    suggestion_by_alert_id = {}
    for grp in alert_clusters:
        if grp.get("suggestion"):
            grp["suggestion"]["score_pct"] = m._to_confidence_pct(
                grp["suggestion"].get("similarity", 0.0), "KNOWN"
            )
            for cap in grp.get("captures", []):
                suggestion_by_alert_id[cap.get("alert_id")] = grp["suggestion"]

    for item in enriched_alerts:
        sugg = suggestion_by_alert_id.get(item.get("id"))
        if sugg:
            item["suggested_emp_id"] = sugg.get("employee_id", "")
            item["suggested_emp_name"] = sugg.get("name", "")
            item["suggested_score_pct"] = sugg.get("score_pct", 0)

    return render_template(
        "security_alerts.html",
        alerts=enriched_alerts,
        pending_snapshots=pending_snapshots,
        alert_clusters=alert_clusters,
        non_photo_groups=non_photo_groups,
        grouped_alert_ids=grouped_alert_ids,
        employees=m.db.get_all_employees(),
        next_employee_id=m.db.generate_next_employee_id(),
        alert_stats=stats,
        cameras=m.stream_manager.get_camera_list(),
    )


def _resolve_pending_snapshot_route(snapshot_id):
    import app as m

    new_status = (request.form.get("status") or "REVIEWED").strip().upper()
    if new_status not in ("REVIEWED", "DISMISSED", "ENROLLED"):
        new_status = "REVIEWED"
    m.db.resolve_pending_snapshot(snapshot_id, new_status=new_status)
    m._audit("PENDING_SNAPSHOT_RESOLVED", target=f"snapshot#{snapshot_id}", details=f"status={new_status}")
    flash(f"Pending snapshot #{snapshot_id} marked as {new_status}.", "info")
    return redirect(url_for("security_alerts"))


def _enroll_pending_snapshot(snapshot_id):
    import app as m

    snaps = [s for s in m.db.get_pending_snapshots(status="ALL") if int(s["id"]) == int(snapshot_id)]
    if not snaps:
        flash("Pending snapshot not found.", "warning")
        return redirect(url_for("security_alerts"))

    snap = snaps[0]
    abs_snap = m._resolve_snapshot_file_path(snap.get("snapshot_path"))
    if not abs_snap:
        flash("Snapshot image file no longer exists on disk.", "danger")
        return redirect(url_for("security_alerts"))

    try:
        emp, copied_photo, ok, msg = m._assign_snapshot_to_employee(
            abs_snap=abs_snap,
            form_data=request.form,
            file_tag=f"snapshot_{snapshot_id}",
        )
    except (DuplicatePersonError, ValueError, LookupError) as exc:
        flash(str(exc), "warning")
        return redirect(url_for("security_alerts"))

    actor = session.get("username", "Security Admin")
    note = f"Approved & assigned to {emp['name']} ({emp['employee_id']})"
    m.db.mark_alert_and_snapshot_assigned(
        snapshot_id=snapshot_id,
        snapshot_path=snap.get("snapshot_path"),
        acknowledged_by=actor,
        assignment_note=note,
    )
    m._audit(
        "PENDING_SNAPSHOT_ENROLLED",
        target=emp["employee_id"],
        details=f"snapshot#{snapshot_id}, name={emp['name']}, photo_saved={copied_photo}, retrained={ok}",
    )
    flash(
        f"Assigned snapshot #{snapshot_id} to {emp['name']} ({emp['employee_id']})"
        + (" and retrained recognizer." if (copied_photo and ok) else (f" (training note: {msg})." if copied_photo else ".")),
        "success" if (not copied_photo or ok) else "warning",
    )
    return redirect(url_for("security_alerts"))


def _approve_and_assign_alert(alert_id):
    import app as m

    alert = m.db.get_security_alert(alert_id)
    if not alert:
        flash("Alert not found.", "warning")
        return redirect(url_for("security_alerts"))

    abs_snap = m._resolve_snapshot_file_path(alert.get("snapshot_path"))
    try:
        emp, copied_photo, ok, msg = m._assign_snapshot_to_employee(
            abs_snap=abs_snap,
            form_data=request.form,
            file_tag=f"alert_{alert_id}",
        )
    except (DuplicatePersonError, ValueError, LookupError) as exc:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": False, "error": str(exc)}), 400
        flash(str(exc), "warning")
        return redirect(url_for("security_alerts"))

    actor = session.get("username", "Security Admin")
    note = f"Approved & assigned to {emp['name']} ({emp['employee_id']})"
    m.db.mark_alert_and_snapshot_assigned(
        alert_id=alert_id,
        snapshot_path=alert.get("snapshot_path"),
        acknowledged_by=actor,
        assignment_note=note,
    )
    if alert.get("track_id") is not None:
        try:
            m.db.upgrade_entry_event_identity(
                track_id=alert["track_id"],
                person_id=emp["employee_id"],
                person_name=emp["name"],
                date_str=alert.get("date"),
                camera_id=alert.get("camera_id"),
            )
        except Exception as exc:
            m.app.logger.warning("Failed to upgrade entry event identity for alert #%s: %s", alert_id, exc)

    m._audit(
        "ALERT_APPROVED_AND_ASSIGNED",
        target=f"alert#{alert_id}",
        details=f"employee={emp['employee_id']}, name={emp['name']}, photo_saved={copied_photo}, retrained={ok}",
    )

    msg_text = (
        f"Alert #{alert_id} approved & assigned to {emp['name']} ({emp['employee_id']})"
        + (" and retrained recognizer." if (copied_photo and ok) else (f" (training note: {msg})." if copied_photo else "."))
    )
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"ok": True, "status": "ACKNOWLEDGED", "employee_id": emp["employee_id"], "message": msg_text}), 200
    flash(msg_text, "success" if (not copied_photo or ok) else "warning")
    return redirect(url_for("security_alerts"))


def _acknowledge_alert(alert_id):
    import app as m

    actor = session.get("username", "Security Admin")
    updated = m.db.acknowledge_security_alert(alert_id, acknowledged_by=actor)
    m._audit(
        "ALERT_ACKNOWLEDGED",
        target=f"alert#{alert_id}",
        status="SUCCESS" if updated else "FAILED",
    )
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"ok": bool(updated), "status": "ACKNOWLEDGED"}), (200 if updated else 404)
    flash("Security alert acknowledged." if updated else "Alert not found.", "success" if updated else "warning")
    return redirect(url_for("security_alerts"))


def _dismiss_alert(alert_id):
    import app as m

    actor = session.get("username", "Security Admin")
    updated = m.db.dismiss_security_alert(alert_id, acknowledged_by=actor)
    m._audit(
        "ALERT_DISMISSED",
        target=f"alert#{alert_id}",
        status="SUCCESS" if updated else "FAILED",
    )
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"ok": bool(updated), "status": "DISMISSED"}), (200 if updated else 404)
    flash("Security alert dismissed." if updated else "Alert not found.", "info" if updated else "warning")
    return redirect(url_for("security_alerts"))


def _parse_alert_ids(raw_ids):
    """Return unique integer alert ids from a list (or single comma-separated string), ignoring junk."""
    if not isinstance(raw_ids, list):
        return []
    if len(raw_ids) == 1 and "," in str(raw_ids[0]):
        raw_ids = str(raw_ids[0]).split(",")
    alert_ids = []
    for x in raw_ids:
        try:
            aid = int(x)
        except (TypeError, ValueError):
            continue
        if aid not in alert_ids:
            alert_ids.append(aid)
    return alert_ids


def _dismiss_pending_snapshots(m, snapshot_paths):
    wanted = {str(p).strip() for p in snapshot_paths if p}
    if not wanted:
        return
    for s in m.db.get_pending_snapshots(status="PENDING"):
        if str(s.get("snapshot_path") or "").strip() in wanted:
            m.db.resolve_pending_snapshot(s["id"], new_status="DISMISSED")


def _bulk_approve_assign_alerts():
    import app as m

    payload = request.get_json(silent=True) or {}
    form_data = payload or request.form
    alert_ids = _parse_alert_ids(payload.get("alert_ids") if payload else request.form.getlist("alert_ids"))
    if not alert_ids:
        return jsonify({"ok": False, "error": "Select at least one photo/alert to approve and assign."}), 400

    # Validate before creating anyone, so a stale page cannot leave an orphan employee behind
    # or resurrect photos an operator already dismissed.
    alerts = [al for al in (m.db.get_security_alert(aid) for aid in alert_ids) if al and is_identity_alert(al)]
    if not alerts:
        return jsonify({"ok": False, "error": "Those alerts were already resolved. Reload the page."}), 409

    snapshots = {al["id"]: m._resolve_snapshot_file_path(al.get("snapshot_path")) for al in alerts}
    if any(snapshots.values()):
        ok_store, store_err = m._check_persistent_biometric_storage()
        if not ok_store:
            return jsonify({"ok": False, "error": store_err}), 400

    try:
        target_emp, _, _, _ = m._assign_snapshot_to_employee(abs_snap=None, form_data=form_data, file_tag="bulk")
    except (DuplicatePersonError, ValueError, LookupError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    actor = session.get("username", "Security Admin")
    emp_id = target_emp["employee_id"]
    emp_name = target_emp["name"]
    dest_dir = os.path.join(m.get_face_database_dir(), emp_id)

    seen_paths = set()
    saved_photos = 0
    skipped_no_face = 0
    resolved_count = 0
    note = f"Bulk approved & assigned ({len(alerts)} alerts) to {emp_name} ({emp_id})"

    # Primary photo of every alert first, then the extra angles, so no alert is crowded out by the cap.
    photos = [(al["id"], snapshots[al["id"]]) for al in alerts if snapshots[al["id"]]]
    photos += [(aid, extra) for aid, primary in list(photos) for extra in extra_photo_paths(primary)]
    for number, (aid, path) in enumerate(photos):
        if saved_photos >= 15:
            break
        if path in seen_paths:
            continue
        seen_paths.add(path)
        if m._save_snapshot_face_for_training(path, dest_dir, file_tag=f"bulk_{aid}_{number}", require_face=True):
            saved_photos += 1
        else:
            skipped_no_face += 1

    for al in alerts:
        aid = al["id"]
        if m.db.mark_alert_and_snapshot_assigned(
            alert_id=aid,
            snapshot_path=al.get("snapshot_path"),
            acknowledged_by=actor,
            assignment_note=note,
        ):
            resolved_count += 1

        if al.get("track_id") is not None:
            try:
                m.db.upgrade_entry_event_identity(
                    track_id=al["track_id"],
                    person_id=emp_id,
                    person_name=emp_name,
                    date_str=al.get("date"),
                    camera_id=al.get("camera_id"),
                )
            except Exception as exc:
                m.app.logger.warning("Failed to upgrade entry event identity for bulk alert #%s: %s", aid, exc)

    retrain_ok, retrain_msg = (True, "")
    if saved_photos > 0:
        if hasattr(m.db, "record_employee_consent"):
            m.db.record_employee_consent(emp_id)
        retrain_ok, retrain_msg = m._safe_retrain_face_model()

    m._audit(
        "ALERTS_BULK_APPROVED_ASSIGNED",
        target=emp_id,
        details=f"alerts={resolved_count}, photos_saved={saved_photos}, no_face={skipped_no_face}, retrained={retrain_ok}",
    )
    message = f"Bulk approved {resolved_count} alert(s) -> {emp_name} ({emp_id}) with {saved_photos} face sample(s)"
    if skipped_no_face:
        message += f", {skipped_no_face} photo(s) without a clear face not used for training"
    if not retrain_ok:
        message += f" ({retrain_msg})"
    return jsonify({
        "ok": True,
        "employee_id": emp_id,
        "name": emp_name,
        "resolved_count": resolved_count,
        "saved_photos": saved_photos,
        "skipped_no_face": skipped_no_face,
        "retrain_ok": retrain_ok,
        "message": message + ".",
    })


def _remove_snapshot_from_cluster():
    import app as m

    payload = request.get_json(silent=True) or request.form
    try:
        alert_id = int(payload.get("alert_id"))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Invalid alert_id."}), 400

    al = m.db.get_security_alert(alert_id)
    if not al:
        return jsonify({"ok": False, "error": "Alert not found."}), 404

    actor = session.get("username", "Security Admin")
    snap_rel = al.get("snapshot_path")

    # Removing one extra angle leaves the alert and its other photos alone.
    extra_name = str(payload.get("extra_file") or "")
    if extra_name:
        match = [p for p in extra_photo_paths(m._resolve_snapshot_file_path(snap_rel)) if os.path.basename(p) == extra_name]
        if not match:
            return jsonify({"ok": False, "error": "Photo not found."}), 404
        os.remove(match[0])
        m._audit("CLUSTER_SNAPSHOT_REMOVED", target=f"alert#{alert_id}", details=f"extra={extra_name}")
        return jsonify({"ok": True, "alert_id": alert_id, "deleted_file": True})

    m.db.dismiss_security_alert(alert_id, acknowledged_by=actor)

    _dismiss_pending_snapshots(m, [snap_rel])

    deleted_file = False
    abs_snap = m._resolve_snapshot_file_path(snap_rel)
    if abs_snap and os.path.isfile(abs_snap):
        still_active_ref = any(
            a.get("snapshot_path") == snap_rel and str(a.get("status", "")).upper() == "ACTIVE"
            for a in m.db.get_security_alerts(status="ACTIVE", limit=500)
        )
        still_enrolled_ref = any(
            s.get("snapshot_path") == snap_rel and str(s.get("status", "")).upper() == "ENROLLED"
            for s in m.db.get_pending_snapshots(status="ENROLLED")
        )
        if not still_active_ref and not still_enrolled_ref:
            try:
                for extra in extra_photo_paths(abs_snap):
                    os.remove(extra)
                os.remove(abs_snap)
                deleted_file = True
            except OSError as exc:
                m.app.logger.debug("Could not delete orphan snapshot %s: %s", abs_snap, exc)

    m._audit(
        "CLUSTER_SNAPSHOT_REMOVED",
        target=f"alert#{alert_id}",
        details=f"deleted_file={deleted_file}",
    )
    return jsonify({"ok": True, "alert_id": alert_id, "deleted_file": deleted_file})


def _bulk_dismiss_alerts():
    import app as m

    payload = request.get_json(silent=True) or {}
    actor = session.get("username", "Security Admin")
    dismissed = 0
    paths = []
    for aid in _parse_alert_ids(payload.get("alert_ids")):
        al = m.db.get_security_alert(aid)
        # Leave already-resolved alerts alone so their assignment history is not overwritten.
        if not al or str(al.get("status", "")).upper() != "ACTIVE":
            continue
        if m.db.dismiss_security_alert(aid, acknowledged_by=actor):
            dismissed += 1
            paths.append(al.get("snapshot_path"))
    _dismiss_pending_snapshots(m, paths)
    m._audit("ALERTS_BULK_DISMISSED", target="cluster", details=f"dismissed={dismissed}")
    return jsonify({"ok": True, "dismissed_count": dismissed})


def _bulk_acknowledge_alerts():
    import app as m

    payload = request.get_json(silent=True) or {}
    actor = session.get("username", "Security Admin")
    acked = 0
    for aid in _parse_alert_ids(payload.get("alert_ids")):
        al = m.db.get_security_alert(aid)
        if not al or str(al.get("status", "")).upper() != "ACTIVE":
            continue
        if m.db.acknowledge_security_alert(aid, acknowledged_by=actor):
            acked += 1
    m._audit("ALERTS_BULK_ACKNOWLEDGED", target="cluster", details=f"acknowledged={acked}")
    return jsonify({"ok": True, "acknowledged_count": acked})


def _serve_snapshot(filename):
    import app as m

    snap_dir = os.path.abspath(os.path.join(m.PROJECT_ROOT, "reports", "pending_snapshots"))
    target = os.path.abspath(os.path.join(snap_dir, filename))
    if not target.startswith(snap_dir + os.sep) or not os.path.isfile(target):
        abort(404)
    rel = os.path.relpath(target, snap_dir)
    return send_from_directory(snap_dir, rel)


def register_alerts_routes(app, login_required, role_required, role_admin, role_security):
    ops = (role_admin, role_security)
    routes = [
        ("/security-alerts", "security_alerts", _security_alerts_view, {}),
        ("/security-alerts/pending/<int:snapshot_id>/resolve", "resolve_pending_snapshot_route", _resolve_pending_snapshot_route, {"roles": ops, "methods": ("POST",)}),
        ("/security-alerts/pending/<int:snapshot_id>/enroll", "enroll_pending_snapshot", _enroll_pending_snapshot, {"roles": ops, "methods": ("POST",)}),
        ("/security-alerts/<int:alert_id>/approve-assign", "approve_and_assign_alert", _approve_and_assign_alert, {"roles": ops, "methods": ("POST",)}),
        ("/security-alerts/<int:alert_id>/acknowledge", "acknowledge_alert", _acknowledge_alert, {"roles": ops, "methods": ("POST",)}),
        ("/security-alerts/<int:alert_id>/dismiss", "dismiss_alert", _dismiss_alert, {"roles": ops, "methods": ("POST",)}),
        ("/security-alerts/bulk-approve-assign", "bulk_approve_assign_alerts", _bulk_approve_assign_alerts, {"roles": ops, "methods": ("POST",)}),
        ("/security-alerts/snapshot/remove", "remove_snapshot_from_cluster", _remove_snapshot_from_cluster, {"roles": ops, "methods": ("POST",)}),
        ("/security-alerts/bulk-dismiss", "bulk_dismiss_alerts", _bulk_dismiss_alerts, {"roles": ops, "methods": ("POST",)}),
        ("/security-alerts/bulk-acknowledge", "bulk_acknowledge_alerts", _bulk_acknowledge_alerts, {"roles": ops, "methods": ("POST",)}),
        ("/snapshots/<path:filename>", "serve_snapshot", _serve_snapshot, {}),
    ]
    bind_routes(app, routes, login_required=login_required, role_required=role_required)
