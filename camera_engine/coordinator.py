"""
Multi-Camera Occupancy Coordinator
==================================
Maintains thread-safe, identity-based building occupancy across all active cameras,
honoring per-camera role and direction_mode while keeping the invariant:
    current_occupancy == known_inside + unknown_inside
"""

import logging
import threading
import time
from datetime import datetime

log = logging.getLogger("visionguard.coordinator")


class OccupancyCoordinator:
    """Thread-safe global occupancy & attendance coordinator across cameras."""

    def __init__(self, db, db_writer=None, capacity_limit=50, capacity_warning_ratio=0.80,
                 site_id="local"):
        self.db = db
        self.db_writer = db_writer
        self.site_id = str(site_id or "local")
        self.capacity_limit = max(1, int(capacity_limit))
        self.capacity_warning_ratio = float(capacity_warning_ratio)
        self._lock = threading.Lock()

        summary = self.db.get_daily_summary(site_id=self.site_id)
        if not summary or not summary.get("date"):
            summary = self.db.get_daily_summary()
        checkpoint = None
        try:
            checkpoint = self.db.get_occupancy_checkpoint(site_id=self.site_id)
        except Exception:
            checkpoint = None

        self.inside = set()  # Set of known employee_ids currently inside
        self._seeded_known_inside = max(0, int(summary.get("known_inside", 0) or 0))
        self.unknown_inside = max(0, int(summary.get("unknown_inside", 0) or 0))
        if checkpoint:
            # Restart continuity: reload identities instead of relying on the summary seed.
            self.inside = set(checkpoint.get("known_inside") or [])
            self._seeded_known_inside = max(0, int(checkpoint.get("seeded_known", 0) or 0))
            self.unknown_inside = max(0, int(checkpoint.get("unknown_inside", 0) or 0))
            log.info(
                "Occupancy checkpoint restored: known=%d seeded=%d unknown=%d",
                len(self.inside), self._seeded_known_inside, self.unknown_inside,
            )
        self.total_entries = max(0, int(summary.get("total_entries", 0) or 0))
        self.total_exits = max(0, int(summary.get("total_exits", 0) or 0))
        self.peak_occupancy = max(0, int(summary.get("peak_occupancy", 0) or 0))
        self._last_capacity_alert_occ = -1

        # One-shot reconciliation of the unmatched unknown count against live camera tracks.
        self._live_tracks = {}
        self._reconcile_deadline = None
        self._unknown_reconciled = False

    @property
    def known_inside(self):
        return self._seeded_known_inside + len(self.inside)

    @property
    def current_occupancy(self):
        return self.known_inside + self.unknown_inside

    def _enqueue_write(self, method_name, *args, critical=False, **kwargs):
        if self.db_writer is not None:
            if critical and hasattr(self.db_writer, "enqueue_critical"):
                self.db_writer.enqueue_critical(method_name, *args, **kwargs)
            else:
                self.db_writer.enqueue(method_name, *args, **kwargs)
        else:
            getattr(self.db, method_name)(*args, **kwargs)

    def get_metrics(self):
        with self._lock:
            known = self.known_inside
            unknown = self.unknown_inside
            curr = known + unknown
            peak = max(self.peak_occupancy, curr)
            return {
                "current_occupancy": curr,
                "known_inside": known,
                "unknown_inside": unknown,
                "total_entries": self.total_entries,
                "total_exits": self.total_exits,
                "peak_occupancy": peak,
            }

    def reset_counts(self):
        with self._lock:
            self.inside.clear()
            self._seeded_known_inside = 0
            self.unknown_inside = 0
            self.total_entries = 0
            self.total_exits = 0
            self.peak_occupancy = 0
            self._last_capacity_alert_occ = -1
            self._unknown_reconciled = True
        if self.db_writer is not None:
            self.db_writer.enqueue_wait("reset_today_counts", site_id=self.site_id)
        else:
            self.db.reset_today_counts(site_id=self.site_id)

    def _persist_summary_locked(self):
        known = self.known_inside
        unknown = self.unknown_inside
        curr = known + unknown
        self.peak_occupancy = max(self.peak_occupancy, curr)
        self._enqueue_write(
            "update_daily_summary",
            total_entries=self.total_entries,
            total_exits=self.total_exits,
            peak_occupancy=self.peak_occupancy,
            current_occupancy=curr,
            known_inside=known,
            unknown_inside=unknown,
            site_id=self.site_id,
            critical=True,
        )
        self._persist_checkpoint_locked()
        return curr

    def _persist_checkpoint_locked(self):
        """Persist the inside identity set so a restart can rebuild counters exactly."""
        try:
            self._enqueue_write(
                "save_occupancy_checkpoint",
                known_inside=sorted(self.inside),
                seeded_known=self._seeded_known_inside,
                unknown_inside=self.unknown_inside,
                site_id=self.site_id,
                critical=True,
            )
        except Exception:
            log.exception("Failed to persist occupancy checkpoint")

    def report_live_tracks(self, camera_id, inside_tracks):
        """
        Record the tracks a camera currently sees (``[(track_id, person_type, person_id)]``).

        A short while after the first frame, reconcile the *unknown* count against visible
        unknown tracks once. Recognized identities are restored from the checkpoint, not
        from camera visibility, so people temporarily out of view are not dropped.
        """
        now = time.time()
        with self._lock:
            self._live_tracks[str(camera_id)] = (now, list(inside_tracks or []))
            if self._reconcile_deadline is None:
                self._reconcile_deadline = now + 15.0
            if self._unknown_reconciled or now < self._reconcile_deadline:
                return
            live_unknown = 0
            for ts, tracks in self._live_tracks.values():
                if now - ts > 10.0:
                    continue
                live_unknown += sum(1 for _tid, ptype, _pid in tracks if ptype != "KNOWN")
            if live_unknown != self.unknown_inside:
                log.info(
                    "occupancy reconciled: unknown %d -> %d (live tracks)",
                    self.unknown_inside, live_unknown,
                )
                self.unknown_inside = live_unknown
                self._persist_summary_locked()
            self._unknown_reconciled = True

    def handle_entry(self, camera_id, camera_name, role, track_id, person_type, person_id, person_name, confidence):
        """Process an inward crossing according to camera role and identity-set rules."""
        if role == "monitor_only":
            return None

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        is_known = (person_type == "KNOWN" and person_id and person_id != "UNKNOWN")

        if role == "attendance_only":
            if is_known:
                self._enqueue_write("mark_attendance", person_id, camera_id=camera_id)
            return {
                "track_id": track_id,
                "camera_id": camera_id,
                "camera_name": camera_name,
                "event_type": "ENTRY",
                "person_type": person_type,
                "person_id": person_id,
                "person_name": person_name,
                "current_occupancy": self.get_metrics()["current_occupancy"],
                "timestamp": now_str,
            }

        # role == "entry_exit"
        with self._lock:
            if is_known:
                if person_id in self.inside:
                    # Duplicate entry anomaly: do not double-increment occupancy
                    log.info("Duplicate entry anomaly for %s on camera %s", person_id, camera_id)
                    self._enqueue_write(
                        "record_security_alert",
                        alert_type="DUPLICATE_ENTRY",
                        severity="LOW",
                        message=f"Duplicate entry detected for {person_name} ({person_id})",
                        track_id=track_id,
                        details=f"Already marked inside; re-crossed ENTRY on {camera_name} ({camera_id})",
                        camera_id=camera_id,
                        camera_name=camera_name,
                        critical=True,
                    )
                    self._enqueue_write("mark_attendance", person_id, camera_id=camera_id)
                    curr = self.current_occupancy
                    return {
                        "track_id": track_id,
                        "camera_id": camera_id,
                        "camera_name": camera_name,
                        "event_type": "ENTRY",
                        "person_type": person_type,
                        "person_id": person_id,
                        "person_name": person_name,
                        "current_occupancy": curr,
                        "duplicate_anomaly": True,
                        "timestamp": now_str,
                    }
                self.inside.add(person_id)
            else:
                self.unknown_inside += 1

            self.total_entries += 1
            curr = self._persist_summary_locked()

            warn_threshold = max(1, int(self.capacity_limit * self.capacity_warning_ratio))
            if curr >= warn_threshold and curr > self._last_capacity_alert_occ:
                self._last_capacity_alert_occ = curr
                sev = "CRITICAL" if curr > self.capacity_limit else ("HIGH" if curr == self.capacity_limit else "MEDIUM")
                self._enqueue_write(
                    "record_security_alert",
                    alert_type="CAPACITY_WARNING",
                    severity=sev,
                    message=f"Occupancy threshold alert: {curr}/{self.capacity_limit}",
                    track_id=track_id,
                    details=f"Triggered on {camera_name} ({camera_id}): {curr}/{self.capacity_limit}",
                    camera_id=camera_id,
                    camera_name=camera_name,
                    critical=True,
                )

            self._enqueue_write(
                "record_occupancy_event",
                track_id=track_id,
                person_type=person_type,
                person_id=person_id,
                person_name=person_name,
                event_type="ENTRY",
                current_occupancy=curr,
                confidence=confidence,
                camera_id=camera_id,
                camera_name=camera_name,
                critical=True,
            )

        return {
            "track_id": track_id,
            "camera_id": camera_id,
            "camera_name": camera_name,
            "event_type": "ENTRY",
            "person_type": person_type,
            "person_id": person_id,
            "person_name": person_name,
            "current_occupancy": curr,
            "timestamp": now_str,
        }

    def handle_exit(self, camera_id, camera_name, role, track_id, person_type, person_id, person_name, confidence):
        """Process an outward crossing according to camera role and zero-floor invariants."""
        if role != "entry_exit":
            return None

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        is_known = (person_type == "KNOWN" and person_id and person_id != "UNKNOWN")

        with self._lock:
            if is_known:
                if person_id in self.inside:
                    self.inside.discard(person_id)
                elif self._seeded_known_inside > 0:
                    self._seeded_known_inside -= 1
                else:
                    log.info("Exit recorded for %s not in inside-set (camera %s)", person_id, camera_id)
            else:
                if self.unknown_inside > 0:
                    self.unknown_inside -= 1

            self.total_exits += 1
            curr = self._persist_summary_locked()
            self._enqueue_write(
                "record_occupancy_event",
                track_id=track_id,
                person_type=person_type,
                person_id=person_id,
                person_name=person_name,
                event_type="EXIT",
                current_occupancy=curr,
                confidence=confidence,
                camera_id=camera_id,
                camera_name=camera_name,
                critical=True,
            )

        return {
            "track_id": track_id,
            "camera_id": camera_id,
            "camera_name": camera_name,
            "event_type": "EXIT",
            "person_type": person_type,
            "person_id": person_id,
            "person_name": person_name,
            "current_occupancy": curr,
            "timestamp": now_str,
        }

    def upgrade_identity(self, camera_id, track_id, person_id, person_name, confidence):
        """Upgrade a previously UNKNOWN inside track to KNOWN after multi-frame voting."""
        if not person_id or person_id == "UNKNOWN":
            return
        with self._lock:
            if self.unknown_inside > 0:
                self.unknown_inside -= 1
            if person_id not in self.inside:
                self.inside.add(person_id)
            self._persist_summary_locked()
        self._enqueue_write(
            "upgrade_entry_event_identity",
            track_id=track_id,
            person_id=person_id,
            person_name=person_name,
            confidence=confidence,
            camera_id=camera_id,
        )
