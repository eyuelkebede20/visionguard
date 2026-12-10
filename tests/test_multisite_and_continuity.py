"""Tests for multi-site daily summaries, attendance provenance, restart checkpoints, and restore safety."""

import os

from database.backup_manager import BackupManager
from database.db_manager import DatabaseManager
from database.db_writer import DbWriter


def test_per_site_summaries_aggregate_and_stale_exclusion(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "multi.db"))
    day = "2026-12-09"
    db.update_daily_summary(10, 8, 6, 3, 2, 1, date_str=day, site_id="north")
    db.update_daily_summary(5, 4, 9, 7, 7, 0, date_str=day, site_id="south")

    rows = db.get_site_daily_summaries(date_str=day)
    assert {r["site_id"] for r in rows} == {"north", "south"}

    # Make the north row stale so it no longer contributes live occupancy.
    with db.get_connection() as conn:
        conn.execute(
            "UPDATE occupancy_daily_summary SET last_updated = ? WHERE date = ? AND site_id = ?",
            ("2020-01-01 00:00:00", day, "north"),
        )

    summary = db.get_daily_summary(date_str=day, fresh_within_sec=60)
    assert summary["date"] == day
    assert summary["site_id"] == "ALL"
    assert summary["total_entries"] == 15
    assert summary["total_exits"] == 12
    assert summary["peak_occupancy"] == 9  # max (lower bound), not sum
    assert summary["current_occupancy"] == 7  # stale north row excluded
    assert summary["known_inside"] == 7
    assert summary["unknown_inside"] == 0

    # Freshness disabled sums every row (used for historical totals).
    full = db.get_daily_summary(date_str=day, fresh_within_sec=None)
    assert full["current_occupancy"] == 10


def test_reset_scope_is_per_site_or_global(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "reset.db"))
    day = "2026-12-09"
    db.update_daily_summary(4, 1, 4, 3, 3, 0, date_str=day, site_id="north")
    db.update_daily_summary(6, 2, 6, 4, 4, 0, date_str=day, site_id="south")
    db.save_occupancy_checkpoint(["Emp001"], site_id="north", date_str=day)

    db.reset_today_counts(date_str=day, site_id="north")
    north = db.get_daily_summary(date_str=day, site_id="north")
    south = db.get_daily_summary(date_str=day, site_id="south")
    assert north["current_occupancy"] == 0
    assert south["current_occupancy"] == 4
    assert db.get_occupancy_checkpoint(site_id="north", date_str=day) is None

    db.reset_today_counts(date_str=day)
    assert db.get_daily_summary(date_str=day, site_id="north")["current_occupancy"] == 0
    assert db.get_daily_summary(date_str=day, site_id="south")["current_occupancy"] == 0


def test_attendance_provenance_keeps_global_dedupe_and_read_collapses_duplicates(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "att.db"))
    day = "2026-12-09"

    created, _ = db.mark_attendance("Emp010", date_str=day, time_str="08:00:00", site_id="north")
    assert created is True
    created_again, _ = db.mark_attendance("Emp010", date_str=day, time_str="09:00:00", site_id="south")
    assert created_again is False  # product rule stays global per (employee, date)

    # A defensive duplicate row (e.g. from an older sync) must collapse on read.
    with db.get_connection() as conn:
        conn.execute(
            "INSERT INTO attendance (employee_id, date, time, site_id) VALUES (?, ?, ?, ?)",
            ("Emp010", day, "07:00:00", "south"),
        )

    records = db.get_attendance_records(date_str=day)
    emp_rows = [r for r in records if r["employee_id"] == "Emp010"]
    assert len(emp_rows) == 1
    assert emp_rows[0]["time"] == "08:00:00"
    assert emp_rows[0]["site_id"] == "north"


def test_coordinator_checkpoint_survives_restart_and_reentry_is_idempotent(tmp_path):
    from camera_engine.coordinator import OccupancyCoordinator

    db = DatabaseManager(db_path=str(tmp_path / "coord.db"))
    db.save_occupancy_checkpoint(["Emp001", "Emp002"], unknown_inside=1, site_id="local")

    coord = OccupancyCoordinator(db=db, db_writer=None, capacity_limit=20)
    m = coord.get_metrics()
    assert (m["known_inside"], m["unknown_inside"], m["current_occupancy"]) == (2, 1, 3)

    # Re-detecting an already-inside person must not double-count.
    ev = coord.handle_entry("cam_0", "Front", "entry_exit", 11, "KNOWN", "Emp001", "Alice", 40.0)
    assert ev["duplicate_anomaly"] is True
    assert coord.get_metrics()["current_occupancy"] == 3

    coord.handle_entry("cam_0", "Front", "entry_exit", 12, "KNOWN", "Emp003", "Carol", 40.0)
    assert coord.get_metrics()["current_occupancy"] == 4

    # A new process must reload the same identity set from the checkpoint.
    restarted = OccupancyCoordinator(db=db, db_writer=None, capacity_limit=20)
    rm = restarted.get_metrics()
    assert (rm["known_inside"], rm["unknown_inside"], rm["current_occupancy"]) == (3, 1, 4)

    # Exit of a checkpoint-known person decrements exactly once.
    restarted.handle_exit("cam_0", "Front", "entry_exit", 13, "KNOWN", "Emp002", "Bob", 40.0)
    assert restarted.get_metrics()["current_occupancy"] == 3


def test_tracker_checkpoint_survives_restart(tmp_path):
    from occupancy_tracker import OccupancyTracker

    db_path = str(tmp_path / "tracker.db")
    db = DatabaseManager(db_path=db_path)
    db.save_occupancy_checkpoint(["Emp001", "Emp002"], unknown_inside=2, site_id="local")

    tracker = OccupancyTracker(db_path=db_path, enable_face_recognition=False)
    m = tracker.get_metrics()
    assert (m["known_inside"], m["unknown_inside"], m["current_occupancy"]) == (2, 2, 4)


def test_restore_rejects_corrupt_backup_and_leaves_live_db_untouched(tmp_path):
    db_path = str(tmp_path / "live.db")
    backup_dir = str(tmp_path / "backups")
    db = DatabaseManager(db_path=db_path)
    db.register_employee("Original Person", department="ICT", position="Analyst")

    bad_backup = os.path.join(backup_dir, "corrupt.db")
    os.makedirs(backup_dir, exist_ok=True)
    with open(bad_backup, "wb") as f:
        f.write(b"this is not a sqlite database")

    res = BackupManager(db_path=db_path, backup_dir=backup_dir).restore_database(bad_backup)
    assert res["status"] == "FAILED"
    assert len(db.get_all_employees()) == 1
    assert db.get_all_employees()[0]["name"] == "Original Person"


def test_db_writer_stats_and_critical_enqueue(tmp_path):
    writer = DbWriter(db_path=str(tmp_path / "writer.db"), max_queue_size=8)
    writer.start()
    try:
        assert writer.enqueue_critical("record_audit_log", username="t", role="Viewer", action="TEST")
        assert writer.flush(timeout=5.0)
        stats = writer.stats()
        assert stats["queue_max"] == 8
        assert stats["writes_ok"] >= 1
        assert stats["dropped_critical"] == 0
    finally:
        writer.stop()


def test_edge_sync_stores_per_site_rows_and_rejects_bad_dates(isolated_app):
    client = isolated_app.app.test_client()
    headers = {"X-Edge-Api-Key": "test-edge-secret-key"}
    day = "2026-12-09"

    def payload(site, entries, current):
        return {
            "site_id": site,
            "occupancy_events": [
                {
                    "edge_row_id": 1,
                    "track_id": 1,
                    "person_type": "UNKNOWN",
                    "person_id": "UNKNOWN",
                    "person_name": "Unknown",
                    "event_type": "ENTRY",
                    "current_occupancy": current,
                    "date": day,
                    "time": "08:00:00",
                }
            ],
            "daily_summary": {
                "date": day,
                "total_entries": entries,
                "total_exits": 0,
                "peak_occupancy": current,
                "current_occupancy": current,
                "known_inside": 0,
                "unknown_inside": current,
            },
        }

    r1 = client.post("/api/edge/sync", headers=headers, json=payload("north", 2, 2))
    r2 = client.post("/api/edge/sync", headers=headers, json=payload("south", 3, 3))
    assert r1.status_code == 200 and r2.status_code == 200

    rows = isolated_app.db.get_site_daily_summaries(date_str=day)
    assert {r["site_id"] for r in rows} == {"north", "south"}
    agg = isolated_app.db.get_daily_summary(date_str=day)
    assert agg["total_entries"] == 5
    assert agg["current_occupancy"] == 5

    bad = payload("north", 9, 9)
    bad["daily_summary"]["date"] = "not-a-date"
    bad["occupancy_events"][0]["date"] = ""
    bad["occupancy_events"][0]["edge_row_id"] = 99
    rbad = client.post("/api/edge/sync", headers=headers, json=bad)
    assert rbad.status_code == 200
    synced = rbad.get_json()["synced"]
    assert synced["daily_summary_rejected"] == 1
    assert synced["occupancy_events_rejected"] == 1
