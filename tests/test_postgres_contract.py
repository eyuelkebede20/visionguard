"""PostgreSQL contract tests (run in CI against a service container, skipped without DATABASE_URL_TEST)."""

import os

import pytest

from database.db_manager import DatabaseManager

CLEAN_TABLES = (
    "attendance, occupancy_events, occupancy_daily_summary, pending_snapshots, "
    "security_alerts, audit_logs, face_embeddings, occupancy_checkpoint, employees"
)


@pytest.fixture()
def pg_db():
    url = os.environ.get("DATABASE_URL_TEST")
    if not url:
        pytest.skip("DATABASE_URL_TEST not set")
    # No db_path: a db_path would override database_url.
    db = DatabaseManager(database_url=url)
    with db.get_connection() as conn:
        conn.execute(f"TRUNCATE TABLE {CLEAN_TABLES} RESTART IDENTITY CASCADE")
    return db


@pytest.mark.postgres
def test_edge_replay_reports_inserted_then_skipped(pg_db):
    kwargs = dict(
        track_id=1,
        person_type="KNOWN",
        person_id="Emp001",
        person_name="Alice",
        event_type="ENTRY",
        current_occupancy=1,
        edge_site_id="north",
        edge_row_id=101,
        date_str="2026-12-09",
        time_str="08:00:00",
    )
    first = pg_db.record_occupancy_event(**kwargs)
    second = pg_db.record_occupancy_event(**kwargs)
    assert first is not None
    assert second is None


@pytest.mark.postgres
def test_per_site_summary_and_attendance_on_postgres(pg_db):
    day = "2026-12-09"
    pg_db.update_daily_summary(2, 0, 2, 2, 0, 2, date_str=day, site_id="north")
    pg_db.update_daily_summary(3, 0, 3, 3, 0, 3, date_str=day, site_id="south")

    rows = pg_db.get_site_daily_summaries(date_str=day)
    assert {r["site_id"] for r in rows} == {"north", "south"}

    aggregate = pg_db.get_daily_summary(date_str=day, fresh_within_sec=None)
    assert aggregate["total_entries"] == 5
    assert aggregate["current_occupancy"] == 5

    created, _ = pg_db.mark_attendance("Emp001", date_str=day, time_str="08:00:00", site_id="north")
    assert created is True
    again, _ = pg_db.mark_attendance("Emp001", date_str=day, time_str="08:05:00", site_id="south")
    assert again is False
    records = [r for r in pg_db.get_attendance_records(date_str=day) if r["employee_id"] == "Emp001"]
    assert len(records) == 1
    assert records[0]["site_id"] == "north"


@pytest.mark.postgres
def test_checkpoint_roundtrip_on_postgres(pg_db):
    day = "2026-12-09"
    pg_db.save_occupancy_checkpoint(["Emp001", "Emp002"], unknown_inside=1, site_id="local", date_str=day)
    restored = pg_db.get_occupancy_checkpoint(site_id="local", date_str=day)
    assert restored is not None
    assert restored["known_inside"] == ["Emp001", "Emp002"]
    assert restored["unknown_inside"] == 1
