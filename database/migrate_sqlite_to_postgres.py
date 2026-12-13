"""
SQLite to PostgreSQL Migration Tool — VisionGuard AI
====================================================
Migrates all operational tables and user accounts from local SQLite
(database/system.db) to a cloud PostgreSQL database (DATABASE_URL),
preserving IDs and resetting PostgreSQL SERIAL sequences.

Usage:
    python database/migrate_sqlite_to_postgres.py --database-url "postgresql://..."
    python database/migrate_sqlite_to_postgres.py --dry-run
"""

import argparse
import logging
import os
import sqlite3
import sys

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from database.db_manager import DatabaseManager, get_database_url, get_db_path

log = logging.getLogger("visionguard.migrate")

TABLE_SPECS = [
    (
        "employees",
        [
            "employee_id",
            "name",
            "department",
            "position",
            "is_active",
            "deleted_at",
            "consent_recorded_at",
            "retention_days",
        ],
        "employee_id",
        False,
    ),
    (
        "attendance",
        ["id", "employee_id", "date", "time", "camera_id", "site_id"],
        "id",
        True,
    ),
    (
        "occupancy_events",
        [
            "id",
            "track_id",
            "person_type",
            "person_id",
            "person_name",
            "event_type",
            "timestamp",
            "date",
            "time",
            "current_occupancy",
            "confidence",
            "edge_site_id",
            "edge_row_id",
            "camera_id",
            "camera_name",
        ],
        "id",
        True,
    ),
    (
        "occupancy_daily_summary",
        [
            "date",
            "site_id",
            "total_entries",
            "total_exits",
            "peak_occupancy",
            "current_occupancy",
            "known_inside",
            "unknown_inside",
            "last_updated",
        ],
        "date, site_id",
        False,
    ),
    (
        "occupancy_checkpoint",
        [
            "site_id",
            "date",
            "known_inside",
            "seeded_known",
            "unknown_inside",
            "last_event_id",
            "updated_at",
        ],
        "site_id, date",
        False,
    ),
    (
        "pending_snapshots",
        ["id", "track_id", "snapshot_path", "status", "date", "time", "timestamp", "camera_id", "camera_name"],
        "id",
        True,
    ),
    (
        "security_alerts",
        [
            "id",
            "alert_type",
            "severity",
            "message",
            "track_id",
            "details",
            "snapshot_path",
            "status",
            "acknowledged_by",
            "acknowledged_at",
            "date",
            "time",
            "timestamp",
            "edge_site_id",
            "edge_row_id",
            "camera_id",
            "camera_name",
        ],
        "id",
        True,
    ),
    (
        "audit_logs",
        [
            "id",
            "username",
            "role",
            "action",
            "target",
            "details",
            "ip_address",
            "status",
            "date",
            "time",
            "timestamp",
        ],
        "id",
        True,
    ),
    (
        "face_embeddings",
        [
            "id",
            "employee_id",
            "model_name",
            "model_version",
            "embedding",
            "dim",
            "quality_score",
            "source_file",
            "created_at",
        ],
        "id",
        True,
    ),
    (
        "app_users",
        [
            "id",
            "username",
            "password_hash",
            "role",
            "must_change_password",
            "last_login",
            "password_updated_at",
            "created_at",
        ],
        "id",
        True,
    ),
]


def _normalize_pg_row(row, selected_cols):
    """Ensure BLOBs (bytes/memoryview/bytearray) are clean bytes and backfill dim if needed."""
    values = [bytes(v) if isinstance(v, (bytes, bytearray, memoryview)) else v for v in row]
    if "embedding" in selected_cols and "dim" in selected_cols:
        emb_idx = selected_cols.index("embedding")
        dim_idx = selected_cols.index("dim")
        if values[dim_idx] is None and isinstance(values[emb_idx], bytes):
            values[dim_idx] = len(values[emb_idx]) // 4
    return tuple(values)


def _read_sqlite_rows(sqlite_conn, table, cols):
    existing_cols = {
        r[1] for r in sqlite_conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if not existing_cols:
        return [], []
    selected = [c for c in cols if c in existing_cols]
    col_sql = ", ".join(selected)
    rows = sqlite_conn.execute(f"SELECT {col_sql} FROM {table}").fetchall()
    return selected, [tuple(r[c] for c in selected) for r in rows]


def migrate_sqlite_to_postgres(sqlite_path, database_url="", dry_run=False):
    """Migrate records from sqlite_path into PostgreSQL database_url (or validate in dry_run)."""
    if not os.path.exists(sqlite_path):
        raise FileNotFoundError(f"SQLite database not found: {sqlite_path}")

    sq_conn = sqlite3.connect(sqlite_path)
    sq_conn.row_factory = sqlite3.Row

    summary = {}
    try:
        if dry_run:
            for table, cols, _, _ in TABLE_SPECS:
                _, rows = _read_sqlite_rows(sq_conn, table, cols)
                summary[table] = len(rows)
            return summary

        norm_url = (database_url or "").strip()
        if norm_url.startswith("postgres://"):
            norm_url = "postgresql://" + norm_url[len("postgres://") :]
        if not norm_url.startswith("postgresql://"):
            raise ValueError("A valid PostgreSQL DATABASE_URL (postgresql://...) is required.")

        pg_db = DatabaseManager(database_url=norm_url)
        with pg_db.get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_users (
                    id SERIAL PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT DEFAULT 'Viewer',
                    must_change_password INTEGER DEFAULT 0,
                    last_login TEXT,
                    password_updated_at TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

        with pg_db.get_connection() as conn:
            raw_cur = conn._conn._conn.cursor()
            for table, cols, conflict_col, has_serial in TABLE_SPECS:
                selected, rows = _read_sqlite_rows(sq_conn, table, cols)
                source_count = len(rows)
                if selected and rows:
                    prepared_rows = [_normalize_pg_row(r, selected) for r in rows]
                    placeholders = ", ".join(["%s"] * len(selected))
                    col_list = ", ".join(selected)
                    insert_sql = (
                        f"INSERT INTO {table} ({col_list}) VALUES ({placeholders}) "
                        f"ON CONFLICT ({conflict_col}) DO NOTHING"
                    )
                    raw_cur.executemany(insert_sql, prepared_rows)

                    if has_serial:
                        raw_cur.execute(
                            f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                            f"COALESCE((SELECT MAX(id) FROM {table}), 1), true)"
                        )

                raw_cur.execute(f"SELECT COUNT(*) FROM {table}")
                target_count = int(raw_cur.fetchone()[0])
                verified = target_count >= source_count
                if not verified:
                    log.warning(
                        "Post-migration count mismatch for %s: source=%d, target=%d",
                        table,
                        source_count,
                        target_count,
                    )
                summary[table] = {
                    "source": source_count,
                    "target": target_count,
                    "verified": verified,
                }
        return summary
    finally:
        sq_conn.close()


def main():
    parser = argparse.ArgumentParser(description="Migrate VisionGuard AI SQLite data to PostgreSQL.")
    parser.add_argument("--sqlite-path", default=get_db_path(), help="Path to source SQLite system.db")
    parser.add_argument("--database-url", default=get_database_url(), help="Target PostgreSQL DATABASE_URL")
    parser.add_argument("--dry-run", action="store_true", help="Inspect source SQLite row counts without writing")
    args = parser.parse_args()

    result = migrate_sqlite_to_postgres(
        sqlite_path=args.sqlite_path,
        database_url=args.database_url,
        dry_run=args.dry_run,
    )
    mode = "DRY-RUN" if args.dry_run else "MIGRATED"
    print(f"[{mode}] Source SQLite: {args.sqlite_path}")
    for table, info in result.items():
        if isinstance(info, dict):
            print(
                f"  - {table}: source={info['source']} target={info['target']} verified={info['verified']}"
            )
        else:
            print(f"  - {table}: {info} row(s)")


if __name__ == "__main__":
    main()
