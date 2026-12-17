from __future__ import annotations

import logging
import os
import re
import sqlite3
import time
from typing import Any

from database.repositories import (
    AttendanceRepositoryMixin,
    EmbeddingRepositoryMixin,
    EmployeeRepositoryMixin,
    OccupancyRepositoryMixin,
    SecurityRepositoryMixin,
)

log = logging.getLogger("visionguard.db_manager")

# Canonical project and application directory paths (CWD-independent)
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = APP_DIR

ROOT_DB_PATH = os.path.join(APP_DIR, "database", "system.db")
DEFAULT_DB_PATH = ROOT_DB_PATH


def get_app_dir() -> str:
    """Return the absolute path to AI_Human_Recognition_System."""
    return APP_DIR


def get_project_root() -> str:
    """Return the absolute path to the project root (AI_Human_Recognition_System)."""
    return PROJECT_ROOT


def get_db_path() -> str:
    """Return the absolute path to the SQLite database regardless of CWD."""
    env_path = os.environ.get("OCCUPANCY_DB_PATH")
    if env_path:
        return os.path.abspath(env_path)

    return DEFAULT_DB_PATH


def get_database_url() -> str:
    """Return PostgreSQL connection URL from DATABASE_URL env var if configured."""
    url = (os.environ.get("DATABASE_URL") or "").strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    return url


def get_face_database_dir() -> str:
    """Return the canonical absolute path to face_database directory."""
    return os.path.join(APP_DIR, "face_database")


def get_face_trainer_path() -> str:
    """Return the canonical absolute path to models/face_trainer.yml."""
    return os.path.join(APP_DIR, "models", "face_trainer.yml")


def get_label_map_path() -> str:
    """Return the canonical absolute path to models/label_map.json alongside face_trainer.yml."""
    return os.path.join(os.path.dirname(get_face_trainer_path()), "label_map.json")


def get_settings_path() -> str:
    """Return path to config/settings.yaml."""
    return os.path.join(APP_DIR, "config", "settings.yaml")


_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def mask_camera_source(source: Any) -> str:
    """Mask embedded credentials in RTSP/HTTP camera URLs before logging or displaying."""
    if source is None:
        return ""
    text = str(source)
    if "://" in text and "@" in text:
        return re.sub(r"(://)([^/@]+)(@)", r"\1***\3", text, count=1)
    return text


def _expand_env_string(value, context_label="config"):
    """Substitute ${ENV_VAR} placeholders; raise ValueError if an env var is missing."""
    if not isinstance(value, str) or "${" not in value:
        return value

    def _repl(match):
        var_name = match.group(1)
        env_val = os.environ.get(var_name)
        if env_val is None or env_val == "":
            raise ValueError(f"Missing required environment variable '{var_name}' in {context_label}")
        return env_val

    return _ENV_VAR_PATTERN.sub(_repl, value)


def validate_camera_configs(settings: dict[str, Any], strict: bool = True) -> list[dict[str, Any]]:
    """
    Validate and normalize the `cameras` list in settings.
    Falls back to legacy `camera.primary_index` when `cameras` is absent.
    """
    cam_legacy = settings.get("camera", {})
    raw_cameras = settings.get("cameras")
    if not raw_cameras:
        env_cam = (os.environ.get("CAMERA_SOURCE") or "").strip()
        src: int | str
        if env_cam and not env_cam.lstrip("-").isdigit():
            src = env_cam
        elif env_cam:
            src = int(env_cam)
        else:
            src = int(cam_legacy.get("primary_index", 0))
        raw_cameras = [
            {
                "id": "cam_0",
                "name": "Main Entrance",
                "source": src,
                "enabled": True,
                "role": "entry_exit",
                "direction_mode": "bidirectional",
                "capture_width": int(cam_legacy.get("frame_width", 1040)),
                "capture_height": int(cam_legacy.get("frame_height", 560)),
                "entry_line_ratio": float(settings.get("tracking", {}).get("entry_line_ratio", 0.42)),
                "exit_line_ratio": float(settings.get("tracking", {}).get("exit_line_ratio", 0.58)),
            }
        ]

    valid_roles = {"entry_exit", "attendance_only", "monitor_only"}
    valid_dirs = {"bidirectional", "entry_only", "exit_only"}
    seen_ids = set()
    normalized = []

    for idx, raw in enumerate(raw_cameras):
        if not isinstance(raw, dict):
            raise ValueError(f"Camera entry #{idx} must be a mapping.")
        cam_id = str(raw.get("id") or f"cam_{idx}").strip()
        if not cam_id:
            raise ValueError(f"Camera entry #{idx} has an empty id.")
        if cam_id in seen_ids:
            raise ValueError(f"Duplicate camera id '{cam_id}' in settings.yaml.")
        seen_ids.add(cam_id)

        enabled = bool(raw.get("enabled", True))
        role = str(raw.get("role", "entry_exit")).strip().lower()
        if role not in valid_roles:
            raise ValueError(f"Camera '{cam_id}' has invalid role '{role}' (expected {sorted(valid_roles)}).")
        direction_mode = str(raw.get("direction_mode", "bidirectional")).strip().lower()
        if direction_mode not in valid_dirs:
            raise ValueError(
                f"Camera '{cam_id}' has invalid direction_mode '{direction_mode}' (expected {sorted(valid_dirs)})."
            )

        entry_ratio = float(raw.get("entry_line_ratio", settings.get("tracking", {}).get("entry_line_ratio", 0.42)))
        exit_ratio = float(raw.get("exit_line_ratio", settings.get("tracking", {}).get("exit_line_ratio", 0.58)))
        if not (0.0 < entry_ratio < 1.0) or not (0.0 < exit_ratio < 1.0) or entry_ratio >= exit_ratio:
            raise ValueError(
                f"Camera '{cam_id}' requires 0 < entry_line_ratio ({entry_ratio}) < exit_line_ratio ({exit_ratio}) < 1."
            )

        source_val = raw.get("source", 0)
        if isinstance(source_val, str) and "${" in source_val:
            if enabled and strict:
                source_val = _expand_env_string(source_val, context_label=f"camera '{cam_id}'")
            else:
                try:
                    source_val = _expand_env_string(source_val, context_label=f"camera '{cam_id}'")
                except ValueError:
                    pass
        if isinstance(source_val, str) and source_val.lstrip("-").isdigit():
            source_val = int(source_val)

        cap_w = int(raw.get("capture_width", raw.get("frame_width", cam_legacy.get("frame_width", 1040))))
        cap_h = int(raw.get("capture_height", raw.get("frame_height", cam_legacy.get("frame_height", 560))))
        hyst_ratio = float(raw.get("hysteresis_ratio", settings.get("tracking", {}).get("hysteresis_ratio", 0.011)))
        disp_ratio = float(raw.get("min_displacement_ratio", settings.get("tracking", {}).get("min_displacement_ratio", 0.007)))

        normalized.append({
            "id": cam_id,
            "name": str(raw.get("name") or cam_id).strip(),
            "source": source_val,
            "masked_source": mask_camera_source(source_val),
            "enabled": enabled,
            "loop": bool(raw.get("loop", False)),
            "role": role,
            "direction_mode": direction_mode,
            "capture_width": cap_w,
            "capture_height": cap_h,
            "entry_line_ratio": entry_ratio,
            "exit_line_ratio": exit_ratio,
            "hysteresis_ratio": hyst_ratio,
            "min_displacement_ratio": disp_ratio,
            "hysteresis_px": raw.get("hysteresis_px"),
            "min_displacement_px": raw.get("min_displacement_px"),
            "enable_simulated_fallback": bool(
                raw.get("enable_simulated_fallback", cam_legacy.get("enable_simulated_fallback", True))
            ),
        })
    return normalized


def load_settings(strict_env: bool = False) -> dict[str, Any]:
    """Load configuration from config/settings.yaml with safe defaults and ${ENV_VAR} expansion."""
    defaults = {
        "system": {"deployment_mode": "PRODUCTION"},
        "runtime": {"multi_camera_enabled": True, "waitress_threads": 24},
        "inference": {
            "device": "auto",
            "half_precision": True,
            "imgsz": 480,
            "conf": 0.35,
            "iou": 0.50,
            "target_fps_per_camera": 15,
            "backend": "pytorch",
        },
        "camera": {"primary_index": 0, "fallback_index": 1, "frame_width": 1040, "frame_height": 560},
        "security": {"capacity_limit": 50},
        "attendance": {"late_threshold": "09:00:00"},
        "backup": {"auto_backup_enabled": True, "interval_hours": 24},
    }
    cfg_path = get_settings_path()
    if os.path.exists(cfg_path):
        try:
            import yaml
            with open(cfg_path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    existing = defaults.get(k)
                    if isinstance(v, dict) and isinstance(existing, dict):
                        existing.update(v)
                    else:
                        defaults[k] = v
        except Exception as exc:
            log.warning("Failed to load settings from %s: %s", cfg_path, exc, exc_info=True)

    if strict_env:
        defaults["cameras"] = validate_camera_configs(defaults, strict=True)
    return defaults


class DatabaseConnectionError(RuntimeError):
    """Raised when acquiring a SQLite or PostgreSQL database connection fails."""


def _sanitize_db_error(exc, database_url=""):
    """Strip credentials from database connection errors before logging or raising."""
    msg = str(exc) if exc is not None else "unknown database error"
    msg = re.sub(r"(://[^:/@]+:)([^/@]+)(@)", r"\1***\3", msg)
    if database_url:
        masked_url = mask_camera_source(database_url)
        if database_url in msg:
            msg = msg.replace(database_url, masked_url)
    return msg


class DuplicatePersonError(ValueError):
    """Raised when registering a person who already matches an existing employee record."""

    def __init__(self, message, matches=None, is_exact_match=False):
        super().__init__(message)
        self.matches = list(matches or [])
        self.is_exact_match = bool(is_exact_match)


class HybridRow(dict):
    """Row mapping supporting both column-name lookup (row['col']) and positional index (row[0])."""

    def __init__(self, pairs):
        super().__init__(pairs)
        self._values = [v for _, v in pairs]

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._values[key]
        return super().__getitem__(key)


def _replace_qmarks_with_percent_s(sql):
    """Convert SQLite '?' parameter placeholders to PostgreSQL '%s' outside string literals."""
    out = []
    in_single = False
    i = 0
    while i < len(sql):
        ch = sql[i]
        if ch == "'":
            in_single = not in_single
            out.append(ch)
        elif ch == "?" and not in_single:
            out.append("%s")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


POSTGRES_SERIAL_TABLES = frozenset(
    {
        "attendance",
        "occupancy_events",
        "pending_snapshots",
        "security_alerts",
        "audit_logs",
        "app_users",
        "face_embeddings",
    }
)


def _translate_sql_for_postgres(sql: str) -> tuple[str, bool]:
    """Translate SQLite DDL/DML syntax in DatabaseManager to valid PostgreSQL SQL."""
    stripped = sql.strip()
    upper = stripped.upper()
    if upper.startswith("PRAGMA "):
        return "SELECT 1", False
    if upper == "BEGIN IMMEDIATE":
        return "BEGIN", False

    pg_sql = re.sub(
        r"INTEGER\s+PRIMARY\s+KEY\s+AUTOINCREMENT",
        "SERIAL PRIMARY KEY",
        sql,
        flags=re.IGNORECASE,
    )
    pg_sql = re.sub(r"\bDATETIME\b", "TIMESTAMP", pg_sql, flags=re.IGNORECASE)
    pg_sql = re.sub(r"\bBLOB\b", "BYTEA", pg_sql, flags=re.IGNORECASE)
    pg_sql = _replace_qmarks_with_percent_s(pg_sql)

    wants_id = False
    if upper.startswith("INSERT INTO ") and "RETURNING " not in upper:
        tbl_match = re.match(r"INSERT\s+INTO\s+([a-zA-Z0-9_]+)", stripped, flags=re.IGNORECASE)
        if tbl_match and tbl_match.group(1).lower() in POSTGRES_SERIAL_TABLES:
            pg_sql = pg_sql.rstrip().rstrip(";") + " RETURNING id"
            wants_id = True
    return pg_sql, wants_id


class PostgresCursorWrapper:
    """Adapter around psycopg2 cursor providing sqlite3-compatible fetch/lastrowid semantics."""

    def __init__(self, raw_cursor):
        self._cur = raw_cursor
        self.lastrowid = None

    def execute(self, sql, params=()):
        pg_sql, wants_id = _translate_sql_for_postgres(sql)
        if params:
            self._cur.execute(pg_sql, params)
        else:
            self._cur.execute(pg_sql)
        if wants_id:
            row = self._cur.fetchone()
            self.lastrowid = row[0] if row is not None else None
        else:
            self.lastrowid = None
        return self

    def _wrap_row(self, row):
        if row is None or not self._cur.description:
            return row
        cols = [d[0] for d in self._cur.description]
        return HybridRow(list(zip(cols, row, strict=False)))

    def fetchone(self):
        return self._wrap_row(self._cur.fetchone())

    def fetchall(self):
        rows = self._cur.fetchall()
        if not rows or not self._cur.description:
            return rows
        cols = [d[0] for d in self._cur.description]
        return [HybridRow(list(zip(cols, r, strict=False))) for r in rows]

    @property
    def rowcount(self):
        return self._cur.rowcount

    def __getattr__(self, name):
        return getattr(self._cur, name)


class PostgresConnectionWrapper:
    """Adapter around psycopg2 connection exposing sqlite3-compatible execute()/cursor()."""

    def __init__(self, raw_conn):
        self._conn = raw_conn

    def cursor(self):
        return PostgresCursorWrapper(self._conn.cursor())

    def execute(self, sql, params=()):
        cur = self.cursor()
        cur.execute(sql, params)
        return cur

    def commit(self):
        self._conn.commit()

    def rollback(self):
        self._conn.rollback()

    def close(self):
        self._conn.close()


class ManagedConnection:
    """
    Context manager around SQLite or PostgreSQL connections that guarantees
    commit/rollback + connection close.
    """

    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if exc_type is None:
                self._conn.commit()
            else:
                self._conn.rollback()
        finally:
            self._conn.close()
        return False

    def __getattr__(self, name):
        return getattr(self._conn, name)


class DatabaseManager(
    EmployeeRepositoryMixin,
    AttendanceRepositoryMixin,
    OccupancyRepositoryMixin,
    SecurityRepositoryMixin,
    EmbeddingRepositoryMixin,
):
    """Manages database connection, schema lifecycle, and domain repository queries."""

    def __init__(self, db_path: str | None = None, database_url: str | None = None) -> None:
        self.database_url = (database_url or get_database_url()) if db_path is None else ""
        self.is_postgres = bool(
            self.database_url and self.database_url.startswith("postgresql://")
        )
        self.backend_name = "PostgreSQL" if self.is_postgres else "SQLite"
        self.db_path = os.path.abspath(db_path) if db_path else get_db_path()
        if not self.is_postgres:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.init_db()

    def get_connection(self) -> ManagedConnection:
        """Create and return a configured database connection (PostgreSQL or SQLite WAL)."""
        last_exc = None
        for attempt in range(2):
            try:
                if self.is_postgres:
                    import psycopg2

                    raw_conn = psycopg2.connect(self.database_url, connect_timeout=15)
                    return ManagedConnection(PostgresConnectionWrapper(raw_conn))

                conn = sqlite3.connect(self.db_path, timeout=30.0)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout = 10000;")
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")
                # Historical attendance/occupancy/embedding rows intentionally omit strict
                # FOREIGN KEY clauses so audit trails and edge-sync replays can precede or
                # outlive employee records; use audit_referential_integrity() to inspect.
                conn.execute("PRAGMA foreign_keys = ON;")
                return ManagedConnection(conn)
            except Exception as exc:
                last_exc = exc
                sanitized = _sanitize_db_error(exc, self.database_url)
                if attempt == 0:
                    log.warning("%s connection attempt 1 failed (%s); retrying briefly", self.backend_name, sanitized)
                    time.sleep(0.1)
                else:
                    log.error("%s connection failed after retry: %s", self.backend_name, sanitized)
        raise DatabaseConnectionError(
            f"{self.backend_name} connection failed: {_sanitize_db_error(last_exc, self.database_url)}"
        ) from last_exc

    def get_table_columns(self, table_name: str) -> set[str]:
        """Return column names for a table across both SQLite and PostgreSQL."""
        clean_tbl = re.sub(r"[^a-zA-Z0-9_]", "", str(table_name))
        with self.get_connection() as conn:
            if self.is_postgres:
                rows = conn.execute(
                    "SELECT column_name FROM information_schema.columns WHERE table_name = ?",
                    (clean_tbl,),
                ).fetchall()
                return {r[0] for r in rows}
            rows = conn.execute(f"PRAGMA table_info({clean_tbl})").fetchall()
            return {r[1] for r in rows}

    def init_db(self) -> None:
        """Initialize all required tables and indexes."""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # 1. Employees table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS employees (
                employee_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                department TEXT,
                position TEXT,
                is_active INTEGER DEFAULT 1,
                deleted_at TEXT,
                consent_recorded_at TEXT,
                retention_days INTEGER DEFAULT 365
            )
            """)

            # 2. Attendance table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id TEXT NOT NULL,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                camera_id TEXT,
                site_id TEXT NOT NULL DEFAULT 'local'
            )
            """)

            # 3. Occupancy Events table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS occupancy_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                track_id INTEGER NOT NULL,
                person_type TEXT NOT NULL,       -- 'KNOWN' or 'UNKNOWN'
                person_id TEXT DEFAULT 'UNKNOWN',-- Employee/Student ID if known
                person_name TEXT DEFAULT 'Unknown Person',
                event_type TEXT NOT NULL,        -- 'ENTRY' or 'EXIT'
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                current_occupancy INTEGER NOT NULL,
                confidence REAL DEFAULT 0.0,
                edge_site_id TEXT,
                edge_row_id INTEGER
            )
            """)

            # 4. Occupancy Daily Summary table (one row per date + site; global view is aggregated on read)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS occupancy_daily_summary (
                date TEXT NOT NULL,
                site_id TEXT NOT NULL DEFAULT 'local',
                total_entries INTEGER DEFAULT 0,
                total_exits INTEGER DEFAULT 0,
                peak_occupancy INTEGER DEFAULT 0,
                current_occupancy INTEGER DEFAULT 0,
                known_inside INTEGER DEFAULT 0,
                unknown_inside INTEGER DEFAULT 0,
                last_updated DATETIME DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (date, site_id)
            )
            """)

            # 4b. Occupancy checkpoint table (restart continuity for identity-based occupancy)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS occupancy_checkpoint (
                site_id TEXT NOT NULL,
                date TEXT NOT NULL,
                known_inside TEXT NOT NULL,
                seeded_known INTEGER NOT NULL DEFAULT 0,
                unknown_inside INTEGER NOT NULL DEFAULT 0,
                last_event_id INTEGER,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (site_id, date)
            )
            """)

            # 5. Pending Snapshots table (for unknown persons)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS pending_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                track_id INTEGER NOT NULL,
                snapshot_path TEXT NOT NULL,
                status TEXT DEFAULT 'PENDING',
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 6. Security Alerts table (unknown visitors, capacity thresholds, incidents)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS security_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                track_id INTEGER,
                details TEXT,
                snapshot_path TEXT,
                status TEXT DEFAULT 'ACTIVE',
                acknowledged_by TEXT,
                acknowledged_at TEXT,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                edge_site_id TEXT,
                edge_row_id INTEGER
            )
            """)

            # 7. Audit Logs table (all user & administrative actions)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                role TEXT DEFAULT 'Unknown',
                action TEXT NOT NULL,
                target TEXT DEFAULT '',
                details TEXT DEFAULT '',
                ip_address TEXT DEFAULT '',
                status TEXT DEFAULT 'SUCCESS',
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # 8. Face Embeddings table (staged SFace / ArcFace recognition)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS face_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                embedding BLOB NOT NULL,
                dim INTEGER,
                quality_score REAL,
                source_file TEXT,
                created_at TEXT NOT NULL
            )
            """)

            # Indexes for high performance queries
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_occ_events_date ON occupancy_events(date)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_occ_events_type ON occupancy_events(event_type)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_occ_events_track ON occupancy_events(track_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date, employee_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_pending_snap_status ON pending_snapshots(status)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_security_alerts_date ON security_alerts(date)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_security_alerts_type ON security_alerts(alert_type)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_security_alerts_status ON security_alerts(status)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_logs_date ON audit_logs(date)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_logs_action ON audit_logs(action)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_face_emb_emp ON face_embeddings(employee_id, model_name)")

            conn.commit()

        self._ensure_schema_migrations()

    def _ensure_schema_migrations(self):
        """Safely add newly introduced columns and unique indexes on existing databases."""
        migrations = {
            "employees": (
                ("is_active", "ALTER TABLE employees ADD COLUMN is_active INTEGER DEFAULT 1"),
                ("deleted_at", "ALTER TABLE employees ADD COLUMN deleted_at TEXT"),
                ("consent_recorded_at", "ALTER TABLE employees ADD COLUMN consent_recorded_at TEXT"),
                ("retention_days", "ALTER TABLE employees ADD COLUMN retention_days INTEGER DEFAULT 365"),
            ),
            "attendance": (
                ("camera_id", "ALTER TABLE attendance ADD COLUMN camera_id TEXT"),
                ("site_id", "ALTER TABLE attendance ADD COLUMN site_id TEXT NOT NULL DEFAULT 'local'"),
            ),
            "occupancy_events": (
                ("edge_site_id", "ALTER TABLE occupancy_events ADD COLUMN edge_site_id TEXT"),
                ("edge_row_id", "ALTER TABLE occupancy_events ADD COLUMN edge_row_id INTEGER"),
                ("camera_id", "ALTER TABLE occupancy_events ADD COLUMN camera_id TEXT"),
                ("camera_name", "ALTER TABLE occupancy_events ADD COLUMN camera_name TEXT"),
            ),
            "pending_snapshots": (
                ("camera_id", "ALTER TABLE pending_snapshots ADD COLUMN camera_id TEXT"),
                ("camera_name", "ALTER TABLE pending_snapshots ADD COLUMN camera_name TEXT"),
            ),
            "security_alerts": (
                ("edge_site_id", "ALTER TABLE security_alerts ADD COLUMN edge_site_id TEXT"),
                ("edge_row_id", "ALTER TABLE security_alerts ADD COLUMN edge_row_id INTEGER"),
                ("camera_id", "ALTER TABLE security_alerts ADD COLUMN camera_id TEXT"),
                ("camera_name", "ALTER TABLE security_alerts ADD COLUMN camera_name TEXT"),
            ),
            "face_embeddings": (
                ("dim", "ALTER TABLE face_embeddings ADD COLUMN dim INTEGER"),
            ),
        }
        for table_name, cols_ddl in migrations.items():
            existing_cols = self.get_table_columns(table_name)
            with self.get_connection() as conn:
                for col_name, ddl in cols_ddl:
                    if col_name not in existing_cols:
                        conn.execute(ddl)
        with self.get_connection() as conn:
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_occ_events_edge ON occupancy_events(edge_site_id, edge_row_id)"
            )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_sec_alerts_edge ON security_alerts(edge_site_id, edge_row_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_occ_events_cam_ts ON occupancy_events(camera_id, timestamp)"
            )
        self._migrate_multisite_schema()

    def _daily_summary_pk_columns(self):
        """Return the primary-key column list for occupancy_daily_summary."""
        if self.is_postgres:
            with self.get_connection() as conn:
                rows = conn.execute(
                    """
                    SELECT kcu.column_name
                    FROM information_schema.table_constraints tc
                    JOIN information_schema.key_column_usage kcu
                      ON tc.constraint_name = kcu.constraint_name
                     AND tc.table_schema = kcu.table_schema
                    WHERE tc.table_name = 'occupancy_daily_summary'
                      AND tc.constraint_type = 'PRIMARY KEY'
                    ORDER BY kcu.ordinal_position
                    """
                ).fetchall()
            return [r[0] for r in rows]
        with self.get_connection() as conn:
            rows = conn.execute("PRAGMA table_info(occupancy_daily_summary)").fetchall()
            return [r[1] for r in rows if int(r[5] or 0) > 0]

    def _migrate_multisite_schema(self):
        """Idempotently move existing databases to per-site daily summaries with a composite key."""
        cols = self.get_table_columns("occupancy_daily_summary")
        pk_cols = self._daily_summary_pk_columns()
        if "site_id" in cols and set(pk_cols) == {"date", "site_id"}:
            return

        if self.is_postgres:
            self._migrate_summary_postgres(cols, pk_cols)
            return
        self._migrate_summary_sqlite(cols)

    def _migrate_summary_postgres(self, cols, pk_cols):
        with self.get_connection() as conn:
            if "site_id" not in cols:
                conn.execute(
                    "ALTER TABLE occupancy_daily_summary ADD COLUMN site_id TEXT NOT NULL DEFAULT 'local'"
                )
            if set(pk_cols) != {"date", "site_id"}:
                if pk_cols:
                    conn.execute(
                        "ALTER TABLE occupancy_daily_summary DROP CONSTRAINT IF EXISTS occupancy_daily_summary_pkey"
                    )
                conn.execute(
                    "ALTER TABLE occupancy_daily_summary ADD PRIMARY KEY (date, site_id)"
                )

    def _migrate_summary_sqlite(self, cols):
        """SQLite cannot alter a primary key; rebuild the table inside one transaction."""
        select_cols = [c for c in (
            "date", "site_id", "total_entries", "total_exits", "peak_occupancy",
            "current_occupancy", "known_inside", "unknown_inside", "last_updated",
        ) if c in cols]
        insert_cols = list(select_cols)
        with self.get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE occupancy_daily_summary_new (
                    date TEXT NOT NULL,
                    site_id TEXT NOT NULL DEFAULT 'local',
                    total_entries INTEGER DEFAULT 0,
                    total_exits INTEGER DEFAULT 0,
                    peak_occupancy INTEGER DEFAULT 0,
                    current_occupancy INTEGER DEFAULT 0,
                    known_inside INTEGER DEFAULT 0,
                    unknown_inside INTEGER DEFAULT 0,
                    last_updated DATETIME DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (date, site_id)
                )
                """
            )
            conn.execute(
                f"""
                INSERT INTO occupancy_daily_summary_new ({", ".join(select_cols)})
                SELECT {", ".join(insert_cols)} FROM occupancy_daily_summary
                """
            )
            conn.execute("DROP TABLE occupancy_daily_summary")
            conn.execute(
                "ALTER TABLE occupancy_daily_summary_new RENAME TO occupancy_daily_summary"
            )


# Singleton global instance
db = DatabaseManager()

if __name__ == "__main__":
    print(f"Database initialized at: {db.db_path}")
    summary = db.get_daily_summary()
    print("Today's Occupancy Summary:", summary)
