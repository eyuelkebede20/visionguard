import json
import logging
import os
import re
import sqlite3
import time
from datetime import datetime, timedelta

log = logging.getLogger("visionguard.db_manager")

# Canonical project and application directory paths (CWD-independent)
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = APP_DIR

ROOT_DB_PATH = os.path.join(APP_DIR, "database", "system.db")
DEFAULT_DB_PATH = ROOT_DB_PATH


def get_app_dir():
    """Return the absolute path to AI_Human_Recognition_System."""
    return APP_DIR


def get_project_root():
    """Return the absolute path to the project root (AI_Human_Recognition_System)."""
    return PROJECT_ROOT


def get_db_path():
    """Return the absolute path to the SQLite database regardless of CWD."""
    env_path = os.environ.get("OCCUPANCY_DB_PATH")
    if env_path:
        return os.path.abspath(env_path)

    return DEFAULT_DB_PATH


def get_database_url():
    """Return PostgreSQL connection URL from DATABASE_URL env var if configured."""
    url = (os.environ.get("DATABASE_URL") or "").strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    return url


def get_face_database_dir():
    """Return the canonical absolute path to face_database directory."""
    return os.path.join(APP_DIR, "face_database")


def get_face_trainer_path():
    """Return the canonical absolute path to models/face_trainer.yml."""
    return os.path.join(APP_DIR, "models", "face_trainer.yml")


def get_label_map_path():
    """Return the canonical absolute path to models/label_map.json alongside face_trainer.yml."""
    return os.path.join(os.path.dirname(get_face_trainer_path()), "label_map.json")


def get_settings_path():
    """Return path to config/settings.yaml."""
    return os.path.join(APP_DIR, "config", "settings.yaml")


_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def mask_camera_source(source):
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


def validate_camera_configs(settings, strict=True):
    """
    Validate and normalize the `cameras` list in settings.
    Falls back to legacy `camera.primary_index` when `cameras` is absent.
    """
    cam_legacy = settings.get("camera", {})
    raw_cameras = settings.get("cameras")
    if not raw_cameras:
        env_cam = (os.environ.get("CAMERA_SOURCE") or "").strip()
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


def load_settings(strict_env=False):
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
                    if isinstance(v, dict) and isinstance(defaults.get(k), dict):
                        defaults[k].update(v)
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


def _translate_sql_for_postgres(sql):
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


class DatabaseManager:
    """Manages database connection and queries for occupancy, attendance, and employees."""

    def __init__(self, db_path=None, database_url=None):
        self.database_url = (database_url or get_database_url()) if db_path is None else ""
        self.is_postgres = bool(
            self.database_url and self.database_url.startswith("postgresql://")
        )
        self.backend_name = "PostgreSQL" if self.is_postgres else "SQLite"
        self.db_path = os.path.abspath(db_path) if db_path else get_db_path()
        if not self.is_postgres:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.init_db()

    def get_connection(self):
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

    def get_table_columns(self, table_name):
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

    def init_db(self):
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


    def get_employee(self, employee_id, include_inactive=False):
        """Look up employee by ID."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if include_inactive:
                cursor.execute("SELECT * FROM employees WHERE employee_id = ?", (employee_id,))
            else:
                cursor.execute(
                    "SELECT * FROM employees WHERE employee_id = ? AND COALESCE(is_active, 1) = 1",
                    (employee_id,),
                )
            row = cursor.fetchone()
            if row:
                return dict(row)
            return None

    def employee_exists(self, employee_id, include_inactive=False):
        """Return True if an employee ID already exists (case-insensitive)."""
        if not employee_id:
            return False
        with self.get_connection() as conn:
            sql = "SELECT 1 FROM employees WHERE LOWER(employee_id) = LOWER(?)"
            if not include_inactive:
                sql += " AND COALESCE(is_active, 1) = 1"
            row = conn.execute(sql, (employee_id.strip(),)).fetchone()
            return row is not None

    def _next_employee_id_from_conn(self, conn, prefix="Emp", width=3, face_db_dir=None):
        """Compute the next sequential employee ID from DB rows and optional face folders."""
        max_num = 0
        rows = conn.execute("SELECT employee_id FROM employees").fetchall()
        for row in rows:
            match = re.search(r"(\d+)$", str(row[0]))
            if match:
                max_num = max(max_num, int(match.group(1)))

        scan_dir = face_db_dir
        if scan_dir is None and self.db_path == ROOT_DB_PATH:
            scan_dir = get_face_database_dir()

        if scan_dir and os.path.isdir(scan_dir):
            for entry in os.listdir(scan_dir):
                if os.path.isdir(os.path.join(scan_dir, entry)):
                    match = re.search(r"(\d+)$", entry)
                    if match:
                        max_num = max(max_num, int(match.group(1)))

        return f"{prefix}{max_num + 1:0{width}d}"

    def generate_next_employee_id(self, prefix="Emp", width=3, face_db_dir=None):
        """Generate the next available sequential employee ID (e.g., Emp001, Emp002)."""
        with self.get_connection() as conn:
            return self._next_employee_id_from_conn(
                conn, prefix=prefix, width=width, face_db_dir=face_db_dir
            )

    @staticmethod
    def _normalize_text(value):
        """Normalize text for duplicate-person comparison (case-folded, collapsed spaces)."""
        return " ".join(str(value or "").strip().lower().split())

    def find_matching_employees(self, name, department="", position=""):
        """
        Return existing employee records matching normalized name, annotated with
        'exact_profile_match' (True when department & position also match or are omitted).
        """
        norm_name = self._normalize_text(name)
        if not norm_name:
            return []
        norm_dept = self._normalize_text(department)
        norm_pos = self._normalize_text(position)

        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM employees WHERE COALESCE(is_active, 1) = 1 ORDER BY employee_id ASC"
            ).fetchall()

        matches = []
        for row in rows:
            item = dict(row)
            if self._normalize_text(item.get("name")) != norm_name:
                continue
            row_dept = self._normalize_text(item.get("department"))
            row_pos = self._normalize_text(item.get("position"))
            exact_profile = (
                (norm_dept == row_dept and norm_pos == row_pos)
                or (not norm_dept and not norm_pos)
            )
            item["exact_profile_match"] = exact_profile
            matches.append(item)
        return matches

    def update_employee(self, employee_id, name=None, department=None, position=None, face_db_dir=None):
        """Update an existing employee record instead of creating a duplicate ID."""
        clean_id = (employee_id or "").strip()
        if not clean_id:
            raise ValueError("Employee ID is required to update an employee.")

        target_face_root = face_db_dir or get_face_database_dir()

        with self.get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM employees WHERE LOWER(employee_id) = LOWER(?)",
                (clean_id,),
            ).fetchone()
            if not existing:
                raise ValueError(f"Employee ID '{clean_id}' not found.")

            canonical_id = existing["employee_id"]
            new_name = existing["name"] if name is None else str(name).strip()
            new_dept = existing["department"] if department is None else str(department).strip()
            new_pos = existing["position"] if position is None else str(position).strip()
            if not new_name:
                raise ValueError("Employee name is required.")

            conn.execute(
                """
                UPDATE employees
                SET name = ?, department = ?, position = ?
                WHERE employee_id = ?
                """,
                (new_name, new_dept, new_pos, canonical_id),
            )

        face_folder = os.path.join(target_face_root, canonical_id)
        os.makedirs(face_folder, exist_ok=True)
        return {
            "employee_id": canonical_id,
            "name": new_name,
            "department": new_dept,
            "position": new_pos,
            "face_folder": face_folder,
            "updated": True,
        }

    def register_employee(
        self,
        name,
        department="",
        position="",
        employee_id=None,
        face_db_dir=None,
        allow_same_name=False,
    ):
        """
        Register a new employee atomically with automatic ID generation,
        duplicate-ID prevention, duplicate-person prevention, and face folder creation.
        """
        clean_name = " ".join((name or "").split())
        clean_dept = (department or "").strip()
        clean_pos = (position or "").strip()
        if not clean_name:
            raise ValueError("Employee name is required.")

        norm_name = self._normalize_text(clean_name)
        norm_dept = self._normalize_text(clean_dept)
        norm_pos = self._normalize_text(clean_pos)
        target_face_root = face_db_dir or get_face_database_dir()

        with self.get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")

            existing_rows = conn.execute(
                "SELECT * FROM employees WHERE COALESCE(is_active, 1) = 1 ORDER BY employee_id ASC"
            ).fetchall()
            same_name_matches = []
            exact_matches = []
            for row in existing_rows:
                item = dict(row)
                if self._normalize_text(item.get("name")) != norm_name:
                    continue
                row_dept = self._normalize_text(item.get("department"))
                row_pos = self._normalize_text(item.get("position"))
                is_exact = (
                    (norm_dept == row_dept and norm_pos == row_pos)
                    or (not norm_dept and not norm_pos)
                )
                item["exact_profile_match"] = is_exact
                same_name_matches.append(item)
                if is_exact:
                    exact_matches.append(item)

            if exact_matches:
                first = exact_matches[0]
                raise DuplicatePersonError(
                    f"Person '{clean_name}' already exists as {first['employee_id']} "
                    f"({first.get('department') or '-'} / {first.get('position') or '-'}). "
                    f"Update {first['employee_id']} instead of creating a duplicate ID.",
                    matches=exact_matches,
                    is_exact_match=True,
                )

            if same_name_matches and not allow_same_name:
                existing_ids = ", ".join(m["employee_id"] for m in same_name_matches)
                raise DuplicatePersonError(
                    f"An employee named '{clean_name}' already exists ({existing_ids}). "
                    f"Update the existing employee if this is the same person, or confirm "
                    f"distinct identity (allow_same_name=True) before registering a new ID.",
                    matches=same_name_matches,
                    is_exact_match=False,
                )

            if employee_id is None or not str(employee_id).strip():
                assigned_id = self._next_employee_id_from_conn(
                    conn, face_db_dir=target_face_root if (face_db_dir or self.db_path == ROOT_DB_PATH) else None
                )
            else:
                assigned_id = str(employee_id).strip()
                dup = conn.execute(
                    "SELECT employee_id FROM employees WHERE LOWER(employee_id) = LOWER(?)",
                    (assigned_id,)
                ).fetchone()
                if dup:
                    raise ValueError(f"Employee ID '{assigned_id}' already exists.")

            conn.execute(
                """
                INSERT INTO employees (employee_id, name, department, position, is_active)
                VALUES (?, ?, ?, ?, 1)
                """,
                (assigned_id, clean_name, clean_dept, clean_pos)
            )

        face_folder = os.path.join(target_face_root, assigned_id)
        os.makedirs(face_folder, exist_ok=True)

        return {
            "employee_id": assigned_id,
            "name": clean_name,
            "department": clean_dept,
            "position": clean_pos,
            "face_folder": face_folder,
        }

    def upsert_employee(self, employee_id, name, department="", position="", is_active=1):
        """Insert or update an employee record idempotently by employee_id (used by edge sync)."""
        clean_id = str(employee_id or "").strip()
        clean_name = " ".join(str(name or "").split()) or clean_id
        clean_dept = str(department or "").strip()
        clean_pos = str(position or "").strip()
        if not clean_id:
            raise ValueError("Employee ID is required.")
        norm_name = self._normalize_text(clean_name)
        with self.get_connection() as conn:
            if norm_name and int(is_active or 0) == 1:
                other_rows = conn.execute(
                    "SELECT employee_id, name FROM employees WHERE LOWER(employee_id) != LOWER(?) AND COALESCE(is_active, 1) = 1",
                    (clean_id,),
                ).fetchall()
                collisions = [
                    r["employee_id"]
                    for r in other_rows
                    if self._normalize_text(r["name"]) == norm_name
                ]
                if collisions:
                    log.warning(
                        "upsert_employee name collision for %s ('%s'): matches existing active employee(s) %s",
                        clean_id,
                        clean_name,
                        ", ".join(collisions),
                    )
            conn.execute(
                """
                INSERT INTO employees (employee_id, name, department, position, is_active)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(employee_id) DO UPDATE SET
                    name = excluded.name,
                    department = excluded.department,
                    position = excluded.position,
                    is_active = excluded.is_active
                """,
                (clean_id, clean_name, clean_dept, clean_pos, int(is_active)),
            )

    def record_employee_consent(self, employee_id, retention_days=None, consent_recorded_at=None):
        """Record biometric consent timestamp and optional retention window (days) for an employee."""
        clean_id = (employee_id or "").strip()
        if not clean_id:
            raise ValueError("Employee ID is required to record consent.")
        ts = consent_recorded_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if retention_days is not None:
            ret_val = int(retention_days)
            if ret_val <= 0:
                raise ValueError("retention_days must be a positive integer.")
        else:
            ret_val = None

        with self.get_connection() as conn:
            existing = conn.execute(
                "SELECT employee_id, retention_days FROM employees WHERE LOWER(employee_id) = LOWER(?)",
                (clean_id,),
            ).fetchone()
            if not existing:
                return None
            canonical_id = existing["employee_id"]
            effective_retention = ret_val if ret_val is not None else int(existing["retention_days"] or 365)
            conn.execute(
                """
                UPDATE employees
                SET consent_recorded_at = ?, retention_days = ?
                WHERE employee_id = ?
                """,
                (ts, effective_retention, canonical_id),
            )
        return {
            "employee_id": canonical_id,
            "consent_recorded_at": ts,
            "retention_days": effective_retention,
        }

    def get_stale_biometric_employees(self, default_retention_days=365, reference_time=None):
        """
        Return employees whose biometric/consent/soft-delete retention period has expired.
        """
        if isinstance(reference_time, str):
            ref_dt = self._parse_summary_timestamp(reference_time) or datetime.now()
        else:
            ref_dt = reference_time or datetime.now()

        with self.get_connection() as conn:
            employees = [
                dict(r)
                for r in conn.execute("SELECT * FROM employees ORDER BY employee_id ASC").fetchall()
            ]
            emb_rows = conn.execute(
                """
                SELECT employee_id, MAX(created_at) AS last_emb_at, COUNT(*) AS emb_count
                FROM face_embeddings
                GROUP BY employee_id
                """
            ).fetchall()

        emb_map = {
            r["employee_id"]: {
                "last_emb_at": r["last_emb_at"],
                "emb_count": int(r["emb_count"] or 0),
            }
            for r in emb_rows
        }

        stale = []
        for emp in employees:
            eid = emp["employee_id"]
            eff_retention = int(emp.get("retention_days") or default_retention_days)
            cutoff = ref_dt - timedelta(days=eff_retention)
            emb_info = emb_map.get(eid, {"last_emb_at": None, "emb_count": 0})

            deleted_dt = self._parse_summary_timestamp(emp.get("deleted_at"))
            consent_dt = self._parse_summary_timestamp(emp.get("consent_recorded_at"))
            last_emb_dt = self._parse_summary_timestamp(emb_info["last_emb_at"])

            stale_reason = None
            if int(emp.get("is_active", 1) or 0) == 0 and deleted_dt is not None and deleted_dt <= cutoff:
                stale_reason = "deleted_retention_expired"
            elif consent_dt is not None and consent_dt <= cutoff:
                stale_reason = "consent_retention_expired"
            elif consent_dt is None and last_emb_dt is not None and last_emb_dt <= cutoff:
                stale_reason = "embedding_retention_expired"

            if stale_reason:
                item = dict(emp)
                item["effective_retention_days"] = eff_retention
                item["stale_reason"] = stale_reason
                item["embedding_count"] = emb_info["emb_count"]
                item["last_embedding_at"] = emb_info["last_emb_at"]
                stale.append(item)
        return stale

    def audit_referential_integrity(self):
        """
        Inspect operational tables for orphaned employee_id/person_id references.
        Strict DB foreign keys are intentionally omitted so historical audit rows and
        out-of-order edge-sync replays succeed; this helper surfaces orphans on demand.
        """
        with self.get_connection() as conn:
            att_rows = conn.execute(
                """
                SELECT DISTINCT a.employee_id
                FROM attendance a
                LEFT JOIN employees e ON a.employee_id = e.employee_id
                WHERE e.employee_id IS NULL
                ORDER BY a.employee_id ASC
                """
            ).fetchall()
            emb_rows = conn.execute(
                """
                SELECT DISTINCT f.employee_id
                FROM face_embeddings f
                LEFT JOIN employees e ON f.employee_id = e.employee_id
                WHERE e.employee_id IS NULL
                ORDER BY f.employee_id ASC
                """
            ).fetchall()
            occ_rows = conn.execute(
                """
                SELECT DISTINCT o.person_id
                FROM occupancy_events o
                LEFT JOIN employees e ON o.person_id = e.employee_id
                WHERE o.person_type = 'KNOWN'
                  AND COALESCE(o.person_id, '') != ''
                  AND o.person_id != 'UNKNOWN'
                  AND e.employee_id IS NULL
                ORDER BY o.person_id ASC
                """
            ).fetchall()

        att_ids = [r[0] for r in att_rows]
        emb_ids = [r[0] for r in emb_rows]
        occ_ids = [r[0] for r in occ_rows]
        return {
            "clean": not (att_ids or emb_ids or occ_ids),
            "orphaned_attendance_ids": att_ids,
            "orphaned_embedding_ids": emb_ids,
            "orphaned_occupancy_person_ids": occ_ids,
            "counts": {
                "attendance": len(att_ids),
                "face_embeddings": len(emb_ids),
                "occupancy_events": len(occ_ids),
            },
        }

    def soft_delete_employee(self, employee_id):
        """Mark an employee inactive while preserving historical attendance/occupancy records."""
        clean_id = (employee_id or "").strip()
        if not clean_id:
            return None
        deleted_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.get_connection() as conn:
            existing = conn.execute(
                "SELECT employee_id, name FROM employees WHERE LOWER(employee_id) = LOWER(?) AND COALESCE(is_active, 1) = 1",
                (clean_id,),
            ).fetchone()
            if not existing:
                return None
            conn.execute(
                "UPDATE employees SET is_active = 0, deleted_at = ? WHERE employee_id = ?",
                (deleted_at, existing["employee_id"]),
            )
            return {"employee_id": existing["employee_id"], "name": existing["name"], "deleted_at": deleted_at}

    def purge_employee(self, employee_id):
        """Permanently remove an employee and all associated attendance/occupancy records (privacy erasure)."""
        clean_id = (employee_id or "").strip()
        if not clean_id:
            return None
        with self.get_connection() as conn:
            existing = conn.execute(
                "SELECT employee_id, name FROM employees WHERE LOWER(employee_id) = LOWER(?)",
                (clean_id,),
            ).fetchone()
            if not existing:
                return None
            canonical_id = existing["employee_id"]
            conn.execute("DELETE FROM attendance WHERE employee_id = ?", (canonical_id,))
            conn.execute("DELETE FROM occupancy_events WHERE person_id = ?", (canonical_id,))
            conn.execute("DELETE FROM face_embeddings WHERE employee_id = ?", (canonical_id,))
            conn.execute("DELETE FROM employees WHERE employee_id = ?", (canonical_id,))
            return {"employee_id": canonical_id, "name": existing["name"]}

    def mark_attendance(self, employee_id, date_str=None, time_str=None, camera_id=None, site_id=None):
        """Record attendance for an employee if not already marked today (global per employee/date)."""
        now = datetime.now()
        date_str = date_str or now.strftime("%Y-%m-%d")
        time_str = time_str or now.strftime("%H:%M:%S")
        cam_val = str(camera_id).strip()[:80] if camera_id else None
        site_val = str(site_id).strip()[:100] if site_id else "local"

        with self.get_connection() as conn:
            cursor = conn.cursor()
            # Check if attendance already recorded for this employee today
            cursor.execute(
                "SELECT id FROM attendance WHERE employee_id = ? AND date = ?",
                (employee_id, date_str)
            )
            existing = cursor.fetchone()
            if existing:
                return False, existing["id"]

            cursor.execute(
                "INSERT INTO attendance (employee_id, date, time, camera_id, site_id) VALUES (?, ?, ?, ?, ?)",
                (employee_id, date_str, time_str, cam_val, site_val)
            )
            conn.commit()
            return True, cursor.lastrowid

    def record_occupancy_event(self, track_id, person_type, person_id, person_name,
                               event_type, current_occupancy, confidence=0.0,
                               date_str=None, time_str=None,
                               edge_site_id=None, edge_row_id=None,
                               camera_id=None, camera_name=None):
        """
        Record an occupancy event (ENTRY or EXIT) and update daily summary.
        Also marks attendance if an identified employee enters.
        When edge_site_id and edge_row_id are supplied, deduplicates via ON CONFLICT DO NOTHING.
        """
        now = datetime.now()
        date_str = date_str or now.strftime("%Y-%m-%d")
        time_str = time_str or now.strftime("%H:%M:%S")
        site_val = str(edge_site_id).strip()[:100] if edge_site_id else None
        row_val = int(edge_row_id) if edge_row_id is not None else None
        cam_id_val = str(camera_id).strip()[:80] if camera_id else None
        cam_name_val = str(camera_name).strip()[:120] if camera_name else None

        with self.get_connection() as conn:
            cursor = conn.cursor()

            if site_val and row_val is not None:
                cursor.execute("""
                INSERT INTO occupancy_events (
                    track_id, person_type, person_id, person_name,
                    event_type, date, time, current_occupancy, confidence,
                    edge_site_id, edge_row_id, camera_id, camera_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(edge_site_id, edge_row_id) DO NOTHING
                """, (
                    int(track_id),
                    str(person_type).upper(),
                    str(person_id),
                    str(person_name),
                    str(event_type).upper(),
                    date_str,
                    time_str,
                    int(current_occupancy),
                    float(confidence or 0.0),
                    site_val,
                    row_val,
                    cam_id_val,
                    cam_name_val,
                ))
                if cursor.rowcount == 0:
                    return None
                event_id = cursor.lastrowid
            else:
                cursor.execute("""
                INSERT INTO occupancy_events (
                    track_id, person_type, person_id, person_name,
                    event_type, date, time, current_occupancy, confidence,
                    camera_id, camera_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    int(track_id),
                    str(person_type).upper(),
                    str(person_id),
                    str(person_name),
                    str(event_type).upper(),
                    date_str,
                    time_str,
                    int(current_occupancy),
                    float(confidence or 0.0),
                    cam_id_val,
                    cam_name_val,
                ))
                event_id = cursor.lastrowid

            # If known employee entered, record attendance if not marked today
            if str(event_type).upper() == "ENTRY" and str(person_type).upper() == "KNOWN" and person_id and person_id != "UNKNOWN":
                cursor.execute(
                    "SELECT id FROM attendance WHERE employee_id = ? AND date = ?",
                    (person_id, date_str)
                )
                if not cursor.fetchone():
                    cursor.execute(
                        "INSERT INTO attendance (employee_id, date, time, camera_id, site_id) VALUES (?, ?, ?, ?, ?)",
                        (person_id, date_str, time_str, cam_id_val, site_val or "local")
                    )

            conn.commit()
            return event_id

    def update_daily_summary(self, total_entries, total_exits, peak_occupancy,
                             current_occupancy, known_inside, unknown_inside,
                             date_str=None, site_id="local"):
        """Upsert one site's cumulative occupancy summary for a date."""
        now = datetime.now()
        date_str = date_str or now.strftime("%Y-%m-%d")
        site_val = str(site_id).strip()[:100] if site_id else "local"

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO occupancy_daily_summary (
                date, site_id, total_entries, total_exits, peak_occupancy,
                current_occupancy, known_inside, unknown_inside, last_updated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(date, site_id) DO UPDATE SET
                total_entries = excluded.total_entries,
                total_exits = excluded.total_exits,
                peak_occupancy = excluded.peak_occupancy,
                current_occupancy = excluded.current_occupancy,
                known_inside = excluded.known_inside,
                unknown_inside = excluded.unknown_inside,
                last_updated = excluded.last_updated
            """, (
                date_str,
                site_val,
                int(total_entries),
                int(total_exits),
                int(peak_occupancy),
                int(current_occupancy),
                int(known_inside),
                int(unknown_inside),
                now.strftime("%Y-%m-%d %H:%M:%S")
            ))
            conn.commit()

    @staticmethod
    def _empty_daily_summary(date_str):
        return {
            "date": date_str,
            "site_id": "local",
            "total_entries": 0,
            "total_exits": 0,
            "peak_occupancy": 0,
            "current_occupancy": 0,
            "known_inside": 0,
            "unknown_inside": 0,
        }

    @staticmethod
    def _parse_summary_timestamp(value):
        try:
            return datetime.strptime(str(value).split(".")[0], "%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            return None

    def _aggregate_summary_rows(self, rows, date_str, fresh_within_sec=None):
        """Combine per-site rows into the legacy dict shape used by dashboards and KPIs."""
        total_entries = sum(int(r.get("total_entries", 0) or 0) for r in rows)
        total_exits = sum(int(r.get("total_exits", 0) or 0) for r in rows)
        # MAX(peak) is a lower bound on the true global peak; SUM would be an upper bound.
        peak = max((int(r.get("peak_occupancy", 0) or 0) for r in rows), default=0)
        cutoff = None
        if fresh_within_sec is not None:
            cutoff = datetime.now() - timedelta(seconds=int(fresh_within_sec))
        current = known = unknown = 0
        last_updated = None
        for r in rows:
            stamp = self._parse_summary_timestamp(r.get("last_updated"))
            if last_updated is None or (stamp and stamp > last_updated):
                last_updated = stamp
            if cutoff is not None and (stamp is None or stamp < cutoff):
                continue  # stale site: its occupancy is not live
            current += int(r.get("current_occupancy", 0) or 0)
            known += int(r.get("known_inside", 0) or 0)
            unknown += int(r.get("unknown_inside", 0) or 0)
        return {
            "date": date_str,
            "site_id": "ALL",
            "total_entries": total_entries,
            "total_exits": total_exits,
            "peak_occupancy": peak,
            "current_occupancy": current,
            "known_inside": known,
            "unknown_inside": unknown,
            "last_updated": last_updated.strftime("%Y-%m-%d %H:%M:%S") if last_updated else None,
        }

    def get_daily_summary(self, date_str=None, site_id=None, fresh_within_sec=900):
        """
        Fetch the summary for a date.

        - ``site_id`` given: return that site's row.
        - ``site_id`` omitted: aggregate every site for the date (single-site databases
          are returned unchanged). Current occupancy only counts rows updated within
          ``fresh_within_sec``; pass ``None`` to sum regardless of freshness.
        """
        date_str = date_str or datetime.now().strftime("%Y-%m-%d")
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if site_id is not None:
                cursor.execute(
                    "SELECT * FROM occupancy_daily_summary WHERE date = ? AND site_id = ?",
                    (date_str, str(site_id)),
                )
                row = cursor.fetchone()
                return dict(row) if row else self._empty_daily_summary(date_str)
            cursor.execute(
                "SELECT * FROM occupancy_daily_summary WHERE date = ? ORDER BY site_id ASC",
                (date_str,),
            )
            rows = [dict(r) for r in cursor.fetchall()]
        if not rows:
            return self._empty_daily_summary(date_str)
        if len(rows) == 1:
            return rows[0]
        return self._aggregate_summary_rows(rows, date_str, fresh_within_sec=fresh_within_sec)

    def get_site_daily_summaries(self, date_str=None):
        """Return every raw per-site summary row for a date (used by per-site views/tests)."""
        date_str = date_str or datetime.now().strftime("%Y-%m-%d")
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM occupancy_daily_summary WHERE date = ? ORDER BY site_id ASC",
                (date_str,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_occupancy_checkpoint(self, known_inside, unknown_inside=0, site_id="local",
                                  date_str=None, last_event_id=None, seeded_known=0):
        """Persist the identity set currently inside so a restart does not drift occupancy."""
        now = datetime.now()
        date_str = date_str or now.strftime("%Y-%m-%d")
        site_val = str(site_id).strip()[:100] if site_id else "local"
        payload = json.dumps(sorted({str(pid) for pid in (known_inside or [])}))
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO occupancy_checkpoint (
                    site_id, date, known_inside, seeded_known, unknown_inside, last_event_id, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(site_id, date) DO UPDATE SET
                    known_inside = excluded.known_inside,
                    seeded_known = excluded.seeded_known,
                    unknown_inside = excluded.unknown_inside,
                    last_event_id = excluded.last_event_id,
                    updated_at = excluded.updated_at
                """,
                (
                    site_val,
                    date_str,
                    payload,
                    max(0, int(seeded_known or 0)),
                    max(0, int(unknown_inside or 0)),
                    int(last_event_id) if last_event_id is not None else None,
                    now.strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )

    def get_occupancy_checkpoint(self, site_id="local", date_str=None):
        """Load a persisted occupancy checkpoint for today, or None if it is absent/stale."""
        date_str = date_str or datetime.now().strftime("%Y-%m-%d")
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM occupancy_checkpoint WHERE site_id = ? AND date = ?",
                (str(site_id), date_str),
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        try:
            known = json.loads(item.get("known_inside") or "[]")
        except (TypeError, ValueError):
            known = []
        item["known_inside"] = [str(pid) for pid in known if pid]
        item["seeded_known"] = max(0, int(item.get("seeded_known", 0) or 0))
        item["unknown_inside"] = max(0, int(item.get("unknown_inside", 0) or 0))
        return item

    def clear_occupancy_checkpoint(self, site_id="local", date_str=None):
        """Remove the checkpoint for a site/date (used by a manual/global reset)."""
        date_str = date_str or datetime.now().strftime("%Y-%m-%d")
        with self.get_connection() as conn:
            conn.execute(
                "DELETE FROM occupancy_checkpoint WHERE site_id = ? AND date = ?",
                (str(site_id), date_str),
            )

    def reset_today_counts(self, date_str=None, site_id=None):
        """
        Reset occupancy counters for a date.

        ``site_id`` resets only that site; omitting it performs a global reset of every
        site row for the date (cloud dashboard behaviour) and clears checkpoints.
        """
        date_str = date_str or datetime.now().strftime("%Y-%m-%d")
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if site_id is not None:
            self.update_daily_summary(0, 0, 0, 0, 0, 0, date_str=date_str, site_id=site_id)
            self.clear_occupancy_checkpoint(site_id, date_str=date_str)
            return
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE occupancy_daily_summary
                SET total_entries = 0, total_exits = 0, peak_occupancy = 0,
                    current_occupancy = 0, known_inside = 0, unknown_inside = 0,
                    last_updated = ?
                WHERE date = ?
                """,
                (now_str, date_str),
            )
            if cursor.rowcount == 0:
                conn.execute(
                    """
                    INSERT INTO occupancy_daily_summary (
                        date, site_id, total_entries, total_exits, peak_occupancy,
                        current_occupancy, known_inside, unknown_inside, last_updated
                    ) VALUES (?, 'local', 0, 0, 0, 0, 0, 0, ?)
                    """,
                    (date_str, now_str),
                )
            conn.execute("DELETE FROM occupancy_checkpoint WHERE date = ?", (date_str,))

    def get_recent_events(self, limit=50, date_str=None):
        """Retrieve recent occupancy events."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if date_str:
                cursor.execute("""
                SELECT * FROM occupancy_events
                WHERE date = ?
                ORDER BY id DESC LIMIT ?
                """, (date_str, limit))
            else:
                cursor.execute("""
                SELECT * FROM occupancy_events
                ORDER BY id DESC LIMIT ?
                """, (limit,))
            return [dict(r) for r in cursor.fetchall()]

    def upgrade_entry_event_identity(self, track_id, person_id, person_name, confidence=0.0, date_str=None, camera_id=None):
        """
        Retroactively update a track's latest UNKNOWN ENTRY event to KNOWN
        and mark daily attendance for the recognized employee.
        """
        now = datetime.now()
        date_str = date_str or now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")
        cam_id_val = str(camera_id).strip()[:80] if camera_id else None
        updated = False

        with self.get_connection() as conn:
            cursor = conn.cursor()
            if cam_id_val:
                cursor.execute(
                    """
                    SELECT id FROM occupancy_events
                    WHERE track_id = ? AND date = ? AND camera_id = ? AND event_type = 'ENTRY' AND person_type = 'UNKNOWN'
                    ORDER BY id DESC LIMIT 1
                    """,
                    (int(track_id), date_str, cam_id_val)
                )
            else:
                cursor.execute(
                    """
                    SELECT id FROM occupancy_events
                    WHERE track_id = ? AND date = ? AND event_type = 'ENTRY' AND person_type = 'UNKNOWN'
                    ORDER BY id DESC LIMIT 1
                    """,
                    (int(track_id), date_str)
                )
            row = cursor.fetchone()
            if row:
                cursor.execute(
                    """
                    UPDATE occupancy_events
                    SET person_type = 'KNOWN',
                        person_id = ?,
                        person_name = ?,
                        confidence = ?
                    WHERE id = ?
                    """,
                    (str(person_id), str(person_name), float(confidence or 0.0), row["id"])
                )
                updated = True

            if person_id and person_id != "UNKNOWN":
                cursor.execute(
                    "SELECT id FROM attendance WHERE employee_id = ? AND date = ?",
                    (str(person_id), date_str)
                )
                if not cursor.fetchone():
                    cursor.execute(
                        "INSERT INTO attendance (employee_id, date, time, camera_id, site_id) VALUES (?, ?, ?, ?, ?)",
                        (str(person_id), date_str, time_str, cam_id_val, "local")
                    )

        return updated

    # -------------------------------------------------------------------------
    # PHASE 2: ATTENDANCE ANALYTICS & REPORTING QUERIES
    # -------------------------------------------------------------------------
    def get_all_employees(self, include_inactive=False):
        """Retrieve list of registered employees ordered by employee_id."""
        with self.get_connection() as conn:
            sql = "SELECT * FROM employees"
            if not include_inactive:
                sql += " WHERE COALESCE(is_active, 1) = 1"
            sql += " ORDER BY employee_id ASC"
            rows = conn.execute(sql).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def calculate_late_minutes(arrival_time_str, late_threshold="09:00:00"):
        """Return late minutes (>0) when arrival_time_str exceeds late_threshold."""
        try:
            t_arr = datetime.strptime(str(arrival_time_str).strip(), "%H:%M:%S")
            t_thr = datetime.strptime(str(late_threshold).strip(), "%H:%M:%S")
            diff_sec = (t_arr - t_thr).total_seconds()
            return int(diff_sec // 60) if diff_sec > 0 else 0
        except (TypeError, ValueError) as exc:
            log.debug("Could not parse late minutes for arrival=%r: %s", arrival_time_str, exc)
            return 0

    def get_attendance_records(
        self,
        date_str=None,
        search_query=None,
        employee_id=None,
        department=None,
        status_filter=None,
        late_threshold="09:00:00",
    ):
        """
        Retrieve enriched attendance records joined with employees, including
        ON TIME / LATE status and late_minutes, or ABSENT employees when status_filter='ABSENT'.
        """
        status_norm = (status_filter or "ALL").strip().upper()
        target_date = date_str if date_str and str(date_str).upper() != "ALL" else None
        q = (search_query or "").strip().lower()
        eid_f = (employee_id or "").strip().lower()
        dept_f = (department or "ALL").strip()

        results = []

        if status_norm != "ABSENT":
            sql = """
            SELECT a.id, a.employee_id, a.date, a.time,
                   COALESCE(a.site_id, 'local') AS site_id,
                   a.camera_id,
                   COALESCE(e.name, a.employee_id) AS name,
                   COALESCE(e.department, '') AS department,
                   COALESCE(e.position, '') AS position
            FROM attendance a
            LEFT JOIN employees e ON a.employee_id = e.employee_id
            WHERE 1=1
              AND a.id = (
                  SELECT MIN(a2.id) FROM attendance a2
                  WHERE a2.employee_id = a.employee_id AND a2.date = a.date
              )
            """
            params = []
            if target_date:
                sql += " AND a.date = ?"
                params.append(target_date)
            sql += " ORDER BY a.date DESC, a.time ASC, a.id DESC"

            with self.get_connection() as conn:
                rows = conn.execute(sql, params).fetchall()

            for r in rows:
                item = dict(r)
                late_mins = self.calculate_late_minutes(item["time"], late_threshold)
                item["late_minutes"] = late_mins
                item["status"] = "LATE" if late_mins > 0 else "ON TIME"
                results.append(item)

        if status_norm in ("ALL", "ABSENT") and target_date and status_norm == "ABSENT":
            for emp in self.get_absent_employees(date_str=target_date):
                results.append({
                    "id": "-",
                    "employee_id": emp["employee_id"],
                    "name": emp.get("name", ""),
                    "department": emp.get("department", ""),
                    "position": emp.get("position", ""),
                    "date": target_date,
                    "time": "--:--:--",
                    "status": "ABSENT",
                    "late_minutes": 0,
                })

        filtered = []
        for item in results:
            if status_norm != "ALL" and item["status"] != status_norm:
                continue
            if dept_f and dept_f.upper() != "ALL" and item["department"].lower() != dept_f.lower():
                continue
            if eid_f and eid_f not in item["employee_id"].lower():
                continue
            if q:
                haystack = " ".join([
                    str(item.get("employee_id", "")),
                    str(item.get("name", "")),
                    str(item.get("department", "")),
                    str(item.get("position", "")),
                    str(item.get("status", "")),
                ]).lower()
                if q not in haystack:
                    continue
            filtered.append(item)

        return filtered

    def get_absent_employees(self, date_str=None):
        """Return registered employees with no attendance record on date_str."""
        date_str = date_str or datetime.now().strftime("%Y-%m-%d")
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT e.*
                FROM employees e
                WHERE COALESCE(e.is_active, 1) = 1
                  AND e.employee_id NOT IN (
                    SELECT DISTINCT employee_id FROM attendance WHERE date = ?
                )
                ORDER BY e.employee_id ASC
                """,
                (date_str,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_daily_attendance_summary(self, date_str=None, late_threshold="09:00:00"):
        """Compute daily attendance KPIs: total, present, absent, on_time, late, rate%."""
        date_str = date_str or datetime.now().strftime("%Y-%m-%d")
        employees = self.get_all_employees()
        total_employees = len(employees)

        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT a.employee_id, MIN(a.time) AS first_time
                FROM attendance a
                WHERE a.date = ?
                GROUP BY a.employee_id
                """,
                (date_str,),
            ).fetchall()

        present_map = {r["employee_id"]: r["first_time"] for r in rows}
        present_count = len(present_map)
        on_time_count = 0
        late_count = 0
        for first_t in present_map.values():
            if self.calculate_late_minutes(first_t, late_threshold) > 0:
                late_count += 1
            else:
                on_time_count += 1

        absent_list = [e for e in employees if e["employee_id"] not in present_map]
        absent_count = len(absent_list)
        attendance_rate = round((present_count / total_employees) * 100.0, 2) if total_employees > 0 else 0.0

        return {
            "date": date_str,
            "total_employees": total_employees,
            "present_count": present_count,
            "absent_count": absent_count,
            "on_time_count": on_time_count,
            "late_count": late_count,
            "attendance_rate": attendance_rate,
            "absent_employees": absent_list,
        }

    # -------------------------------------------------------------------------
    # PHASE 2: PENDING SNAPSHOTS & SECURITY ALERTS
    # -------------------------------------------------------------------------
    def record_pending_snapshot(self, track_id, snapshot_path, date_str=None, time_str=None, camera_id=None, camera_name=None):
        """Record an unverified person snapshot in the pending queue."""
        snap_str = str(snapshot_path).strip()
        if ".." in snap_str:
            raise ValueError("Unsafe snapshot path: Directory traversal not permitted.")

        now = datetime.now()
        date_str = date_str or now.strftime("%Y-%m-%d")
        time_str = time_str or now.strftime("%H:%M:%S")
        cam_id_val = str(camera_id).strip()[:80] if camera_id else None
        cam_name_val = str(camera_name).strip()[:120] if camera_name else None
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO pending_snapshots (track_id, snapshot_path, status, date, time, camera_id, camera_name)
                VALUES (?, ?, 'PENDING', ?, ?, ?, ?)
                """,
                (int(track_id), snap_str, date_str, time_str, cam_id_val, cam_name_val),
            )
            return cursor.lastrowid

    def get_pending_snapshots(self, status="PENDING"):
        """Retrieve pending snapshots filtered by status (or ALL)."""
        with self.get_connection() as conn:
            if status and str(status).upper() != "ALL":
                rows = conn.execute(
                    "SELECT * FROM pending_snapshots WHERE status = ? ORDER BY id DESC",
                    (str(status).upper(),),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM pending_snapshots ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def resolve_pending_snapshot(self, snapshot_id, new_status="REVIEWED"):
        """Update status of a pending snapshot record."""
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE pending_snapshots SET status = ? WHERE id = ?",
                (str(new_status).upper(), int(snapshot_id)),
            )

    def record_security_alert(
        self,
        alert_type,
        severity,
        message,
        track_id=None,
        details="",
        snapshot_path=None,
        date_str=None,
        time_str=None,
        edge_site_id=None,
        edge_row_id=None,
        camera_id=None,
        camera_name=None,
    ):
        """Record a security alert or capacity/unknown-visitor incident (idempotent for edge sync)."""
        snap_str = str(snapshot_path).strip() if snapshot_path else None
        if snap_str and ".." in snap_str:
            raise ValueError("Unsafe snapshot path in alert.")

        now = datetime.now()
        date_str = date_str or now.strftime("%Y-%m-%d")
        time_str = time_str or now.strftime("%H:%M:%S")
        site_val = str(edge_site_id).strip()[:100] if edge_site_id else None
        row_val = int(edge_row_id) if edge_row_id is not None else None
        cam_id_val = str(camera_id).strip()[:80] if camera_id else None
        cam_name_val = str(camera_name).strip()[:120] if camera_name else None

        with self.get_connection() as conn:
            cursor = conn.cursor()
            if site_val and row_val is not None:
                cursor.execute(
                    """
                    INSERT INTO security_alerts (
                        alert_type, severity, message, track_id, details,
                        snapshot_path, status, date, time, edge_site_id, edge_row_id,
                        camera_id, camera_name
                    ) VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(edge_site_id, edge_row_id) DO NOTHING
                    """,
                    (
                        str(alert_type).upper(),
                        str(severity).upper(),
                        str(message).strip()[:200],
                        int(track_id) if track_id is not None else None,
                        str(details or "").strip()[:500],
                        snap_str,
                        date_str,
                        time_str,
                        site_val,
                        row_val,
                        cam_id_val,
                        cam_name_val,
                    ),
                )
                if cursor.rowcount == 0:
                    return None
                return cursor.lastrowid

            cursor.execute(
                """
                INSERT INTO security_alerts (
                    alert_type, severity, message, track_id, details,
                    snapshot_path, status, date, time, camera_id, camera_name
                ) VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?)
                """,
                (
                    str(alert_type).upper(),
                    str(severity).upper(),
                    str(message).strip()[:200],
                    int(track_id) if track_id is not None else None,
                    str(details or "").strip()[:500],
                    snap_str,
                    date_str,
                    time_str,
                    cam_id_val,
                    cam_name_val,
                ),
            )
            return cursor.lastrowid

    def get_security_alerts(self, status=None, alert_type=None, date_str=None, limit=200):
        """Retrieve security alerts with optional status/type/date filters."""
        query = "SELECT * FROM security_alerts WHERE 1=1"
        params = []
        if status and str(status).upper() != "ALL":
            query += " AND status = ?"
            params.append(str(status).upper())
        if alert_type and str(alert_type).upper() != "ALL":
            query += " AND alert_type = ?"
            params.append(str(alert_type).upper())
        if date_str and str(date_str).upper() != "ALL":
            query += " AND date = ?"
            params.append(date_str)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        with self.get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_security_alert(self, alert_id):
        """Retrieve a single security alert by ID."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM security_alerts WHERE id = ?",
                (int(alert_id),),
            ).fetchone()
            return dict(row) if row else None

    def acknowledge_security_alert(self, alert_id, acknowledged_by="Security Admin", new_status="ACKNOWLEDGED"):
        """Acknowledge or update the status of a security alert."""
        ack_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE security_alerts
                SET status = ?, acknowledged_by = ?, acknowledged_at = ?
                WHERE id = ?
                """,
                (str(new_status).upper(), str(acknowledged_by).strip(), ack_time, int(alert_id)),
            )
            return cursor.rowcount > 0

    def mark_alert_and_snapshot_assigned(
        self,
        alert_id=None,
        snapshot_id=None,
        snapshot_path=None,
        acknowledged_by="Security Admin",
        assignment_note="",
    ):
        """Mark originating alert(s) as ACKNOWLEDGED and matching pending snapshot(s) as ENROLLED."""
        ack_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        actor = str(acknowledged_by or "Security Admin").strip()
        note = str(assignment_note or "").strip()[:300]
        snap_str = str(snapshot_path).strip() if snapshot_path else None

        with self.get_connection() as conn:
            if snapshot_id is not None:
                conn.execute(
                    "UPDATE pending_snapshots SET status = 'ENROLLED' WHERE id = ?",
                    (int(snapshot_id),),
                )
            elif snap_str:
                conn.execute(
                    "UPDATE pending_snapshots SET status = 'ENROLLED' WHERE snapshot_path = ? AND status = 'PENDING'",
                    (snap_str,),
                )

            target_alert_ids = []
            if alert_id is not None:
                target_alert_ids.append(int(alert_id))
            elif snap_str:
                rows = conn.execute(
                    "SELECT id FROM security_alerts WHERE snapshot_path = ? AND status = 'ACTIVE'",
                    (snap_str,),
                ).fetchall()
                target_alert_ids.extend(int(r["id"]) for r in rows)

            updated = 0
            for aid in target_alert_ids:
                row = conn.execute("SELECT details FROM security_alerts WHERE id = ?", (aid,)).fetchone()
                if not row:
                    continue
                existing_details = (row["details"] or "").strip()
                if note:
                    merged_details = f"{existing_details} | {note}".strip(" |") if existing_details else note
                else:
                    merged_details = existing_details
                cur = conn.execute(
                    """
                    UPDATE security_alerts
                    SET status = 'ACKNOWLEDGED', acknowledged_by = ?, acknowledged_at = ?, details = ?
                    WHERE id = ?
                    """,
                    (actor, ack_time, merged_details[:500], aid),
                )
                updated += cur.rowcount

            if snap_str and alert_id is not None:
                # Also resolve sibling ACTIVE alerts pointing at the same snapshot file
                conn.execute(
                    """
                    UPDATE security_alerts
                    SET status = 'ACKNOWLEDGED', acknowledged_by = ?, acknowledged_at = ?
                    WHERE snapshot_path = ? AND id != ? AND status = 'ACTIVE'
                    """,
                    (actor, ack_time, snap_str, int(alert_id)),
                )
            return updated > 0

    def dismiss_security_alert(self, alert_id, acknowledged_by="Security Admin", new_status="DISMISSED"):
        """Dismiss a security alert."""
        return self.acknowledge_security_alert(alert_id, acknowledged_by=acknowledged_by, new_status=new_status)

    # -------------------------------------------------------------------------
    # PHASE 2: MANAGEMENT KPI & RECOGNITION EVENT REPORTING
    # -------------------------------------------------------------------------
    def get_recognition_events(self, date_str=None, person_type=None, search_query=None, limit=300):
        """Retrieve recognition and occupancy events joined with employee metadata."""
        sql = """
        SELECT o.*,
               COALESCE(e.department, '') AS department,
               COALESCE(e.position, '') AS position
        FROM occupancy_events o
        LEFT JOIN employees e ON o.person_id = e.employee_id
        WHERE 1=1
        """
        params = []
        if date_str and str(date_str).upper() != "ALL":
            sql += " AND o.date = ?"
            params.append(date_str)
        if person_type and str(person_type).upper() != "ALL":
            sql += " AND o.person_type = ?"
            params.append(str(person_type).upper())
        sql += " ORDER BY o.id DESC LIMIT ?"
        params.append(int(limit))

        with self.get_connection() as conn:
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]

        q = (search_query or "").strip().lower()
        if not q:
            return rows

        return [
            r for r in rows
            if q in " ".join([
                str(r.get("track_id", "")),
                str(r.get("person_id", "")),
                str(r.get("person_name", "")),
                str(r.get("department", "")),
                str(r.get("event_type", "")),
            ]).lower()
        ]

    def get_management_kpis(self, date_str=None, late_threshold="09:00:00"):
        """Aggregate executive management KPIs and department attendance breakdown."""
        date_str = date_str or datetime.now().strftime("%Y-%m-%d")
        att_summary = self.get_daily_attendance_summary(date_str=date_str, late_threshold=late_threshold)
        occ_summary = self.get_daily_summary(date_str=date_str)

        employees = self.get_all_employees()
        with self.get_connection() as conn:
            att_rows = conn.execute(
                """
                SELECT employee_id, MIN(time) AS first_time
                FROM attendance
                WHERE date = ?
                GROUP BY employee_id
                """,
                (date_str,),
            ).fetchall()
            active_alerts = conn.execute(
                "SELECT COUNT(*) FROM security_alerts WHERE status = 'ACTIVE'"
            ).fetchone()[0]
            pending_snaps = conn.execute(
                "SELECT COUNT(*) FROM pending_snapshots WHERE status = 'PENDING'"
            ).fetchone()[0]

        present_map = {r["employee_id"]: r["first_time"] for r in att_rows}
        dept_stats = {}
        for emp in employees:
            dept = (emp.get("department") or "Unassigned").strip() or "Unassigned"
            if dept not in dept_stats:
                dept_stats[dept] = {"total": 0, "present": 0, "absent": 0, "late": 0, "on_time": 0, "attendance_rate": 0.0}
            dept_stats[dept]["total"] += 1
            eid = emp["employee_id"]
            if eid in present_map:
                dept_stats[dept]["present"] += 1
                if self.calculate_late_minutes(present_map[eid], late_threshold) > 0:
                    dept_stats[dept]["late"] += 1
                else:
                    dept_stats[dept]["on_time"] += 1
            else:
                dept_stats[dept]["absent"] += 1

        for _dept, st in dept_stats.items():
            st["attendance_rate"] = round((st["present"] / st["total"]) * 100.0, 2) if st["total"] > 0 else 0.0

        return {
            "date": date_str,
            "total_employees": att_summary["total_employees"],
            "present_today": att_summary["present_count"],
            "absent_today": att_summary["absent_count"],
            "on_time_today": att_summary["on_time_count"],
            "late_today": att_summary["late_count"],
            "attendance_rate": att_summary["attendance_rate"],
            "current_occupancy": occ_summary.get("current_occupancy", 0),
            "known_inside": occ_summary.get("known_inside", 0),
            "unknown_inside": occ_summary.get("unknown_inside", 0),
            "total_entries": occ_summary.get("total_entries", 0),
            "total_exits": occ_summary.get("total_exits", 0),
            "peak_occupancy": occ_summary.get("peak_occupancy", 0),
            "active_alerts": active_alerts,
            "pending_snapshots": pending_snaps,
            "department_stats": dept_stats,
        }

    # -------------------------------------------------------------------------
    # FACE EMBEDDINGS GALLERY STORAGE (STAGED RECOGNITION)
    # -------------------------------------------------------------------------
    def save_face_embedding(
        self,
        employee_id,
        model_name,
        model_version,
        embedding_bytes,
        quality_score=1.0,
        source_file="",
        dim=None,
    ):
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        raw_bytes = bytes(embedding_bytes)
        computed_dim = int(dim) if dim is not None else (len(raw_bytes) // 4)
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO face_embeddings (
                    employee_id, model_name, model_version, embedding, dim, quality_score, source_file, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(employee_id),
                    str(model_name),
                    str(model_version),
                    raw_bytes,
                    computed_dim,
                    float(quality_score or 0.0),
                    str(source_file or ""),
                    created_at,
                ),
            )
            return cursor.lastrowid

    def get_face_embeddings(self, model_name=None, employee_id=None):
        sql = "SELECT * FROM face_embeddings WHERE 1=1"
        params = []
        if model_name:
            sql += " AND model_name = ?"
            params.append(str(model_name))
        if employee_id:
            sql += " AND employee_id = ?"
            params.append(str(employee_id))
        sql += " ORDER BY id ASC"
        with self.get_connection() as conn:
            rows = []
            for r in conn.execute(sql, params).fetchall():
                item = dict(r)
                if item.get("dim") is None and item.get("embedding") is not None:
                    item["dim"] = len(bytes(item["embedding"])) // 4
                rows.append(item)
            return rows

    def find_similar_employee_embedding(
        self,
        query_vec,
        model_name="sface",
        threshold=0.52,
        exclude_employee_id=None,
    ):
        """
        Compare a candidate float32 embedding against stored active employee embeddings
        to detect potential duplicate-person enrollments across different IDs.
        """
        if query_vec is None:
            return []
        import numpy as np

        q = np.asarray(query_vec, dtype=np.float32).ravel()
        q_norm = float(np.linalg.norm(q))
        if q.size == 0 or q_norm <= 1e-8:
            return []
        q = q / q_norm

        exclude_norm = str(exclude_employee_id).strip().lower() if exclude_employee_id else None
        rows = self.get_face_embeddings(model_name=model_name)
        best_by_emp = {}

        for row in rows:
            eid = str(row.get("employee_id") or "")
            if not eid or (exclude_norm and eid.strip().lower() == exclude_norm):
                continue
            raw_emb = row.get("embedding")
            if not raw_emb:
                continue
            expected_dim = row.get("dim")
            vec = np.frombuffer(bytes(raw_emb), dtype=np.float32)
            if expected_dim is not None and vec.size != int(expected_dim):
                log.warning("Skipping embedding id=%s for %s: dim mismatch (%s vs %s)", row.get("id"), eid, vec.size, expected_dim)
                continue
            if vec.size != q.size:
                log.debug("Skipping embedding id=%s for %s: size %s != query size %s", row.get("id"), eid, vec.size, q.size)
                continue
            v_norm = float(np.linalg.norm(vec))
            if v_norm <= 1e-8:
                continue
            sim = float(np.dot(q, vec / v_norm))
            if eid not in best_by_emp or sim > best_by_emp[eid]:
                best_by_emp[eid] = sim

        matches = []
        thr = float(threshold)
        for eid, sim in best_by_emp.items():
            if sim < thr:
                continue
            emp = self.get_employee(eid)
            if emp is None:
                continue
            matches.append(
                {
                    "employee_id": eid,
                    "name": emp.get("name", ""),
                    "department": emp.get("department", ""),
                    "position": emp.get("position", ""),
                    "similarity": round(sim, 4),
                }
            )
        matches.sort(key=lambda item: item["similarity"], reverse=True)
        return matches

    def clear_face_embeddings(self, model_name=None, employee_id=None):
        sql = "DELETE FROM face_embeddings WHERE 1=1"
        params = []
        if model_name:
            sql += " AND model_name = ?"
            params.append(str(model_name))
        if employee_id:
            sql += " AND employee_id = ?"
            params.append(str(employee_id))
        with self.get_connection() as conn:
            conn.execute(sql, params)

    # -------------------------------------------------------------------------
    # PRODUCTION HARDENING: AUDIT LOGGING & SYSTEM TABLE METRICS
    # -------------------------------------------------------------------------
    def record_audit_log(
        self,
        username,
        action,
        role="Unknown",
        target="",
        details="",
        ip_address="",
        status="SUCCESS",
        date_str=None,
        time_str=None,
    ):
        """Persist an immutable audit log entry for a user or system action."""
        now = datetime.now()
        date_str = date_str or now.strftime("%Y-%m-%d")
        time_str = time_str or now.strftime("%H:%M:%S")
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO audit_logs (
                    username, role, action, target, details, ip_address, status, date, time
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(username or "anonymous").strip()[:100],
                    str(role or "Unknown").strip()[:50],
                    str(action or "").strip().upper()[:80],
                    str(target or "").strip()[:150],
                    str(details or "").strip()[:500],
                    str(ip_address or "").strip()[:64],
                    str(status or "SUCCESS").strip().upper()[:30],
                    date_str,
                    time_str,
                ),
            )
            return cursor.lastrowid

    def get_audit_logs(self, action=None, username=None, date_str=None, limit=300):
        """Retrieve recent audit log records with optional filtering."""
        query = "SELECT * FROM audit_logs WHERE 1=1"
        params = []
        if action and str(action).upper() != "ALL":
            query += " AND action = ?"
            params.append(str(action).upper())
        if username:
            query += " AND LOWER(username) LIKE ?"
            params.append(f"%{str(username).strip().lower()}%")
        if date_str and str(date_str).upper() != "ALL":
            query += " AND date = ?"
            params.append(date_str)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        with self.get_connection() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def get_system_table_counts(self):
        """Return row counts across core operational tables for system health monitoring."""
        table_names = [
            "employees",
            "attendance",
            "occupancy_events",
            "security_alerts",
            "pending_snapshots",
            "audit_logs",
        ]
        counts = {}
        with self.get_connection() as conn:
            for tbl in table_names:
                try:
                    counts[tbl] = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                except Exception as exc:
                    log.debug("Failed to count rows in table %s: %s", tbl, exc)
                    counts[tbl] = 0
            try:
                counts["app_users"] = conn.execute("SELECT COUNT(*) FROM app_users").fetchone()[0]
            except Exception as exc:
                log.debug("Failed to count rows in table app_users: %s", exc)
                counts["app_users"] = 0
        return counts

# Singleton global instance
db = DatabaseManager()

if __name__ == "__main__":
    print(f"Database initialized at: {db.db_path}")
    summary = db.get_daily_summary()
    print("Today's Occupancy Summary:", summary)
