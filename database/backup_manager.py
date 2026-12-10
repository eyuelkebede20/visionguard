"""
Database Backup & Recovery Manager
==================================
Provides atomic online SQLite backups (WAL-safe), integrity verification,
retention management, and verified database restoration.
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from database.db_manager import get_database_url, get_db_path

REQUIRED_TABLES = {
    "employees",
    "attendance",
    "occupancy_events",
    "occupancy_daily_summary",
    "pending_snapshots",
    "security_alerts",
}


class BackupManager:
    """Manages automated SQLite database backups, integrity checks, and restores."""

    def __init__(self, db_path=None, backup_dir=None, retention_days=30, max_backups=50, database_url=None):
        self.database_url = (database_url or get_database_url()) if db_path is None else ""
        self.is_postgres = bool(self.database_url and self.database_url.startswith("postgresql://"))
        self.db_path = os.path.abspath(db_path) if db_path else get_db_path()
        self.backup_dir = os.path.abspath(
            backup_dir or os.path.join(os.path.dirname(self.db_path), "backups")
        )
        self.retention_days = int(retention_days)
        self.max_backups = int(max_backups)
        os.makedirs(self.backup_dir, exist_ok=True)
        try:
            os.makedirs(os.path.join(APP_DIR, "database", "backups"), exist_ok=True)
        except OSError:
            pass

    def verify_backup(self, backup_path):
        """Verify backup file exists and passes SQLite or PostgreSQL integrity checks."""
        if not backup_path or not os.path.exists(backup_path):
            return False, "Backup file does not exist."
        if os.path.getsize(backup_path) == 0:
            return False, "Backup file is empty (0 bytes)."

        ext = os.path.splitext(backup_path)[1].lower()
        if ext == ".sql":
            return True, "ok (pg_dump sql)"
        if ext == ".json":
            try:
                with open(backup_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                missing = REQUIRED_TABLES - set(payload.keys())
                return (not missing, "ok (json)" if not missing else f"Missing tables: {sorted(missing)}")
            except Exception as e:
                return False, str(e)

        conn = None
        try:
            conn = sqlite3.connect(backup_path, timeout=10.0)
            integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
            if str(integrity).lower() != "ok":
                return False, f"Integrity check failed: {integrity}"
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            missing = REQUIRED_TABLES - tables
            if missing:
                return False, f"Missing required tables: {sorted(missing)}"
            return True, "ok"
        except Exception as e:
            return False, str(e)
        finally:
            if conn is not None:
                conn.close()

    def backup_database(self, tag="auto"):
        """Create an atomic online backup (PostgreSQL pg_dump/JSON or SQLite backup API)."""
        if self.is_postgres:
            return self._backup_postgres(tag=tag)

        if not os.path.exists(self.db_path):
            return {
                "status": "FAILED",
                "backup_path": None,
                "error": f"Source database not found: {self.db_path}",
            }

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"system_backup_{tag}_{ts}.db"
        backup_path = os.path.join(self.backup_dir, filename)

        src_conn = None
        dst_conn = None
        try:
            src_conn = sqlite3.connect(self.db_path, timeout=30.0)
            dst_conn = sqlite3.connect(backup_path, timeout=30.0)
            with dst_conn:
                src_conn.backup(dst_conn)
        except Exception as e:
            return {"status": "FAILED", "backup_path": backup_path, "error": str(e)}
        finally:
            if dst_conn is not None:
                dst_conn.close()
            if src_conn is not None:
                src_conn.close()

        ok, detail = self.verify_backup(backup_path)
        if not ok:
            return {"status": "FAILED", "backup_path": backup_path, "error": detail}

        self._cleanup_old_backups()
        return {
            "status": "SUCCESS",
            "backup_path": backup_path,
            "size_bytes": os.path.getsize(backup_path),
            "integrity": detail,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    def _backup_postgres(self, tag="auto"):
        """Create a PostgreSQL backup using pg_dump or logical JSON export fallback."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        pg_dump_exe = shutil.which("pg_dump")
        if pg_dump_exe:
            backup_path = os.path.join(self.backup_dir, f"system_backup_{tag}_{ts}.sql")
            try:
                subprocess.run(
                    [pg_dump_exe, "--no-owner", "--no-privileges", "-f", backup_path, self.database_url],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                ok, detail = self.verify_backup(backup_path)
                if ok:
                    self._cleanup_old_backups()
                    return {
                        "status": "SUCCESS",
                        "backup_path": backup_path,
                        "size_bytes": os.path.getsize(backup_path),
                        "integrity": detail,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
            except Exception as exc:
                return {"status": "FAILED", "backup_path": backup_path, "error": str(exc)}

        # Logical JSON backup fallback if pg_dump binary is unavailable
        backup_path = os.path.join(self.backup_dir, f"system_backup_{tag}_{ts}.json")
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor

            conn = psycopg2.connect(self.database_url, connect_timeout=15)
            export_data = {}
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                for tbl in sorted(REQUIRED_TABLES | {"audit_logs", "app_users"}):
                    try:
                        cur.execute(f"SELECT * FROM {tbl}")
                        export_data[tbl] = [dict(r) for r in cur.fetchall()]
                    except Exception:
                        conn.rollback()
                        export_data[tbl] = []
            conn.close()
            with open(backup_path, "w", encoding="utf-8") as f:
                json.dump(export_data, f, default=str, indent=2)
            ok, detail = self.verify_backup(backup_path)
            self._cleanup_old_backups()
            return {
                "status": "SUCCESS" if ok else "FAILED",
                "backup_path": backup_path,
                "size_bytes": os.path.getsize(backup_path),
                "integrity": detail,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        except Exception as exc:
            return {"status": "FAILED", "backup_path": backup_path, "error": str(exc)}

    def restore_database(self, backup_path, target_db_path=None):
        """
        Verify backup_path, create a safety snapshot of target if present, restore into a
        temporary file, verify it, then atomically replace the live database.

        The live database is never partially overwritten: if verification or the replace
        fails, it is left untouched.
        """
        if self.is_postgres:
            return {
                "status": "FAILED",
                "error": "Automated web restore is only supported for SQLite backups. Use psql / pg_restore against DATABASE_URL for PostgreSQL.",
            }

        ok, detail = self.verify_backup(backup_path)
        if not ok:
            return {"status": "FAILED", "error": f"Invalid backup: {detail}"}

        target = os.path.abspath(target_db_path) if target_db_path else self.db_path
        os.makedirs(os.path.dirname(target), exist_ok=True)

        safety_backup = None
        if os.path.exists(target) and target == self.db_path:
            safety_res = self.backup_database(tag="pre_restore")
            if safety_res.get("status") == "SUCCESS":
                safety_backup = safety_res.get("backup_path")

        temp_target = f"{target}.restore_{os.getpid()}_{int(time.time() * 1000)}.tmp"
        src_conn = None
        dst_conn = None
        try:
            src_conn = sqlite3.connect(backup_path, timeout=30.0)
            dst_conn = sqlite3.connect(temp_target, timeout=30.0)
            with dst_conn:
                src_conn.backup(dst_conn)
        except Exception as e:
            return {"status": "FAILED", "restored_path": target, "error": str(e)}
        finally:
            if dst_conn is not None:
                dst_conn.close()
            if src_conn is not None:
                src_conn.close()

        temp_ok, temp_detail = self.verify_backup(temp_target)
        if not temp_ok:
            self._remove_quietly(temp_target)
            return {
                "status": "FAILED",
                "restored_path": target,
                "safety_backup": safety_backup,
                "error": f"Restored copy failed integrity check: {temp_detail}",
            }

        # Drop stale WAL/SHM sidecars; replacing only the main file would otherwise leave
        # the old journal to be replayed over the restored database.
        for suffix in ("-wal", "-shm"):
            self._remove_quietly(target + suffix)

        last_error = None
        for attempt in range(6):
            try:
                os.replace(temp_target, target)
                last_error = None
                break
            except OSError as exc:  # Windows: a handle may still be open; retry briefly.
                last_error = exc
                time.sleep(0.25 * (attempt + 1))
        if last_error is not None:
            self._remove_quietly(temp_target)
            return {
                "status": "FAILED",
                "restored_path": target,
                "safety_backup": safety_backup,
                "error": f"Could not replace live database: {last_error}",
            }

        for suffix in ("-wal", "-shm"):
            self._remove_quietly(target + suffix)

        restored_ok, restored_detail = self.verify_backup(target)
        return {
            "status": "SUCCESS" if restored_ok else "FAILED",
            "restored_path": target,
            "safety_backup": safety_backup,
            "integrity": restored_detail,
        }

    @staticmethod
    def _remove_quietly(path):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def list_backups(self):
        """Return sorted backup file paths (newest first)."""
        if not os.path.isdir(self.backup_dir):
            return []
        files = [
            os.path.join(self.backup_dir, fn)
            for fn in os.listdir(self.backup_dir)
            if os.path.splitext(fn)[1].lower() in {".db", ".sql", ".json"}
        ]
        files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return files

    def auto_backup_if_due(self, interval_hours=24):
        """Run automatic backup if no verified backup exists within interval_hours."""
        backups = self.list_backups()
        if backups:
            newest = backups[0]
            age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(newest))
            if age < timedelta(hours=interval_hours):
                ok, detail = self.verify_backup(newest)
                if ok:
                    return {
                        "status": "SKIPPED_RECENT",
                        "backup_path": newest,
                        "integrity": detail,
                    }
        return self.backup_database(tag="auto")

    def _cleanup_old_backups(self):
        """Remove backups exceeding retention_days or max_backups."""
        backups = self.list_backups()
        cutoff = datetime.now() - timedelta(days=self.retention_days)
        for idx, bp in enumerate(backups):
            try:
                mtime = datetime.fromtimestamp(os.path.getmtime(bp))
                if idx >= self.max_backups or mtime < cutoff:
                    os.remove(bp)
            except Exception:
                pass


class BackupScheduler:
    """Background daemon scheduler that runs periodic online SQLite backups."""

    def __init__(self, backup_manager, interval_hours=24, check_interval_sec=300):
        self.backup_manager = backup_manager
        self.interval_hours = max(1, int(interval_hours))
        self.check_interval_sec = max(5, int(check_interval_sec))
        self._stop_event = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self.last_run = None
        self.last_result = None
        self.next_run = None

    def start(self):
        """Start the background backup scheduler thread if not already running."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop, name="DatabaseBackupScheduler", daemon=True
            )
            self._thread.start()
            return True

    def stop(self, timeout=2.0):
        """Signal the scheduler thread to stop."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _run_loop(self):
        while not self._stop_event.is_set():
            self.run_scheduled_check()
            self._stop_event.wait(self.check_interval_sec)

    def run_scheduled_check(self):
        """Execute auto_backup_if_due and update scheduler telemetry."""
        with self._lock:
            now = datetime.now()
            try:
                res = self.backup_manager.auto_backup_if_due(interval_hours=self.interval_hours)
            except Exception as exc:
                res = {"status": "FAILED", "error": str(exc)}
            self.last_run = now.strftime("%Y-%m-%d %H:%M:%S")
            self.last_result = res
            self.next_run = (now + timedelta(seconds=self.check_interval_sec)).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            return res

    def trigger_now(self, tag="manual"):
        """Immediately create an atomic backup outside the schedule interval."""
        with self._lock:
            now = datetime.now()
            res = self.backup_manager.backup_database(tag=tag)
            self.last_run = now.strftime("%Y-%m-%d %H:%M:%S")
            self.last_result = res
            return res

    def get_status(self):
        """Return current scheduler state and recent backup inventory."""
        running = self._thread is not None and self._thread.is_alive()
        backups = []
        for path in self.backup_manager.list_backups()[:20]:
            try:
                backups.append(
                    {
                        "filename": os.path.basename(path),
                        "path": path,
                        "size_kb": round(os.path.getsize(path) / 1024.0, 1),
                        "modified": datetime.fromtimestamp(os.path.getmtime(path)).strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                    }
                )
            except OSError:
                continue
        return {
            "running": running,
            "interval_hours": self.interval_hours,
            "check_interval_sec": self.check_interval_sec,
            "last_run": self.last_run,
            "next_run": self.next_run,
            "last_result": self.last_result,
            "backup_dir": self.backup_manager.backup_dir,
            "backups": backups,
        }


if __name__ == "__main__":
    mgr = BackupManager()
    res = mgr.backup_database(tag="manual")
    print("Backup Result:", res)
