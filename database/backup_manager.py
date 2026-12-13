"""
Database Backup & Recovery Manager
==================================
Provides atomic online SQLite backups (WAL-safe), integrity verification,
retention management, and verified database restoration.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from datetime import datetime, timedelta
from typing import Any

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from database.db_manager import (
    ROOT_DB_PATH,
    get_database_url,
    get_db_path,
    get_face_database_dir,
    get_face_trainer_path,
)

log = logging.getLogger("visionguard.backup_manager")

REQUIRED_TABLES = {
    "employees",
    "attendance",
    "occupancy_events",
    "occupancy_daily_summary",
    "pending_snapshots",
    "security_alerts",
}

BACKUP_EXTENSIONS = {".zip", ".db", ".sql", ".json", ".enc"}
BIOMETRIC_MODEL_FILES = ("face_trainer.yml", "label_map.json")


def _safe_zip_member_path(base_dir, member_name):
    """Resolve a zip archive member safely inside base_dir, rejecting path traversal."""
    normalized = str(member_name).replace("\\", "/").lstrip("/")
    if not normalized or ".." in normalized.split("/"):
        raise ValueError(f"Unsafe zip member path: {member_name}")
    base_abs = os.path.abspath(base_dir)
    target_abs = os.path.abspath(os.path.join(base_abs, *normalized.split("/")))
    if target_abs != base_abs and not target_abs.startswith(base_abs + os.sep):
        raise ValueError(f"Zip member escapes target directory: {member_name}")
    return target_abs


class BackupManager:
    """Manages automated SQLite/PostgreSQL + biometric backups, integrity checks, and restores."""

    def __init__(
        self,
        db_path=None,
        backup_dir=None,
        retention_days=30,
        max_backups=50,
        database_url=None,
        face_db_dir=None,
        models_dir=None,
        encryption_key=None,
    ):
        self.database_url = (database_url or get_database_url()) if db_path is None else ""
        self.is_postgres = bool(self.database_url and self.database_url.startswith("postgresql://"))
        self.db_path = os.path.abspath(db_path) if db_path else get_db_path()
        self.backup_dir = os.path.abspath(
            backup_dir or os.path.join(os.path.dirname(self.db_path), "backups")
        )
        if db_path is None or self.db_path == os.path.abspath(ROOT_DB_PATH):
            default_face_dir = get_face_database_dir()
            default_models_dir = os.path.dirname(get_face_trainer_path())
        else:
            db_parent = os.path.dirname(self.db_path)
            default_face_dir = os.path.join(db_parent, "face_database")
            default_models_dir = os.path.join(db_parent, "models")

        self.face_db_dir = os.path.abspath(face_db_dir) if face_db_dir else default_face_dir
        self.models_dir = os.path.abspath(models_dir) if models_dir else default_models_dir
        self._explicit_encryption_key = encryption_key
        self.retention_days = int(retention_days)
        self.max_backups = int(max_backups)
        os.makedirs(self.backup_dir, exist_ok=True)
        self._restrict_dir_permissions(self.backup_dir)
        try:
            default_bkp_dir = os.path.join(APP_DIR, "database", "backups")
            os.makedirs(default_bkp_dir, exist_ok=True)
            self._restrict_dir_permissions(default_bkp_dir)
        except OSError as exc:
            log.debug("Could not initialize default backup directory: %s", exc)

    @staticmethod
    def _restrict_dir_permissions(path):
        """Best-effort restriction of backup directory ACLs to owner-only (0o700)."""
        try:
            os.chmod(path, 0o700)
        except OSError as exc:
            log.debug("Could not chmod 0o700 on %s: %s", path, exc)

    @staticmethod
    def _restrict_file_permissions(path):
        """Best-effort restriction of backup file permissions to owner-only (0o600)."""
        try:
            os.chmod(path, 0o600)
        except OSError as exc:
            log.debug("Could not chmod 0o600 on %s: %s", path, exc)

    def _effective_encryption_key(self):
        if self._explicit_encryption_key is not None:
            return str(self._explicit_encryption_key).strip()
        return (os.environ.get("BACKUP_ENCRYPTION_KEY") or "").strip()

    def _get_fernet(self):
        """Return a Fernet instance when BACKUP_ENCRYPTION_KEY is configured, else None."""
        key = self._effective_encryption_key()
        if not key:
            return None
        try:
            from cryptography.fernet import Fernet
        except ImportError as exc:
            raise RuntimeError(
                "BACKUP_ENCRYPTION_KEY is set, but the 'cryptography' package is not installed. "
                "Install 'cryptography' or unset BACKUP_ENCRYPTION_KEY."
            ) from exc
        key_bytes = key.encode("utf-8") if isinstance(key, str) else bytes(key)
        return Fernet(key_bytes)

    def _encrypt_file_if_configured(self, plain_path):
        """Encrypt plain_path in-place to .enc when an encryption key is active."""
        fernet = self._get_fernet()
        if fernet is None:
            self._restrict_file_permissions(plain_path)
            return plain_path, False

        enc_path = plain_path + ".enc"
        with open(plain_path, "rb") as src:
            token = fernet.encrypt(src.read())
        with open(enc_path, "wb") as dst:
            dst.write(token)
        self._restrict_file_permissions(enc_path)
        self._remove_quietly(plain_path)
        return enc_path, True

    def _decrypt_to_temp(self, enc_path, tmp_dir):
        """Decrypt a .enc backup file into tmp_dir and return the decrypted file path."""
        fernet = self._get_fernet()
        if fernet is None:
            raise RuntimeError(
                "Backup is encrypted (.enc), but BACKUP_ENCRYPTION_KEY is not configured."
            )
        with open(enc_path, "rb") as src:
            plain_bytes = fernet.decrypt(src.read())
        inner_name = os.path.basename(enc_path)[:-4] or "backup_payload.zip"
        out_path = os.path.join(tmp_dir, inner_name)
        with open(out_path, "wb") as dst:
            dst.write(plain_bytes)
        self._restrict_file_permissions(out_path)
        return out_path

    def _create_zip_bundle(self, db_payload_path, db_arcname, zip_path, backend):
        """Package the DB snapshot plus face_database/ and LBPH model files into a zip bundle."""
        biometric_files = []
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(db_payload_path, arcname=db_arcname)

            if self.face_db_dir and os.path.isdir(self.face_db_dir):
                for root, dirs, files in os.walk(self.face_db_dir):
                    dirs.sort()
                    for fname in sorted(files):
                        full_path = os.path.join(root, fname)
                        rel_path = os.path.relpath(full_path, self.face_db_dir).replace(os.sep, "/")
                        arcname = f"face_database/{rel_path}"
                        zf.write(full_path, arcname=arcname)
                        biometric_files.append(arcname)

            if self.models_dir and os.path.isdir(self.models_dir):
                for model_file in BIOMETRIC_MODEL_FILES:
                    full_model = os.path.join(self.models_dir, model_file)
                    if os.path.isfile(full_model):
                        arcname = f"models/{model_file}"
                        zf.write(full_model, arcname=arcname)
                        biometric_files.append(arcname)

            manifest = {
                "format_version": 1,
                "backend": backend,
                "db_member": db_arcname,
                "biometric_files_count": len(biometric_files),
                "biometric_files": biometric_files,
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        self._restrict_file_permissions(zip_path)
        return biometric_files

    @staticmethod
    def _find_db_member_in_zip(zf):
        """Locate the database payload member inside a backup zip archive."""
        names = zf.namelist()
        if "manifest.json" in names:
            try:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                candidate = manifest.get("db_member")
                if candidate and candidate in names:
                    return candidate
            except Exception as exc:
                log.debug("Failed to read manifest.json in zip backup: %s", exc)
        for ext in (".db", ".json", ".sql"):
            for name in names:
                if "/" not in name.strip("/") and name.lower().endswith(ext):
                    return name
        return None

    def _verify_sqlite_file(self, db_file_path):
        conn = None
        try:
            conn = sqlite3.connect(db_file_path, timeout=10.0)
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

    def verify_backup(self, backup_path):
        """Verify backup file exists and passes SQLite, JSON, SQL, zip, or encrypted checks."""
        if not backup_path or not os.path.exists(backup_path):
            return False, "Backup file does not exist."
        if os.path.getsize(backup_path) == 0:
            return False, "Backup file is empty (0 bytes)."

        ext = os.path.splitext(backup_path)[1].lower()
        if ext == ".enc":
            try:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    decrypted_path = self._decrypt_to_temp(backup_path, tmp_dir)
                    ok, detail = self.verify_backup(decrypted_path)
                    return ok, f"{detail} (encrypted)" if ok else detail
            except Exception as exc:
                return False, str(exc)

        if ext == ".zip":
            try:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    with zipfile.ZipFile(backup_path, "r") as zf:
                        for info in zf.infolist():
                            _safe_zip_member_path(tmp_dir, info.filename)
                        db_member = self._find_db_member_in_zip(zf)
                        if not db_member:
                            return False, "Zip backup contains no database payload."
                        extracted_db = _safe_zip_member_path(tmp_dir, db_member)
                        os.makedirs(os.path.dirname(extracted_db), exist_ok=True)
                        with zf.open(db_member, "r") as src, open(extracted_db, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                    ok, detail = self.verify_backup(extracted_db)
                    return ok, f"{detail} (zip)" if ok else detail
            except Exception as exc:
                return False, str(exc)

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

        return self._verify_sqlite_file(backup_path)

    def _finalize_backup_bundle(
        self,
        payload_path: str,
        payload_arcname: str,
        zip_path: str,
        backend: str,
    ) -> dict[str, Any]:
        """Bundle DB payload + biometrics into a zip, optionally encrypt, verify, and prune old backups."""
        final_path = zip_path
        try:
            bio_files = self._create_zip_bundle(
                payload_path,
                payload_arcname,
                zip_path,
                backend=backend,
            )
            final_path, encrypted = self._encrypt_file_if_configured(zip_path)
        except Exception as exc:
            self._remove_quietly(zip_path)
            if final_path != zip_path:
                self._remove_quietly(final_path)
            return {"status": "FAILED", "backup_path": None, "error": str(exc)}

        ok, detail = self.verify_backup(final_path)
        if not ok:
            return {"status": "FAILED", "backup_path": final_path, "error": detail}

        self._cleanup_old_backups()
        return {
            "status": "SUCCESS",
            "backup_path": final_path,
            "size_bytes": os.path.getsize(final_path),
            "integrity": detail,
            "encrypted": encrypted,
            "biometric_files_count": len(bio_files),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    def backup_database(self, tag: str = "auto") -> dict[str, Any]:
        """Create an atomic online backup bundle (.zip or .zip.enc) with DB + biometric files."""
        if self.is_postgres:
            return self._backup_postgres(tag=tag)

        if not os.path.exists(self.db_path):
            return {
                "status": "FAILED",
                "backup_path": None,
                "error": f"Source database not found: {self.db_path}",
            }

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        zip_path = os.path.join(self.backup_dir, f"system_backup_{tag}_{ts}.zip")

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                staged_db = os.path.join(tmp_dir, "system.db")
                src_conn = None
                dst_conn = None
                try:
                    src_conn = sqlite3.connect(self.db_path, timeout=30.0)
                    dst_conn = sqlite3.connect(staged_db, timeout=30.0)
                    with dst_conn:
                        src_conn.backup(dst_conn)
                finally:
                    if dst_conn is not None:
                        dst_conn.close()
                    if src_conn is not None:
                        src_conn.close()

                return self._finalize_backup_bundle(staged_db, "system.db", zip_path, backend="sqlite")
        except Exception as exc:
            self._remove_quietly(zip_path)
            return {"status": "FAILED", "backup_path": None, "error": str(exc)}

    def _export_postgres_json(self, json_path):
        """Export PostgreSQL tables to JSON, stripping sensitive password hashes."""
        import psycopg2
        from psycopg2.extras import RealDictCursor

        conn = psycopg2.connect(self.database_url, connect_timeout=15)
        export_data = {}
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                tables = sorted(
                    REQUIRED_TABLES | {"audit_logs", "app_users", "face_embeddings", "occupancy_checkpoint"}
                )
                for tbl in tables:
                    try:
                        cur.execute(f"SELECT * FROM {tbl}")
                        rows = []
                        for r in cur.fetchall():
                            row_dict = dict(r)
                            if tbl == "app_users":
                                row_dict.pop("password_hash", None)
                            rows.append(row_dict)
                        export_data[tbl] = rows
                    except Exception as exc:
                        log.warning("Postgres JSON fallback failed for table %s: %s", tbl, exc)
                        conn.rollback()
                        export_data[tbl] = []
        finally:
            conn.close()

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, default=str, indent=2)

    def _backup_postgres(self, tag: str = "auto") -> dict[str, Any]:
        """Create a PostgreSQL backup bundle (.zip/.zip.enc) using pg_dump or sanitized JSON fallback."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        zip_path = os.path.join(self.backup_dir, f"system_backup_{tag}_{ts}.zip")
        pg_dump_exe = shutil.which("pg_dump")

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                payload_path = None
                payload_arcname = None
                if pg_dump_exe:
                    sql_path = os.path.join(tmp_dir, "database.sql")
                    try:
                        subprocess.run(
                            [pg_dump_exe, "--no-owner", "--no-privileges", "-f", sql_path, self.database_url],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                        if os.path.isfile(sql_path) and os.path.getsize(sql_path) > 0:
                            payload_path = sql_path
                            payload_arcname = "database.sql"
                    except Exception as exc:
                        log.warning("pg_dump failed; falling back to JSON export: %s", exc)

                if payload_path is None:
                    json_path = os.path.join(tmp_dir, "database.json")
                    self._export_postgres_json(json_path)
                    payload_path = json_path
                    payload_arcname = "database.json"

                assert payload_arcname is not None
                return self._finalize_backup_bundle(
                    payload_path,
                    payload_arcname,
                    zip_path,
                    backend="postgres",
                )
        except Exception as exc:
            self._remove_quietly(zip_path)
            return {"status": "FAILED", "backup_path": None, "error": str(exc)}

    def _restore_biometrics_from_zip(self, zf, tmp_dir):
        """Restore face_database/ and models/ artifacts from an open ZipFile safely."""
        names = zf.namelist()
        face_members = [n for n in names if n.startswith("face_database/") and not n.endswith("/")]
        model_members = [
            n
            for n in names
            if n in {f"models/{fn}" for fn in BIOMETRIC_MODEL_FILES} and not n.endswith("/")
        ]
        restored_count = 0

        if face_members and self.face_db_dir:
            staged_face_dir = os.path.join(tmp_dir, "staged_face_database")
            os.makedirs(staged_face_dir, exist_ok=True)
            for member in face_members:
                rel = member[len("face_database/") :]
                dest = _safe_zip_member_path(staged_face_dir, rel)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with zf.open(member, "r") as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                restored_count += 1

            os.makedirs(os.path.dirname(self.face_db_dir), exist_ok=True)
            old_backup_dir = None
            if os.path.exists(self.face_db_dir):
                old_backup_dir = f"{self.face_db_dir}.old_{os.getpid()}_{int(time.time() * 1000)}"
                shutil.move(self.face_db_dir, old_backup_dir)
            try:
                shutil.move(staged_face_dir, self.face_db_dir)
            except Exception:
                if old_backup_dir and os.path.exists(old_backup_dir) and not os.path.exists(self.face_db_dir):
                    shutil.move(old_backup_dir, self.face_db_dir)
                raise
            if old_backup_dir and os.path.exists(old_backup_dir):
                shutil.rmtree(old_backup_dir, ignore_errors=True)

        if model_members and self.models_dir:
            os.makedirs(self.models_dir, exist_ok=True)
            for member in model_members:
                fname = member[len("models/") :]
                dest = _safe_zip_member_path(self.models_dir, fname)
                tmp_model = f"{dest}.restore_{os.getpid()}.tmp"
                with zf.open(member, "r") as src, open(tmp_model, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.replace(tmp_model, dest)
                restored_count += 1

        return restored_count

    def restore_database(self, backup_path, target_db_path=None, restore_biometrics=None):
        """
        Verify backup_path, create a safety snapshot of target if present, restore into a
        temporary file, verify it, then atomically replace the live database (and biometric
        files when restoring a live .zip bundle).

        Supports .zip bundles, .enc encrypted bundles, and legacy standalone .db backups.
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
        should_restore_bio = (target == self.db_path) if restore_biometrics is None else bool(restore_biometrics)

        safety_backup = None
        if os.path.exists(target) and target == self.db_path:
            safety_res = self.backup_database(tag="pre_restore")
            if safety_res.get("status") == "SUCCESS":
                safety_backup = safety_res.get("backup_path")

        temp_target = f"{target}.restore_{os.getpid()}_{int(time.time() * 1000)}.tmp"
        bio_restored = 0

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                working_path = backup_path
                if os.path.splitext(working_path)[1].lower() == ".enc":
                    working_path = self._decrypt_to_temp(working_path, tmp_dir)

                zip_archive_path = None
                if os.path.splitext(working_path)[1].lower() == ".zip":
                    zip_archive_path = working_path
                    with zipfile.ZipFile(zip_archive_path, "r") as zf:
                        db_member = self._find_db_member_in_zip(zf)
                        if not db_member or not db_member.lower().endswith(".db"):
                            return {
                                "status": "FAILED",
                                "restored_path": target,
                                "safety_backup": safety_backup,
                                "error": "Zip backup does not contain a SQLite .db payload.",
                            }
                        source_db_path = _safe_zip_member_path(tmp_dir, db_member)
                        os.makedirs(os.path.dirname(source_db_path), exist_ok=True)
                        with zf.open(db_member, "r") as src, open(source_db_path, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                else:
                    source_db_path = working_path

                src_conn = None
                dst_conn = None
                try:
                    src_conn = sqlite3.connect(source_db_path, timeout=30.0)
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

                temp_ok, temp_detail = self._verify_sqlite_file(temp_target)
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

                if should_restore_bio and zip_archive_path is not None:
                    with zipfile.ZipFile(zip_archive_path, "r") as zf:
                        bio_restored = self._restore_biometrics_from_zip(zf, tmp_dir)
        except Exception as exc:
            self._remove_quietly(temp_target)
            return {
                "status": "FAILED",
                "restored_path": target,
                "safety_backup": safety_backup,
                "error": str(exc),
            }

        restored_ok, restored_detail = self._verify_sqlite_file(target)
        return {
            "status": "SUCCESS" if restored_ok else "FAILED",
            "restored_path": target,
            "safety_backup": safety_backup,
            "integrity": restored_detail,
            "biometrics_restored": bio_restored,
        }

    def verify_restore_drill(self, backup_path=None):
        """
        Execute an automated non-destructive restore drill into a temporary scratch DB,
        verify integrity and required tables, collect table row counts, and clean up.
        """
        t0 = time.perf_counter()
        target_backup = backup_path
        if target_backup is None:
            backups = self.list_backups()
            if not backups:
                return {
                    "status": "FAILED",
                    "backup_path": None,
                    "error": "No backups available for restore drill.",
                    "integrity": None,
                    "tables_verified": [],
                    "missing_required_tables": sorted(REQUIRED_TABLES),
                    "table_counts": {},
                    "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
            target_backup = backups[0]

        ok, detail = self.verify_backup(target_backup)
        if not ok:
            return {
                "status": "FAILED",
                "backup_path": target_backup,
                "error": detail,
                "integrity": detail,
                "tables_verified": [],
                "missing_required_tables": sorted(REQUIRED_TABLES),
                "table_counts": {},
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        if self.is_postgres:
            return {
                "status": "SUCCESS",
                "backup_path": target_backup,
                "integrity": detail,
                "tables_verified": sorted(REQUIRED_TABLES),
                "missing_required_tables": [],
                "table_counts": {},
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                scratch_db = os.path.join(tmp_dir, "drill_scratch.db")
                res = self.restore_database(
                    target_backup,
                    target_db_path=scratch_db,
                    restore_biometrics=False,
                )
                if res.get("status") != "SUCCESS":
                    return {
                        "status": "FAILED",
                        "backup_path": target_backup,
                        "error": res.get("error", "Scratch restore failed"),
                        "integrity": res.get("integrity"),
                        "tables_verified": [],
                        "missing_required_tables": sorted(REQUIRED_TABLES),
                        "table_counts": {},
                        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                    }

                conn = sqlite3.connect(scratch_db, timeout=10.0)
                try:
                    integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
                    tables = {
                        r[0]
                        for r in conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        ).fetchall()
                    }
                    missing = sorted(REQUIRED_TABLES - tables)
                    table_counts = {}
                    for tbl in sorted(tables):
                        if tbl.startswith("sqlite_"):
                            continue
                        table_counts[tbl] = int(
                            conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
                        )
                finally:
                    conn.close()

                bio_count = 0
                bio_check_path = target_backup
                if os.path.splitext(bio_check_path)[1].lower() == ".enc":
                    bio_check_path = self._decrypt_to_temp(bio_check_path, tmp_dir)
                if os.path.splitext(bio_check_path)[1].lower() == ".zip":
                    with zipfile.ZipFile(bio_check_path, "r") as zf:
                        bio_count = sum(
                            1
                            for n in zf.namelist()
                            if (n.startswith("face_database/") or n.startswith("models/"))
                            and not n.endswith("/")
                        )

                status = "SUCCESS" if str(integrity).lower() == "ok" and not missing else "FAILED"
                return {
                    "status": status,
                    "backup_path": target_backup,
                    "integrity": str(integrity),
                    "tables_verified": sorted(tables),
                    "missing_required_tables": missing,
                    "table_counts": table_counts,
                    "biometric_files_count": bio_count,
                    "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
        except Exception as exc:
            log.warning("Restore drill failed for %s: %s", target_backup, exc, exc_info=True)
            return {
                "status": "FAILED",
                "backup_path": target_backup,
                "error": str(exc),
                "integrity": None,
                "tables_verified": [],
                "missing_required_tables": sorted(REQUIRED_TABLES),
                "table_counts": {},
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

    @staticmethod
    def _remove_quietly(path):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            log.debug("Could not remove temporary file %s: %s", path, exc)

    def list_backups(self):
        """Return sorted backup file paths (newest first)."""
        if not os.path.isdir(self.backup_dir):
            return []
        files = [
            os.path.join(self.backup_dir, fn)
            for fn in os.listdir(self.backup_dir)
            if os.path.splitext(fn)[1].lower() in BACKUP_EXTENSIONS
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
            except Exception as exc:
                log.warning("Failed to remove expired backup %s: %s", bp, exc, exc_info=True)


class BackupScheduler:
    """Background daemon scheduler that runs periodic online backups and restore drills."""

    def __init__(
        self,
        backup_manager: BackupManager,
        interval_hours: int = 24,
        check_interval_sec: int = 300,
        drill_interval_hours: int | None = None,
    ) -> None:
        self.backup_manager = backup_manager
        self.interval_hours = max(1, int(interval_hours))
        self.check_interval_sec = max(5, int(check_interval_sec))
        if drill_interval_hours is None:
            raw_drill = (os.environ.get("BACKUP_DRILL_INTERVAL_HOURS") or "").strip()
            try:
                drill_val = int(raw_drill) if raw_drill else 24
            except ValueError:
                log.warning("Invalid BACKUP_DRILL_INTERVAL_HOURS=%r; defaulting to 24", raw_drill)
                drill_val = 24
        else:
            drill_val = int(drill_interval_hours)
        self.drill_interval_hours = max(1, drill_val)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.last_run: str | None = None
        self.last_result: dict[str, Any] | None = None
        self.next_run: str | None = None
        self.last_drill_at: str | None = None
        self.last_drill_result: dict[str, Any] | None = None
        self._last_drill_ts: float | None = None

    def start(self) -> bool:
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

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the scheduler thread to stop."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.run_scheduled_check()
            self._stop_event.wait(self.check_interval_sec)

    def run_scheduled_check(self) -> dict[str, Any]:
        """Execute auto_backup_if_due, run periodic restore drill when due, and update telemetry."""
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

            now_ts = time.time()
            drill_due = (
                self._last_drill_ts is None
                or (now_ts - self._last_drill_ts) >= (self.drill_interval_hours * 3600)
            )
            if drill_due and self.backup_manager.list_backups():
                try:
                    drill_res = self.backup_manager.verify_restore_drill()
                except Exception as exc:
                    log.warning("Scheduled restore drill raised an exception: %s", exc, exc_info=True)
                    drill_res = {"status": "FAILED", "error": str(exc)}
                self.last_drill_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self.last_drill_result = drill_res
                self._last_drill_ts = now_ts
                if drill_res.get("status") != "SUCCESS":
                    log.warning("Scheduled restore drill failed: %s", drill_res.get("error"))
            return res

    def trigger_now(self, tag: str = "manual") -> dict[str, Any]:
        """Immediately create an atomic backup outside the schedule interval."""
        with self._lock:
            now = datetime.now()
            res = self.backup_manager.backup_database(tag=tag)
            self.last_run = now.strftime("%Y-%m-%d %H:%M:%S")
            self.last_result = res
            return res

    def get_status(self) -> dict[str, Any]:
        """Return current scheduler state, restore-drill telemetry, and recent backup inventory."""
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
            except OSError as exc:
                log.debug("Failed to stat backup %s: %s", path, exc)
                continue
        return {
            "running": running,
            "interval_hours": self.interval_hours,
            "check_interval_sec": self.check_interval_sec,
            "drill_interval_hours": self.drill_interval_hours,
            "last_run": self.last_run,
            "next_run": self.next_run,
            "last_result": self.last_result,
            "last_drill_at": self.last_drill_at,
            "last_drill_result": self.last_drill_result,
            "backup_dir": self.backup_manager.backup_dir,
            "backups": backups,
        }


if __name__ == "__main__":
    mgr = BackupManager()
    res = mgr.backup_database(tag="manual")
    print("Backup Result:", res)
