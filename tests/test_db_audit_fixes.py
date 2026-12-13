"""Tests for Database, Migration, Backup, and Governance audit fixes."""

import json
import logging
import os
import sqlite3
import sys
import types
import zipfile

import numpy as np
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database import create_attendance_table
from database.backup_manager import BackupManager, BackupScheduler
from database.db_manager import (
    POSTGRES_SERIAL_TABLES,
    DatabaseConnectionError,
    DatabaseManager,
    _translate_sql_for_postgres,
)
from database.migrate_sqlite_to_postgres import (
    TABLE_SPECS,
    _normalize_pg_row,
    migrate_sqlite_to_postgres,
)
from database.repositories import (
    AttendanceRepositoryMixin,
    EmbeddingRepositoryMixin,
    EmployeeRepositoryMixin,
    OccupancyRepositoryMixin,
    SecurityRepositoryMixin,
)


def _make_fake_fernet_module(monkeypatch):
    """Install a reversible XOR/prefix Fernet stub into sys.modules['cryptography.fernet']."""

    class FakeFernet:
        def __init__(self, key):
            if not key:
                raise ValueError("Invalid Fernet key")
            self.key = key if isinstance(key, bytes) else key.encode("utf-8")

        def encrypt(self, data):
            mask = self.key[0] or 0x5A
            return b"FERNETv1:" + bytes(b ^ mask for b in data)

        def decrypt(self, token):
            if not token.startswith(b"FERNETv1:"):
                raise ValueError("Invalid token")
            mask = self.key[0] or 0x5A
            return bytes(b ^ mask for b in token[len(b"FERNETv1:") :])

    crypto_pkg = types.ModuleType("cryptography")
    fernet_mod = types.ModuleType("cryptography.fernet")
    fernet_mod.Fernet = FakeFernet
    crypto_pkg.fernet = fernet_mod
    monkeypatch.setitem(sys.modules, "cryptography", crypto_pkg)
    monkeypatch.setitem(sys.modules, "cryptography.fernet", fernet_mod)


def test_zip_backup_with_biometrics_and_restore_roundtrip(tmp_path):
    db_file = str(tmp_path / "live.db")
    backup_dir = str(tmp_path / "backups")
    face_dir = tmp_path / "face_database"
    models_dir = tmp_path / "models"
    (face_dir / "Emp001").mkdir(parents=True)
    models_dir.mkdir(parents=True)

    photo_path = face_dir / "Emp001" / "face1.jpg"
    trainer_path = models_dir / "face_trainer.yml"
    label_map_path = models_dir / "label_map.json"
    photo_path.write_bytes(b"fake-jpeg-bytes-emp001")
    trainer_path.write_text("trainer: v1", encoding="utf-8")
    label_map_path.write_text('{"0": "Emp001"}', encoding="utf-8")

    db = DatabaseManager(db_path=db_file)
    db.register_employee("Alice Original", department="Engineering", position="Lead", face_db_dir=str(face_dir))

    bm = BackupManager(
        db_path=db_file,
        backup_dir=backup_dir,
        face_db_dir=str(face_dir),
        models_dir=str(models_dir),
    )
    res = bm.backup_database(tag="bio")
    assert res["status"] == "SUCCESS"
    backup_path = res["backup_path"]
    assert backup_path.endswith(".zip")
    assert res["biometric_files_count"] == 3

    with zipfile.ZipFile(backup_path, "r") as zf:
        names = set(zf.namelist())
        assert "system.db" in names
        assert "manifest.json" in names
        assert "face_database/Emp001/face1.jpg" in names
        assert "models/face_trainer.yml" in names
        assert "models/label_map.json" in names

    ok_ver, detail = bm.verify_backup(backup_path)
    assert ok_ver is True, detail

    # Mutate both DB and biometric files on disk
    db.register_employee("Bob Temporary", department="HR", position="Temp", face_db_dir=str(face_dir))
    (face_dir / "Emp002").mkdir(parents=True, exist_ok=True)
    (face_dir / "Emp002" / "face1.jpg").write_bytes(b"temp-bob")
    photo_path.unlink()
    trainer_path.write_text("corrupted-trainer", encoding="utf-8")
    label_map_path.unlink()

    restored = bm.restore_database(backup_path)
    assert restored["status"] == "SUCCESS"
    assert restored["biometrics_restored"] == 3

    emps = db.get_all_employees()
    assert [e["name"] for e in emps] == ["Alice Original"]
    assert photo_path.read_bytes() == b"fake-jpeg-bytes-emp001"
    assert not (face_dir / "Emp002").exists()
    assert trainer_path.read_text(encoding="utf-8") == "trainer: v1"
    assert label_map_path.read_text(encoding="utf-8") == '{"0": "Emp001"}'


def test_legacy_db_backup_verify_and_restore_backwards_compat(tmp_path):
    db_file = str(tmp_path / "live.db")
    backup_dir = str(tmp_path / "backups")
    legacy_db = str(tmp_path / "backups" / "legacy_manual.db")
    os.makedirs(backup_dir, exist_ok=True)

    db = DatabaseManager(db_path=db_file)
    db.register_employee("Legacy Person", department="Ops", position="Tech")

    src = sqlite3.connect(db_file)
    dst = sqlite3.connect(legacy_db)
    with dst:
        src.backup(dst)
    dst.close()
    src.close()

    bm = BackupManager(db_path=db_file, backup_dir=backup_dir)
    ok, detail = bm.verify_backup(legacy_db)
    assert ok is True, detail

    db.register_employee("Extra Person", department="Ops", position="Intern")
    assert len(db.get_all_employees()) == 2

    res = bm.restore_database(legacy_db)
    assert res["status"] == "SUCCESS"
    assert [e["name"] for e in db.get_all_employees()] == ["Legacy Person"]


def test_verify_restore_drill_checks_integrity_and_counts(tmp_path):
    db_file = str(tmp_path / "live.db")
    backup_dir = str(tmp_path / "backups")
    face_dir = tmp_path / "face_database"
    (face_dir / "Emp001").mkdir(parents=True)
    (face_dir / "Emp001" / "face1.jpg").write_bytes(b"img")

    db = DatabaseManager(db_path=db_file)
    db.register_employee("Drill Person", department="Sec", position="Officer", face_db_dir=str(face_dir))

    bm = BackupManager(db_path=db_file, backup_dir=backup_dir, face_db_dir=str(face_dir))
    drill_empty = bm.verify_restore_drill()
    assert drill_empty["status"] == "FAILED"

    bkp = bm.backup_database(tag="drill")
    assert bkp["status"] == "SUCCESS"

    drill = bm.verify_restore_drill()
    assert drill["status"] == "SUCCESS"
    assert drill["integrity"].lower() == "ok"
    assert drill["missing_required_tables"] == []
    assert drill["table_counts"]["employees"] == 1
    assert drill["biometric_files_count"] == 1


def test_postgres_json_export_excludes_password_hash(tmp_path, monkeypatch):
    backup_dir = str(tmp_path / "pg_backups")

    class FakeCursor:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def execute(self, sql):
            if "FROM app_users" in sql:
                self._rows = [
                    {
                        "id": 1,
                        "username": "admin",
                        "password_hash": "$2b$12$SUPERSECRETHASH",
                        "role": "Administrator",
                    }
                ]
            elif "FROM employees" in sql:
                self._rows = [{"employee_id": "Emp001", "name": "Alice"}]
            else:
                self._rows = []

        def fetchall(self):
            return list(self._rows)

    class FakeConn:
        def cursor(self, cursor_factory=None):
            return FakeCursor()

        def rollback(self):
            pass

        def close(self):
            pass

    fake_psycopg2 = types.ModuleType("psycopg2")
    fake_psycopg2.connect = lambda *a, **kw: FakeConn()
    fake_extras = types.ModuleType("psycopg2.extras")
    fake_extras.RealDictCursor = object
    fake_psycopg2.extras = fake_extras
    monkeypatch.setitem(sys.modules, "psycopg2", fake_psycopg2)
    monkeypatch.setitem(sys.modules, "psycopg2.extras", fake_extras)
    monkeypatch.setattr("shutil.which", lambda name: None)

    bm = BackupManager(
        backup_dir=backup_dir,
        database_url="postgresql://user:pass@localhost:5432/visionguard",
        face_db_dir=str(tmp_path / "face_db"),
        models_dir=str(tmp_path / "models"),
    )
    res = bm.backup_database(tag="pg")
    assert res["status"] == "SUCCESS"
    assert res["backup_path"].endswith(".zip")

    with zipfile.ZipFile(res["backup_path"], "r") as zf:
        exported = json.loads(zf.read("database.json").decode("utf-8"))

    assert exported["app_users"] == [{"id": 1, "username": "admin", "role": "Administrator"}]
    assert "password_hash" not in json.dumps(exported)


def test_backup_encryption_requires_cryptography_or_roundtrips(tmp_path, monkeypatch):
    db_file = str(tmp_path / "live.db")
    backup_dir = str(tmp_path / "backups")
    db = DatabaseManager(db_path=db_file)
    db.register_employee("Encrypted Person", department="Sec", position="Lead")

    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")
    bm = BackupManager(db_path=db_file, backup_dir=backup_dir)

    # Without cryptography installed in test venv, must fail cleanly with explicit error
    monkeypatch.delitem(sys.modules, "cryptography", raising=False)
    monkeypatch.delitem(sys.modules, "cryptography.fernet", raising=False)
    real_import = __import__

    def block_crypto(name, *args, **kwargs):
        if name == "cryptography" or name.startswith("cryptography."):
            raise ImportError("No module named 'cryptography'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", block_crypto)
    fail_res = bm.backup_database(tag="no_crypto")
    assert fail_res["status"] == "FAILED"
    assert "cryptography" in fail_res["error"].lower()
    monkeypatch.undo()

    # With Fernet available, encrypted backup + verify + restore + drill succeed
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", "SECRETKEY")
    _make_fake_fernet_module(monkeypatch)
    enc_res = bm.backup_database(tag="enc")
    assert enc_res["status"] == "SUCCESS"
    assert enc_res["encrypted"] is True
    assert enc_res["backup_path"].endswith(".zip.enc")

    raw_bytes = open(enc_res["backup_path"], "rb").read()
    assert raw_bytes.startswith(b"FERNETv1:")
    assert not raw_bytes.startswith(b"PK")

    ok_ver, detail = bm.verify_backup(enc_res["backup_path"])
    assert ok_ver is True
    assert "encrypted" in detail

    db.register_employee("Other Person", department="HR", position="Staff")
    restored = bm.restore_database(enc_res["backup_path"])
    assert restored["status"] == "SUCCESS"
    assert [e["name"] for e in db.get_all_employees()] == ["Encrypted Person"]

    drill = bm.verify_restore_drill(enc_res["backup_path"])
    assert drill["status"] == "SUCCESS"
    assert drill["table_counts"]["employees"] == 1


def test_migrate_table_specs_dry_run_and_pg_verification(tmp_path, monkeypatch):
    spec_map = {tbl: (cols, conflict, has_serial) for tbl, cols, conflict, has_serial in TABLE_SPECS}
    assert "face_embeddings" in spec_map
    assert "occupancy_checkpoint" in spec_map
    assert spec_map["occupancy_checkpoint"][1] == "site_id, date"
    assert "site_id" in spec_map["occupancy_daily_summary"][0]
    assert spec_map["occupancy_daily_summary"][1] == "date, site_id"
    for col in ("is_active", "deleted_at", "consent_recorded_at", "retention_days"):
        assert col in spec_map["employees"][0]

    # Memoryview BLOB normalization + dim backfill
    emb_bytes = np.ones(128, dtype=np.float32).tobytes()
    norm_row = _normalize_pg_row(
        (1, "Emp001", "sface", "v1", memoryview(emb_bytes), None, 0.9, "f1.jpg", "2026-12-13"),
        ["id", "employee_id", "model_name", "model_version", "embedding", "dim", "quality_score", "source_file", "created_at"],
    )
    assert isinstance(norm_row[4], bytes)
    assert norm_row[5] == 128

    db_file = str(tmp_path / "src.db")
    db = DatabaseManager(db_path=db_file)
    db.register_employee("Migrate Alice", department="ICT", position="Eng")
    db.soft_delete_employee("Emp001")
    db.save_face_embedding("Emp001", "sface", "v1", emb_bytes, quality_score=0.95, source_file="face1.jpg")
    db.save_occupancy_checkpoint(["Emp001"], unknown_inside=1, site_id="site_a", date_str="2026-12-13")
    db.update_daily_summary(3, 1, 2, 2, 1, 1, date_str="2026-12-13", site_id="site_a")

    dry = migrate_sqlite_to_postgres(db_file, dry_run=True)
    assert dry["employees"] == 1
    assert dry["face_embeddings"] == 1
    assert dry["occupancy_checkpoint"] == 1
    assert dry["occupancy_daily_summary"] == 1

    # Simulate target PostgreSQL cursor to verify executemany, bytes BLOBs, and SELECT COUNT(*)
    inserted_by_table = {}
    recorded_sql = []

    class FakeRawCursor:
        def __init__(self):
            self._last_count = 0

        def executemany(self, sql, rows):
            recorded_sql.append(sql)
            tbl = sql.split()[2]
            inserted_by_table[tbl] = list(rows)

        def execute(self, sql, params=()):
            recorded_sql.append(sql)
            if sql.startswith("SELECT COUNT(*) FROM "):
                tbl = sql.replace("SELECT COUNT(*) FROM ", "").strip()
                self._last_count = len(inserted_by_table.get(tbl, []))

        def fetchone(self):
            return (self._last_count,)

    class FakeRawConn:
        def __init__(self):
            self.raw_cur = FakeRawCursor()

        def cursor(self):
            return self.raw_cur

        def commit(self):
            pass

        def rollback(self):
            pass

        def close(self):
            pass

    class FakeCtx:
        def __init__(self, raw):
            self._wrapper = types.SimpleNamespace(_conn=types.SimpleNamespace(_conn=raw))
            self._wrapper.execute = lambda *a, **kw: None

        def __enter__(self):
            return self._wrapper

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakePgDb:
        def __init__(self, database_url=""):
            self.database_url = database_url
            self._raw = FakeRawConn()

        def get_connection(self):
            return FakeCtx(self._raw)

    monkeypatch.setattr("database.migrate_sqlite_to_postgres.DatabaseManager", FakePgDb)
    migrated = migrate_sqlite_to_postgres(
        db_file, database_url="postgresql://u:p@localhost/db", dry_run=False
    )
    assert migrated["face_embeddings"] == {"source": 1, "target": 1, "verified": True}
    assert migrated["occupancy_checkpoint"] == {"source": 1, "target": 1, "verified": True}
    assert isinstance(inserted_by_table["face_embeddings"][0][4], bytes)
    assert any("ON CONFLICT (site_id, date) DO NOTHING" in s for s in recorded_sql)
    assert any("ON CONFLICT (date, site_id) DO NOTHING" in s for s in recorded_sql)
    assert any("SELECT COUNT(*) FROM face_embeddings" in s for s in recorded_sql)


def test_database_connection_error_retries_and_sanitizes_credentials(monkeypatch):
    attempts = {"count": 0}

    def fail_connect(*args, **kwargs):
        attempts["count"] += 1
        raise OSError("could not connect to postgresql://admin:SuperSecretPass@db.example.com:5432/prod")

    fake_pg = types.ModuleType("psycopg2")
    fake_pg.connect = fail_connect
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)
    monkeypatch.setattr("database.db_manager.time.sleep", lambda _: None)

    with pytest.raises(DatabaseConnectionError) as exc_info:
        DatabaseManager(database_url="postgresql://admin:SuperSecretPass@db.example.com:5432/prod")

    assert attempts["count"] == 2
    assert "SuperSecretPass" not in str(exc_info.value)
    assert "***" in str(exc_info.value)


def test_face_embeddings_dim_migration_and_similar_lookup(tmp_path):
    legacy_db = str(tmp_path / "legacy_schema.db")
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE employees (
            employee_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT,
            position TEXT
        );
        CREATE TABLE face_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id TEXT NOT NULL,
            model_name TEXT NOT NULL,
            model_version TEXT NOT NULL,
            embedding BLOB NOT NULL,
            quality_score REAL,
            source_file TEXT,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    db = DatabaseManager(db_path=legacy_db)
    assert "dim" in db.get_table_columns("face_embeddings")
    assert "consent_recorded_at" in db.get_table_columns("employees")
    assert "retention_days" in db.get_table_columns("employees")

    db.register_employee("Alice", department="Eng", position="Dev")
    db.register_employee("Bob", department="Ops", position="Tech")

    vec_a = np.zeros(128, dtype=np.float32)
    vec_a[0] = 1.0
    vec_b = np.zeros(128, dtype=np.float32)
    vec_b[1] = 1.0
    db.save_face_embedding("Emp001", "sface", "v1", vec_a.tobytes(), source_file="a.jpg")
    db.save_face_embedding("Emp002", "sface", "v1", vec_b.tobytes(), source_file="b.jpg")

    rows = db.get_face_embeddings(model_name="sface", employee_id="Emp001")
    assert len(rows) == 1
    assert rows[0]["dim"] == 128

    # Query vector close to Alice should flag Emp001, and exclude_employee_id should skip self
    query = np.zeros(128, dtype=np.float32)
    query[0] = 0.98
    query[2] = 0.15
    matches = db.find_similar_employee_embedding(query, model_name="sface", threshold=0.52)
    assert len(matches) == 1
    assert matches[0]["employee_id"] == "Emp001"
    assert matches[0]["similarity"] > 0.9

    assert db.find_similar_employee_embedding(query, model_name="sface", threshold=0.52, exclude_employee_id="Emp001") == []


def test_consent_retention_and_governance_helpers(tmp_path, caplog):
    db = DatabaseManager(db_path=str(tmp_path / "gov.db"))
    db.register_employee("Alice Governance", department="ICT", position="Admin")
    consent = db.record_employee_consent(
        "Emp001", retention_days=30, consent_recorded_at="2026-01-01 00:00:00"
    )
    assert consent["retention_days"] == 30

    # Active within window -> not stale; well past 30 days -> stale
    assert db.get_stale_biometric_employees(reference_time="2026-01-15 00:00:00") == []
    stale = db.get_stale_biometric_employees(reference_time="2026-03-01 00:00:00")
    assert len(stale) == 1
    assert stale[0]["employee_id"] == "Emp001"
    assert stale[0]["stale_reason"] == "consent_retention_expired"

    # upsert_employee logs name collision warning without breaking edge-sync idempotency
    with caplog.at_level(logging.WARNING, logger="visionguard.db_manager"):
        db.upsert_employee("Emp999", "Alice Governance", department="Remote", position="Guest")
    assert any("name collision" in rec.message for rec in caplog.records)
    assert db.get_employee("Emp999")["name"] == "Alice Governance"

    # Orphaned attendance row is permitted for historical continuity and reported by audit helper
    db.mark_attendance("EmpOrphan", date_str="2026-12-13", time_str="08:00:00")
    audit = db.audit_referential_integrity()
    assert audit["clean"] is False
    assert audit["orphaned_attendance_ids"] == ["EmpOrphan"]


def test_postgres_serial_tables_and_create_attendance_wrapper(tmp_path):
    assert {"face_embeddings", "app_users", "attendance", "occupancy_events"} <= POSTGRES_SERIAL_TABLES
    pg_sql, wants_id = _translate_sql_for_postgres(
        "INSERT INTO face_embeddings (employee_id, model_name, model_version, embedding, dim, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)"
    )
    assert pg_sql.endswith("RETURNING id")
    assert wants_id is True

    wrapper_db_path = str(tmp_path / "wrapper.db")
    db = create_attendance_table.main(db_path=wrapper_db_path)
    cols = db.get_table_columns("attendance")
    assert {"id", "employee_id", "date", "time", "camera_id", "site_id"} <= cols


def test_backup_scheduler_runs_restore_drill_when_due(tmp_path, monkeypatch):
    db_file = str(tmp_path / "live.db")
    backup_dir = str(tmp_path / "backups")
    db = DatabaseManager(db_path=db_file)
    db.register_employee("Scheduler Alice", department="Ops", position="Lead")

    monkeypatch.setenv("BACKUP_DRILL_INTERVAL_HOURS", "12")
    bm = BackupManager(db_path=db_file, backup_dir=backup_dir)
    scheduler = BackupScheduler(bm)
    assert scheduler.drill_interval_hours == 12
    assert scheduler.get_status()["last_drill_at"] is None
    assert scheduler.get_status()["last_drill_result"] is None

    drill_calls = []
    orig_drill = bm.verify_restore_drill

    def spy_drill(*args, **kwargs):
        res = orig_drill(*args, **kwargs)
        drill_calls.append(res)
        return res

    monkeypatch.setattr(bm, "verify_restore_drill", spy_drill)

    # First scheduled check creates backup and automatically triggers restore drill
    res1 = scheduler.run_scheduled_check()
    assert res1["status"] == "SUCCESS"
    assert len(drill_calls) == 1
    status1 = scheduler.get_status()
    assert status1["last_drill_at"] is not None
    assert status1["last_drill_result"]["status"] == "SUCCESS"
    assert status1["last_drill_result"]["table_counts"]["employees"] == 1

    # Immediate second check should skip restore drill because interval hasn't elapsed
    res2 = scheduler.run_scheduled_check()
    assert res2["status"] == "SKIPPED_RECENT"
    assert len(drill_calls) == 1

    # Age _last_drill_ts beyond drill_interval_hours -> drill triggers again
    scheduler._last_drill_ts -= (12 * 3600 + 10)
    scheduler.run_scheduled_check()
    assert len(drill_calls) == 2


def test_database_manager_exposes_all_repository_methods(tmp_path):
    assert issubclass(DatabaseManager, EmployeeRepositoryMixin)
    assert issubclass(DatabaseManager, AttendanceRepositoryMixin)
    assert issubclass(DatabaseManager, OccupancyRepositoryMixin)
    assert issubclass(DatabaseManager, SecurityRepositoryMixin)
    assert issubclass(DatabaseManager, EmbeddingRepositoryMixin)

    db = DatabaseManager(db_path=str(tmp_path / "repos.db"))
    expected_methods = [
        # Employees
        "register_employee",
        "update_employee",
        "upsert_employee",
        "soft_delete_employee",
        "purge_employee",
        "get_employee",
        "get_all_employees",
        "employee_exists",
        "find_matching_employees",
        "generate_next_employee_id",
        "record_employee_consent",
        "get_stale_biometric_employees",
        # Attendance
        "mark_attendance",
        "calculate_late_minutes",
        "get_attendance_records",
        "get_absent_employees",
        "get_daily_attendance_summary",
        "get_management_kpis",
        # Occupancy
        "record_occupancy_event",
        "get_recent_events",
        "get_recognition_events",
        "update_daily_summary",
        "get_daily_summary",
        "get_site_daily_summaries",
        "reset_today_counts",
        "save_occupancy_checkpoint",
        "get_occupancy_checkpoint",
        "clear_occupancy_checkpoint",
        "upgrade_entry_event_identity",
        # Security & Governance
        "record_security_alert",
        "get_security_alerts",
        "get_security_alert",
        "acknowledge_security_alert",
        "dismiss_security_alert",
        "record_pending_snapshot",
        "get_pending_snapshots",
        "resolve_pending_snapshot",
        "mark_alert_and_snapshot_assigned",
        "record_audit_log",
        "get_audit_logs",
        "get_system_table_counts",
        "audit_referential_integrity",
        # Embeddings
        "save_face_embedding",
        "get_face_embeddings",
        "clear_face_embeddings",
        "find_similar_employee_embedding",
    ]
    for method_name in expected_methods:
        assert callable(getattr(db, method_name)), f"Missing DatabaseManager.{method_name}"
