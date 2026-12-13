"""Employee directory, registration, consent, and retention repository mixin."""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

log = logging.getLogger("visionguard.db_manager")

if TYPE_CHECKING:
    from database.db_manager import ManagedConnection


class EmployeeRepositoryMixin:
    """Repository methods for employee lifecycle, matching, consent, and retention."""

    if TYPE_CHECKING:
        db_path: str

        def get_connection(self) -> ManagedConnection: ...

        @staticmethod
        def _parse_summary_timestamp(value: Any) -> datetime | None: ...

    def get_employee(self, employee_id: str, include_inactive: bool = False) -> dict[str, Any] | None:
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

    def employee_exists(self, employee_id: str, include_inactive: bool = False) -> bool:
        """Return True if an employee ID already exists (case-insensitive)."""
        if not employee_id:
            return False
        with self.get_connection() as conn:
            sql = "SELECT 1 FROM employees WHERE LOWER(employee_id) = LOWER(?)"
            if not include_inactive:
                sql += " AND COALESCE(is_active, 1) = 1"
            row = conn.execute(sql, (employee_id.strip(),)).fetchone()
            return row is not None

    def _next_employee_id_from_conn(
        self,
        conn: Any,
        prefix: str = "Emp",
        width: int = 3,
        face_db_dir: str | None = None,
    ) -> str:
        """Compute the next sequential employee ID from DB rows and optional face folders."""
        from database.db_manager import ROOT_DB_PATH, get_face_database_dir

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

    def generate_next_employee_id(
        self,
        prefix: str = "Emp",
        width: int = 3,
        face_db_dir: str | None = None,
    ) -> str:
        """Generate the next available sequential employee ID (e.g., Emp001, Emp002)."""
        with self.get_connection() as conn:
            return self._next_employee_id_from_conn(
                conn, prefix=prefix, width=width, face_db_dir=face_db_dir
            )

    @staticmethod
    def _normalize_text(value: Any) -> str:
        """Normalize text for duplicate-person comparison (case-folded, collapsed spaces)."""
        return " ".join(str(value or "").strip().lower().split())

    def find_matching_employees(
        self,
        name: str,
        department: str = "",
        position: str = "",
    ) -> list[dict[str, Any]]:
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

    def update_employee(
        self,
        employee_id: str,
        name: str | None = None,
        department: str | None = None,
        position: str | None = None,
        face_db_dir: str | None = None,
    ) -> dict[str, Any]:
        """Update an existing employee record instead of creating a duplicate ID."""
        from database.db_manager import get_face_database_dir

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
        name: str,
        department: str = "",
        position: str = "",
        employee_id: str | None = None,
        face_db_dir: str | None = None,
        allow_same_name: bool = False,
    ) -> dict[str, Any]:
        """
        Register a new employee atomically with automatic ID generation,
        duplicate-ID prevention, duplicate-person prevention, and face folder creation.
        """
        from database.db_manager import ROOT_DB_PATH, DuplicatePersonError, get_face_database_dir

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
                    conn,
                    face_db_dir=target_face_root if (face_db_dir or self.db_path == ROOT_DB_PATH) else None,
                )
            else:
                assigned_id = str(employee_id).strip()
                dup = conn.execute(
                    "SELECT employee_id FROM employees WHERE LOWER(employee_id) = LOWER(?)",
                    (assigned_id,),
                ).fetchone()
                if dup:
                    raise ValueError(f"Employee ID '{assigned_id}' already exists.")

            conn.execute(
                """
                INSERT INTO employees (employee_id, name, department, position, is_active)
                VALUES (?, ?, ?, ?, 1)
                """,
                (assigned_id, clean_name, clean_dept, clean_pos),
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

    def upsert_employee(
        self,
        employee_id: str,
        name: str,
        department: str = "",
        position: str = "",
        is_active: int = 1,
    ) -> None:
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
                    "SELECT employee_id, name FROM employees "
                    "WHERE LOWER(employee_id) != LOWER(?) AND COALESCE(is_active, 1) = 1",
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

    def record_employee_consent(
        self,
        employee_id: str,
        retention_days: int | None = None,
        consent_recorded_at: str | None = None,
    ) -> dict[str, Any] | None:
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

    def get_stale_biometric_employees(
        self,
        default_retention_days: int = 365,
        reference_time: str | datetime | None = None,
    ) -> list[dict[str, Any]]:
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

    def soft_delete_employee(self, employee_id: str) -> dict[str, Any] | None:
        """Mark an employee inactive while preserving historical attendance/occupancy records."""
        clean_id = (employee_id or "").strip()
        if not clean_id:
            return None
        deleted_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.get_connection() as conn:
            existing = conn.execute(
                "SELECT employee_id, name FROM employees "
                "WHERE LOWER(employee_id) = LOWER(?) AND COALESCE(is_active, 1) = 1",
                (clean_id,),
            ).fetchone()
            if not existing:
                return None
            conn.execute(
                "UPDATE employees SET is_active = 0, deleted_at = ? WHERE employee_id = ?",
                (deleted_at, existing["employee_id"]),
            )
            return {
                "employee_id": existing["employee_id"],
                "name": existing["name"],
                "deleted_at": deleted_at,
            }

    def purge_employee(self, employee_id: str) -> dict[str, Any] | None:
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

    def get_all_employees(self, include_inactive: bool = False) -> list[dict[str, Any]]:
        """Retrieve list of registered employees ordered by employee_id."""
        with self.get_connection() as conn:
            sql = "SELECT * FROM employees"
            if not include_inactive:
                sql += " WHERE COALESCE(is_active, 1) = 1"
            sql += " ORDER BY employee_id ASC"
            rows = conn.execute(sql).fetchall()
            return [dict(r) for r in rows]
