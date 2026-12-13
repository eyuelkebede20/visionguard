"""Attendance tracking and management KPI repository mixin."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any

log = logging.getLogger("visionguard.db_manager")

if TYPE_CHECKING:
    from database.db_manager import ManagedConnection


class AttendanceRepositoryMixin:
    """Repository methods for attendance marking, reporting, and management KPIs."""

    if TYPE_CHECKING:
        def get_connection(self) -> ManagedConnection: ...
        def get_all_employees(self, include_inactive: bool = False) -> list[dict[str, Any]]: ...
        def get_daily_summary(
            self,
            date_str: str | None = None,
            site_id: str | None = None,
            fresh_within_sec: int | None = 900,
        ) -> dict[str, Any]: ...

    def mark_attendance(
        self,
        employee_id: str,
        date_str: str | None = None,
        time_str: str | None = None,
        camera_id: str | None = None,
        site_id: str | None = None,
    ) -> tuple[bool, int | None]:
        """Record attendance for an employee if not already marked today (global per employee/date)."""
        now = datetime.now()
        date_str = date_str or now.strftime("%Y-%m-%d")
        time_str = time_str or now.strftime("%H:%M:%S")
        cam_val = str(camera_id).strip()[:80] if camera_id else None
        site_val = str(site_id).strip()[:100] if site_id else "local"

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id FROM attendance WHERE employee_id = ? AND date = ?",
                (employee_id, date_str),
            )
            existing = cursor.fetchone()
            if existing:
                return False, existing["id"]

            cursor.execute(
                "INSERT INTO attendance (employee_id, date, time, camera_id, site_id) VALUES (?, ?, ?, ?, ?)",
                (employee_id, date_str, time_str, cam_val, site_val),
            )
            conn.commit()
            return True, cursor.lastrowid

    @staticmethod
    def calculate_late_minutes(arrival_time_str: str | None, late_threshold: str = "09:00:00") -> int:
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
        date_str: str | None = None,
        search_query: str | None = None,
        employee_id: str | None = None,
        department: str | None = None,
        status_filter: str | None = None,
        late_threshold: str = "09:00:00",
    ) -> list[dict[str, Any]]:
        """
        Retrieve enriched attendance records joined with employees, including
        ON TIME / LATE status and late_minutes, or ABSENT employees when status_filter='ABSENT'.
        """
        status_norm = (status_filter or "ALL").strip().upper()
        target_date = date_str if date_str and str(date_str).upper() != "ALL" else None
        q = (search_query or "").strip().lower()
        eid_f = (employee_id or "").strip().lower()
        dept_f = (department or "ALL").strip()

        results: list[dict[str, Any]] = []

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
            params: list[Any] = []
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

    def get_absent_employees(self, date_str: str | None = None) -> list[dict[str, Any]]:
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

    def get_daily_attendance_summary(
        self,
        date_str: str | None = None,
        late_threshold: str = "09:00:00",
    ) -> dict[str, Any]:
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

    def get_management_kpis(
        self,
        date_str: str | None = None,
        late_threshold: str = "09:00:00",
    ) -> dict[str, Any]:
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
        dept_stats: dict[str, dict[str, Any]] = {}
        for emp in employees:
            dept = (emp.get("department") or "Unassigned").strip() or "Unassigned"
            if dept not in dept_stats:
                dept_stats[dept] = {
                    "total": 0,
                    "present": 0,
                    "absent": 0,
                    "late": 0,
                    "on_time": 0,
                    "attendance_rate": 0.0,
                }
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
