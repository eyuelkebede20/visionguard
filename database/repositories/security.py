"""Security alerts, pending snapshots, audit logs, and integrity repository mixin."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any

log = logging.getLogger("visionguard.db_manager")

if TYPE_CHECKING:
    from database.db_manager import ManagedConnection


class SecurityRepositoryMixin:
    """Repository methods for security alerts, pending snapshots, audit logs, and system counts."""

    if TYPE_CHECKING:
        def get_connection(self) -> ManagedConnection: ...

    def record_pending_snapshot(
        self,
        track_id: int,
        snapshot_path: str,
        date_str: str | None = None,
        time_str: str | None = None,
        camera_id: str | None = None,
        camera_name: str | None = None,
    ) -> int | None:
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

    def get_pending_snapshots(self, status: str = "PENDING") -> list[dict[str, Any]]:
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

    def resolve_pending_snapshot(self, snapshot_id: int, new_status: str = "REVIEWED") -> None:
        """Update status of a pending snapshot record."""
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE pending_snapshots SET status = ? WHERE id = ?",
                (str(new_status).upper(), int(snapshot_id)),
            )

    def record_security_alert(
        self,
        alert_type: str,
        severity: str,
        message: str,
        track_id: int | None = None,
        details: str = "",
        snapshot_path: str | None = None,
        date_str: str | None = None,
        time_str: str | None = None,
        edge_site_id: str | None = None,
        edge_row_id: int | None = None,
        camera_id: str | None = None,
        camera_name: str | None = None,
    ) -> int | None:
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

    def get_security_alerts(
        self,
        status: str | None = None,
        alert_type: str | None = None,
        date_str: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Retrieve security alerts with optional status/type/date filters."""
        query = "SELECT * FROM security_alerts WHERE 1=1"
        params: list[Any] = []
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

    def get_security_alert(self, alert_id: int) -> dict[str, Any] | None:
        """Retrieve a single security alert by ID."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM security_alerts WHERE id = ?",
                (int(alert_id),),
            ).fetchone()
            return dict(row) if row else None

    def acknowledge_security_alert(
        self,
        alert_id: int,
        acknowledged_by: str = "Security Admin",
        new_status: str = "ACKNOWLEDGED",
    ) -> bool:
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
        alert_id: int | None = None,
        snapshot_id: int | None = None,
        snapshot_path: str | None = None,
        acknowledged_by: str = "Security Admin",
        assignment_note: str = "",
    ) -> bool:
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

    def dismiss_security_alert(
        self,
        alert_id: int,
        acknowledged_by: str = "Security Admin",
        new_status: str = "DISMISSED",
    ) -> bool:
        """Dismiss a security alert."""
        return self.acknowledge_security_alert(alert_id, acknowledged_by=acknowledged_by, new_status=new_status)

    def record_audit_log(
        self,
        username: str,
        action: str,
        role: str = "Unknown",
        target: str = "",
        details: str = "",
        ip_address: str = "",
        status: str = "SUCCESS",
        date_str: str | None = None,
        time_str: str | None = None,
    ) -> int | None:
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

    def get_audit_logs(
        self,
        action: str | None = None,
        username: str | None = None,
        date_str: str | None = None,
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        """Retrieve recent audit log records with optional filtering."""
        query = "SELECT * FROM audit_logs WHERE 1=1"
        params: list[Any] = []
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

    def get_system_table_counts(self) -> dict[str, int]:
        """Return row counts across core operational tables for system health monitoring."""
        table_names = [
            "employees",
            "attendance",
            "occupancy_events",
            "security_alerts",
            "pending_snapshots",
            "audit_logs",
        ]
        counts: dict[str, int] = {}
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

    def audit_referential_integrity(self) -> dict[str, Any]:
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

    def purge_all_operational_data(self, clear_audit_logs: bool = True) -> dict[str, int]:
        """
        Permanently erase all operational and biometric records while preserving console accounts (`app_users`).

        Returns a mapping of cleared table names to deleted row counts.
        """
        tables = [
            "attendance",
            "occupancy_events",
            "occupancy_daily_summary",
            "occupancy_checkpoint",
            "pending_snapshots",
            "security_alerts",
            "face_embeddings",
            "employees",
        ]
        if clear_audit_logs:
            tables.append("audit_logs")

        deleted_counts: dict[str, int] = {}
        with self.get_connection() as conn:
            for tbl in tables:
                cur = conn.execute(f"DELETE FROM {tbl}")
                deleted_counts[tbl] = max(0, int(getattr(cur, "rowcount", 0) or 0))
            if not getattr(self, "is_postgres", False):
                for tbl in tables:
                    try:
                        conn.execute("DELETE FROM sqlite_sequence WHERE name = ?", (tbl,))
                    except Exception as exc:
                        log.debug("sqlite_sequence reset skipped for %s: %s", tbl, exc)
        return deleted_counts
