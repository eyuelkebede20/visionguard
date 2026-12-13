"""Occupancy events, daily summaries, and restart-checkpoint repository mixin."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from database.db_manager import ManagedConnection


class OccupancyRepositoryMixin:
    """Repository methods for occupancy events, multi-site daily summaries, and checkpoints."""

    if TYPE_CHECKING:
        def get_connection(self) -> ManagedConnection: ...

    def record_occupancy_event(
        self,
        track_id: int,
        person_type: str,
        person_id: str,
        person_name: str,
        event_type: str,
        current_occupancy: int,
        confidence: float = 0.0,
        date_str: str | None = None,
        time_str: str | None = None,
        edge_site_id: str | None = None,
        edge_row_id: int | None = None,
        camera_id: str | None = None,
        camera_name: str | None = None,
    ) -> int | None:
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
                cursor.execute(
                    """
                    INSERT INTO occupancy_events (
                        track_id, person_type, person_id, person_name,
                        event_type, date, time, current_occupancy, confidence,
                        edge_site_id, edge_row_id, camera_id, camera_name
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(edge_site_id, edge_row_id) DO NOTHING
                    """,
                    (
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
                    ),
                )
                if cursor.rowcount == 0:
                    return None
                event_id = cursor.lastrowid
            else:
                cursor.execute(
                    """
                    INSERT INTO occupancy_events (
                        track_id, person_type, person_id, person_name,
                        event_type, date, time, current_occupancy, confidence,
                        camera_id, camera_name
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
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
                    ),
                )
                event_id = cursor.lastrowid

            # If known employee entered, record attendance if not marked today
            if (
                str(event_type).upper() == "ENTRY"
                and str(person_type).upper() == "KNOWN"
                and person_id
                and person_id != "UNKNOWN"
            ):
                cursor.execute(
                    "SELECT id FROM attendance WHERE employee_id = ? AND date = ?",
                    (person_id, date_str),
                )
                if not cursor.fetchone():
                    cursor.execute(
                        "INSERT INTO attendance (employee_id, date, time, camera_id, site_id) VALUES (?, ?, ?, ?, ?)",
                        (person_id, date_str, time_str, cam_id_val, site_val or "local"),
                    )

            conn.commit()
            return event_id

    def update_daily_summary(
        self,
        total_entries: int,
        total_exits: int,
        peak_occupancy: int,
        current_occupancy: int,
        known_inside: int,
        unknown_inside: int,
        date_str: str | None = None,
        site_id: str = "local",
    ) -> None:
        """Upsert one site's cumulative occupancy summary for a date."""
        now = datetime.now()
        date_str = date_str or now.strftime("%Y-%m-%d")
        site_val = str(site_id).strip()[:100] if site_id else "local"

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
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
                """,
                (
                    date_str,
                    site_val,
                    int(total_entries),
                    int(total_exits),
                    int(peak_occupancy),
                    int(current_occupancy),
                    int(known_inside),
                    int(unknown_inside),
                    now.strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
            conn.commit()

    @staticmethod
    def _empty_daily_summary(date_str: str) -> dict[str, Any]:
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
    def _parse_summary_timestamp(value: Any) -> datetime | None:
        try:
            return datetime.strptime(str(value).split(".")[0], "%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            return None

    def _aggregate_summary_rows(
        self,
        rows: list[dict[str, Any]],
        date_str: str,
        fresh_within_sec: int | None = None,
    ) -> dict[str, Any]:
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

    def get_daily_summary(
        self,
        date_str: str | None = None,
        site_id: str | None = None,
        fresh_within_sec: int | None = 900,
    ) -> dict[str, Any]:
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

    def get_site_daily_summaries(self, date_str: str | None = None) -> list[dict[str, Any]]:
        """Return every raw per-site summary row for a date (used by per-site views/tests)."""
        date_str = date_str or datetime.now().strftime("%Y-%m-%d")
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM occupancy_daily_summary WHERE date = ? ORDER BY site_id ASC",
                (date_str,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_occupancy_checkpoint(
        self,
        known_inside: Any,
        unknown_inside: int = 0,
        site_id: str = "local",
        date_str: str | None = None,
        last_event_id: int | None = None,
        seeded_known: int = 0,
    ) -> None:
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

    def get_occupancy_checkpoint(
        self,
        site_id: str = "local",
        date_str: str | None = None,
    ) -> dict[str, Any] | None:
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

    def clear_occupancy_checkpoint(
        self,
        site_id: str = "local",
        date_str: str | None = None,
    ) -> None:
        """Remove the checkpoint for a site/date (used by a manual/global reset)."""
        date_str = date_str or datetime.now().strftime("%Y-%m-%d")
        with self.get_connection() as conn:
            conn.execute(
                "DELETE FROM occupancy_checkpoint WHERE site_id = ? AND date = ?",
                (str(site_id), date_str),
            )

    def reset_today_counts(
        self,
        date_str: str | None = None,
        site_id: str | None = None,
    ) -> None:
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

    def get_recent_events(
        self,
        limit: int = 50,
        date_str: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve recent occupancy events."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if date_str:
                cursor.execute(
                    """
                    SELECT * FROM occupancy_events
                    WHERE date = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (date_str, limit),
                )
            else:
                cursor.execute(
                    """
                    SELECT * FROM occupancy_events
                    ORDER BY id DESC LIMIT ?
                    """,
                    (limit,),
                )
            return [dict(r) for r in cursor.fetchall()]

    def upgrade_entry_event_identity(
        self,
        track_id: int,
        person_id: str,
        person_name: str,
        confidence: float = 0.0,
        date_str: str | None = None,
        camera_id: str | None = None,
    ) -> bool:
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
                    WHERE track_id = ? AND date = ? AND camera_id = ?
                      AND event_type = 'ENTRY' AND person_type = 'UNKNOWN'
                    ORDER BY id DESC LIMIT 1
                    """,
                    (int(track_id), date_str, cam_id_val),
                )
            else:
                cursor.execute(
                    """
                    SELECT id FROM occupancy_events
                    WHERE track_id = ? AND date = ?
                      AND event_type = 'ENTRY' AND person_type = 'UNKNOWN'
                    ORDER BY id DESC LIMIT 1
                    """,
                    (int(track_id), date_str),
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
                    (str(person_id), str(person_name), float(confidence or 0.0), row["id"]),
                )
                updated = True

            if person_id and person_id != "UNKNOWN":
                cursor.execute(
                    "SELECT id FROM attendance WHERE employee_id = ? AND date = ?",
                    (str(person_id), date_str),
                )
                if not cursor.fetchone():
                    cursor.execute(
                        "INSERT INTO attendance (employee_id, date, time, camera_id, site_id) VALUES (?, ?, ?, ?, ?)",
                        (str(person_id), date_str, time_str, cam_id_val, "local"),
                    )

        return updated

    def get_recognition_events(
        self,
        date_str: str | None = None,
        person_type: str | None = None,
        search_query: str | None = None,
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        """Retrieve recognition and occupancy events joined with employee metadata."""
        sql = """
        SELECT o.*,
               COALESCE(e.department, '') AS department,
               COALESCE(e.position, '') AS position
        FROM occupancy_events o
        LEFT JOIN employees e ON o.person_id = e.employee_id
        WHERE 1=1
        """
        params: list[Any] = []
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
            r
            for r in rows
            if q
            in " ".join([
                str(r.get("track_id", "")),
                str(r.get("person_id", "")),
                str(r.get("person_name", "")),
                str(r.get("department", "")),
                str(r.get("event_type", "")),
            ]).lower()
        ]
