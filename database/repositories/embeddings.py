"""Face embeddings gallery storage and similarity search repository mixin."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any

log = logging.getLogger("visionguard.db_manager")

if TYPE_CHECKING:
    from database.db_manager import ManagedConnection


class EmbeddingRepositoryMixin:
    """Repository methods for face embedding persistence and cosine similarity lookup."""

    if TYPE_CHECKING:
        def get_connection(self) -> ManagedConnection: ...
        def get_employee(self, employee_id: str, include_inactive: bool = False) -> dict[str, Any] | None: ...

    def save_face_embedding(
        self,
        employee_id: str,
        model_name: str,
        model_version: str,
        embedding_bytes: bytes | bytearray | memoryview,
        quality_score: float = 1.0,
        source_file: str = "",
        dim: int | None = None,
    ) -> int | None:
        """Persist a face embedding vector for an employee and model."""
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

    def get_face_embeddings(
        self,
        model_name: str | None = None,
        employee_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve stored face embeddings filtered by model_name and/or employee_id."""
        sql = "SELECT * FROM face_embeddings WHERE 1=1"
        params: list[Any] = []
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
        query_vec: Any,
        model_name: str = "sface",
        threshold: float = 0.52,
        exclude_employee_id: str | None = None,
    ) -> list[dict[str, Any]]:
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
        best_by_emp: dict[str, float] = {}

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
                log.warning(
                    "Skipping embedding id=%s for %s: dim mismatch (%s vs %s)",
                    row.get("id"),
                    eid,
                    vec.size,
                    expected_dim,
                )
                continue
            if vec.size != q.size:
                log.debug(
                    "Skipping embedding id=%s for %s: size %s != query size %s",
                    row.get("id"),
                    eid,
                    vec.size,
                    q.size,
                )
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

    def clear_face_embeddings(
        self,
        model_name: str | None = None,
        employee_id: str | None = None,
        source_file: str | None = None,
    ) -> None:
        """Delete stored face embeddings matching optional model_name, employee_id, and/or source_file."""
        sql = "DELETE FROM face_embeddings WHERE 1=1"
        params: list[Any] = []
        if model_name:
            sql += " AND model_name = ?"
            params.append(str(model_name))
        if employee_id:
            sql += " AND employee_id = ?"
            params.append(str(employee_id))
        if source_file:
            sql += " AND source_file = ?"
            params.append(str(source_file))
        with self.get_connection() as conn:
            conn.execute(sql, params)
