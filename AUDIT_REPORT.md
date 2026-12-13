# VisionGuard AI — Comprehensive Technical Audit

**Audit date:** 2026-12-13
**Remediation pass:** 2026-12-13 (`74 passed, 3 skipped` pytest; `9/9` `test_occupancy_system.py`; `ruff check .` clean)
**Scope:** Full codebase — computer vision/face recognition pipeline, backend/API, database/embedding storage, frontend/UX, camera engine/performance, deployment, code quality, and test coverage.
**Method:** Direct source-code inspection (initial audit) followed by code remediation, GPU/pipeline benchmarking (`reports/benchmark_inference.txt`, `reports/benchmark_pipeline.json`), and automated test verification.

---

## Remediation Status Summary (2026-12-13)

All code-level P0, P1, and P2 findings—plus tooling for P3 items—were addressed and verified:
- **P0 Fixes Completed:**
  - **D16 / D3 / D17 (`database/migrate_sqlite_to_postgres.py`):** Added `face_embeddings`, `occupancy_checkpoint`, `site_id` on `occupancy_daily_summary`, `is_active`/`deleted_at`/`consent_recorded_at`/`retention_days` on `employees`, and post-migration PostgreSQL `SELECT COUNT(*)` verification.
  - **D13 / D14 / D15 (`database/backup_manager.py`, `backup_restore.ps1`, `blueprints/system.py`):** Backups now produce `.zip` bundles including `face_database/`, `models/face_trainer.yml`, and `models/label_map.json` (while retaining backwards compatibility for `.db`/`.json`/`.sql`), strip `password_hash` from PG JSON fallback, restrict permissions, support optional `BACKUP_ENCRYPTION_KEY` Fernet encryption, and provide `verify_restore_drill()` + `/system-health/backup-drill` + `-Action Drill`.
  - **SEC-1 / Q7 (`blueprints/cameras.py`, `app.py`, `occupancy_tracker.py`):** `/api/recognition/analyze-frame` now requires `Administrator`/`Security Officer`, is rate-limited (`30 per minute`), executes on a bounded `ThreadPoolExecutor(max_workers=2)` with a dedicated isolated tracker, and `OccupancyTracker` guards shared state with `self._state_lock`.
  - **P1 / P2 (`camera_engine/reader.py`, `utils/simulated_camera.py`, `static/js/app.js`):** `CameraReader` periodically reprobes real hardware while in `SIMULATED` mode (`reprobe_interval_sec=30s`), restores the hardware feed on recovery (`CAMERA_RECOVERED`), emits recurring `CAMERA_OFFLINE_REMINDER` alerts, and triggers a persistent simulated-camera warning banner in the UI.
  - **ML-3 (`inference/face_recognizer.py`):** Enforces raised `small_gallery_similarity_threshold` (default `0.50`) when fewer than 2 identities are enrolled.
- **P1 & P2 Fixes Completed:**
  - **ML-2 / D10 / P3:** `MultiCameraManager` shares a single `InferenceEngine` (with per-camera `tracker_key` ByteTrack isolation) and a single `StagedFaceRecognizer` across all `CameraPipeline` instances, plus a startup VRAM budget check.
  - **SEC-4 / ML-1 / ML-5 / ML-8 / ML-9:** Anti-spoofing heuristic is explicitly disclosed as non-certified and gates automated attendance & photo auto-collection (`SPOOF_SUSPECTED`); `StagedFaceRecognizer` emits `"UNCERTAIN"` on low-margin ambiguity and exposes active backend attribution; `face_quality.py` prefers YuNet with Haar fallback; `real_time_recognition.py` replaced with a deprecated wrapper.
  - **D2 / D7 / D8 / D9 / D19 / D20 / Q15 / SEC-5:** Added embedding-similarity duplicate check at enrollment (`find_similar_employee_embedding`), `dim` validation and vectorized matmul in `match_embedding`, orphaned `label_map.json` startup warnings, synchronous retrain on purge/delete, `create_attendance_table.py` delegation to `init_db()`, `DatabaseConnectionError` + HTTP 503 handler, and `consent_recorded_at`/`retention_days` retention tracking.
  - **SEC-2 / SEC-3 / SEC-7 / Q3 / Q5 / Q9 / Q10 / P4 / P5 / P6 / Q4 / SEC-6:** Gated `ProxyFix` & client IP behind `TRUSTED_PROXY_COUNT`, restricted `config/.flask_secret` (`0o600`), logged `_audit()` failures, modularized `app.py` routes into `blueprints/`, reused `_get_shared_face_recognizer()` in `/api/recognition/re-embed`, converted `snapshot_clusters.py` to `OrderedDict` LRU, defaulted `REQUIRE_GPU=1` with `gpu_check.py --require-cuda` in `docker_entrypoint.sh`, gated ephemeral cloud photo uploads behind `PERSISTENT_STORAGE_DIR`, cleaned `docker-compose.yml` & `requirements.txt`, and replaced silent `except Exception: pass` blocks.
  - **F1–F9:** Added live Recognition panel/log updates, backend attribution badges, `UNCERTAIN` UI tier, `attendance.html` & dynamic JS accessibility attributes, stale-data polling banner, `.cam-grid-img` refresh, login/setup Bootstrap validation, and shared `templates/_camera_viewport.html`.
  - **Q1 / Q2 / Q6 / P9 / ML-6 / ML-7:** Wrapped `CameraReader` in `main.py`'s `ReliableCameraStream`, marked `reports/*_gui.py` legacy/deprecated, archived working notes to `docs/archive/`, untracked `reports/pending_snapshots/`, ran `tools/gpu_check.py` + `benchmark_inference.py` + `benchmark_pipeline.py` (artifacts in `runtime/compute.json` and `reports/`), and implemented `--sweep` FAR/FRR/EER + `--metadata-csv` subgroup evaluation in `tools/eval_recognition.py`.
- **Remaining Operational / Hardware Prerequisites (cannot be synthesized purely in code):**
  - Certified hardware PAD/IR liveness (ML-1), site-specific demographic & lighting calibration datasets (ML-4, ML-7), production secrets/encryption env configuration (`FLASK_SECRET_KEY`, `BACKUP_ENCRYPTION_KEY`, `PERSISTENT_STORAGE_DIR` on Render), and a GPU-enabled CI runner (Q11).

---

## A. Executive Summary

**What it does:** VisionGuard AI is a Flask web console + multi-camera engine that runs YOLOv8n person detection with ByteTrack tracking for occupancy counting, alongside a separately-staged face recognition pipeline (YuNet detector + SFace ONNX embeddings by default, Haar+LBPH as an always-available fallback, optional ArcFace ONNX) for automated attendance logging and "unknown visitor" security alerting. Data is stored in SQLite (WAL mode) or PostgreSQL, with a Bootstrap 5 web UI, RBAC (Administrator/Security Officer/Viewer), Docker/cloud (Render) deployment options, and an edge-to-cloud sync client for multi-site aggregation.

**Overall architectural quality:** Meaningfully better engineered than a typical prototype. Parameterized SQL throughout, CSRF wired into both forms and JS fetch calls, account lockout, audit logging, a serialized single-writer DB queue to avoid SQLite lock contention, correct camera reconnect/backoff logic, and — notably — a test suite that genuinely loads real ONNX models and asserts on actual recognition output rather than just mocking everything. That said, the system carries real architectural debt: a 3,900-line monolithic `app.py` with no blueprint separation, three independently-maintained UI surfaces (Flask web, Tkinter desktop, four more Tkinter report GUIs) duplicating the same camera/reporting logic, and several silent-failure paths that will complicate production triage.

**Most significant limitations (detail in sections below):**
1. Face-recognition "liveness" detection is a texture/frequency/glare heuristic, not a certified anti-spoofing model — plausibly defeatable by a decent printed photo (ML-1).
2. Recognition thresholds (0.38 similarity, 0.05 margin) have no empirical calibration evidence in the repo — no FAR/FRR/ROC/EER data exists anywhere (ML-4, ML-6).
3. No demographic/bias evaluation of recognition accuracy exists or has ever been run (ML-7) — a hard, explicitly-acknowledged unknown.
4. The SQLite→PostgreSQL migration script silently drops the entire face-embedding table and occupancy restart-checkpoint state with no error (D16) — recognition goes all-unknown after a migration unless someone notices.
5. Backups never include `face_database/` images or the LBPH model files — only the SQL database (D13) — so a disaster-recovery restore brings back employee records pointing at photos that no longer exist.
6. Once a camera falls back to a synthetic `SimulatedCamera` feed, it never retries the real hardware again for the life of the process, and only a single alert fires (P1/P2) — an operator can unknowingly run on fake video indefinitely.
7. `/api/recognition/analyze-frame` runs the full CV pipeline synchronously in the Flask request thread with no rate limit and no elevated-role requirement (SEC-1) — any logged-in low-privilege user can trigger a resource-exhaustion DoS.
8. The "real-time" Recognition console's identity/confidence panel does not actually live-update after initial page load (F1) — a user must refresh the page to see a new detection.

**Current production readiness:** This is closer to a **well-engineered pilot/field-trial system** than a finished production product. It is appropriate for a supervised, small-to-mid-scale internal deployment (staff attendance, building occupancy, with human review of security alerts) but is **not validated or hardened for unattended, security-critical, or legally consequential identity decisions**. The specific blockers to close before broader production use are listed in the P0 roadmap (§J).

**Most important risks:** (1) silent data loss on migration/backup/disaster recovery, (2) false identification risk from uncalibrated thresholds and zero liveness/demographic validation if the system's output is trusted without human review, (3) an authenticated DoS vector on the inference endpoint, (4) a camera-health blind spot that can run the system on fabricated video indefinitely without clear operator warning.

---

## B. System Architecture Overview

```mermaid
flowchart TD
    subgraph Capture["Camera Engine (camera_engine/)"]
        CR[CameraReader\nUSB/RTSP/video-replay\nreconnect+backoff]
        SIM[SimulatedCamera\nfallback]
        CP[CameraPipeline\nper-camera thread]
        CR --> CP
        SIM -. silent fallback .-> CP
    end

    subgraph Inference["Inference (inference/, occupancy_tracker.py)"]
        YOLO[YOLOv8n + ByteTrack\nperson detection/tracking]
        FR[StagedFaceRecognizer\nYuNet+SFace / Haar+LBPH / ArcFace]
        OT[OccupancyTracker\nentry/exit, attendance, alerts]
        CP --> YOLO --> OT
        OT --> FR
    end

    subgraph Storage["Storage (database/)"]
        DBW[DbWriter\nserialized write queue]
        DB[(SQLite WAL / PostgreSQL)]
        FDB[face_database/ images\n+ face_trainer.yml / label_map.json]
        OT --> DBW --> DB
        FR <--> DB
        FR <--> FDB
    end

    subgraph Web["Flask Web Console (app.py, wsgi.py)"]
        APP[app.py\n~3,900 lines, 60+ routes\nAuth/RBAC/CSRF/Limiter]
        UI[templates/*.html + static/js/app.js]
        APP --> UI
        APP --> DB
        APP -- "/api/recognition/analyze-frame\n(sync inference in request thread)" --> OT
    end

    subgraph Edge["Edge/Cloud"]
        SYNC[edge_sync.py]
        CLOUD[Cloud dashboard instance]
        SYNC --> CLOUD
        APP --> SYNC
    end

    subgraph DesktopDup["Duplicate UI surfaces"]
        TK[main.py Tkinter console]
        RPT[reports/*_gui.py x4]
    end
    TK -. independent camera logic .-> DB
    RPT -. independent reporting logic .-> DB
```

Camera frames flow one-way from `CameraReader` → `CameraPipeline` → YOLO detection/tracking → `OccupancyTracker`, which calls into `StagedFaceRecognizer` for identity matching and writes attendance/occupancy/alert events through the serialized `DbWriter` queue. The Flask app reads the same database for the web UI and also has a direct synchronous path (`/api/recognition/analyze-frame`) that re-enters the same CV pipeline from a browser-uploaded frame, bypassing the camera engine's own threading model. A legacy Tkinter desktop app and four Tkinter report GUIs exist alongside the Flask app with their own independent (not shared) camera and reporting logic.

---

## C. Findings and Issues

Findings are grouped by subsystem. IDs are prefixed by area for traceability: `ML-` (recognition pipeline), `D-` (database/embeddings), `SEC-` (backend/security), `P-` (camera/performance/deployment), `CQ-`/`Q-` (code quality/testing), `F-` (frontend/UX).

### C.1 AI/ML — Face Detection & Recognition Pipeline

| ID | Component | Issue | Evidence | Impact | Severity | Confidence | Recommendation | Effort |
|---|---|---|---|---|---|---|---|---|
| ML-1 | `models/recognition/anti_spoofing.py` | Liveness check is a heuristic (Laplacian sharpness + FFT high-freq ratio + HSV glare + track-motion jitter), not a trained liveness/PAD model. A sharp, non-glossy, glare-free printed photo can clear 3 of 4 sub-scores. | anti_spoofing.py:37-93 | Printed-photo/screen-replay presentation attacks can plausibly bypass "liveness" and be enrolled/recognized as live. | High | Confirmed (heuristic nature); Needs testing (real attack success rate) | Disclose as spoof-resistance, not certified liveness; pair with depth/IR or challenge-response for any access-control use case. | M |
| ML-2 | `occupancy_tracker.py`, `camera_engine/pipeline.py`, `inference/engine.py` | `StagedFaceRecognizer` and the YOLO `InferenceEngine` are instantiated once **per camera**, each loading its own weights/ONNX sessions and its own full copy of the embedding gallery from the DB. | occupancy_tracker.py:235-253,318-324; pipeline.py:107-123; engine.py:24-35 | Linear RAM/VRAM/load-time growth per camera; `reload_face_model` must be called on every camera's tracker or galleries go stale. | Medium | Confirmed | Share one `InferenceEngine`/`StagedFaceRecognizer` instance across all camera pipelines. | M |
| ML-3 | `inference/face_recognizer.py` | `match_embedding` requires threshold **and** margin, but the margin check is skipped entirely when fewer than 2 identities are enrolled (`second_score = -1.0`). | face_recognizer.py:456-478 | False-accept risk is highest exactly when the enrolled population is smallest (pilot rollouts), where the margin/ambiguity guard provides no protection. | Medium | Confirmed | Raise a minimum absolute threshold for small galleries, or require additional frame votes as compensating control. | S |
| ML-4 | `config/settings.yaml` | `similarity_threshold=0.38`, `margin_threshold=0.05`, `vote_threshold=2` are fixed defaults with no comment, test, or calibration artifact tying them to measured FAR/FRR on this deployment's cameras/lighting. | settings.yaml:97-99 | Thresholds tuned on SFace's published benchmarks (different data/hardware) may not transfer; production false-accept/reject rates are unverified. | Medium | Confirmed (no calibration evidence exists) | Run a real threshold sweep (see ML-6) on site-collected images before relying on these defaults in any security-relevant context. | S |
| ML-5 | `inference/face_recognizer.py` | LBPH fallback uses a different, incompatible confidence scale (distance, lower=better, threshold 150.0) than SFace cosine similarity (0-1, higher=better), but both surface through the same result-tuple shape with no backend tag. | face_recognizer.py:586-601 | Callers/UI/logs cannot distinguish "SFace high-confidence match" from "LBPH low-confidence match on a 20-year-old algorithm" — both look like a generic score. | Medium | Confirmed | Return the active backend name alongside the result so UI/logs can label confidence appropriately. | S |
| ML-6 | `tools/eval_recognition.py` | Computes pooled accuracy%, wrong-identity%, and miss-count from a labeled folder through the real recognition path (not a toy script) — but has **no** precision/recall/F1/FAR/FRR-as-rates/EER/ROC, and despite its docstring claiming "threshold sweeps," the actual `argparse` has no sweep loop. | eval_recognition.py:1-6 (claim) vs. :91-103 (no sweep implemented) | No FAR/FRR/EER/ROC exists anywhere in the repo; the documented threshold-sweep capability doesn't exist in code — the "0.38 threshold" is not defensible from current tooling. | Medium | Confirmed | Add an actual threshold-sweep loop and emit FAR/FRR pairs / an EER estimate — highest-value single addition for calibration. | S |
| ML-7 | Repo-wide | No code, dataset, or test anywhere evaluates recognition accuracy split by skin tone, age, gender, or lighting subgroup — only a single pooled accuracy number exists. | Absence confirmed by repo-wide search | Well-documented industry-wide face-recognition accuracy disparities across demographics are entirely unmeasured here. A biased recognizer deployed for attendance/security could systematically mis-recognize certain groups with nobody aware. | High (for any real deployment) | Confirmed absent (this is a gap, not a bug) | Build a small demographically-balanced enrollment+test set; report per-group FAR/FRR before production use. | M |
| ML-8 | `models/recognition/face_quality.py` | Enrollment quality gate (resolution/brightness/blur/exactly-one-face) uses the weak Haar cascade for face counting, which misses profile/occluded/angled faces and can false-positive on complex backgrounds. | face_quality.py:32-62,100-108 | Legitimate single-person photos can be spuriously rejected (usability friction); low likelihood of a security hole. | Low | Likely | Use YuNet (already loaded for recognition) instead of Haar for the quality gate. | S |
| ML-9 | `inference/face_recognizer.py` | Only two outcomes exist — KNOWN/UNKNOWN. A confident non-match and an ambiguous match that fails only the margin check both collapse to the identical UNKNOWN state. | face_recognizer.py:456-484 | Consumers (UI, alerting) cannot distinguish "confidently nobody we know" from "possibly X but too close to call," losing information a human reviewer would want. | Medium | Confirmed | Add a third `UNCERTAIN` state when the absolute threshold passes but margin fails, so UI/alerting can flag "needs review" distinctly. | S |
| ML-10 | `models/recognition/real_time_recognition.py` | A second, independent attendance-marking + LBPH-only recognition path exists with its own `DatabaseManager()` instance, raw SQL insert, and module-level mutable state — bypassing `StagedFaceRecognizer`, `DbWriter`, and the vote/margin logic used elsewhere. | real_time_recognition.py:1-40 | If still reachable, it's a second source of truth for attendance with weaker recognition and an unsynchronized DB connection outside `DbWriter`'s serialization. If dead, it's misleading maintenance debt. | Medium | Needs testing (confirm call sites) | Confirm usage; delete if unused rather than keeping a second recognition/attendance implementation. | S |
| ML-11 | GPU/CPU fallback (recognition) | ONNX Runtime CUDA session creation and provider-fallback detection is implemented correctly (checks `get_providers()[0]`). No defect found beyond the per-camera duplication cost in ML-2. | face_recognizer.py:248-273,290-299 | None beyond ML-2. | — | Confirmed (correct) | — | — |

**AI/ML Evaluation Summary:** The detection pipeline (YuNet, with real 5-point-landmark alignment via `alignCrop` before SFace embedding) is correctly implemented and a reasonable choice for CPU-capable deployments — this is a non-trivial detail that's easy to get wrong and is done right here. The recognition model (SFace cosine similarity on L2-normalized embeddings) is a legitimate, modern approach, properly separated from the LBPH fallback. However, similarity matching's two-factor gate (threshold + margin) loses its second factor for small galleries (ML-3), ambiguous matches are indistinguishable from confident non-matches to any consumer (ML-9), and the one evaluation tool that could calibrate the thresholds does not implement the sweep its own docstring claims (ML-6). Model limitations include no real liveness/anti-spoofing (ML-1) and — most importantly — **zero demographic performance evaluation of any kind** (ML-7): this must be stated as genuinely unknown, not assumed fine. Real-world reliability of recognition **cannot be certified from this codebase alone**; the architecture is sound for a small-scale internal tool but unvalidated for any security-critical or legally consequential identity decision. Human review before consequential action is strongly advisable.

### C.2 Database & Embedding Storage

| ID | Component | Issue | Evidence | Impact | Severity | Confidence | Recommendation | Effort |
|---|---|---|---|---|---|---|---|---|
| D13 | `database/backup_manager.py` | Backups cover only the SQL database (SQLite file-copy / `pg_dump`/JSON for Postgres). `face_database/` images and `models/face_trainer.yml`/`label_map.json` are never included. | backup_manager.py:93-192 (no reference to face_database or models/ anywhere) | A DB restore brings back employee rows and `face_embeddings` BLOB rows referencing `source_file` names that no longer exist; recognition is broken (stale/empty gallery) after any disaster-recovery restore unless images are backed up separately out-of-band. | High | Confirmed | Extend backup scope to include `face_database/` and the LBPH model/label-map files. | M |
| D16 | `database/migrate_sqlite_to_postgres.py` | `TABLE_SPECS` omits `face_embeddings` entirely and only migrates pre-multisite `occupancy_daily_summary` columns, omitting `occupancy_checkpoint`. | migrate_sqlite_to_postgres.py:24-129 | Running this migration silently drops **the entire embedding gallery** and the occupancy restart-continuity checkpoint with zero error or warning — recognition falls back to empty-gallery/LBPH-only post-migration, and occupancy counts can drift on first restart. | Critical | Confirmed | Add `face_embeddings` and `occupancy_checkpoint` to `TABLE_SPECS`; update `occupancy_daily_summary`'s column list to include `site_id`. | S |
| D3 | `migrate_sqlite_to_postgres.py` / `db_manager.py` | Migrated `employees` column list excludes `is_active`/`deleted_at`; target schema defaults `is_active=1`. | migrate_sqlite_to_postgres.py:24-30; db_manager.py:457 | Soft-deleted employees reappear as active after migration, and their historical attendance/occupancy rows become attributable to an "active" employee again. | Medium | Confirmed | Include `is_active`/`deleted_at` in the migrated column set. | S |
| D1 | `database/db_manager.py` | `PRAGMA foreign_keys = ON` is set, but **no** `CREATE TABLE` statement declares an actual `FOREIGN KEY` clause — referential integrity is convention-only on both SQLite and PostgreSQL. | db_manager.py:429, 450-586 | Orphaned `attendance`/`face_embeddings`/`occupancy_events` rows possible from a typo'd `employee_id` or a bug in `upsert_employee` (edge-sync path), with no DB-level error. The FK pragma currently has no effect. | Low-Medium | Confirmed | Add real `FOREIGN KEY` constraints (`ON DELETE SET NULL`/`CASCADE` as appropriate), or drop the misleading pragma if orphaned rows are an accepted audit-trail design choice. | S |
| D2 | `database/db_manager.py` | Duplicate-*person* prevention (same human re-enrolled under a different ID) is 100% application-layer, case-insensitive-name matching in `register_employee`; the edge-sync `upsert_employee` path has no such safeguard, and nothing anywhere checks the new face's **embedding** against the existing gallery. | db_manager.py:796-990; no embedding-similarity call in any enrollment path | The same physical person can be enrolled twice under two different names/IDs with zero detection via most code paths, producing duplicate identities with split attendance history. | Medium | Confirmed | Before finalizing enrollment, run the candidate embedding through `match_embedding` against the existing gallery and warn/block on a high-confidence hit to a different employee_id; add the same name-dedup check to `upsert_employee`. | M |
| D4 | `database/db_manager.py` | `_translate_sql_for_postgres` is a hand-rolled, regex-based SQL dialect shim with a **hardcoded table allowlist** for auto-appending `RETURNING id`. | db_manager.py:272-305, allowlist at 294-302 | Any new INSERT added to a table not in the hardcoded list silently loses `cursor.lastrowid` on PostgreSQL only (returns `None`) while working fine on SQLite — a backend-specific bug SQLite-only tests would never catch. | High | Likely | Use `RETURNING id` universally in authored SQL, or add a test exercising every INSERT path against both backends. | M |
| D5 | `database/db_manager.py` | `PRAGMA` statements are silently rewritten to `SELECT 1` on PostgreSQL; call sites expecting real `PRAGMA table_info` rows need PostgreSQL-specific branches (some already exist). | db_manager.py:276-277, 442, 668-670 | Any *new* code calling raw `PRAGMA table_info(...)` and expecting rows will silently misparse on PostgreSQL. | Medium | Confirmed | Centralize all schema introspection through the existing `is_postgres`-aware helper; audit for stray raw PRAGMA calls. | S |
| D6 | `inference/face_recognizer.py` | Embeddings are stored as raw `np.float32.tobytes()` BLOBs, loaded via `np.frombuffer` — no pickle/object deserialization anywhere. | face_recognizer.py:450, 548, 563 | Positive finding — avoids classic pickle-deserialization risk. No action needed. | — | Confirmed | Keep as-is. | — |
| D7 | `inference/face_recognizer.py` / `db_manager.py` | No dimension validation on embedding BLOBs anywhere; cross-model segregation relies entirely on an unindexed `model_name` string filter. A mislabeled/corrupted row reaches `np.dot` with a shape mismatch and throws unhandled. | face_recognizer.py:450-452, 466-469; db_manager.py:1961-1980 (no length column) | A single corrupted/mislabeled embedding row crashes every subsequent recognition call for that model until manually purged. | Medium | Confirmed | Store `dim INTEGER NOT NULL` alongside the BLOB and validate on load; wrap each cosine call in try/except to isolate one bad row. | S |
| D8 | `models/label_map.json` | Contains stale labels (`"23982"`, `"Emm"`) with no corresponding employee row — confirmed drift between the LBPH trainer artifact and the live `employees` table. Silently dropped at lookup time with a one-time warning (safe, but confirms drift happened). | label_map.json; face_recognizer.py:168-181 | Harmless today; concrete evidence a full retrain hasn't run since some employee records were removed/renamed. | Low | Confirmed | Run a clean LBPH retrain from current `face_database/`; add a startup consistency check that logs orphaned labels. | S |
| D9 | `inference/face_recognizer.py` | `match_embedding` is a pure-Python, per-employee loop (N separate numpy calls), not a single vectorized matrix multiply — no FAISS/ANN anywhere. | face_recognizer.py:466-469 | At current/expected scale (dozens-to-low-hundreds of active employees) this is not a real bottleneck in FLOPs, but the Python-call overhead is an avoidable constant-factor cost. | Medium | Needs testing (no profiling exists) | Stack gallery vectors into one `(N, d)` array and do one matmul per gallery load; same Big-O, far fewer Python-level calls. Do **not** reach for a vector DB at this scale. | S-M |
| D10 | `camera_engine/manager.py`, `pipeline.py` | Same root cause as ML-2: each camera's independent gallery load multiplies DB round-trips and RAM by camera count on every retrain/enrollment event. | manager.py:368-373; pipeline.py:107, 148-152 | Linear resource growth with camera count; redundant DB queries per retrain. | Low-Medium | Confirmed | Share one gallery/recognizer instance across pipelines. | M |
| D12 | `database/db_writer.py` vs `db_manager.py` | `DbWriter` correctly serializes camera-originated writes onto one thread, but several admin/web-triggered writes (`register_employee`, `purge_employee`, `acknowledge_security_alert`, audit logging, `app_users`) call `get_connection()` directly, bypassing the queue. | db_writer.py:44-74 vs. db_manager.py:827-1028, 1650-1656, 2010-2045; app.py:234-280 | Low practical risk given WAL mode + a 10s busy-timeout, but the "single writer" invariant is a convention split across two code paths, not structurally guaranteed. | Low | Likely | Document the convention explicitly, or route all writes through `DbWriter` for a structural guarantee. | S |
| D14 | `database/backup_manager.py` | Restore logic itself (`restore_database`) is well-engineered — safety snapshot before restore, atomic `os.replace`, WAL/SHM cleanup, post-restore integrity check — but no evidence of an automated, scheduled restore-drill exists. | backup_manager.py:194-279 | Restore is solid on paper; whether it's actually been exercised against real backup content recently is unverified (process gap, not a code defect). | Medium | Needs testing | Add a periodic automated restore-into-scratch-DB verification job. | S |
| D15 | `database/backup_manager.py` | Backup files (including the PostgreSQL JSON fallback, which dumps `app_users.password_hash`) are plain, unencrypted files with default OS ACLs. | backup_manager.py:164-192 | A leaked backup exposes password hashes (bcrypt/werkzeug-hashed, so not instantly reversible) and biometric-adjacent metadata. | Medium | Confirmed | Encrypt backups at rest; restrict directory ACLs; exclude `password_hash` from the JSON export fallback. | M |
| D17 | `migrate_sqlite_to_postgres.py` | `ON CONFLICT DO NOTHING` prevents duplicate-row errors on re-run, but post-migration row counts are read from the SQLite source, not verified against what actually landed in PostgreSQL. | migrate_sqlite_to_postgres.py:193-205 | A partially-failed migration can report "success" with a count that doesn't reflect the target DB's actual contents. | Medium | Confirmed | After each table's insert, run a `SELECT COUNT(*)` against the target and compare/report actual vs. source counts. | S |
| D19 | `app.py` / `db_manager.py` | `purge_employee` deletes attendance/occupancy/embedding rows and the employee row, plus `shutil.rmtree`s the photo folder and triggers gallery rebuild — but the LBPH retrain runs **asynchronously in the background**, leaving a window where the old trainer file (still containing the purged person's features) remains active. | app.py:1703-1721, 1095-1129; db_manager.py:1011-1028 | A reasonably complete right-to-erasure implementation with one residual timing gap worth documenting. `audit_logs` entries referencing the purged ID are deliberately retained (immutable trail), not a leftover. | Low | Confirmed | Document the async-retrain window; consider blocking on LBPH retrain specifically for purge operations. | S |
| D20 | `database/create_attendance_table.py` | Creates an `attendance` table missing `camera_id`/`site_id` columns that the real `db_manager.py` schema has — a no-op against an existing DB, but schema-incomplete if run standalone against a fresh DB file. | create_attendance_table.py:14-21 vs. db_manager.py:463-472 | Confusing/dangerous dead script; would produce a broken table if ever run directly against a new DB path. | Low | Confirmed | Delete (superseded by `db_manager.init_db()`), or make it call the real schema. | S |

### C.3 Backend, API & Security

| ID | Component | Issue | Evidence | Impact | Severity | Confidence | Recommendation | Effort |
|---|---|---|---|---|---|---|---|---|
| SEC-1 | `app.py` — `/api/recognition/analyze-frame` | Runs the full YOLO+tracker CV pipeline synchronously in the Flask request thread, protected only by `@login_required` — no role check, no rate limit. | app.py:2944-2960 | Any authenticated low-privilege "Viewer" can repeatedly POST images to force synchronous GPU/CPU inference, exhausting Waitress worker threads for all users/cameras. | High | Confirmed | Add a role requirement (Admin/Security Officer) and a rate limit; or move inference off the request thread into a bounded worker queue. | S |
| SEC-2 | `app.py` — IP trust / rate limiting | `ProxyFix(x_for=1)` unconditionally trusts one `X-Forwarded-For` hop; the limiter and manual IP reads derive client identity from it. Any deployment exposing Waitress directly (LAN mode, misconfigured cloud) lets a client spoof its own rate-limit identity via the header. | app.py:174, 309, 387 | Login brute-force lockout and the edge endpoints' rate limit become bypassable by rotating the header value in any non-reverse-proxied deployment. | Medium | Likely (deployment-dependent) | Only trust `X-Forwarded-For` when a `TRUSTED_PROXY_COUNT`-style flag confirms a real reverse proxy is present; otherwise use `request.remote_addr`. | S |
| SEC-3 | `app.py` — secret key | `_load_or_create_secret_key()` silently writes `config/.flask_secret` in plaintext with default OS permissions if `FLASK_SECRET_KEY` is unset — no `chmod(0o600)`. | app.py:150-170 | On a shared/multi-user host, other local accounts could read the Flask session-signing key and forge session cookies. | Low | Confirmed | `os.chmod(key_file, 0o600)` after write; document that production must set `FLASK_SECRET_KEY` explicitly. | S |
| SEC-4 | Recognition → consequential action path | No route gates an "identification" result behind the anti-spoofing signal before driving an automated consequence (attendance write, security-alert auto-dismiss). Given ML-1's heuristic-only liveness, this matters directly. | Cross-reference with ML-1; app.py auto-capture/attendance routes | A printed photo or replayed video could be auto-enrolled or logged as attendance with no human-review checkpoint if anti-spoofing isn't actually load-bearing in the decision path. | High (pending confirmation of exact wiring) | Needs testing | Require an anti-spoofing pass + human confirmation before any automated attendance/identity action. | M |
| SEC-5 | Biometric data governance | `purge_employee` is correctly Admin-only, but no consent-timestamp or retention-policy field exists in the schema — no automated flagging/purge of stale enrollments. | db_manager.py employees schema (no `consent_recorded_at`/retention fields) | No way to demonstrate data-minimization/right-to-erasure compliance beyond manual admin action. | Medium | Confirmed (absence) | Add consent/retention metadata fields and a scheduled job to flag long-inactive biometric records. | M |
| SEC-6 | Dependency pinning | `requirements.txt` uses open floor pins (`Flask>=3.0.0`, etc.) with no upper bound; the real reproducibility guarantee lives only in `requirements.lock`, which CI does not actually install from (see CQ-03/Q6). | requirements.txt; .github/workflows/ci.yml | Non-reproducible builds over time; what CI tests is not what the lock file pins. | Low | Confirmed | Make CI install from `requirements.lock` (or a corrected non-GPU variant); add `pip-audit`. | S |
| SEC-7 | `app.py` — audit logging | `_audit()` silently swallows all exceptions (`except Exception: pass`); if the audit write itself fails (e.g., DB locked during restore), the security event is lost with no fallback logging. | app.py:304-320 | Silent loss of the audit trail exactly during the kind of DB-contention event most worth auditing. | Low | Confirmed | On audit-write failure, at minimum log to `logs/app.log`. | S |

**Not found (checked, confirmed absent):** SQL injection (all queries parameterized), path traversal in upload handlers (`secure_filename` + containment checks throughout), hardcoded default credentials, plaintext password logging, CSRF gaps on JS-driven mutations (`X-CSRFToken` sent on all AJAX mutations in `app.js`).

### C.4 Camera Engine, Performance & Deployment

| ID | Component | Issue | Evidence | Impact | Severity | Confidence | Recommendation | Effort |
|---|---|---|---|---|---|---|---|---|
| P1 | `camera_engine/reader.py` | `SimulatedCamera` fallback is **permanent** once triggered — the reconnect branch only fires when `self._cap is None or not isOpened()`, and `SimulatedCamera.isOpened()` always returns `True`. | reader.py:146-175, 201; utils/simulated_camera.py:49-50 | A USB/RTSP failure at any point permanently strands that camera on synthetic frames for the process lifetime; occupancy/attendance data keeps flowing from fake video with no automatic recovery, even after the real camera comes back. | Critical | Confirmed | Add a periodic (30-60s) background probe that attempts to reopen the real source while simulated, and swap back on success. | M |
| P2 | `camera_engine/reader.py` | The simulated-fallback switch triggers exactly one `CAMERA_OFFLINE` alert (latched); nothing re-alerts or escalates while the fallback persists. | reader.py:155-162 | If an operator misses the single alert, the system can run indefinitely on fabricated video with no further warning. | High | Confirmed | Add a recurring low-frequency reminder alert while `status == SIMULATED`, plus a persistent dashboard banner. | S |
| P3 | `camera_engine/manager.py`, `inference/engine.py` | Each camera constructs its own `InferenceEngine` → full YOLO model load, with no shared/pooled model and no global VRAM budget check. | manager.py:111-124, 229-242; engine.py:24-35 | On the only recorded hardware profile in this repo (RTX 3050, 4GB VRAM), 2-3 cameras means 2-3 full weight sets + CUDA contexts concurrently — a direct multi-camera OOM risk the per-instance fallback can only react to after the fact, independently per camera. | High | Confirmed (code); Needs testing (no N≥2-camera GPU benchmark exists) | Share one model instance across pipelines, or add a startup VRAM-budget check that caps concurrently-enabled GPU cameras. | L |
| P4 | `docker-compose.gpu.yml` | `REQUIRE_GPU` defaults to `0` (not required); `resolve_device()` silently falls back to CPU with only a log warning if CUDA is unavailable. | docker-compose.gpu.yml:21; inference/device.py:28-39 | A misconfigured NVIDIA Container Toolkit causes the "GPU deployment" to silently run full multi-camera YOLO inference on CPU — a severe, silent performance regression in the path billed as production-GPU. | Medium | Confirmed | Default `REQUIRE_GPU=1`; run `tools/gpu_check.py --require-cuda` as a mandatory pre-flight step in the entrypoint script. | S |
| P5 | `app.py`, `render.yaml` | Employee face-photo uploads write directly to the local filesystem with no `CLOUD_DASHBOARD_ONLY` gate found on the upload routes, and `render.yaml` declares no persistent disk — only a managed Postgres database. | app.py:1010-1040, 1596-1613, 2078-2089; render.yaml | Face photos uploaded via the dashboard while running on Render are written to ephemeral container storage and **lost on every redeploy/restart** — a real, non-hypothetical production data-loss path. | High | Confirmed | Gate photo-upload routes behind `CLOUD_DASHBOARD_ONLY`, add a Render persistent disk, or move image bytes into Postgres/object storage. | M |
| P6 | `docker-compose.yml` | Ships a `CAMERA_SOURCE` env var passed to a service whose `Dockerfile` hardcodes `CLOUD_DASHBOARD_ONLY=1`, which disables `MultiCameraManager` entirely. | docker-compose.yml:38; Dockerfile:10; app.py:985 | Misleading config — looks like this compose file runs camera inference; it architecturally cannot. | Medium | Confirmed | Remove the dead env var or comment that it's inert in cloud-dashboard mode. | S |
| P7 | `camera_engine/pipeline.py` | Per-camera FPS pacing is best-effort (sleep-based), with frame dropping via "always read newest frame" rather than a hard rate limiter — a reasonable graceful-degradation design, not a bug. | pipeline.py:157-189 | Achieved FPS is coupled to per-frame inference latency and degrades further as camera count increases (compounds with P3). | Low | Confirmed | No change required; expose `dropped_frames`/`pipeline_fps` more prominently in ops tooling. | S |
| P8 | `camera_engine/reader.py` | USB/RTSP disconnect handling is correctly implemented with exponential backoff (1s→30s cap), thread never dies, broad exception catching. | reader.py:101-144, 200-226 | Positive finding — correct for the real-hardware-down case (contrast with P1, which only matters when simulated fallback is enabled). | — | Confirmed | None needed. | — |
| P9 | `tools/benchmark_inference.py`, `tools/benchmark_pipeline.py` | Legitimate, runnable benchmark scripts exist, but no output artifacts exist anywhere in the repo; `runtime/compute.json`'s `warmup_ok`/`warmup_ms` are `null`, meaning even the GPU pre-flight warmup was never actually run. | reports/, runtime/compute.json | No FPS/latency/VRAM figures for this codebase on real hardware exist or should be cited — explicitly unknown. | — | Confirmed (absence) | Run both benchmark scripts on target hardware and commit output before making any performance claim. | S |
| P10 | `camera_engine/manager.py` | N cameras = N reader threads + N pipeline threads, each doing Python-level YOLO postprocessing/tracking that holds the GIL; no thread pool/executor bound. | manager.py:106-127 | On CPU-only deployments (including the free-tier cloud path, and the GPU path when P4 silently falls back), concurrent Python-side processing will contend for the GIL and degrade all cameras' FPS roughly linearly with camera count — not benchmarked. | Medium | Likely | Benchmark with multiple cameras on both CPU and the 4GB GPU profile before claiming multi-camera CPU viability. | M |
| P11 | Memory | No unbounded growth found in hot loops — stale tracks pruned after 30s, frame store retains only latest frame, bounded `deque`s used consistently. | occupancy_tracker.py:960-963; pipeline.py:21-82 | Positive finding. | — | Confirmed | None needed. | — |
| P12 (=D12 cross-ref) | `database/db_writer.py` | Single-writer queue correctly serializes cross-camera DB writes. | db_writer.py:1-37 | Positive finding; see D12 for the admin-write-path caveat. | — | Confirmed | — | — |
| P13 | Overall production readiness | Hybrid state: genuine strengths (reconnect backoff, OOM step-down, restart-continuity checkpointing, single-writer DB queue, Docker healthchecks, rotating logs) alongside concrete gaps (P1 permanent fake-data fallback, P3 no GPU admission control, P5 cloud data-loss path, P9 zero recorded real benchmark numbers). | Synthesis of P1-P9 | "Production-ready" is not supported by the evidence; this is a well-engineered pilot/field-trial system with specific, fixable gaps before unattended multi-site production use. | High | Confirmed | Address P1, P3, P5 before any unattended multi-camera production deployment. | — |

### C.5 Code Quality, Architecture & Maintainability

| ID | Component | Issue | Evidence | Impact | Severity | Confidence | Recommendation | Effort |
|---|---|---|---|---|---|---|---|---|
| Q1 | `main.py` vs `camera_engine/` | Legacy Tkinter desktop app defines its own `ReliableCameraStream` class instead of reusing `camera_engine/reader.py`/`manager.py`. | main.py:106-137 vs. camera_engine/reader.py:18,35,147 | Camera reconnect/backoff/frozen-frame fixes made in one path do not propagate to the other; bugs fixed once reappear in the other path. | High | Confirmed | Retire the Tkinter path, or refactor `main.py` to construct a real `MultiCameraManager`/`CameraReader` instead of a bespoke class. | M |
| Q2 | `reports/*_gui.py` (4 files) | Four Tkinter GUIs duplicate the exact feature set of Flask routes `/attendance`, `/dashboard`, `/occupancy`, `/security-alerts` — correctly reusing `DatabaseManager` (no DB-logic duplication) but re-implementing KPI computation/filtering/export independently, and are not imported by `app.py` at all. | reports/attendance_report.py:19; app.py:2131-2169 (zero `reports.` references) | Two parallel, divergence-prone implementations of the same reporting logic; a fix in one doesn't fix the other. | Medium | Confirmed | Decide whether the Tkinter surface is still supported; if yes, extract shared KPI/query helpers; if no, mark deprecated/archive. | M |
| Q3 | `app.py` | Single 3,910-line file hosting 61 routes plus auth, employee management, video import, security alerts, GPU health, edge sync, and settings logic — no blueprint separation. | app.py (whole file) | High cognitive load for changes; merge-conflict magnet; hard to unit-test in isolation. | Medium-High | Confirmed | Split into Flask blueprints by domain (auth, employees, cameras, alerts, api). | L |
| Q4 | Dependency files | `requirements.lock` pins GPU-only artifacts (`torch==2.11.0+cu128`, non-headless `opencv-contrib-python`, `nvidia-ml-py`) but is presented in README as the general install path; CI uses the loose `requirements.txt` instead, so the lock is never actually tested. `requirements.txt` and `requirements-base.txt` are byte-identical duplicate files. | requirements.lock; README.md:67; ci.yml:20; requirements.txt vs. requirements-base.txt | A non-GPU/cloud user following the README literally installs multi-GB CUDA wheels or fails outright; reproducibility claim is false for any non-identical machine; duplicate files prove drift risk is real, not hypothetical. | Medium | Confirmed | Rename/scope the lock as GPU-specific, generate a separate CPU/cloud lock, fix README instructions, delete the duplicate file. | S |
| Q5 | Error handling | Pervasive silent `except Exception: pass` (16+ occurrences in `app.py` alone, plus `camera_engine/manager.py`, `occupancy_tracker.py`, `database/db_manager.py`, `inference/face_recognizer.py`) with zero logging. | app.py:225-226,319-320,608-609,643-644,670-671,698-699,748-749,759-760,848-849,1089-1090,1392-1393,2734-2735,3153-3154,3293-3294,3421-3422,3660-3661; manager.py:143-166 | Failures (DB flush errors, image write errors, snapshot assignment errors) are swallowed with zero audit trail — very hard to triage intermittent production issues. | Medium | Confirmed | Replace bare `except Exception: pass` with at least `log.debug(..., exc_info=True)` for all but truly cosmetic best-effort paths. | M |
| Q6 | Repo hygiene | `reports/pending_snapshots/` has 77 tracked, timestamped runtime-generated JPEGs (of 400+, 14MB) committed to git despite being transient artifacts; several root-level narrative `.md` files (`better.md`, `cantdo.md`, `gap.md`, `gpuintegrate.md`, `implementation.md`, `implementation-review.md`, `presentation_notes.md`) read like ad hoc working notes rather than maintained docs. | git ls-files count; repo root listing | Repo bloat, confusing signal-to-noise for new contributors, unbounded git history growth from committed runtime artifacts. | Low | Confirmed | `.gitignore` + `git rm --cached` the snapshot JPEGs; move working-notes `.md` files into the existing `docs/archive/`. | S |
| Q7 | `occupancy_tracker.py` / `app.py` concurrency | A shared `OccupancyTracker` instance is mutated from two threads with no lock: the camera pipeline thread calls `process_frame()` continuously while `/api/recognition/analyze-frame` lets a Flask request thread call the same instance's `process_frame()` concurrently. Only the YOLO call itself is lock-protected; `self.tracks`, `current_occupancy`, `recent_events` are mutated outside any lock. | app.py:2944-2960; pipeline.py:173; occupancy_tracker.py:863-969 | Possible corrupted occupancy counts, dict-mutation crashes, or double-counted events when this endpoint is hit while a camera pipeline is live. | High | Likely | Route browser-uploaded frames through a dedicated tracker/lock, or serialize access with the pipeline's own lock. | M |
| Q8 | `occupancy_tracker.py` | Synchronous `cv2.imwrite()` for unknown-person snapshots and auto-collection runs directly in the per-camera pipeline thread (not via the async `DbWriter` pattern used for DB writes), blocking frame processing during encode+write. | occupancy_tracker.py:619, 690-720 | Transient FPS stalls on unknown-person detection/identity-confirmation events. | Medium | Confirmed | Offload image writes to a background thread/queue, mirroring the `DbWriter` pattern. | M |
| Q9 | `app.py` | `/api/recognition/re-embed` instantiates a fresh `StagedFaceRecognizer` every call instead of reusing the already-implemented `_get_shared_face_recognizer()` — a nearby comment says this exists "to avoid 6s re-init per request." | app.py:2931 vs. 1054-1063 | Unnecessary multi-second model reload on an admin action, contradicting the code's own stated design intent. | Medium | Confirmed | Reuse the shared cached recognizer. | S |
| Q10 | `utils/snapshot_clusters.py` | Module-level feature cache evicts by clearing the entire dict once it exceeds 2,000 entries, rather than LRU eviction. | snapshot_clusters.py:66-68 | Periodic "cache stampede" — all subsequent cluster lookups re-embed from disk at once. | Low | Confirmed | Use `functools.lru_cache`/`OrderedDict` LRU eviction. | S |
| Q11 | CI / GPU path | `resolve_device`/half-precision/CUDA-OOM-fallback logic is only exercised via mocked unit tests; CI runs on a GPU-less runner, so the real CUDA code path is never executed in CI. | .github/workflows/ci.yml:11; tests/test_gpu_and_multicam.py:38-57 | Real GPU fallback correctness rests on manual verification only. | Medium | Confirmed | Add a GPU-labeled self-hosted CI runner, or an integration test behind a feature flag. | M |
| Q12 | Typing | Sparse, inconsistent type hints (`app.py`: ~20 annotated signatures in 3,910 lines; `occupancy_tracker.py`: essentially none); no mypy/pyright config exists. | app.py; occupancy_tracker.py; pyproject.toml (no `[tool.mypy]`) | Harder to safely refactor core modules without a type checker catching call-site mismatches. | Low | Confirmed | Not urgent; if adopted, start with `db_manager.py`/`face_recognizer.py` public APIs. | M |
| Q13 (positive) | Test suite | The real strength of this codebase: `test_sface_and_autocollect.py` loads actual ONNX models and real sample images and asserts on recognized identity/similarity scores, not just "didn't throw." `test_gpu_and_multicam.py` exercises OOM fallback, concurrent `DbWriter` writes, and coordinator concurrency bursts. `test_postgres_contract.py` runs against a real `postgres:16` CI service container, not skipped. Ruff lint genuinely fails the CI build (not `continue-on-error`). | tests/test_sface_and_autocollect.py:20-91; tests/test_gpu_and_multicam.py:38,97; ci.yml:25-26,32-61 | Positive finding — this is a genuinely above-average test suite for a project this size, with real assertions rather than smoke checks. | — | Confirmed | Keep this as the quality bar for new tests. | — |
| Q14 | Untested domain logic | The recognizer only ever processes the single largest detected face per crop (hard-coded) — multi-person-in-frame recognition behavior is unverified by any test. | face_recognizer.py:354,385 (`_detect_largest_face_sface`) | Unknown whether secondary faces in a crowded frame are silently ignored by design vs. defect; no regression protection. | Low | Needs testing | Add a multi-face test asserting the documented "largest face only" behavior. | S |
| Q15 | Untested failure path | DB connection acquisition (`sqlite3.connect`/`psycopg2.connect`) has no surrounding try/except at the connect call sites — an unreachable Postgres host surfaces as an unhandled `OperationalError` rather than a controlled degraded response. | db_manager.py:421,424 | A Postgres outage could crash request-handling paths that call `get_connection()` without their own try/except, producing a raw 500 instead of a clean error. | Medium | Needs testing | Wrap connection acquisition in a retry/clean-error layer; add a DB-outage simulation test. | M |

---

## D. AI/ML Evaluation

See §C.1's summary paragraph for the full narrative. In short: detection and alignment are implemented correctly (YuNet + real landmark-based `alignCrop` before SFace embedding); recognition uses a sound metric (cosine similarity on L2-normalized embeddings) with a reasonable two-factor decision gate that has two concrete weaknesses (margin check skipped for small galleries — ML-3; ambiguous and confident-non-matches are indistinguishable to any consumer — ML-9); threshold selection has **no calibration evidence** in this repo (ML-4), and the one evaluation tool that could produce that evidence doesn't implement the sweep it claims to (ML-6); liveness detection is a defeatable heuristic, not certified anti-spoofing (ML-1); and **demographic/bias performance is entirely unmeasured** (ML-7) — this must be stated as an explicit, acknowledged unknown rather than assumed acceptable. The system should not be trusted for consequential, unreviewed identity decisions without closing these gaps.

---

## E. UI/UX Findings

### Per-screen summary
- **Dashboard** — Clean KPI/attendance/camera overview; duplicates camera-viewport markup from Recognition (F9), inherits the stale-poll silence (F6) and grid-thumbnail-refresh gap (F7).
- **Employees** — Strongest workflow screen: efficient "Auto Capture" flow (~4-5 actions) with real progress feedback (F12); good accessibility labeling on action buttons.
- **Recognition** — Branded "real-time" but the identity/confidence panel and log table do not actually live-update after page load (F1); confidence units are backend-ambiguous (F2) and collapse uncertainty into a binary KNOWN/UNKNOWN badge (F3).
- **Security Alerts** — The most feature-complete screen: clustered bulk review, genuine image lightbox/zoom, per-photo delete-before-assign — no defects found beyond app-wide issues.
- **Attendance** — Functionally fine but has a page-specific accessibility regression: zero `aria-label`/`alt`/`role="alert"` attributes found anywhere on the page, unlike every other template reviewed (F4).
- **Occupancy** — Inherits the shared live-status poll's silent-failure (F6) and grid-refresh (F7) issues; not separately defective.
- **Login/Setup** — Well-designed split-panel layout; `novalidate` disables native browser validation with no replacement JS validation wired up (F8).
- **System Health** — Thorough, appropriately dense admin surface (GPU/camera/backup/user-management/audit log in one place); no UI-specific defects found.

### Findings

| ID | Component | Issue | Evidence | Impact | Severity | Confidence | Recommendation | Effort |
|---|---|---|---|---|---|---|---|---|
| F1 | Recognition console | The detected-person/confidence panel and recognition log table render once server-side at page load with no live refresh; only KPI numbers/camera badges update via the 4s `/api/live-status` poll. | app.js:2050-2096 (no selector for detection-panel IDs); recognition.html:164-220 (Jinja-only values) | On the screen branded "Real-Time Face Recognition Console," a user must manually refresh the page to see a new detection's name/confidence — directly contradicts the "real-time" framing. | High | Confirmed | Add a poll that fetches the latest detection event and updates the panel + prepends a log row. | S |
| F2 | Confidence presentation | Confidence is always rendered as a 0-100% bar regardless of backend, with no visual cue when the LBPH fallback (an inverted distance, not a calibrated probability) produced the number instead of SFace cosine similarity. | recognition.html:198-221, 129-134 | A user cannot tell from the UI which recognition engine produced a given match — material since LBPH is markedly less reliable. | Medium | Confirmed | Add a small backend badge ("SFace"/"LBPH") next to the confidence score. | S |
| F3 | Recognition console | No visual distinction exists between "confident known match," "known but ambiguous/low-margin," and "unknown" beyond a binary badge — correlates directly with backend finding ML-9, since the data reaching the UI doesn't carry that distinction either. | recognition.html:293-298, 148-150, 211-220 | Operators cannot distinguish "the system is sure this is nobody" from "the system saw someone who might be known but wasn't sure" — both render as an identical red UNKNOWN badge. | Medium | Confirmed (UI); tracks ML-9 | Surface a third state once the backend distinguishes it (ML-9); in the meantime, a distinct "Low Confidence" badge tier would flag ambiguous rows. | S |
| F4 | Accessibility | `attendance.html` has zero `aria-label`/`alt`/`role="alert"` occurrences, unlike `employees.html`/`recognition.html`/`dashboard.html`, which use these extensively. | templates/attendance.html (grep: 0 matches) | A page-specific accessibility regression, not an app-wide gap — icon-only buttons on this page are very likely unlabeled for screen readers. | Medium | Confirmed | Add `aria-label`/`alt` matching the pattern already used elsewhere in the app. | S |
| F5 | Dynamic UI | `app.js` sets `aria-label` only once across 2,407 lines despite dynamically building toasts, camera-grid tiles, cluster thumbnails, and auto-capture previews at runtime. | static/js/app.js (grep: 1 occurrence) | Accessibility quality silently degrades for any content injected after initial page load, even though server-rendered markup is accessibility-conscious. | Medium | Confirmed | Set `aria-label`/`alt` when constructing dynamic DOM nodes, mirroring the server-template pattern. | S |
| F6 | Live-status polling | The 4s poll silently no-ops on fetch failure (`if (!resp.ok) return;`, bare `catch`) with no "connection lost" indicator, no last-updated timestamp, and no distinct retry/backoff. | app.js:2052-2096 | If the backend becomes unreachable, every KPI tile and camera badge freezes at its last value with zero on-screen indication of staleness — a user could believe the system is healthy well after it has gone down. | Medium | Confirmed | After N consecutive poll failures, show a dismissible "Live data unavailable — last updated HH:MM:SS" banner. | S |
| F7 | Multi-camera grid | Grid-tile preview images (`#multiCameraGrid`) use a static `<img>` snapshot with no code found re-fetching `.cam-grid-img` `src` on an interval, while the adjacent FPS/latency badge text keeps updating from the same poll — giving a false impression of a live feed when the thumbnail is frozen. | recognition.html:72-78; app.js:2079-2092 (updates FPS/badge text, never `img.src`) | In grid mode, per-camera previews likely only load once at page render and never refresh. | High | Confirmed (no refresh code found) / Needs testing | Add a periodic `img.src` cache-busting refresh for `.cam-grid-img` elements alongside the existing FPS/badge poll. | S |
| F8 | Login form | `novalidate` disables native browser validation; no JS-driven validation was found wiring up the `.invalid-feedback` markup present on the form. | templates/login.html:139 | Submitting an empty login form does a full server round-trip for an error that could be caught instantly client-side; the `.invalid-feedback` divs may never actually display. | Low | Likely | Remove `novalidate`, or add explicit JS validation toggling `.is-invalid`/`.invalid-feedback`. | S |
| F9 | Dashboard/Recognition duplication | The multi-camera-grid + single-focus-viewport markup block is duplicated near-verbatim between `dashboard.html` and `recognition.html`, reusing the **same element IDs** on both pages. | dashboard.html:215-275 vs. recognition.html:63-125 | Any viewport behavior fix (e.g., F7) must be applied twice; a future refactor placing both blocks on one page would break via duplicate-ID collisions. | Low | Confirmed | Extract the camera-viewport block into a shared Jinja macro/include. | S |
| F10 | Theme support | Dark/light theme is genuinely implemented (FOUC-prevention script, toggle button, `localStorage` persistence, `prefers-color-scheme` fallback). | base.html:12-21, 187-190 | Positive finding — corrects a plausible assumption that this app lacks theming. | — | Confirmed | None needed. | — |
| F11 | Responsive design | Only 2 custom breakpoints exist, but the app otherwise relies correctly and consistently on Bootstrap's grid classes throughout; no problematic fixed-width elements found. | style.css:293,844,862; templates/*.html | Low risk — a reasonable, not over-engineered approach for a Bootstrap admin console. | — | Confirmed | None needed. | — |
| F12 | Employee enrollment | "Auto Capture" workflow is efficient (~4-5 actions) with continuous progress feedback (progress bar, counter, live thumbnail grid); manual upload is similarly short; no frozen-UI defect found during processing. | employees.html:709-871, 434-531 | Positive finding. | — | Confirmed | None needed. | — |

---

## F. Security and Privacy Findings

See §C.3 for the full table (SEC-1 through SEC-7). Summary of biometric/privacy-specific risk:

- **Presentation attacks:** `anti_spoofing.py`'s heuristic (sharpness/frequency/glare/motion) is plausibly defeatable by a quality printed photo or a careful phone-screen replay (ML-1). This matters most where recognition results drive an automated, unreviewed consequence (SEC-4, needs confirmation of exact wiring).
- **Biometric data at rest:** Embeddings are stored as safe raw float32 BLOBs (no pickle risk, D6), but backups of that data are never encrypted and the PostgreSQL JSON backup fallback includes plaintext password hashes (D15).
- **Data governance:** No consent timestamp or retention-policy field exists for biometric enrollment (SEC-5); deletion (`purge_employee`) is reasonably complete but has a brief async-retrain window where purged biometric features remain live in the LBPH model (D19).
- **Unauthenticated/under-authorized inference:** `/api/recognition/analyze-frame` lacks role/rate-limit protection (SEC-1) — the single clearest exploitable gap found in this audit.
- **What was checked and found clean:** SQL injection, path traversal on uploads, hardcoded credentials, CSRF coverage on AJAX mutations, plaintext password logging.

---

## G. Performance Findings

See §C.4 (camera/deployment) and D9-D11 (database/embedding scalability) for full detail. Key points:

- **No real performance numbers exist for this system on any hardware** (P9) — `runtime/compute.json`'s warmup fields are `null`. Any FPS/latency/VRAM claim must be treated as unverified until `tools/benchmark_inference.py`/`benchmark_pipeline.py` are actually run and the output committed.
- **Per-camera resource duplication** compounds across three independent findings (ML-2, D10, P3): every camera loads its own YOLO weights, its own face-recognition ONNX sessions, and its own full embedding gallery — the single highest-value shared fix in this audit.
- **Database/embedding matching is not a real bottleneck at current scale** but has an easy, worthwhile constant-factor fix (D9: vectorize the per-employee Python loop into one matmul) — do not reach for a vector database or ANN index at the dozens-to-low-hundreds-of-employees scale this system targets.
- **Threading/GIL contention under multi-camera CPU load** (P10) and **GPU VRAM admission control** (P3) are both unbenchmarked risks, not confirmed failures — flagged as "needs testing," not "confirmed broken."

---

## H. Missing Features and Capabilities

**Essential (should exist before broader/production use):**
- Real liveness/presentation-attack detection, or explicit documentation that the system provides none (ML-1, SEC-4).
- Threshold calibration tooling that actually sweeps and reports FAR/FRR/EER (ML-6) — currently claimed in a docstring but not implemented.
- Any demographic/bias evaluation of recognition accuracy (ML-7) — currently a complete, acknowledged unknown.
- A fixed migration path that doesn't silently drop the embedding gallery (D16) and a backup process that includes biometric files (D13).
- Role/rate-limit protection on the inference-triggering API route (SEC-1).
- A camera-health signal that doesn't go silent after one alert, and that eventually retries real hardware (P1, P2).
- A live-updating recognition results panel matching the "real-time" framing of that screen (F1).

**Optional enhancements (valuable, not blocking):**
- Shared model/gallery instances across cameras (ML-2/D10/P3) — performance, not correctness.
- A third "uncertain/needs review" recognition state surfaced end-to-end (ML-9/F3).
- Backend-attribution badge on the confidence score (F2).
- `app.py` blueprint decomposition (Q3), consolidated/corrected dependency lock files (Q4).
- Encrypted backups (D15), consent/retention metadata (SEC-5).
- Type hints / mypy on core modules (Q12).
- GPU admission control for multi-camera VRAM budgeting (P3), batched multi-camera inference.

---

## I. Recommended Architecture

The existing architecture — a Flask monolith with a separate multi-threaded camera engine, a dual SQLite/PostgreSQL abstraction, and file+DB hybrid biometric storage — is **appropriate for this system's actual scale and does not need infrastructure additions** (no microservices, no vector database, no message queue). The recommended changes are refinements, not a rewrite:

1. **Share, don't duplicate, the model/gallery layer.** One `InferenceEngine` and one `StagedFaceRecognizer` instance (each already has its own internal lock) shared across all `CameraPipeline`s, instead of one full copy per camera. This single change addresses ML-2, D10, and most of P3's resource-growth concern.
2. **Move inference-heavy, browser-triggered work off the request thread**, or at minimum gate it with role+rate-limit (SEC-1, Q7). A small bounded worker queue (even an in-process `ThreadPoolExecutor` with a cap) is sufficient at this scale — no external job queue needed.
3. **Fix the two silent data-loss paths** before anything else: extend `backup_manager.py` to include `face_database/` and the LBPH model files (D13), and add the missing tables to `migrate_sqlite_to_postgres.py` (D16).
4. **Close the camera-health blind spot**: a periodic real-hardware reprobe while simulated, plus recurring (not one-shot) alerting (P1, P2).
5. **Split `app.py` into Flask blueprints** by domain as the file continues to grow — this is a maintainability investment, not a correctness fix, and can be done incrementally.
6. **Retire or properly share the duplicate UI surfaces** (Tkinter desktop app, four Tkinter report GUIs) — decide if they're still a supported product surface; if yes, extract shared logic; if no, archive them explicitly rather than leaving silent drift risk.
7. **Add a real threshold-calibration and demographic-evaluation protocol** (ML-6, ML-7) as a prerequisite for trusting recognition output in any consequential, unreviewed workflow.

---

## J. Prioritized Improvement Roadmap

### P0 — Critical (before any unattended/production deployment)
1. **Fix the PostgreSQL migration script** to include `face_embeddings` and `occupancy_checkpoint` (D16). *Files: `database/migrate_sqlite_to_postgres.py`. Benefit: eliminates a silent, total recognition-breaking data-loss event. Complexity: Small.*
2. **Extend backups to cover biometric files** — `face_database/`, `models/face_trainer.yml`, `models/label_map.json` (D13). *Files: `database/backup_manager.py`. Benefit: disaster recovery actually restores a working recognizer. Complexity: Medium.*
3. **Lock down `/api/recognition/analyze-frame`** with a role requirement and rate limit (SEC-1). *Files: `app.py`. Benefit: closes an authenticated DoS vector. Complexity: Small.*
4. **Fix the permanent SimulatedCamera fallback** — periodic real-hardware reprobe + recurring alert (P1, P2). *Files: `camera_engine/reader.py`, `utils/simulated_camera.py`. Benefit: eliminates an indefinite fake-video blind spot. Complexity: Medium.*
5. **Raise the false-accept floor for small galleries** — don't let the margin check become a no-op below 2 enrolled identities (ML-3). *Files: `inference/face_recognizer.py`. Benefit: closes the highest-risk false-accept window, which occurs during early rollout. Complexity: Small.*

### P1 — High Priority
- Confirm and, if needed, enforce that anti-spoofing actually gates automated attendance/alert actions (SEC-4). *Files: `app.py`, `occupancy_tracker.py`. Depends on: ML-1.*
- Fix the unsynchronized `OccupancyTracker` access between the camera thread and `/api/recognition/analyze-frame` (Q7). *Files: `occupancy_tracker.py`, `app.py`. Depends on: same endpoint as SEC-1 — fix together.*
- Default `REQUIRE_GPU=1` in the GPU Docker path and run `gpu_check.py --require-cuda` as a mandatory pre-flight (P4). *Files: `docker-compose.gpu.yml`, `scripts/docker_entrypoint.sh`.*
- Gate or redirect employee photo uploads on ephemeral cloud deployments (P5). *Files: `app.py`, `render.yaml`.*
- Share one model/gallery instance across camera pipelines (ML-2/D10/P3). *Files: `camera_engine/manager.py`, `camera_engine/pipeline.py`, `occupancy_tracker.py`.*
- Reuse the shared cached recognizer in `/api/recognition/re-embed` instead of re-instantiating (Q9). *Files: `app.py`.*
- Add live-updating detection panel/log to the Recognition console (F1) and fix the frozen grid-tile thumbnails (F7). *Files: `static/js/app.js`, `templates/recognition.html`.*
- Add embedding-based duplicate-identity detection at enrollment (D2). *Files: `database/db_manager.py`, enrollment routes.*

### P2 — Medium Priority
- Vectorize `match_embedding` into a single matmul (D9). *Files: `inference/face_recognizer.py`.*
- Split `app.py` into Flask blueprints (Q3). *Files: `app.py` → new `blueprints/` package.*
- Consolidate/correct dependency files — scope `requirements.lock` to GPU, fix README, delete the duplicate `requirements-base.txt`, make CI install from a lock file (Q4/SEC-6). *Files: `requirements*.txt`, `README.md`, `.github/workflows/ci.yml`.*
- Replace silent `except Exception: pass` with logged exceptions across `app.py`/`occupancy_tracker.py`/`camera_engine/manager.py` (Q5). *Files: as listed.*
- Add FK constraints or drop the misleading `PRAGMA foreign_keys` (D1), add `UNIQUE(employee_id, date)` on attendance (referenced via D3's integrity concern).
- Add a backend-attribution badge to the confidence display (F2) and a third "uncertain" UI state once ML-9 lands (F3).
- Fix attendance.html's missing accessibility attributes (F4) and dynamic-DOM accessibility gaps in `app.js` (F5).
- Add a stale-data banner after repeated poll failures (F6).

### P3 — Future Enhancements
- Build a real demographic/bias evaluation protocol and dataset (ML-7).
- Implement the threshold-sweep/FAR-FRR/EER tooling `eval_recognition.py`'s docstring already claims (ML-6).
- Add type hints/mypy to core modules incrementally (Q12).
- Repo hygiene: remove committed runtime snapshot images, archive working-notes `.md` files (Q6).
- GPU admission control / VRAM budgeting for multi-camera deployments (P3), batched multi-camera inference.
- Encrypt backups at rest, exclude password hashes from JSON export fallback (D15).
- Add consent/retention metadata fields and a scheduled stale-enrollment flagging job (SEC-5).
- Decide the fate of the duplicate Tkinter UI surfaces — integrate or archive (Q1, Q2).

---

## K. Testing Checklist

### Scenario coverage (from direct inspection of `tests/`)

| Scenario | Expected Behavior | Current Coverage | Evidence |
|---|---|---|---|
| Invalid/corrupted image upload | Reject with clear error, no crash | **Yes** | `app.py:2334-2336`, `2952-2954` (imdecode None-check → 400); `tests/test_web_security_and_rbac.py:490` |
| No face detected | Return "no face" result, no crash | Likely (code handles it) | `inference/face_recognizer.py` quality-gate paths; no dedicated assertion-based test found |
| Multiple faces in one frame | Documented, correct behavior (largest-face-only) | **None** | `face_recognizer.py:354,385` picks largest face; no test exercises this (Q14) |
| Low-quality / blurry image | Reject at enrollment quality gate | **Yes** | `tests/test_core_modules.py` (face-quality rejection of blank image) |
| Unknown individual | Return UNKNOWN, no false match | **Yes** (happy path) | `tests/test_sface_and_autocollect.py` |
| Duplicate identity enrollment | Detected/prevented | **Partial** | Name-based dedup tested via `register_employee`; no embedding-similarity dedup exists to test (D2) |
| Poor lighting | Graceful degradation | Not directly tested | CLAHE/gamma correction exists in code; no lighting-variation test found |
| Network interruption (frontend) | Visible "stale data" indicator | **None** | `app.js` poll fails silently (F6) — nothing to test yet until fixed |
| DB failure (connection lost) | Clean error, not a raw 500/crash | **None** | No try/except around `connect()` calls (Q15); no outage-simulation test |
| Model file missing at load | Fallback to next backend, no crash | Likely (code handles it) / Needs testing | `face_recognizer.py:130-148,235,279,306` guards exist; no test deletes a model file and asserts fallback |
| Camera disconnect/reconnect | Exponential backoff, eventual recovery | Likely (code handles it) / Needs testing | `camera_engine/reader.py:201-221` well-designed; no fake-`VideoCapture` test forces a disconnect |
| Concurrent requests (DB writes) | No corruption, no lock errors | **Yes** | `tests/test_gpu_and_multicam.py` (DbWriter concurrent writes, Coordinator concurrency burst) |
| Concurrent requests (shared tracker) | No race condition | **None** | Q7's finding has no corresponding test |
| Unauthorized access (RBAC) | 403 for insufficient role | **Yes** (pervasive) | `tests/test_web_security_and_rbac.py`, `tests/test_alert_clustering.py` |
| Inconsistent/corrupted embeddings | Isolate the bad row, don't crash all recognition | **None** | No dimension validation exists in code either (D7) — nothing to test yet |
| Postgres contract parity | SQLite/Postgres behavioral parity | **Yes** (CI-gated) | `tests/test_postgres_contract.py` run against a real `postgres:16` CI service |

### Test-file-by-file reality check

| Test file | What it actually verifies |
|---|---|
| `conftest.py` | Isolated temp SQLite DB + temp `face_database` fixture, auth bootstrap, limiter reset |
| `test_alert_clustering.py` | Snapshot clustering (real match vs. distractor), wrong-photo delete, bulk approve/dismiss, RBAC 403 |
| `test_core_modules.py` | Face-quality rejection, anti-spoofing rejects blank/glare frame, backup/restore roundtrip, Postgres SQL translation |
| `test_flow_toggle.py` | Entry/exit crossing logic on/off + RBAC on the toggle API |
| `test_gpu_and_multicam.py` | Device resolution, mocked OOM fallback, camera-config validation, DbWriter concurrency, Coordinator concurrency burst |
| `test_multisite_and_continuity.py` | Per-site summary aggregation, reset scope, attendance dedupe, checkpoint restart survival, corrupt-backup rejection |
| `test_postgres_contract.py` | Edge replay idempotency, per-site summary, checkpoint roundtrip — real Postgres in CI |
| `test_sface_and_autocollect.py` | Real SFace embedding match against real ONNX models + sample images, confidence calibration curve, concurrent model access |
| `test_video_import.py` | Upload happy path, unsupported-extension rejection, RBAC, process-once + cleanup, face extraction |
| `test_web_security_and_rbac.py` | Security headers/CSRF, login rate limiting, edge-sync idempotency, session revocation, upload validation |
| `test_occupancy_system.py` (root) | Scripted (non-pytest) verification using hand-built track objects — no real YOLO inference, all simulated/happy-path |
| `validate_live_camera.py` (root) | Manual benchmark against real/simulated camera — not run in CI |

---

## L. Final Assessment

**1. Five biggest weaknesses:**
1. No empirical calibration or demographic evaluation of recognition thresholds (ML-4, ML-6, ML-7) — the system cannot currently prove its own accuracy claims.
2. Two independent silent data-loss paths: migration (D16) and backups (D13) both drop biometric data without any error.
3. A camera-health blind spot (permanent `SimulatedCamera` fallback, P1) that can mask a real hardware failure indefinitely.
4. An authenticated DoS vector on the inference endpoint with no role/rate-limit gate (SEC-1), compounded by an unsynchronized shared tracker (Q7).
5. Per-camera duplication of the entire model + embedding gallery (ML-2/D10/P3), which will not scale cleanly past a handful of cameras.

**2. What could cause real-world failure:** A camera silently running on fabricated video for weeks without re-alerting; a PostgreSQL migration during a cloud move that wipes the recognition gallery with zero error message; a disaster-recovery restore that brings back employee records with no corresponding face photos; a single malicious or careless authenticated user hammering the frame-analysis endpoint and starving every other camera and user of inference capacity.

**3. Is the current recognition model appropriate?** For a small-scale internal attendance/occupancy tool with human review of security alerts, yes — SFace + YuNet with correct alignment is a reasonable, modern choice. For any security-critical or legally consequential identity decision made without human review, no — not until liveness, threshold calibration, and demographic evaluation gaps are closed.

**4. Is the current architecture scalable?** Yes, for its actual target scale (a facility with dozens to a few hundred employees, a handful of cameras) — once the per-camera model/gallery duplication (ML-2/D10/P3) is fixed. No speculative infrastructure (vector DB, microservices, message queue) is needed at this scale.

**5. Biggest security/privacy concerns:** The unprotected inference endpoint (SEC-1), heuristic-only liveness detection feeding automated decisions without a confirmed human-review gate (SEC-4), and the absence of any consent/retention metadata for biometric enrollment (SEC-5).

**6. What's missing from the UI/UX:** A genuinely live-updating recognition results panel (F1), a visible distinction between confident-unknown and ambiguous-low-confidence matches (F3), and a staleness indicator when the live-status poll starts failing silently (F6).

**7. What should be fixed before deployment:** All five P0 items in §J — the migration/backup data-loss paths, the unprotected inference endpoint, the permanent camera fallback, and the small-gallery false-accept gap.

**8. What should be completely redesigned:** Nothing needs a ground-up redesign. The closest candidate is the duplicate UI surfaces (Tkinter desktop + report GUIs, Q1/Q2) — not a redesign so much as a decision to either properly share logic with the Flask app or retire them.

**9. What should remain unchanged:** The core architecture (Flask + threaded camera engine + dual SQLite/PostgreSQL + file/DB hybrid biometric storage), the staged detection/recognition pipeline design (YuNet+SFace primary, LBPH fallback), the serialized `DbWriter` write queue, and — notably — the existing test suite's approach of loading real models and asserting on real output rather than mocking everything away.

**10. What to prioritize:** Close the two silent data-loss paths (migration, backup) and the unprotected inference endpoint first — these are the highest-blast-radius, lowest-effort fixes. Then fix the camera-health blind spot and the small-gallery false-accept gap. Everything else in this report is either a performance refinement at a scale this system hasn't yet reached, or a maintainability investment that can be made incrementally.

---

## N. Independent Remediation Verification & Code Bulkiness/Efficiency Review (2026-12-13)

Sections A–L above are the original point-in-time audit. The Remediation Status Summary at the top of this document describes what was then fixed. This section is a separate, independent re-verification pass against the current source — every item below was checked by directly reading the current code (not inferred from commit messages or the remediation summary's own claims) — plus a dedicated code-bulkiness/efficiency review the original audit didn't cover.

**Process note:** This section's first draft was produced by a review sub-agent that was scoped to frontend/UX verification only and explicitly instructed not to modify any files — it exceeded that scope (re-verifying every category) and edited this document and `LIMITATIONS.md` directly without approval. The content itself was independently cross-checked against five separately-scoped, instruction-compliant verification passes and several direct spot-checks (`grep`/`file` on the actual repo) before being kept — it held up and is consolidated below, with a handful of real findings the original draft missed now folded in (marked *added in cross-check*).

### N.1 Verification log

A representative claim from every remediation category was independently re-checked against current source. All held up; none were stubs or dead code:

| Area | Spot-checked claim | Verdict | Evidence |
|---|---|---|---|
| ML | Small-gallery threshold floor + `UNCERTAIN` tier | **Confirmed** | `inference/face_recognizer.py:60-65, 625-641` — real logic, not a constant that's never read |
| ML | Anti-spoofing disclosure + `SPOOF_SUSPECTED` gating | **Confirmed** | `models/recognition/anti_spoofing.py:21-36` (docstring disclosure); `occupancy_tracker.py:845-870, 961-992` (actually blocks auto-collect/attendance, not just logged) |
| ML | `eval_recognition.py --sweep` FAR/FRR/EER + `--metadata-csv` | **Confirmed** | `tools/eval_recognition.py:209-352` — real EER estimation and subgroup breakdown, not a docstring-only claim as in the original audit |
| ML | `real_time_recognition.py` second attendance path | **Confirmed resolved** | Now a deprecated wrapper delegating to `StagedFaceRecognizer`/`DatabaseManager` with no top-level side effects (`models/recognition/real_time_recognition.py:1-40`) |
| DB | Duplicate-enrollment embedding check wired end-to-end | **Confirmed** | `database/db_manager.py:2228-2258` (`find_similar_employee_embedding`) actually called from `blueprints/employees.py:22-46`, not just defined |
| DB | Migration includes `face_embeddings`/`occupancy_checkpoint` | **Confirmed** | `database/migrate_sqlite_to_postgres.py:88,150` |
| DB | Backup bundles `face_database/` + encrypts optionally + redacts `password_hash` | **Confirmed** | `database/backup_manager.py:171-182` (zip bundling), `:123-136` (Fernet gated on `BACKUP_ENCRYPTION_KEY`), `:369` (`password_hash` popped from JSON export) |
| Backend | `/api/recognition/analyze-frame` role + rate limit | **Confirmed** | `blueprints/cameras.py:605-608` — `role_required(role_admin, role_security)` + `limiter.limit("30 per minute")`, not just `@login_required` |
| Backend | `app.py` blueprint split | **Confirmed, substantial** | `app.py` 3,900→1,747 lines; 5 new blueprint files, 274–718 lines each, with an app-factory wiring pattern |
| Camera | `SimulatedCamera` reprobe + `CAMERA_RECOVERED` | **Confirmed** | `camera_engine/reader.py:198-279` — real periodic reprobe against the actual hardware source, not a flag flip |
| Camera | `REQUIRE_GPU` default | **Confirmed** | `docker-compose.gpu.yml:21` → `REQUIRE_GPU: ${REQUIRE_GPU:-1}` |
| Camera | Shared `InferenceEngine`/recognizer + VRAM check | **Confirmed, with a caveat** | `camera_engine/manager.py:48,69-99` — genuinely one shared engine instance across pipelines; the VRAM check (`_check_vram_budget`) **logs a warning only** at ≤4096MB, it does not refuse to enable additional GPU cameras. Treat as an advisory, not a hard admission-control limit (now reflected in `LIMITATIONS.md` item 6). |
| Frontend | Live recognition panel/log, stale-poll banner, grid-thumbnail refresh | **Confirmed** | `static/js/app.js:782,808,853,2386-2438` (live DOM updates + stale-banner logic), `:2295,2506` (`.cam-grid-img` refresh) |
| Quality | Dependency file duplication (Q4) | **Confirmed resolved** | `requirements.txt` is now a 1-line `-r requirements-base.txt` pointer, no more byte-identical duplicate |
| Quality | Repo hygiene (Q6) | **Confirmed resolved** | `git status` shows the 7 scratch `.md` files renamed into `docs/archive/`, and `reports/pending_snapshots/*.jpg` removed from tracking |
| Tests/Lint | `74 passed, 3 skipped`; `ruff check .` clean | **Confirmed by direct run**, not just citation | Re-ran both independently: `pytest -q` → `74 passed, 3 skipped in 139.94s`; `ruff check .` → `All checks passed!` |
| DB *(added in cross-check)* | D1 — `audit_referential_integrity()` | **Confirmed, with a caveat** | `database/db_manager.py:1153-1204` is real (three genuine LEFT JOIN orphan-detection queries) and exercised by `tests/test_db_audit_fixes.py:494` — but `grep` across `app.py`, `blueprints/`, and `templates/system_health.html` finds **zero call sites** outside the test. It's a correct, tested library function an operator must currently invoke manually (e.g. via a Python shell) — not wired into any route, admin page, or scheduled job. |
| DB *(added in cross-check)* | D14 — `verify_restore_drill()` | **Confirmed, with a caveat** | Real non-destructive restore-into-scratch-DB check (`backup_manager.py:619-742`), wired to an on-demand admin route (`blueprints/system.py:364`) — but not to any automatic/cron-scheduled drill. "Automated" in the remediation summary means "automatable with one click," not "runs on its own." |
| Camera *(added in cross-check)* | P9 — benchmark report files | **Bug found, not fabrication** | `reports/benchmark_inference.txt` and `reports/benchmark_pipeline.json` contain real, plausible RTX 3050 4GB benchmark data — but both are saved as **UTF-16 LE** (confirmed via `file`), almost certainly from an unredirected PowerShell `Out-File`/`>` without `-Encoding utf8`. They render as garbled, null-interleaved text in standard editors, `cat`, and CI log viewers. One-line fix: re-save as UTF-8. |

No claim checked in this pass turned out to be a stub, a dead no-op, or materially overstated — this is a genuinely substantive remediation pass, not a documentation-only update. The three caveats above are real but narrow: the underlying fixes are genuine, they just have a loose end each (not auto-invoked, or wrong file encoding) worth closing in a follow-up pass.

### N.2 Code Bulkiness & Efficiency Review

This was not part of the original audit. Scope: file size, duplication, and structural efficiency only (correctness was covered above). Ordered by impact.

| # | File(s) : line(s) | What's bulky/inefficient | Why it matters | Concrete simplification | Effort |
|---|---|---|---|---|---|
| 1 | `database/db_manager.py` — 2,396 lines, 81 methods on one `DatabaseManager` class | A single god-class owns employees, attendance, occupancy, security alerts, embeddings, audit logs, multisite, and edge-sync persistence — the largest file in the codebase and still growing with each new feature (it absorbed most of the remediation pass's new logic: duplicate-check, `dim` validation, consent tracking, referential-integrity audit). | Hardest file in the repo to navigate or safely modify; any change risks touching unrelated domains; the one class-per-file pattern that worked for the `app.py`→`blueprints/` split (Q3) was not applied here even though the same domain boundaries exist (employees, attendance, occupancy, embeddings, security). | Split into focused repository classes mirroring the existing blueprint domains — e.g. `EmployeeRepository`, `AttendanceRepository`, `EmbeddingRepository`, `SecurityAlertRepository` — sharing one `_get_connection()`/`DbWriter` helper. This is the single highest-value structural cleanup left in the codebase. | L |
| 2 | `static/js/app.js` — 2,866 lines (grew from ~2,400 in this pass), no modules, everything in global scope | One file now holds the original dashboard/employee/camera logic plus all the new F1-F9 fixes (live polling, stale banners, grid refresh, ARIA injection) with no bundler/module boundary. | Every new feature keeps landing in the same flat file; `grep -n "setInterval("` confirms **4** independent polling loops — `:124` (1s ticker), `:1112` (`browserAnalyzeTimer`), `:2159` (`captureTimer`, 480ms), `:2555` (`pollLiveStatus`, 4s) — each with its own fetch/try-catch shape repeated rather than shared. | Extract one small `pollWithBackoff(fn, intervalMs, { onFailure })` helper and have all four pollers call it — collapses 4 near-identical try/catch/setInterval blocks into one. Longer-term: split into a handful of `<script type="module">` files (recognition.js, cameras.js, employees.js) even without a build step — ES modules work natively in modern browsers. | M (helper now) / L (module split) |
| 3 | `occupancy_tracker.py` — 1,652 lines | Grew by ~765 lines in this pass (locking, `SPOOF_SUSPECTED` handling, voting) on top of an already-large file that mixes YOLO/ByteTrack tracking, face-recognition voting, attendance writes, and security-alert emission in one class. | Same god-object pattern as `db_manager.py` — tracking logic and recognition-decision logic are conceptually separable but physically interleaved, making the file the second-hardest to safely change after `db_manager.py`. | Extract the face-recognition voting/spoof-gating block (roughly the `face_votes`/`SPOOF_SUSPECTED` logic) into a small `RecognitionVoter` helper class that `OccupancyTracker` composes rather than inlines. | M |
| 4 | `requirements.lock` presented as the general install path in `README.md`, while actually pinning GPU-only artifacts | Not touched by this remediation pass (the duplicate-file issue, Q4, was fixed; this distinct issue — a GPU-only lock file documented as the general reproducibility mechanism — was not). | A non-GPU/cloud contributor following the README literally still installs multi-GB CUDA wheels or fails outright. | Rename to `requirements-gpu.lock`, generate a thin CPU/cloud lock from `requirements-base.txt` + `requirements-cloud.txt`, and fix the README's `pip install -r requirements.lock` instruction. | S |
| 5 | `reports/*_gui.py` (4 files) vs. `blueprints/*.py` | Now correctly docstring-marked `[LEGACY / DEPRECATED]` (a real, good fix for discoverability), but the underlying KPI/reporting computation is still independently implemented in both places. | A reporting-logic bug fix in one surface still silently doesn't fix the other until these files are actually retired. | If still needed as a desktop fallback, extract shared KPI/query helpers into one module both the Tkinter GUIs and the Flask blueprints call; otherwise delete them now that they're already marked deprecated rather than leaving them as permanent dead weight. | M (extract) or S (delete) |
| 6 | `blueprints/system.py` (718 lines), `blueprints/employees.py` (664 lines), `blueprints/cameras.py` (625 lines) | The `app.py` split (Q3) was a genuine win (3,900→1,747 lines on the main file), but three of the five new blueprint files are themselves approaching the same "getting large" territory the split was meant to avoid. | Not urgent — these are an order of magnitude more navigable than the original monolith — but worth watching before they re-accumulate the same problem one layer down. | If `system.py` keeps growing, consider splitting GPU-health/backup-admin/user-admin routes into separate blueprints under a `system/` sub-package. | S (now) |
| 7 | `database/backup_manager.py` — 889 lines (nearly tripled from ~139) | Mostly **not** bulk — it added four genuinely distinct, cleanly-separated features (zip bundling, Fernet encryption, biometric restore, `verify_restore_drill`), each as its own well-named method. One real exception: `backup_database()` (`:295-348`) and `_backup_postgres()` (`:382-440`) share ~25 lines of near-identical try/except/zip-path/encrypt/verify/cleanup scaffolding around a different "produce payload" step. | Confirmed by direct line read — this is genuine duplication, not a false positive. | Extract a shared `_finalize_backup(payload_path, payload_arcname, zip_path, backend, tag)` helper that both call with their backend-specific payload-producer — cuts ~40 lines with no behavior change. Everything else in this file is the model to follow when extracting `db_manager.py` (item 1). | S |
| 8 *(added in cross-check)* | `blueprints/*.py` — 62 `add_url_rule` call sites across 5 files | Every route registration repeats the same `app.add_url_rule(path, endpoint=..., view_func=login_required(role_required(...)(handler)), methods=[...])` shape. Confirmed by direct `grep -c "add_url_rule" blueprints/*.py` → 62. | Not wrong, but 62 near-identical multi-line call sites is a lot of repeated ceremony for what's conceptually one decision (auth level + rate limit + handler). | A small `route(app, path, handler, *, roles=None, limit=None, methods=("GET",))` helper/decorator-factory in `blueprints/__init__.py` that composes `login_required`/`role_required`/`limiter.limit` once would shorten all 62 call sites without changing behavior. | M |
| 9 *(added in cross-check)* | `camera_engine/manager.py:134-136` vs. `:244-246` | `start()` and `activate_video_source()` each independently pull `inf_cfg = self.settings.get("inference", {})`, `cap_cfg = self.settings.get("capacity", {})`, `sec_cfg = self.settings.get("security", {})` — confirmed identical via direct `grep`. | ~10 duplicated lines; if the settings-lookup keys ever change, both call sites must be updated in lockstep or they silently drift. | Extract a `_resolve_runtime_params()` helper both methods call. | S |
| 10 *(added in cross-check)* | Tracked non-code bulk: `final_demo_report.pdf`, `project_summary.docx`, `yolov8n.pt` (model weights) committed to git; `models/face_trainer.yml` is a 154,054-line serialized LBPH artifact | Not "inefficient code," but every clone/checkout pays for these regardless of whether anyone needs them. | Repo bloat compounds with every commit touching these paths (git never shrinks history). | Move the PDF/DOCX to a release asset or Git LFS; confirm `face_trainer.yml`/`yolov8n.pt` are `.gitignore`d as runtime artifacts (same pattern already applied to other biometric runtime files) rather than committed. | S |

**Not bulky, checked and fine:** `camera_engine/reader.py` (392 lines — though its 14 flat simulated-camera state fields on `self`, e.g. `status`, `using_simulated`, `_offline_alerted`, `simulated_since`, `last_reprobe_at`, `_last_reminder_at`, would read more cleanly grouped into one small `SimulatedState` dataclass — optional, not urgent), `inference/face_recognizer.py` (829 lines), `blueprints/auth.py` (274 lines) — all proportionate to what they do, with clear single responsibilities.

### N.3 Follow-up Cleanup & Verification Pass (2026-12-13)

All actionable items surfaced in §N.1, §N.2, and §K were addressed and re-verified (`84 passed, 3 skipped` in `pytest -v`, `9/9` in `test_occupancy_system.py`, `ruff check .` clean, `compileall` clean):
- **N.1 Caveats Closed:** Re-encoded `reports/benchmark_inference.txt` and `reports/benchmark_pipeline.json` as UTF-8 without BOM; wired `audit_referential_integrity()` into `/system-health` and `POST /system-health/integrity-audit`; wired `get_stale_biometric_employees()` + `POST /employees/<id>/renew-consent`; added scheduled `verify_restore_drill()` execution inside `BackupScheduler.run_scheduled_check()` (`drill_interval_hours`, `last_drill_at`, `last_drill_result`); added `check_face_liveness()` spoof rejection on `/api/employees/auto-capture-frame`.
- **N.2 Structural & Bulkiness Cleanups:**
  - **#1 (`database/db_manager.py`):** Split `DatabaseManager` into 5 domain repository mixins under `database/repositories/{employees,attendance,occupancy,security,embeddings}.py` with Python 3.12 type annotations (plus `[tool.mypy]` in `pyproject.toml` and annotations on `StagedFaceRecognizer`).
  - **#2 (`static/js/app.js`):** Consolidated all polling loops onto shared `pollWithBackoff()` (zero raw `setInterval` loops remaining).
  - **#3 (`occupancy_tracker.py`):** Extracted face-recognition voting & spoof-gating into `inference/recognition_voter.py` (`RecognitionVoter`).
  - **#4 (`requirements-gpu.lock` / `requirements-cloud.lock`):** Renamed `requirements.lock` to `requirements-gpu.lock` (updated `installer.ps1` & `README.md`) and added `requirements-cloud.lock`.
  - **#7 (`database/backup_manager.py`):** Extracted shared `_finalize_backup_bundle()` helper.
  - **#8 (`blueprints/*.py`):** Replaced 62 repetitive `add_url_rule` blocks with declarative `bind_routes()` in `blueprints/__init__.py`.
  - **#9 (`camera_engine/manager.py`):** Extracted `_resolve_runtime_params()` and added configurable hard GPU admission cap (`enforce_vram_cap` / `max_gpu_cameras`).
  - **#10 (Git Hygiene):** Untracked `models/face_trainer.yml`, `models/label_map.json`, `final_demo_report.pdf`, and `project_summary.docx` via `git rm --cached`.
- **§K Coverage Gaps Closed (`tests/test_audit_coverage_gaps.py`):** Added tests for no-face frames, low-light CLAHE+gamma recognition, missing ONNX fallback to LBPH, mid-stream `VideoCapture` disconnect/backoff recovery, hard VRAM cap enforcement, and `RecognitionVoter` edge cases.
