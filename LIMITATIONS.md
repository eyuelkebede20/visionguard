# VisionGuard AI — Known Limitations

This document tracks the limitations identified in the 2026-12-13 technical audit (`AUDIT_REPORT.md`) and their current status after the 2026-12-13 remediation passes.

---

## Resolved in 2026-12-13 Remediation Passes

All code-level, security, reliability, structural, UI, and test-coverage items from `AUDIT_REPORT.md` have been resolved and verified (`84 passed, 3 skipped` in `pytest`, `9/9` in `test_occupancy_system.py`, `ruff check .` clean, `compileall` clean):

- **Small-gallery & ambiguous matching (ML-3, ML-9, ML-5):** `StagedFaceRecognizer` enforces a raised similarity floor (`small_gallery_similarity_threshold`, default `0.50`) below 2 enrolled identities, distinguishes `"UNCERTAIN"` from `"UNKNOWN"`, and exposes the active recognition backend (`sface` / `lbph` / `arcface_onnx`).
- **Threshold sweep & subgroup evaluation tooling (ML-6):** `tools/eval_recognition.py` implements `--sweep` (precision, recall, F1, FAR, FRR, EER) and `--metadata-csv` subgroup breakdown.
- **Anti-spoofing gating & disclosure (SEC-4, ML-1 disclosure):** `check_face_liveness()` is explicitly documented as an advisory heuristic and gates automated attendance marking, photo auto-collection (`SPOOF_SUSPECTED`), and `/api/employees/auto-capture-frame`.
- **Backups, scheduled restore drills & PostgreSQL migration (D13, D14, D15, D16, D3, D17):** Backups bundle `face_database/` and LBPH model artifacts in `.zip` archives via shared `_finalize_backup_bundle()`, redact `password_hash` from PG JSON exports, support optional `BACKUP_ENCRYPTION_KEY` Fernet encryption, and run automated periodic `verify_restore_drill()` checks inside `BackupScheduler` (`last_drill_at`, `last_drill_result` exposed in System Health). `migrate_sqlite_to_postgres.py` migrates `face_embeddings`, `occupancy_checkpoint`, `site_id`, and `is_active`/`deleted_at`/`consent_recorded_at`/`retention_days`, verifying target row counts.
- **Duplicate enrollment, embedding integrity, consent & referential integrity UI (D1, D2, D7, D19, SEC-5):** Enrollment checks candidate embeddings against `find_similar_employee_embedding()`, embeddings store and validate `dim`, purge/delete run synchronous retraining, `employees` tracks `consent_recorded_at` and `retention_days`, and `/system-health` surfaces `audit_referential_integrity()` (`POST /system-health/integrity-audit`) and `get_stale_biometric_employees()` with one-click `POST /employees/<id>/renew-consent`.
- **Camera recovery, shared models & optional VRAM admission cap (P1, P2, P3, ML-2, D10):** `CameraReader` periodically reprobes real hardware while `SIMULATED` and recovers automatically (`CAMERA_RECOVERED`) while emitting `CAMERA_OFFLINE_REMINDER` alerts; `MultiCameraManager` shares one `InferenceEngine` + `StagedFaceRecognizer` across pipelines (via `_resolve_runtime_params()`) and supports optional hard GPU camera admission control (`inference.enforce_vram_cap` / `inference.max_gpu_cameras`).
- **Benchmarks & GPU Docker pre-flight (P4, P9):** `REQUIRE_GPU=1` is defaulted in `docker-compose.gpu.yml` / `.env.gpu.example` with `tools/gpu_check.py --require-cuda` in `docker_entrypoint.sh`; real GPU warmup (`runtime/compute.json`) and UTF-8 benchmark outputs (`reports/benchmark_inference.txt`, `reports/benchmark_pipeline.json`) are recorded on RTX 3050 4GB hardware.
- **Security & Cloud persistence (SEC-1, SEC-2, SEC-3, SEC-7, P5, Q7, Q15):** `/api/recognition/analyze-frame` requires Admin/Security Officer + rate limiting + bounded isolated execution; `ProxyFix` is gated behind `TRUSTED_PROXY_COUNT`; `config/.flask_secret` uses `0o600`; `_audit()` logs write failures; cloud photo uploads require `PERSISTENT_STORAGE_DIR`; `DatabaseConnectionError` returns HTTP `503`.
- **UI/UX, Accessibility & Polling Consolidation (F1–F9, §N.2 #2):** Live recognition panel/log updates, backend attribution badges, `UNCERTAIN` tier, `attendance.html` & JS ARIA labels, stale-poll and simulated-camera banners, periodic `.cam-grid-img` refresh, Bootstrap client-side validation, shared `_camera_viewport.html`, and consolidated `pollWithBackoff()` helper in `static/js/app.js` (zero raw `setInterval` loops remaining).
- **Modularization, Typing, Lockfiles & Repo Hygiene (Q1, Q3, Q4, Q6, Q12, §N.2):**
  - `app.py` routes extracted into `blueprints/{auth,employees,cameras,alerts,system}.py` using `bind_routes()` in `blueprints/__init__.py`.
  - `DatabaseManager` split into 5 domain repository mixins under `database/repositories/`; `OccupancyTracker` recognition/voting/spoof-gating extracted into `inference/recognition_voter.py` (`RecognitionVoter`).
  - Added `[tool.mypy]` in `pyproject.toml` and Python 3.12 type hints on `DatabaseManager` and `StagedFaceRecognizer` public APIs.
  - Renamed `requirements.lock` -> `requirements-gpu.lock` (CUDA 12.8), added `requirements-cloud.lock`, and kept `requirements.txt` as `-r requirements-base.txt`.
  - Archived scratch `.md` files to `docs/archive/` and untracked runtime artifacts (`reports/pending_snapshots/`, `models/face_trainer.yml`, `models/label_map.json`, `final_demo_report.pdf`, `project_summary.docx`).
- **Expanded §K Test Coverage (`tests/test_audit_coverage_gaps.py`):** Added tests for no-face frames, low-light CLAHE+gamma recognition, missing ONNX fallback to LBPH, mid-stream `VideoCapture` disconnect/backoff recovery, hard VRAM cap enforcement, and `BackupScheduler` automatic restore drills.

---

## Remaining Operational, Hardware & Evaluation Limitations

These items cannot be resolved purely in application code and remain operator/deployment responsibilities:

1. **Heuristic Liveness vs. Certified PAD (ML-1):** `models/recognition/anti_spoofing.py` uses texture/FFT/glare/motion heuristics rather than a certified hardware Presentation Attack Detection (PAD) / depth / IR sensor. A high-quality matte photo or careful screen replay may still defeat heuristics; keep human review on security-critical workflows.
2. **Site-Specific Threshold Calibration & Demographic/Bias Evaluation (ML-4, ML-7):** Default thresholds (`similarity_threshold=0.38`, `margin_threshold=0.05`) are not universally calibrated for all lighting/camera populations, and no demographically labeled human dataset is shipped in this repository. Operators should collect representative site data and run `tools/eval_recognition.py --sweep --metadata-csv ...` before unattended deployment.
3. **Deployment Secrets, Encryption & Persistent Disks (D15, P5, SEC-3):** Operators must explicitly configure `FLASK_SECRET_KEY`, `BACKUP_ENCRYPTION_KEY` (if encrypted backups at rest are required), `TRUSTED_PROXY_COUNT` (when behind Nginx/TLS proxy), and a Render persistent disk (`PERSISTENT_STORAGE_DIR`) for cloud-hosted biometric uploads.
4. **Referential Integrity Across Historical/Edge Records (D1):** Strict SQL `FOREIGN KEY` constraints remain omitted on historical `attendance`/`occupancy_events` tables to preserve audit trails and out-of-order edge sync; periodic checks are now surfaced via `DatabaseManager.audit_referential_integrity()` and `/system-health`.
5. **No GPU Runner in Hosted GitHub CI (Q11):** Hosted `ubuntu-latest` CI runners lack NVIDIA GPUs; real CUDA execution is verified locally (`tools/gpu_check.py`, `reports/benchmark_pipeline.json`) rather than on hosted CI runners.
6. **Legacy Tkinter Desktop GUIs (`main.py`, `reports/*_gui.py`) (Q2):** Explicitly marked `[LEGACY / DEPRECATED]` and querying `DatabaseManager` KPI methods directly; kept for backwards compatibility with `main.py` rather than deleted.
