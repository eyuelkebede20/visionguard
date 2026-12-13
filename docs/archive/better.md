# VisionGuard AI — Improvement Review (v3)

**Date:** 2026-12-10
**Scope:** Full repository read-through (app, edge sync, camera engine, database layer, inference, templates/JS, deployment assets), `pytest` run, and `ruff` check.
**Status:** `27 passed`. `ruff` reports 2 import-order errors in `database/` and **29 errors repo-wide** (20 auto-fixable). No code was changed; this file is a review only.
**Pin:** reviewed at `af91bda`; implementation work below was applied on top of it in the current working tree. Line numbers below are from the reviewed tree and will drift; **the symbol name is the source of truth.**

> **Prior review:** `gap.md` (2026-12-09) items are treated as addressed (Postgres split-brain, edge idempotency test, CSRF, login rate limit, security headers, dotenv, settings wiring, unknown-employee guard, `lap`, `$PSScriptRoot`, auto-capture). Section 9 lists quick regression checks.

## Revision notes (v2 → v3)

v3 reconciles the review with a code-level check of the repository. Changes:

- **P0-1 downgraded in impact.** `edge_sync.py` ignores `skipped` and advances its cursor after any successful push, so today this is a reporting/metrics bug, not data loss. The contract fix is still needed (see P0-1).
- **P0-3 fix replaced.** "Derive occupancy as entries − exits" is the same invariant the code already violates after restart, and it overcounts when a person already inside is re-detected as a new entry. The fix is now a persisted checkpoint plus idempotent re-entry. There are also **two** independent seeds to fix.
- **P0-2 expanded** to the full write/read surface (fresh DDL, migration, every `update_daily_summary` caller, attendance payload and schema, global reset scope, aggregate shape).
- **P0-4 and P2-1 grounded** in the real lifecycle APIs (`shutdown()`/`start()`, `BackupManager.restore_database`) and the real `DbWriter` contract (method names, drop-on-full policy, a remaining synchronous write in `reconcile_occupancy`).
- **P1-2 corrected:** the route already has API-key verification and CSRF exemption; the edge client sends field `snapshot`; and alert previews resolve by basename, so renaming files breaks them.
- **P1-3 corrected:** `scripts/seed_demo.py` already exists and depends on `face_database/Emp001`.
- **P2-3 corrected:** `requirements.lock` is a local GPU lock and cannot be used in CI as is.
- **Removed V-2..V-4:** `ProxyFix`, cookie flags and constant-time key comparison are already implemented. V-1 (timezone) stays open.
- Resequenced (Section "Suggested sequencing").

## Executive summary

The app is functionally in decent shape: tests pass, CSRF/RBAC/rate-limited login/ProxyFix are in place, and the edge→cloud split is well structured. Remaining risk clusters in five areas:

1. **Multi-site data model.** Daily summaries and attendance are keyed without a site, so sites overwrite each other.
2. **Restart/state continuity.** Two independent seeds can drift from reality after a restart.
3. **Operational safety.** Restores race live writers; a synchronous write remains in the inference hot path; snapshot uploads can overwrite files.
4. **Session lifecycle.** Sessions are never revalidated after user changes.
5. **Privacy.** Biometric data and a trained face model are committed to git, and face auto-collection is on by default.

## Severity, effort, confidence

| Label      | Meaning                                                                                      |
| ---------- | -------------------------------------------------------------------------------------------- |
| **P0**     | Wrong data or unsafe destructive behavior in normal operation                                |
| **P1**     | Security/privacy exposure                                                                    |
| **P2**     | Performance, reliability, hygiene                                                            |
| **P3**     | Cleanup, docs, DX                                                                            |
| Effort     | **S** under half a day · **M** 1–2 days · **L** over 2 days                                  |
| Confidence | **High** = mechanism visible in code · **Medium** = needs a repro · **Verify** = unconfirmed |

## Findings index

| ID      | Title                                                    | Sev                     | Effort           | Confidence |
| ------- | -------------------------------------------------------- | ----------------------- | ---------------- | ---------- |
| P0-1    | Postgres edge inserts reported as "skipped"              | P0 ID, reporting impact | S                | High       |
| P0-2    | Multi-site summaries and attendance overwrite each other | P0                      | L                | High       |
| P0-3    | Coordinator/tracker restart drifts occupancy             | P0                      | M                | Medium     |
| P0-4    | Backup restore races live writers                        | P0                      | M                | High       |
| P1-1    | Sessions never revalidated after user changes            | P1                      | M                | High       |
| P1-2    | Snapshot upload can overwrite, no content validation     | P1                      | S                | High       |
| P1-3    | Biometric data and demo artifacts committed to git       | P1                      | S (M with purge) | High       |
| P2-1    | Blocking DB writes in the inference hot path             | P2                      | S                | High       |
| P2-2    | Face auto-collection on by default                       | P2                      | S                | High       |
| P2-3    | Dependency and CI hygiene                                | P2                      | S                | High       |
| P3-1..4 | Tracked artifacts, docs drift, test gaps, code smells    | P3                      | S each           | High       |

Implementation sketches for each item live in `implementation.md`.

## Resolved (working tree, uncommitted)

| Item | Resolution |
| ---- | ---------- |
| P0-1 | `_translate_sql_for_postgres` now appends `RETURNING id` for the existing ID-table whitelist even with `ON CONFLICT`; replay returns `None`. String-level regression tests in `tests/test_core_modules.py`; real-Postgres test in `tests/test_postgres_contract.py`. |
| P0-2 | Fresh DDL uses `PRIMARY KEY (date, site_id)`; idempotent SQLite rebuild + Postgres PK migration; `update_daily_summary`/`get_daily_summary`/`reset_today_counts` are site-aware; global aggregate preserves the legacy dict shape and excludes stale occupancy rows; edge dates validated; attendance carries `site_id` and read dedupes. Tests: `tests/test_multisite_and_continuity.py`, `tests/test_postgres_contract.py`. |
| P0-3 | `occupancy_checkpoint` persists the inside identity set, seeded count and unknown count; both `OccupancyCoordinator` and `OccupancyTracker` reload it; re-entry is idempotent; unknown count is reconciled once against live tracks. Tests: `tests/test_multisite_and_continuity.py`. |
| P0-4 | `BackupManager.restore_database` restores into a temp file, verifies it, then `os.replace`s with Windows retries and clears `-wal`/`-shm`; the web route drains in-flight requests, stops the backup scheduler and camera writer, then restarts them. Corrupt-backup test added. |
| P1-1 | `session_version` migration + per-request revalidation; deactivate/delete/demote/reset revoke sessions; self-role change keeps the actor signed in. |
| P1-2 | Snapshot route keeps API-key + CSRF exemption, caps bytes and decoded pixels, decodes/re-encodes (strips hidden payloads), and rejects overwrite with `409` while allowing idempotent replay. |
| P2-1 | Tracker/coordinator route alerts, events, summaries and checkpoints through `DbWriter`; critical writes use a blocking `enqueue_critical` with `dropped_critical`, and `/health` exposes queue depth/counters. |
| P2-2 | `auto_collect_enabled` defaults to `false` (opt-in) and is documented in `README.md`. |
| P2-3 | `ruff check .` clean; pytest markers registered; `requirements-test.txt` added; CI gains a Postgres service job running the contract tests. |
| P3-2 | Hashing claim corrected (scrypt) and README documents multi-site/auto-collect behaviour. |

**Still open:** P1-3 history purge and untracking the already-indexed biometric/model files require a clean tree, a coordinated force-push, and key rotation; `git rm --cached` changes the staged index and was intentionally left for the owner. P3-4's `employee_lookup.py` main-guard cleanup is done, but the `experiments/` removal, the data-retention job and the settings validator are unchanged.


---

## P0 — Correctness & data integrity

### P0-1. PostgreSQL edge inserts are reported as "skipped"

**Where:** `database/db_manager.py` `_translate_sql_for_postgres` (~`:271-304`, returns a tuple `(sql, wants_id)`), `PostgresCursorWrapper.execute` (~`:320-324`, turns the `RETURNING` row into `lastrowid`); `record_occupancy_event` (~`:950`), `record_security_alert` (~`:1379`); consumer in `app.py` edge sync (~`:2012-2059`).

**Problem.** The translator appends `RETURNING id` only when the statement has no `ON CONFLICT`. The edge path always inserts with `ON CONFLICT(edge_site_id, edge_row_id) DO NOTHING`, so on Postgres `lastrowid` is `None` and every fresh event is counted as `occupancy_events_skipped` / `security_alerts_skipped`.

**Impact.** Rows are written; the sync report is wrong. `edge_sync.py` prints `synced` and advances `last_event_id`/`last_alert_id` after any successful push, so there is no data loss today. It would become data loss if per-row rejection is added while the cursor still advances unconditionally, so fix the contract first.

**Fix.** Keep the existing table whitelist (some tables, e.g. `occupancy_daily_summary` and `employees`, have no `id` column and must not get `RETURNING id`). Only remove the `"ON CONFLICT" not in upper` condition for whitelisted tables. The wrapper already maps the returned row to `lastrowid`; confirm it yields `None` on zero rows. On SQLite, confirm with a test whether `lastrowid` is stale after an ignored insert, and gate on `rowcount == 1` in `record_*` if so. Also confirm a unique index on `(edge_site_id, edge_row_id)` exists on both backends (Postgres treats `NULL`s as distinct).

**Test.** Same contract test on both backends: first call returns an id, replay returns `None`. Postgres runs against a CI service container (P2-3).

**Effort:** S · **Confidence:** High

---

### P0-2. Multi-site summaries and attendance overwrite each other

**Where:** `database/db_manager.py` `occupancy_daily_summary` DDL (~`:492-502`), `update_daily_summary` / `get_daily_summary` (~`:1034-1084`), `reset_today_counts` (~`:1103-1106`), `mark_attendance` (~`:925-948`), `get_attendance_records` (~`:1213-1236`); `app.py` (~`:2032-2072`); `edge_sync.py` `build_sync_payload` (~`:79`, `:97-102`).

**Problem.** The table has a single `date` primary key with `ON CONFLICT(date) DO UPDATE`, so the last site to sync wins and the dashboard shows one site's numbers as global. The edge `date` is not validated, so a blank or bad value falls back to server "today". Attendance has no `site_id`, is deduplicated by `(employee_id, date)`, and the edge payload selects only `employee_id, date, time`, so `camera_id` is lost at three layers.

**Impact.** Wrong global occupancy/entries/exits; lost attendance provenance.

**Recommended design.**

- Add `site_id` to `occupancy_daily_summary` with key `(date, site_id)`; backfill existing rows with a constant such as `'local'`. Store per-site rows only; compute the global view on read.
- Aggregation: sum entries/exits. For occupancy, **sum only rows updated within a freshness window** (a sum of stale values is stale), or derive live occupancy from the latest per-site data. `MAX(peak)` is a **lower bound** on the true global peak and `SUM(peak)` an **upper bound**; label either accordingly.
- The aggregate helper must preserve the dict shape returned by `get_daily_summary` (used by templates and KPIs, ~`app.py:2432`, `db_manager.py:~1616-1620`).
- Validate `date` as ISO `YYYY-MM-DD` and reject payloads without one.
- Attendance: keep the product rule global per `(employee_id, date)`, add `site_id` for provenance, send `camera_id`/`site_id` in the edge payload, and collapse on read (`MIN(time)` handling already exists, ~`:1298-1309`) so multi-site duplicates do not appear in the UI.
- Decide whether `reset_today_counts` on the cloud is a global reset or needs a site scope.

**Migration note.** `_ensure_schema_migrations` (~`:586-628`) only adds columns; it cannot change a primary key. This needs a dedicated, idempotent migration on both backends **and** a change to the fresh-install DDL.

**Test.** Two sites, one date → two rows and a correct aggregate; bad date rejected; replay idempotent; single-site data unchanged by the migration.

**Effort:** L · **Confidence:** High

---

### P0-3. Coordinator/tracker restart drifts occupancy

**Where:** `camera_engine/coordinator.py` `__init__` (~`:26-29`), `handle_exit` (~`:194-215`); `occupancy_tracker.py` `__init__` (~`:264-270`), invariant (~`:374-390`), `reconcile_occupancy` (~`:392-400`).

**Problem.** On startup both `OccupancyCoordinator` and `OccupancyTracker` seed known/unknown counts from the last saved summary, while the per-track identity set (`inside`) starts empty. `handle_exit` falls through to decrementing the seed when the exiting track is not in `inside`.

**Failure scenario (to reproduce first):**

1. 5 inside; process restarts; seed = 5, `inside` empty.
2. Person A, already inside, is re-detected and counted as a new **entry** → 6.
3. A exits; it is not in `inside`, so the seed is decremented → 5, but the seed is now 4.
4. Repeat; counters and reality diverge until the daily reset.

**Why "occupancy = entries − exits" is not the fix.** After a restart the re-detection increments entries, so that formula overcounts in exactly this case; it also breaks on a mid-day start or a partially synced event log, and it conflicts with the existing `current_occupancy == known_inside + unknown_inside` invariant and `reconcile_occupancy`'s clamping.

**Fix.**

1. Persist a per-day checkpoint (known employee ids inside, unknown count, last event id) and reload it at startup in **both** the coordinator and the tracker.
2. Make re-entry idempotent for recognized people: an ENTRY for an employee already in the checkpoint's inside set does not increment.
3. Unknown people cannot be matched across restarts (track ids reset), so keep a count and reconcile it against live tracks after N seconds, logging every correction.
4. Keep the summary seed only as a display fallback.

**Test.** Restart → re-detect an already-inside person → exit, over repeated cycles; assert occupancy stays consistent and corrections are logged.

**Effort:** M · **Confidence:** Medium (confirm the scenario with a failing test first)

---

### P0-4. Backup restore races live writers

**Where:** `app.py` `restore_backup` (~`:2805-2832`), `database/backup_manager.py` `restore_database` (~`:193-240`, already takes a safety backup and runs `PRAGMA integrity_check`), `camera_engine/manager.py` `shutdown()`/`start()` (~`:63-168`), `VideoStreamManager` (~`app.py:607-864`).

**Problem.** Restore runs while cameras, the `DbWriter` thread and Waitress requests keep writing to `system.db`. `DatabaseManager` opens a connection per operation (no pool), so the risk is in-flight operations during the swap rather than stale pooled handles. On Windows, replacing an open file fails.

**Fix.**

1. Reuse `BackupManager.restore_database` for the safety backup and verification; extend it to restore into a temp file and `os.replace` it in, removing stale `-wal`/`-shm`.
2. Enter maintenance mode: return 503 for new requests **and wait for in-flight requests to drain**; a flag alone does not stop an admin write already running.
3. Multi-camera mode: `shutdown()` (stops pipelines and the writer, sets it to `None`) → restore → `start()` (recreates the writer). Do not resume the old writer.
4. `VideoStreamManager` (legacy mode) has no `shutdown`/`start`: add a stop, or reject restore unless multi-camera mode is active.
5. Keep rejecting restore when `DATABASE_URL` is set (point to `pg_restore`). Require a confirmation phrase.

**Test.** Restore with an active enqueuing thread; a corrupt backup leaves the live DB unchanged. Depends on P2-1.

**Effort:** M · **Confidence:** High

---

## P1 — Security & privacy

### P1-1. Sessions are never revalidated after user changes

**Where:** `app.py` `login_required`, `role_required` (~`:299-338`), `init_auth_users` (~`:231-242`), `must_change_password` check (~`:428-437`), account routes (~`:2848-2991`), self-role update (~`:2939-2940`).

**Problem.** `login_required` only checks `"user_id" in session`; `role_required` trusts `session["role"]`. A deactivated or deleted user keeps access until logout; a demotion does not take effect until re-login; a password reset does not invalidate other sessions.

**Fix.** Add `session_version INTEGER NOT NULL DEFAULT 1` to `app_users` (in `init_auth_users`, next to the other `ALTER`s). Store it in the session at login, compare in `before_request`, bump on toggle-active/delete/role-change/reset. Details that matter:

- Select `COALESCE(is_active, 1)`; the column is nullable on older DBs.
- Exempt `health`, `static`, `login`, `setup`; do **not** exempt `serve_snapshot` (session-authenticated). `logout` must still clear an invalid session.
- When a user changes their own role or password, refresh `session["sv"]`/`session["role"]` instead of logging them out.
- Fetch the user once per request and reuse it for the existing `must_change_password` check.
- Call `session.clear()` on login.

**Test.** Deactivate, delete, demote and reset-password a logged-in client; the next request redirects or loses privileges; self-demotion keeps the session.

**Effort:** M · **Confidence:** High

---

### P1-2. Snapshot upload can overwrite and is not content-validated

**Where:** `app.py` `edge_snapshot_upload` (~`:1955-1978`; has `@csrf.exempt` and `_verify_edge_api_key()` at ~`:1959-1961`); `edge_sync.py` upload (~`:144`, field `snapshot`) and `sync_once` (~`:183-205`); preview resolution (~`app.py:936-958`).

**Problem.** `secure_filename` plus an extension check is the only content gate. An authenticated node can POST an existing filename and overwrite a pending snapshot, changing an alert preview retroactively. There is no size cap and no route rate limit (`limiter` defaults are empty, ~`:164-167`).

**Constraint.** `build_sync_payload` sends the **edge-local** `snapshot_path` with each alert, and the cloud resolves previews by basename in `reports/pending_snapshots`. Renaming files server-side therefore breaks previews unless the client uploads first, reads the returned name, and rewrites `snapshot_path` before pushing.

**Fix (minimal, no client change).** Keep the API-key check, CSRF exemption and `snapshot` field. Keep the sanitized basename but refuse overwrite: if the file exists, accept only when the content hash is identical (idempotent retry), otherwise return 409. Validate the bytes with `cv2.imdecode`, cap both compressed size (bounded stream read; `content_length` can be `None`) and decoded pixel count, re-encode via `cv2.imencode(".jpg", ...)` (OpenCV chooses the encoder from the extension), and add a coarse rate limit. A server-assigned name is the stronger design but needs the client reorder above.

**Test.** Same name + different bytes → 409; same name + same bytes → OK; non-image, oversize and huge-dimension payloads rejected; missing API key → 401.

**Effort:** S · **Confidence:** High

---

### P1-3. Biometric data and demo artifacts committed to git

**Where:** tracked files include `face_database/Emp001/*.jpg` (20 images), `models/face_trainer.yml`, `models/label_map.json`, `reports/pending_snapshots/*.jpg`, `final_demo_report.pdf`, `project_summary.docx`, `config/Ultralytics/settings.json` (contains `C:\Users\HP\...` paths).

**Problem.** Face images and a trained model in a repository are a privacy and IP exposure. `.gitignore` covers `captured_photos/` but not these paths.

**Fix.**

1. Untrack and extend `.gitignore`. `config/Ultralytics/` is safe to ignore because `YOLO_CONFIG_DIR` is set at runtime (`app.py:78`, `main.py:37`, `run_web.ps1:27`). Prefer an allowlist over blanket `*.pdf`/`*.docx` ignores.
2. **Modify the existing `scripts/seed_demo.py`.** It seeds sample employees from `face_database/Emp001`, so purging that folder breaks it; switch it to synthetic data or RBAC-only seeding.
3. `inference/face_recognizer.py` loads `models/face_trainer.yml` and `label_map.json`; a fresh clone without them silently disables LBPH. Document the retrain step.
4. **Purge history** (`git filter-repo` on a fresh mirror clone, working tree clean), with a protected-branch and collaborator plan. `git rm --cached` alone leaves the images in every earlier commit.
5. Biometric data cannot be rotated. Assess consent and notification obligations, check forks and caches, and rotate any edge keys or secrets that may have been exposed.

**Effort:** S to untrack; M for purge and coordination · **Confidence:** High

---

## P2 — Performance & reliability

### P2-1. Blocking DB writes in the inference hot path

**Where:** `occupancy_tracker.py` `_evaluate_crossing` (~`:985-1027`), `reconcile_occupancy(persist=True)` (~`:392-400`), `_db_call` (~`:321-323`); `database/db_writer.py`.

**Problem.** The crossing branch calls `record_security_alert`, `record_occupancy_event` and `mark_attendance` directly. In addition, `reconcile_occupancy(persist=True)`, called from the same path, still calls `update_daily_summary` synchronously. On SQLite, lock contention stalls the frame loop; on Postgres each call pays a round trip. The coordinator already enqueues its summary write (~`coordinator.py:83-90`), so the tracker is inconsistent with it.

**Fix.** Route all four writes through `_db_call`. `DbWriter` takes a **method name string** (it calls `getattr(db, name)(*args, **kwargs)`; non-strings receive `db` as the first argument), so pass `"record_security_alert"`, not a bound method. `DbWriter` already has `flush()` and a draining `stop()`. Its overflow policy (queue of 2048, silent drop when full) is unsafe for events and alerts: dropping an event corrupts the summary. Use a blocking put with a timeout for events/alerts, add a `dropped` counter, and expose queue depth.

**Test.** Burst of crossings is written in order; frame-loop latency under a held DB lock stays bounded; a full queue never silently drops an event.

**Effort:** S · **Confidence:** High

---

### P2-2. Face auto-collection is on by default

**Where:** `occupancy_tracker.py` (~`:195-200`, `:671`), `config/settings.yaml` (~`:103-107`).

**Problem.** `auto_collect_enabled` defaults to `True`, saving verified photos for every recognized person and growing disk usage silently. `add_gallery_embedding` also runs on the inference thread.

**Fix.** Policy decision: default to `False`, require explicit opt-in with a UI/README note, add a retention policy, and move embedding work off the inference thread. Handle together with P1-3 as one privacy workstream.

**Effort:** S · **Confidence:** High

---

### P2-3. Dependency and CI hygiene

- **`requirements.lock` cannot be used in CI as is.** It pins `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128` and non-headless `opencv-contrib-python==5.1.0.95` (a local GPU lock). Use `requirements-cloud.txt` plus a small `requirements-test.txt`, or generate a Linux CPU lock.
- `ruff check .` reports **29 errors** (20 auto-fixable; nine `E701` in `test_occupancy_system.py`; imports in `main.py`, `reports/*.py`, `registration/*.py`). Run `ruff check --fix .` and fix or exclude the `E701` file before widening CI lint, which today covers only `app.py wsgi.py edge_sync.py utils/ tests/`.
- Register pytest markers in `pyproject.toml` (it currently has only `testpaths`/`norecursedirs`).
- Add a Postgres service container and a fixture that calls `DatabaseManager(database_url=...)` **without** `db_path` (`db_path` overrides `database_url`, ~`db_manager.py:404-405`).
- `test_occupancy_system.py` runs in CI but lives outside `tests/`; confirm it is maintained.
- Consider `pip-audit` (non-blocking first).

**Effort:** S · **Confidence:** High

---

## P3 — Cleanup, docs & developer experience

### P3-1. Runtime/generated artifacts tracked in the repo

Beyond P1-3: `reports/pending_snapshots/*` (79 tracked binary files total including PDFs/DOCX), `final_demo_report.pdf`, `project_summary.docx`, `config/Ultralytics/settings.json`. Ignore these patterns or use an artifact store.

### P3-2. Docs drift

- `templates/recognition.html:129` labels `confidence_threshold` as "LBPH Threshold: 150.0" while the default backend is `sface`. Make the label follow `recognition.backend`.
- `cloud_architecture.md:37` says PBKDF2-SHA256; Werkzeug 3.x defaults to scrypt. Verify the actual `generate_password_hash` call, then fix the doc or pass `method="pbkdf2:sha256"`.
- README should state the multi-site limitation (until P0-2 ships) and the auto-collect privacy default.

### P3-3. Test coverage gaps

| Missing test                                                    | Finding |
| --------------------------------------------------------------- | ------- |
| Edge `ON CONFLICT` returns id / `None` on replay, both backends | P0-1    |
| Multi-site summary + attendance aggregation, bad date rejected  | P0-2    |
| Coordinator and tracker drift after restart, repeated cycles    | P0-3    |
| `restore_backup` with an active writer; corrupt backup          | P0-4    |
| Session invalidation after deactivate/delete/role change/reset  | P1-1    |
| Snapshot overwrite, non-image, oversize, missing key            | P1-2    |
| Full writer queue never drops events                            | P2-1    |

### P3-4. Misc code smells

- `models/recognition/employee_lookup.py` runs `input()` at import time: move it under `tools/` or guard with `if __name__ == "__main__":`.
- `models/recognition/get_employee.py`, `real_time_recognition.py`, `test_face_detector.py` look like experiments; archive unless needed.
- `config/settings.yaml` has legacy `yolo:` aliases duplicating `inference:`; document precedence.
- `SimulatedCamera` and browser-cam paths: add a README note so operators do not mistake them for real feeds.

---

## Feature gaps worth considering (not bugs)

1. **Per-site occupancy view** once P0-2 lands.
2. **Structured settings validation** (pydantic/dataclass) so bad config fails fast at startup.
3. **Retention/cleanup job** for pending snapshots, backups, auto-collected photos and logs.
4. **Health/readiness split:** keep `/health`; add `/ready` checking DB connectivity and camera heartbeats.
5. **Audit coverage** for edge sync batches (site, inserted, skipped, rejected).

---

## Open item and already-verified controls

**Still open (V-1): timezone of "date".** Edge sites in different time zones define "today" differently, and the server falls back to its own "today" for a blank date. Have the edge send `site_id` plus its site-local date and validate both (ties to P0-2).

**Already implemented (verified in code, no work needed):** `ProxyFix` (`app.py:~152`), session cookie flags (`app.py:~154-160`), constant-time API-key comparison (`secrets.compare_digest`, `app.py:~1950`). Keep them in the regression checks below.

---

## Suggested sequencing

| Phase                    | Items                                                             | Why                                              |
| ------------------------ | ----------------------------------------------------------------- | ------------------------------------------------ |
| 0                        | Pin commit, clean the working tree, settle open questions         | Everything else depends on a stable base         |
| 1 (baseline + exposure)  | P2-3 (ruff fixes, CI lock, markers, Postgres fixture), P1-3, P1-2 | Green CI first; the privacy exposure is ongoing  |
| 2 (contracts + sessions) | P0-1, P1-1                                                        | Small, contained, now testable on Postgres       |
| 3 (writer + restore)     | P2-1, then P0-4                                                   | Restore needs the corrected writer lifecycle     |
| 4 (data model + state)   | P0-2, then P0-3, V-1                                              | Schema decision and migration; checkpoint design |
| 5 (hygiene)              | P2-2, P3-2..4, feature gaps                                       | Policy, docs, cleanup                            |

## Suggested acceptance checks

Automated (green in CI):

- `pytest -q` passes, with a new test for every P0/P1 item and Postgres-marked tests on a service container.
- `ruff check .` is clean.

Manual:

- Two edge payloads for the same date and different sites produce two summary rows and a correct global view.
- Deactivate a logged-in user: the next request redirects to login.
- Replay an edge batch on Postgres: first run reports `inserted`, second reports `skipped`.
- Restore a backup while a camera is running: clean return, integrity check passes, sampled post-restore reads match the backup; a corrupt backup leaves the live DB unchanged.
- `git log --all -- face_database models/face_trainer.yml` returns nothing after the purge.

## 9. Regression spot-checks for `gap.md` items

Confirm quickly: CSRF rejects a POST without a token; the 6th rapid failed login is throttled; security headers are present; an unknown employee id does not create a record; `settings.yaml` values change runtime behavior; the rate limiter sees the real client IP behind the proxy; cookies carry the expected flags.
