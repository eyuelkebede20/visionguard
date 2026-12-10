# What I Could Not Fix (`cantdo.md`)

> **Status update (2026-12-10):** most items below have since been implemented — see the
> `Resolved` table in `better.md`. P0-2 (per-site summaries/attendance), P0-3 (checkpoint
> continuity), P0-4 (drained/atomic restore), P2-1 (critical writer queue) and snapshot
> re-encoding are done. What genuinely remains is the destructive P1-3 history purge /
> index untracking and the P3-4 experiment cleanup.

**Date:** 2026-12-10
**Scope:** Follow-up to `implementation-review.md`. I applied the low-risk, verifiable fixes from that review and left the items below untouched. Nothing here is blocked by a missing tool; each item needs a product decision, a live database, or a destructive git operation that should not be done unilaterally in a dirty working tree.

---

## 1. Fixed in this pass (for context)

These were applied and the suite passes (`pytest`: 29 passed, `ruff check .`: clean):

- **P0-1 (partial):** `_translate_sql_for_postgres` now appends `RETURNING id` to `INSERT ... ON CONFLICT` **only** for the existing ID-table whitelist, and keeps the `(sql, wants_id)` contract. Added regression assertions for `occupancy_events` (gets `RETURNING id`) vs `occupancy_daily_summary` / `employees` (must not).
- **P1-1:** `session_version` column + `ALTER` migration in `init_auth_users`; `session["sv"]` set at login; `revalidate_session` `before_request` checks deleted/deactivated users on every request and revokes stale sessions; password change/reset, role change, and activate/deactivate bump the version. Self role-change keeps the actor's own session valid.
- **P1-2:** `/api/edge/snapshot` keeps `_verify_edge_api_key`, keeps `@csrf.exempt`, accepts both `snapshot` and `file`, enforces byte + decoded-pixel caps, validates the image, writes via temp file + `os.replace`, and treats byte-identical replays as idempotent (`409` on same name/different content).
- **P2-1 (partial):** `OccupancyTracker` capacity alerts, entry/exit events, attendance, `reconcile_occupancy(persist=True)` now go through `_db_call`/`DbWriter`; added a `DbWriter.dropped` counter. `DbWriter` already had `flush()`/`stop()`.
- **P2-2:** `recognition.auto_collect_enabled` defaults to `false` (opt-in).
- **P2-3 (partial):** `ruff check .` is clean (auto-fixed imports, wrapped the nine `E701` lines); CI lints the whole tree; `pyproject.toml` registers `postgres`/`slow` markers.
- **P3-2:** corrected the hashing claim in `cloud_architecture.md` (Werkzeug default is scrypt, not PBKDF2).
- **Restore (partial):** `restore_backup` now sets a `MAINTENANCE_MODE` gate, calls `stream_manager.shutdown()` before replacing the SQLite file and `start()` after; added `shutdown()`/`start()` to the legacy `VideoStreamManager`.
- **Edge sync:** `sync_once` now refuses to advance the cursor when the cloud rejects the batch.
- **Hygiene:** `.gitignore` now covers `reports/pending_snapshots/`, `face_database/*`, `models/*.yml`, `models/label_map.json`, and demo PDF/DOCX artifacts.
- **Tests added:** session revocation on deactivate/delete; snapshot upload auth/validation/no-overwrite; Postgres translator whitelist behavior.

---

## 2. Not fixed — needs a schema migration and a live Postgres

### 2.1 P0-2: per-site `occupancy_daily_summary`
**Why not done:** a correct change is a schema migration, not a code tweak. It needs:

- New fresh-install DDL with a composite key `(date, site_id)` and a rewritten `update_daily_summary` upsert (`database/db_manager.py:492-502, 1034-1064`).
- `_ensure_schema_migrations` cannot change a primary key; a dedicated, idempotent rebuild migration is required **on both SQLite and PostgreSQL** (`db_manager.py:586-628`).
- Every caller must pass a site: `occupancy_tracker.py:394`, `camera_engine/coordinator.py:84`, `db_manager.reset_today_counts` (`:1106`), `app.py:2180` (edge sync), and `edge_sync.build_sync_payload` (`edge_sync.py:79`).
- `get_daily_summary` must preserve the fixed dict shape used by templates/KPIs (`db_manager.py:1067-1080, 1620`; `app.py:2551`).
- Aggregation semantics are undecided: `SUM(current_occupancy)` is stale unless every site just synced; `MAX(peak_occupancy)` is a lower bound.

**Needs from you:** (a) a reachable `DATABASE_URL_TEST` so the migration can be exercised on Postgres, and (b) a decision on whether a "reset today" is global or per-site.

### 2.2 P0-3: occupancy drift after restart
**Why not done:** the proposed `entries - exits` formula reproduces the bug (re-detected people increment entries after restart), conflicts with `current_occupancy == known_inside + unknown_inside` (`occupancy_tracker.py:374-390`), and `db.count_events(...)` does not exist.

**Sound fix (not applied):** persist the `inside` identity set (or a per-day checkpoint of `seeded_known/unknown`, `first_event_id`, `last_event_id`) and reload it on startup. Note there are **two** independent seeds — `OccupancyCoordinator.__init__` (`camera_engine/coordinator.py:26-29`) and `OccupancyTracker.__init__` (`occupancy_tracker.py:264-270`) — plus `_seeded_known_inside` decremented on exit (`coordinator.py:206-207`). Touching one only will still drift.

**Needs from you:** confirm the desired behaviour for a mid-day restart (trust camera tracks vs. trust the stored summary) before changing the invariant.

---

## 3. Not fixed — destructive/coordination work

### 3.1 P1-3: purge biometric/demo history
**Why not done:** `git filter-repo` rewrites history and requires a clean tree or a fresh clone, `--force`, and a coordinated force-push. The working tree currently has ~68 modified/untracked paths, so running it now would be unsafe and could lose your work.

**Also:** `scripts/seed_demo.py` already exists and seeds employees from `face_database/Emp001` (`scripts/seed_demo.py:31-71`), the exact directory being purged. It must be changed to synthetic/RBAC-only seeds before the purge, not duplicated.

**Needs from you:** commit/stash, run from a fresh clone, and confirm protected-branch/collaborator handling. Then rotate any edge keys that may have been exposed.

### 3.2 Untracking runtime artifacts already in the index
`.gitignore` now covers `face_database/*`, `models/*.yml`, `models/label_map.json`, and `reports/pending_snapshots/`, but these files are already tracked. Removing them from the index (`git rm --cached ...`) changes your staged tree, so I left the index untouched.

**Needs from you:** run `git rm --cached` for those paths when you are ready to commit. Note `inference/face_recognizer.py` loads `models/face_trainer.yml` / `label_map.json`; document a retrain step for fresh clones.

---

## 4. Not fixed — needs a live environment

### 4.1 Real Postgres verification
The translator fix is covered by string-level assertions only. I had no `DATABASE_URL_TEST` / Postgres instance to run the contract tests. `DatabaseManager(db_path=..., database_url=...)` ignores `database_url` when `db_path` is set (`db_manager.py:404-405`), so a test fixture must call `DatabaseManager(database_url=...)` with no `db_path`.

### 4.2 CI end-to-end
I cannot run GitHub Actions locally. Two known risks remain:
- `requirements.txt` pulls `ultralytics` (and therefore Torch) plus non-headless OpenCV; the job may be slow or fail on the runner.
- `test_occupancy_system.py` (run as a separate CI step) needs YOLO model weights and a working camera/simulation path.

The `DATABASE_URL_TEST` wiring and a `db_for` fixture are still missing; add them when a Postgres service is available.

Dependency pinning (P2-3) is also untouched: `requirements.txt` / `requirements-cloud.txt` still use unpinned `>=`, and `requirements.lock` is the local GPU lock (`torch==...+cu128`, non-headless OpenCV), not a CI/cloud lock. Reproducible builds need a separate Linux/cloud lock or pinned ranges before CI can be trusted.

---

## 5. Deliberately not changed — design decisions

### 5.1 `DbWriter` overflow policy
`enqueue` still drops writes when the queue is full (`database/db_writer.py:74-83`). I added a `dropped` counter for observability but did not switch occupancy events/alerts to a blocking put: blocking the inference thread risks frame stalls, and the right queue size/policy depends on your deployment. Recommend a larger queue plus a blocking put with timeout for events/alerts only.

### 5.2 Attendance site provenance
Attendance is global per `(employee_id, date)` and the edge payload selects only `employee_id, date, time` (`edge_sync.py:97-102`). Adding `site_id` for provenance touches the attendance schema, the payload query, and read-side dedupe (`db_manager.py:1213-1236, 1298-1309`). I kept the current global rule; confirm if you want per-site attendance instead.

### 5.3 Restore race and Windows semantics
The `MAINTENANCE_MODE` gate only blocks **new** requests. An in-flight admin write can still hit the DB during the replace. `BackupManager.restore_database` uses the SQLite backup API (in-place), and on Windows `os.replace` can fail if a handle is open. A DB-write lock (or pausing all writers) is still needed for a fully safe restore.

### 5.4 Snapshot bytes
The route validates dimensions and decodes the image, but stores the original validated bytes rather than re-encoding (re-encoding would break byte-identical replay detection). If you want container stripping, re-encode and compare decoded pixels instead of raw bytes.

### 5.5 Document reconciliation
`implementation.md` Part 1 still comments on a `better.md` "v2" with `V-1..V-4` that does not exist on disk. I did not rewrite either review document or guess which version is canonical. Decide which `better.md` is authoritative and pin a commit.

---

## 6. Suggested order for the remaining work

1. Decide the two product questions: multi-site summary semantics and restart behaviour.
2. Stand up `DATABASE_URL_TEST`; write the composite-key migration and run it on SQLite + Postgres.
3. Persist the inside set/checkpoint and fix both seeds (P0-3).
4. Do the history purge from a fresh clone with a coordinated force-push, after updating `scripts/seed_demo.py`.
5. Harden restore with a write lock and document Windows handle behaviour.
