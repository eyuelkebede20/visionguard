# Review of `implementation.md`

**Reviewed:** 2026-12-10
**Basis:** current working tree (`better.md` as it exists on disk), `database/db_manager.py`, `database/db_writer.py`, `database/backup_manager.py`, `edge_sync.py`, `camera_engine/*`, `occupancy_tracker.py`, `app.py`, `tests/`, `.github/workflows/ci.yml`, `pyproject.toml`.
**Verdict:** the plan is directionally correct and well organized, but it is **not executable as written**. Nine sketches would break the app or CI if applied literally, and Part 1 reviews a document that is not the `better.md` currently in the repo.

---

## A. Blocking issues (fix before writing code)

### A1. Part 1 reviews a different `better.md`

`implementation.md:3` says "Companion to `better.md` (v2)" and cites an index table, severity/effort/confidence labels, and items `V-1`..`V-4`. The `better.md` on disk has none of those: it has `P0`..`P3`, a feature-gap list, and no `V-` items. It also does not sequence P2-1 before P0-4 (both are in the same phase).

**Effect:** every "remaining weakness" in Part 1 (R-1..R-8) is reviewing content the implementer cannot see, and `V-1`..`V-4` work is either already done or untraceable.
**Fix:** replace Part 1 with a review of the actual file, or check in the v2 that Part 1 references. Pin `git rev-parse HEAD` in whichever document becomes canonical.

### A2. The Postgres translator sketch would break two existing inserts

`implementation.md:92-100` proposes appending `RETURNING id` to **every** `INSERT INTO`. Reality:

- `_translate_sql_for_postgres` returns a **tuple** `(sql, wants_id)` (`database/db_manager.py:271-304`), not a string. The sketch's signature/caller contract is wrong.
- The existing whitelist is load-bearing: `occupancy_daily_summary` (`date` PK, no `id`) and `employees` (`employee_id` PK, no `id`) are inserted without `id`. Blanket `RETURNING id` makes `update_daily_summary` and `register_employee` fail on Postgres with `column "id" does not exist`.

**Minimal correct fix:** keep the table whitelist, and only relax the `"ON CONFLICT" not in upper` condition:

```python
if upper.startswith("INSERT INTO ") and "RETURNING " not in upper:
    tbl = ...  # same whitelist as today: attendance, occupancy_events, ...
    if tbl in ID_TABLES:
        pg_sql += " RETURNING id"; wants_id = True
```

No `_insert_result` helper is needed. `PostgresCursorWrapper.execute` already consumes the `RETURNING` row into `lastrowid` (`db_manager.py:320-324`), so `record_*` can keep using `cursor.lastrowid`. The sketch's Postgres `cursor.fetchone()` (`implementation.md:108`) would read an already-consumed cursor and always return `None`.

### A3. `_db_call` cannot take a bound method

`implementation.md:220-225` passes `self.db.record_security_alert` (a bound method) into `_db_call`. `DbWriter._run` treats non-strings as `fn(db, *args, **kwargs)` (`database/db_writer.py:56-60`), so the call becomes `record_security_alert(db, ...)` and raises `TypeError` (multiple values for `self`).

**Fix:** keep passing the method **name** (`"record_security_alert"`), as the rest of `occupancy_tracker.py` does (`:573-581`, `:708-765`). If you want callables, wrap them as `lambda _db: self.db.record_security_alert(...)` and adjust `_db_call`.

Also, P2-1 is **incomplete**: `reconcile_occupancy(persist=True)` still calls `self.db.update_daily_summary(...)` synchronously (`occupancy_tracker.py:392-400`) inside `_evaluate_crossing`. Moving only the three calls leaves a blocking write in the hot path. Route that write through `_db_call` too (the coordinator already enqueues it at `camera_engine/coordinator.py:83-90`, so this also removes an inconsistency).

`DbWriter` already has `flush()` (`db_writer.py:100-106`) and `stop()` drains; no new pause event is required. Note the current overflow policy silently drops writes when the queue is full (`:80-83`) — dropping occupancy events corrupts the summary, so use a blocking put with timeout for events/alerts or a much larger queue.

### A4. The snapshot sketch removes authentication and breaks the preview path

`implementation.md:140-162` replaces the route with `@app.post` + a rate limit. Problems:

1. It **drops `_verify_edge_api_key()`** (`app.py:1959-1961`) and **drops `@csrf.exempt`** (`app.py:1955`). Without both, the endpoint is either unauthenticated or CSRF-rejected.
2. The edge client sends field `snapshot` (`edge_sync.py:144`); the sketch reads `file`. That alone breaks uploads.
3. `cv2.imwrite(tmp, img)` with `tmp = final + ".part"` fails: OpenCV picks the encoder from the extension and `.part` has none. Use `cv2.imencode(".jpg", img)[1].tofile(tmp)` or write a `.jpg` temp name.
4. The client ignores the returned `filename` (`edge_sync.py:158-160` returns `bool(data.get("ok"))`). More importantly, `build_sync_payload` puts the **edge-local** `snapshot_path` into the alert (`edge_sync.py:90-126`), and the cloud resolves previews by basename inside `reports/pending_snapshots` (`app.py:936-958`). A UUID rename means alert previews point at a filename that does not exist.
5. `sync_once` uploads **after** building the payload and before pushing (`edge_sync.py:183-200`). To use a server-returned name you must upload first, then rewrite `al["snapshot_path"]` before `push_sync_payload`.
6. Compressed-size caps do not bound decoded pixels; add a dimension/pixel check after `imdecode` to avoid decompression bombs.
7. `key_func=lambda: request.headers.get("X-Site-Id", "anon")` is spoofable and is not tied to the API key; fine as a coarse limit, but say so.

**Recommendation:** keep the API-key check and CSRF exemption, keep the `snapshot` field (or version the client), keep the original basename or return + propagate the server name, and add content/size validation without renaming blindly.

### A5. The restore sketch uses APIs that do not exist

`implementation.md:265-284` calls `pipelines.stop_all()`, `pipelines.start_all()`, `db.close_all_connections()`, `db.reopen()`. None exist.

Reality:

- `DatabaseManager` opens a new connection per operation and closes it (`db_manager.py:415-429`); there is no pool and no `close_all_connections`/`reopen`.
- `MultiCameraManager` has `shutdown()` and `start()` (`camera_engine/manager.py:63-168`). `shutdown()` stops pipelines/readers, **flushes and stops the `DbWriter`, sets it to `None`**, and releases the camera file lock. `start()` recreates the writer.
- `VideoStreamManager` (legacy mode, `app.py:607-864`) has no `shutdown`/`start` at all; it starts lazily via `_get_worker`.

**Fix:** sequence it as `maintenance.set()` → `stream_manager.shutdown()` (multi-camera) or stop the legacy worker → atomic replace → `stream_manager.start()`; do not call `resume()` on the old writer. Reuse `BackupManager.restore_database`'s safety-backup/verify logic rather than reimplementing it (`backup_manager.py:51-90, 193-240`). Handle `VideoStreamManager` explicitly or require multi-camera mode for restore.

Also: the maintenance gate only blocks **new** requests. An in-flight admin write can still hit the DB during the replace. Add a DB-write lock (or pause all writers) and document the Windows `os.replace` open-handle behavior. The repo is also currently dirty — commit/stash before any history or restructure work.

### A6. The P0-3 fix does not fix P0-3

`implementation.md:397-409` proposes `current_occupancy = max(0, entries - exits)` as the single source of truth. That is the same invariant the current code already violates after restart, and it does not solve the reported drift:

- After restart, a person already inside is detected as a new `ENTRY`; `total_entries` increases, so `entries - exits` **overcounts** (the exact case in `better.md`).
- A mid-day start, a delayed edge sync, or a partially synced event log makes the totals incomplete.
- It conflicts with the existing `current_occupancy == known_inside + unknown_inside` invariant (`occupancy_tracker.py:374-390`) and with `reconcile_occupancy`'s clamping, so the two writers will fight.
- `db.count_events(day)` does not exist; `get_recent_events` is limited (`db_manager.py:1086-1101`).

**Better fix:** persist the `inside` identity set (or a per-day checkpoint: `seeded_known/unknown`, `first_event_id`, `last_event_id`) and reload it on startup. Keep the summary seed only as a display fallback and expose a "reconciled from tracks after N seconds" log. Also note there are **two** independent seeds: `OccupancyCoordinator.__init__` (`coordinator.py:26-29`) and `OccupancyTracker.__init__` (`occupancy_tracker.py:264-270`); a fix that touches only one will still drift.

### A7. The P0-2 schema plan is missing the write/read surface

`implementation.md:332-389` shows the ALTER and one read query, but:

- Fresh installs still create `date TEXT PRIMARY KEY` (`db_manager.py:492-502`); the DDL must change too, not just the migration.
- `_ensure_schema_migrations` only adds columns (`db_manager.py:586-628`); it cannot drop/recreate a primary key. This needs a dedicated, idempotent migration on both backends.
- Every `update_daily_summary` caller must pass a site: `occupancy_tracker.py:393`, `coordinator.py:83-90`, `reset_today_counts` (`db_manager.py:1103-1106`), edge sync (`app.py:2063-2071`), and `edge_sync.build_sync_payload`'s local summary (`edge_sync.py:79`).
- Attendance has **no `site_id` column** (`db_manager.py:463-468`), dedupes by `(employee_id, date)` (`:925-948`), and the edge payload selects only `employee_id, date, time` (`edge_sync.py:97-102`), so "pass `camera_id`" needs changes in three places. `get_attendance_records` returns raw rows (`db_manager.py:1213-1236`), so multi-site duplicates will appear in the UI unless it dedupes.
- `reset_today_counts` on the cloud would reset **all** sites (date-only). Decide whether that is a global reset or needs a site scope.
- `SUM(current_occupancy)` is only correct if every site just synced; sum of stale values is stale. Prefer deriving live occupancy from the latest per-site event or only summing rows updated within a freshness window. `MAX(peak_occupancy)` is a lower bound, not an upper bound (the comment at `:381` says the opposite).
- `get_daily_summary` returns a fixed dict shape used by templates and KPIs (`app.py:2432`, `db_manager.py:1616-1620`); an aggregate helper must preserve those keys or every dashboard breaks.

### A8. The CI sketch fails on the current repo

`implementation.md:171-207`:

- `pip install -r requirements.lock` installs `torch==2.11.0+cu128` / `torchvision==0.26.0+cu128` and non-headless `opencv-contrib-python==5.1.0.95` (`requirements.lock:32,48-49`). That is the local GPU lock, not a CI/cloud lock; the job will fail or thrash. Use `requirements-cloud.txt` plus a small `requirements-test.txt`, or a Linux-friendly lock.
- `ruff check .` currently reports **29 errors** (20 auto-fixable; nine `E701` in `test_occupancy_system.py`; imports in `main.py`, `reports/*.py`, `registration/*.py`). CI will be red before any feature work. Run `ruff check --fix .` and either fix or exclude the E701 file.
- No pytest markers are registered (`pyproject.toml:1-3` has only `testpaths`/`norecursedirs`), so `postgres`/`slow` markers warn. Add `markers` in `pyproject.toml` (not only `pytest_configure`).
- `DATABASE_URL_TEST` is not wired to `DatabaseManager`. Note `DatabaseManager(db_path=..., database_url=...)` **ignores** `database_url` when `db_path` is set (`db_manager.py:404-405`); the fixture must call `DatabaseManager(database_url=...)` with no `db_path`.
- `db_for` is referenced but never defined; the current fixtures are `isolated_app` and `tmp_path`-based (`tests/conftest.py`).
- `pytest -m "not slow"` filters nothing today; harmless, but it implies marks that do not exist.

### A9. The P1-3 purge duplicates and breaks an existing script

- `scripts/seed_demo.py` already exists and seeds sample employees **from `face_database/Emp001`** (`scripts/seed_demo.py:31-71`). Purging `face_database/` empties that source. Modify the existing script (synthetic faces or RBAC-only) instead of adding a second one.
- `git filter-repo` refuses to run on a non-fresh clone without `--force`; the working tree is currently dirty, so stash/commit first. Force-pushing `--all --tags` also needs protected-branch and collaborator coordination.
- `*.pdf` / `*.docx` blanket ignores may hide legitimate docs; use an allowlist.
- `config/Ultralytics/settings.json` is safe to untrack because `YOLO_CONFIG_DIR` is set at runtime (`app.py:78`, `main.py:37`, `run_web.ps1:27`).
- `models/face_trainer.yml` / `label_map.json` are runtime artifacts, but `inference/face_recognizer.py` loads them; a fresh clone without them silently disables LBPH. Document the retrain step.

---

## B. Answers to the document's open questions

1. **How does the edge client consume `skipped`?** It does not. `sync_once` prints `resp.get("synced")` and advances `last_event_id`/`last_alert_id` after a successful push (`edge_sync.py:200-205`). So P0-1 is a **reporting/metrics** bug today, not data loss. It becomes data loss if you later add per-row validation/rejection while still advancing the cursor unconditionally. Treat P0-1 as P1-severity for the client, but keep the contract fix because it is a prerequisite for trustworthy validation and monitoring.
2. **Attendance per site or global?** Current behavior is global per `(employee_id, date)`. Recommendation: keep the product rule global, add `site_id` for provenance/reporting, and collapse on read (`MIN(time)` already exists at `db_manager.py:1298-1309`).
3. **Is the repo public/shared?** Unknown from the tree; assume shared. Purge biometrics and demo artifacts, then rotate any edge keys or secrets that may have been exposed.
4. **Production platforms?** Windows edge (PowerShell installer, `C:\Users\HP` Ultralytics paths) and Linux cloud (Docker/Render). Restore/history steps must work on both; `os.replace` is the painful one.
5. **`DbWriter` shape?** Single daemon thread, FIFO `queue.Queue(2048)`, `flush()` sentinel, `stop()` drains, `enqueue` drops on full, callables receive `db` as the first argument (`database/db_writer.py`).

---

## C. Item-by-item verification

| Item | Premise valid? | Main correction |
| --- | --- | --- |
| P0-1 Postgres insert | Yes, bug confirmed | Keep whitelist; return tuple; no `_insert_result`; use `lastrowid` |
| P0-2 multi-site summary | Yes | Also change fresh DDL, all updaters, attendance payload/schema, read dedupe |
| P0-3 coordinator drift | Yes | `entries - exits` is also wrong; persist the inside set/checkpoint; fix both seeds |
| P0-4 safe restore | Yes | Use `shutdown()`/`start()`, legacy manager, writer lock; reuse `BackupManager` |
| P1-1 session revalidation | Yes | Add migration in `init_auth_users`, handle self-role-change, avoid double fetch |
| P1-2 snapshot hardening | Yes | Restore API-key + CSRF exemption, keep `snapshot` field, fix `.part` encode, thread server filename |
| P1-3 history purge | Yes | Modify existing seed; clean tree/fresh clone; protected-branch plan |
| P2-1 non-blocking writes | Yes | Pass string names; also route `reconcile_occupancy(persist=True)`; drop policy |
| P2-2 auto-collect default | Yes | Policy decision; also move `add_gallery_embedding` off the inference thread |
| P2-3 CI hygiene | Yes | Wrong lock, 29 ruff errors, missing markers/fixture wiring |
| P3-2 docs/hash | Yes | Verify actual `generate_password_hash` method before editing docs |
| P3-3/P3-4 tests/smells | Yes | No blockers |
| V-1..V-4 | **No** | Not in current `better.md`; `ProxyFix` (`app.py:152`), cookie flags (`:154-160`), and `secrets.compare_digest` (`:1950`) are already implemented |

---

## D. Smaller corrections

- `implementation.md:96` checks `upper.lstrip().startswith(...)` on `pg_sql`; `_translate_sql_for_postgres` already normalizes and returns `(sql, wants_id)`. Keep the function's existing shape to avoid touching every caller.
- P1-1 migration belongs in `init_auth_users` (`app.py:231-242`) next to the other `app_users` `ALTER`s — that is where `is_active` is added today. Add `session_version INTEGER NOT NULL DEFAULT 1`.
- `update_user_role` updates the actor's own session when demoting/promoting **themselves** (`app.py:2939-2940`); while bumping `session_version`, they would be logged out on the next request. Either refresh `session["sv"]` for self or skip the bump for self and update `session["role"]`.
- `get_user_auth_state` must select `COALESCE(is_active, 1)`; `app_users.is_active` is nullable in older DBs.
- The revalidation `before_request` should exempt `health`, `static`, `login`, `setup`, and `favicon`-style endpoints, but **not** `serve_snapshot` (it is session-authenticated). `logout` should still clear the session if the user is already invalid.
- Snapshot size: `request.content_length` can be `None`; the stream read cap is the real guard. Add a pixel-count cap after decode.
- `MAX_CONTENT_LENGTH` is not set globally; a per-route check is fine, but state it explicitly.
- `edge_snapshot_upload` is referenced only by route; renaming the view function is safe, but keep the URL.
- P1-3 `.gitignore`: `database/backups/*.db` etc. are already ignored; the face/model paths are not. Add `face_database/*` (keep `.gitkeep`), `models/*.yml`, `models/label_map.json`, `reports/pending_snapshots/`, `config/Ultralytics/`.
- P0-4: `BackupManager.restore_database` already takes a safety backup and runs `PRAGMA integrity_check` (`backup_manager.py:51-90, 193-240`); the plan's `take_safety_backup`/`verify_integrity` duplicates it.
- P2-1: `DbWriter` counters (`writes_ok`, `writes_failed`) are not thread-safe increments, but only the worker writes them; fine. `dropped` should be its own counter if added.
- P3-2: verify the real hash method before claiming PBKDF2; Werkzeug 3.x defaults to `scrypt`, and `cloud_architecture.md:37` says PBKDF2. Either pass `method="pbkdf2:sha256"` explicitly or fix the doc.
- `better.md` has no test table; P3-3 should point to its "Test coverage gaps" list.

---

## E. What the plan gets right

- Reproduce-before-fix and `xfail(strict=True)` are the right discipline.
- Contract tests shared across SQLite/Postgres directly target the class of bug in P0-1.
- Separating schema work into its own phase is correct; P0-2 touches dashboards and reports.
- The restore "temp + verify + atomic replace" shape is better than in-place `sqlite3.backup`, once the lifecycle APIs are corrected.
- The process recommendations (one issue per ID, migrations as code, threat model, data-protection owner, post-Phase-3 re-review) are appropriate.

---

## F. Adjusted execution order

1. **Reconcile documents** — confirm which `better.md` is canonical; pin a commit; answer the five questions.
2. **Exposure + CI baseline** — P1-3 (history/seed, coordinated), P2-3 (fix ruff, choose CI lock, add markers/fixture), P1-2 (with auth + CSRF + filename threading).
3. **P0-1 minimal translator fix** — whitelist-preserving, plus a real Postgres replay test.
4. **P1-1 session revalidation** — migration in `init_auth_users`, self-role handling, tests for deactivate/delete/demote/reset.
5. **P2-1 writer completion** — string method names, enqueue `reconcile_occupancy` persistence, drop policy; then **P0-4 restore** against `shutdown()`/`start()` and both manager types.
6. **P0-2 schema** — fresh DDL + migration + all updaters + payload + read dedupe/aggregate.
7. **P0-3 state continuity** — persist inside set/checkpoint; fix both coordinator and tracker seeds.
8. **Policy + cleanup** — P2-2, P3-2, P3-3, P3-4, feature gaps.

---

## G. Bottom line

Do not apply the sketches literally. The findings are real, but the plan needs a pass that is grounded in the current symbols: `(sql, wants_id)`, the ID-table whitelist, the `DbWriter` callable contract, `shutdown()/start()`, `snapshot` field + `@csrf.exempt`, and the `snapshot_path` preview resolution. Once those are corrected, the sequencing in Part 2 is a sound roadmap.
