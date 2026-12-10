# VisionGuard AI — Implementation Plan (v2)

Companion to `better.md` (v3). This version replaces the first draft after a code-level review found that nine of its sketches would break the app or CI. Part 0 records what changed, Part 1 lists the code contracts the plan depends on, Part 2 is the plan, and Part 3 covers process.

> **Status:** Phase 0–4 code work has been applied in the current working tree (see the `Resolved` table in `better.md`). Remaining destructive/coordination work is listed in `cantdo.md`. Pinned commit: `af91bda`.
>
> **Still a plan, not a patch.** Sketches use symbols confirmed by the code review, but they have not been run. Each phase ends with tests that must pass before moving on.

---

## Part 0 — What changed from the first draft

| Ref      | Problem in draft v1                                                                                     | Resolution in this version                                                                   |
| -------- | ------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| A1       | Part 1 reviewed a `better.md` that was not the one on disk                                              | Both documents are now versioned together (`better.md` v3); pin a commit                     |
| A2       | Blanket `RETURNING id`; wrong return type; `fetchone()` on a consumed cursor                            | Keep the whitelist and tuple return; remove only the `ON CONFLICT` guard (1.4)               |
| A3       | Passed a bound method to `_db_call`; missed a synchronous write; ignored drop-on-full                   | Pass method names; route `reconcile_occupancy` writes; blocking put for events (3.1)         |
| A4       | Dropped API-key check and CSRF exemption; wrong field name; `.part` encode failure; broke preview paths | Corrected sketch; overwrite protection without renaming (1.3)                                |
| A5       | Called non-existent `pipelines.*` and `db.close_all_connections()/reopen()`                             | Uses `shutdown()`/`start()` and `BackupManager`; in-flight drain; legacy-mode handling (3.2) |
| A6       | `entries − exits` "fix" reproduces the bug                                                              | Persisted checkpoint, idempotent re-entry, both seeds (4.2)                                  |
| A7       | P0-2 omitted most of the write/read surface                                                             | Full checklist (4.1)                                                                         |
| A8       | CI used the GPU lock; 29 ruff errors; missing markers and fixtures                                      | Corrected baseline (1.1)                                                                     |
| A9       | Purge broke `scripts/seed_demo.py`; blanket ignores; dirty tree                                         | Corrected procedure (1.2)                                                                    |
| V-2..V-4 | Planned work that already exists                                                                        | Moved to regression checks                                                                   |

---

## Part 1 — Code contracts this plan relies on

Confirmed by the code review; re-verify at the pinned commit.

| Area                 | Contract                                                                                                                                                                                            |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SQL translator       | `_translate_sql_for_postgres` returns `(sql, wants_id)`. A table whitelist decides where `RETURNING id` is valid (`occupancy_daily_summary` and `employees` have no `id`).                          |
| Postgres wrapper     | `PostgresCursorWrapper.execute` consumes the `RETURNING` row into `lastrowid`.                                                                                                                      |
| `DatabaseManager`    | Opens a connection per operation; no pool. If `db_path` is set, `database_url` is ignored.                                                                                                          |
| `DbWriter`           | Single daemon thread, FIFO `queue.Queue(2048)`. `enqueue` drops silently when full. Callables receive `db` as first argument; strings are method names. `flush()` uses a sentinel; `stop()` drains. |
| `MultiCameraManager` | `shutdown()` stops pipelines/readers, flushes and stops the writer, sets it to `None`, releases the camera file lock. `start()` recreates the writer.                                               |
| `VideoStreamManager` | Legacy mode; no `shutdown`/`start`; workers start lazily via `_get_worker`.                                                                                                                         |
| Edge client          | Uploads multipart field `snapshot`; `build_sync_payload` sends the edge-local `snapshot_path`; `sync_once` uploads after building the payload and advances cursors after any successful push.       |
| Cloud previews       | Resolve by **basename** inside `reports/pending_snapshots`.                                                                                                                                         |
| `app_users`          | Columns are added in `init_auth_users`; `is_active` is nullable on older DBs.                                                                                                                       |
| Already implemented  | `ProxyFix`, session cookie flags, `secrets.compare_digest` for the edge key.                                                                                                                        |

### Answers to the open questions

1. **Edge client and `skipped`:** ignored. P0-1 is a reporting bug today, not data loss.
2. **Attendance rule:** global per `(employee_id, date)`; add `site_id` for provenance and collapse on read.
3. **Repository exposure:** unknown; assume shared. Purge, then rotate edge keys and secrets.
4. **Platforms:** Windows edge, Linux cloud. `os.replace` on an open file is the Windows hazard.
5. **`DbWriter` shape:** as in the table above.

---

## Part 2 — Implementation

### Phase 0 — Prepare (½ day)

1. Commit or stash local changes; the working tree must be clean before any history or restructure work.
2. Pin the commit in both documents.
3. For each P0/P1 item, add the failing test first, marked `xfail(strict=True)`; the fix PR removes the marker.
4. Open one issue per finding ID with the acceptance check from `better.md`.

### Phase 1 — CI baseline and exposure

#### 1.1 CI baseline (P2-3)

Order matters: fix lint first so CI is green before feature work.

```bash
ruff check --fix .          # 20 of 29 auto-fix
# remaining: nine E701 in test_occupancy_system.py -> fix, or:
```

```toml
# pyproject.toml
[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "postgres: requires DATABASE_URL_TEST (real Postgres)",
    "slow: long-running tests",
]

[tool.ruff.lint.per-file-ignores]
"test_occupancy_system.py" = ["E701"]   # only if you choose not to fix them
```

Dependencies: do **not** install `requirements.lock` in CI (it pins CUDA builds of `torch`/`torchvision` and non-headless OpenCV).

```text
# requirements-test.txt
-r requirements-cloud.txt
pytest
ruff
psycopg[binary]    # match whatever requirements-cloud.txt already uses
```

Fixtures (in `tests/conftest.py`; the repo's current fixtures are `isolated_app` and `tmp_path`-based, so `db_for` is new):

```python
import os, pytest
from database.db_manager import DatabaseManager

@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request, tmp_path):
    if request.param == "sqlite":
        return DatabaseManager(db_path=str(tmp_path / "t.db"))
    url = os.environ.get("DATABASE_URL_TEST")
    if not url:
        pytest.skip("DATABASE_URL_TEST not set")
    # NOTE: no db_path here; db_path would override database_url
    d = DatabaseManager(database_url=url)
    _truncate_all(d)            # test helper: clean tables between tests
    return d
```

```yaml
# .github/workflows/ci.yml (excerpt)
services:
  postgres:
    image: postgres:16
    env: { POSTGRES_PASSWORD: test, POSTGRES_DB: vg_test }
    ports: ["5432:5432"]
    options: >-
      --health-cmd "pg_isready -U postgres" --health-interval 5s
      --health-timeout 5s --health-retries 10
env:
  DATABASE_URL_TEST: postgresql://postgres:test@localhost:5432/vg_test
steps:
  - uses: actions/checkout@v4
  - uses: actions/setup-python@v5
    with: { python-version: "3.11" }
  - run: pip install -r requirements-test.txt
  - run: ruff check .
  - run: pytest -q
```

Also: move or confirm `test_occupancy_system.py`; add `pip-audit` as a non-blocking job first.

**Done when:** CI is green on an unchanged tree, with the Postgres job actually running (not skipped).

#### 1.2 Biometric data purge (P1-3)

1. **Modify `scripts/seed_demo.py`** first. It seeds employees from `face_database/Emp001`; change it to synthetic data (generated placeholder images) or RBAC-only seeding, and make its docs say so.
2. Document the LBPH retrain step: `inference/face_recognizer.py` loads `models/face_trainer.yml` and `label_map.json`, and a fresh clone without them silently disables LBPH.
3. Untrack and ignore (allowlist, not blanket extensions):

```bash
git rm -r --cached face_database models/face_trainer.yml models/label_map.json \
    reports/pending_snapshots config/Ultralytics
git rm --cached final_demo_report.pdf project_summary.docx   # move to a docs store if needed
printf '%s\n' 'face_database/*' '!face_database/.gitkeep' 'models/*.yml' \
    'models/label_map.json' 'reports/pending_snapshots/' 'config/Ultralytics/' >> .gitignore
touch face_database/.gitkeep
```

`config/Ultralytics/` is safe to ignore: `YOLO_CONFIG_DIR` is set at runtime in `app.py`, `main.py` and `run_web.ps1`.

4. **History purge**, only after step 1 is merged:

```bash
git clone --mirror <repo> vg-purge.git && cd vg-purge.git     # fresh clone, clean tree
git filter-repo --invert-paths \
    --path face_database --path models/face_trainer.yml --path models/label_map.json \
    --path reports/pending_snapshots --path final_demo_report.pdf \
    --path project_summary.docx --path config/Ultralytics
```

5. Coordinate the force-push: lift branch protection temporarily, push, restore it, and have every collaborator re-clone. Check forks and CI caches.
6. Rotate edge API keys and any secrets that may have been exposed. Hand the consent/notification question to the named data-protection owner.

**Done when:** `git log --all -- face_database models/face_trainer.yml` is empty on the canonical remote and a fresh clone passes CI.

#### 1.3 Snapshot upload hardening (P1-2)

Keep authentication, CSRF exemption and the client's field name. Protect against overwrite without renaming, so alert previews (resolved by basename) keep working and **no client change is needed**.

```python
import hashlib, os
import cv2, numpy as np
from werkzeug.utils import secure_filename

MAX_BYTES = 2 * 1024 * 1024
MAX_PIXELS = 4000 * 3000

@app.route("/api/edge/snapshot", methods=["POST"])      # keep the existing URL
@csrf.exempt                                            # keep
@limiter.limit("120/minute")                            # coarse; keyed by client IP (ProxyFix already in place)
def edge_snapshot_upload():
    _verify_edge_api_key()                              # keep; do not remove
    f = request.files.get("snapshot")                   # field name the edge client sends
    if not f or not f.filename:
        return jsonify(ok=False, error="missing snapshot"), 400

    name = secure_filename(os.path.basename(f.filename))
    if os.path.splitext(name)[1].lower() not in {".jpg", ".jpeg", ".png"}:
        return jsonify(ok=False, error="bad extension"), 400

    data = f.stream.read(MAX_BYTES + 1)                 # content_length may be None; bound the read
    if len(data) > MAX_BYTES:
        return jsonify(ok=False, error="too large"), 413

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[0] * img.shape[1] > MAX_PIXELS:
        return jsonify(ok=False, error="invalid image"), 400

    ok, buf = cv2.imencode(".jpg", img)                 # encoder chosen by extension; re-encode strips hidden payloads
    if not ok:
        return jsonify(ok=False, error="encode failed"), 400
    payload = buf.tobytes()

    final = os.path.join(SNAPSHOT_DIR, name)
    if os.path.exists(final):                           # idempotent retry vs. overwrite attempt
        same = hashlib.sha256(open(final, "rb").read()).digest() == hashlib.sha256(payload).digest()
        return (jsonify(ok=True, filename=name), 200) if same else (jsonify(ok=False, error="exists"), 409)

    tmp = final + ".tmp.jpg"                            # keep a real extension
    with open(tmp, "wb") as fh:
        fh.write(payload)
    os.replace(tmp, final)
    return jsonify(ok=True, filename=name), 201
```

The client still returns `bool(data.get("ok"))`, so the response shape is unchanged. Re-encoding means the stored bytes differ from the uploaded bytes; the retry comparison therefore hashes the re-encoded payload, which is deterministic for the same input.

Limitations to document: the rate limit is by IP, not by node; two sites can still collide on the same basename. If that matters, move to server-assigned names **together with** a client change: upload first, read the returned `filename`, rewrite each alert's `snapshot_path` in `sync_once`, then push.

**Tests:** same name + different bytes → 409; same + same → OK; non-image, oversize, huge-dimension → rejected; no API key → rejected; an uploaded snapshot still renders in the alert preview.

---

### Phase 2 — Contracts and sessions

#### 2.1 P0-1: Postgres insert contract

Change only the guard; keep the tuple return and the whitelist:

```python
def _translate_sql_for_postgres(sql):
    ...
    wants_id = False
    if upper.startswith("INSERT INTO ") and "RETURNING " not in upper:   # removed: and "ON CONFLICT" not in upper
        tbl = _parse_table_name(upper)                                    # existing parsing
        if tbl in ID_TABLES:                                              # existing whitelist, unchanged
            pg_sql = pg_sql.rstrip().rstrip(";") + " RETURNING id"
            wants_id = True
    return pg_sql, wants_id
```

Check the wrapper handles zero returned rows (conflict) by leaving `lastrowid` as `None`. Do not add a new `_insert_result` helper; `record_*` keep using `cursor.lastrowid`.

Contract test, both backends (uses the `db` fixture above):

```python
def test_edge_replay_contract(db):
    kw = dict(edge_site_id="s1", edge_row_id=1, ...)   # fill from the real signature
    assert db.record_occupancy_event(**kw) is not None
    assert db.record_occupancy_event(**kw) is None
```

If the SQLite case fails because `lastrowid` is stale after an ignored insert, gate on `cursor.rowcount == 1` inside `record_*`. Also assert `update_daily_summary` and `register_employee` still work on Postgres (the whitelist must not regress), and that the unique index on `(edge_site_id, edge_row_id)` exists on both backends.

**Done when:** a real Postgres replay reports `inserted` then `skipped`.

#### 2.2 P1-1: Session revalidation

Migration, in `init_auth_users` next to the other `app_users` `ALTER`s:

```sql
ALTER TABLE app_users ADD COLUMN session_version INTEGER NOT NULL DEFAULT 1;
```

```python
EXEMPT = {"health", "static", "login", "setup"}          # NOT serve_snapshot (session-authenticated)

@app.before_request
def revalidate_session():
    if "user_id" not in session or request.endpoint in EXEMPT:
        return
    u = db.get_user_auth_state(session["user_id"])        # SELECT id, role, COALESCE(is_active,1), session_version
    g.auth_user = u                                       # reuse in the must_change_password check; one fetch per request
    if not u or not u["is_active"] or u["session_version"] != session.get("sv"):
        session.clear()
        if request.endpoint == "logout":
            return                                        # still allow logout to complete
        return redirect(url_for("login"))
    session["role"] = u["role"]                           # role changes apply immediately
```

At login: `session.clear()`, then set `user_id`, `role`, `sv`. In toggle-active, delete, role-change and password-reset handlers call `db.bump_session_version(user_id)`. When the **actor changes their own** role or password (`app.py` ~`:2939-2940`), do not bump for them; update `session["role"]`/`session["sv"]` instead so they are not logged out. Place the hook before the existing `must_change_password` check and have that check read `g.auth_user`.

**Tests:** deactivate, delete, demote and reset-password a logged-in client; the next request redirects or loses privileges; self-demotion keeps the session; `serve_snapshot` still requires a session.

---

### Phase 3 — Writer and restore

#### 3.1 P2-1: Non-blocking, loss-aware writes

Route all four writes through `_db_call` **by method name**:

```python
# occupancy_tracker.py, _evaluate_crossing
self._db_call("record_security_alert", **alert_kwargs)
self._db_call("record_occupancy_event", **event_kwargs)
self._db_call("mark_attendance", **attendance_kwargs)

# reconcile_occupancy(persist=True): replace the direct call
self._db_call("update_daily_summary", **summary_kwargs)    # was: self.db.update_daily_summary(...)
```

Drop policy in `DbWriter`: dropping an event or alert corrupts the summary, so add a loss-aware path.

```python
def enqueue(self, fn, *args, **kwargs):                    # existing behavior, now counted
    try:
        self._q.put_nowait((fn, args, kwargs))
    except queue.Full:
        self.dropped += 1

def enqueue_critical(self, fn, *args, timeout=1.0, **kwargs):
    try:
        self._q.put((fn, args, kwargs), timeout=timeout)   # brief backpressure instead of silent loss
    except queue.Full:
        self.dropped_critical += 1
        logger.error("DbWriter full: dropped critical write %s", fn)
```

Use `enqueue_critical` for events, alerts and summaries; keep `enqueue` for best-effort writes. Raise `maxsize` if profiling shows sustained pressure. `flush()` and the draining `stop()` already exist; no pause event is needed. Expose queue depth and both counters on the health endpoint.

**Tests:** a burst of crossings is written in order; frame-loop latency under a held DB lock stays bounded; a full queue never silently drops an event (counter increments and an error is logged).

#### 3.2 P0-4: Safe restore

Reuse `BackupManager.restore_database` (it already takes a safety backup and runs `PRAGMA integrity_check`). Extend it to restore into a temp file and `os.replace` it in, then remove stale `-wal`/`-shm`. Since `DatabaseManager` opens a connection per operation, the real hazard is **in-flight operations**, so drain them:

```python
maintenance = threading.Event()
_active = 0
_cv = threading.Condition()

@app.before_request
def _enter():
    global _active
    if maintenance.is_set() and request.endpoint not in {"health", "static"}:
        return jsonify(error="maintenance in progress"), 503
    with _cv: _active += 1

@app.teardown_request
def _leave(exc):
    global _active
    with _cv:
        _active = max(0, _active - 1)
        _cv.notify_all()

def restore_backup_safely(backup_path):
    maintenance.set()
    try:
        with _cv:                                          # wait for in-flight requests (excluding this one)
            _cv.wait_for(lambda: _active <= 1, timeout=30)
        if is_multi_camera_mode():
            stream_manager.shutdown()                      # stops pipelines + writer (sets it to None)
        else:
            legacy_stop_all_workers()                      # VideoStreamManager has none today: add, or reject restore in legacy mode
        backup_manager.restore_database(backup_path)       # safety backup + verify + temp + os.replace
    finally:
        if is_multi_camera_mode():
            stream_manager.start()                         # recreates the writer; do NOT resume the old one
        maintenance.clear()
```

Notes: reject restore when `DATABASE_URL` is set and point to `pg_restore`; require a typed confirmation phrase; on Windows retry `os.replace` briefly and fail with a clear message if a handle is still open. If the replace fails, the live DB must be untouched.

**Tests:** restore with an active enqueuing thread; a corrupt backup leaves the live DB unchanged; an in-flight write started before restore completes before the swap.

---

### Phase 4 — Data model and state

#### 4.1 P0-2: Multi-site summaries and attendance

**Decision recorded:** attendance is global per `(employee_id, date)`; `site_id` is provenance.

Checklist (every item is required; the first draft covered only the ALTER):

- [ ] **Fresh DDL** (`db_manager.py` ~`:492-502`): `date TEXT NOT NULL, site_id TEXT NOT NULL DEFAULT 'local', ..., PRIMARY KEY (date, site_id)`.
- [ ] **Dedicated, idempotent migration** for existing databases (`_ensure_schema_migrations` can only add columns). Detect "already migrated" by checking for the `site_id` column.
- [ ] **Every `update_daily_summary` caller passes a site:** `occupancy_tracker.py` (~`:393`), `coordinator.py` (~`:83-90`), `reset_today_counts` (~`:1103-1106`), edge ingest (`app.py` ~`:2063-2071`), `edge_sync.build_sync_payload` (~`:79`).
- [ ] **Validate edge `date`** as ISO `YYYY-MM-DD`; reject payloads without a valid date and count them as `rejected`.
- [ ] **Attendance:** add `site_id` column; extend the `edge_sync` selection (~`:97-102`) to include `camera_id`/site; accept it in `app.py` ingest (~`:2032-2040`); keep dedupe by `(employee_id, date)` for the product rule; dedupe on read in `get_attendance_records` (~`:1213-1236`).
- [ ] **`reset_today_counts`:** decide global vs. per-site on the cloud; implement and document.
- [ ] **Aggregate helper** preserves the `get_daily_summary` dict keys (used by templates and KPIs, `app.py` ~`:2432`).
- [ ] **Edge site-local date (V-1):** edge sends `site_id` and its local date; the cloud never defaults edge payloads to server "today".

Migrations:

```sql
-- Postgres
ALTER TABLE occupancy_daily_summary ADD COLUMN IF NOT EXISTS site_id TEXT NOT NULL DEFAULT 'local';
ALTER TABLE occupancy_daily_summary DROP CONSTRAINT IF EXISTS occupancy_daily_summary_pkey;
ALTER TABLE occupancy_daily_summary ADD PRIMARY KEY (date, site_id);

-- SQLite (table rebuild; run in one transaction after a backup)
BEGIN;
CREATE TABLE occupancy_daily_summary_new (
    date TEXT NOT NULL,
    site_id TEXT NOT NULL DEFAULT 'local',
    /* ...copy the remaining existing columns... */
    PRIMARY KEY (date, site_id)
);
INSERT INTO occupancy_daily_summary_new (date, site_id /*, existing columns */)
    SELECT date, 'local' /*, existing columns */ FROM occupancy_daily_summary;
DROP TABLE occupancy_daily_summary;
ALTER TABLE occupancy_daily_summary_new RENAME TO occupancy_daily_summary;
COMMIT;
```

Global read. Sum entries/exits; sum occupancy only over fresh rows; label peak honestly (`MAX` is a lower bound on the true global peak, `SUM` an upper bound):

```sql
SELECT date,
       SUM(total_entries)                                            AS total_entries,
       SUM(total_exits)                                              AS total_exits,
       SUM(CASE WHEN updated_at >= :fresh_after THEN current_occupancy ELSE 0 END) AS current_occupancy,
       MAX(peak_occupancy)                                           AS peak_occupancy_lower_bound
FROM occupancy_daily_summary
WHERE date = :d
GROUP BY date;
```

(`updated_at` stands in for whatever freshness column exists; add one if not.)

**Rollout:** ship the migration plus a read path that works with one site; enable multi-site after the aggregate tests pass. Roll back by restoring the pre-migration backup.

**Tests:** two sites, one date → two rows plus the right aggregate; stale site excluded from live occupancy; bad date rejected; replay idempotent; single-site data unchanged by the migration; attendance from two sites shows once in the UI.

#### 4.2 P0-3: Restart continuity

First write the reproduction (scenario in `better.md`) as a failing test. Then:

1. **Checkpoint table** (written through the writer, debounced), per site and day:

```sql
CREATE TABLE IF NOT EXISTS occupancy_checkpoint (
    site_id TEXT NOT NULL, date TEXT NOT NULL,
    known_inside TEXT NOT NULL,        -- JSON list of employee ids
    unknown_inside INTEGER NOT NULL,
    last_event_id INTEGER,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (site_id, date)
);
```

2. **Reload in both places:** `OccupancyCoordinator.__init__` (~`coordinator.py:26-29`) **and** `OccupancyTracker.__init__` (~`occupancy_tracker.py:264-270`). Fixing only one still drifts.
3. **Idempotent re-entry:** an ENTRY for a recognized employee already in `known_inside` does not increment; the track is simply re-attached.
4. **Unknown people** cannot be matched across restarts (track ids reset), so keep a count and reconcile it against live tracks after N seconds, logging `occupancy reconciled: <old> -> <new>` for every correction.
5. Keep the summary seed only as a display fallback until the checkpoint loads. Preserve the existing `current_occupancy == known_inside + unknown_inside` invariant; do not introduce a second source of truth.

**Tests:** restart → re-detect an already-inside employee → exit, repeated over several cycles; unknown count converges after reconciliation; a stale checkpoint from a previous day is ignored.

---

### Phase 5 — Policy and cleanup

| Item     | Action                                                                                                                                                            |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P2-2     | `auto_collect_enabled: false`; UI/README note; retention job for auto-collected photos; move `add_gallery_embedding` off the inference thread.                    |
| P3-2     | Template label follows `recognition.backend`; verify the real `generate_password_hash` method, then fix `cloud_architecture.md` or pass `method="pbkdf2:sha256"`. |
| P3-3     | Land the missing tests listed in `better.md` (most arrive with their fixes).                                                                                      |
| P3-4     | Guard or move `employee_lookup.py`; archive experiments; document `yolo:` vs `inference:` precedence.                                                             |
| Features | Settings validator (pydantic) → `/ready` → retention job → edge-batch audit log → per-site dashboard filter.                                                      |

---

## Part 3 — Process

- **One issue per finding ID**, with owner, acceptance check and a link to the failing test.
- **Reference symbols, not line numbers**; pin a commit in both documents. When an item closes, move it to a `Resolved` section with the PR link.
- **Contract tests on both backends** catch the next translation-layer bug in CI.
- **Runtime invariants** (occupancy equals known + unknown, valid dates, bounded queue, no dropped critical writes) logged and exposed on the health endpoint.
- **Migrations as code:** versioned, idempotent, tested from the previous schema on both backends.
- **Guard rails against recurrence:** a pre-commit/CI check that rejects images, models and office documents outside an allowlist.
- **Ownership:** a named data-protection owner for face-data consent, retention and notification.
- **Re-review after Phase 4**, since the schema change touches every dashboard and report.

## Execution order

1. Phase 0: pin commit, clean tree, failing tests.
2. Phase 1: CI baseline → P1-3 → P1-2.
3. Phase 2: P0-1 → P1-1.
4. Phase 3: P2-1 → P0-4.
5. Phase 4: P0-2 → P0-3.
6. Phase 5: policy and cleanup.

## Definition of done

- [ ] CI is green on a clean tree, installs from `requirements-test.txt`, and the Postgres job runs rather than skips.
- [ ] Every P0/P1 `xfail` is green and the markers are removed.
- [ ] `git log --all -- face_database models/face_trainer.yml` is empty on the canonical remote; `scripts/seed_demo.py` works on a fresh clone.
- [ ] Postgres replay reports `inserted` then `skipped`; `update_daily_summary` and `register_employee` still work on Postgres.
- [ ] Alert previews still render after snapshot hardening; an overwrite attempt returns 409.
- [ ] A deactivated or demoted user loses access on their next request; self-demotion keeps the session.
- [ ] A restore under live writes completes cleanly; a bad backup leaves the live DB untouched; the legacy manager is handled.
- [ ] Two-site sync produces separate per-site rows and a correct global aggregate with the original dict shape.
- [ ] Restart cycles keep occupancy consistent in both the coordinator and the tracker.
- [ ] `better.md` has a `Resolved` section linking every closed PR.
