# VisionGuard AI: Gap Analysis & Action Plan

**Project**: `AI_Human_Recognition_System` (VisionGuard AI)
**Review date**: 2026-12-09
**Repo**: `D:\Apps\2019\visionguard-ai` (Git HEAD `af91bda`)
**Primary goal**: Automate door-camera person recognition for attendance, with other applications (occupancy, security alerts) built on the same pipeline.

---

## 1. Executive Summary

The core system works. In a clean `.venv` (Python 3.12.10) all files compile, the 9/9 occupancy tests pass, and every main Flask route returns `200`. YOLOv8n + ByteTrack tracking, LBPH face recognition with a quality gate and anti-spoofing, dual SQLite/PostgreSQL storage, RBAC, backups, and Docker/Render packaging are all in place.

What remains is **hardening, configuration and cleanup**, not new core features. Three themes:

1. **Data integrity**: edge sync duplicates data, the Postgres deployment writes to the wrong database, and a fresh checkout can produce attendance for people who do not exist.
2. **Security**: no CSRF, no login throttling, no Flask-level security headers, and `.env` is never loaded.
3. **Operability**: tuning values are hardcoded, paths are machine-specific, one dependency (`lap`) is missing, and there are almost no automated tests.

**Biggest unknown: recognition accuracy.** LBPH is a classical method. It works for small groups in controlled light, but at a real door (changing light, angles, masks, glasses) false matches and misses grow with headcount. Measure this in a pilot before investing in more features (see Section 6).

---

## 2. Priority Overview

| #   | Gap                                                                          | Priority | Needed for door-attendance pilot?     | Effort |
| --- | ---------------------------------------------------------------------------- | -------- | ------------------------------------- | ------ |
| 1   | Edge sync duplicates events/alerts; no employee/snapshot sync                | High     | Only if cloud or multi-site           | M      |
| 2   | Postgres vs SQLite split-brain in `VideoStreamManager`                       | High     | Only if using Postgres                | XS     |
| 3   | Web security gaps (CSRF, rate limit, headers, `.env`)                        | High     | **Yes** (once reachable on a network) | M      |
| 4   | `settings.yaml` not wired into `occupancy_tracker.py`; stale docs            | High     | **Yes** (door tuning)                 | M      |
| 5   | Hardcoded paths; fresh-checkout model/DB desync; stale demo creds            | Medium   | **Yes** (desync is a correctness bug) | S      |
| 6   | Missing `lap`; duplicate OpenCV packages; unpinned deps                      | Medium   | **Yes** (offline machines fail)       | XS     |
| 7   | Camera concurrency, fake camera list, Browser Cam not wired, `PORT` mismatch | Medium   | Partly                                | M      |
| 8   | Web/desktop parity and admin lifecycle gaps                                  | Medium   | No                                    | M-L    |
| 9   | Tests, CI, README, legacy code, committed artifacts                          | Low      | No (but protects every fix above)     | M      |

Effort key: XS under 30 min, S under half a day, M 1 to 2 days, L more than 2 days.

---

## 3. High Priority Items

### Gap 1: Edge sync creates duplicates and omits employees/snapshots

**Files**: `edge_sync.py`, `app.py:1421-1480` (`POST /api/edge/sync`)

**What is wrong**

- Every `--interval` (default 15 s), `edge_sync.py` sends up to 50 of today's `occupancy_events` and 25 `ACTIVE` `security_alerts`.
- `app.py:1431-1464` calls `db.record_occupancy_event()` and `db.record_security_alert()` unconditionally, with no idempotency key. Each cycle re-inserts the same rows, so counts, charts and alerts inflate quickly.
- `employees` rows, `face_database/` photos and `pending_snapshots/` images are never synced. The cloud dashboard will show no names or departments (so `attendance_rate` and joins break) and snapshot previews return `404`.

**What to use**: a stable per-row identity plus a database uniqueness constraint (`ON CONFLICT DO NOTHING`). Do not rely on the sync interval or "today" filters to avoid duplicates.

**How to fix**

1. Add `edge_site_id` and `edge_row_id` columns to `occupancy_events` and `security_alerts`, with a unique index:
   ```sql
   CREATE UNIQUE INDEX IF NOT EXISTS ux_events_edge
     ON occupancy_events (edge_site_id, edge_row_id);
   ```
2. In `edge_sync.py`, include `site_id` (from an env var such as `EDGE_SITE_ID`) and each row's local `id` in the payload.
3. In `/api/edge/sync`, insert with `ON CONFLICT (edge_site_id, edge_row_id) DO NOTHING`. SQLite supports the same syntax; the existing Postgres wrapper already translates `?` to `%s`.
4. Add a **cursor** on the edge: store the last synced row id in a small local file and send only newer rows. This cuts bandwidth and makes the dedup a safety net rather than the main mechanism.
5. Sync `employees` (id, name, department, schedule fields) as an upsert, keyed by employee id.
6. Decide on snapshots: either upload them to `/api/edge/snapshot` (multipart, same API key) or store them in object storage and save the URL. Until then, hide the preview button for alerts whose file is missing instead of returning `404`.

**Verify**: run `edge_sync.py` three cycles in a row against a test cloud DB and assert the row counts do not change after cycle 1.

---

### Gap 2: PostgreSQL vs SQLite split-brain

**Files**: `app.py:518-521`, `database/db_manager.py:259`

**What is wrong**
`VideoStreamManager` builds `OccupancyTracker(db_path=db.db_path, ...)`. In `DatabaseManager.__init__`, passing a `db_path` forces `database_url = ""`, so the tracker uses **SQLite** even when `DATABASE_URL` points at PostgreSQL. With the full `docker-compose.yml` stack, the web UI reads Postgres while the live camera writes to a local SQLite file. Dashboards look empty or stale and nobody gets an error.

**How to fix** (one line; confirm the attribute name `is_postgres` exists on your `DatabaseManager`)

```python
self._tracker = OccupancyTracker(
    db_path=None if db.is_postgres else db.db_path,
    capacity_limit=CAPACITY_LIMIT,
)
```

**Verify**: start with `DATABASE_URL` set, walk a test track across the lines, and confirm the new `occupancy_events` row appears in Postgres, not in `database/system.db`.

---

### Gap 3: Web security hardening

**Files**: `app.py`, `templates/*`, `requirements*.txt`, `.env.example`, `wsgi.py`, `edge_sync.py`

This system handles biometric data, so this gap matters more than it would for an ordinary dashboard.

#### 3a. No CSRF protection

- Templates check `{% if csrf_token is defined %}`, but nothing defines it. All state-changing POSTs (`/employees/add`, `/employees/<id>/delete`, `/system-health/users/create`, `/system-health/restore`, `/security-alerts/<id>/acknowledge`) are open to cross-site request forgery.
- **Use**: `Flask-WTF` (`CSRFProtect`).

```python
from flask_wtf.csrf import CSRFProtect
csrf = CSRFProtect(app)

@csrf.exempt            # authenticated by X-Edge-Api-Key instead
@app.post("/api/edge/sync")
def edge_sync(): ...
```

- Add `<meta name="csrf-token" content="{{ csrf_token() }}">` to the base template and have `static/js/app.js` send it as an `X-CSRFToken` header on every `fetch`/AJAX POST (Acknowledge/Dismiss, `analyze-frame`, face upload). Add `Flask-WTF` to both requirements files.

#### 3b. No login rate limiting

- `/login` accepts unlimited attempts.
- **Use**: `Flask-Limiter`.

```python
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
limiter = Limiter(get_remote_address, app=app, default_limits=[])

@limiter.limit("5 per minute; 30 per hour")
@app.post("/login")
def login(): ...
```

- Also add a per-account lockout (for example 5 failures locks for 10 minutes), recorded in `audit_logs`. The default in-memory storage is fine for a single process; use Redis if you run several workers.

#### 3c. Missing Flask-level security headers

- Headers exist only in `nginx.conf`, so Waitress (`run_web.ps1`) and Render serve none.

```python
@app.after_request
def set_security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    resp.headers.setdefault("Content-Security-Policy",
        "default-src 'self'; img-src 'self' data: blob:; "
        "script-src 'self' https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline'")
    return resp
```

- Adjust the CSP to whatever CDNs you really use (for example Chart.js). Test the camera pages, since `blob:` and `media-src` matter for Browser Cam.

#### 3d. `.env` is never loaded, and the sample breaks local HTTP

- Nothing parses `.env`. Also `.env.example` sets `SESSION_COOKIE_SECURE=1` and `FORCE_HTTPS=1`, so copying it as-is makes sessions fail on `http://127.0.0.1:5000`.
- **Use**: `python-dotenv`. Call `load_dotenv()` at the top of `app.py`, `wsgi.py` and `edge_sync.py`.
- Split the sample into `.env.local.example` (HTTP-safe: secure cookies off) and `.env.production.example` (secure cookies and HTTPS on).

**Verify**: a POST without a token returns `400`; the sixth bad login in a minute returns `429`; `curl -I` shows the headers when running behind Waitress without nginx.

---

### Gap 4: Configuration drift

**Files**: `config/settings.yaml`, `occupancy_tracker.py`, `deployment_guide.md`

**What is wrong**

- `occupancy_tracker.py` never calls `load_settings()`. These are hardcoded, so editing `settings.yaml` does nothing:
  - YOLO: `conf=0.35`, `iou=0.5`, `imgsz=480`
  - Lines: `0.42`, `0.58`; `hysteresis_px=6`; `min_displacement_px=4`; `crossing_cooldown_seconds=2.0`
  - Recognition: `150.0`, `105.0`, vote threshold `2`, max attempts `15`; low-light luma `75.0`
  - `capacity_warning_ratio=0.8`
- `deployment_guide.md` lists stale quality limits (`60px`, blur `45.0`, luma `35-230`). The code enforces `48px`, `30.0`, `15.0-235.0`.

**Why it matters for a door**: camera height, angle and lighting differ at every door. Line positions, thresholds and cooldowns are exactly what you will tune, and today that means editing source.

**How to fix**

1. In `OccupancyTracker.__init__`, load settings and fall back to the current constants:
   ```python
   cfg = load_settings().get("tracking", {})
   self.entry_ratio = cfg.get("entry_line_ratio", 0.42)
   self.exit_ratio = cfg.get("exit_line_ratio", 0.58)
   self.hysteresis_px = cfg.get("hysteresis_px", 6)
   # ...same pattern for the other values
   ```
2. Group keys in `settings.yaml` by section (`yolo`, `tracking`, `recognition`, `capacity`) and add a comment for each one's unit and safe range.
3. Log the effective values at startup so a tuning session is traceable.
4. Update `deployment_guide.md` to the real quality limits (or better, generate that table from `face_quality.py` constants).

**Verify**: change `hysteresis_px` in YAML, restart, confirm the startup log and behavior change; existing 9 tests should still pass.

---

## 4. Medium Priority Items

### Gap 5: Hardcoded paths and fresh-checkout desync

**What is wrong**

- `run_production.ps1:7` hardcodes `C:\Users\HP\Desktop\Amsalu\AI_Human_Recognition_System`.
  **Fix**: `$ProjectRoot = $PSScriptRoot` (or `Split-Path -Parent $MyInvocation.MyCommand.Path` for older PowerShell).
- `config/Ultralytics/settings.json` stores `C:\Users\datasets`, `C:\Users\HP\weights`, `C:\Users\HP\runs`.
  **Fix**: delete it from Git, add to `.gitignore`, and let Ultralytics regenerate it (or set relative paths).
- **Model/DB desync (correctness bug).** `database/*.db` is gitignored, but `models/face_trainer.yml`, `models/label_map.json` (`{"0": "Emp001"}`) and `face_database/Emp001/` are committed. On a fresh clone LBPH can match label `0` to `Emp001` while `db.get_employee("Emp001")` is `None`, so you can get recognition and attendance activity for a person who has no record.
  **Fix** (do both):
  1. Guard at recognition time: after mapping a label to an employee id, call `db.get_employee(emp_id)`; if it returns `None`, treat the result as `UNKNOWN` and log a warning.
  2. Stop committing the trained model and sample faces. Add `models/face_trainer.yml`, `models/label_map.json` and `face_database/` to `.gitignore`, and provide a `scripts/seed_demo.py` that creates the demo employee and retrains.
- `presentation_notes.md` and `remote_access_guide.md` list demo credentials (`sysadmin` / `VisionGuard#2026`, `sec_officer`, `viewer_user`) and 10 pre-seeded employees that do not exist on a fresh checkout. **Fix**: remove credentials from docs (they also contradict the "zero hardcoded credentials" design); describe the `/setup` flow instead, or have the seed script create demo users with random passwords printed once.

### Gap 6: Dependencies

- **Add `lap>=0.5.12` to `requirements.txt` and `requirements-cloud.txt`.** Without it, Ultralytics auto-installs it on the first tracked frame (about 60 s) and fails on offline machines.
- **Duplicate OpenCV**: `ultralytics` pulls in `opencv-python` alongside `opencv-contrib-python`. You need the **contrib** build because LBPH lives in `cv2.face`. Keep one package:
  ```powershell
  pip uninstall -y opencv-python
  pip install --force-reinstall --no-deps opencv-contrib-python==<your pinned version>
  ```
  Put this in `installer.ps1`. For the cloud/server image, prefer `opencv-contrib-python-headless`.
- **Pin versions.** Replace open `>=` ranges with exact versions generated by `pip freeze` into `requirements.lock` (or use `pip-tools`/`uv`). Use the lock file in `Dockerfile` and `installer.ps1`.

### Gap 7: Camera concurrency and wiring

- **Single shared `_cap`/`_tracker`** (`app.py:620-664`): several viewers or `?camera=0` vs `?camera=1` fight over one handle. **Fix**: one background capture thread per camera that keeps the latest processed JPEG in memory; each `/video_feed` client just reads that buffer. This also keeps tracking at full rate regardless of viewer count.
- **Fake camera list** (`app.py:580-593`): returns two hardcoded entries, both `online=True` when simulation fallback is on. **Fix**: probe indices 0 to N with `cv2.VideoCapture(i)` (cache the result for a few seconds) and label simulated sources clearly.
- **Browser Cam** (`static/js/app.js:630-658`): `getUserMedia` is preview-only; frames never reach `POST /api/recognition/analyze-frame`, and in `CLOUD_DASHBOARD_ONLY=1` that endpoint returns `503`. **Fix**: either capture frames to a canvas and POST them every 300 to 500 ms (only where a tracker is available), or relabel the button "Preview only" so users are not misled.
- **`PORT` mismatch** (`app.py:355`): `_get_network_status()` reads `FLASK_PORT` only; `wsgi.py:20` reads `PORT` or `FLASK_PORT`. **Fix**: one shared helper `get_port()` used by both.

### Gap 8: Feature parity and admin lifecycle

| Missing in web                       | Exists in                                         | What to add                                                               |
| ------------------------------------ | ------------------------------------------------- | ------------------------------------------------------------------------- |
| Live refresh of KPIs/charts          | n/a                                               | Poll a JSON endpoint every 5 to 10 s (simple), or SSE if you want push    |
| Reset daily occupancy counts         | `main.py` (`tracker.reset_counts()`)              | Admin-only POST, audit-logged, with confirmation                          |
| Review/resolve `pending_snapshots`   | `db_manager.py`, `reports/security_alerts_gui.py` | List page + resolve action calling `resolve_pending_snapshot()`           |
| Manual LBPH retrain                  | training script                                   | Admin button that runs training in a background thread and reports status |
| Browser-webcam enrollment photos     | desktop `capture_face.py`                         | Capture in browser, then POST through the same quality gate               |
| User role edit / deactivate / delete | n/a (only create + reset password)                | Admin actions; block deleting or demoting the last Administrator          |

Also:

- **PostgreSQL restore** is refused in the web UI (`backup_manager.py:198-202`). Document it as a manual `pg_restore` procedure, or implement it behind a maintenance-mode flag.
- **Employee deletion orphans history** (`app.py:1183` hard-deletes). **Fix**: soft-delete (`is_active=0`, `deleted_at`) so `attendance` and `occupancy_events` keep their meaning, and offer a separate, audited "purge" for privacy-erasure requests.

---

## 5. Low Priority: Testing and Hygiene

**Tests (`pytest`)** add them in this order, since they protect the fixes above:

1. Flask routes and RBAC (each role vs each route: `200`/`302`/`403`)
2. `/api/edge/sync` (`401` without key; idempotent when sent twice)
3. `face_quality.py` thresholds and `anti_spoofing.py` on known samples
4. `backup_manager.py` (backup, integrity check, restore round-trip on SQLite)
5. Postgres SQL translation (`?`, `AUTOINCREMENT`, `RETURNING id`) as pure-function tests that need no live Postgres

**CI**: a `.github/workflows/ci.yml` that installs from the lock file, runs `python -m compileall`, `pytest`, and `ruff`.

**Docs**: add a root `README.md` covering architecture, quick start (local HTTP), production start, env vars, and entry points (`app.py`, `main.py`, `edge_sync.py`).

**Code hygiene**

- Two `SimulatedCamera` copies (`app.py:419-486`, `main.py:76-137`): move to a shared module, for example `utils/simulated_camera.py`.
- Legacy scripts with hardcoded `"Emp001"` or duplicate `mark_attendance()` SQL (`real_time_recognition.py`, `test_face_detector.py`, `face_recognition_test.py`): delete, or move to `legacy/` with a note.
- Tracked runtime artifacts (70+ snapshots in `reports/pending_snapshots/`, 20+ `.txt` logs, `final_demo_report.pdf`, `project_summary.docx`): `git rm --cached`, add to `.gitignore`. Since these are images of people, also consider scrubbing them from history before sharing the repo.

---

## 6. Recognition Accuracy and Compliance

### Accuracy

- LBPH degrades with lighting, pose and group size. Treat the current recognizer as **pilot-grade**.
- **Pilot plan**: enroll 5 to 10 people with 5 to 10 quality-gated photos each, run for one to two weeks at the real door, and log (a) missed recognitions, (b) wrong identities, (c) `UNKNOWN` rate by time of day. A wrong identity is far worse than a miss for attendance, so tighten the confidence threshold until wrong matches are near zero.
- **If results fall short**: replace LBPH with an embedding model (InsightFace/ArcFace via `insightface` or ONNX Runtime) and compare cosine distance against stored embeddings. Keep the existing quality gate, anti-spoofing, voting and database layers; only the "face to identity" step changes.
- Passive anti-spoofing (sharpness, FFT, glare, motion) is a useful screen but is not strong against good screen or print replays. Do not treat it as sufficient for access control.

### Privacy and compliance

Face images and templates are biometric data. Before real rollout, settle: written consent from enrolled people, a stated purpose limited to attendance, a retention period (and deletion on departure), access limited to the RBAC roles, encrypted backups, and the data-protection rules that apply where you deploy. Check local law and company policy; this review is not legal advice.

---

## 7. What to Use: Quick Reference

| Need                             | Use                                                             | Where                               |
| -------------------------------- | --------------------------------------------------------------- | ----------------------------------- |
| CSRF protection                  | `Flask-WTF` (`CSRFProtect`)                                     | `app.py`, base template, `app.js`   |
| Login throttling                 | `Flask-Limiter` (Redis if multi-worker)                         | `/login`                            |
| Security headers                 | `@app.after_request` hook                                       | `app.py`                            |
| Load `.env`                      | `python-dotenv`                                                 | `app.py`, `wsgi.py`, `edge_sync.py` |
| ByteTrack dependency             | `lap>=0.5.12`                                                   | both requirements files             |
| OpenCV                           | `opencv-contrib-python` only (headless on servers)              | `installer.ps1`, Dockerfile         |
| Reproducible installs            | `requirements.lock` (`pip freeze`, `pip-tools` or `uv`)         | repo root                           |
| Idempotent sync                  | unique `(edge_site_id, edge_row_id)` + `ON CONFLICT DO NOTHING` | DB schema, `/api/edge/sync`         |
| Tuning values                    | `config/settings.yaml` via `load_settings()`                    | `occupancy_tracker.py`              |
| Tests / CI                       | `pytest`, `ruff`, GitHub Actions                                | `tests/`, `.github/workflows/`      |
| Stronger recognition (if needed) | InsightFace / ArcFace embeddings                                | replaces LBPH step only             |

---

## 8. Recommended Execution Order

**Phase 1: Quick wins (about half a day)**

1. Postgres split-brain one-liner (Gap 2)
2. Add `lap`; fix OpenCV duplication (Gap 6)
3. `$ProjectRoot = $PSScriptRoot`; fix `PORT` helper (Gaps 5, 7)
4. Unknown-employee guard in recognition (Gap 5)

**Phase 2: Pilot-ready (about 2 to 3 days)** 5. Wire `settings.yaml` into the tracker (Gap 4) 6. CSRF, rate limiting, headers, `python-dotenv` (Gap 3) 7. Remove committed model/faces/credentials from docs; add seed script (Gap 5) 8. Start the 5 to 10 person door pilot (Section 6)

**Phase 3: Cloud / multi-site (only if needed)** 9. Edge sync dedup, employee sync, snapshot handling (Gap 1) 10. Per-camera capture thread; real camera probing (Gap 7)

**Phase 4: Maturity** 11. pytest suite and CI (Gap 9), then web parity features and soft-delete (Gap 8) 12. Replace LBPH with embeddings if pilot data shows accuracy problems

---

## 9. Done Criteria Checklist

- [x] `DATABASE_URL` set: tracker & multi-camera `DbWriter` receive `db_path=None if db.is_postgres else db.db_path` (no SQLite split-brain)
- [x] Three consecutive edge syncs add zero duplicate rows (verified by `test_edge_sync_idempotency_across_repeated_cycles`)
- [x] POST without CSRF token returns `400`; 6th bad login in a minute returns `429` (verified by `test_security_headers_and_csrf_enforcement` & `test_login_rate_limiting_and_rbac`)
- [x] `curl -I` / HTTP response shows security headers without nginx (verified in `pytest`)
- [x] `.env` values loaded via `python-dotenv` (`load_env()`), with `.env.local.example` safe for local HTTP
- [x] Changing `settings.yaml` changes tracker behavior; effective values logged at startup (verified in `test_occupancy_tracker_reads_settings_and_guards_unknown_employee`)
- [x] Fresh clone: no recognized identity without an active matching employee record (verified in `test_occupancy_tracker_reads_settings_and_guards_unknown_employee`)
- [x] `lap>=0.5.12` added to `requirements.txt` and pinned in `requirements.lock` (duplicate `opencv-python` removed)
- [x] `run_production.ps1` uses `$PSScriptRoot` (works from any folder)
- [x] Automatic face capture + end-of-capture name assignment implemented in Web UI (`/employees` **Auto Capture & Name**, `/security-alerts` **Assign Name**) and CLI (`registration/capture_face.py --auto`)
- [ ] Pilot report: wrong-identity rate near zero at chosen threshold (requires 1–2 week physical door pilot)
- [ ] Consent, retention and access policy documented (organizational sign-off required)
