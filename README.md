# VisionGuard AI (`AI_Human_Recognition_System`)

Real-time door-camera person tracking, low-light facial recognition, automated attendance logging, occupancy flow monitoring, and security alerting.

## Architecture Overview

- **AI Vision Pipeline (`occupancy_tracker.py`)**: YOLOv8n (`yolov8n.pt`) + ByteTrack tracking, IoU fallback recovery, dual horizontal Entry/Exit boundary crossing with hysteresis/cooldown, CLAHE + gamma LBPH face recognition with multi-frame voting, biometric enrollment quality checks (`models/recognition/face_quality.py`), and passive anti-spoofing (`models/recognition/anti_spoofing.py`).
- **Storage Layer (`database/db_manager.py`, `database/backup_manager.py`)**: Dual-backend `DatabaseManager` using SQLite (WAL mode) locally or PostgreSQL (`DATABASE_URL`), plus `BackupScheduler` and `database/migrate_sqlite_to_postgres.py`.
- **Web Console (`app.py`, `wsgi.py`)**: Flask + Waitress WSGI + Bootstrap 5 console with `/setup` provisioning, RBAC (`Administrator`, `Security Officer`, `Viewer`), CSRF protection, login rate limiting, security headers, live MJPEG `/video_feed`, **Auto Face Capture & Enrollment**, Excel/CSV exports, and `/api/edge/sync`.
- **Desktop & Edge Tools**: Tkinter console (`main.py`), CLI/auto face capture (`registration/capture_face.py --auto`), and incremental HTTPS edge sync (`edge_sync.py`).

## Quick Start (Local HTTP)

1. **Create & activate virtual environment, then install dependencies**:
   ```powershell
   .\installer.ps1 -UseVenv
   ```
   Or manually:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.lock
   ```
2. **Optional environment configuration**:
   Copy `.env.local.example` to `.env` for local HTTP (`FORCE_HTTPS=0`, `SESSION_COOKIE_SECURE=0`).
3. **Start the Web Console**:
   ```powershell
   .\run_web.ps1 -BindHost 127.0.0.1 -Port 5000
   ```
   Open `http://127.0.0.1:5000` — on first run you will be routed to `/setup` to create your Administrator account.
4. **Automatic Face Capture & Enrollment**:
   - **Web UI**: Navigate to **Employee Management** -> click **Auto Capture & Name**, capture faces automatically from the server camera or browser webcam, then enter the person's Full Name at the end to save and retrain LBPH.
   - **CLI**: Run `python registration/capture_face.py --auto` and enter the person's name when capture completes.

## Other Entry Points

- **Desktop Tkinter App**: `.\run_production.ps1` (or `python main.py`)
- **Edge-to-Cloud Sync**: `python edge_sync.py --cloud-url https://<cloud-host> --api-key <key> --interval 15`
- **Production Cloud Deployment**: See [free_cloud_deployment_guide.md](free_cloud_deployment_guide.md) and [cloud_deployment_guide.md](cloud_deployment_guide.md).

## Data Model & Privacy Notes

- **Multi-site**: `occupancy_daily_summary` stores one row per `(date, site_id)`; the dashboard reads a global aggregate. `attendance` stays global per `(employee_id, date)` and carries `site_id` only as provenance. A cloud "reset counts" is global for the date; an edge/local reset is scoped to its own site.
- **Restart continuity**: occupancy identity sets are persisted in `occupancy_checkpoint` and reloaded on startup; re-detecting an already-inside employee does not increment the counters.
- **Face auto-collection** (`recognition.auto_collect_enabled`) is **off by default**. Enable it explicitly only with a consent/retention policy; captured photos are written under `captured_photos/`.
- **Biometrics**: `face_database/`, `models/face_trainer.yml`, and `models/label_map.json` are runtime artifacts and are ignored by git. A fresh clone must re-enroll faces and retrain LBPH before recognition works.

## Running Tests & Linting

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe test_occupancy_system.py
.\.venv\Scripts\python.exe -m ruff check .
```

PostgreSQL contract tests run when `DATABASE_URL_TEST` is set (CI provides a service container):

```powershell
$env:DATABASE_URL_TEST = "postgresql://postgres:test@localhost:5432/vg_test"
.\.venv\Scripts\python.exe -m pytest -q tests/test_postgres_contract.py
```
