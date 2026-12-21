# VisionGuard AI (`AI_Human_Recognition_System`)

Real-time multi-camera person detection and tracking, low-light / staged facial recognition, automated attendance logging, occupancy flow monitoring, and security alerting.

---

## Tech Stack & Architecture

- **AI Vision & Tracking (`occupancy_tracker.py`, `inference/engine.py`, `inference/device.py`, `inference/recognition_voter.py`)**:
  - **YOLOv8n** (`yolov8n.pt`, Ultralytics) + **ByteTrack** (`lap`) with IoU fallback recovery.
  - Automatic GPU/CUDA selection (`inference.device: "auto"`, FP16 `half_precision: true` on CUDA with safe CPU fallback).
  - Configurable Entry/Exit boundary crossing (`tracking.flow_counting_enabled`, toggleable at runtime in the UI or via `/api/settings/flow-counting`) with hysteresis and cooldown.
- **Multi-Camera Engine (`camera_engine/`)**:
  - `MultiCameraManager`, `CameraReader`, `CameraPipeline`, and `OccupancyCoordinator` run enabled cameras concurrently in background threads at server boot.
  - Protected by a single-process camera lock (`runtime/cameras.lock`).
  - Supports USB webcams, RTSP streams, local/uploaded video replay (`/api/videos/import`), and automatic `SimulatedCamera` fallback (`utils/simulated_camera.py`) when hardware cameras are unavailable.
- **Staged Face Recognition (`inference/face_recognizer.py`, `models/recognition/`)**:
  - **Stage B (default in `config/settings.yaml`)**: OpenCV **YuNet** face detector + **SFace** ONNX embeddings (`models/onnx/face_detection_yunet_2023mar.onnx`, `models/onnx/face_recognition_sface_2021dec.onnx`).
  - **Stage A (always-available fallback)**: Haar cascade + CLAHE + low-light gamma boost + OpenCV **LBPH** (`models/face_trainer.yml`, `models/label_map.json`).
  - **Stage C (optional)**: ONNX Runtime GPU/CPU embeddings (`arcface_onnx`, via `requirements-onnx-gpu.txt`).
  - Includes biometric enrollment quality checks (`models/recognition/face_quality.py`), passive anti-spoofing (`models/recognition/anti_spoofing.py`), multi-frame voting, and opt-in verified auto-collection.
- **Storage & Automated Backups (`database/`)**:
  - Dual-backend `DatabaseManager` (`database/db_manager.py`, backed by domain mixins in `database/repositories/`): **SQLite** (WAL mode, `database/system.db`) for local deployments or **PostgreSQL** (`DATABASE_URL`).
  - Serialized `DbWriter` (`database/db_writer.py`), `BackupScheduler` (`database/backup_manager.py` with scheduled restore drills via `BACKUP_DRILL_INTERVAL_HOURS`), CLI backup/restore/drill (`backup_restore.ps1`), and SQLite-to-PostgreSQL migration (`database/migrate_sqlite_to_postgres.py`).
- **Web Console (`app.py`, `blueprints/`, `wsgi.py`)**:
  - **Flask** + **Waitress WSGI** (24 threads default) + **Bootstrap 5** UI, modularized across `blueprints/{auth,employees,cameras,alerts,system}.py`.
  - First-run `/setup` admin provisioning, RBAC (`Administrator`, `Security Officer`, `Viewer`), CSRF protection (`Flask-WTF`), login rate limiting (`Flask-Limiter` with `TRUSTED_PROXY_COUNT`), and security headers.
  - Live MJPEG stream (`/video_feed`), per-camera snapshots (`/api/cameras/<camera_id>/snapshot.jpg`), live telemetry (`/api/live-status`, `/api/live-telemetry`, `/api/health/gpu`), **Auto Face Capture & Enrollment**, video face extraction, security alert snapshot clustering (`utils/snapshot_clusters.py`), Excel attendance export (`/attendance/export/excel`), and edge-to-cloud sync endpoints (`/api/edge/sync`, `/api/edge/snapshot`).
- **Desktop & Edge Entry Points**:
  - **Desktop Tkinter Console**: `main.py` / `run_production.ps1`.
  - **CLI Face Capture**: `registration/capture_face.py --auto`.
  - **Edge-to-Cloud Sync Client**: `edge_sync.py`.

---

## Verified Local Runtime Environment

- **Python**: `3.12` in `.venv` (`.venv\Scripts\python.exe`)
- **Inference / Compute** (verified via `tools/gpu_check.py` -> `runtime/compute.json`):
  - PyTorch CUDA (`2.11.0+cu128`, CUDA `12.8`) with FP16 enabled when an NVIDIA GPU is present, or automatic CPU fallback.
  - OpenCV (`opencv-contrib-python>=4.10.0`) with `cv2.face` (LBPH), `FaceDetectorYN` (YuNet), and `FaceRecognizerSF` (SFace).
- **WSGI Server**: Waitress (`waitress>=3.0.0`) on port `5000` (24 threads).

---

## Installation & Setup

### Option 1: Automated Windows Installer (Recommended)

Installs a standalone Python 3.12 `.venv`, detects NVIDIA GPU via `nvidia-smi`, installs CUDA PyTorch wheels (`cu128` -> `cu126` -> `cu124` with CPU fallback), installs dependencies, runs `tools/gpu_check.py` warmup (`runtime/compute.json`), and updates `requirements-gpu.lock`:

```powershell
.\installer.ps1 -UseVenv
```

Useful installer flags:
- `-ComputeMode Auto|Cuda|Cpu` (defaults to `Auto`)
- `-RecreateVenv` to rebuild `.venv` from scratch
- `-SkipWarmup` to skip the initial YOLO warmup check
- `-BootstrapAdminUser <user> -BootstrapAdminPassword <pass>` for non-interactive admin creation

### Option 2: Manual Virtual Environment Setup

For local GPU (Windows CUDA 12.8 lock):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-gpu.lock
```

For CPU / Cloud-only (no CUDA / PyTorch):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-cloud.lock
```

Or install base dependencies directly (`pip install -r requirements.txt`).

Optional extras:
- NVIDIA GPU telemetry (`nvidia-ml-py`): `pip install -r requirements-gpu.txt`
- ONNX Runtime GPU (`onnxruntime-gpu`): `pip install -r requirements-onnx-gpu.txt`
- Cloud-only dashboard without PyTorch/YOLO: `pip install -r requirements-cloud.txt`

### Download & Verify Face ONNX Models (Stage B YuNet + SFace)

Ensure `models/onnx/face_detection_yunet_2023mar.onnx` and `models/onnx/face_recognition_sface_2021dec.onnx` are present and loadable:

```powershell
.\.venv\Scripts\python.exe tools\download_face_models.py
```

### Verify GPU / CUDA & OpenCV Readiness

```powershell
.\.venv\Scripts\python.exe tools\gpu_check.py
```

Add `--require-cuda` to fail if CUDA is unavailable, or `--device cpu` to test CPU mode. Results are saved to `runtime/compute.json`.

### Environment Configuration (`.env`)

Copy the appropriate template to `.env` before running (never commit `.env`):
- **Local HTTP (`http://127.0.0.1:5000`)**: Copy `.env.local.example` to `.env` (`FORCE_HTTPS=0`, `SESSION_COOKIE_SECURE=0`, `CLOUD_DASHBOARD_ONLY=0`, blank `DATABASE_URL` for SQLite WAL). Note that `run_local.ps1` copies `.env.local.example` to `.env` automatically if `.env` does not exist.
- **GPU Docker**: `.env.gpu.example` (copied to `.env.gpu` by `deploy_gpu.ps1` / `deploy_gpu.sh`).
- **Production HTTPS / PostgreSQL**: `.env.production.example`.

---

## How to Start the Application

### 0. One-Click Windows Setup & Launcher (`.bat`)

Double-click **`start_visionguard.bat`** (or run `start_visionguard.bat` from Command Prompt / PowerShell) on any Windows 10/11 PC:

```bat
start_visionguard.bat
```

On first run, it automatically provisions Python 3.12 (via `uv` / `winget` if needed) and `.venv`, detects an NVIDIA GPU via `nvidia-smi` to install CUDA PyTorch + `onnxruntime-gpu` (or falls back cleanly to CPU), installs `opencv-contrib-python`, downloads the YuNet/SFace ONNX models and `yolov8n.pt`, generates `.env` with a unique `FLASK_SECRET_KEY`, starts the server, and opens `http://127.0.0.1:5000` once `/health` is ready. Optional flags: `--setup` (rebuild `.venv`), `--cuda`, `--cpu`, `--port <N>`, `--no-browser`.

### 1. Unified Local Server (Recommended — Web Console + Multi-Camera + GPU/CPU AI)

```powershell
.\run_local.ps1
```

What `run_local.ps1` does:
1. Creates local writable directories (`config/temp`, `config/torchinductor`, `database/backups`, `reports/pending_snapshots`, `face_database`, `runtime`, `logs`).
2. Copies `.env.local.example` to `.env` if `.env` is missing.
3. Sets `CLOUD_DASHBOARD_ONLY=0`, `MULTI_CAMERA_ENABLED=1`, `PORT=5000`, `WAITRESS_THREADS=24`, and `OCCUPANCY_DB_PATH=database\system.db`.
4. Starts `wsgi.py` with `.venv\Scripts\python.exe` serving Waitress on `http://0.0.0.0:5000` (open `http://127.0.0.1:5000`).

Optional `run_local.ps1` switches:
- `.\run_local.ps1 -OpenBrowser` — opens `http://127.0.0.1:5000` automatically after 3 seconds.
- `.\run_local.ps1 -BindHost 127.0.0.1 -Port 5000 -Threads 24` — customize bind address, port, or Waitress threads.
- `.\run_local.ps1 -InstallScheduledTask` / `-UninstallScheduledTask` — register or remove a Windows Scheduled Task (`VisionGuardAI_LocalServer`) to auto-start at logon.

### 2. Multi-Device LAN Web Server

```powershell
.\run_web.ps1 -BindHost 0.0.0.0 -Port 5000
```

Displays active IPv4 LAN URLs and checks Windows Firewall rules. To diagnose LAN connectivity or configure the firewall rule (run PowerShell as Administrator for `-FixFirewall`):

```powershell
.\network_diagnostics.ps1
.\network_diagnostics.ps1 -FixFirewall
```

### 3. Direct WSGI Launch

```powershell
.\.venv\Scripts\python.exe wsgi.py
```

### 4. Desktop Tkinter Application

```powershell
.\run_production.ps1
```

Supports `-ValidateOnly` (pre-flight DB, backup, model, and OpenCV checks without launching the GUI) and `-AutoCloseSeconds <N>`. You can also launch directly with `.\.venv\Scripts\python.exe main.py`.

### 5. Docker & GPU Container Deployment

**GPU Docker on Windows (Docker Desktop + WSL2 NVIDIA GPU):**

```powershell
.\deploy_gpu.ps1
```

Useful `deploy_gpu.ps1` flags:
- `-Build` — rebuild `Dockerfile.gpu`
- `-Postgres` — start with the optional `postgres` compose profile
- `-VerifyGpu` — run `tools/gpu_check.py --require-cuda` and check ONNX Runtime providers inside the container
- `-Logs` / `-Stop` — tail container logs or stop the stack

On Linux GPU hosts, use `./deploy_gpu.sh` (with `docker-compose.gpu.yml`).

**Standard Docker Compose (Web + PostgreSQL + Nginx TLS):**

```powershell
docker compose up -d --build
```

---

## First-Run Setup & Face Enrollment

1. Open `http://127.0.0.1:5000` in your browser. On first run (when no users exist), you are redirected to `/setup` to create the initial **Administrator** account.
   - Alternatively, set `BOOTSTRAP_ADMIN_USERNAME` and `BOOTSTRAP_ADMIN_PASSWORD` in `.env`, or run `.\.venv\Scripts\python.exe scripts\seed_demo.py` (prints generated passwords once to stdout).
2. **Enroll Faces**:
   - **Web UI**: Go to **Employee Management** (`/employees`) -> click **Auto Capture & Name** (live camera or browser webcam), upload face photos, or extract faces from a video (`/api/employees/extract-faces-from-video`), then save to train/re-embed.
   - **CLI**: Run `.\.venv\Scripts\python.exe registration\capture_face.py --auto` and enter the person's full name when capture completes.

---

## Configuration (`config/settings.yaml`)

Key sections in [config/settings.yaml](config/settings.yaml):
- `runtime`: `multi_camera_enabled` (`true`), `waitress_threads` (`24`).
- `inference`: `device` (`"auto"` | `"cuda:0"` | `"cpu"`), `half_precision` (`true`), `imgsz` (`480`), `conf` (`0.35`), `iou` (`0.50`), `target_fps_per_camera` (`15`).
- `cameras`: List of camera definitions (`cam_0` USB index `0` enabled by default with `enable_simulated_fallback: true`; `cam_1` RTSP `${CAM1_RTSP_URL}` and `cam_test` video replay disabled by default).
- `tracking`: `flow_counting_enabled` (`false` by default; toggleable in UI), `entry_line_ratio`, `exit_line_ratio`, `hysteresis_px`, `min_displacement_px`, `crossing_cooldown_sec`.
- `recognition`: `backend` (`"sface"` | `"lbph"` | `"arcface_onnx"`), `similarity_threshold` (`0.38`), `margin_threshold` (`0.05`), `vote_threshold` (`2`), `max_face_attempts` (`15`), CLAHE/low-light gamma settings, and `auto_collect_enabled` (`false` by default).
- `attendance`, `capacity`, `security`, `backup`: Work start/late thresholds, capacity limit/warning ratio, unknown visitor snapshot capture, and automatic backup cadence.

---

## Operations, Diagnostics & Maintenance

- **Health Endpoints**:
  - `GET /health` — application & database health check.
  - `GET /api/health/gpu` — compute device, CUDA/VRAM telemetry, and `runtime/compute.json` status.
- **Database Backup & Restore (`backup_restore.ps1`)**:
  Backups bundle the SQL database together with `face_database/` and LBPH artifacts into `.zip` archives (with optional `BACKUP_ENCRYPTION_KEY` Fernet encryption at rest):
  ```powershell
  .\backup_restore.ps1 -Action Backup
  .\backup_restore.ps1 -Action List
  .\backup_restore.ps1 -Action Verify -BackupFile .\database\backups\<backup_file>.zip
  .\backup_restore.ps1 -Action Drill
  .\backup_restore.ps1 -Action Restore -BackupFile .\database\backups\<backup_file>.zip
  ```
- **SQLite to PostgreSQL Migration**:
  ```powershell
  .\.venv\Scripts\python.exe database\migrate_sqlite_to_postgres.py
  ```
- **Edge-to-Cloud Incremental Sync (`edge_sync.py`)**:
  Configure `CLOUD_APP_URL`, `EDGE_API_KEY`, and `EDGE_SITE_ID` in `.env`, then run:
  ```powershell
  .\.venv\Scripts\python.exe edge_sync.py --interval 15
  ```
- **Benchmarks & Validation Tools**:
  - `.\.venv\Scripts\python.exe validate_live_camera.py` — validates camera initialization, recognition, unknown alerts, and occupancy/attendance logging.
  - `.\.venv\Scripts\python.exe tools\benchmark_inference.py` — measures YOLOv8 CPU vs CUDA frame latency, FPS, CPU %, and VRAM.
  - `.\.venv\Scripts\python.exe tools\benchmark_pipeline.py` — benchmarks multi-camera `MultiCameraManager` throughput.
  - `.\.venv\Scripts\python.exe tools\eval_recognition.py --sweep` — evaluates recognition accuracy, FAR/FRR/EER threshold sweeps, and optional `--metadata-csv` subgroup metrics on a labeled test image directory.

---

## Running Tests & Linting

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe test_occupancy_system.py
.\.venv\Scripts\python.exe -m ruff check .
```

PostgreSQL contract tests run when `DATABASE_URL_TEST` is set:

```powershell
$env:DATABASE_URL_TEST = "postgresql://postgres:test@localhost:5432/vg_test"
.\.venv\Scripts\python.exe -m pytest -q tests/test_postgres_contract.py
```

---

## Data Model, Privacy & Additional Docs

- **Multi-site**: `occupancy_daily_summary` stores one row per `(date, site_id)`; the dashboard reads a global aggregate. `attendance` stays global per `(employee_id, date)` and carries `site_id` as provenance. A cloud reset clears counts globally for the date; an edge/local reset is scoped to its own site.
- **Restart continuity**: Occupancy identity sets are persisted in `occupancy_checkpoint` and reloaded on startup so re-detecting an already-inside employee does not increment counters.
- **Face auto-collection**: `recognition.auto_collect_enabled` is **off by default**. Enable it only with an appropriate consent/retention policy; captured photos are written under `captured_photos/`.
- **Biometrics**: `face_database/`, `models/face_trainer.yml`, and `models/label_map.json` are runtime artifacts ignored by git. A fresh clone must re-enroll faces before recognition identifies people.
- **More Documentation**: See [INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md), [USER_GUIDE.md](USER_GUIDE.md), [ADMIN_GUIDE.md](ADMIN_GUIDE.md), [TROUBLESHOOTING_GUIDE.md](TROUBLESHOOTING_GUIDE.md), [GPU_DOCKER_DEPLOY.md](GPU_DOCKER_DEPLOY.md), [deployment_guide.md](deployment_guide.md), [cloud_deployment_guide.md](cloud_deployment_guide.md), and [free_cloud_deployment_guide.md](free_cloud_deployment_guide.md).
