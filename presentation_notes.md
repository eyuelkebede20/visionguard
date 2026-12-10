# Final Year Project Presentation Notes & Live Demo Script
**Project:** AI Human Recognition, Attendance & Occupancy Monitoring System (`VisionGuard AI v3.0`)

---

## 1. Presentation Overview (10–12 Minutes)

### Slide / Section 1: Problem Statement & Objectives (1.5 min)
- **Challenge**: Manual attendance registers and unmonitored facility entrances suffer from buddy punching, delayed reporting, lack of real-time occupancy visibility, and delayed detection of unauthorized visitors or camera outages.
- **Objective**: Build an integrated, real-time AI surveillance and workforce intelligence platform combining person tracking, low-light facial recognition, automated attendance logging, occupancy flow counting, and enterprise security governance.

### Slide / Section 2: System Architecture (2 min)
- **Ingestion & AI Vision Layer**:
  - OpenCV (`cv2.VideoCapture`) with dual-camera failover and `SimulatedCamera` resilience.
  - **YOLOv8n** (`yolov8n.pt`) + **ByteTrack** multi-object tracking with IoU recovery for occluded or unassigned detections.
  - **Dual Horizontal Boundary Crossing** (`entry_line = 0.42H`, `exit_line = 0.58H`) with hysteresis (`6px`), anti-jitter displacement guard (`4px`), and crossing cooldown (`2.0s`).
  - **CLAHE + Gamma Low-Light Preprocessing** paired with **OpenCV LBPH** face recognition and multi-frame majority voting (`vote_threshold = 2`).
  - **Passive Anti-Spoofing**: Texture sharpness (Laplacian variance), FFT high-frequency energy ratio, HSV specular glare check, and track micro-motion consistency.
- **Persistence & Security Layer**:
  - SQLite (`database/system.db`) in WAL mode with 7 operational tables (`employees`, `attendance`, `occupancy_events`, `occupancy_daily_summary`, `pending_snapshots`, `security_alerts`, `audit_logs`, `app_users`).
  - `BackupScheduler` daemon executing atomic online SQLite backups (`PRAGMA integrity_check`).
- **Web Application & Presentation Layer**:
  - **Waitress WSGI** serving **Flask 3.1** + **Jinja2** + **Bootstrap 5.3** + **Chart.js 4** + **Font Awesome 6**, supporting Dark/Light themes and Role-Based Access Control (`Administrator`, `Security Officer`, `Viewer`).

### Slide / Section 3: Key Innovations & Hardening (2 min)
- **Biometric Quality Gate**: Rejects blurry, dark, overexposed, multi-face, or no-face photos before enrollment.
- **Passive Anti-Spoofing**: Blocks screen replays/printed photos and raises `CRITICAL` `SPOOF_ATTEMPT` alerts with snapshots.
- **Enterprise Governance**: Zero hardcoded default credentials (`/setup` provisioning + forced first-login password rotation), 3-tier RBAC, immutable `audit_logs`, and System Health & Backup/Restore dashboard.

---

## 2. Live Demonstration Script (Step-by-Step)

### Step 1: Launch & Health Check (30 sec)
- Confirm server is running: `.\run_web.ps1 -BindHost 127.0.0.1 -Port 5000`
- Open `http://127.0.0.1:5000`
- Point out the modern corporate login UI, Dark/Light mode toggle, and show `/setup` (zero hardcoded credentials) or `/login`.
- Sign in with the Administrator account created during `/setup` (or via `python scripts/seed_demo.py`).

### Step 2: Executive Dashboard (1 min)
- Show the 6 live KPI cards: **Total Employees (10)**, **Present Today**, **Absent Today**, **Unknown Faces**, **Active Cameras**, **Security Alerts**.
- Highlight the **Recent Attendance Table**, **Live Camera Preview Panel**, and **Department Attendance Breakdown**.

### Step 3: Live Face Recognition & Occupancy Tracking (2 min)
- Navigate to **Face Recognition** (`/recognition`):
  - Show the live MJPEG `/video_feed` stream with green Entry (`42%`) and red Exit (`58%`) boundary overlays.
  - Point out **Detected Person Information** and **Confidence Score** gauge, plus clicking a row in the **Recognition Log** to inspect details.
- Navigate to **Occupancy Monitoring** (`/occupancy`):
  - Show **Current Occupancy**, **Entry Count**, **Exit Count**, **Peak Occupancy**, capacity utilization bar, and the hourly **Chart.js** flow graph.

### Step 4: Employee Management & Biometric Quality Gate (1.5 min)
- Navigate to **Employee Management** (`/employees`):
  - Demonstrate live search and department filtering across the 10 employees.
  - Open **Add Employee** or **Upload Face Images** modal and explain the automated quality validation (blur, lighting, single-face check) and automatic LBPH retraining (`models/face_trainer.yml`).

### Step 5: Attendance & Excel Export (1 min)
- Navigate to **Attendance** (`/attendance`):
  - Filter by date, department, and status (`ON TIME`, `LATE`, `ABSENT`).
  - Click **Export to Excel** to download a styled `.xlsx` workbook generated on the server via `XlsxWriter`.

### Step 6: Security Alerts & Anti-Spoofing (1.5 min)
- Navigate to **Security Alerts** (`/security-alerts`):
  - Filter by alert types: **Unknown Person Detection**, **Camera Offline Alert**, **Multiple-ID Detection**, and **Anti-Spoofing (`SPOOF_ATTEMPT`)**.
  - Preview a captured unknown-visitor snapshot in the modal, then **Acknowledge** an active alert.

### Step 7: System Health, Backups, RBAC & Audit Logs (1.5 min)
- Navigate to **System Health** (`/system-health`):
  - Show real-time CPU, RAM, Disk, and SQLite table counts.
  - Click **Backup Now** to demonstrate live atomic SQLite backup creation & verification.
  - Show the **Role-Based User Accounts** (`Administrator`, `Security Officer`, `Viewer`) and the **System Audit Trail** (plus CSV export).
  - *(Optional)* Sign out and log in as a `Viewer` or `Security Officer` user created in `/system-health` to prove RBAC enforcement (`403 Forbidden` on admin-only actions).

---

## 3. Anticipated Q&A Talking Points
- **Why LBPH + YOLOv8n instead of heavy deep embeddings on CPU?**
  - YOLOv8n handles fast person detection + ByteTrack association, while CLAHE + LBPH runs at ~51 ms per face crop on standard laptop CPUs without requiring GPU acceleration.
- **How do you prevent duplicate counting when someone stands near the doorway?**
  - Dual separated boundaries (`0.42` Entry, `0.58` Exit), `6px` hysteresis, `4px` minimum displacement, per-track `INSIDE`/`OUTSIDE` state machine, and a `2.0s` crossing cooldown.
- **How is database corruption prevented during concurrent reads/writes and backups?**
  - SQLite WAL mode with `busy_timeout = 10000`, `BEGIN IMMEDIATE` atomic transactions for employee IDs, and `sqlite3.Connection.backup()` online API with `PRAGMA integrity_check;`.
