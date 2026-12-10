# Cloud Architecture — VisionGuard AI (`AI_Human_Recognition_System`)

## 1. Hybrid Edge-AI + Cloud Dashboard Architecture

Because free cloud tiers cap containers at **512 MB RAM / 0.1 vCPU** without physical USB webcam access, **VisionGuard AI** uses a split **Edge-AI + Cloud Web/Database** architecture:

```mermaid
flowchart LR
    subgraph EDGE["Local Edge Machine (University Laptop / PC)"]
        CAM["USB Webcam / RTSP IP Camera"] --> AI["main.py / occupancy_tracker.py\nYOLOv8n + ByteTrack + LBPH + Anti-Spoofing"]
        AI --> LDB[("Local SQLite\ndatabase/system.db")]
        LDB --> SYNC["edge_sync.py\n(HTTPS Push every 15s)"]
    end

    subgraph CLOUD["Render Free Cloud Tier ($0/mo — Automatic HTTPS)"]
        PROXY["Render Edge TLS Proxy\n(HTTPS :443 -> Waitress :PORT)"] --> WEB["Flask + Waitress WSGI (8 threads)\nCLOUD_DASHBOARD_ONLY=1 (~80 MB RAM)"]
        WEB <-->|"psycopg2 (SQL)"| PG[("Render Free PostgreSQL 16\n1 GB SSD / 256 MB RAM")]
        WEB --> API["POST /api/edge/sync\n(X-Edge-Api-Key)"]
        SYNC -->|"HTTPS POST + JSON"| API
        AI -.->|"Optional Direct DATABASE_URL"| PG
    end

    USERS["Evaluators / Admins / Officers\n(Any Browser or Phone)"] -->|"HTTPS :443"| PROXY
```

---

## 2. Workload Split: Local Machine vs. Cloud

### Features Running on the Local Edge Machine
1. **Live Camera Capture**: Physical USB webcam (`CAMERA_SOURCE=0`) or local LAN RTSP IP camera.
2. **YOLOv8n Person Detection & ByteTrack Tracking**: Runs `yolov8n.pt` on local CPU/GPU via `occupancy_tracker.py` without 512 MB cloud RAM constraints.
3. **LBPH Face Recognition & Passive Anti-Spoofing**: Real-time CLAHE preprocessing, multi-frame voting, and liveness checks.
4. **Desktop Operator Console**: Optional Tkinter desktop interface (`main.py`) and local snapshot capture (`reports/pending_snapshots/`).

### Features Running in the Cloud (Render Free Tier)
1. **Authentication & RBAC (`/setup`, `/login`, `/change-password`)**: Zero-hardcoded-credential setup, Werkzeug password hashing (scrypt by default; stored hashes are self-describing), forced first-login password rotation, and `Administrator` / `Security Officer` / `Viewer` role enforcement.
2. **Executive Dashboard (`/dashboard`)**: Live KPI cards, occupancy metrics, department breakdown, and active alert summary.
3. **Attendance Management (`/attendance`, `/attendance/export/excel`)**: Search/filter by date, department, and ON TIME / LATE / ABSENT status, plus one-click `.xlsx` Excel export.
4. **Occupancy Monitoring (`/occupancy`)**: Entry/exit event timeline, peak occupancy, known vs. unknown counts, and hourly occupancy charts.
5. **Security Alerts (`/security-alerts`)**: Unknown person, camera offline, multiple-ID, and spoof-attempt alerts with Acknowledge / Dismiss workflows.
6. **System Health & Audit Console (`/system-health`, `/health`)**: PostgreSQL size & table row counts, user management, automated `pg_dump`/JSON backups, and CSV-exportable audit logs.
7. **Edge Sync Ingestion (`/api/edge/sync`)**: Authenticated HTTPS endpoint (`X-Edge-Api-Key`) receiving live updates from `edge_sync.py`.

---

## 3. Database Migration & Dual-Backend Design

- **Database Abstraction (`database/db_manager.py`)**:
  - Automatically selects **PostgreSQL** (`psycopg2`) whenever `DATABASE_URL` starts with `postgresql://` or `postgres://`, and falls back to **SQLite WAL** (`database/system.db`) for offline local development.
  - Translates SQLite syntax (`?`, `INTEGER PRIMARY KEY AUTOINCREMENT`, `DATETIME`, `PRAGMA`, `BEGIN IMMEDIATE`, `INSERT ... RETURNING id`) to PostgreSQL automatically.
- **Data Migration (`database/migrate_sqlite_to_postgres.py`)**:
  - Copies all 8 tables (`employees`, `attendance`, `occupancy_events`, `occupancy_daily_summary`, `pending_snapshots`, `security_alerts`, `audit_logs`, `app_users`) with `ON CONFLICT DO NOTHING` and resets PostgreSQL `SERIAL` sequences.
- **Backups (`database/backup_manager.py`)**:
  - In PostgreSQL mode, creates `.sql` backups via `pg_dump` or falls back automatically to logical `.json` snapshots via `psycopg2` when `pg_dump` is not installed in the PaaS runtime.

---

## 4. Security & Production Hardening

- **WSGI Server**: `wsgi.py` binds to `0.0.0.0:$PORT` using **Waitress** (`threads=8`), matching Render's dynamic `PORT` injection and `Procfile`.
- **HTTPS & Cookies**: `ProxyFix` honors `X-Forwarded-Proto` / `X-Forwarded-For`; `FORCE_HTTPS=1` enforces HTTPS redirects (exempting `/health` internal probes) and sets `SESSION_COOKIE_SECURE=1` + `HttpOnly` + `SameSite=Lax`.
- **Secrets Management**: `FLASK_SECRET_KEY`, `EDGE_API_KEY`, and `DATABASE_URL` are injected via Render environment variables (never committed to Git).
