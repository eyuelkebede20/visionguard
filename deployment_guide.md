# Deployment Guide — AI Human Recognition System

## 1. System Overview
**AI_Human_Recognition_System** is a Flask + Bootstrap 5 web platform integrating YOLOv8 person detection, ByteTrack multi-object tracking, CLAHE-enhanced LBPH facial recognition, passive anti-spoofing liveness detection, dual-line occupancy counting, automated daily attendance analytics, role-based access control, and SQLite backup/recovery.

---

## 2. Prerequisites
- **OS**: Windows 10/11 or Windows Server (or Linux with Python 3.10+)
- **Python**: Python 3.10 – 3.14 (`python` on `PATH`)
- **Hardware**: USB/integrated webcam (optional; `SimulatedCamera` failover runs if unavailable), 4+ GB RAM
- **Core Model Asset**: `yolov8n.pt` in project root (`AI_Human_Recognition_System/yolov8n.pt`)

---

## 3. Installation

### Automated Windows Installation
```powershell
cd C:\Users\HP\Desktop\Amsalu\AI_Human_Recognition_System
.\installer.ps1 -UseVenv
```
If you already installed dependencies in your global Python environment:
```powershell
.\installer.ps1 -SkipPipInstall
```

### Manual Installation
```powershell
pip install -r requirements.txt
```

---

## 4. Security Provisioning & First Login

1. **Zero Hardcoded Credentials**: No default `admin` username or password exists in the codebase.
2. **Interactive First-Run Setup (`/setup`)**:
   - Start the server (`.\run_web.ps1`) and open `http://127.0.0.1:5000`.
   - You will be routed automatically to `/setup` to provision the initial **Administrator** account.
   - Passwords must be at least 8 characters and contain uppercase, lowercase, and numeric characters.
   - Once at least one user exists, `/setup` is permanently locked.
3. **Optional Environment-Variable Bootstrap**:
   ```powershell
   $env:BOOTSTRAP_ADMIN_USERNAME = "sysadmin"
   $env:BOOTSTRAP_ADMIN_PASSWORD = "TempPassword123"
   $env:BOOTSTRAP_FORCE_CHANGE = "1"
   ```
   Users bootstrapped via environment variables or created/reset by an Administrator have `must_change_password = 1` and are forced onto `/change-password` on first login before accessing any console page.
4. **Production Secrets**:
   - Set `FLASK_SECRET_KEY` to a high-entropy 32+ byte random string in production:
     ```powershell
     $env:FLASK_SECRET_KEY = "replace-with-64-hex-char-secret"
     ```

---

## 5. Role-Based Access Control (RBAC)

| Role | Dashboard, Recognition, Occupancy, Attendance | Acknowledge / Dismiss Alerts | Employee CRUD & Face Enrollment | System Health (View) | Backups, Restore, User Admin & Audit Export |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Administrator** | Yes | Yes | Yes | Yes | Yes |
| **Security Officer** | Yes | Yes | Read-only | Yes | No |
| **Viewer** | Yes | Read-only | Read-only | No | No |

All authenticated and denied (`ACCESS_DENIED`) actions are persisted in the SQLite `audit_logs` table and viewable in `/system-health`.

---

## 6. Biometric Security Features
- **Face Enrollment Quality Gate** (`models/recognition/face_quality.py`): Rejects unreadable images, resolution `< 120x120px`, 0 or multiple faces, faces `< 48x48px`, blurry frames (`Laplacian variance < 30.0`), and under/over-exposed frames (`mean luma < 15.0` or `> 235.0`).
- **Passive Anti-Spoofing** (`models/recognition/anti_spoofing.py`): Evaluates texture sharpness, FFT frequency profile, specular screen glare, and track micro-motion; blocks spoofed identifications from marking attendance and raises a `CRITICAL` `SPOOF_ATTEMPT` security alert with snapshot capture.

---

## 7. Running the Production Server

### PowerShell Launcher (Waitress WSGI)
```powershell
cd C:\Users\HP\Desktop\Amsalu\AI_Human_Recognition_System
.\run_web.ps1 -BindHost 0.0.0.0 -Port 5000 -Threads 8
```
### Health Check Endpoint
- `GET /health` returns HTTP `200` JSON (`status`, `database`, `employees`, `camera_online`, `backup_scheduler`, `timestamp`).

> **HTTPS Note**: For LAN or external access, place Waitress behind a TLS-terminating reverse proxy (Nginx, Caddy, or IIS ARR) listening on port `443` and set `BindHost` to `127.0.0.1`.

---

## 8. Database Backup & Restore

- **Automated Scheduler**: Runs inside the web app (`BackupScheduler`) every 24 hours (`config/settings.yaml` -> `backup.interval_hours`), enforcing integrity verification (`PRAGMA integrity_check;`) and retention cleanup (`retention_days: 30`, `max_backups: 50`).
- **Web Console**: Administrators can trigger backups, download `.db` snapshots, or restore verified backups in `/system-health`.
- **CLI Backup & Restore (`backup_restore.ps1`)**:
  ```powershell
  .\backup_restore.ps1 -Action Backup
  .\backup_restore.ps1 -Action List
  .\backup_restore.ps1 -Action Verify -BackupFile .\database\backups\system_backup_cli_20261206_120000_000.db
  .\backup_restore.ps1 -Action Restore -BackupFile .\database\backups\system_backup_cli_20261206_120000_000.db
  ```
