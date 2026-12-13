# VisionGuard AI — GPU Docker Deployment Guide

Deploy VisionGuard AI on any Linux or Windows GPU workstation/server with an environment matching the local runtime (**Python 3.12**, **CUDA 12.8 + cuDNN**, **PyTorch 2.11+cu128**, **ONNX Runtime GPU**, **YOLOv8n**, and **OpenCV Contrib 5.1 (YuNet + SFace + LBPH)**).

> **Note:** The existing `Dockerfile` and `docker-compose.yml` remain untouched for lightweight `CLOUD_DASHBOARD_ONLY=1` cloud hosting. Use `Dockerfile.gpu` and `docker-compose.gpu.yml` for full GPU AI deployments.

---

## 1. Target Machine Prerequisites

### Linux (Ubuntu / Debian GPU Server or Workstation)
1. Install current **NVIDIA GPU Driver** (`nvidia-smi` works on host).
2. Install **Docker Engine + Docker Compose v2**.
3. Install **NVIDIA Container Toolkit** so containers can access the GPU:
   ```bash
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```

### Windows (Docker Desktop with NVIDIA GPU)
1. Install recent **NVIDIA Windows Game Ready / Studio Driver**.
2. Install **Docker Desktop** with the **WSL 2 backend** enabled (Docker Desktop automatically forwards CUDA GPUs into Linux containers on WSL 2).

---

## 2. One-Command Deployment

### Linux
```bash
chmod +x deploy_gpu.sh
./deploy_gpu.sh --build
```
With a host USB webcam passed into the container:
```bash
./deploy_gpu.sh --build --webcam /dev/video0
```
Verify CUDA + YOLOv8 + ONNX Runtime GPU warmup inside the running container:
```bash
./deploy_gpu.sh --verify-gpu
```

### Windows (PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File .\deploy_gpu.ps1 -Build
```
Verify GPU inference inside the container:
```powershell
powershell -ExecutionPolicy Bypass -File .\deploy_gpu.ps1 -VerifyGpu
```

Open **http://localhost:5000** (or `http://<server-ip>:5000`) once `/health` returns ready.

---

## 3. Manual Docker / Compose Commands

If you prefer running Docker directly without the helper scripts:

```bash
cp .env.gpu.example .env.gpu
# Edit .env.gpu and set a unique FLASK_SECRET_KEY

docker compose -f docker-compose.gpu.yml up -d --build
```

Verify GPU inside the container:
```bash
docker compose -f docker-compose.gpu.yml exec visionguard-gpu python tools/gpu_check.py --require-cuda
```

Optional multi-site PostgreSQL database (`DATABASE_URL=postgresql://...` in `.env.gpu`):
```bash
docker compose -f docker-compose.gpu.yml --profile postgres up -d --build
```

---

## 4. Persistent Host Folders & Weights

All stateful data is bind-mounted directly into the project folder so container upgrades never lose data:

| Host Path | Container Path | Purpose |
| --- | --- | --- |
| `./config` | `/app/config` | `settings.yaml`, temp cache |
| `./database` | `/app/database` | SQLite WAL `system.db` & `backups/` |
| `./face_database` | `/app/face_database` | Enrolled personnel training photos |
| `./captured_photos` | `/app/captured_photos` | High-certainty auto-collected faces |
| `./models` | `/app/models` | `face_trainer.yml` & `onnx/*.onnx` (auto-seeded if empty) |
| `./reports/pending_snapshots` | `/app/reports/pending_snapshots` | Unknown visitor / alert captures |
| `./videos` | `/app/videos` | Imported test videos |
| `./logs` | `/app/logs` | Application logs |

> **USB Webcam note for Windows Docker Desktop:** Docker Desktop on Windows runs containers inside WSL 2 without direct `/dev/video0` USB UVC passthrough. On Windows Docker Desktop, use **RTSP IP cameras**, **Video Import** (`/recognition`), or **Browser Live Camera** (unless using `usbipd-win` attached to WSL 2). On native **Linux GPU hosts**, `--webcam /dev/video0` works directly.
