# VisionGuard AI: Local GPU (CUDA) & Single-PC Multi-Camera Integration Plan

**Version**: 2 (reviewed and revised)
**Repository**: `D:\Apps\2019\visionguard-ai`
**Date**: 2026-12-09
**Goal**: Install and use CUDA automatically, and run every camera feed at the same time inside one local process, with no cloud split required.
**Companion document**: `gap.md` (general hardening gaps). Items from `gap.md` that this plan depends on are marked **[gap.md #N]**.

---

## 0. How to Read This Document

**Facts taken from your assessment (treated as observed, not re-verified here):** RTX 3050 with 4 GB VRAM, driver `610.91`, `.venv` with `torch==2.15.0+cpu`, `opencv-contrib-python==5.1.0.95`, `lap` installed in `.venv` but missing from `requirements.txt`, and the code locations cited (`occupancy_tracker.py`, `app.py`, `db_manager.py`).

**Estimates:** every speed, VRAM and CPU number in this document is a planning estimate. Section 10 defines a benchmark script that replaces them with measurements from your machine. Do not make sizing decisions (for example "6 cameras is fine") until you have run it.

**Version-sensitive advice:** PyTorch CUDA wheel index names, `onnxruntime-gpu` requirements and OpenCV APIs change between releases. Where that applies, the plan says "verify at install time" and the installer is designed to discover the right value instead of hardcoding it.

---

## 1. Review of the First Plan

### 1.1 What the first plan got right (kept)

- CPU torch is the cause of CPU inference. `device=` and `half=` are never set in `occupancy_tracker.py`.
- The host needs only the NVIDIA **driver**. The CUDA Toolkit and cuDNN installers are not needed for PyTorch, because the CUDA wheels bundle their runtime DLLs.
- Do not build OpenCV with CUDA. Keep OpenCV on CPU for decode, drawing and JPEG, and put YOLO (and later face embeddings) on the GPU.
- Capture and inference must move out of the HTTP generator into always-on background workers, so tracking continues with no browser open.
- Never feed several cameras through one `model.track(persist=True)` call. Tracker state lives inside the model object and track IDs would mix across cameras.
- One local process, with `main.py` and `wsgi.py` never running together.
- Add `camera_id` to events and alerts; add GPU and per-camera telemetry to `/system-health`.

### 1.2 What needed correcting or tightening

| #   | Issue in the first plan                                                                                     | Why it matters                                                                                                                                                                                | Resolution in this version                                                                                                                                                                                      |
| --- | ----------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Hardcodes `cu126` as the PyTorch index                                                                      | With a new torch release (`2.15.0`), the available CUDA index names may differ; a stale index makes the install fail or silently fall back to CPU                                             | Installer probes a list of indexes and verifies `torch.cuda.is_available()` after each (Section 4.3)                                                                                                            |
| 2   | Recommends one shared YOLO with a batched worker and standalone per-camera `BYTETracker` as the main design | Complex, depends on Ultralytics internals that change between versions, and the batching speedup is an unmeasured claim                                                                       | **Default is one YOLO instance per camera** (supported `track(persist=True)` pattern, isolated state, far simpler). The shared batched worker becomes an optional optimization after benchmarking (Section 5.3) |
| 3   | `onnxruntime-gpu` presented as needing no manual CUDA work                                                  | Unlike PyTorch, `onnxruntime-gpu` does not bundle its CUDA/cuDNN libraries; on Windows it commonly fails to load them                                                                         | Preload strategy, version pinning and CPU fallback specified (Section 7.4)                                                                                                                                      |
| 4   | `insightface` as the recommended recognizer                                                                 | The `insightface` package often needs a C++ build toolchain on Windows with newer Python, and its pretrained model packs have historically been limited to non-commercial research use        | Staged plan: OpenCV YuNet + SFace first (no new dependency, permissive licenses), then ONNX ArcFace only if needed, with a license check (Section 7)                                                            |
| 5   | MJPEG grid with one `<img>` stream per camera                                                               | Waitress defaults to 4 worker threads and every open MJPEG stream pins one for its whole lifetime; browsers also cap about 6 connections per host. Four streams can freeze the entire console | Grid uses short snapshot polling; only the focused camera uses MJPEG; Waitress threads raised (Section 5.6)                                                                                                     |
| 6   | One global occupancy counter set                                                                            | Wrong if a camera covers an interior area or a one-way door; an employee entering on camera 0 and leaving on camera 1 is not modeled                                                          | Per-camera `role` and `direction_mode`, and an identity-based `inside` set in the coordinator (Section 5.5)                                                                                                     |
| 7   | RTSP credentials written inside `settings.yaml`                                                             | The file is committed to Git; credentials would leak into the repo, logs and UI                                                                                                               | Environment-variable substitution and credential masking (Section 6)                                                                                                                                            |
| 8   | Pixel values (`hysteresis_px`, `min_displacement_px`) reused across cameras                                 | Different resolutions make the same pixel value mean different distances                                                                                                                      | Express them as a fraction of frame height, or scale per camera (Section 6)                                                                                                                                     |
| 9   | "Guard against double start under reloaders"                                                                | Reloaders are the minor case. A second process (Tkinter app, second Waitress, multiple workers) is the real one                                                                               | A single-owner lock file (Section 5.7)                                                                                                                                                                          |
| 10  | SQLite writes from many threads covered only by a coordinator lock                                          | Several pipelines plus Flask threads writing at once can give `database is locked`, and SQLite connections are per-thread                                                                     | Single DB-writer thread with a queue (Section 5.4)                                                                                                                                                              |
| 11  | `nvidia-ml-py` described as both "already in `.venv`" and "to be installed"                                 | Contradictory, and a fresh install would miss it                                                                                                                                              | Listed in `requirements-gpu.txt` and made optional at runtime with `torch.cuda` as fallback (Section 9)                                                                                                         |
| 12  | Uninstalling `opencv-python` to fix duplication                                                             | The two wheels share the `cv2/` folder; uninstalling one can delete files the other needs                                                                                                     | Uninstall all OpenCV variants, then force-reinstall only the contrib build, then verify `cv2.face` (Section 4.3)                                                                                                |
| 13  | No rollback path, no tests beyond a manual checklist                                                        | A rewrite of the camera path with no fallback risks the working system                                                                                                                        | Feature flag keeps the legacy manager until the new engine passes acceptance (Section 12)                                                                                                                       |
| 14  | Performance table presented as expectations                                                                 | Could mislead sizing                                                                                                                                                                          | Marked as estimates, replaced by a benchmark tool (Section 10)                                                                                                                                                  |
| 15  | Features not tracked as a list                                                                              | Hard to see what changes for users                                                                                                                                                            | Feature matrix with status before and after (Section 8)                                                                                                                                                         |

---

## 2. Executive Summary

**Yes, this is achievable on one PC with an RTX 3050**, and it is mainly a software-structure change plus an installer change. Three problems exist today:

1. **Inference runs on CPU**: the venv has CPU-only PyTorch and the code never selects a device.
2. **Only one camera, and only while a browser watches**: `VideoStreamManager` has one capture, one tracker, and does its work inside the HTTP stream generator.
3. **Face recognition (Haar + LBPH) is CPU-bound and pilot-grade** for accuracy.

**Target end state**

- `wsgi.py` (Waitress, SQLite WAL) is the only process. On start it launches one reader thread and one pipeline per enabled camera, whether or not any browser is open.
- YOLOv8n runs on `cuda:0` in FP16 with automatic CPU fallback.
- Each camera has its own tracker, lines and state. A coordinator combines results into building-level occupancy and attendance.
- The web console shows all feeds live, with GPU and per-camera health.
- `installer.ps1 -ComputeMode Auto` detects the GPU, installs the matching PyTorch build, verifies it with a real inference, and falls back to CPU if anything fails.
- Face recognition is upgraded in stages, starting with the lowest-risk option.

---

## 3. Current-State Findings (condensed)

### 3.1 Environment

| Component   | State                                           | Impact                                                                                                      |
| ----------- | ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| GPU         | RTX 3050, 4 GB VRAM, driver 610.91              | Enough for YOLOv8n on several feeds; Windows display use takes part of the 4 GB, so plan under about 2.5 GB |
| PyTorch     | `2.15.0+cpu` (`cuda=None`)                      | All YOLO inference on CPU                                                                                   |
| OpenCV      | `opencv-contrib-python 5.1.0.95`, no `cv2.cuda` | Expected; do not rebuild OpenCV                                                                             |
| `lap`       | In `.venv`, not in `requirements.txt`           | First run on a fresh install auto-installs it and fails offline **[gap.md #6]**                             |
| Python base | `uv` venv on Windows Store Python 3.12          | Store aliases can break services and restricted shells; use standalone Python 3.12                          |

### 3.2 Code bottlenecks

| Area                                 | Current behavior                                                                                                | Blocks                                     |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| `occupancy_tracker.py:128, 582-591`  | `YOLO(...)`, `model.track(imgsz=480, conf=0.35, iou=0.5)`, no `device`/`half`; values hardcoded **[gap.md #4]** | GPU use, config-driven tuning              |
| `occupancy_tracker.py` tracker state | `track(persist=True)` keeps one tracker inside the model                                                        | Multi-camera in one instance               |
| `occupancy_tracker.py:174-381`       | Haar + LBPH                                                                                                     | GPU use, accuracy                          |
| `app.py:489-667`                     | One `_cap`, one `_tracker`, inference in `generate_mjpeg()`                                                     | Multiple cameras, background tracking      |
| `app.py:518-521`                     | Tracker gets `db_path=db.db_path`, forcing SQLite when Postgres is configured **[gap.md #2]**                   | Consistent data                            |
| `app.py:138`, `.env.example`         | `.env` never loaded; sample enables cloud mode and HTTPS-only cookies **[gap.md #3d]**                          | Local run works only with manual env edits |
| `db_manager.py:325-338`              | No `camera_id` on events, snapshots or alerts                                                                   | Attributing events to a door               |
| `app.py:1694-1712`                   | Health shows no GPU or camera data                                                                              | Operability                                |
| `run_production.ps1:7`               | Hardcoded user path **[gap.md #5]**                                                                             | Portability                                |

---

## 4. CUDA Setup Design

### 4.1 What to install and what not to

| Need                  | Install on host?           | Notes                                                                                    |
| --------------------- | -------------------------- | ---------------------------------------------------------------------------------------- |
| NVIDIA display driver | Yes (already present)      | Check with `nvidia-smi`                                                                  |
| CUDA Toolkit (`nvcc`) | **No**                     | Not needed for PyTorch wheels                                                            |
| cuDNN installer       | **No** for PyTorch         | The wheels bundle it                                                                     |
| PyTorch CUDA wheels   | In `.venv`                 | About 2.5 to 3 GB download; check free disk (8 GB or more) and say so before downloading |
| OpenCV with CUDA      | **No**                     | Requires a source build; little benefit here                                             |
| `onnxruntime-gpu`     | Only if Phase 3b is chosen | Needs its own CUDA/cuDNN libraries; see 7.4                                              |

### 4.2 Requirements split

```
requirements-base.txt     Flask, Werkzeug, Jinja2, python-dotenv, PyYAML, psutil, Pillow,
                          openpyxl, XlsxWriter, waitress, psycopg2-binary, filelock,
                          numpy, lap>=0.5.12, opencv-contrib-python, ultralytics
requirements-gpu.txt      nvidia-ml-py            (telemetry only, optional at runtime)
requirements-onnx-gpu.txt onnxruntime-gpu         (only if Phase 3b is enabled)
requirements.lock         exact pins from pip freeze after a successful install
```

Install `torch` and `torchvision` **first and separately**, so that installing `ultralytics` does not pull a CPU build over the top of the CUDA one.

### 4.3 `installer.ps1` behavior

New parameters: `-ComputeMode Auto|Cuda|Cpu` (default `Auto`), `-CudaIndex <name>` (optional manual override), `-SkipWarmup`.

1. **Python**: require 3.11 or 3.12. If only a Windows Store alias is found, warn and offer `uv python install 3.12` or a standalone interpreter.
2. **GPU probe**:
   ```powershell
   nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
   ```
   Success means a candidate for CUDA. Print the result and the download size.
3. **Install torch**
   - `Cuda`, or `Auto` with a GPU: try CUDA indexes **in order from newest to oldest** (for example `cu128`, `cu126`, `cu124`; confirm the current list on pytorch.org when you implement this, and keep it in one variable at the top of the script):
     ```powershell
     & $Py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/$Idx
     & $Py -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
     ```
     Stop at the first index that passes. If none passes, continue in CPU mode and print why.
   - `Cpu`, or no GPU: install the default CPU build.
4. **Install `requirements-base.txt`** (and `requirements-gpu.txt` when CUDA passed).
5. **Fix OpenCV duplication** (the wheels share one `cv2/` folder, so removal order matters):
   ```powershell
   & $Py -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
   & $Py -m pip install --force-reinstall --no-deps opencv-contrib-python==<pinned>
   & $Py -c "import cv2; assert hasattr(cv2,'face'), 'cv2.face missing'"
   ```
6. **Pre-flight with a real inference** (`tools/gpu_check.py`, also callable from the app):
   - prints torch version, `torch.version.cuda`, device name, VRAM;
   - loads `yolov8n.pt` (downloads it now, not on first live frame);
   - runs a warmup `predict` on a blank 480x640 frame with `device` and `half` set;
   - writes the outcome to `runtime/compute.json`: `{"device":"cuda:0","half":true,"torch":"...","cuda":"...","checked_at":"..."}`.
7. **Freeze** `pip freeze` into `requirements.lock` so a repeat or offline install is reproducible. Optionally cache wheels with `pip download -d wheels/` for offline machines.
8. Log everything to `installer.log`. Exit code reflects whether the requested mode was achieved; `Auto` falling back to CPU is a warning, not a failure.

### 4.4 Runtime device selection (with fallback)

```python
# inference/device.py
import logging, torch
log = logging.getLogger("visionguard.gpu")

def resolve_device(pref: str = "auto", half: bool = True):
    want_cuda = pref in ("auto", None) or str(pref).startswith(("cuda", "0"))
    if want_cuda and torch.cuda.is_available():
        dev = "cuda:0" if pref in ("auto", None) else str(pref)
        return dev, bool(half)              # FP16 only on CUDA
    if want_cuda:
        log.warning("CUDA requested but unavailable; using CPU")
    return "cpu", False                     # never half on CPU
```

On a CUDA out-of-memory error, log it, lower `imgsz` one step (640 to 480), retry once, and then fall back to CPU for that camera. Never crash the server because of a GPU error.

---

## 5. Runtime Architecture

### 5.1 Overview

```mermaid
flowchart TB
    subgraph SRC["Camera sources (started at server boot)"]
        C0["Cam 0: USB (DSHOW)"]
        C1["Cam 1: RTSP sub-stream"]
        CN["Cam N: video file / simulated"]
    end

    subgraph READ["CameraReader threads (latest frame only, auto-reconnect)"]
        R0["Reader 0"]
        R1["Reader 1"]
        RN["Reader N"]
    end
    C0 --> R0
    C1 --> R1
    CN --> RN

    subgraph PIPE["CameraPipeline per camera (own YOLO instance + own tracker + lines + TrackState)"]
        P0["Pipeline 0"]
        P1["Pipeline 1"]
        PN["Pipeline N"]
    end
    R0 --> P0
    R1 --> P1
    RN --> PN

    GPU[("GPU cuda:0, FP16")]
    P0 & P1 & PN <--> GPU

    FACE["Face recognizer (staged: LBPH, SFace, ArcFace GPU)\nonly for UNKNOWN tracks"]
    P0 & P1 & PN --> FACE

    COORD["OccupancyCoordinator (lock)\ninside-set by employee, unknown counter, attendance dedupe"]
    P0 & P1 & PN --> COORD

    WRITER["DbWriter thread (queue)"]
    COORD --> WRITER --> DB[("SQLite WAL / Postgres")]

    JPEG["Per-camera latest frame + lazy JPEG cache"]
    P0 & P1 & PN --> JPEG

    JPEG --> SNAP["/api/cameras/id/snapshot.jpg (grid, polling)"]
    JPEG --> MJPEG["/video_feed?camera=id (focus view)"]
    SNAP & MJPEG --> UI["Browser / LAN dashboard"]
```

### 5.2 Components and responsibilities

| Component              | Responsibility                                                                                                                               |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `MultiCameraManager`   | Reads the `cameras:` config, owns the lock file, starts and stops readers and pipelines, exposes status                                      |
| `CameraReader`         | One thread per source; reads continuously, keeps only the newest frame and its timestamp; reconnects with backoff                            |
| `CameraPipeline`       | Own YOLO instance, own tracker state, own lines and `TrackState`; runs at `target_fps_per_camera`; publishes the latest frame and detections |
| `InferenceEngine`      | Resolves device, loads weights, warms up, handles OOM fallback                                                                               |
| `OccupancyCoordinator` | Thread-safe global state and attendance idempotence across cameras                                                                           |
| `DbWriter`             | Single thread that executes queued writes                                                                                                    |
| `FrameStore`           | Latest raw/annotated frame per camera, JPEG encoded lazily and cached by frame sequence                                                      |

### 5.3 Inference strategy: per-camera model first, shared batching later

**Default (Phase 2): one `YOLO` object per camera**, each calling:

```python
results = self.model.track(
    frame, persist=True, tracker="bytetrack.yaml", classes=[0],
    conf=cfg.conf, iou=cfg.iou, imgsz=cfg.imgsz,
    device=self.device, half=self.half, verbose=False,
)
```

- Each instance owns its own ByteTrack state, so IDs cannot mix.
- Weights for `yolov8n` are small; the extra VRAM per instance is modest, and the CUDA context is shared by the process. Measure with the benchmark before assuming otherwise.
- It uses a documented Ultralytics pattern and survives version upgrades.

**Optional (Phase 4): shared batched worker.** Only if the benchmark shows the GPU is the bottleneck at your camera count. It means one model, one `predict([...frames])` per cycle, and feeding each camera's detections into its own standalone tracker. That touches Ultralytics tracker internals, so pin the version and cover it with the track-isolation test.

### 5.4 Threading and database rules

- All SQL goes through `DbWriter` (a `queue.Queue` and one thread with its own connection). Pipelines and request handlers enqueue; they never write directly from their own threads.
- Reads from Flask use their own short-lived connections. Set `PRAGMA busy_timeout` and keep WAL on.
- This also makes it natural to fix the SQLite/Postgres mismatch **[gap.md #2]**: the writer uses whichever backend `DatabaseManager` reports.

### 5.5 Multi-camera occupancy semantics

Add to each camera config:

- `role`: `entry_exit` (counts toward building occupancy), `attendance_only` (recognizes and marks attendance, no counting), or `monitor_only` (view and alerts only).
- `direction_mode`: `bidirectional` (default), `entry_only`, `exit_only`. A one-way door should not decrement on the wrong direction.

Coordinator state:

- `inside`: set of employee IDs currently inside, plus `unknown_inside` counter. Building occupancy is `len(inside) + unknown_inside`, which keeps the existing invariant `current_occupancy == known_inside + unknown_inside` true by construction.
- An employee entering on camera 0 and leaving on camera 1 is handled because the set is keyed by identity, not by camera.
- An `entry` for an employee already in `inside` is logged as a duplicate-entry anomaly rather than incrementing again. An `exit` for someone not in `inside` is logged and does not push occupancy below zero.
- Attendance stays idempotent per employee per day (`mark_attendance`), so two cameras never double-mark. Record which camera marked it.
- If two cameras cover the same doorway, only one should have `role: entry_exit`.

### 5.6 Streaming and web server

- **Waitress**: set threads explicitly, for example `serve(app, threads=int(os.getenv("WAITRESS_THREADS", "24")))`. The default of 4 is too low once any long-lived response exists.
- **Grid view**: each tile polls `/api/cameras/<id>/snapshot.jpg` every 200 to 500 ms. Each request is short, so it never pins a worker, and adding viewers adds no inference.
- **Focus view**: one MJPEG stream (`/video_feed?camera=<id>`) for the selected camera only.
- **Lazy work**: encode and annotate a frame only if someone requested it in the last few seconds; otherwise tracking runs with no drawing or encoding. This keeps CPU low, and CPU (decode plus JPEG) is likely to be the limit before the GPU.
- Send `Cache-Control: no-store`. All feed endpoints require login and RBAC.

### 5.7 Process ownership and lifecycle

- **Single owner**: acquire an exclusive file lock (`filelock`, `runtime/cameras.lock`) before opening any camera. A second process (the Tkinter `main.py`, a second Waitress, extra workers) must refuse to open cameras, print a clear message, and exit or run read-only.
- **Auto-start**: provide `run_local.ps1` that activates `.venv`, loads `.env.local`, starts `wsgi.py` and optionally opens the browser. Provide an optional installer step to register a Windows Scheduled Task (at logon or boot) or a service wrapper so the door system recovers after a reboot.
- **Graceful shutdown**: stop pipelines, flush the DB queue, release cameras, delete the lock.
- **Watchdog**: if a reader's last frame is older than N seconds, mark the camera `RECONNECTING`, retry with exponential backoff (1 s up to 30 s), and raise a `CAMERA_OFFLINE` security alert after a threshold. Optional frozen-frame detection (identical frame hash for N seconds) raises `CAMERA_FROZEN`.

### 5.8 Capture details that matter

- USB on Windows: open with `cv2.CAP_DSHOW`, request `MJPG` and the target resolution; this commonly raises achievable FPS.
- RTSP: set `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"` before opening to avoid UDP corruption; use the camera's **sub-stream**.
- Cap capture resolution (`capture_width`) for every camera; do not decode 4K for a doorway.
- Hardware decode (`CAP_PROP_HW_ACCELERATION`) may reduce CPU on some builds; treat it as an experiment, not a requirement.
- Video-file sources (`source: "videos/door_test.mp4"`, with `loop: true`) behave like cameras and enable repeatable tests without hardware.

---

## 6. Configuration Schema (`config/settings.yaml`)

Secrets never live in this file. Use `${ENV_VAR}` substitution, resolved by `load_settings()` from `.env`. Fail at startup with a clear message if a referenced variable is missing.

```yaml
runtime:
  multi_camera_enabled: true # false = legacy VideoStreamManager (rollback switch)
  waitress_threads: 24

inference:
  device: "auto" # auto | cuda:0 | cpu
  half_precision: true # applied only on CUDA
  imgsz: 480 # 480 or 640
  conf: 0.35
  iou: 0.50
  target_fps_per_camera: 15
  backend: "pytorch" # pytorch (default) | tensorrt (experimental)

recognition:
  backend: "lbph" # lbph | sface | arcface_onnx
  max_face_attempts: 15
  vote_threshold: 2

cameras:
  - id: "cam_0"
    name: "Main Entrance"
    source: 0 # USB index
    enabled: true
    role: "entry_exit" # entry_exit | attendance_only | monitor_only
    direction_mode: "bidirectional" # bidirectional | entry_only | exit_only
    capture_width: 1040
    capture_height: 560
    entry_line_ratio: 0.42
    exit_line_ratio: 0.58
    hysteresis_ratio: 0.011 # fraction of frame height (about 6 px at 560)
    min_displacement_ratio: 0.007 # fraction of frame height (about 4 px at 560)
  - id: "cam_1"
    name: "Side Gate"
    source: "${CAM1_RTSP_URL}" # defined in .env, never committed
    enabled: true
    role: "entry_exit"
    direction_mode: "entry_only"
    capture_width: 960
    capture_height: 540
    entry_line_ratio: 0.45
    exit_line_ratio: 0.60
  - id: "cam_test"
    name: "Replay"
    source: "videos/door_test.mp4"
    loop: true
    enabled: false
    role: "monitor_only"
```

Rules:

- Keep the legacy `primary_index` / `fallback_index` keys working when `cameras:` is absent.
- Validate on load: unique `id`, `entry_line_ratio < exit_line_ratio`, ratios within 0 to 1, known `role` and `direction_mode`.
- Mask credentials in every log line, `/system-health` response and UI element (`rtsp://***@192.168.1.51/...`).
- Log the effective values per camera at startup so a tuning session is traceable.

---

## 7. Face Recognition Upgrade (Staged)

LBPH stays CPU and remains the weakest part of the system for real door conditions. Upgrade in steps so each one is verifiable and reversible. Keep `face_quality.py`, `anti_spoofing.py` and multi-frame voting unchanged; only the "face to identity" step changes.

### 7.1 Stage A: current LBPH (baseline)

Keep it working as fallback. Add the unknown-employee guard **[gap.md #5]** so a label with no employee record is treated as `UNKNOWN`.

### 7.2 Stage B: OpenCV YuNet + SFace (recommended first upgrade)

- Face detector `YuNet` and recognizer `SFace` run through OpenCV (`cv2.FaceDetectorYN`, `cv2.FaceRecognizerSF`) with small ONNX files from the OpenCV model zoo. No new Python dependency, no CUDA toolkit, no compiler.
- Both models have permissive licenses in the zoo (confirm when you download them).
- Runs on CPU. It only processes `UNKNOWN` tracks, so the load is small.
- **Verify first**: that these APIs exist in your installed OpenCV (`5.1.0.95`). If not, use the 4.x line or go to Stage C.

### 7.3 Stage C: ArcFace-class embeddings on GPU (only if Stage B is not accurate enough)

- Run ONNX models directly with `onnxruntime` instead of installing the full `insightface` package; this avoids the Windows build-toolchain problem.
- **Licensing**: the commonly used pretrained InsightFace model packs have historically been restricted to non-commercial research use. If this system is used inside a company, check the current terms or use models whose license allows it. Decide this before building on it.

### 7.4 ONNX Runtime GPU on Windows

- `onnxruntime-gpu` needs matching CUDA and cuDNN runtime libraries and does not bundle them like PyTorch does. Pin an `onnxruntime-gpu` release that matches the CUDA major version of your PyTorch wheel.
- Make the libraries discoverable by importing `torch` first, or by calling `onnxruntime.preload_dlls()` where your pinned version provides it (verify).
- Request providers explicitly (`["CUDAExecutionProvider", "CPUExecutionProvider"]`) and log which one actually loaded. If the CUDA provider fails, continue on CPU instead of failing.

### 7.5 Embedding storage and matching

- Store embeddings in a table, not a loose file, so model changes are tracked:
  ```sql
  CREATE TABLE IF NOT EXISTS face_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    embedding BLOB NOT NULL,
    quality_score REAL,
    source_file TEXT,
    created_at TEXT NOT NULL
  );
  ```
  (`BLOB` needs a `BYTEA` rule in the Postgres SQL translation layer.)
- Keep enrollment photos so all embeddings can be rebuilt when the model changes. Provide an admin "re-embed all" job.
- Matching: load the gallery into memory; per employee take the best similarity across their embeddings; accept only if the best score passes the threshold **and** beats the second-best employee by a margin. The margin rule reduces lookalike errors, which matter more than misses for attendance.
- Thresholds are per model. Calibrate them with the evaluation script (Section 10.2), not defaults.
- Embeddings are biometric templates: encrypt backups, delete them with the employee on purge, and include them in your retention policy **[gap.md Section 6]**.

---

## 8. Feature Update

### 8.1 Feature matrix

| Feature                          | Today                                   | After this plan                                                                                     |
| -------------------------------- | --------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Person detection and tracking    | CPU YOLOv8n + ByteTrack, one camera     | GPU (FP16) with CPU fallback, per-camera trackers                                                   |
| Entry/exit counting              | One pair of horizontal lines, hardcoded | Per-camera lines from config, roles, direction modes, identity-based building occupancy             |
| Tracking when no browser is open | No                                      | Yes, always on from server boot                                                                     |
| Number of simultaneous cameras   | 1                                       | All enabled cameras (limit set by benchmark)                                                        |
| Live view                        | One feed, switchable                    | Grid of all feeds plus single-camera focus view                                                     |
| Face recognition                 | Haar + LBPH                             | Staged: LBPH fallback, then SFace, then GPU ArcFace if needed                                       |
| Anti-spoofing                    | Passive CPU checks                      | Unchanged (it is cheap and stays on CPU)                                                            |
| Attendance                       | Daily-idempotent per employee           | Same, plus the camera that recorded it                                                              |
| Events and alerts                | No camera attribution                   | `camera_id` and `camera_name` on events, snapshots, alerts                                          |
| Camera health                    | None                                    | Online / reconnecting / simulated, FPS, last-frame age, `CAMERA_OFFLINE` and `CAMERA_FROZEN` alerts |
| System health                    | CPU, RAM, disk, DB, model files         | Adds GPU device, VRAM, GPU utilization, per-camera latency and FPS                                  |
| Setup                            | Manual venv and pip                     | `installer.ps1` auto-detects GPU, installs, verifies with a real inference, falls back to CPU       |
| Configuration                    | Mostly hardcoded                        | YAML-driven with validation and secret substitution                                                 |
| Startup                          | Manual launch                           | Single launcher plus optional scheduled task/service                                                |
| Testing without hardware         | None                                    | Video-file sources with looping                                                                     |

### 8.2 New features, in recommended priority

**Must have for the plan to work**

1. Always-on multi-camera engine with reconnect and single-owner lock.
2. `camera_id` columns and a DB writer queue.
3. GPU device selection with safe fallback and `gpu_check.py`.
4. Credential-safe camera configuration.

**High value, low risk** 5. Camera offline and frozen alerts, plus a camera status panel. 6. Camera `role` and `direction_mode`. 7. GPU and per-camera telemetry on `/system-health`. 8. Video-file replay sources for tests and demos. 9. Unknown-employee guard and recognition calibration script.

**Valuable later** 10. **Web line calibration**: draw entry/exit lines over a live snapshot in the browser and save them to the camera config (replaces editing code or YAML at each door). 11. Arbitrary line endpoints or polygon zones for angled or vertical doorways. 12. Attendance check-out (last exit of the day) and shift rules. 13. Camera management UI (add, edit, test connection); restrict to Administrator, allow only expected URL schemes, and never echo credentials. 14. Optional shared batched inference and TensorRT.

---

## 9. UI and Telemetry Changes

### 9.1 Dashboard and Recognition pages

- Default to a grid with one tile per enabled camera when more than one is configured. Each tile shows name, status badge, FPS and a per-camera occupancy mini-count. Click to focus (MJPEG).
- Keep the camera selector for the focus view. Label the Browser Cam button "Preview only" unless frames are actually posted to the server **[gap.md #7]**.
- Poll a small JSON endpoint (`/api/live-status`) every 3 to 5 seconds for KPIs and per-camera status, so the dashboard updates without a page reload **[gap.md #8]**.

### 9.2 `/system-health` GPU and camera card

- Compute device (`CUDA: NVIDIA GeForce RTX 3050, FP16` or `CPU`), VRAM used/total, utilization %.
- Use `pynvml` (package `nvidia-ml-py`) when present; fall back to `torch.cuda.mem_get_info()`; show "not available" instead of failing if neither works.
- Per camera: status, capture FPS, inference ms, frames dropped, last frame age, reconnect count, last error. Credentials masked.

### 9.3 Endpoints

| Endpoint                             | Purpose                                     |
| ------------------------------------ | ------------------------------------------- |
| `GET /api/cameras`                   | Configured cameras and live status (masked) |
| `GET /api/cameras/<id>/snapshot.jpg` | Latest frame for grid tiles                 |
| `GET /video_feed?camera=<id>`        | MJPEG focus stream                          |
| `GET /api/live-status`               | KPIs and per-camera counters for polling    |
| `GET /api/health/gpu`                | Device, VRAM, utilization                   |

All require authentication and the existing RBAC. The CSRF, rate-limit and header work in **[gap.md #3]** should be done first, since live video of people will now be reachable on the LAN.

---

## 10. Performance Budget and Benchmarking

### 10.1 Planning estimates (unverified)

| Cameras | Target FPS each | Estimated VRAM      | Likely bottleneck             |
| ------- | --------------- | ------------------- | ----------------------------- |
| 1       | 20 to 30        | about 1 GB          | None                          |
| 2       | 15 to 20        | about 1 to 1.4 GB   | None                          |
| 4       | 15              | about 1.2 to 1.8 GB | CPU decode and JPEG           |
| 6       | 10 to 15        | about 1.5 to 2.2 GB | CPU decode and JPEG, then GPU |

Keep total VRAM under about 2.5 GB: the Windows desktop already uses some of the 4 GB. For 4 to 6 cameras use RTSP sub-streams (about 960x540 or 1280x720 at 15 FPS); decoding several 4K streams on CPU will limit you long before the GPU does.

### 10.2 Tools to build (replace the estimates with facts)

- `tools/gpu_check.py`: the installer pre-flight (Section 4.3), also usable from the health page.
- `tools/benchmark_inference.py`: for CPU and CUDA, batch sizes 1, 2 and 4 (and N model instances), prints mean and p95 ms per frame, peak VRAM, and CPU usage. This decides whether the optional shared batched worker is worth building.
- `tools/benchmark_pipeline.py`: runs the full multi-camera pipeline on N replay videos for 5 minutes and reports per-camera FPS, dropped frames, CPU %, VRAM.
- `tools/eval_recognition.py`: runs each recognizer over a labeled folder of test faces and prints accuracy, wrong-identity rate and a threshold sweep. Use it to choose thresholds and to compare LBPH, SFace and ArcFace on **your** door images.

---

## 11. Security and Privacy

- **Prerequisites from `gap.md`**: CSRF, login rate limiting, security headers, `.env` loading. Do them before exposing feeds on the LAN.
- **Camera credentials**: environment variables only; masked everywhere; never committed; never returned by APIs.
- **Feed access**: decide which roles may view live video (for example Administrator and Security Officer, not Viewer) and audit-log live-view access.
- **No continuous recording** by default. Keep storing only alert snapshots, with the existing retention. If recording is ever added, it needs its own retention and consent rules.
- **Biometric data**: embeddings, enrollment photos and snapshots need consent, defined retention, deletion on departure and encrypted backups. Check local data-protection rules; this is not legal advice.
- **Any future camera-management UI**: Administrator only, scheme allow-list (`rtsp`, `rtsps`, device index, local file path under a fixed folder), and no ability to reach arbitrary internal URLs.

---

## 12. Implementation Roadmap

Each phase has acceptance criteria and a rollback.

### Phase 0: Prerequisites (about 0.5 day)

- Load `.env` (`load_env()` in `utils/runtime_config.py`) in `app.py` and `wsgi.py`; split `.env.local.example` and `.env.production.example`.
- Wire `settings.yaml` into the tracker **[gap.md #4]**; add `lap` to requirements; fix OpenCV duplication; replace `$ProjectRoot` with `$PSScriptRoot`.
- Fix the Postgres tracker alignment if Postgres is used **[gap.md #2]**.
- Add `tools/gpu_check.py` and `tools/benchmark_inference.py`.
- **Accept**: app runs from any folder on local HTTP with no manual env edits; existing 9 tests pass.

### Phase 1: CUDA install and GPU YOLO (about 0.5 to 1 day)

- Requirements split, `installer.ps1 -ComputeMode`, index probing, OpenCV fix, pre-flight, `runtime/compute.json`.
- `InferenceEngine` and `resolve_device` used by `OccupancyTracker`, with OOM fallback.
- **Accept**: `torch.cuda.is_available()` is true, `cv2.face` exists, `nvidia-smi` shows `python.exe` using the GPU, and a replay video gives the same entry/exit counts on CPU and CUDA within a small tolerance.
- **Rollback**: `inference.device: cpu`.

### Phase 2a: Multi-camera engine (about 1.5 to 2.5 days)

- `CameraReader`, `CameraPipeline`, `OccupancyCoordinator`, `DbWriter`, `MultiCameraManager`, lock file.
- `camera_id` migrations (use the existing check-then-`ALTER TABLE` pattern; SQLite has no `ADD COLUMN IF NOT EXISTS`), plus an index on `(camera_id, timestamp)`.
- Config validation and credential masking.
- **Accept**: with the browser closed, a test walk across a line is recorded with the right `camera_id`; two cameras run at once with independent track IDs; unplugging and replugging a camera recovers without a restart.
- **Rollback**: `runtime.multi_camera_enabled: false` restores the legacy manager.

### Phase 2b: Grid UI, health and alerts (about 1 day)

- Snapshot endpoint, grid and focus views, `/api/live-status`, GPU and camera cards, `CAMERA_OFFLINE` and `CAMERA_FROZEN` alerts, Waitress thread setting.
- **Accept**: 6 browser tabs open on the dashboard do not slow tracking or block other pages; adding viewers does not raise GPU load.

### Phase 2c: Launcher and service (about 0.5 day)

- `run_local.ps1`, graceful shutdown, optional scheduled task.
- **Accept**: reboot brings the system up with cameras recording events and no manual step.

### Phase 3: Recognition upgrade (about 1 to 3 days, staged)

- Stage A guard, Stage B SFace, `face_embeddings` table, enrollment embedding, re-embed job, `eval_recognition.py`, threshold calibration. Stage C only if Stage B results are not good enough.
- **Accept**: on your labeled door images, the wrong-identity rate is near zero at the chosen threshold; LBPH remains selectable.
- **Rollback**: `recognition.backend: lbph`.

### Phase 4: Optional (as needed)

Web line calibration, polygon zones, shared batched inference, TensorRT, hardware decode, attendance check-out, camera management UI.

---

## 13. Test Plan

**Automated**

1. **Track isolation**: two pipelines fed identical detections produce independent IDs and counts.
2. **Coordinator race**: threads fire simultaneous entries and exits across cameras; the invariant `current_occupancy == known_inside + unknown_inside` always holds and occupancy never goes below zero.
3. **Direction and role rules**: `entry_only` ignores exits; `monitor_only` never changes counts.
4. **Identity set**: enter on camera 0, exit on camera 1, occupancy returns to its original value.
5. **Config**: invalid or missing values, missing env variables and masked credentials all produce clear errors.
6. **DbWriter**: many concurrent enqueues produce no lost writes and no `database is locked`.
7. **CPU vs CUDA parity** on the same replay video.
8. **Migrations**: running them twice is safe; Postgres and SQLite both work.

**Manual / soak** 9. Close all browsers, cross the line, reopen and confirm the events. 10. Unplug USB, kill RTSP, block network: status changes, alert raised, recovery without restart. 11. Run 8 hours; VRAM and RAM stay flat (no leak), no growing queue. 12. Open 10 viewers; tracking FPS unchanged. 13. Start a second instance (`main.py`): it refuses cleanly because of the lock. 14. Fresh Windows user account install from `installer.ps1` with and without an NVIDIA GPU.

---

## 14. Risk Register

| Risk                                                                 | Likelihood              | Impact                 | Mitigation                                               |
| -------------------------------------------------------------------- | ----------------------- | ---------------------- | -------------------------------------------------------- |
| Torch CUDA wheel for the pinned version is not on the expected index | Medium                  | Install ends on CPU    | Index probing, `-CudaIndex` override, clear warning      |
| Large downloads (about 3 GB) fail or are blocked                     | Medium                  | Incomplete install     | Disk and size warning, retry, wheel cache for offline    |
| `onnxruntime-gpu` cannot find CUDA/cuDNN                             | High if used            | Stage C unavailable    | Preload strategy, CPU provider fallback, stay on Stage B |
| InsightFace licensing                                                | Medium                  | Legal exposure         | Decide before adopting; prefer permissive models         |
| CPU is the bottleneck (decode, JPEG)                                 | High at 4+ cameras      | Low FPS                | Sub-streams, capture-width cap, lazy encode, benchmark   |
| MJPEG streams starve the web server                                  | High if grid uses MJPEG | Console freezes        | Snapshot polling, more Waitress threads                  |
| SQLite lock contention                                               | Medium                  | Lost or delayed events | Single DbWriter, busy timeout                            |
| Two processes open the same camera                                   | Medium                  | Black frames, errors   | Lock file                                                |
| Camera credentials leak                                              | Medium                  | Account compromise     | Env vars, masking, `.gitignore`                          |
| Windows Store Python breaks service mode                             | Medium                  | No auto-start          | Standalone Python via `uv`                               |
| Cameras mis-aimed so line crossing is unreliable                     | High at first           | Wrong counts           | Per-camera tuning, calibration UI later, pilot logging   |

---

## 15. What to Use: Quick Reference

| Need                            | Use                                                               | Notes                                |
| ------------------------------- | ----------------------------------------------------------------- | ------------------------------------ |
| GPU inference                   | PyTorch CUDA wheels in `.venv`, `ultralytics` `device=`/`half=`   | No CUDA Toolkit install              |
| Wheel selection                 | Installer probes indexes and verifies                             | Never hardcode one index             |
| Multi-camera tracking           | One YOLO instance per camera                                      | Batching only after benchmark        |
| Camera capture                  | One reader thread per source, newest frame only                   | DSHOW and MJPG for USB, TCP for RTSP |
| Web streaming                   | Snapshot polling for grid, MJPEG for focus                        | Raise Waitress threads               |
| DB access                       | Single `DbWriter` thread                                          | SQLite WAL, busy timeout             |
| Process safety                  | `filelock` lock file                                              | One owner of the cameras             |
| GPU telemetry                   | `nvidia-ml-py` (`pynvml`), fallback `torch.cuda`                  | Optional at runtime                  |
| Face recognition, first upgrade | OpenCV YuNet + SFace                                              | CPU, no new dependency               |
| Face recognition, if needed     | ArcFace-class ONNX via `onnxruntime-gpu`                          | Check license, CUDA libraries        |
| Secrets                         | `.env` with `${VAR}` substitution in YAML                         | Masked in logs and UI                |
| Rollback                        | `multi_camera_enabled`, `inference.device`, `recognition.backend` | Keep legacy paths until accepted     |
| Reproducibility                 | `requirements.lock`, wheel cache                                  | Offline-friendly                     |

---

## 16. Decisions Needed From You

1. How many cameras, and are they USB, RTSP, or both? What resolutions do the RTSP sub-streams offer?
2. Does each camera cover a separate building entrance (counts toward one building occupancy), or are some interior or attendance-only?
3. Are any doors one-way?
4. Who may watch live video, and for how long may alert snapshots and embeddings be kept?
5. Is the system for internal company use (affects model license choice for Stage C)?
6. Should the PC auto-start the system on boot (scheduled task or service)?

---

## 17. Done Criteria

- [ ] `.\installer.ps1 -ComputeMode Auto` on a clean GPU PC ends with CUDA available, `cv2.face` present and a passing warmup; on a PC without a GPU it completes on CPU with a warning
- [ ] `requirements.lock` reproduces the install offline
- [ ] `/system-health` shows device, VRAM, utilization and per-camera status
- [ ] All enabled cameras run with every browser closed; events carry the correct `camera_id`
- [ ] Grid with 6 tabs open does not affect tracking or page loads
- [ ] Track IDs and counts are isolated per camera; occupancy invariant holds under concurrent crossings
- [ ] Camera unplug, replug and network loss recover automatically and raise alerts
- [ ] Credentials appear nowhere in the repo, logs, API or UI
- [ ] Second process cannot open the cameras
- [ ] Rollback switches verified for GPU, multi-camera and recognition
- [ ] Measured benchmark numbers replace the estimates in Section 10
- [ ] Recognition wrong-identity rate measured on your door images and thresholds set from the sweep
