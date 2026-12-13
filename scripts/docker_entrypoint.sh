#!/usr/bin/env bash
set -euo pipefail

# Add PyTorch-bundled NVIDIA CUDA/cuDNN library dirs to LD_LIBRARY_PATH if present
NVIDIA_LIBS=""
for d in /opt/venv/lib/python*/site-packages/nvidia/*/lib; do
    if [ -d "$d" ]; then
        NVIDIA_LIBS="${NVIDIA_LIBS:+${NVIDIA_LIBS}:}$d"
    fi
done
if [ -n "$NVIDIA_LIBS" ]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIBS}:${LD_LIBRARY_PATH:-}"
fi

# Ensure writable application directories exist (even with fresh host bind mounts)
mkdir -p \
    /app/config/temp \
    /app/config/torchinductor \
    /app/database/backups \
    /app/face_database \
    /app/captured_photos \
    /app/models/onnx \
    /app/reports/pending_snapshots \
    /app/runtime \
    /app/logs \
    /app/videos/uploads

# Clear stale file lock left behind by an unclean container exit
rm -f /app/runtime/cameras.lock

# Seed cached default weights/config into blank host bind mounts
if [ -d /opt/visionguard_cache/onnx ]; then
    for f in /opt/visionguard_cache/onnx/*.onnx; do
        [ -f "$f" ] || continue
        base="$(basename "$f")"
        if [ ! -f "/app/models/onnx/${base}" ]; then
            echo "[INIT] Seeding /app/models/onnx/${base}..."
            cp -f "$f" "/app/models/onnx/${base}"
        fi
    done
fi

if [ ! -f /app/yolov8n.pt ] && [ -f /opt/visionguard_cache/yolov8n.pt ]; then
    echo "[INIT] Seeding /app/yolov8n.pt..."
    cp -f /opt/visionguard_cache/yolov8n.pt /app/yolov8n.pt
fi

if [ ! -f /app/config/settings.yaml ] && [ -f /opt/visionguard_cache/settings.yaml ]; then
    echo "[INIT] Seeding /app/config/settings.yaml..."
    cp -f /opt/visionguard_cache/settings.yaml /app/config/settings.yaml
fi

# Optionally adjust appuser UID/GID and ensure access to /dev/video* and writable dirs before dropping privileges
if [ "$(id -u)" -eq 0 ]; then
    if [ -n "${PUID:-}" ] && [ "${PUID}" != "$(id -u appuser)" ]; then
        usermod -o -u "${PUID}" appuser >/dev/null 2>&1 || true
    fi
    if [ -n "${PGID:-}" ] && [ "${PGID}" != "$(id -g appuser)" ]; then
        groupmod -o -g "${PGID}" appuser >/dev/null 2>&1 || true
    fi

    # Match host /dev/video* GID if a USB camera is passed into the container
    for vdev in /dev/video*; do
        [ -e "$vdev" ] || continue
        vgid="$(stat -c '%g' "$vdev" 2>/dev/null || true)"
        if [ -n "$vgid" ] && [ "$vgid" != "0" ]; then
            if ! getent group "$vgid" >/dev/null 2>&1; then
                groupadd -g "$vgid" hostvideo >/dev/null 2>&1 || true
            fi
            gname="$(getent group "$vgid" | cut -d: -f1)"
            [ -n "$gname" ] && usermod -aG "$gname" appuser >/dev/null 2>&1 || true
        fi
    done

    chown -R appuser:appuser \
        /app/config \
        /app/database \
        /app/face_database \
        /app/captured_photos \
        /app/models \
        /app/reports \
        /app/runtime \
        /app/logs \
        /app/videos \
        /app/yolov8n.pt || true

    echo "[GPU] Running container GPU & OpenCV pre-flight check..."
    if [ "${REQUIRE_GPU:-0}" = "1" ]; then
        gosu appuser python /app/tools/gpu_check.py --skip-warmup --require-cuda
    else
        gosu appuser python /app/tools/gpu_check.py --skip-warmup || true
    fi
    gosu appuser python -c "import onnxruntime as ort; print('[ORT] Providers:', ort.get_available_providers())" || true

    exec gosu appuser "$@"
fi

echo "[GPU] Running container GPU & OpenCV pre-flight check..."
if [ "${REQUIRE_GPU:-0}" = "1" ]; then
    python /app/tools/gpu_check.py --skip-warmup --require-cuda
else
    python /app/tools/gpu_check.py --skip-warmup || true
fi
python -c "import onnxruntime as ort; print('[ORT] Providers:', ort.get_available_providers())" || true

exec "$@"
