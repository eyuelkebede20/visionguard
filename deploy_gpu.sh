#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

COMPOSE_FILE="docker-compose.gpu.yml"
ENV_FILE=".env.gpu"
ENV_TEMPLATE=".env.gpu.example"

ACTION="up"
DO_BUILD=0
USE_POSTGRES=0
WEBCAM_DEV=""

while [ $# -gt 0 ]; do
    case "$1" in
        --build|--rebuild)
            DO_BUILD=1
            shift
            ;;
        --postgres)
            USE_POSTGRES=1
            shift
            ;;
        --webcam)
            WEBCAM_DEV="${2:-/dev/video0}"
            shift 2
            ;;
        --verify-gpu)
            ACTION="verify"
            shift
            ;;
        --logs)
            ACTION="logs"
            shift
            ;;
        --stop|--down)
            ACTION="down"
            shift
            ;;
        -h|--help)
            cat <<'EOF'
Usage: ./deploy_gpu.sh [options]

Options:
  --build, --rebuild     Build (or rebuild) the GPU Docker image before starting
  --webcam /dev/video0   Pass a Linux USB webcam device into the container
  --postgres             Start optional PostgreSQL 16 service alongside VisionGuard
  --verify-gpu           Run inside-container CUDA + OpenCV + YOLO warmup verification
  --logs                 Tail container logs
  --stop, --down         Stop and remove running compose containers
EOF
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

command -v docker >/dev/null 2>&1 || { echo "[ERROR] Docker is not installed or not in PATH." >&2; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "[ERROR] Docker Compose v2 ('docker compose') is required." >&2; exit 1; }

COMPOSE_ARGS=(-f "$COMPOSE_FILE")
[ "$USE_POSTGRES" -eq 1 ] && COMPOSE_ARGS+=(--profile postgres)

if [ "$ACTION" = "down" ]; then
    docker compose "${COMPOSE_ARGS[@]}" down
    exit 0
fi

if [ "$ACTION" = "logs" ]; then
    docker compose "${COMPOSE_ARGS[@]}" logs -f --tail=100
    exit 0
fi

if [ "$ACTION" = "verify" ]; then
    echo "[CHECK] Verifying CUDA, YOLOv8, ONNX Runtime GPU, and OpenCV inside visionguard-gpu..."
    docker compose "${COMPOSE_ARGS[@]}" exec visionguard-gpu python tools/gpu_check.py --require-cuda
    docker compose "${COMPOSE_ARGS[@]}" exec visionguard-gpu python -c "import onnxruntime as ort; print('[ORT] Providers:', ort.get_available_providers())"
    exit 0
fi

# Pre-flight GPU visibility check
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[HOST GPU] $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -n 1)"
else
    echo "[WARN] 'nvidia-smi' not found on host; container will fall back to CPU unless NVIDIA drivers + Container Toolkit are configured."
fi

if ! docker info 2>/dev/null | grep -qi "nvidia"; then
    echo "[WARN] NVIDIA Container Runtime not listed in 'docker info'. If GPU fails to attach, install 'nvidia-container-toolkit' and run: sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
fi

# Create .env.gpu from template on first deploy with a fresh FLASK_SECRET_KEY + matching UID/GID
if [ ! -f "$ENV_FILE" ]; then
    cp "$ENV_TEMPLATE" "$ENV_FILE"
    if command -v openssl >/dev/null 2>&1; then
        SECRET_HEX="$(openssl rand -hex 32)"
    elif command -v python3 >/dev/null 2>&1; then
        SECRET_HEX="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
    else
        SECRET_HEX="$(tr -dc 'a-f0-9' </dev/urandom | head -c 64)"
    fi
    sed -i "s|replace-with-64-hex-characters-generated-via-python-secrets|${SECRET_HEX}|" "$ENV_FILE"
    sed -i "s|^PUID=.*|PUID=$(id -u)|" "$ENV_FILE"
    sed -i "s|^PGID=.*|PGID=$(id -g)|" "$ENV_FILE"
    echo "[ENV] Created $ENV_FILE with generated FLASK_SECRET_KEY and host UID/GID ($(id -u):$(id -g))."
fi

mkdir -p \
    config/temp config/torchinductor \
    database/backups \
    face_database captured_photos \
    models/onnx \
    reports/pending_snapshots \
    runtime logs videos/uploads

if [ -n "$WEBCAM_DEV" ]; then
    if [ ! -e "$WEBCAM_DEV" ]; then
        echo "[ERROR] Requested webcam device '$WEBCAM_DEV' does not exist on this host." >&2
        exit 1
    fi
    cat > runtime/docker-compose.webcam.yml <<EOF
services:
  visionguard-gpu:
    devices:
      - "${WEBCAM_DEV}:${WEBCAM_DEV}"
EOF
    COMPOSE_ARGS+=(-f runtime/docker-compose.webcam.yml)
    echo "[CAM] Passing host webcam device ${WEBCAM_DEV} into container."
fi

UP_ARGS=(up -d)
if [ "$DO_BUILD" -eq 1 ] || ! docker image inspect visionguard-ai:gpu >/dev/null 2>&1; then
    UP_ARGS+=(--build)
fi

echo "[DEPLOY] Starting VisionGuard AI GPU stack..."
docker compose "${COMPOSE_ARGS[@]}" "${UP_ARGS[@]}"

HOST_PORT="$(grep -E '^HOST_PORT=' "$ENV_FILE" | head -n 1 | cut -d= -f2 || true)"
HOST_PORT="${HOST_PORT:-5000}"

echo "[WAIT] Waiting for http://127.0.0.1:${HOST_PORT}/health ..."
for _ in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:${HOST_PORT}/health" >/dev/null 2>&1; then
        echo "[READY] VisionGuard AI is live at http://127.0.0.1:${HOST_PORT}"
        echo "        Run './deploy_gpu.sh --verify-gpu' to test full CUDA warmup inside the container."
        exit 0
    fi
    sleep 2
done

echo "[WARN] Server did not answer /health within 60s; check logs with: ./deploy_gpu.sh --logs"
exit 1
