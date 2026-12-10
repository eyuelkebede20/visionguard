# VisionGuard AI - Free Cloud Dashboard Container (Flask + Waitress + PostgreSQL)
# Runs in lightweight CLOUD_DASHBOARD_ONLY mode (<= 512 MB RAM) without PyTorch/YOLOv8 bloat.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    FLASK_HOST=0.0.0.0 \
    PORT=5000 \
    CLOUD_DASHBOARD_ONLY=1 \
    FORCE_HTTPS=1 \
    SESSION_COOKIE_SECURE=1 \
    TEMP=/app/config/temp \
    TMP=/app/config/temp

# Minimal system libraries for headless OpenCV, PostgreSQL client backups, and health probes
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    postgresql-client \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-cloud.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-cloud.txt \
    && pip uninstall -y opencv-python >/dev/null 2>&1 || true

COPY . .

RUN mkdir -p /app/config/temp /app/database/backups \
             /app/face_database /app/models /app/reports/pending_snapshots /app/logs \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-5000}/health" || exit 1

CMD ["python", "wsgi.py"]
