"""
AI Human Recognition System - Hardened Production Flask Application
===================================================================
Production web console integrating:
- Initial administrator provisioning (/setup) with zero hardcoded credentials
- Forced password change on first login (/change-password) & strong password policy
- Role-Based Access Control (Administrator, Security Officer, Viewer)
- Comprehensive audit logging (audit_logs table) for all user actions
- Face enrollment biometric quality checks (blur, lighting, single-face validation)
- Passive anti-spoofing detection & SPOOF_ATTEMPT security alerting
- Automated SQLite BackupScheduler & System Health / Recovery dashboard
"""

import base64
import csv
import io
import logging
import os
import re
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta
from functools import wraps
from logging.handlers import RotatingFileHandler
from urllib.parse import urlparse

import cv2
import numpy as np
import psutil
from flask import (
    Flask,
    Response,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_wtf.csrf import CSRFProtect
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

# ---------------------------------------------------------------------------
# Project Paths & Isolated Runtime Environment (before ML/YOLO imports)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.runtime_config import get_port, load_env  # noqa: E402
from utils.simulated_camera import SimulatedCamera  # noqa: E402
from utils.snapshot_clusters import cluster_active_identity_alerts  # noqa: E402

load_env(PROJECT_ROOT)

CONFIG_DIR = os.path.join(PROJECT_ROOT, "config")
TEMP_DIR = os.path.join(CONFIG_DIR, "temp")
INDUCTOR_DIR = os.path.join(CONFIG_DIR, "torchinductor")
for _d in (TEMP_DIR, INDUCTOR_DIR):
    try:
        os.makedirs(_d, exist_ok=True)
    except OSError:
        pass

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", INDUCTOR_DIR)
os.environ.setdefault("YOLO_CONFIG_DIR", CONFIG_DIR)
try:
    _probe = os.path.join(TEMP_DIR, ".write_probe")
    with open(_probe, "w", encoding="utf-8") as _pf:
        _pf.write("ok")
    os.remove(_probe)
    os.environ.setdefault("TEMP", TEMP_DIR)
    os.environ.setdefault("TMP", TEMP_DIR)
    tempfile.tempdir = os.environ["TEMP"]
except OSError:
    pass

from camera_engine.manager import MultiCameraManager
from database.backup_manager import BackupManager, BackupScheduler
from database.db_manager import (
    DatabaseManager,
    DuplicatePersonError,
    get_face_database_dir,
    get_face_trainer_path,
    get_label_map_path,
    get_settings_path,
    load_settings,
)
from inference.device import get_gpu_status
from inference.face_recognizer import StagedFaceRecognizer
from models.recognition.face_quality import evaluate_face_image_quality
from models.recognition.train_model import train_face_model

# ---------------------------------------------------------------------------
# Configuration, Roles & Flask Initialization
# ---------------------------------------------------------------------------
SETTINGS = load_settings()
LATE_THRESHOLD = SETTINGS.get("attendance", {}).get("late_threshold", "09:00:00")
CAPACITY_LIMIT = int(SETTINGS.get("security", {}).get("capacity_limit", 50))
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
EDGE_SNAPSHOT_MAX_BYTES = 8 * 1024 * 1024
EDGE_SNAPSHOT_MAX_PIXELS = 16_000_000
_EDGE_SNAPSHOT_LOCK = threading.Lock()
MAINTENANCE_MODE = threading.Event()
_INFLIGHT_COND = threading.Condition()
_INFLIGHT_ACTIVE = 0


def _enter_inflight():
    """Track in-flight requests so a restore can wait for writes to drain."""
    global _INFLIGHT_ACTIVE
    with _INFLIGHT_COND:
        _INFLIGHT_ACTIVE += 1
    g._inflight_entered = True


def _drain_inflight(timeout=30.0):
    """Wait until only the current request remains in flight."""
    with _INFLIGHT_COND:
        return _INFLIGHT_COND.wait_for(lambda: _INFLIGHT_ACTIVE <= 1, timeout=timeout)
VIDEOS_DIR = os.path.join(PROJECT_ROOT, "videos")
VIDEO_UPLOADS_DIR = os.path.join(VIDEOS_DIR, "uploads")
CAPTURED_PHOTOS_DIR = os.path.join(PROJECT_ROOT, "captured_photos")
MULTI_CAMERA_ENABLED = os.environ.get(
    "MULTI_CAMERA_ENABLED",
    "1" if SETTINGS.get("runtime", {}).get("multi_camera_enabled", True) else "0",
).lower() in ("1", "true", "yes")

ROLE_ADMIN = "Administrator"
ROLE_SECURITY = "Security Officer"
ROLE_VIEWER = "Viewer"
VALID_ROLES = (ROLE_ADMIN, ROLE_SECURITY, ROLE_VIEWER)


def _load_or_create_secret_key():
    """Return secret key from env or persist a generated key inside config/."""
    env_key = os.environ.get("FLASK_SECRET_KEY")
    if env_key:
        return env_key
    key_file = os.path.join(CONFIG_DIR, ".flask_secret")
    if os.path.exists(key_file):
        try:
            with open(key_file, "r", encoding="utf-8") as f:
                existing = f.read().strip()
                if existing:
                    return existing
        except OSError:
            pass
    generated = secrets.token_hex(32)
    try:
        with open(key_file, "w", encoding="utf-8") as f:
            f.write(generated)
    except OSError:
        pass
    return generated


app = Flask(__name__, template_folder="templates", static_folder="static")
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
app.secret_key = _load_or_create_secret_key()
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=7)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
FORCE_HTTPS = os.environ.get("FORCE_HTTPS", "0").lower() in ("1", "true", "yes")
CLOUD_DASHBOARD_ONLY = os.environ.get("CLOUD_DASHBOARD_ONLY", "0").lower() in ("1", "true", "yes")
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("SESSION_COOKIE_SECURE", "1" if FORCE_HTTPS else "0").lower() in ("1", "true", "yes")
app.config["WTF_CSRF_TIME_LIMIT"] = 3600

csrf = CSRFProtect(app)
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)

# Structured Cloud & File Logging
_log_level = getattr(logging, os.environ.get("LOG_LEVEL", SETTINGS.get("system", {}).get("log_level", "INFO")).upper(), logging.INFO)
_log_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
_stream_handler = logging.StreamHandler(sys.stdout)
_stream_handler.setFormatter(_log_fmt)
app.logger.setLevel(_log_level)
if not app.logger.handlers:
    app.logger.addHandler(_stream_handler)
try:
    _log_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(_log_dir, exist_ok=True)
    _file_handler = RotatingFileHandler(os.path.join(_log_dir, "app.log"), maxBytes=5 * 1024 * 1024, backupCount=5)
    _file_handler.setFormatter(_log_fmt)
    app.logger.addHandler(_file_handler)
except OSError:
    pass

db = DatabaseManager()
backup_manager = BackupManager(
    db_path=None if db.is_postgres else db.db_path,
    database_url=db.database_url if db.is_postgres else None,
    retention_days=SETTINGS.get("backup", {}).get("retention_days", 30),
    max_backups=SETTINGS.get("backup", {}).get("max_backups", 50),
)
backup_scheduler = BackupScheduler(
    backup_manager=backup_manager,
    interval_hours=SETTINGS.get("backup", {}).get("interval_hours", 24),
    check_interval_sec=int(os.environ.get("BACKUP_CHECK_INTERVAL_SEC", "300")),
)
if SETTINGS.get("backup", {}).get("auto_backup_enabled", True):
    try:
        backup_scheduler.start()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# User Provisioning, Password Policy & RBAC Helpers
# ---------------------------------------------------------------------------
def init_auth_users():
    """Initialize app_users schema and optional env-bootstrapped admin (no default passwords)."""
    with db.get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS app_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT DEFAULT 'Viewer',
                must_change_password INTEGER DEFAULT 0,
                is_active INTEGER DEFAULT 1,
                session_version INTEGER DEFAULT 1,
                failed_attempts INTEGER DEFAULT 0,
                locked_until TEXT,
                last_login TEXT,
                password_updated_at TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

    cols = db.get_table_columns("app_users")
    with db.get_connection() as conn:
        for col_name, ddl in (
            ("must_change_password", "ALTER TABLE app_users ADD COLUMN must_change_password INTEGER DEFAULT 0"),
            ("is_active", "ALTER TABLE app_users ADD COLUMN is_active INTEGER DEFAULT 1"),
            ("session_version", "ALTER TABLE app_users ADD COLUMN session_version INTEGER DEFAULT 1"),
            ("failed_attempts", "ALTER TABLE app_users ADD COLUMN failed_attempts INTEGER DEFAULT 0"),
            ("locked_until", "ALTER TABLE app_users ADD COLUMN locked_until TEXT"),
            ("last_login", "ALTER TABLE app_users ADD COLUMN last_login TEXT"),
            ("password_updated_at", "ALTER TABLE app_users ADD COLUMN password_updated_at TEXT"),
        ):
            if col_name not in cols:
                conn.execute(ddl)

        count = conn.execute("SELECT COUNT(*) FROM app_users").fetchone()[0]
        if count == 0:
            env_user = os.environ.get("BOOTSTRAP_ADMIN_USERNAME", "").strip()
            env_pass = os.environ.get("BOOTSTRAP_ADMIN_PASSWORD", "")
            if env_user and env_pass:
                force_change = 0 if os.environ.get("BOOTSTRAP_FORCE_CHANGE", "1") == "0" else 1
                conn.execute(
                    """
                    INSERT INTO app_users (username, password_hash, role, must_change_password)
                    VALUES (?, ?, ?, ?)
                    """,
                    (env_user, generate_password_hash(env_pass), ROLE_ADMIN, force_change),
                )


init_auth_users()


def _has_any_users():
    with db.get_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM app_users").fetchone()[0] > 0


def _validate_password_strength(password):
    """Enforce production password complexity rules."""
    if not password or len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not re.search(r"[A-Z]", password):
        return False, "Password must include at least one uppercase letter."
    if not re.search(r"[a-z]", password):
        return False, "Password must include at least one lowercase letter."
    if not re.search(r"\d", password):
        return False, "Password must include at least one digit."
    return True, "OK"


def _audit(action, target="", details="", status="SUCCESS", username=None, role=None):
    """Record user or security action in the SQLite audit_logs table."""
    try:
        actor = username or session.get("username", "anonymous")
        actor_role = role or session.get("role", "Unauthenticated")
        ip_addr = request.headers.get("X-Forwarded-For", request.remote_addr or "")
        db.record_audit_log(
            username=actor,
            role=actor_role,
            action=action,
            target=target,
            details=details,
            ip_address=ip_addr,
            status=status,
        )
    except Exception:
        pass


def login_required(view_func):
    """Protect authenticated routes and redirect unauthenticated requests to login/setup."""

    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            if not _has_any_users():
                return redirect(url_for("setup"))
            flash("Please sign in to access the console.", "warning")
            return redirect(url_for("login", next=request.path))
        return view_func(*args, **kwargs)

    return wrapped


def role_required(*allowed_roles):
    """Enforce role-based access control and audit denied attempts."""

    def decorator(view_func):
        @wraps(view_func)
        def wrapped(*args, **kwargs):
            role = session.get("role")
            if role not in allowed_roles:
                _audit(
                    "ACCESS_DENIED",
                    target=request.path,
                    details=f"Role '{role}' attempted action requiring {allowed_roles}",
                    status="DENIED",
                )
                if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                    return jsonify({"ok": False, "error": "Insufficient role permissions."}), 403
                return (
                    render_template(
                        "403.html",
                        required_roles=", ".join(allowed_roles),
                        current_role=role or "None",
                    ),
                    403,
                )
            return view_func(*args, **kwargs)

        return wrapped

    return decorator


_CLIENTS_LOCK = threading.Lock()
_ACTIVE_CLIENTS = {}


def _classify_device(user_agent):
    ua = (user_agent or "").lower()
    if "ipad" in ua or "tablet" in ua or ("android" in ua and "mobile" not in ua):
        return "Tablet"
    if "android" in ua or "iphone" in ua or "mobile" in ua:
        return "Phone"
    if "windows" in ua or "macintosh" in ua or "x11" in ua:
        return "PC"
    return "Client"


def _record_connected_client():
    if request.endpoint in ("static", "favicon"):
        return
    ip = (request.headers.get("X-Forwarded-For") or request.remote_addr or "127.0.0.1").split(",")[0].strip()
    dev_type = _classify_device(request.headers.get("User-Agent", ""))
    now = time.time()
    with _CLIENTS_LOCK:
        _ACTIVE_CLIENTS[(ip, dev_type)] = now


def _get_connected_clients(window_sec=300):
    now = time.time()
    cutoff = now - window_sec
    devices = []
    with _CLIENTS_LOCK:
        stale = [k for k, ts in _ACTIVE_CLIENTS.items() if ts < cutoff]
        for k in stale:
            del _ACTIVE_CLIENTS[k]
        for (ip, dev_type), ts in sorted(_ACTIVE_CLIENTS.items(), key=lambda x: x[1], reverse=True):
            devices.append(
                {
                    "ip": ip,
                    "device_type": dev_type,
                    "last_seen_sec": max(0, int(now - ts)),
                }
            )
    return {"count": len(devices), "devices": devices}


def _get_network_status():
    bind_host = os.environ.get("FLASK_HOST", "0.0.0.0")
    port = get_port(5000)
    interfaces = []
    stats_map = psutil.net_if_stats()
    for iface, addrs in psutil.net_if_addrs().items():
        st = stats_map.get(iface)
        if not st or not st.isup:
            continue
        for addr in addrs:
            if addr.family == socket.AF_INET:
                ip = addr.address
                if ip == "127.0.0.1" or ip.startswith("169.254."):
                    continue
                interfaces.append(
                    {
                        "name": iface,
                        "ip": ip,
                        "url": f"http://{ip}:{port}",
                    }
                )

    wifi_first = [i for i in interfaces if "wi-fi" in i["name"].lower() or "wlan" in i["name"].lower()]
    primary = wifi_first[0] if wifi_first else (interfaces[0] if interfaces else None)
    clients = _get_connected_clients()
    return {
        "online": True,
        "bind_host": bind_host,
        "port": port,
        "lan_enabled": bind_host in ("0.0.0.0", "::"),
        "local_url": f"http://127.0.0.1:{port}",
        "lan_ip": primary["ip"] if primary else None,
        "lan_url": primary["url"] if primary else None,
        "interfaces": interfaces,
        "connected_devices": clients["count"],
        "device_list": clients["devices"],
    }


def _get_user_auth_state(user_id):
    """Return role/is_active/session_version for a user id, or None if the user no longer exists."""
    try:
        with db.get_connection() as conn:
            row = conn.execute(
                """
                SELECT role,
                       COALESCE(is_active, 1) AS is_active,
                       COALESCE(session_version, 1) AS session_version
                FROM app_users
                WHERE id = ?
                """,
                (int(user_id),),
            ).fetchone()
    except (TypeError, ValueError):
        return None
    if not row:
        return None
    return {
        "role": row["role"],
        "is_active": int(row["is_active"]) == 1,
        "session_version": int(row["session_version"]),
    }


@app.before_request
def revalidate_session():
    """Re-check the DB on every request so deactivation, deletion, and role changes apply immediately."""
    if MAINTENANCE_MODE.is_set() and request.endpoint not in {"health", "static"}:
        return jsonify({"ok": False, "error": "Maintenance in progress. Try again shortly."}), 503
    _enter_inflight()
    if "user_id" not in session:
        return None
    if request.endpoint in {"static", "health", "favicon"}:
        return None

    state = _get_user_auth_state(session.get("user_id"))
    if not state or not state["is_active"]:
        session.clear()
        if request.path.startswith("/api/") or request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": False, "error": "Session is no longer valid."}), 401
        return redirect(url_for("login"))

    current_version = session.get("sv")
    if current_version is None:
        # Session created before session_version existed: adopt the DB value once.
        session["sv"] = state["session_version"]
    elif int(current_version) != state["session_version"]:
        session.clear()
        if request.path.startswith("/api/") or request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": False, "error": "Session expired. Please sign in again."}), 401
        flash("Your session expired. Please sign in again.", "warning")
        return redirect(url_for("login"))

    session["role"] = state["role"]
    return None


@app.before_request
def enforce_first_login_password_change():
    """Enforce HTTPS behind proxy when enabled, track clients, and force first-login password rotation."""
    if FORCE_HTTPS and request.endpoint != "health":
        host_only = (request.host or "").split(":")[0].lower()
        if request.scheme == "http" and host_only not in ("127.0.0.1", "localhost"):
            return redirect(request.url.replace("http://", "https://", 1), code=301)

    _record_connected_client()
    if "user_id" in session and session.get("must_change_password"):
        allowed = {"change_password", "logout", "static", "health", "favicon"}
        if request.endpoint not in allowed:
            return redirect(url_for("change_password"))
    return None


@app.after_request
def set_security_headers(resp):
    """Emit HTTP security headers directly from Flask (even without Nginx)."""
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    if FORCE_HTTPS:
        resp.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    resp.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; "
        "img-src 'self' data: blob:; "
        "media-src 'self' blob: mediastream:; "
        "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://fonts.googleapis.com; "
        "font-src 'self' data: https://cdnjs.cloudflare.com https://fonts.gstatic.com; "
        "connect-src 'self';",
    )
    return resp


@app.teardown_request
def _release_inflight(_exc):
    """Decrement the in-flight counter exactly once per request."""
    global _INFLIGHT_ACTIVE
    if not getattr(g, "_inflight_entered", False):
        return
    g._inflight_entered = False
    with _INFLIGHT_COND:
        _INFLIGHT_ACTIVE = max(0, _INFLIGHT_ACTIVE - 1)
        _INFLIGHT_COND.notify_all()


def _is_safe_redirect(target):
    """Validate that a post-login redirect target is a relative local path."""
    if not target:
        return False
    parsed = urlparse(target)
    return not parsed.scheme and not parsed.netloc and target.startswith("/")


# ---------------------------------------------------------------------------
# Live Camera & AI Tracker Stream Manager (Per-Camera Background Workers)
# ---------------------------------------------------------------------------
class _CameraWorker:
    """Dedicated background capture + AI tracking thread for a single camera index."""

    def __init__(self, manager, camera_index, source_override=None, loop_video=False):
        self.manager = manager
        self.camera_index = camera_index
        self.source_override = source_override
        self.loop_video = bool(loop_video)
        self._lock = threading.Lock()
        self._cap = None
        self.using_simulated = False
        self._offline_alert_logged = False
        self._latest_jpeg = None
        self._latest_raw_frame = None
        self._last_client_time = time.time()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"CameraWorker-{camera_index}", daemon=True
        )
        self._thread.start()

    def touch(self):
        self._last_client_time = time.time()

    def _open_capture(self):
        if self.source_override:
            candidates = [self.source_override]
        else:
            candidates = []
            if self.manager.custom_source and self.camera_index == self.manager.primary_index:
                candidates.append(self.manager.custom_source)
            candidates.append(self.camera_index)
            if self.camera_index == self.manager.primary_index and self.manager.fallback_index not in candidates:
                candidates.append(self.manager.fallback_index)

        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        for idx in candidates:
            if isinstance(idx, int) and os.name == "nt":
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(idx)
            if cap is not None and cap.isOpened():
                if not self.source_override:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.manager.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.manager.height)
                self._cap = cap
                self.using_simulated = False
                self._offline_alert_logged = False
                return
            if cap is not None:
                cap.release()

        if self.source_override:
            return

        if self.manager.enable_sim_fallback:
            self._cap = SimulatedCamera(width=self.manager.width, height=self.manager.height)
            self.using_simulated = True
            if not self._offline_alert_logged:
                self._offline_alert_logged = True
                try:
                    db.record_security_alert(
                        alert_type="CAMERA_OFFLINE",
                        severity="HIGH",
                        message=f"Hardware camera #{self.camera_index} offline — switched to simulated failover stream",
                        details=f"Attempted camera indices: {candidates}",
                    )
                except Exception:
                    pass

    def _run(self):
        self._open_capture()
        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                self._open_capture()
            ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if not ok or frame is None:
                if self.source_override and self.loop_video and self._cap is not None:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self._cap.read()
                if not ok or frame is None:
                    time.sleep(0.1)
                    continue

            if frame.shape[1] != self.manager.width or frame.shape[0] != self.manager.height:
                frame = cv2.resize(frame, (self.manager.width, self.manager.height))

            raw_copy = frame.copy()
            annotated = frame
            tracker = self.manager._get_tracker()
            if tracker is not None:
                try:
                    with self.manager._tracker_lock:
                        annotated, _ = tracker.process_frame(frame)
                except Exception:
                    pass

            encoded_ok, buffer = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            with self._lock:
                self._latest_raw_frame = raw_copy
                if encoded_ok:
                    self._latest_jpeg = buffer.tobytes()

            time.sleep(0.03)

    def get_latest_jpeg(self):
        self.touch()
        with self._lock:
            return self._latest_jpeg

    def get_latest_raw_frame(self):
        self.touch()
        with self._lock:
            return None if self._latest_raw_frame is None else self._latest_raw_frame.copy()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


class VideoStreamManager:
    """Thread-safe per-camera capture and OccupancyTracker frame pipeline for /video_feed."""

    def __init__(self):
        cam_cfg = SETTINGS.get("camera", {})
        env_cam = os.environ.get("CAMERA_SOURCE", "").strip()
        self.custom_source = env_cam if env_cam and not env_cam.lstrip("-").isdigit() else None
        self.primary_index = int(env_cam) if env_cam.lstrip("-").isdigit() else int(cam_cfg.get("primary_index", 0))
        self.fallback_index = int(cam_cfg.get("fallback_index", 1))
        self.width = int(cam_cfg.get("frame_width", 1040))
        self.height = int(cam_cfg.get("frame_height", 560))
        self.enable_sim_fallback = bool(cam_cfg.get("enable_simulated_fallback", True))

        self._lock = threading.Lock()
        self._tracker_lock = threading.Lock()
        self._workers = {}
        self._tracker = None
        self._tracker_attempted = False
        self._probe_cache = None
        self._probe_cache_ts = 0.0
        self.active_video_info = None

    def _get_tracker(self):
        if CLOUD_DASHBOARD_ONLY:
            return None
        if self._tracker is None and not self._tracker_attempted:
            self._tracker_attempted = True
            try:
                from occupancy_tracker import OccupancyTracker

                self._tracker = OccupancyTracker(
                    db_path=None if db.is_postgres else db.db_path,
                    capacity_limit=CAPACITY_LIMIT,
                    flow_counting_enabled=_is_flow_counting_enabled(),
                )
            except Exception:
                self._tracker = None
        return self._tracker

    def set_flow_counting_enabled(self, enabled):
        flag = bool(enabled)
        with self._tracker_lock:
            if self._tracker is not None and hasattr(self._tracker, "set_flow_counting_enabled"):
                try:
                    self._tracker.set_flow_counting_enabled(flag)
                except Exception:
                    pass

    def reload_face_model(self):
        with self._tracker_lock:
            if self._tracker is not None:
                try:
                    if hasattr(self._tracker, "refresh_face_gallery"):
                        self._tracker.refresh_face_gallery()
                    elif hasattr(self._tracker, "_init_face_recognizer"):
                        self._tracker._init_face_recognizer()
                except Exception:
                    pass

    def reset_counts(self):
        with self._tracker_lock:
            if self._tracker is not None and hasattr(self._tracker, "reset_counts"):
                self._tracker.reset_counts()
                return True
        db.reset_today_counts()
        return True

    def _get_worker(self, camera_index=None):
        if camera_index is None:
            idx = self.primary_index
        elif isinstance(camera_index, int) or str(camera_index).lstrip("-").isdigit():
            idx = int(camera_index)
        elif str(camera_index).strip() == "cam_video" and "cam_video" in self._workers:
            idx = "cam_video"
        else:
            idx = self.primary_index
        with self._lock:
            worker = self._workers.get(idx)
            if worker is None:
                worker = _CameraWorker(self, idx)
                self._workers[idx] = worker
            else:
                worker.touch()
            return worker

    def activate_video_source(self, video_path, name=None, loop=True, auto_delete_on_stop=False):
        """Start or replace the dynamic looping 'cam_video' replay worker."""
        if CLOUD_DASHBOARD_ONLY:
            raise RuntimeError("Video replay is disabled in CLOUD_DASHBOARD_ONLY mode.")
        abs_path = os.path.abspath(video_path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"Video file not found: {abs_path}")
        cam_id = "cam_video"
        display_name = (name or f"Video Replay: {os.path.basename(abs_path)}").strip()
        with self._lock:
            old_worker = self._workers.pop(cam_id, None)
            if old_worker is not None:
                old_worker.stop()
            self._workers[cam_id] = _CameraWorker(
                self, cam_id, source_override=abs_path, loop_video=loop
            )
            self._probe_cache = None
            info = {
                "id": cam_id,
                "name": display_name,
                "filename": os.path.basename(abs_path),
                "path": abs_path,
                "loop": bool(loop),
                "auto_delete_on_stop": bool(auto_delete_on_stop),
            }
            self.active_video_info = info
            return dict(info)

    def stop_video_source(self):
        """Stop and remove the dynamic 'cam_video' replay worker if active, deleting temp upload if flagged."""
        delete_path = None
        with self._lock:
            if self.active_video_info and self.active_video_info.get("auto_delete_on_stop"):
                delete_path = self.active_video_info.get("path")
            old_worker = self._workers.pop("cam_video", None)
            self._probe_cache = None
            self.active_video_info = None
        if old_worker is not None:
            old_worker.stop()
            if delete_path and os.path.isfile(delete_path):
                try:
                    os.remove(delete_path)
                except OSError:
                    pass
            return True
        return False

    def shutdown(self):
        """Stop every capture worker so the SQLite file can be replaced safely.

        Workers are recreated lazily by ``_get_worker`` after ``start``.
        """
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
            self._probe_cache = None
            self.active_video_info = None
        for worker in workers:
            try:
                worker.stop()
            except Exception:
                pass

    def start(self):
        """Resume after ``shutdown``; workers restart lazily on next access."""
        with self._lock:
            self._probe_cache = None

    def get_latest_raw_frame(self, camera_index=None):
        if CLOUD_DASHBOARD_ONLY:
            return None
        worker = self._get_worker(camera_index=camera_index)
        for _ in range(15):
            frame = worker.get_latest_raw_frame()
            if frame is not None:
                return frame
            time.sleep(0.05)
        return None

    def get_camera_list(self):
        if CLOUD_DASHBOARD_ONLY:
            return [
                {"index": self.primary_index, "name": f"Cam #{self.primary_index} - Main Entrance (Edge Sync)", "online": False, "simulated": False},
                {"index": self.fallback_index, "name": f"Cam #{self.fallback_index} - Fallback Gate (Edge Sync)", "online": False, "simulated": False},
            ]

        now = time.time()
        if self._probe_cache is not None and (now - self._probe_cache_ts) < 10.0:
            return self._probe_cache

        indices = []
        for idx in (self.primary_index, self.fallback_index, 0, 1, 2):
            if idx not in indices:
                indices.append(idx)

        cameras = []
        for idx in indices[:3]:
            worker = self._workers.get(idx)
            if worker is not None:
                hw_online = not worker.using_simulated
                sim = worker.using_simulated
            else:
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
                hw_online = bool(cap is not None and cap.isOpened())
                if cap is not None:
                    cap.release()
                sim = False

            label_suffix = "Main Entrance" if idx == self.primary_index else ("Fallback Gate" if idx == self.fallback_index else f"Device #{idx}")
            if sim:
                label = f"Cam #{idx} - {label_suffix} [Simulated Failover]"
            elif not hw_online and self.enable_sim_fallback and idx == self.primary_index:
                label = f"Cam #{idx} - {label_suffix} [Simulated Failover Ready]"
            else:
                label = f"Cam #{idx} - {label_suffix}"

            cameras.append({
                "index": idx,
                "name": label,
                "online": hw_online or (self.enable_sim_fallback and idx == self.primary_index),
                "hardware_online": hw_online,
                "simulated": sim,
            })

        self._probe_cache = cameras
        self._probe_cache_ts = now
        if self.active_video_info:
            cameras = list(cameras)
            cameras.append({
                "id": "cam_video",
                "index": "cam_video",
                "name": self.active_video_info["name"],
                "online": True,
                "hardware_online": True,
                "simulated": False,
                "status": "VIDEO REPLAY",
            })
        return cameras

    def is_camera_online(self):
        if CLOUD_DASHBOARD_ONLY:
            return False
        if self._workers:
            return any(not w.using_simulated or self.enable_sim_fallback for w in self._workers.values())
        return self.enable_sim_fallback

    def get_latest_detection(self):
        tracker = self._tracker
        if tracker is not None and hasattr(tracker, "get_latest_recognized_employee"):
            try:
                return tracker.get_latest_recognized_employee()
            except Exception:
                return None
        return None

    @staticmethod
    def _render_cloud_standby_frame():
        frame = np.full((360, 640, 3), 24, dtype=np.uint8)
        cv2.rectangle(frame, (18, 18), (622, 342), (59, 130, 246), 2)
        cv2.putText(frame, "VISIONGUARD AI - CLOUD DASHBOARD MODE", (42, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
        cv2.putText(frame, "YOLOv8 + Camera Inference: Local Edge Host", (42, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (16, 185, 129), 2)
        cv2.putText(frame, "Cloud Server: Flask + Waitress + PostgreSQL", (42, 182), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (148, 163, 184), 1)
        cv2.putText(frame, f"UTC/Local Sync Ready | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", (42, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (96, 165, 250), 1)
        cv2.putText(frame, "Run edge_sync.py or main.py locally to stream events", (42, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (203, 213, 225), 1)
        return frame

    def get_latest_jpeg(self, camera_index=None):
        if CLOUD_DASHBOARD_ONLY:
            frame = self._render_cloud_standby_frame()
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            return buf.tobytes() if ok else None
        worker = self._get_worker(camera_index=camera_index)
        return worker.get_latest_jpeg()

    def generate_mjpeg(self, camera_index=None):
        if CLOUD_DASHBOARD_ONLY:
            while True:
                frame = self._render_cloud_standby_frame()
                encoded_ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if encoded_ok:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                    )
                time.sleep(1.0)

        worker = self._get_worker(camera_index=camera_index)
        while True:
            jpeg_bytes = worker.get_latest_jpeg()
            if jpeg_bytes:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                )
            time.sleep(0.04)


if MULTI_CAMERA_ENABLED and not CLOUD_DASHBOARD_ONLY:
    stream_manager = MultiCameraManager(
        db=db,
        settings=SETTINGS,
        cloud_dashboard_only=CLOUD_DASHBOARD_ONLY,
        project_root=PROJECT_ROOT,
    )
else:
    stream_manager = VideoStreamManager()


# ---------------------------------------------------------------------------
# Shared Helpers (Face Enrollment Quality, Retraining, Snapshots, Metrics)
# ---------------------------------------------------------------------------
def _list_employee_face_files(employee_id):
    folder = os.path.join(get_face_database_dir(), str(employee_id))
    if not os.path.isdir(folder):
        return []
    return [
        f
        for f in sorted(os.listdir(folder))
        if os.path.splitext(f)[1].lower() in ALLOWED_IMAGE_EXTENSIONS
    ]


def _save_uploaded_faces(employee_id, file_storages, enforce_quality=True):
    """
    Validate biometric quality and save uploaded face images to face_database/<employee_id>.
    Returns (saved_count, rejected_reasons: list[str]).
    """
    folder = os.path.join(get_face_database_dir(), str(employee_id))
    os.makedirs(folder, exist_ok=True)
    saved_count = 0
    rejected = []
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    for idx, storage in enumerate(file_storages or [], start=1):
        if not storage or not storage.filename:
            continue
        clean_name = secure_filename(storage.filename)
        ext = os.path.splitext(clean_name)[1].lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            rejected.append(f"{clean_name}: unsupported file type")
            continue

        raw_bytes = storage.read()
        if enforce_quality:
            q_ok, q_info = evaluate_face_image_quality(raw_bytes)
            if not q_ok:
                rejected.append(f"{clean_name}: {q_info.get('reason', 'Failed quality check')}")
                continue

        dest_name = f"face_{ts}_{idx:02d}{ext}"
        with open(os.path.join(folder, dest_name), "wb") as out_f:
            out_f.write(raw_bytes)
        saved_count += 1

    return saved_count, rejected


_SHARED_REC_LOCK = threading.Lock()
_SHARED_REC_INSTANCE = None
_SHARED_REC_KEY = None

_LBPH_BG_LOCK = threading.Lock()
_LBPH_BG_RUNNING = False
_LBPH_BG_PENDING = False


def _get_shared_face_recognizer():
    """Return a cached StagedFaceRecognizer keyed by (db_id, backend) to avoid 6s re-init per request."""
    global _SHARED_REC_INSTANCE, _SHARED_REC_KEY
    backend = str(SETTINGS.get("recognition", {}).get("backend", "lbph")).lower()
    key = (id(db), backend)
    with _SHARED_REC_LOCK:
        if _SHARED_REC_INSTANCE is None or _SHARED_REC_KEY != key:
            _SHARED_REC_INSTANCE = StagedFaceRecognizer(db, settings=SETTINGS)
            _SHARED_REC_KEY = key
        return _SHARED_REC_INSTANCE


def _schedule_background_lbph_retrain():
    """Refresh fallback LBPH trainer in background without blocking approval/enrollment responses."""
    global _LBPH_BG_RUNNING, _LBPH_BG_PENDING
    with _LBPH_BG_LOCK:
        _LBPH_BG_PENDING = True
        if _LBPH_BG_RUNNING:
            return
        _LBPH_BG_RUNNING = True

    def _worker():
        global _LBPH_BG_RUNNING, _LBPH_BG_PENDING
        while True:
            with _LBPH_BG_LOCK:
                if not _LBPH_BG_PENDING:
                    _LBPH_BG_RUNNING = False
                    return
                _LBPH_BG_PENDING = False
            try:
                train_face_model(
                    dataset_path=get_face_database_dir(),
                    trainer_path=get_face_trainer_path(),
                    label_map_path=get_label_map_path(),
                )
            except Exception:
                pass

    threading.Thread(target=_worker, name="lbph-bg-retrain", daemon=True).start()


def _safe_retrain_face_model():
    """
    Update face recognition model & live camera gallery cleanly:
    - For sface/arcface_onnx: incrementally embeds only new/changed photos using GPU ORT
      (~0.1-0.5s), refreshes camera galleries in-place, and updates fallback LBPH asynchronously.
    - For lbph: runs train_face_model() and reloads camera recognizers.
    """
    try:
        rec_backend = str(SETTINGS.get("recognition", {}).get("backend", "lbph")).lower()
        if rec_backend in ("sface", "arcface_onnx"):
            rec = _get_shared_face_recognizer()
            if rec.active_backend in ("sface", "arcface_onnx"):
                emb_total = rec.rebuild_embeddings(
                    face_db_dir=get_face_database_dir(),
                    incremental=True,
                )
                stream_manager.reload_face_model()
                _schedule_background_lbph_retrain()
                return True, {
                    "backend": rec.active_backend,
                    "provider": getattr(rec, "execution_provider", "CPU"),
                    "embeddings": emb_total,
                    "employees": len(rec._gallery),
                }

        ok, msg = train_face_model(
            dataset_path=get_face_database_dir(),
            trainer_path=get_face_trainer_path(),
            label_map_path=get_label_map_path(),
        )
        if ok:
            stream_manager.reload_face_model()
        return ok, msg
    except Exception as exc:
        return False, str(exc)


def _resolve_snapshot_file_path(snapshot_path):
    """Validate and resolve a snapshot file safely inside reports/pending_snapshots."""
    if not snapshot_path:
        return None
    norm = str(snapshot_path).replace("\\", "/").lstrip("/")
    if ".." in norm:
        return None
    prefix = "reports/pending_snapshots/"
    rel = norm[len(prefix) :] if norm.startswith(prefix) else os.path.basename(norm)
    snap_dir = os.path.abspath(os.path.join(PROJECT_ROOT, "reports", "pending_snapshots"))
    target = os.path.abspath(os.path.join(snap_dir, rel))
    if not target.startswith(snap_dir + os.sep) or not os.path.isfile(target):
        return None
    return target


def _build_snapshot_url(snapshot_path):
    target = _resolve_snapshot_file_path(snapshot_path)
    if not target:
        return ""
    snap_dir = os.path.abspath(os.path.join(PROJECT_ROOT, "reports", "pending_snapshots"))
    rel = os.path.relpath(target, snap_dir).replace("\\", "/")
    return url_for("serve_snapshot", filename=rel)


def _compute_hourly_occupancy_stats(events):
    hours = [f"{h:02d}:00" for h in range(8, 18)]
    entry_map = {h: 0 for h in hours}
    exit_map = {h: 0 for h in hours}
    occ_map = {h: 0 for h in hours}

    for ev in reversed(events or []):
        time_str = str(ev.get("time", ""))
        hour_key = f"{time_str[:2]}:00" if len(time_str) >= 2 else None
        if hour_key not in entry_map:
            continue
        if str(ev.get("event_type", "")).upper() == "ENTRY":
            entry_map[hour_key] += 1
        elif str(ev.get("event_type", "")).upper() == "EXIT":
            exit_map[hour_key] += 1
        occ_map[hour_key] = int(ev.get("current_occupancy", 0) or 0)

    last_occ = 0
    for h in hours:
        if occ_map[h] == 0 and (entry_map[h] == 0 and exit_map[h] == 0):
            occ_map[h] = last_occ
        else:
            last_occ = occ_map[h]

    return {
        "labels": hours,
        "entries": [entry_map[h] for h in hours],
        "exits": [exit_map[h] for h in hours],
        "occupancy": [occ_map[h] for h in hours],
    }


def _get_departments(employees_list):
    return sorted(
        {
            (emp.get("department") or "").strip()
            for emp in employees_list
            if (emp.get("department") or "").strip()
        }
    )


def _to_confidence_pct(raw_conf, person_type="KNOWN"):
    """Convert raw LBPH distance or cosine similarity (0..1) to a calibrated 0-100% match score."""
    if str(person_type or "UNKNOWN").upper() != "KNOWN":
        return 0.0
    rec_backend = str(SETTINGS.get("recognition", {}).get("backend", "lbph")).lower()
    val = float(raw_conf or 0.0)
    if rec_backend != "lbph" and val <= 1.0:
        if val <= 0.0:
            return 0.0
        sim_thresh = float(SETTINGS.get("recognition", {}).get("similarity_threshold", 0.38) or 0.38)
        if val < sim_thresh:
            return round(max(0.0, (val / max(0.05, sim_thresh)) * 68.0), 1)
        pct = 72.0 + ((val - sim_thresh) / max(0.15, 0.78 - sim_thresh)) * 27.5
        return round(max(72.0, min(99.5, pct)), 1)
    threshold = float(SETTINGS.get("recognition", {}).get("confidence_threshold", 150.0) or 150.0)
    if val <= 0.0:
        return 100.0
    pct = (1.0 - (val / threshold)) * 100.0
    return round(max(0.0, min(100.0, pct)), 1)


def _is_flow_counting_enabled():
    return bool(SETTINGS.get("tracking", {}).get("flow_counting_enabled", False))


def _persist_flow_counting_setting(enabled, settings_path=None):
    """Update runtime SETTINGS and persist tracking.flow_counting_enabled to settings.yaml."""
    flag = bool(enabled)
    SETTINGS.setdefault("tracking", {})["flow_counting_enabled"] = flag
    target = settings_path or get_settings_path()
    yaml_bool = "true" if flag else "false"
    try:
        if os.path.isfile(target):
            with open(target, "r", encoding="utf-8") as f:
                content = f.read()
            if re.search(r"(?m)^(\s*flow_counting_enabled\s*:).*$", content):
                updated = re.sub(
                    r"(?m)^(\s*flow_counting_enabled\s*:\s*)(?:true|false)",
                    rf"\1{yaml_bool}",
                    content,
                )
            elif re.search(r"(?m)^tracking:\s*$", content):
                updated = re.sub(
                    r"(?m)^(tracking:\s*)$",
                    rf"\1\n  flow_counting_enabled: {yaml_bool}",
                    content,
                    count=1,
                )
            else:
                updated = content.rstrip() + f"\ntracking:\n  flow_counting_enabled: {yaml_bool}\n"
            with open(target, "w", encoding="utf-8") as f:
                f.write(updated)
    except OSError:
        pass
    return flag


@app.context_processor
def inject_global_template_context():
    """Populate top navbar notifications, system health, RBAC helpers, and config on every page."""
    try:
        active_alerts = db.get_security_alerts(status="ACTIVE", limit=50)
    except Exception:
        active_alerts = []

    role = session.get("role", ROLE_VIEWER)
    return {
        "active_alert_count": len(active_alerts),
        "recent_alerts": active_alerts[:5],
        "system_status": {"camera_online": stream_manager.is_camera_online()},
        "recognition_config": SETTINGS.get("recognition", {}),
        "current_year": datetime.now().year,
        "current_role": role,
        "can_manage_employees": role == ROLE_ADMIN,
        "can_manage_alerts": role in (ROLE_ADMIN, ROLE_SECURITY),
        "can_view_system_health": role in (ROLE_ADMIN, ROLE_SECURITY),
        "can_admin_system": role == ROLE_ADMIN,
        "cloud_dashboard_only": CLOUD_DASHBOARD_ONLY,
        "flow_counting_enabled": _is_flow_counting_enabled(),
    }


# ---------------------------------------------------------------------------
# Initial Setup, Forced Password Change & Authentication Routes
# ---------------------------------------------------------------------------
@app.route("/favicon.ico")
def favicon():
    """Serve an inline SVG shield icon so browsers never log 404 on /favicon.ico."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="14" fill="#1d4ed8"/>'
        '<path d="M32 12l16 6v14c0 10.5-6.8 19.8-16 22-9.2-2.2-16-11.5-16-22V18l16-6z" '
        'fill="none" stroke="#ffffff" stroke-width="4"/></svg>'
    )
    return Response(svg, mimetype="image/svg+xml")


@app.route("/")
def index():
    if not _has_any_users():
        return redirect(url_for("setup"))
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/setup", methods=["GET", "POST"])
def setup():
    """One-time initial Administrator provisioning when no users exist in SQLite."""
    if _has_any_users():
        flash("System setup is already completed. Please sign in.", "info")
        return redirect(url_for("login"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if len(username) < 3:
            flash("Administrator username must be at least 3 characters.", "danger")
            return render_template("setup.html")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("setup.html")

        strong_ok, msg = _validate_password_strength(password)
        if not strong_ok:
            flash(msg, "danger")
            return render_template("setup.html")

        with db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO app_users (username, password_hash, role, must_change_password, password_updated_at)
                VALUES (?, ?, ?, 0, ?)
                """,
                (
                    username,
                    generate_password_hash(password),
                    ROLE_ADMIN,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )

        _audit(
            "INITIAL_SETUP",
            target=username,
            details="Provisioned initial Administrator account",
            username=username,
            role=ROLE_ADMIN,
        )
        flash("Administrator account created. You may now sign in.", "success")
        return redirect(url_for("login"))

    return render_template("setup.html")


@app.route("/login", methods=["GET", "POST"])
@limiter.limit("5 per minute; 30 per hour", methods=["POST"])
def login():
    if not _has_any_users():
        return redirect(url_for("setup"))

    if "user_id" in session:
        if session.get("must_change_password"):
            return redirect(url_for("change_password"))
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        remember_me = request.form.get("remember_me") in ("1", "true", "on", "yes")

        with db.get_connection() as conn:
            user = conn.execute(
                "SELECT * FROM app_users WHERE LOWER(username) = LOWER(?)",
                (username,),
            ).fetchone()

        if user and user["is_active"] is not None and int(user["is_active"]) == 0:
            _audit("LOGIN_DISABLED", target=username, details="Account deactivated", status="DENIED")
            flash("This account has been deactivated. Contact an Administrator.", "danger")
            return render_template("login.html"), 403

        if user and user["locked_until"]:
            try:
                locked_dt = datetime.strptime(str(user["locked_until"]), "%Y-%m-%d %H:%M:%S")
                if datetime.now() < locked_dt:
                    mins_left = max(1, int((locked_dt - datetime.now()).total_seconds() // 60) + 1)
                    _audit("LOGIN_LOCKED", target=user["username"], details=f"Locked until {user['locked_until']}", status="DENIED")
                    flash(f"Account temporarily locked after repeated failures. Try again in {mins_left} minute(s).", "danger")
                    return render_template("login.html"), 429
            except Exception:
                pass

        if user and check_password_hash(user["password_hash"], password):
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with db.get_connection() as conn:
                conn.execute(
                    "UPDATE app_users SET last_login = ?, failed_attempts = 0, locked_until = NULL WHERE id = ?",
                    (now_str, user["id"]),
                )

            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["role"] = user["role"]
            session["sv"] = int(user["session_version"] if user["session_version"] is not None else 1)
            session["must_change_password"] = bool(user["must_change_password"])
            session.permanent = remember_me

            _audit(
                "LOGIN_SUCCESS",
                target=user["username"],
                details=f"Role={user['role']}, remember_me={remember_me}",
                username=user["username"],
                role=user["role"],
            )

            if session["must_change_password"]:
                flash("Password update required before accessing the console.", "warning")
                return redirect(url_for("change_password"))

            next_url = request.args.get("next") or request.form.get("next")
            if _is_safe_redirect(next_url):
                return redirect(next_url)
            return redirect(url_for("dashboard"))

        if user:
            attempts = int(user["failed_attempts"] or 0) + 1
            locked_until = None
            if attempts >= 5:
                locked_until = (datetime.now() + timedelta(minutes=10)).strftime("%Y-%m-%d %H:%M:%S")
                _audit(
                    "ACCOUNT_LOCKED",
                    target=user["username"],
                    details=f"Locked for 10m after {attempts} failed attempts",
                    status="DENIED",
                )
            with db.get_connection() as conn:
                conn.execute(
                    "UPDATE app_users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                    (attempts, locked_until, user["id"]),
                )

        _audit(
            "LOGIN_FAILED",
            target=username or "unknown",
            details="Invalid credentials submitted",
            status="FAILED",
            username=username or "anonymous",
            role="Unauthenticated",
        )
        flash("Invalid username or password.", "danger")

    return render_template("login.html")


@app.route("/change-password", methods=["GET", "POST"])
@login_required
def change_password():
    """Enforce first-login or voluntary password updates with complexity validation."""
    if request.method == "POST":
        current_pw = request.form.get("current_password", "")
        new_pw = request.form.get("new_password", "")
        confirm_pw = request.form.get("confirm_password", "")

        with db.get_connection() as conn:
            user = conn.execute(
                "SELECT * FROM app_users WHERE id = ?",
                (session["user_id"],),
            ).fetchone()

        if not user or not check_password_hash(user["password_hash"], current_pw):
            _audit("PASSWORD_CHANGE_FAILED", target=session.get("username", ""), status="FAILED")
            flash("Current password is incorrect.", "danger")
            return render_template("change_password.html", forced=bool(session.get("must_change_password")))

        if new_pw != confirm_pw:
            flash("New password and confirmation do not match.", "danger")
            return render_template("change_password.html", forced=bool(session.get("must_change_password")))

        if current_pw == new_pw:
            flash("New password must be different from your current password.", "danger")
            return render_template("change_password.html", forced=bool(session.get("must_change_password")))

        strong_ok, msg = _validate_password_strength(new_pw)
        if not strong_ok:
            flash(msg, "danger")
            return render_template("change_password.html", forced=bool(session.get("must_change_password")))

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        new_session_version = int(user["session_version"] or 1) + 1
        with db.get_connection() as conn:
            conn.execute(
                """
                UPDATE app_users
                SET password_hash = ?, must_change_password = 0, password_updated_at = ?,
                    session_version = ?
                WHERE id = ?
                """,
                (generate_password_hash(new_pw), now_str, new_session_version, user["id"]),
            )

        session["must_change_password"] = False
        # Keep this session valid while invalidating the user's sessions on other devices.
        session["sv"] = new_session_version
        _audit("PASSWORD_CHANGED", target=user["username"], details="Password updated successfully")
        flash("Your password has been updated.", "success")
        return redirect(url_for("dashboard"))

    return render_template("change_password.html", forced=bool(session.get("must_change_password")))


@app.route("/logout")
def logout():
    if "username" in session:
        _audit("LOGOUT", target=session.get("username", ""))
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
# Dashboard Route
# ---------------------------------------------------------------------------
@app.route("/dashboard")
@login_required
def dashboard():
    today = datetime.now().strftime("%Y-%m-%d")
    kpis = db.get_management_kpis(date_str=today, late_threshold=LATE_THRESHOLD)
    cameras = stream_manager.get_camera_list()
    kpis["active_cameras"] = sum(1 for c in cameras if c["online"])
    kpis["total_cameras"] = len(cameras)
    kpis["unknown_faces"] = kpis.get("unknown_inside", 0)

    recent_attendance = db.get_attendance_records(
        date_str=today,
        late_threshold=LATE_THRESHOLD,
    )[:10]

    return render_template(
        "dashboard.html",
        kpis=kpis,
        recent_attendance=recent_attendance,
        cameras=cameras,
        camera_stream_url=url_for("video_feed"),
        network_status=_get_network_status(),
    )


@app.route("/api/network-status")
@login_required
def api_network_status():
    """Return live LAN URLs, bind status, and active connected device count."""
    return jsonify(_get_network_status())


# ---------------------------------------------------------------------------
# Employee Management & Face Enrollment Routes
# ---------------------------------------------------------------------------
@app.route("/employees")
@login_required
def employees():
    search_query = request.args.get("search", "").strip()
    raw_employees = db.get_all_employees()
    enriched = []
    for emp in raw_employees:
        face_files = _list_employee_face_files(emp["employee_id"])
        cap_dir = os.path.join(CAPTURED_PHOTOS_DIR, str(emp["employee_id"]))
        cap_files = (
            [f for f in os.listdir(cap_dir) if os.path.splitext(f)[1].lower() in ALLOWED_IMAGE_EXTENSIONS]
            if os.path.isdir(cap_dir)
            else []
        )
        item = dict(emp)
        item["face_count"] = len(face_files)
        item["captured_count"] = len(cap_files)
        item["photo_url"] = (
            url_for("employee_face_photo", employee_id=emp["employee_id"])
            if face_files
            else None
        )
        enriched.append(item)

    return render_template(
        "employees.html",
        employees=enriched,
        departments=_get_departments(enriched),
        next_employee_id=db.generate_next_employee_id(),
        search_query=search_query,
        cameras=stream_manager.get_camera_list(),
        active_video=getattr(stream_manager, "active_video_info", None),
    )


@app.route("/employees/add", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def add_employee():
    employee_id = request.form.get("employee_id", "").strip() or None
    name = request.form.get("name", "").strip()
    department = request.form.get("department", "").strip()
    position = request.form.get("position", "").strip()
    face_files = request.files.getlist("face_images")

    try:
        created = db.register_employee(
            name=name,
            department=department,
            position=position,
            employee_id=employee_id,
        )
        saved_count, rejected = _save_uploaded_faces(created["employee_id"], face_files)
        if rejected:
            flash("Some uploaded photos failed quality checks: " + "; ".join(rejected), "warning")

        if saved_count > 0:
            ok, msg = _safe_retrain_face_model()
            if ok:
                flash(
                    f"Added {created['name']} ({created['employee_id']}) with {saved_count} quality-verified face image(s) and retrained model.",
                    "success",
                )
            else:
                flash(
                    f"Added {created['name']} ({created['employee_id']}) with {saved_count} image(s), training note: {msg}",
                    "warning",
                )
        else:
            flash(f"Employee {created['name']} ({created['employee_id']}) registered successfully.", "success")

        _audit(
            "EMPLOYEE_CREATED",
            target=created["employee_id"],
            details=f"name={created['name']}, faces_saved={saved_count}, rejected={len(rejected)}",
        )
    except DuplicatePersonError as exc:
        _audit("EMPLOYEE_CREATE_DUPLICATE", target=name, details=str(exc), status="FAILED")
        flash(str(exc), "warning")
    except ValueError as exc:
        _audit("EMPLOYEE_CREATE_ERROR", target=name, details=str(exc), status="FAILED")
        flash(str(exc), "danger")

    return redirect(url_for("employees"))


@app.route("/employees/<employee_id>/edit", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def edit_employee(employee_id):
    name = request.form.get("name", "").strip()
    department = request.form.get("department", "").strip()
    position = request.form.get("position", "").strip()

    try:
        updated = db.update_employee(
            employee_id=employee_id,
            name=name,
            department=department,
            position=position,
        )
        _audit(
            "EMPLOYEE_UPDATED",
            target=updated["employee_id"],
            details=f"name={updated['name']}, dept={updated['department']}",
        )
        flash(f"Updated profile for {updated['name']} ({updated['employee_id']}).", "success")
    except ValueError as exc:
        _audit("EMPLOYEE_UPDATE_ERROR", target=employee_id, details=str(exc), status="FAILED")
        flash(str(exc), "danger")

    return redirect(url_for("employees"))


@app.route("/employees/<employee_id>/delete", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def delete_employee(employee_id):
    clean_id = (employee_id or "").strip()
    if not clean_id:
        flash("Employee ID is required.", "danger")
        return redirect(url_for("employees"))

    removed = db.soft_delete_employee(clean_id)
    if not removed:
        flash(f"Employee '{clean_id}' not found.", "warning")
        return redirect(url_for("employees"))

    canonical_id = removed["employee_id"]
    emp_name = removed["name"]

    face_root = os.path.abspath(get_face_database_dir())
    emp_folder = os.path.abspath(os.path.join(face_root, canonical_id))
    if emp_folder.startswith(face_root + os.sep) and os.path.isdir(emp_folder):
        shutil.rmtree(emp_folder, ignore_errors=True)

    _safe_retrain_face_model()
    _audit("EMPLOYEE_SOFT_DELETED", target=canonical_id, details=f"Deactivated {emp_name} (history preserved)")
    flash(f"Deactivated employee {emp_name} ({canonical_id}); attendance & occupancy history preserved.", "info")
    return redirect(url_for("employees"))


@app.route("/employees/<employee_id>/purge", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def purge_employee(employee_id):
    clean_id = (employee_id or "").strip()
    removed = db.purge_employee(clean_id)
    if not removed:
        flash(f"Employee '{clean_id}' not found.", "warning")
        return redirect(url_for("employees"))

    face_root = os.path.abspath(get_face_database_dir())
    emp_folder = os.path.abspath(os.path.join(face_root, removed["employee_id"]))
    if emp_folder.startswith(face_root + os.sep) and os.path.isdir(emp_folder):
        shutil.rmtree(emp_folder, ignore_errors=True)

    _safe_retrain_face_model()
    _audit("EMPLOYEE_PURGED", target=removed["employee_id"], details=f"Permanently erased {removed['name']}")
    flash(f"Permanently erased {removed['name']} ({removed['employee_id']}) and associated records.", "warning")
    return redirect(url_for("employees"))


@app.route("/employees/retrain", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def retrain_face_model_route():
    ok, msg = _safe_retrain_face_model()
    _audit("LBPH_RETRAINED", target="face_trainer.yml", details=str(msg), status="SUCCESS" if ok else "FAILED")
    if ok:
        if isinstance(msg, dict) and "embeddings" in msg:
            count = int(msg.get("employees", 0))
            flash(
                f"Face recognition updated ({msg.get('backend', 'sface')} on {msg.get('provider', 'CPU')}: "
                f"{count} employee(s), {msg['embeddings']} embedding(s)).",
                "success",
            )
        else:
            count = len(msg) if isinstance(msg, dict) else 0
            flash(f"Face recognition model retrained successfully ({count} enrolled employee(s)).", "success")
    else:
        flash(f"Model retraining skipped: {msg}", "warning")
    return redirect(url_for("employees"))


def _get_capture_session_dir(session_id):
    safe_sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(session_id or ""))
    if not safe_sid:
        safe_sid = secrets.token_hex(8)
    root = os.path.abspath(os.path.join(TEMP_DIR, "capture_sessions"))
    os.makedirs(root, exist_ok=True)
    target = os.path.abspath(os.path.join(root, safe_sid))
    if not target.startswith(root + os.sep):
        raise ValueError("Invalid capture session ID.")
    os.makedirs(target, exist_ok=True)
    return safe_sid, target


@app.route("/api/employees/auto-capture-frame", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def api_auto_capture_frame():
    """
    Evaluate a frame (from browser webcam upload or server camera) with the biometric
    quality gate and automatically store qualifying frames in a temporary capture session.
    """
    raw_sid = request.form.get("capture_session_id") or (request.get_json(silent=True) or {}).get("capture_session_id")
    session_id, session_dir = _get_capture_session_dir(raw_sid)
    target_count = int(request.form.get("target_count") or (request.get_json(silent=True) or {}).get("target_count") or 10)
    target_count = max(3, min(25, target_count))
    source_mode = (request.form.get("source") or (request.get_json(silent=True) or {}).get("source") or "server").strip().lower()
    cam_index = request.form.get("camera_index")

    raw_bytes = None
    frame_bgr = None
    file_storage = request.files.get("frame")
    if file_storage and file_storage.filename:
        raw_bytes = file_storage.read()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    elif source_mode in ("server", "video"):
        if source_mode == "video":
            cam_ref = "cam_video"
        elif cam_index is not None and str(cam_index).strip():
            cam_ref = int(cam_index) if str(cam_index).lstrip("-").isdigit() else str(cam_index).strip()
        else:
            cam_ref = None
        frame_bgr = stream_manager.get_latest_raw_frame(camera_index=cam_ref)
        if frame_bgr is not None:
            ok_enc, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok_enc:
                raw_bytes = buf.tobytes()

    if raw_bytes is None or frame_bgr is None:
        return jsonify({"ok": False, "accepted": False, "capture_session_id": session_id, "reason": "No camera frame available."}), 400

    existing_files = sorted(
        f for f in os.listdir(session_dir) if os.path.splitext(f)[1].lower() in ALLOWED_IMAGE_EXTENSIONS
    )
    if len(existing_files) >= target_count:
        return jsonify({
            "ok": True,
            "accepted": False,
            "completed": True,
            "capture_session_id": session_id,
            "count": len(existing_files),
            "target": target_count,
            "reason": "Target sample count reached. Ready to name and save.",
        })

    q_ok, q_info = evaluate_face_image_quality(raw_bytes)
    if not q_ok:
        return jsonify({
            "ok": True,
            "accepted": False,
            "completed": False,
            "capture_session_id": session_id,
            "count": len(existing_files),
            "target": target_count,
            "reason": q_info.get("reason", "Face quality check did not pass."),
        })

    fx, fy, fw, fh = q_info["face_box"]
    pad = max(16, int(max(fw, fh) * 0.25))
    h, w = frame_bgr.shape[:2]
    crop = frame_bgr[max(0, fy - pad):min(h, fy + fh + pad), max(0, fx - pad):min(w, fx + fw + pad)]
    if crop.size == 0:
        crop = frame_bgr

    # Save tightly cropped face ROI so background clutter never degrades LBPH or SFace matching
    save_bytes = raw_bytes
    ok_save, save_buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if ok_save:
        save_bytes = save_buf.tobytes()

    next_idx = len(existing_files) + 1
    fname = f"auto_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}_{next_idx:02d}.jpg"
    with open(os.path.join(session_dir, fname), "wb") as out_f:
        out_f.write(save_bytes)

    thumb = cv2.resize(crop, (96, 96))
    ok_th, th_buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    preview_url = "data:image/jpeg;base64," + base64.b64encode(th_buf.tobytes()).decode("ascii") if ok_th else ""

    new_count = next_idx
    return jsonify({
        "ok": True,
        "accepted": True,
        "completed": new_count >= target_count,
        "capture_session_id": session_id,
        "count": new_count,
        "target": target_count,
        "reason": f"Captured sample {new_count}/{target_count}",
        "preview_data_url": preview_url,
        "quality": {
            "sharpness": q_info.get("sharpness"),
            "brightness": q_info.get("brightness"),
        },
    })


def _extract_diverse_faces_from_video(video_path, session_dir, target_count=10, sample_fps=5.0, max_frames=240):
    """
    Scan a video file once, collect up to `target_count` sharp, diverse-angle tightly cropped
    face images into `session_dir`, and return preview thumbnails without retaining raw video.
    """
    cap = cv2.VideoCapture(video_path)
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        raise ValueError("Unable to open video file with OpenCV.")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    step = max(1, int(round(src_fps / sample_fps))) if src_fps > 0 else 5

    collected_sigs = []
    previews = []
    frame_idx = 0
    sampled = 0
    existing_count = len(
        [f for f in os.listdir(session_dir) if os.path.splitext(f)[1].lower() in ALLOWED_IMAGE_EXTENSIONS]
    )

    try:
        while sampled < max_frames and len(previews) + existing_count < target_count:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            if (frame_idx - 1) % step != 0:
                continue
            sampled += 1

            ok_enc, raw_buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok_enc:
                continue
            q_ok, q_info = evaluate_face_image_quality(raw_buf.tobytes())
            if not q_ok or "face_box" not in q_info:
                continue

            fx, fy, fw, fh = q_info["face_box"]
            pad = max(16, int(max(fw, fh) * 0.25))
            h, w = frame.shape[:2]
            crop = frame[max(0, fy - pad) : min(h, fy + fh + pad), max(0, fx - pad) : min(w, fx + fw + pad)]
            if crop.size == 0:
                continue

            # Diversity check: skip near-duplicate consecutive frames while still gathering angles
            sig = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
            if collected_sigs:
                min_diff = min(float(np.mean(np.abs(sig - prev))) for prev in collected_sigs)
                if min_diff < 3.0:
                    continue
            collected_sigs.append(sig)

            ok_crop, crop_buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok_crop:
                continue
            seq_num = existing_count + len(previews) + 1
            fname = f"vidface_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}_{seq_num:02d}.jpg"
            with open(os.path.join(session_dir, fname), "wb") as out_f:
                out_f.write(crop_buf.tobytes())

            thumb = cv2.resize(crop, (96, 96))
            ok_th, th_buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            thumb_url = "data:image/jpeg;base64," + base64.b64encode(th_buf.tobytes()).decode("ascii") if ok_th else ""
            previews.append(thumb_url)
    finally:
        cap.release()

    return {
        "frames_scanned": frame_idx,
        "frames_sampled": sampled,
        "captured_count": len(previews),
        "total_count": existing_count + len(previews),
        "previews": previews,
    }


@app.route("/api/employees/extract-faces-from-video", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def api_extract_faces_from_video():
    """Upload a short video clip, extract diverse tight face crops into session, and immediately delete the video."""
    raw_sid = request.form.get("capture_session_id")
    session_id, session_dir = _get_capture_session_dir(raw_sid)
    target_count = int(request.form.get("target_count") or 10)
    target_count = max(3, min(25, target_count))

    uploaded = request.files.get("video_file")
    if not uploaded or not uploaded.filename:
        return jsonify({"ok": False, "error": "Please select a video file to extract faces from."}), 400

    raw_name = secure_filename(uploaded.filename)
    ext = os.path.splitext(raw_name)[1].lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return jsonify({"ok": False, "error": f"Unsupported video format '{ext or 'unknown'}'."}), 400

    os.makedirs(VIDEO_UPLOADS_DIR, exist_ok=True)
    tmp_video = os.path.abspath(
        os.path.join(VIDEO_UPLOADS_DIR, f"tmp_extract_{secrets.token_hex(6)}{ext}")
    )
    uploaded.save(tmp_video)

    try:
        res = _extract_diverse_faces_from_video(tmp_video, session_dir, target_count=target_count)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Unable to extract faces: {exc}"}), 400
    finally:
        if os.path.isfile(tmp_video):
            try:
                os.remove(tmp_video)
            except OSError:
                pass

    if res["captured_count"] == 0:
        return jsonify({
            "ok": False,
            "capture_session_id": session_id,
            "deleted_video": True,
            "error": "No clear front-facing faces passed biometric quality checks in that clip.",
        }), 400

    _audit(
        "VIDEO_FACES_EXTRACTED",
        target=raw_name,
        details=f"samples={res['captured_count']}, sampled={res['frames_sampled']}, video_deleted=True",
    )
    return jsonify({
        "ok": True,
        "capture_session_id": session_id,
        "count": res["total_count"],
        "captured_now": res["captured_count"],
        "target": target_count,
        "previews": res["previews"],
        "frames_sampled": res["frames_sampled"],
        "deleted_video": True,
    })


@app.route("/api/employees/complete-auto-capture", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def api_complete_auto_capture():
    """Assign a name/profile to automatically captured face samples, persist, and retrain LBPH."""
    data = request.get_json(silent=True) or request.form
    raw_sid = (data.get("capture_session_id") or "").strip()
    if not raw_sid:
        return jsonify({"ok": False, "error": "Missing capture_session_id."}), 400

    session_id, session_dir = _get_capture_session_dir(raw_sid)
    captured_files = sorted(
        f for f in os.listdir(session_dir) if os.path.splitext(f)[1].lower() in ALLOWED_IMAGE_EXTENSIONS
    )
    if not captured_files:
        return jsonify({"ok": False, "error": "No captured face images found in this session."}), 400

    existing_emp_id = (data.get("existing_employee_id") or "").strip()
    name = (data.get("name") or "").strip()
    department = (data.get("department") or "").strip()
    position = (data.get("position") or "").strip()
    requested_emp_id = (data.get("employee_id") or "").strip() or None

    try:
        if existing_emp_id:
            emp = db.get_employee(existing_emp_id)
            if not emp:
                return jsonify({"ok": False, "error": f"Employee '{existing_emp_id}' not found."}), 404
            target_id = emp["employee_id"]
            target_name = emp["name"]
            action_name = "AUTO_FACE_CAPTURE_APPENDED"
        else:
            created = db.register_employee(
                name=name,
                department=department,
                position=position,
                employee_id=requested_emp_id,
            )
            target_id = created["employee_id"]
            target_name = created["name"]
            action_name = "AUTO_FACE_CAPTURE_ENROLLED"
    except DuplicatePersonError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 409
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    dest_folder = os.path.join(get_face_database_dir(), target_id)
    os.makedirs(dest_folder, exist_ok=True)
    saved = 0
    for fn in captured_files:
        src = os.path.join(session_dir, fn)
        dst = os.path.join(dest_folder, fn)
        shutil.move(src, dst)
        saved += 1
    shutil.rmtree(session_dir, ignore_errors=True)

    retrain_ok, retrain_msg = _safe_retrain_face_model()
    _audit(
        action_name,
        target=target_id,
        details=f"name={target_name}, samples={saved}, retrained={retrain_ok}",
    )
    flash(
        f"Enrolled {target_name} ({target_id}) with {saved} auto-captured face image(s)"
        + (" and updated recognition model." if retrain_ok else f" (training note: {retrain_msg})."),
        "success" if retrain_ok else "warning",
    )
    return jsonify({
        "ok": True,
        "employee_id": target_id,
        "name": target_name,
        "saved_count": saved,
        "retrain_ok": retrain_ok,
        "redirect": url_for("employees"),
    })


@app.route("/employees/upload-faces", methods=["POST"], defaults={"employee_id": None})
@app.route("/employees/<employee_id>/upload-faces", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def upload_face_images(employee_id=None):
    target_id = (employee_id or request.form.get("employee_id", "")).strip()
    if not target_id or not db.employee_exists(target_id):
        flash("Please select a valid registered employee.", "danger")
        return redirect(url_for("employees"))

    face_files = request.files.getlist("face_images")
    saved_count, rejected = _save_uploaded_faces(target_id, face_files)
    if rejected:
        flash("Rejected low-quality face image(s): " + "; ".join(rejected), "warning")
    if saved_count == 0:
        _audit("FACE_UPLOAD_REJECTED", target=target_id, details="; ".join(rejected), status="FAILED")
        flash("No valid high-quality face images were accepted.", "danger")
        return redirect(url_for("employees"))

    retrain = request.form.get("retrain_model") in ("1", "true", "on", "yes")
    if retrain:
        ok, msg = _safe_retrain_face_model()
        if ok:
            flash(f"Uploaded {saved_count} quality-verified face image(s) for {target_id} and retrained recognizer.", "success")
        else:
            flash(f"Uploaded {saved_count} image(s) for {target_id}, training note: {msg}", "warning")
    else:
        flash(f"Uploaded {saved_count} quality-verified face image(s) for {target_id}.", "success")

    _audit(
        "FACE_IMAGES_UPLOADED",
        target=target_id,
        details=f"saved={saved_count}, rejected={len(rejected)}, retrain={retrain}",
    )
    return redirect(url_for("employees"))


@app.route("/employee-photo/<employee_id>")
@login_required
def employee_face_photo(employee_id):
    face_root = os.path.abspath(get_face_database_dir())
    emp_folder = os.path.abspath(os.path.join(face_root, secure_filename(employee_id)))
    if not emp_folder.startswith(face_root + os.sep) or not os.path.isdir(emp_folder):
        abort(404)
    files = _list_employee_face_files(secure_filename(employee_id))
    if not files:
        abort(404)
    return send_from_directory(emp_folder, files[0])


# ---------------------------------------------------------------------------
# Attendance & Excel Export Routes
# ---------------------------------------------------------------------------
@app.route("/attendance")
@login_required
def attendance():
    today = datetime.now().strftime("%Y-%m-%d")
    selected_date = request.args.get("date", today).strip()
    search_query = request.args.get("search", "").strip()
    selected_department = request.args.get("department", "ALL").strip() or "ALL"
    selected_status = request.args.get("status", "ALL").strip() or "ALL"

    summary_date = today if not selected_date or selected_date.upper() == "ALL" else selected_date
    attendance_summary = db.get_daily_attendance_summary(
        date_str=summary_date,
        late_threshold=LATE_THRESHOLD,
    )
    records = db.get_attendance_records(
        date_str=selected_date or "ALL",
        search_query=search_query,
        department=selected_department,
        status_filter=selected_status,
        late_threshold=LATE_THRESHOLD,
    )
    all_emps = db.get_all_employees()

    return render_template(
        "attendance.html",
        attendance_summary=attendance_summary,
        attendance_records=records,
        departments=_get_departments(all_emps),
        selected_date=selected_date,
        selected_department=selected_department,
        selected_status=selected_status,
        search_query=search_query,
        late_threshold=LATE_THRESHOLD,
    )


@app.route("/attendance/export/excel")
@login_required
def export_attendance_excel():
    today = datetime.now().strftime("%Y-%m-%d")
    selected_date = request.args.get("date", today).strip() or "ALL"
    search_query = request.args.get("search", "").strip()
    selected_department = request.args.get("department", "ALL").strip() or "ALL"
    selected_status = request.args.get("status", "ALL").strip() or "ALL"

    records = db.get_attendance_records(
        date_str=selected_date,
        search_query=search_query,
        department=selected_department,
        status_filter=selected_status,
        late_threshold=LATE_THRESHOLD,
    )

    headers = [
        "Employee ID",
        "Employee Name",
        "Department",
        "Position",
        "Date",
        "Check-In Time",
        "Late Minutes",
        "Status",
    ]
    rows_data = [
        [
            rec.get("employee_id", ""),
            rec.get("name", ""),
            rec.get("department", "") or "Unassigned",
            rec.get("position", "") or "Staff",
            rec.get("date", ""),
            rec.get("time", ""),
            int(rec.get("late_minutes", 0) or 0),
            rec.get("status", ""),
        ]
        for rec in records
    ]

    output = io.BytesIO()
    try:
        import xlsxwriter

        wb = xlsxwriter.Workbook(output, {"in_memory": True})
        ws = wb.add_worksheet("Daily Attendance")
        header_fmt = wb.add_format(
            {"bold": True, "font_color": "#FFFFFF", "bg_color": "#1E3A8A", "align": "center", "valign": "vcenter"}
        )
        for col_idx, title in enumerate(headers):
            ws.write(0, col_idx, title, header_fmt)
        for row_idx, row_vals in enumerate(rows_data, start=1):
            for col_idx, val in enumerate(row_vals):
                ws.write(row_idx, col_idx, val)
        for col_idx, title in enumerate(headers):
            max_len = max([len(str(title))] + [len(str(r[col_idx])) for r in rows_data])
            ws.set_column(col_idx, col_idx, min(max_len + 4, 36))
        wb.close()
    except ImportError:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill

        wb = Workbook()
        ws = wb.active
        ws.title = "Daily Attendance"
        ws.append(headers)
        header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for row_vals in rows_data:
            ws.append(row_vals)
        for col in ws.columns:
            max_len = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 36)
        wb.save(output)

    output.seek(0)
    _audit(
        "ATTENDANCE_EXPORTED",
        target=selected_date,
        details=f"Exported {len(rows_data)} attendance record(s) to Excel",
    )

    fname_date = selected_date if selected_date.upper() != "ALL" else "all_dates"
    return send_file(
        output,
        as_attachment=True,
        download_name=f"attendance_report_{fname_date}.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


# ---------------------------------------------------------------------------
# Health Probe, Recognition, Video Feed & Occupancy Routes
# ---------------------------------------------------------------------------
@app.route("/health")
def health():
    """Deployment readiness & liveness probe endpoint."""
    try:
        emp_count = len(db.get_all_employees())
        db_ok = True
    except Exception:
        emp_count = 0
        db_ok = False
    return jsonify(
        {
            "status": "ok" if db_ok else "degraded",
            "database": db_ok,
            "db_backend": db.backend_name,
            "ai_mode": "cloud_dashboard_edge_sync" if CLOUD_DASHBOARD_ONLY else "local_yolo",
            "cloud_dashboard_only": CLOUD_DASHBOARD_ONLY,
            "employees": emp_count,
            "camera_online": stream_manager.is_camera_online(),
            "backup_scheduler": backup_scheduler.get_status().get("running", False),
            "db_writer": (
                stream_manager.db_writer.stats()
                if getattr(stream_manager, "db_writer", None) is not None
                and hasattr(stream_manager.db_writer, "stats")
                else None
            ),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
    ), (200 if db_ok else 503)


def _verify_edge_api_key():
    configured_key = (os.environ.get("EDGE_API_KEY") or "").strip()
    if not configured_key:
        return False, "EDGE_API_KEY is not configured on the cloud server."
    provided = (
        request.headers.get("X-Edge-Api-Key")
        or request.headers.get("Authorization", "").removeprefix("Bearer ")
    ).strip()
    if not provided or not secrets.compare_digest(provided, configured_key):
        return False, "Invalid or missing Edge API key."
    return True, "OK"


@app.route("/api/edge/snapshot", methods=["POST"])
@csrf.exempt
@limiter.limit("120/minute")
def edge_snapshot_upload():
    """Accept snapshot JPEGs from local edge nodes so cloud security alerts render previews."""
    ok, msg = _verify_edge_api_key()
    if not ok:
        return jsonify({"ok": False, "error": msg}), 401

    # Accept the legacy `snapshot` field and the newer `file` alias.
    storage = request.files.get("snapshot") or request.files.get("file")
    if not storage or not storage.filename:
        return jsonify({"ok": False, "error": "Missing snapshot file"}), 400

    clean_name = secure_filename(storage.filename)
    ext = os.path.splitext(clean_name)[1].lower()
    if not clean_name or ext not in ALLOWED_IMAGE_EXTENSIONS:
        return jsonify({"ok": False, "error": "Unsupported image type"}), 400

    data = storage.stream.read(EDGE_SNAPSHOT_MAX_BYTES + 1)
    if not data:
        return jsonify({"ok": False, "error": "Empty snapshot file"}), 400
    if len(data) > EDGE_SNAPSHOT_MAX_BYTES:
        return jsonify({"ok": False, "error": "Snapshot file too large"}), 413

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or getattr(img, "size", 0) == 0:
        return jsonify({"ok": False, "error": "Invalid image content"}), 400
    if int(img.shape[0]) * int(img.shape[1]) > EDGE_SNAPSHOT_MAX_PIXELS:
        return jsonify({"ok": False, "error": "Snapshot dimensions too large"}), 413

    # Re-encode from decoded pixels: strips container metadata/trailing payloads and makes
    # idempotent replay detection deterministic for the same input image.
    encode_ext = ".png" if ext == ".png" else ".jpg"
    encoded_ok, encoded_buf = cv2.imencode(encode_ext, img)
    if not encoded_ok:
        return jsonify({"ok": False, "error": "Could not process image"}), 400
    payload = encoded_buf.tobytes()

    snap_dir = os.path.abspath(os.path.join(PROJECT_ROOT, "reports", "pending_snapshots"))
    os.makedirs(snap_dir, exist_ok=True)
    dest = os.path.abspath(os.path.join(snap_dir, clean_name))
    if not dest.startswith(snap_dir + os.sep):
        return jsonify({"ok": False, "error": "Invalid snapshot path"}), 400

    with _EDGE_SNAPSHOT_LOCK:
        if os.path.isfile(dest):
            # Edge retries re-send the same image; treat that as idempotent success.
            try:
                with open(dest, "rb") as f:
                    existing = f.read()
            except OSError:
                existing = None
            if existing == payload:
                return jsonify({"ok": True, "filename": clean_name, "duplicate": True})
            return jsonify(
                {"ok": False, "error": "Snapshot filename already exists with different content"}
            ), 409

        tmp = os.path.join(snap_dir, f".{clean_name}.{secrets.token_hex(8)}.part")
        try:
            with open(tmp, "wb") as f:
                f.write(payload)
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    return jsonify({"ok": True, "filename": clean_name})


def _valid_iso_date(value):
    """Return the normalized ISO date string, or None when invalid/missing."""
    try:
        return datetime.strptime(str(value), "%Y-%m-%d").date().isoformat()
    except (TypeError, ValueError):
        return None


@app.route("/api/edge/sync", methods=["POST"])
@csrf.exempt
@limiter.limit("120/minute")
def edge_sync():
    """Ingest employees, attendance, idempotent occupancy events, summary, and alerts from an edge host."""
    ok, msg = _verify_edge_api_key()
    if not ok:
        return jsonify({"ok": False, "error": msg}), 401

    payload = request.get_json(silent=True) or {}
    site_id = (payload.get("site_id") or "edge-default").strip()[:100]
    counts = {
        "employees": 0,
        "occupancy_events": 0,
        "occupancy_events_skipped": 0,
        "occupancy_events_rejected": 0,
        "attendance": 0,
        "attendance_rejected": 0,
        "security_alerts": 0,
        "security_alerts_skipped": 0,
        "security_alerts_rejected": 0,
        "daily_summary": 0,
        "daily_summary_rejected": 0,
    }

    for emp in payload.get("employees") or []:
        if emp.get("employee_id"):
            db.upsert_employee(
                employee_id=emp["employee_id"],
                name=emp.get("name", emp["employee_id"]),
                department=emp.get("department", ""),
                position=emp.get("position", ""),
                is_active=emp.get("is_active", 1),
            )
            counts["employees"] += 1

    for ev in payload.get("occupancy_events") or []:
        edge_row_id = ev.get("edge_row_id", ev.get("id"))
        event_date = _valid_iso_date(ev.get("date"))
        if not event_date:
            counts["occupancy_events_rejected"] += 1
            continue
        inserted_id = db.record_occupancy_event(
            track_id=ev.get("track_id", 0),
            person_type=ev.get("person_type", "UNKNOWN"),
            person_id=ev.get("person_id", "UNKNOWN"),
            person_name=ev.get("person_name", "Unknown Person"),
            event_type=ev.get("event_type", "ENTRY"),
            current_occupancy=ev.get("current_occupancy", 0),
            confidence=ev.get("confidence", 0.0),
            date_str=event_date,
            time_str=ev.get("time"),
            edge_site_id=site_id if edge_row_id is not None else None,
            edge_row_id=edge_row_id,
            camera_id=ev.get("camera_id"),
            camera_name=ev.get("camera_name"),
        )
        if inserted_id is None and edge_row_id is not None:
            counts["occupancy_events_skipped"] += 1
        else:
            counts["occupancy_events"] += 1

    for att in payload.get("attendance") or []:
        att_date = _valid_iso_date(att.get("date"))
        if not att.get("employee_id") or not att_date:
            counts["attendance_rejected"] += 1
            continue
        created, _ = db.mark_attendance(
            employee_id=att["employee_id"],
            date_str=att_date,
            time_str=att.get("time"),
            camera_id=att.get("camera_id"),
            site_id=site_id,
        )
        if created:
            counts["attendance"] += 1

    for alert in payload.get("security_alerts") or []:
        edge_row_id = alert.get("edge_row_id", alert.get("id"))
        alert_date = _valid_iso_date(alert.get("date"))
        if not alert_date:
            counts["security_alerts_rejected"] += 1
            continue
        inserted_id = db.record_security_alert(
            alert_type=alert.get("alert_type", "EDGE_ALERT"),
            severity=alert.get("severity", "MEDIUM"),
            message=alert.get("message", "Security alert from edge node"),
            track_id=alert.get("track_id"),
            details=alert.get("details", ""),
            snapshot_path=alert.get("snapshot_path"),
            date_str=alert_date,
            time_str=alert.get("time"),
            edge_site_id=site_id if edge_row_id is not None else None,
            edge_row_id=edge_row_id,
            camera_id=alert.get("camera_id"),
            camera_name=alert.get("camera_name"),
        )
        if inserted_id is None and edge_row_id is not None:
            counts["security_alerts_skipped"] += 1
        else:
            counts["security_alerts"] += 1

    summary = payload.get("daily_summary")
    if isinstance(summary, dict) and summary:
        summary_date = _valid_iso_date(summary.get("date"))

        if summary_date:
            db.update_daily_summary(
                total_entries=summary.get("total_entries", 0),
                total_exits=summary.get("total_exits", 0),
                peak_occupancy=summary.get("peak_occupancy", 0),
                current_occupancy=summary.get("current_occupancy", 0),
                known_inside=summary.get("known_inside", 0),
                unknown_inside=summary.get("unknown_inside", 0),
                date_str=summary_date,
                site_id=site_id,
            )
            counts["daily_summary"] = 1
        else:
            counts["daily_summary_rejected"] += 1

    return jsonify({"ok": True, "site_id": site_id, "synced": counts, "timestamp": datetime.now().isoformat(timespec="seconds")})


@app.route("/recognition")
@login_required
def recognition():
    raw_events = db.get_recognition_events(limit=200)
    events = []
    for ev in raw_events:
        item = dict(ev)
        item["confidence"] = _to_confidence_pct(item.get("confidence", 0.0), item.get("person_type", "UNKNOWN"))
        events.append(item)

    live_det = stream_manager.get_latest_detection()
    current_detection = events[0] if events else {}
    if live_det:
        p_type = "KNOWN" if live_det.get("employee_id") else "UNKNOWN"
        current_detection = {
            "person_id": live_det.get("employee_id", "UNKNOWN"),
            "person_name": live_det.get("name", "Unknown Person"),
            "department": live_det.get("department", ""),
            "position": live_det.get("position", ""),
            "person_type": p_type,
            "confidence": _to_confidence_pct(live_det.get("confidence", 0.0), p_type),
            "event_type": "ENTRY",
            "time": datetime.now().strftime("%H:%M:%S"),
            "track_id": live_det.get("track_id", "-"),
        }

    cam_param = request.args.get("camera")
    stream_url = url_for("video_feed", camera=cam_param) if cam_param else url_for("video_feed")
    return render_template(
        "recognition.html",
        recognition_events=events,
        current_detection=current_detection,
        cameras=stream_manager.get_camera_list(),
        camera_stream_url=stream_url,
        active_video=getattr(stream_manager, "active_video_info", None),
        selected_camera=cam_param,
    )


@app.route("/video_feed")
@login_required
def video_feed():
    cam_param = request.args.get("camera")
    if cam_param is not None and cam_param.lstrip("-").isdigit() and not isinstance(stream_manager, MultiCameraManager):
        cam_ref = int(cam_param)
    else:
        cam_ref = cam_param
    return Response(
        stream_manager.generate_mjpeg(camera_index=cam_ref),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.route("/api/cameras")
@login_required
def api_cameras():
    """Return configured cameras and live status (credentials masked)."""
    return jsonify({
        "ok": True,
        "multi_camera_enabled": MULTI_CAMERA_ENABLED,
        "cameras": stream_manager.get_camera_list(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    })


@app.route("/api/cameras/<camera_id>/snapshot.jpg")
@login_required
def api_camera_snapshot(camera_id):
    """Return the latest JPEG frame for a camera tile (grid polling without pinning Waitress threads)."""
    if (
        isinstance(stream_manager, MultiCameraManager)
        and not stream_manager._started
        and not CLOUD_DASHBOARD_ONLY
        and not app.config.get("TESTING")
        and not os.environ.get("PYTEST_CURRENT_TEST")
    ):
        try:
            stream_manager.start()
        except Exception as exc:
            app.logger.warning("Snapshot auto-start skipped: %s", exc)
    cam_ref = int(camera_id) if camera_id.lstrip("-").isdigit() and not isinstance(stream_manager, MultiCameraManager) else camera_id
    jpeg_bytes = stream_manager.get_latest_jpeg(camera_index=cam_ref)
    if not jpeg_bytes:
        # Return a crisp 1x1 or standby frame so grid tiles recover cleanly while camera warms up
        blank = np.full((270, 480, 3), 24, dtype=np.uint8)
        cv2.putText(blank, f"Camera {camera_id}: initializing...", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (148, 163, 184), 2)
        ok, buf = cv2.imencode(".jpg", blank, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        jpeg_bytes = buf.tobytes() if ok else b""
    return Response(
        jpeg_bytes,
        mimetype="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


def _list_available_videos():
    """Return local video files inside videos/ and videos/uploads/."""
    items = []
    abs_root = os.path.abspath(VIDEOS_DIR)
    for folder, is_upload in ((VIDEO_UPLOADS_DIR, True), (VIDEOS_DIR, False)):
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            full_path = os.path.abspath(os.path.join(folder, fname))
            if not os.path.isfile(full_path):
                continue
            if os.path.splitext(fname)[1].lower() not in ALLOWED_VIDEO_EXTENSIONS:
                continue
            rel = os.path.relpath(full_path, abs_root).replace("\\", "/")
            try:
                size_mb = round(os.path.getsize(full_path) / (1024 * 1024), 2)
            except OSError:
                size_mb = 0.0
            items.append({
                "path_rel": rel,
                "name": fname,
                "size_mb": size_mb,
                "uploaded": is_upload,
            })
    return items


def _resolve_existing_video(rel_path):
    """Safely resolve a relative path inside VIDEOS_DIR."""
    clean = (rel_path or "").strip().lstrip("/\\")
    if not clean:
        return None
    abs_root = os.path.abspath(VIDEOS_DIR)
    candidate = os.path.abspath(os.path.join(abs_root, clean))
    if not candidate.startswith(abs_root + os.sep):
        return None
    if not os.path.isfile(candidate):
        return None
    if os.path.splitext(candidate)[1].lower() not in ALLOWED_VIDEO_EXTENSIONS:
        return None
    return candidate


@app.route("/api/videos")
@login_required
def api_list_videos():
    """List saved/available local videos and current video replay status."""
    return jsonify({
        "ok": True,
        "cloud_dashboard_only": CLOUD_DASHBOARD_ONLY,
        "active_video": getattr(stream_manager, "active_video_info", None),
        "videos": _list_available_videos(),
        "cameras": stream_manager.get_camera_list(),
    })


def _process_video_once_and_cleanup(video_path, display_name, delete_after=True, sample_fps=6.0):
    """
    Scan a video file end-to-end once (smart frame sampling, no sleep throttle), record recognition /
    attendance / crossing events through OccupancyTracker, release capture, and delete temp video if requested.
    """
    from occupancy_tracker import OccupancyTracker

    cap = cv2.VideoCapture(video_path)
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        raise ValueError("Unable to open video file for processing.")

    cam_cfg = SETTINGS.get("camera", {})
    target_w = int(cam_cfg.get("frame_width", 1040))
    target_h = int(cam_cfg.get("frame_height", 560))

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    step = max(1, int(round(src_fps / sample_fps))) if src_fps > 0 else 4

    tracker = OccupancyTracker(
        db_path=None if db.is_postgres else db.db_path,
        capacity_limit=CAPACITY_LIMIT,
        camera_id="cam_video",
        camera_name=f"Video Batch: {display_name}",
        coordinator=getattr(stream_manager, "coordinator", None),
        db_writer=getattr(stream_manager, "db_writer", None),
        flow_counting_enabled=_is_flow_counting_enabled(),
    )

    frames_total = 0
    frames_analyzed = 0
    crossing_events = 0
    recognized = {}
    base_ts = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames_total += 1
            if (frames_total - 1) % step != 0:
                continue

            if frame.shape[1] != target_w or frame.shape[0] != target_h:
                frame = cv2.resize(frame, (target_w, target_h))

            sim_ts = base_ts + (frames_total / max(1.0, src_fps if src_fps > 0 else 15.0))
            _, events = tracker.process_frame(frame, custom_timestamp=sim_ts, annotate=False)
            frames_analyzed += 1
            crossing_events += len(events)

            for tr in tracker.tracks.values():
                if tr.person_type == "KNOWN" and tr.person_id and tr.person_id != "UNKNOWN":
                    recognized[tr.person_id] = {
                        "employee_id": tr.person_id,
                        "name": tr.person_name,
                        "confidence": _to_confidence_pct(tr.confidence, "KNOWN"),
                    }
    finally:
        cap.release()

    db_writer = getattr(stream_manager, "db_writer", None)
    if db_writer is not None and hasattr(db_writer, "flush"):
        try:
            db_writer.flush(timeout=5.0)
        except Exception:
            pass

    deleted_file = False
    if delete_after and os.path.isfile(video_path):
        try:
            os.remove(video_path)
            deleted_file = True
        except OSError:
            pass

    return {
        "frames_total": frames_total,
        "frames_analyzed": frames_analyzed,
        "crossing_events": crossing_events,
        "recognized_count": len(recognized),
        "recognized_people": list(recognized.values()),
        "deleted_file": deleted_file,
    }


@app.route("/api/videos/import", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def api_import_video():
    """Upload or select a local video file, process once & auto-delete OR start live AI replay ('cam_video')."""
    if CLOUD_DASHBOARD_ONLY:
        return jsonify({"ok": False, "error": "Video replay is unavailable in CLOUD_DASHBOARD_ONLY mode."}), 400

    uploaded = request.files.get("video_file")
    existing_rel = request.form.get("existing_video") or (request.get_json(silent=True) or {}).get("existing_video")
    mode = (request.form.get("mode") or (request.get_json(silent=True) or {}).get("mode") or "process_once").strip().lower()
    loop_flag = str(request.form.get("loop", "1")).strip().lower() not in ("0", "false", "no")
    auto_delete = str(request.form.get("auto_delete", "1")).strip().lower() not in ("0", "false", "no")

    target_path = None
    newly_saved = False
    display_name = None

    if uploaded and uploaded.filename:
        raw_name = secure_filename(uploaded.filename)
        ext = os.path.splitext(raw_name)[1].lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            return jsonify({
                "ok": False,
                "error": f"Unsupported video format '{ext or 'unknown'}'. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}",
            }), 400
        os.makedirs(VIDEO_UPLOADS_DIR, exist_ok=True)
        stem = os.path.splitext(raw_name)[0][:64] or "imported_video"
        stored_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{stem}{ext}"
        target_path = os.path.abspath(os.path.join(VIDEO_UPLOADS_DIR, stored_name))
        uploaded.save(target_path)
        newly_saved = True
        display_name = raw_name
    elif existing_rel:
        target_path = _resolve_existing_video(existing_rel)
        if not target_path:
            return jsonify({"ok": False, "error": "Selected video file was not found in videos/."}), 404
        display_name = os.path.basename(target_path)
    else:
        return jsonify({"ok": False, "error": "Please upload a video file or pick an existing file from videos/."}), 400

    # Verify OpenCV can actually decode at least 1 frame before processing/activating pipeline
    probe = cv2.VideoCapture(target_path)
    readable = bool(probe is not None and probe.isOpened())
    ok_frame = False
    if readable:
        ok_frame, frame = probe.read()
        ok_frame = bool(ok_frame and frame is not None)
    if probe is not None:
        probe.release()

    if not readable or not ok_frame:
        if newly_saved and target_path and os.path.isfile(target_path):
            try:
                os.remove(target_path)
            except OSError:
                pass
        return jsonify({"ok": False, "error": "Unable to decode video file with OpenCV. Try H.264 MP4 or AVI."}), 400

    abs_uploads = os.path.abspath(VIDEO_UPLOADS_DIR)
    is_inside_uploads = os.path.abspath(target_path).startswith(abs_uploads + os.sep)
    should_delete_temp = bool(auto_delete and (newly_saved or is_inside_uploads))

    if mode == "process_once":
        try:
            summary = _process_video_once_and_cleanup(
                target_path,
                display_name=display_name,
                delete_after=should_delete_temp,
            )
        except Exception as exc:
            if should_delete_temp and os.path.isfile(target_path):
                try:
                    os.remove(target_path)
                except OSError:
                    pass
            _audit("VIDEO_PROCESS_ERROR", target=display_name, details=str(exc), status="FAILED")
            return jsonify({"ok": False, "error": f"Failed to process video: {exc}"}), 500

        _audit(
            "VIDEO_PROCESSED_ONCE",
            target=display_name,
            details=f"analyzed={summary['frames_analyzed']}, recognized={summary['recognized_count']}, deleted={summary['deleted_file']}",
        )
        return jsonify({
            "ok": True,
            "mode": "process_once",
            "summary": summary,
            "deleted_file": summary["deleted_file"],
            "videos": _list_available_videos(),
            "cameras": stream_manager.get_camera_list(),
        })

    try:
        info = stream_manager.activate_video_source(
            target_path,
            name=f"Video Replay: {display_name}",
            loop=loop_flag,
            auto_delete_on_stop=should_delete_temp,
        )
    except Exception as exc:
        _audit("VIDEO_SOURCE_IMPORT_ERROR", target=display_name, details=str(exc), status="FAILED")
        return jsonify({"ok": False, "error": f"Failed to start video replay: {exc}"}), 500

    _audit(
        "VIDEO_SOURCE_IMPORTED",
        target=display_name,
        details=f"loop={loop_flag}, auto_delete={should_delete_temp}, path={info.get('filename')}",
    )
    return jsonify({
        "ok": True,
        "mode": "live_replay",
        "camera_id": "cam_video",
        "video": info,
        "stream_url": url_for("video_feed", camera="cam_video"),
        "cameras": stream_manager.get_camera_list(),
    })


@app.route("/api/videos/stop", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def api_stop_video():
    """Stop the active 'cam_video' replay stream and revert camera list to hardware/configured feeds."""
    stopped = stream_manager.stop_video_source()
    _audit("VIDEO_SOURCE_STOPPED", target="cam_video", details=f"stopped={stopped}")
    return jsonify({
        "ok": True,
        "stopped": stopped,
        "videos": _list_available_videos(),
        "cameras": stream_manager.get_camera_list(),
    })


@app.route("/api/videos/cleanup", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def api_cleanup_uploaded_videos():
    """Delete inactive temporary files inside videos/uploads/ to free disk space."""
    active_path = (getattr(stream_manager, "active_video_info", None) or {}).get("path")
    removed_count = 0
    freed_bytes = 0
    if os.path.isdir(VIDEO_UPLOADS_DIR):
        for fname in os.listdir(VIDEO_UPLOADS_DIR):
            fpath = os.path.abspath(os.path.join(VIDEO_UPLOADS_DIR, fname))
            if not os.path.isfile(fpath) or (active_path and os.path.abspath(active_path) == fpath):
                continue
            try:
                sz = os.path.getsize(fpath)
                os.remove(fpath)
                removed_count += 1
                freed_bytes += sz
            except OSError:
                pass
    _audit("VIDEOS_UPLOADS_CLEANED", target="videos/uploads", details=f"removed={removed_count}, bytes={freed_bytes}")
    return jsonify({
        "ok": True,
        "removed_count": removed_count,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        "videos": _list_available_videos(),
    })


@app.route("/api/health/gpu")
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def api_health_gpu():
    """Return GPU device, VRAM, utilization, and runtime/compute.json details."""
    return jsonify({"ok": True, "gpu": get_gpu_status(PROJECT_ROOT)})


@app.route("/api/recognition/re-embed", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def api_re_embed_faces():
    """Rebuild face_embeddings table for the active embedding backend (sface / arcface_onnx)."""
    rec = StagedFaceRecognizer(db, settings=SETTINGS)
    if rec.active_backend not in ("sface", "arcface_onnx"):
        return jsonify({
            "ok": False,
            "backend": rec.active_backend,
            "error": "Active recognition backend is 'lbph'. Configure recognition.backend to 'sface' or 'arcface_onnx' to build embeddings.",
        }), 400
    count = rec.rebuild_embeddings(face_db_dir=get_face_database_dir())
    stream_manager.reload_face_model()
    _audit("FACE_EMBEDDINGS_REBUILT", target=rec.active_backend, details=f"embeddings={count}")
    return jsonify({"ok": True, "backend": rec.active_backend, "embeddings_saved": count})


@app.route("/api/recognition/analyze-frame", methods=["POST"])
@login_required
def analyze_browser_frame():
    """Analyze a single JPEG/PNG frame uploaded from a remote browser webcam in cloud deployments."""
    file_storage = request.files.get("frame")
    if not file_storage:
        return jsonify({"ok": False, "error": "Missing frame image"}), 400
    arr = np.frombuffer(file_storage.read(), dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return jsonify({"ok": False, "error": "Invalid frame image"}), 400
    tracker = stream_manager._get_tracker()
    if tracker is None:
        return jsonify({"ok": False, "error": "Tracker unavailable"}), 503
    _, events = tracker.process_frame(frame)
    latest = stream_manager.get_latest_detection()
    return jsonify({"ok": True, "events": events, "latest_detection": latest})


@app.route("/api/live-status")
@app.route("/api/live-telemetry")
@login_required
def api_live_telemetry():
    """Provide real-time KPIs, per-camera status, and latest recognition telemetry for UI polling."""
    today = datetime.now().strftime("%Y-%m-%d")
    kpis = db.get_management_kpis(date_str=today, late_threshold=LATE_THRESHOLD)
    cameras = stream_manager.get_camera_list()
    live_det = stream_manager.get_latest_detection()
    latest_det_payload = None
    if live_det:
        p_type = "KNOWN" if live_det.get("employee_id") else "UNKNOWN"
        emp = db.get_employee(live_det.get("employee_id")) if live_det.get("employee_id") else None
        latest_det_payload = {
            "person_id": live_det.get("employee_id", "UNKNOWN"),
            "person_name": live_det.get("name", "Unknown Person"),
            "department": (emp or {}).get("department", ""),
            "position": (emp or {}).get("position", ""),
            "person_type": p_type,
            "confidence": _to_confidence_pct(live_det.get("confidence", 0.0), p_type),
            "camera_id": live_det.get("camera_id"),
            "camera_name": live_det.get("camera_name"),
            "time": datetime.now().strftime("%H:%M:%S"),
        }
    return jsonify({
        "ok": True,
        "kpis": kpis,
        "cameras": cameras,
        "active_cameras": sum(1 for c in cameras if c.get("online")),
        "total_cameras": len(cameras),
        "latest_detection": latest_det_payload,
        "flow_counting_enabled": _is_flow_counting_enabled(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    })


@app.route("/api/settings/flow-counting", methods=["GET", "POST"])
@login_required
def api_flow_counting_setting():
    """Get or toggle inflow/outflow boundary counting and occupancy overlay."""
    if request.method == "GET":
        return jsonify({"ok": True, "flow_counting_enabled": _is_flow_counting_enabled()})

    if session.get("role", ROLE_VIEWER) not in (ROLE_ADMIN, ROLE_SECURITY):
        abort(403)

    payload = request.get_json(silent=True) or {}
    raw_val = request.form.get("enabled") if "enabled" in request.form else payload.get("enabled")
    if raw_val is None:
        new_val = not _is_flow_counting_enabled()
    elif isinstance(raw_val, bool):
        new_val = raw_val
    else:
        new_val = str(raw_val).strip().lower() in ("1", "true", "yes", "on")

    _persist_flow_counting_setting(new_val)
    if hasattr(stream_manager, "set_flow_counting_enabled"):
        stream_manager.set_flow_counting_enabled(new_val)
    _audit("FLOW_COUNTING_TOGGLED", target="tracking.flow_counting_enabled", details=f"enabled={new_val}")
    return jsonify({"ok": True, "flow_counting_enabled": new_val})


@app.route("/occupancy")
@login_required
def occupancy():
    today = datetime.now().strftime("%Y-%m-%d")
    selected_date = request.args.get("date", today).strip() or today
    occupancy_summary = db.get_daily_summary(date_str=selected_date)
    raw_events = db.get_recent_events(limit=150, date_str=selected_date)
    occupancy_events = []
    for ev in raw_events:
        item = dict(ev)
        item["confidence"] = _to_confidence_pct(item.get("confidence", 0.0), item.get("person_type", "UNKNOWN"))
        occupancy_events.append(item)
    hourly_stats = _compute_hourly_occupancy_stats(occupancy_events)

    return render_template(
        "occupancy.html",
        occupancy_summary=occupancy_summary,
        occupancy_events=occupancy_events,
        hourly_stats=hourly_stats,
        capacity_limit=CAPACITY_LIMIT,
    )


@app.route("/occupancy/reset", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def reset_occupancy_counts():
    stream_manager.reset_counts()
    _audit("OCCUPANCY_RESET", target=datetime.now().strftime("%Y-%m-%d"), details="Reset daily occupancy counters to 0")
    flash("Today's occupancy counters have been reset to 0.", "info")
    return redirect(url_for("occupancy"))


# ---------------------------------------------------------------------------
# Security Alerts & Snapshot Serving Routes
# ---------------------------------------------------------------------------
@app.route("/security-alerts")
@login_required
def security_alerts():
    alerts = db.get_security_alerts(limit=300)
    enriched_alerts = []
    stats = {"unknown_person": 0, "camera_offline": 0, "multiple_id": 0, "spoof_attempt": 0, "active": 0}

    for alert in alerts:
        item = dict(alert)
        item["snapshot_url"] = _build_snapshot_url(item.get("snapshot_path"))
        enriched_alerts.append(item)

        a_type = str(item.get("alert_type", "")).upper()
        if a_type == "UNKNOWN_PERSON":
            stats["unknown_person"] += 1
        elif a_type == "CAMERA_OFFLINE":
            stats["camera_offline"] += 1
        elif "MULTIPLE" in a_type:
            stats["multiple_id"] += 1
        elif "SPOOF" in a_type:
            stats["spoof_attempt"] += 1
        if str(item.get("status", "")).upper() == "ACTIVE":
            stats["active"] += 1

    raw_pending = db.get_pending_snapshots(status="ALL")
    pending_snapshots = []
    for snap in raw_pending[:100]:
        s_item = dict(snap)
        s_item["snapshot_url"] = _build_snapshot_url(s_item.get("snapshot_path"))
        pending_snapshots.append(s_item)

    cluster_rec = None
    try:
        tracker_ref = getattr(stream_manager, "_get_tracker", lambda: None)()
        if tracker_ref is not None and getattr(tracker_ref, "staged_recognizer", None) is not None:
            cluster_rec = tracker_ref.staged_recognizer
        elif str(SETTINGS.get("recognition", {}).get("backend", "lbph")).lower() in ("sface", "arcface_onnx"):
            cluster_rec = _get_shared_face_recognizer()
    except Exception:
        cluster_rec = None

    alert_clusters, grouped_alert_ids = cluster_active_identity_alerts(
        alerts=enriched_alerts,
        pending_snapshots=pending_snapshots,
        resolve_path_fn=_resolve_snapshot_file_path,
        build_url_fn=_build_snapshot_url,
        recognizer=cluster_rec,
    )
    for grp in alert_clusters:
        if grp.get("suggestion"):
            grp["suggestion"]["score_pct"] = _to_confidence_pct(
                grp["suggestion"].get("similarity", 0.0), "KNOWN"
            )

    return render_template(
        "security_alerts.html",
        alerts=enriched_alerts,
        pending_snapshots=pending_snapshots,
        alert_clusters=alert_clusters,
        grouped_alert_ids=grouped_alert_ids,
        employees=db.get_all_employees(),
        next_employee_id=db.generate_next_employee_id(),
        alert_stats=stats,
        cameras=stream_manager.get_camera_list(),
    )


def _save_snapshot_face_for_training(abs_snap, dest_dir, file_tag="snapshot"):
    """Copy a snapshot (preferring fast YuNet tight padded face crop when detected) into dest_dir."""
    if not abs_snap or not os.path.isfile(abs_snap):
        return False
    os.makedirs(dest_dir, exist_ok=True)
    dest_file = os.path.join(
        dest_dir,
        f"{file_tag}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}.jpg",
    )
    try:
        img = cv2.imread(abs_snap)
        if img is not None and getattr(img, "size", 0) > 0:
            rec = _get_shared_face_recognizer()
            if rec is not None and getattr(rec, "_yunet", None) is not None:
                face_row, ref_img = rec.detect_largest_face(img)
                if face_row is not None:
                    fx, fy, fw, fh = [int(v) for v in face_row[:4]]
                    pad = max(16, int(max(fw, fh) * 0.25))
                    ih, iw = ref_img.shape[:2]
                    crop = ref_img[
                        max(0, fy - pad) : min(ih, fy + fh + pad),
                        max(0, fx - pad) : min(iw, fx + fw + pad),
                    ]
                    if crop.size > 0 and cv2.imwrite(dest_file, crop):
                        return True
    except Exception:
        pass
    shutil.copy2(abs_snap, dest_file)
    return True


def _assign_snapshot_to_employee(abs_snap, form_data, file_tag="snapshot"):
    """Assign a captured face snapshot (or alert event) to an existing or newly created employee."""
    assign_mode = (form_data.get("assign_mode") or "new").strip().lower()
    if assign_mode == "existing":
        existing_emp_id = (form_data.get("existing_employee_id") or "").strip()
        if not existing_emp_id:
            raise ValueError("Please choose an existing employee to assign.")
        emp = db.get_employee(existing_emp_id)
        if not emp:
            raise LookupError(f"Employee '{existing_emp_id}' not found.")
        target_emp = dict(emp)
    else:
        name = (form_data.get("name") or "").strip()
        department = (form_data.get("department") or "").strip()
        position = (form_data.get("position") or "").strip()
        employee_id = (form_data.get("employee_id") or "").strip() or None
        target_emp = db.register_employee(
            name=name,
            department=department,
            position=position,
            employee_id=employee_id,
        )

    copied_photo = False
    retrain_ok, retrain_msg = True, ""
    if abs_snap and os.path.isfile(abs_snap):
        dest_dir = os.path.join(get_face_database_dir(), target_emp["employee_id"])
        copied_photo = _save_snapshot_face_for_training(abs_snap, dest_dir, file_tag=file_tag)
        if copied_photo:
            retrain_ok, retrain_msg = _safe_retrain_face_model()

    return target_emp, copied_photo, retrain_ok, retrain_msg


@app.route("/security-alerts/pending/<int:snapshot_id>/resolve", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def resolve_pending_snapshot_route(snapshot_id):
    new_status = (request.form.get("status") or "REVIEWED").strip().upper()
    if new_status not in ("REVIEWED", "DISMISSED", "ENROLLED"):
        new_status = "REVIEWED"
    db.resolve_pending_snapshot(snapshot_id, new_status=new_status)
    _audit("PENDING_SNAPSHOT_RESOLVED", target=f"snapshot#{snapshot_id}", details=f"status={new_status}")
    flash(f"Pending snapshot #{snapshot_id} marked as {new_status}.", "info")
    return redirect(url_for("security_alerts"))


@app.route("/security-alerts/pending/<int:snapshot_id>/enroll", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def enroll_pending_snapshot(snapshot_id):
    """Assign an existing or new employee to a pending visitor snapshot, enroll, and acknowledge matching alert."""
    snaps = [s for s in db.get_pending_snapshots(status="ALL") if int(s["id"]) == int(snapshot_id)]
    if not snaps:
        flash("Pending snapshot not found.", "warning")
        return redirect(url_for("security_alerts"))

    snap = snaps[0]
    abs_snap = _resolve_snapshot_file_path(snap.get("snapshot_path"))
    if not abs_snap:
        flash("Snapshot image file no longer exists on disk.", "danger")
        return redirect(url_for("security_alerts"))

    try:
        emp, copied_photo, ok, msg = _assign_snapshot_to_employee(
            abs_snap=abs_snap,
            form_data=request.form,
            file_tag=f"snapshot_{snapshot_id}",
        )
    except (DuplicatePersonError, ValueError, LookupError) as exc:
        flash(str(exc), "warning")
        return redirect(url_for("security_alerts"))

    actor = session.get("username", "Security Admin")
    note = f"Approved & assigned to {emp['name']} ({emp['employee_id']})"
    db.mark_alert_and_snapshot_assigned(
        snapshot_id=snapshot_id,
        snapshot_path=snap.get("snapshot_path"),
        acknowledged_by=actor,
        assignment_note=note,
    )
    _audit(
        "PENDING_SNAPSHOT_ENROLLED",
        target=emp["employee_id"],
        details=f"snapshot#{snapshot_id}, name={emp['name']}, photo_saved={copied_photo}, retrained={ok}",
    )
    flash(
        f"Assigned snapshot #{snapshot_id} to {emp['name']} ({emp['employee_id']})"
        + (" and retrained recognizer." if (copied_photo and ok) else (f" (training note: {msg})." if copied_photo else ".")),
        "success" if (not copied_photo or ok) else "warning",
    )
    return redirect(url_for("security_alerts"))


@app.route("/security-alerts/<int:alert_id>/approve-assign", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def approve_and_assign_alert(alert_id):
    """Approve an active security alert and assign/enroll the captured person in one step."""
    alert = db.get_security_alert(alert_id)
    if not alert:
        flash("Alert not found.", "warning")
        return redirect(url_for("security_alerts"))

    abs_snap = _resolve_snapshot_file_path(alert.get("snapshot_path"))
    try:
        emp, copied_photo, ok, msg = _assign_snapshot_to_employee(
            abs_snap=abs_snap,
            form_data=request.form,
            file_tag=f"alert_{alert_id}",
        )
    except (DuplicatePersonError, ValueError, LookupError) as exc:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": False, "error": str(exc)}), 400
        flash(str(exc), "warning")
        return redirect(url_for("security_alerts"))

    actor = session.get("username", "Security Admin")
    note = f"Approved & assigned to {emp['name']} ({emp['employee_id']})"
    db.mark_alert_and_snapshot_assigned(
        alert_id=alert_id,
        snapshot_path=alert.get("snapshot_path"),
        acknowledged_by=actor,
        assignment_note=note,
    )
    if alert.get("track_id") is not None:
        try:
            db.upgrade_entry_event_identity(
                track_id=alert["track_id"],
                person_id=emp["employee_id"],
                person_name=emp["name"],
                date_str=alert.get("date"),
                camera_id=alert.get("camera_id"),
            )
        except Exception:
            pass

    _audit(
        "ALERT_APPROVED_AND_ASSIGNED",
        target=f"alert#{alert_id}",
        details=f"employee={emp['employee_id']}, name={emp['name']}, photo_saved={copied_photo}, retrained={ok}",
    )

    msg_text = (
        f"Alert #{alert_id} approved & assigned to {emp['name']} ({emp['employee_id']})"
        + (" and retrained recognizer." if (copied_photo and ok) else (f" (training note: {msg})." if copied_photo else "."))
    )
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"ok": True, "status": "ACKNOWLEDGED", "employee_id": emp["employee_id"], "message": msg_text}), 200
    flash(msg_text, "success" if (not copied_photo or ok) else "warning")
    return redirect(url_for("security_alerts"))


@app.route("/security-alerts/<int:alert_id>/acknowledge", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def acknowledge_alert(alert_id):
    actor = session.get("username", "Security Admin")
    updated = db.acknowledge_security_alert(alert_id, acknowledged_by=actor)
    _audit(
        "ALERT_ACKNOWLEDGED",
        target=f"alert#{alert_id}",
        status="SUCCESS" if updated else "FAILED",
    )
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"ok": bool(updated), "status": "ACKNOWLEDGED"}), (200 if updated else 404)
    flash("Security alert acknowledged." if updated else "Alert not found.", "success" if updated else "warning")
    return redirect(url_for("security_alerts"))


@app.route("/security-alerts/<int:alert_id>/dismiss", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def dismiss_alert(alert_id):
    actor = session.get("username", "Security Admin")
    updated = db.dismiss_security_alert(alert_id, acknowledged_by=actor)
    _audit(
        "ALERT_DISMISSED",
        target=f"alert#{alert_id}",
        status="SUCCESS" if updated else "FAILED",
    )
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"ok": bool(updated), "status": "DISMISSED"}), (200 if updated else 404)
    flash("Security alert dismissed." if updated else "Alert not found.", "info" if updated else "warning")
    return redirect(url_for("security_alerts"))


@app.route("/security-alerts/bulk-approve-assign", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def bulk_approve_assign_alerts():
    """Approve & assign an entire cluster of similar alerts/snapshots to one employee in one step."""
    payload = request.get_json(silent=True) or {}
    if payload:
        raw_ids = payload.get("alert_ids") or []
        form_data = payload
    else:
        raw_ids = request.form.getlist("alert_ids")
        if len(raw_ids) == 1 and "," in str(raw_ids[0]):
            raw_ids = [x.strip() for x in str(raw_ids[0]).split(",") if x.strip()]
        form_data = request.form

    alert_ids = []
    for x in raw_ids:
        try:
            aid = int(x)
            if aid not in alert_ids:
                alert_ids.append(aid)
        except (TypeError, ValueError):
            continue

    if not alert_ids:
        return jsonify({"ok": False, "error": "Select at least one photo/alert to approve and assign."}), 400

    # Resolve or register the target employee first (training once after saving all unique crops)
    try:
        target_emp, _, _, _ = _assign_snapshot_to_employee(
            abs_snap=None,
            form_data=form_data,
            file_tag="bulk",
        )
    except (DuplicatePersonError, ValueError, LookupError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    actor = session.get("username", "Security Admin")
    emp_id = target_emp["employee_id"]
    emp_name = target_emp["name"]
    dest_dir = os.path.join(get_face_database_dir(), emp_id)

    seen_paths = set()
    saved_photos = 0
    resolved_count = 0
    note = f"Bulk approved & assigned ({len(alert_ids)} alerts) to {emp_name} ({emp_id})"

    for aid in alert_ids:
        al = db.get_security_alert(aid)
        if not al:
            continue
        snap_rel = al.get("snapshot_path")
        abs_snap = _resolve_snapshot_file_path(snap_rel)
        if abs_snap and abs_snap not in seen_paths and saved_photos < 15:
            seen_paths.add(abs_snap)
            if _save_snapshot_face_for_training(abs_snap, dest_dir, file_tag=f"bulk_{aid}"):
                saved_photos += 1

        if db.mark_alert_and_snapshot_assigned(
            alert_id=aid,
            snapshot_path=snap_rel,
            acknowledged_by=actor,
            assignment_note=note,
        ):
            resolved_count += 1

        if al.get("track_id") is not None:
            try:
                db.upgrade_entry_event_identity(
                    track_id=al["track_id"],
                    person_id=emp_id,
                    person_name=emp_name,
                    date_str=al.get("date"),
                    camera_id=al.get("camera_id"),
                )
            except Exception:
                pass

    retrain_ok, retrain_msg = (True, "")
    if saved_photos > 0:
        retrain_ok, retrain_msg = _safe_retrain_face_model()

    _audit(
        "ALERTS_BULK_APPROVED_ASSIGNED",
        target=emp_id,
        details=f"alerts={resolved_count}, photos_saved={saved_photos}, retrained={retrain_ok}",
    )
    return jsonify({
        "ok": True,
        "employee_id": emp_id,
        "name": emp_name,
        "resolved_count": resolved_count,
        "saved_photos": saved_photos,
        "retrain_ok": retrain_ok,
        "message": (
            f"Bulk approved {resolved_count} alert(s) -> {emp_name} ({emp_id}) "
            f"with {saved_photos} face sample(s)"
            + (" and updated recognizer." if retrain_ok else f" ({retrain_msg}).")
        ),
    })


@app.route("/security-alerts/snapshot/remove", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def remove_snapshot_from_cluster():
    """Dismiss a non-matching alert/snapshot from a person cluster and delete its orphan image file."""
    payload = request.get_json(silent=True) or request.form
    try:
        alert_id = int(payload.get("alert_id"))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Invalid alert_id."}), 400

    al = db.get_security_alert(alert_id)
    if not al:
        return jsonify({"ok": False, "error": "Alert not found."}), 404

    actor = session.get("username", "Security Admin")
    snap_rel = al.get("snapshot_path")
    db.dismiss_security_alert(alert_id, acknowledged_by=actor)

    # Also mark any matching PENDING snapshot row as DISMISSED
    if snap_rel:
        for s in db.get_pending_snapshots(status="PENDING"):
            if str(s.get("snapshot_path") or "").strip() == str(snap_rel).strip():
                db.resolve_pending_snapshot(s["id"], new_status="DISMISSED")

    deleted_file = False
    abs_snap = _resolve_snapshot_file_path(snap_rel)
    if abs_snap and os.path.isfile(abs_snap):
        still_active_ref = any(
            a.get("snapshot_path") == snap_rel and str(a.get("status", "")).upper() == "ACTIVE"
            for a in db.get_security_alerts(status="ACTIVE", limit=500)
        )
        still_enrolled_ref = any(
            s.get("snapshot_path") == snap_rel and str(s.get("status", "")).upper() == "ENROLLED"
            for s in db.get_pending_snapshots(status="ENROLLED")
        )
        if not still_active_ref and not still_enrolled_ref:
            try:
                os.remove(abs_snap)
                deleted_file = True
            except OSError:
                pass

    _audit(
        "CLUSTER_SNAPSHOT_REMOVED",
        target=f"alert#{alert_id}",
        details=f"deleted_file={deleted_file}",
    )
    return jsonify({"ok": True, "alert_id": alert_id, "deleted_file": deleted_file})


@app.route("/security-alerts/bulk-dismiss", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def bulk_dismiss_alerts():
    """Dismiss all active alerts belonging to an unidentified person cluster."""
    payload = request.get_json(silent=True) or {}
    raw_ids = payload.get("alert_ids") or []
    actor = session.get("username", "Security Admin")
    dismissed = 0
    for x in raw_ids:
        try:
            aid = int(x)
        except (TypeError, ValueError):
            continue
        if db.dismiss_security_alert(aid, acknowledged_by=actor):
            dismissed += 1
    _audit("ALERTS_BULK_DISMISSED", target="cluster", details=f"dismissed={dismissed}")
    return jsonify({"ok": True, "dismissed_count": dismissed})


@app.route("/snapshots/<path:filename>")
@login_required
def serve_snapshot(filename):
    snap_dir = os.path.abspath(os.path.join(PROJECT_ROOT, "reports", "pending_snapshots"))
    target = os.path.abspath(os.path.join(snap_dir, filename))
    if not target.startswith(snap_dir + os.sep) or not os.path.isfile(target):
        abort(404)
    rel = os.path.relpath(target, snap_dir)
    return send_from_directory(snap_dir, rel)


# ---------------------------------------------------------------------------
# System Health Dashboard, Backup Scheduler, User Management & Audit Logs
# ---------------------------------------------------------------------------
@app.route("/system-health")
@login_required
@role_required(ROLE_ADMIN, ROLE_SECURITY)
def system_health():
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(PROJECT_ROOT)
    proc_mem_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    cpu_pct = round(psutil.cpu_percent(interval=0.1), 1)

    if db.is_postgres:
        db_display_path = "PostgreSQL (DATABASE_URL)"
        try:
            with db.get_connection() as conn:
                sz = conn.execute("SELECT pg_database_size(current_database()) / 1024.0").fetchone()[0]
                db_size_kb = round(float(sz or 0.0), 1)
        except Exception:
            db_size_kb = 0.0
    else:
        db_display_path = db.db_path
        db_size_kb = round(os.path.getsize(db.db_path) / 1024.0, 1) if os.path.exists(db.db_path) else 0.0
    table_counts = db.get_system_table_counts()
    yolo_path = os.path.join(PROJECT_ROOT, "yolov8n.pt")
    trainer_path = get_face_trainer_path()
    label_map_path = get_label_map_path()

    with db.get_connection() as conn:
        users = [
            dict(r)
            for r in conn.execute(
                "SELECT id, username, role, must_change_password, COALESCE(is_active, 1) AS is_active, last_login, created_at FROM app_users ORDER BY id ASC"
            ).fetchall()
        ]

    audit_action = request.args.get("audit_action", "ALL").strip()
    audit_user = request.args.get("audit_user", "").strip()
    audit_logs = db.get_audit_logs(
        action=audit_action or "ALL",
        username=audit_user or None,
        limit=150,
    )

    health_metrics = {
        "cpu_pct": cpu_pct,
        "ram_pct": round(vm.percent, 1),
        "ram_used_gb": round(vm.used / (1024 ** 3), 2),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "process_mem_mb": proc_mem_mb,
        "disk_pct": round(disk.percent, 1),
        "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        "db_path": db_display_path,
        "db_backend": db.backend_name,
        "db_size_kb": db_size_kb,
        "table_counts": table_counts,
        "models": {
            "yolo_present": os.path.exists(yolo_path),
            "lbph_present": os.path.exists(trainer_path),
            "label_map_present": os.path.exists(label_map_path),
        },
        "gpu": get_gpu_status(PROJECT_ROOT),
        "multi_camera_enabled": MULTI_CAMERA_ENABLED,
        "cameras": stream_manager.get_camera_list(),
    }

    return render_template(
        "system_health.html",
        health=health_metrics,
        scheduler=backup_scheduler.get_status(),
        users=users,
        valid_roles=VALID_ROLES,
        audit_logs=audit_logs,
        audit_action=audit_action,
        audit_user=audit_user,
    )


@app.route("/system-health/backup-now", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def trigger_backup():
    res = backup_scheduler.trigger_now(tag="manual")
    ok = res.get("status") == "SUCCESS"
    _audit(
        "BACKUP_CREATED",
        target=os.path.basename(res.get("backup_path") or ""),
        details=f"status={res.get('status')}, size={res.get('size_bytes', 0)}",
        status="SUCCESS" if ok else "FAILED",
    )
    flash(
        f"Database backup created: {os.path.basename(res['backup_path'])}" if ok else f"Backup failed: {res.get('error')}",
        "success" if ok else "danger",
    )
    return redirect(url_for("system_health"))


@app.route("/system-health/restore", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def restore_backup():
    filename = secure_filename(request.form.get("backup_filename", "").strip())
    if not filename:
        flash("Please choose a valid backup file to restore.", "warning")
        return redirect(url_for("system_health"))

    backup_dir = os.path.abspath(backup_manager.backup_dir)
    target_path = os.path.abspath(os.path.join(backup_dir, filename))
    if not target_path.startswith(backup_dir + os.sep) or not os.path.isfile(target_path):
        flash("Selected backup file was not found.", "danger")
        return redirect(url_for("system_health"))

    # Best-effort quiesce: stop local camera/writer threads and reject new requests while
    # the SQLite file is being replaced. This does not make restoring a live PostgreSQL DB safe
    # (that path is rejected by BackupManager).
    paused_runtime = False
    scheduler_was_running = False
    if not getattr(db, "is_postgres", False):
        MAINTENANCE_MODE.set()
        try:
            # Let any request that passed the maintenance check finish, then wait for the
            # rest to drain so no in-flight write touches the database during the swap.
            time.sleep(0.05)
            _drain_inflight(timeout=30.0)
        except Exception:
            app.logger.exception("Timed out waiting for in-flight requests before restore")
        try:
            scheduler_was_running = bool(backup_scheduler.get_status().get("running"))
            if scheduler_was_running:
                backup_scheduler.stop()
        except Exception:
            pass
        if hasattr(stream_manager, "shutdown") and hasattr(stream_manager, "start"):
            try:
                stream_manager.shutdown()
                paused_runtime = True
            except Exception:
                app.logger.exception("Failed to pause camera runtime before restore")

    try:
        res = backup_manager.restore_database(target_path)
    finally:
        if paused_runtime:
            try:
                stream_manager.start()
            except Exception:
                app.logger.exception("Failed to restart camera runtime after restore")
        if scheduler_was_running:
            try:
                backup_scheduler.start()
            except Exception:
                app.logger.exception("Failed to restart backup scheduler after restore")
        MAINTENANCE_MODE.clear()

    ok = res.get("status") == "SUCCESS"
    _audit(
        "BACKUP_RESTORED",
        target=filename,
        details=f"safety_backup={os.path.basename(res.get('safety_backup') or '')}",
        status="SUCCESS" if ok else "FAILED",
    )
    flash(
        f"Database restored from {filename}." if ok else f"Restore failed: {res.get('error')}",
        "success" if ok else "danger",
    )
    return redirect(url_for("system_health"))


@app.route("/system-health/backup/<filename>/download")
@login_required
@role_required(ROLE_ADMIN)
def download_backup(filename):
    safe_name = secure_filename(filename)
    backup_dir = os.path.abspath(backup_manager.backup_dir)
    target = os.path.abspath(os.path.join(backup_dir, safe_name))
    if not target.startswith(backup_dir + os.sep) or not os.path.isfile(target):
        abort(404)
    _audit("BACKUP_DOWNLOADED", target=safe_name)
    return send_from_directory(backup_dir, safe_name, as_attachment=True)


@app.route("/system-health/users/create", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def create_user():
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    role = request.form.get("role", ROLE_VIEWER).strip()

    if len(username) < 3:
        flash("Username must be at least 3 characters.", "danger")
        return redirect(url_for("system_health"))
    if role not in VALID_ROLES:
        flash("Invalid role selected.", "danger")
        return redirect(url_for("system_health"))

    strong_ok, msg = _validate_password_strength(password)
    if not strong_ok:
        flash(msg, "danger")
        return redirect(url_for("system_health"))

    try:
        with db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO app_users (username, password_hash, role, must_change_password)
                VALUES (?, ?, ?, 1)
                """,
                (username, generate_password_hash(password), role),
            )
        _audit("USER_CREATED", target=username, details=f"role={role}, force_password_change=True")
        flash(f"User '{username}' ({role}) created. Password change will be required on first login.", "success")
    except Exception as exc:
        _audit("USER_CREATE_ERROR", target=username, details=str(exc), status="FAILED")
        flash(f"Could not create user: {exc}", "danger")

    return redirect(url_for("system_health"))


@app.route("/system-health/users/<int:user_id>/reset-password", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def reset_user_password(user_id):
    temp_password = request.form.get("temp_password", "")
    strong_ok, msg = _validate_password_strength(temp_password)
    if not strong_ok:
        flash(msg, "danger")
        return redirect(url_for("system_health"))

    with db.get_connection() as conn:
        user = conn.execute("SELECT username FROM app_users WHERE id = ?", (user_id,)).fetchone()
        if not user:
            flash("User not found.", "warning")
            return redirect(url_for("system_health"))
        conn.execute(
            "UPDATE app_users SET password_hash = ?, must_change_password = 1, "
            "session_version = COALESCE(session_version, 1) + 1 WHERE id = ?",
            (generate_password_hash(temp_password), user_id),
        )

    _audit("USER_PASSWORD_RESET", target=user["username"], details="Forced change on next login")
    flash(f"Temporary password set for '{user['username']}'. Password change will be required on next login.", "success")
    return redirect(url_for("system_health"))


def _active_admin_count(conn, exclude_user_id=None):
    sql = "SELECT COUNT(*) FROM app_users WHERE role = ? AND COALESCE(is_active, 1) = 1"
    params = [ROLE_ADMIN]
    if exclude_user_id is not None:
        sql += " AND id != ?"
        params.append(int(exclude_user_id))
    return conn.execute(sql, params).fetchone()[0]


@app.route("/system-health/users/<int:user_id>/role", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def update_user_role(user_id):
    new_role = (request.form.get("role") or "").strip()
    if new_role not in VALID_ROLES:
        flash("Invalid role selected.", "danger")
        return redirect(url_for("system_health"))

    with db.get_connection() as conn:
        user = conn.execute("SELECT id, username, role FROM app_users WHERE id = ?", (user_id,)).fetchone()
        if not user:
            flash("User not found.", "warning")
            return redirect(url_for("system_health"))
        if user["role"] == ROLE_ADMIN and new_role != ROLE_ADMIN and _active_admin_count(conn, exclude_user_id=user_id) == 0:
            flash("Cannot demote the last active Administrator account.", "danger")
            return redirect(url_for("system_health"))
        conn.execute(
            "UPDATE app_users SET role = ?, session_version = COALESCE(session_version, 1) + 1 WHERE id = ?",
            (new_role, user_id),
        )
        new_sv_row = conn.execute("SELECT session_version FROM app_users WHERE id = ?", (user_id,)).fetchone()
        new_sv = int(new_sv_row["session_version"]) if new_sv_row else 1

    if int(session.get("user_id", -1)) == int(user_id):
        # Keep the actor's own session valid; other sessions for this user are revoked.
        session["role"] = new_role
        session["sv"] = new_sv
    _audit("USER_ROLE_UPDATED", target=user["username"], details=f"role={user['role']} -> {new_role}")
    flash(f"Updated role for '{user['username']}' to {new_role}.", "success")
    return redirect(url_for("system_health"))


@app.route("/system-health/users/<int:user_id>/toggle-active", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def toggle_user_active(user_id):
    with db.get_connection() as conn:
        user = conn.execute(
            "SELECT id, username, role, COALESCE(is_active, 1) AS is_active FROM app_users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if not user:
            flash("User not found.", "warning")
            return redirect(url_for("system_health"))

        new_state = 0 if int(user["is_active"]) == 1 else 1
        if new_state == 0 and user["role"] == ROLE_ADMIN and _active_admin_count(conn, exclude_user_id=user_id) == 0:
            flash("Cannot deactivate the last active Administrator account.", "danger")
            return redirect(url_for("system_health"))
        conn.execute(
            "UPDATE app_users SET is_active = ?, session_version = COALESCE(session_version, 1) + 1 WHERE id = ?",
            (new_state, user_id),
        )

    _audit("USER_STATUS_UPDATED", target=user["username"], details=f"is_active={new_state}")
    flash(f"User '{user['username']}' {'activated' if new_state == 1 else 'deactivated'}.", "info")
    return redirect(url_for("system_health"))


@app.route("/system-health/users/<int:user_id>/delete", methods=["POST"])
@login_required
@role_required(ROLE_ADMIN)
def delete_user_account(user_id):
    with db.get_connection() as conn:
        user = conn.execute("SELECT id, username, role FROM app_users WHERE id = ?", (user_id,)).fetchone()
        if not user:
            flash("User not found.", "warning")
            return redirect(url_for("system_health"))
        if int(session.get("user_id", -1)) == int(user_id):
            flash("You cannot delete your own active session account.", "warning")
            return redirect(url_for("system_health"))
        if user["role"] == ROLE_ADMIN and _active_admin_count(conn, exclude_user_id=user_id) == 0:
            flash("Cannot delete the last active Administrator account.", "danger")
            return redirect(url_for("system_health"))
        conn.execute("DELETE FROM app_users WHERE id = ?", (user_id,))

    _audit("USER_DELETED", target=user["username"], details=f"Deleted role={user['role']}")
    flash(f"Deleted user account '{user['username']}'.", "info")
    return redirect(url_for("system_health"))


@app.route("/system-health/audit-logs/export")
@login_required
@role_required(ROLE_ADMIN)
def export_audit_logs():
    logs = db.get_audit_logs(limit=1000)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Date", "Time", "Username", "Role", "Action", "Target", "Status", "IP Address", "Details"])
    for row in logs:
        writer.writerow([
            row.get("id", ""),
            row.get("date", ""),
            row.get("time", ""),
            row.get("username", ""),
            row.get("role", ""),
            row.get("action", ""),
            row.get("target", ""),
            row.get("status", ""),
            row.get("ip_address", ""),
            row.get("details", ""),
        ])
    _audit("AUDIT_LOGS_EXPORTED", details=f"Exported {len(logs)} audit entries")
    mem = io.BytesIO(output.getvalue().encode("utf-8"))
    return send_file(
        mem,
        as_attachment=True,
        download_name=f"audit_logs_{datetime.now().strftime('%Y%m%d')}.csv",
        mimetype="text/csv",
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = get_port(5000)
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    if isinstance(stream_manager, MultiCameraManager) and not CLOUD_DASHBOARD_ONLY:
        stream_manager.start()
    try:
        app.run(host=host, port=port, debug=debug_mode, threaded=True, use_reloader=False)
    finally:
        if hasattr(stream_manager, "shutdown"):
            stream_manager.shutdown()
