"""
AI Human Recognition System - Hardened Production Flask Application
===================================================================
Production web console integrating:
- Initial administrator provisioning (/setup) with zero hardcoded credentials
- Forced password change on first login (/change-password) & strong password policy
- Role-Based Access Control (Administrator, Security Officer, Viewer)
- Comprehensive audit logging (audit_logs table) for all user actions
- Face enrollment biometric quality checks (blur, lighting, single-face validation)
- Passive anti-spoofing detection & SPOOF_SUSPECTED security alerting
- Automated SQLite/biometric BackupScheduler & System Health / Recovery dashboard
"""

import base64
import logging
import mimetypes
import os
import re
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_limiter import Limiter
from flask_wtf.csrf import CSRFProtect
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import generate_password_hash
from werkzeug.utils import secure_filename

# ---------------------------------------------------------------------------
# Project Paths & Isolated Runtime Environment (before ML/YOLO imports)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.runtime_config import get_port, load_env  # noqa: E402
from utils.simulated_camera import SimulatedCamera  # noqa: E402
from utils.snapshot_clusters import owner_face  # noqa: E402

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

from blueprints import register_blueprints  # noqa: E402
from blueprints.tracks import employee_details  # noqa: E402
from camera_engine.manager import MultiCameraManager  # noqa: E402
from database.backup_manager import BackupManager, BackupScheduler  # noqa: E402
from database.db_manager import (  # noqa: E402
    DatabaseConnectionError,
    DatabaseManager,
    DuplicatePersonError,  # noqa: F401 - re-exported for callers/tests
    get_face_database_dir,
    get_face_trainer_path,
    get_label_map_path,
    get_settings_path,
    load_settings,
)
from inference.face_recognizer import StagedFaceRecognizer  # noqa: E402
from models.recognition.face_quality import evaluate_face_image_quality  # noqa: E402
from models.recognition.train_model import train_face_model  # noqa: E402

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

FORCE_HTTPS = os.environ.get("FORCE_HTTPS", "0").lower() in ("1", "true", "yes")
CLOUD_DASHBOARD_ONLY = os.environ.get("CLOUD_DASHBOARD_ONLY", "0").lower() in ("1", "true", "yes")
TRUSTED_PROXY_COUNT = max(0, int(os.environ.get("TRUSTED_PROXY_COUNT", "0") or 0))


def _load_or_create_secret_key():
    """Return secret key from env or persist a generated key inside config/ with restricted permissions."""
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
        except OSError as exc:
            logging.getLogger(__name__).warning("Failed reading %s: %s", key_file, exc)
    generated = secrets.token_hex(32)
    try:
        with open(key_file, "w", encoding="utf-8") as f:
            f.write(generated)
        try:
            os.chmod(key_file, 0o600)
        except OSError as exc:
            logging.getLogger(__name__).debug("Could not chmod %s to 0600: %s", key_file, exc)
    except OSError as exc:
        logging.getLogger(__name__).warning("Failed persisting secret key to %s: %s", key_file, exc)
    return generated


def _get_client_ip():
    """Return trusted client IP; only honor X-Forwarded-For when TRUSTED_PROXY_COUNT > 0 (SEC-2)."""
    if TRUSTED_PROXY_COUNT > 0:
        xff = request.headers.get("X-Forwarded-For", "")
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                idx = max(0, len(parts) - TRUSTED_PROXY_COUNT)
                return parts[idx]
    return request.remote_addr or "127.0.0.1"


# Ensure static asset MIME types are registered consistently on Windows (nosniff-safe)
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("image/svg+xml", ".svg")
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("font/ttf", ".ttf")

app = Flask(__name__, template_folder="templates", static_folder="static")
if TRUSTED_PROXY_COUNT > 0:
    app.wsgi_app = ProxyFix(
        app.wsgi_app,
        x_for=TRUSTED_PROXY_COUNT,
        x_proto=TRUSTED_PROXY_COUNT,
        x_host=TRUSTED_PROXY_COUNT,
        x_prefix=TRUSTED_PROXY_COUNT,
    )
app.secret_key = _load_or_create_secret_key()
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=7)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("SESSION_COOKIE_SECURE", "1" if FORCE_HTTPS else "0").lower() in ("1", "true", "yes")
app.config["WTF_CSRF_TIME_LIMIT"] = 3600

csrf = CSRFProtect(app)
limiter = Limiter(
    _get_client_ip,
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
except OSError as exc:
    app.logger.warning("Could not initialize file logger: %s", exc)

if not os.environ.get("FLASK_SECRET_KEY") and (FORCE_HTTPS or CLOUD_DASHBOARD_ONLY):
    app.logger.warning("FLASK_SECRET_KEY is not set in environment; using generated key in config/.flask_secret.")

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
    except Exception as exc:
        app.logger.warning("Failed to start BackupScheduler: %s", exc)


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
    """Record user or security action in audit_logs, falling back to app logger on failure (SEC-7)."""
    try:
        actor = username or session.get("username", "anonymous")
        actor_role = role or session.get("role", "Unauthenticated")
        ip_addr = _get_client_ip()
        db.record_audit_log(
            username=actor,
            role=actor_role,
            action=action,
            target=target,
            details=details,
            ip_address=ip_addr,
            status=status,
        )
    except Exception as exc:
        app.logger.warning(
            "Audit write failed (action=%s, target=%s, status=%s): %s",
            action,
            target,
            status,
            exc,
            exc_info=True,
        )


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
    ip = _get_client_ip()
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


@app.errorhandler(DatabaseConnectionError)
def handle_database_connection_error(exc):
    """Return controlled 503 degraded response instead of an unhandled 500 on DB outage (Q15)."""
    app.logger.error("Database connection unavailable: %s", exc)
    if request.path.startswith("/api/") or request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"ok": False, "error": "Database temporarily unavailable."}), 503
    return Response("Service temporarily unavailable (database connection error).", status=503, mimetype="text/plain")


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
# Live Camera & AI Tracker Stream Manager (Legacy Fallback)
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
            except Exception as exc:
                app.logger.debug("CameraWorker release warning: %s", exc)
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
                except Exception as exc:
                    app.logger.warning("Failed to record CAMERA_OFFLINE alert: %s", exc)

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
                    time.sleep(0.05)
                    continue

            if frame.shape[1] != self.manager.width or frame.shape[0] != self.manager.height:
                frame = cv2.resize(frame, (self.manager.width, self.manager.height))

            raw_copy = frame.copy()
            with self._lock:
                self._latest_raw_frame = raw_copy
            annotated = frame
            tracker = self.manager._get_tracker()
            if tracker is not None:
                try:
                    with self.manager._tracker_lock:
                        annotated, _ = tracker.process_frame(frame)
                except Exception as exc:
                    app.logger.debug("CameraWorker process_frame warning: %s", exc)

            encoded_ok, buffer = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            with self._lock:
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
            except Exception as exc:
                app.logger.debug("CameraWorker stop release warning: %s", exc)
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
            except Exception as exc:
                app.logger.warning("VideoStreamManager tracker init failed: %s", exc)
                self._tracker = None
        return self._tracker

    def set_flow_counting_enabled(self, enabled):
        flag = bool(enabled)
        with self._tracker_lock:
            if self._tracker is not None and hasattr(self._tracker, "set_flow_counting_enabled"):
                try:
                    self._tracker.set_flow_counting_enabled(flag)
                except Exception as exc:
                    app.logger.debug("set_flow_counting_enabled failed: %s", exc)

    def reload_face_model(self):
        with self._tracker_lock:
            if self._tracker is not None:
                try:
                    if hasattr(self._tracker, "refresh_face_gallery"):
                        self._tracker.refresh_face_gallery()
                    elif hasattr(self._tracker, "_init_face_recognizer"):
                        self._tracker._init_face_recognizer()
                except Exception as exc:
                    app.logger.warning("reload_face_model failed: %s", exc)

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
                except OSError as exc:
                    app.logger.debug("Failed removing temp video %s: %s", delete_path, exc)
            return True
        return False

    def shutdown(self):
        """Stop every capture worker so the SQLite file can be replaced safely."""
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
            self._probe_cache = None
            self.active_video_info = None
        for worker in workers:
            try:
                worker.stop()
            except Exception as exc:
                app.logger.debug("Worker stop warning during shutdown: %s", exc)

    def start(self):
        """Resume after ``shutdown``; workers restart lazily on next access."""
        with self._lock:
            self._probe_cache = None

    def get_latest_raw_frame(self, camera_index=None):
        if CLOUD_DASHBOARD_ONLY:
            return None
        worker = self._get_worker(camera_index=camera_index)
        for _ in range(60):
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
            cameras = list(self._probe_cache)
        else:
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
            except Exception as exc:
                app.logger.debug("get_latest_detection error: %s", exc)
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
# Shared Helpers (Face Enrollment Quality, Retraining, Browser Inference, Metrics)
# ---------------------------------------------------------------------------
def _check_persistent_biometric_storage():
    """Guard biometric uploads on ephemeral cloud deployments without persistent disk (P5)."""
    if CLOUD_DASHBOARD_ONLY and not (os.environ.get("PERSISTENT_STORAGE_DIR") or "").strip():
        return (
            False,
            "Biometric face-photo uploads are disabled in CLOUD_DASHBOARD_ONLY mode without PERSISTENT_STORAGE_DIR configured.",
        )
    return True, ""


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
    """Validate biometric quality and save uploaded face images to face_database/<employee_id>."""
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

_BROWSER_ANALYZE_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="browser-analyze")
_BROWSER_TRACKER_LOCK = threading.Lock()
_BROWSER_TRACKER = None
_BROWSER_TRACKER_KEY = None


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


def _get_browser_analysis_tracker():
    """Dedicated isolated tracker for /api/recognition/analyze-frame (never mutates live camera trackers, Q7)."""
    global _BROWSER_TRACKER, _BROWSER_TRACKER_KEY
    key = (None if db.is_postgres else db.db_path, CAPACITY_LIMIT)
    with _BROWSER_TRACKER_LOCK:
        if _BROWSER_TRACKER is None or _BROWSER_TRACKER_KEY != key:
            from occupancy_tracker import OccupancyTracker

            shared_engine = getattr(stream_manager, "shared_engine", None)
            _BROWSER_TRACKER = OccupancyTracker(
                db_path=None if db.is_postgres else db.db_path,
                capacity_limit=CAPACITY_LIMIT,
                camera_id="browser_cam",
                camera_name="Browser Cam",
                flow_counting_enabled=False,
                shared_engine=shared_engine,
                shared_face_recognizer=_get_shared_face_recognizer(),
            )
            _BROWSER_TRACKER_KEY = key
        return _BROWSER_TRACKER


def _get_active_alerts_summary(limit=5):
    """Return (active_count, serialized_recent_alerts) for top navbar and live telemetry."""
    try:
        active_alerts = db.get_security_alerts(status="ACTIVE", limit=50)
    except Exception as exc:
        app.logger.debug("Active alerts summary query failed: %s", exc)
        return 0, []

    serialized = []
    for alert in active_alerts[: max(1, int(limit))]:
        item = dict(alert)
        serialized.append({
            "id": item.get("id"),
            "alert_type": item.get("alert_type", "UNKNOWN_PERSON"),
            "severity": item.get("severity", "MEDIUM"),
            "message": item.get("message", ""),
            "track_id": item.get("track_id"),
            "camera_id": item.get("camera_id"),
            "camera_name": item.get("camera_name"),
            "date": item.get("date", ""),
            "time": item.get("time", ""),
            "snapshot_url": _build_snapshot_url(item.get("snapshot_path")),
        })
    return len(active_alerts), serialized


def _run_browser_frame_task(frame):
    with _BROWSER_TRACKER_LOCK:
        tracker = _get_browser_analysis_tracker()
        if tracker is None:
            return None
        _, events = tracker.process_frame(frame, annotate=False)
        latest = tracker.get_latest_recognized_employee(include_unknown=True)
        alert_count, recent_alerts = _get_active_alerts_summary(limit=5)
        return {
            "ok": True,
            "events": events,
            "latest_detection": _format_live_detection_payload(latest) if latest else None,
            "active_alert_count": alert_count,
            "recent_alerts": recent_alerts,
        }


def _analyze_browser_frame_safe(frame):
    """Run browser frame inference on a bounded worker pool without blocking live camera pipelines."""
    future = _BROWSER_ANALYZE_EXECUTOR.submit(_run_browser_frame_task, frame)
    return future.result(timeout=30.0)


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
            except Exception as exc:
                app.logger.warning("Background LBPH retrain failed: %s", exc)

    threading.Thread(target=_worker, name="lbph-bg-retrain", daemon=True).start()


def _retrain_after_erasure():
    """Run synchronous retrain after soft-delete/purge, staying compatible with 0-arg test stubs."""
    try:
        return _safe_retrain_face_model(sync_lbph=True)
    except TypeError:
        return _safe_retrain_face_model()


def _refresh_runtime_trackers_after_enrollment():
    """Refresh live camera and browser trackers and re-arm active non-KNOWN tracks."""
    stream_manager.reload_face_model()
    with _BROWSER_TRACKER_LOCK:
        if _BROWSER_TRACKER is not None:
            if hasattr(_BROWSER_TRACKER, "refresh_face_gallery"):
                _BROWSER_TRACKER.refresh_face_gallery()
            if hasattr(_BROWSER_TRACKER, "reset_unknown_tracks"):
                _BROWSER_TRACKER.reset_unknown_tracks()


def _safe_retrain_face_model(sync_lbph=False):
    """Update face recognition model & live camera gallery cleanly (sync_lbph=True for purge/delete, D19)."""
    try:
        rec_backend = str(SETTINGS.get("recognition", {}).get("backend", "lbph")).lower()
        if rec_backend in ("sface", "arcface_onnx"):
            rec = _get_shared_face_recognizer()
            if rec.active_backend in ("sface", "arcface_onnx"):
                emb_total = rec.rebuild_embeddings(
                    face_db_dir=get_face_database_dir(),
                    incremental=True,
                )
                _refresh_runtime_trackers_after_enrollment()
                if sync_lbph:
                    train_face_model(
                        dataset_path=get_face_database_dir(),
                        trainer_path=get_face_trainer_path(),
                        label_map_path=get_label_map_path(),
                    )
                else:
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
            with _SHARED_REC_LOCK:
                if _SHARED_REC_INSTANCE is not None:
                    _SHARED_REC_INSTANCE.refresh_gallery()
            _refresh_runtime_trackers_after_enrollment()
        return ok, msg
    except Exception as exc:
        app.logger.warning("Face model retrain failed: %s", exc)
        return False, str(exc)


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


def _extract_diverse_faces_from_video(video_path, session_dir, target_count=10, sample_fps=5.0, max_frames=240):
    """Scan a video file once, collect diverse sharp face crops into session_dir, and return preview URLs."""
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
            if frame_idx % step != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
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


def _save_snapshot_face_for_training(abs_snap, dest_dir, file_tag="snapshot", require_face=False):
    """Copy a snapshot (preferring fast YuNet tight padded face crop when detected) into dest_dir.

    With require_face, a snapshot in which the detector finds no face is not saved (returns False).
    """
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
            if require_face and rec is not None and getattr(rec, "_yunet", None) is not None:
                face = owner_face(rec, img)
                return face is not None and bool(cv2.imwrite(dest_file, face))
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
    except Exception as exc:
        app.logger.debug("Snapshot face crop fallback to raw copy: %s", exc)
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
        ok_store, store_err = _check_persistent_biometric_storage()
        if not ok_store:
            raise ValueError(store_err)
        dest_dir = os.path.join(get_face_database_dir(), target_emp["employee_id"])
        copied_photo = _save_snapshot_face_for_training(abs_snap, dest_dir, file_tag=file_tag)
        if copied_photo:
            if hasattr(db, "record_employee_consent"):
                db.record_employee_consent(target_emp["employee_id"])
            retrain_ok, retrain_msg = _safe_retrain_face_model()

    return target_emp, copied_photo, retrain_ok, retrain_msg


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


# Progress of the one-off video scan, polled by the import dialog.
VIDEO_PROGRESS = {"active": False, "percent": None, "frames_done": 0, "frames_total": 0}


def _process_video_once_and_cleanup(video_path, display_name, delete_after=True, sample_fps=6.0):
    """Scan a video file end-to-end once, record events via OccupancyTracker, and delete temp video if requested."""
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
        shared_engine=getattr(stream_manager, "shared_engine", None),
        shared_face_recognizer=getattr(stream_manager, "shared_face_recognizer", None),
    )

    frames_total = 0
    frames_analyzed = 0
    crossing_events = 0
    recognized = {}
    base_ts = time.time()
    auto_paused = (
        stream_manager.pause_live_cameras()
        if hasattr(stream_manager, "pause_live_cameras")
        else []
    )
    # A running replay of another file holds memory too. (Stopping it may delete its temp
    # upload, so leave it alone when it is the very file being processed.)
    replay = getattr(stream_manager, "active_video_info", None)
    if replay and os.path.abspath(replay.get("path") or "") != os.path.abspath(video_path):
        stream_manager.stop_video_source()
        auto_paused = list(auto_paused) + list(getattr(stream_manager, "_video_auto_paused_ids", None) or [])
        stream_manager._video_auto_paused_ids = []
    expected = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    VIDEO_PROGRESS.update(active=True, percent=0 if expected else None, frames_done=0, frames_total=expected)

    try:
        while True:
            if frames_total % step != 0:
                if not cap.grab():
                    break
                frames_total += 1
                continue
            VIDEO_PROGRESS["frames_done"] = frames_total
            if expected:
                # Containers can under-report their frame count, so never claim 100% early.
                VIDEO_PROGRESS["percent"] = min(99, int(frames_total * 100 / expected))
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames_total += 1

            if frame.shape[1] > target_w or frame.shape[0] > target_h:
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
        VIDEO_PROGRESS["active"] = False
        cap.release()
        if hasattr(tracker, "shutdown"):
            tracker.shutdown()
        if auto_paused and hasattr(stream_manager, "resume_live_cameras"):
            try:
                stream_manager.resume_live_cameras(auto_paused)
            except Exception as exc:
                app.logger.warning("Failed resuming auto-paused live cameras: %s", exc)

    db_writer = getattr(stream_manager, "db_writer", None)
    if db_writer is not None and hasattr(db_writer, "flush"):
        try:
            db_writer.flush(timeout=5.0)
        except Exception as exc:
            app.logger.debug("db_writer flush warning after video batch: %s", exc)

    deleted_file = False
    if delete_after and os.path.isfile(video_path):
        try:
            os.remove(video_path)
            deleted_file = True
        except OSError as exc:
            app.logger.debug("Failed deleting temp video %s: %s", video_path, exc)

    return {
        "frames_total": frames_total,
        "frames_analyzed": frames_analyzed,
        "crossing_events": crossing_events,
        "recognized_count": len(recognized),
        "recognized_people": list(recognized.values()),
        "deleted_file": deleted_file,
    }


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


def _valid_iso_date(value):
    """Return the normalized ISO date string, or None when invalid/missing."""
    try:
        return datetime.strptime(str(value), "%Y-%m-%d").date().isoformat()
    except (TypeError, ValueError):
        return None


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


def _to_confidence_pct(raw_conf, person_type="KNOWN", backend=None):
    """Convert raw LBPH distance or cosine similarity (0..1) to a calibrated 0-100% match score."""
    if str(person_type or "UNKNOWN").upper() not in ("KNOWN", "UNCERTAIN"):
        return 0.0
    rec_backend = str(backend or SETTINGS.get("recognition", {}).get("backend", "lbph")).lower()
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


def _format_live_detection_payload(live_det):
    """Normalize a tracker detection dict into the UI/API live detection payload."""
    if not live_det:
        return None
    p_type = str(live_det.get("person_type") or ("KNOWN" if live_det.get("employee_id") else "UNKNOWN")).upper()
    emp_id = live_det.get("employee_id") or "UNKNOWN"
    emp = db.get_employee(emp_id) if emp_id not in ("", "UNKNOWN") else None
    details = employee_details(sys.modules[__name__], emp_id) if emp else None  # this module
    photo_url = (details or {}).get("photo_url", "")
    if not photo_url and live_det.get("camera_id") and isinstance(live_det.get("track_id"), int):
        photo_url = url_for("track_photo", camera_id=live_det["camera_id"], track_id=live_det["track_id"])
    backend = str(
        live_det.get("recognition_backend")
        or live_det.get("backend")
        or SETTINGS.get("recognition", {}).get("backend", "sface")
    ).lower()
    last_seen = live_det.get("last_seen")
    if last_seen:
        try:
            det_time = datetime.fromtimestamp(float(last_seen)).strftime("%H:%M:%S")
        except (TypeError, ValueError, OSError):
            det_time = datetime.now().strftime("%H:%M:%S")
    else:
        det_time = datetime.now().strftime("%H:%M:%S")
    return {
        "person_id": emp_id,
        "person_name": live_det.get("name") or (emp or {}).get("name") or "Unknown Person",
        "department": live_det.get("department") or (emp or {}).get("department", ""),
        "position": live_det.get("position") or (emp or {}).get("position", ""),
        "person_type": p_type,
        "confidence": _to_confidence_pct(live_det.get("confidence", 0.0), p_type, backend=backend),
        "backend": backend,
        "liveness_ok": live_det.get("liveness_ok", True),
        "spoof_rejected": bool(live_det.get("spoof_rejected", False)),
        "track_id": live_det.get("track_id", "-"),
        "event_type": live_det.get("event_type", "DETECTION"),
        "camera_id": live_det.get("camera_id"),
        "camera_name": live_det.get("camera_name"),
        "last_seen": last_seen,
        "time": det_time,
        "snapshot_url": photo_url,
        "details": details,
    }


def _get_detection_targeting_settings():
    """Return normalized person-detection targeting, confidence floor, and box-size settings."""
    trk_cfg = SETTINGS.get("tracking", {})
    inf_cfg = SETTINGS.get("inference", {})
    yolo_cfg = SETTINGS.get("yolo", {})
    rec_cfg = SETTINGS.get("recognition", {})
    raw_mode = str(trk_cfg.get("detection_target_mode", "face_and_body")).strip().lower()
    mode = raw_mode if raw_mode in ("face_focused", "face_and_body", "body_only") else "face_and_body"
    return {
        "target_mode": mode,
        "yolo_conf": round(float(inf_cfg.get("conf", yolo_cfg.get("conf", 0.35)) or 0.35), 2),
        "min_box_area_pct": round(float(trk_cfg.get("min_box_area_pct", 1.0) or 0.0), 1),
        "similarity_threshold": round(float(rec_cfg.get("similarity_threshold", 0.38) or 0.38), 2),
    }


def _upsert_yaml_key(content, section, key, value_literal):
    """Update `key` inside YAML `section` cleanly while preserving surrounding comments."""
    sec_pat = re.compile(rf"(?ms)(^{re.escape(section)}:\s*\n)((?:[ \t]+.*\n|[ \t]*\n)*)")
    m_sec = sec_pat.search(content)
    if m_sec:
        block = m_sec.group(2)
        key_pat = re.compile(rf"(?m)^([ \t]+{re.escape(key)}\s*:\s*)([^#\r\n]*)")
        if key_pat.search(block):
            new_block = key_pat.sub(
                lambda match: f"{match.group(1)}{value_literal}  " if "#" in content[m_sec.start(2) + match.end(): m_sec.start(2) + match.end() + 40] else f"{match.group(1)}{value_literal}",
                block,
                count=1,
            )
        else:
            new_block = f"  {key}: {value_literal}\n" + block
        return content[: m_sec.start(2)] + new_block + content[m_sec.end(2) :]
    return content.rstrip() + f"\n\n{section}:\n  {key}: {value_literal}\n"


def _persist_detection_targeting_settings(
    target_mode=None,
    yolo_conf=None,
    min_box_area_pct=None,
    similarity_threshold=None,
    settings_path=None,
):
    """Validate, apply in memory, and persist detection targeting & confidence settings to settings.yaml."""
    updates = []
    if target_mode is not None:
        mode_norm = str(target_mode).strip().lower()
        if mode_norm not in ("face_focused", "face_and_body", "body_only"):
            raise ValueError("Invalid detection target mode. Choose face_focused, face_and_body, or body_only.")
        SETTINGS.setdefault("tracking", {})["detection_target_mode"] = mode_norm
        updates.append(("tracking", "detection_target_mode", f'"{mode_norm}"'))

    if yolo_conf is not None:
        conf_val = round(float(yolo_conf), 2)
        if not (0.15 <= conf_val <= 0.95):
            raise ValueError("Detection confidence threshold must be between 0.15 and 0.95.")
        SETTINGS.setdefault("inference", {})["conf"] = conf_val
        SETTINGS.setdefault("yolo", {})["conf"] = conf_val
        SETTINGS.setdefault("occupancy", {})["yolo_conf"] = conf_val
        updates.append(("inference", "conf", f"{conf_val:.2f}"))
        updates.append(("yolo", "conf", f"{conf_val:.2f}"))

    if min_box_area_pct is not None:
        area_val = round(float(min_box_area_pct), 1)
        if not (0.0 <= area_val <= 25.0):
            raise ValueError("Minimum person box area (%) must be between 0.0 and 25.0.")
        SETTINGS.setdefault("tracking", {})["min_box_area_pct"] = area_val
        updates.append(("tracking", "min_box_area_pct", f"{area_val:.1f}"))

    if similarity_threshold is not None:
        sim_val = round(float(similarity_threshold), 2)
        if not (0.20 <= sim_val <= 0.85):
            raise ValueError("Face match similarity threshold must be between 0.20 and 0.85.")
        SETTINGS.setdefault("recognition", {})["similarity_threshold"] = sim_val
        updates.append(("recognition", "similarity_threshold", f"{sim_val:.2f}"))

    target = settings_path or get_settings_path()
    try:
        if updates and os.path.isfile(target):
            with open(target, "r", encoding="utf-8") as f:
                content = f.read()
            for sec, key, lit in updates:
                content = _upsert_yaml_key(content, sec, key, lit)
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
    except OSError as exc:
        app.logger.warning("Failed persisting detection targeting settings to %s: %s", target, exc)

    return _get_detection_targeting_settings()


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
    except OSError as exc:
        app.logger.warning("Failed persisting flow_counting_enabled to %s: %s", target, exc)
    return flag


@app.context_processor
def inject_global_template_context():
    """Populate top navbar notifications, system health, RBAC helpers, and config on every page."""
    try:
        active_alerts = db.get_security_alerts(status="ACTIVE", limit=50)
    except Exception as exc:
        app.logger.debug("Context processor active alert query failed: %s", exc)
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
        "detection_targeting": _get_detection_targeting_settings(),
        "live_feeds_paused": bool(getattr(stream_manager, "is_live_feeds_paused", lambda: False)()),
    }


# ---------------------------------------------------------------------------
# Blueprint Registration (Q3)
# ---------------------------------------------------------------------------
register_blueprints(app, csrf, limiter, login_required, role_required, ROLE_ADMIN, ROLE_SECURITY)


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
