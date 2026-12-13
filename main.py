"""
AI Human Recognition, Attendance and Occupancy Monitoring System
===============================================================
Main application dashboard integrating YOLOv8 person detection, ByteTrack tracking,
dual boundary line crossing (Entry/Exit), CLAHE face recognition, attendance recording,
real-time 6-metric occupancy monitoring, security alerts, and management dashboards.
"""

import logging
import os
import subprocess
import sys
import tempfile
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox

import cv2
from PIL import Image, ImageTk

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = CURRENT_DIR
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

# Configure project-local writable directories before ML/Torch imports
CONFIG_DIR = os.path.join(PROJECT_ROOT, "config")
TEMP_DIR = os.path.join(CONFIG_DIR, "temp")
INDUCTOR_DIR = os.path.join(CONFIG_DIR, "torchinductor")
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(INDUCTOR_DIR, exist_ok=True)

os.environ.setdefault("TEMP", TEMP_DIR)
os.environ.setdefault("TMP", TEMP_DIR)
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", INDUCTOR_DIR)
os.environ.setdefault("YOLO_CONFIG_DIR", CONFIG_DIR)
tempfile.tempdir = os.environ["TEMP"]

from camera_engine.reader import CameraReader
from database.backup_manager import BackupManager
from database.db_manager import load_settings
from occupancy_tracker import OccupancyTracker
from reports.attendance_report import open_attendance_report
from reports.management_dashboard import open_management_dashboard
from reports.occupancy_report_gui import open_occupancy_report
from reports.security_alerts_gui import open_security_alerts
from utils.simulated_camera import SimulatedCamera  # noqa: F401 - kept for compatibility

log = logging.getLogger("visionguard.main")

SETTINGS = load_settings()
CAPACITY_LIMIT = SETTINGS.get("security", {}).get("capacity_limit", 50)

# ==========================
# TRACKER & SYSTEM GLOBALS
# ==========================
tracker = OccupancyTracker(capacity_limit=CAPACITY_LIMIT)
backup_manager = BackupManager(
    db_path=None if tracker.db.is_postgres else tracker.db.db_path,
    database_url=tracker.db.database_url if tracker.db.is_postgres else None,
    retention_days=SETTINGS.get("backup", {}).get("retention_days", 30),
    max_backups=SETTINGS.get("backup", {}).get("max_backups", 50),
)
if SETTINGS.get("backup", {}).get("auto_backup_enabled", True):
    try:
        backup_manager.auto_backup_if_due(
            interval_hours=SETTINGS.get("backup", {}).get("interval_hours", 24)
        )
    except Exception:
        log.warning("Auto-backup check failed at startup", exc_info=True)

video = None
running = False
_camera_file_lock = None


def _acquire_camera_lock():
    global _camera_file_lock
    if _camera_file_lock is not None:
        return True
    try:
        from filelock import FileLock
        from filelock import Timeout as FileLockTimeout

        lock_path = os.path.join(PROJECT_ROOT, "runtime", "cameras.lock")
        os.makedirs(os.path.dirname(lock_path), exist_ok=True)
        lock = FileLock(lock_path, timeout=0)
        lock.acquire()
        _camera_file_lock = lock
        return True
    except FileLockTimeout:
        return False
    except Exception:
        log.debug("Camera lock acquisition skipped due to unexpected error", exc_info=True)
        return True


def _release_camera_lock():
    global _camera_file_lock
    if _camera_file_lock is not None:
        try:
            _camera_file_lock.release()
        except Exception:
            log.debug("Failed releasing camera lock", exc_info=True)
        _camera_file_lock = None


# ==========================
# CAMERA STREAM & FAILOVER
# ==========================
class ReliableCameraStream:
    """Camera controller wrapping CameraReader for hardware webcams with simulated failover and recovery."""

    def __init__(self, sources=None, width=1040, height=560):
        self.sources = list(sources) if sources is not None else [0, 1]
        self.width = int(width)
        self.height = int(height)
        self.cap = None
        self._reader = None
        self.source_desc = "None"

    def _build_reader(self, source, enable_simulated_fallback=True):
        return CameraReader(
            {
                "id": "desktop_cam_0",
                "name": "CAM-01",
                "source": source,
                "masked_source": str(source),
                "capture_width": self.width,
                "capture_height": self.height,
                "enable_simulated_fallback": enable_simulated_fallback,
            }
        )

    def _wait_for_first_frame(self, timeout=2.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self._reader is not None:
            frame, _, _ = self._reader.get_latest_frame()
            if frame is not None:
                return frame
            time.sleep(0.02)
        return None

    def open(self):
        self.release()
        candidates = self.sources or [0]
        for src in candidates:
            reader = self._build_reader(src, enable_simulated_fallback=False)
            if reader._open_source() and not reader.using_simulated:
                reader.enable_sim_fallback = True
                self._reader = reader
                self._reader.start()
                self._wait_for_first_frame(timeout=1.5)
                self.cap = self._reader._cap
                self.source_desc = f"Hardware Camera ({src})"
                return True
            reader._release_cap()

        # None of the hardware sources succeeded; start CameraReader with simulated failover + reprobe
        fallback_reader = self._build_reader(candidates[0], enable_simulated_fallback=True)
        self._reader = fallback_reader
        self._reader.start()
        self._wait_for_first_frame(timeout=2.0)
        self.cap = self._reader._cap
        if self._reader.using_simulated:
            self.source_desc = "Failover: Simulated Camera Feed"
        else:
            self.source_desc = f"Hardware Camera ({candidates[0]})"
        return True

    def isOpened(self):
        if self._reader is not None:
            return (
                self._reader.status in ("STARTING", "ONLINE", "SIMULATED", "RECONNECTING")
                and not self._reader._stop_event.is_set()
            )
        return self.cap is not None and self.cap.isOpened()

    def read(self):
        if self._reader is None:
            if self.cap is None:
                return False, None
            return self.cap.read()

        frame, _, _ = self._reader.get_latest_frame()
        if frame is None:
            frame = self._wait_for_first_frame(timeout=1.0)
        self.cap = self._reader._cap
        if self._reader.status == "ONLINE" and not self._reader.using_simulated:
            self.source_desc = f"Hardware Camera ({self._reader.source})"
        elif self._reader.using_simulated:
            self.source_desc = "Failover: Simulated Camera Feed"
        if frame is None:
            return False, None
        return True, frame

    def release(self):
        if self._reader is not None:
            try:
                self._reader.stop()
            except Exception:
                log.debug("Failed stopping ReliableCameraStream reader", exc_info=True)
            self._reader = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                log.debug("Failed releasing ReliableCameraStream capture", exc_info=True)
            self.cap = None


def open_camera_source(index=0):
    """Open hardware camera source with simulated fallback."""
    cam_cfg = SETTINGS.get("camera", {})
    stream = ReliableCameraStream(
        sources=[index, cam_cfg.get("fallback_index", 1)],
        width=cam_cfg.get("frame_width", 1040),
        height=cam_cfg.get("frame_height", 560),
    )
    stream.open()
    return stream, stream.source_desc


# ==========================
# BUTTON FUNCTIONS
# ==========================
def register_employee():
    """Launch the Employee Registration window, passing any currently recognized employee."""
    reg_script = os.path.join(CURRENT_DIR, "registration", "register_employee.py")
    if os.path.exists(reg_script):
        cmd = [sys.executable, reg_script]
        recognized = tracker.get_latest_recognized_employee() if hasattr(tracker, "get_latest_recognized_employee") else None
        if recognized and recognized.get("employee_id"):
            cmd.extend(["--recognized-id", str(recognized["employee_id"])])
        env = os.environ.copy()
        env["OCCUPANCY_DB_PATH"] = tracker.db.db_path
        subprocess.Popen(cmd, cwd=CURRENT_DIR, env=env)
    else:
        messagebox.showinfo("Register Employee", "Registration script not found at registration/register_employee.py")


def attendance_report():
    """Launch the Attendance Analytics & Comprehensive Report window."""
    open_attendance_report(parent=root, db_path=tracker.db.db_path)


def open_occupancy_events():
    """Launch the Occupancy & Recognition Event Report viewer."""
    open_occupancy_report(parent=root, db_path=tracker.db.db_path)


def open_security_view():
    """Launch the Institutional Security Alerts Dashboard."""
    open_security_alerts(parent=root, db_path=tracker.db.db_path)


def open_management_view():
    """Launch the Executive Management KPI Dashboard."""
    open_management_dashboard(parent=root, db_path=tracker.db.db_path)


def reset_counts():
    """Reset today's occupancy counters to zero after user confirmation."""
    confirm = messagebox.askyesno(
        "Confirm Reset",
        "Are you sure you want to reset today's occupancy and entry/exit counters to 0?",
    )
    if confirm:
        tracker.reset_counts()
        update_gui_metrics()
        info_id_val.config(text="None")
        info_name_val.config(text="None")
        info_status_val.config(text="Counters Reset")
        info_time_val.config(text=datetime.now().strftime("%H:%M:%S"))


# ==========================
# OPEN VIDEO / START WEBCAM
# ==========================
def open_video():
    global video, running
    stop_video()
    file_path = filedialog.askopenfilename(
        filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv *.webm"), ("All Files", "*.*")]
    )
    if not file_path:
        return
    video = cv2.VideoCapture(file_path)
    if not video.isOpened():
        messagebox.showerror("Error", f"Could not open video file: {file_path}")
        return
    running = True
    play_video()


def start_webcam():
    global video, running
    if running:
        return
    if not _acquire_camera_lock():
        msg = (
            "Another VisionGuard process (for example wsgi.py / run_local.ps1) already owns the cameras "
            "(runtime/cameras.lock). Stop the web server before running main.py."
        )
        print(f"[ERROR] {msg}")
        messagebox.showerror("Cameras In Use", msg)
        return
    cam_idx = SETTINGS.get("camera", {}).get("primary_index", 0)
    video, cam_desc = open_camera_source(cam_idx)
    if not video.isOpened():
        _release_camera_lock()
        messagebox.showerror("Error", "Cannot open webcam device.")
        return
    print(f"[STARTUP] Camera opened: {cam_desc}")
    running = True
    play_video()


def stop_video():
    global video, running
    running = False
    if video is not None:
        video.release()
        video = None
    video_label.configure(image="", text="Video / Webcam Will Appear Here")


# ==========================
# GUI METRIC UPDATES & LOOP
# ==========================
def update_gui_metrics():
    """Update all 6 dashboard counter cards with real-time numbers."""
    metrics = tracker.get_metrics()
    current_occupancy_val.config(text=str(metrics["current_occupancy"]))
    known_inside_val.config(text=str(metrics["known_inside"]))
    unknown_inside_val.config(text=str(metrics["unknown_inside"]))
    total_entered_val.config(text=str(metrics["total_entries"]))
    total_exited_val.config(text=str(metrics["total_exits"]))
    peak_occupancy_val.config(text=str(metrics["peak_occupancy"]))


def play_video():
    global video, running
    if not running or video is None:
        return
    success, frame = video.read()
    if not success:
        stop_video()
        return

    annotated_frame, crossing_events = tracker.process_frame(frame)
    update_gui_metrics()

    if crossing_events:
        latest = crossing_events[-1]
        info_id_val.config(text=f"Track #{latest['track_id']} ({latest['person_id']})")
        info_name_val.config(text=str(latest["person_name"]))
        status_text = f"{latest['event_type']} ({latest['person_type']}) - Occ: {latest['current_occupancy']}"
        info_status_val.config(text=status_text)
        info_time_val.config(text=latest["timestamp"])

    rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb_frame).resize((1040, 560), Image.Resampling.LANCZOS)
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk, text="")
    video_label.after(30, play_video)


def update_time():
    time_label.config(text=datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
    root.after(1000, update_time)


def on_closing():
    stop_video()
    _release_camera_lock()
    root.destroy()


# ==========================
# GUI SETUP
# ==========================
root = tk.Tk()
root.title("AI Human Recognition System - Occupancy & Attendance")
root.geometry("1420x940")
root.configure(bg="#F1F5F9")

header_frame = tk.Frame(root, bg="#0F172A", pady=12)
header_frame.pack(fill="x")

tk.Label(
    header_frame,
    text="AI Human Recognition, Attendance and Occupancy Monitoring System",
    font=("Arial", 20, "bold"),
    fg="#F8FAFC",
    bg="#0F172A",
).pack()

time_label = tk.Label(header_frame, font=("Arial", 12), fg="#94A3B8", bg="#0F172A")
time_label.pack(pady=2)
update_time()

dashboard_frame = tk.Frame(root, bg="#F1F5F9", pady=8)
dashboard_frame.pack(fill="x", padx=15)

card_data = [
    ("current_occupancy", "CURRENT OCCUPANCY", "Inside Institution", "#1E3A8A"),
    ("known_inside", "KNOWN PERSONS", "Staff & Students", "#065F46"),
    ("unknown_inside", "UNKNOWN PERSONS", "Visitors & Guests", "#92400E"),
    ("total_entered", "TOTAL ENTRIES", "Cumulative Today", "#0F766E"),
    ("total_exited", "TOTAL EXITS", "Cumulative Today", "#991B1B"),
    ("peak_occupancy", "PEAK OCCUPANCY", "Maximum Today", "#581C87"),
]

metric_widgets = {}
for col_idx, (m_id, m_title, m_sub, m_bg) in enumerate(card_data):
    card = tk.Frame(dashboard_frame, bg=m_bg, padx=12, pady=8, relief="ridge", bd=2)
    card.grid(row=0, column=col_idx, padx=6, sticky="nsew")
    dashboard_frame.columnconfigure(col_idx, weight=1)
    tk.Label(card, text=m_title, font=("Arial", 9, "bold"), fg="#E2E8F0", bg=m_bg).pack()
    lbl_num = tk.Label(card, text="0", font=("Arial", 22, "bold"), fg="#FFFFFF", bg=m_bg)
    lbl_num.pack(pady=2)
    tk.Label(card, text=m_sub, font=("Arial", 7), fg="#CBD5E1", bg=m_bg).pack()
    metric_widgets[m_id] = lbl_num

current_occupancy_val = metric_widgets["current_occupancy"]
known_inside_val = metric_widgets["known_inside"]
unknown_inside_val = metric_widgets["unknown_inside"]
total_entered_val = metric_widgets["total_entered"]
total_exited_val = metric_widgets["total_exited"]
peak_occupancy_val = metric_widgets["peak_occupancy"]
update_gui_metrics()

button_frame = tk.Frame(root, bg="#F1F5F9", pady=6)
button_frame.pack(fill="x", padx=15)
btn_style = {"font": ("Arial", 10, "bold"), "height": 1, "relief": "raised", "bd": 2}

tk.Button(button_frame, text="▶ Open Video", width=13, bg="#2563EB", fg="white", command=open_video, **btn_style).grid(row=0, column=0, padx=4, pady=2, sticky="nsew")
tk.Button(button_frame, text="📷 Start Webcam", width=13, bg="#0D9488", fg="white", command=start_webcam, **btn_style).grid(row=0, column=1, padx=4, pady=2, sticky="nsew")
tk.Button(button_frame, text="⏹ Stop Video", width=12, bg="#64748B", fg="white", command=stop_video, **btn_style).grid(row=0, column=2, padx=4, pady=2, sticky="nsew")
tk.Button(button_frame, text="👤 Register Staff", width=14, bg="#16A34A", fg="white", command=register_employee, **btn_style).grid(row=0, column=3, padx=4, pady=2, sticky="nsew")
tk.Button(button_frame, text="📋 Attendance Analytics", width=18, bg="#D97706", fg="white", command=attendance_report, **btn_style).grid(row=0, column=4, padx=4, pady=2, sticky="nsew")
tk.Button(button_frame, text="📊 Occupancy Log", width=14, bg="#7C3AED", fg="white", command=open_occupancy_events, **btn_style).grid(row=0, column=5, padx=4, pady=2, sticky="nsew")
tk.Button(button_frame, text="🚨 Security Alerts", width=14, bg="#B91C1C", fg="white", command=open_security_view, **btn_style).grid(row=0, column=6, padx=4, pady=2, sticky="nsew")
tk.Button(button_frame, text="🏛 Management KPI", width=15, bg="#1E3A8A", fg="white", command=open_management_view, **btn_style).grid(row=0, column=7, padx=4, pady=2, sticky="nsew")
tk.Button(button_frame, text="🔄 Reset Counts", width=12, bg="#DC2626", fg="white", command=reset_counts, **btn_style).grid(row=0, column=8, padx=4, pady=2, sticky="nsew")

for c in range(9):
    button_frame.columnconfigure(c, weight=1)

main_content = tk.Frame(root, bg="#F1F5F9")
main_content.pack(fill="both", expand=True, padx=15, pady=4)

video_frame = tk.LabelFrame(
    main_content,
    text="Real-Time YOLOv8 + ByteTrack Detection Feed (Entry & Exit Boundaries)",
    font=("Arial", 10, "bold"),
    bg="#F8FAFC",
    padx=6,
    pady=6,
)
video_frame.pack(side="top", fill="both", expand=True)

video_label = tk.Label(
    video_frame,
    text="Video / Webcam Will Appear Here\n\nClick 'Open Video' or 'Start Webcam' to begin tracking.",
    font=("Arial", 16),
    bg="#020617",
    fg="#94A3B8",
)
video_label.pack(fill="both", expand=True)

info_frame = tk.LabelFrame(
    main_content,
    text="Latest Boundary Crossing & Recognized Person Event",
    font=("Arial", 10, "bold"),
    bg="#F8FAFC",
    padx=10,
    pady=6,
)
info_frame.pack(side="bottom", fill="x", pady=6)

grid_info = tk.Frame(info_frame, bg="#F8FAFC")
grid_info.pack(fill="x")

tk.Label(grid_info, text="Person / Track ID:", font=("Arial", 9, "bold"), bg="#F8FAFC", fg="#475569").grid(row=0, column=0, sticky="w", padx=10)
info_id_val = tk.Label(grid_info, text="None", font=("Arial", 10, "bold"), bg="#F8FAFC", fg="#0F172A")
info_id_val.grid(row=0, column=1, sticky="w", padx=5)

tk.Label(grid_info, text="Name:", font=("Arial", 9, "bold"), bg="#F8FAFC", fg="#475569").grid(row=0, column=2, sticky="w", padx=15)
info_name_val = tk.Label(grid_info, text="None", font=("Arial", 10, "bold"), bg="#F8FAFC", fg="#0F172A")
info_name_val.grid(row=0, column=3, sticky="w", padx=5)

tk.Label(grid_info, text="Event Status:", font=("Arial", 9, "bold"), bg="#F8FAFC", fg="#475569").grid(row=0, column=4, sticky="w", padx=15)
info_status_val = tk.Label(grid_info, text="Waiting for crossing events...", font=("Arial", 10, "bold"), bg="#F8FAFC", fg="#2563EB")
info_status_val.grid(row=0, column=5, sticky="w", padx=5)

tk.Label(grid_info, text="Timestamp:", font=("Arial", 9, "bold"), bg="#F8FAFC", fg="#475569").grid(row=0, column=6, sticky="w", padx=15)
info_time_val = tk.Label(grid_info, text="--:--:--", font=("Arial", 10), bg="#F8FAFC", fg="#64748B")
info_time_val.grid(row=0, column=7, sticky="w", padx=5)

root.protocol("WM_DELETE_WINDOW", on_closing)

if __name__ == "__main__":
    print("[STARTUP] AI Human Recognition System dashboard ready.")
    root.after(400, start_webcam)
    if os.environ.get("OCCUPANCY_AUTO_CLOSE"):
        try:
            close_ms = int(float(os.environ["OCCUPANCY_AUTO_CLOSE"]) * 1000)
            root.after(close_ms, on_closing)
        except Exception:
            log.debug("Invalid OCCUPANCY_AUTO_CLOSE value", exc_info=True)
    root.mainloop()
