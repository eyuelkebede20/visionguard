"""
Per-Camera Background Frame Reader
==================================
Dedicated capture thread per camera source (USB DSHOW+MJPG, RTSP TCP sub-stream,
looping video file, or SimulatedCamera failover). Retains only the newest frame
to avoid buffer lag and implements exponential-backoff reconnect + frozen detection.
"""

import logging
import os
import threading
import time
import zlib
from collections import deque

import cv2

from utils.simulated_camera import SimulatedCamera

log = logging.getLogger("visionguard.reader")


class CameraReader:
    """Continuously reads frames for one camera config and exposes the latest frame."""

    def __init__(self, cam_cfg, db_writer=None, frozen_threshold_sec=15.0):
        self.cfg = dict(cam_cfg)
        self.camera_id = self.cfg["id"]
        self.camera_name = self.cfg["name"]
        self.source = self.cfg["source"]
        self.masked_source = self.cfg.get("masked_source", str(self.source))
        self.width = int(self.cfg.get("capture_width", 1040))
        self.height = int(self.cfg.get("capture_height", 560))
        self.loop_video = bool(self.cfg.get("loop", False))
        self.enable_sim_fallback = bool(self.cfg.get("enable_simulated_fallback", True))
        self.reprobe_interval_sec = max(0.01, float(self.cfg.get("reprobe_interval_sec", 30.0)))
        self.simulated_reminder_sec = max(0.01, float(self.cfg.get("simulated_reminder_sec", 300.0)))
        self.db_writer = db_writer
        self.frozen_threshold_sec = float(frozen_threshold_sec)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None
        self._cap = None

        self._latest_frame = None
        self._frame_seq = 0
        self._last_frame_ts = 0.0
        self._fps_times = deque(maxlen=30)

        self.status = "STARTING"  # STARTING | ONLINE | RECONNECTING | SIMULATED | OFFLINE
        self.using_simulated = False
        self.reconnect_count = 0
        self.last_error = ""
        self._offline_alerted = False
        self._frozen_alerted = False
        self._last_crc = None
        self._same_crc_since = 0.0
        self._backoff_sec = 1.0
        self.simulated_since = None
        self.last_reprobe_at = None
        self._last_reprobe_attempt_ts = 0.0
        self._last_reminder_at = None
        self._pending_recovered_frame = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"CameraReader-{self.camera_id}", daemon=True
        )
        self._thread.start()

    def stop(self, timeout=3.0):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        self._release_cap()
        self.status = "OFFLINE"

    def _release_cap(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                log.debug("Error releasing capture on camera '%s'", self.camera_id, exc_info=True)
            self._cap = None

    def _emit_alert(self, alert_type, severity, message, details=""):
        if self.db_writer is None:
            return
        self.db_writer.enqueue(
            "record_security_alert",
            alert_type=alert_type,
            severity=severity,
            message=message,
            details=details,
            camera_id=self.camera_id,
            camera_name=self.camera_name,
        )

    def _create_real_capture(self):
        """Open and configure a temporary cv2.VideoCapture for the configured real source."""
        src = self.source
        if isinstance(src, int):
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(src)
            if cap is not None and cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                except Exception:
                    log.debug("Failed to set MJPG FOURCC on camera '%s'", self.camera_id, exc_info=True)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap, ""
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    log.debug("Failed releasing unopened capture on '%s'", self.camera_id, exc_info=True)
            return None, f"Unable to open '{self.masked_source}'"

        src_str = str(src)
        if src_str.lower().startswith(("rtsp://", "rtsps://")):
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(src_str)
        if cap is not None and cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                log.debug("Failed to set BUFFERSIZE on camera '%s'", self.camera_id, exc_info=True)
            return cap, ""
        if cap is not None:
            try:
                cap.release()
            except Exception:
                log.debug("Failed releasing unopened capture on '%s'", self.camera_id, exc_info=True)
        return None, f"Unable to open '{self.masked_source}'"

    def _open_source(self):
        self._release_cap()

        try:
            cap, err_msg = self._create_real_capture()
            if cap is not None:
                self._cap = cap
                self.using_simulated = False
                self.status = "ONLINE"
                self.last_error = ""
                self._offline_alerted = False
                self.simulated_since = None
                self._last_reminder_at = None
                self._backoff_sec = 1.0
                return True
        except Exception as exc:
            err_msg = str(exc)
            self.last_error = err_msg
            log.warning("Error opening camera '%s': %s", self.camera_id, exc, exc_info=True)

        if self.enable_sim_fallback:
            now = time.time()
            self._cap = SimulatedCamera(
                width=self.width,
                height=self.height,
                label=f"{self.camera_name} [SIMULATED]",
            )
            self.using_simulated = True
            self.status = "SIMULATED"
            self.last_error = f"Source '{self.masked_source}' unavailable; using simulated failover"
            if self.simulated_since is None:
                self.simulated_since = now
            self._last_reminder_at = now
            self._last_reprobe_attempt_ts = now
            if not self._offline_alerted:
                self._offline_alerted = True
                self._emit_alert(
                    "CAMERA_OFFLINE",
                    "HIGH",
                    f"Camera '{self.camera_name}' offline — switched to simulated failover",
                    details=f"Source: {self.masked_source}",
                )
            return True

        self.status = "RECONNECTING"
        self.last_error = err_msg or f"Unable to open '{self.masked_source}'"
        if not self._offline_alerted:
            self._offline_alerted = True
            self._emit_alert(
                "CAMERA_OFFLINE",
                "HIGH",
                f"Camera '{self.camera_name}' offline",
                details=f"Source: {self.masked_source}",
            )
        return False

    def _reprobe_real_source(self, now=None):
        """Probe the real source while in simulated failover; swap back if open + read succeeds."""
        now = time.time() if now is None else float(now)
        with self._lock:
            self.last_reprobe_at = now
            self._last_reprobe_attempt_ts = now

        cap = None
        try:
            cap, _ = self._create_real_capture()
            if cap is None or not cap.isOpened():
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        log.debug("Failed releasing failed reprobe capture on '%s'", self.camera_id, exc_info=True)
                return False

            ok, frame = cap.read()
            if not ok or frame is None:
                try:
                    cap.release()
                except Exception:
                    log.debug("Failed releasing unreadable reprobe capture on '%s'", self.camera_id, exc_info=True)
                return False
        except Exception:
            log.debug("Reprobe failed on camera '%s'", self.camera_id, exc_info=True)
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    log.debug("Failed releasing errored reprobe capture on '%s'", self.camera_id, exc_info=True)
            return False

        # Real source recovered; release SimulatedCamera and swap back to real capture.
        self._release_cap()
        with self._lock:
            self._cap = cap
            self.using_simulated = False
            self.status = "ONLINE"
            self.last_error = ""
            self._offline_alerted = False
            self.simulated_since = None
            self._last_reminder_at = None
            self._backoff_sec = 1.0
            self._last_crc = None
            self._same_crc_since = 0.0
            self._frozen_alerted = False
            self._pending_recovered_frame = frame

        log.info("Camera '%s' recovered from simulated failover back to real source", self.camera_name)
        self._emit_alert(
            "CAMERA_RECOVERED",
            "INFO",
            f"Camera '{self.camera_name}' recovered — switched back to live hardware source",
            details=f"Source: {self.masked_source}",
        )
        return True

    def _check_simulated_maintenance(self, now=None):
        """Emit recurring reminders and periodically reprobe the real source while simulated."""
        if not self.using_simulated or self.status != "SIMULATED":
            return False
        now = time.time() if now is None else float(now)
        if self.simulated_since is None:
            self.simulated_since = now
        if self._last_reminder_at is None:
            self._last_reminder_at = self.simulated_since

        if (now - self._last_reminder_at) >= self.simulated_reminder_sec:
            self._last_reminder_at = now
            elapsed_sec = max(0.0, now - self.simulated_since)
            self._emit_alert(
                "CAMERA_OFFLINE_REMINDER",
                "HIGH",
                f"Camera '{self.camera_name}' remains offline on simulated failover ({elapsed_sec:.0f}s)",
                details=f"Source: {self.masked_source}; simulated_since={self.simulated_since:.0f}",
            )

        if (now - self._last_reprobe_attempt_ts) >= self.reprobe_interval_sec:
            return self._reprobe_real_source(now=now)
        return False

    def _check_frozen(self, frame, now):
        if self.using_simulated or isinstance(self.source, str) and os.path.isfile(self.source):
            return
        small = cv2.resize(frame, (64, 36))
        crc = zlib.crc32(small.tobytes())
        if self._last_crc == crc:
            if (now - self._same_crc_since) >= self.frozen_threshold_sec and not self._frozen_alerted:
                self._frozen_alerted = True
                self._emit_alert(
                    "CAMERA_FROZEN",
                    "MEDIUM",
                    f"Camera '{self.camera_name}' video frame appears frozen",
                    details=f"Identical frame for >= {self.frozen_threshold_sec:.0f}s",
                )
        else:
            self._last_crc = crc
            self._same_crc_since = now
            self._frozen_alerted = False

    def _run(self):
        self._open_source()
        is_file_source = isinstance(self.source, str) and os.path.isfile(self.source)
        file_interval, file_skip = self._file_pacing() if is_file_source else (0.0, 0)

        while not self._stop_event.is_set():
            loop_started = time.perf_counter()
            if self._cap is None or not self._cap.isOpened():
                self.status = "RECONNECTING"
                self.reconnect_count += 1
                if not self._open_source():
                    self._stop_event.wait(self._backoff_sec)
                    self._backoff_sec = min(30.0, self._backoff_sec * 2.0)
                    continue

            if self.using_simulated and self.status == "SIMULATED":
                self._check_simulated_maintenance(time.time())

            with self._lock:
                pending_frame = self._pending_recovered_frame
                self._pending_recovered_frame = None

            if pending_frame is not None:
                ok, frame = True, pending_frame
            else:
                if file_skip and not self.using_simulated and self._cap is not None:
                    # grab() advances without the colour conversion and copy of a full read().
                    for _ in range(file_skip):
                        self._cap.grab()
                ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if not ok or frame is None:
                if is_file_source and not self.using_simulated:
                    if self.loop_video and self._cap is not None:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self._stop_event.wait(0.02)
                        continue
                    self._release_cap()
                    self.status = "COMPLETED"
                    break

                self.status = "RECONNECTING"
                self.reconnect_count += 1
                self.last_error = "Frame read returned empty"
                self._release_cap()
                self._stop_event.wait(self._backoff_sec)
                self._backoff_sec = min(30.0, self._backoff_sec * 2.0)
                continue

            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height))

            now = time.time()
            self._check_frozen(frame, now)

            with self._lock:
                self._latest_frame = frame
                self._frame_seq += 1
                self._last_frame_ts = now
                self._fps_times.append(now)

            if self.using_simulated:
                self._stop_event.wait(0.03)
            elif is_file_source:
                # Play at the file's own speed, not as fast (or slow) as decoding allows.
                self._stop_event.wait(max(0.005, file_interval - (time.perf_counter() - loop_started)))

    def _file_pacing(self, max_publish_fps=15.0):
        """Return (seconds per published frame, source frames to skip) for real-time file replay."""
        get = getattr(self._cap, "get", None)
        src_fps = float(get(cv2.CAP_PROP_FPS) or 0.0) if get else 0.0
        if not 1.0 <= src_fps <= 240.0:
            src_fps = 30.0
        step = max(1, int(round(src_fps / max_publish_fps)))
        return step / src_fps, step - 1

    def get_latest_frame(self):
        """Return (frame_copy_or_None, seq, timestamp)."""
        with self._lock:
            if self._latest_frame is None:
                return None, self._frame_seq, self._last_frame_ts
            return self._latest_frame.copy(), self._frame_seq, self._last_frame_ts

    def get_capture_fps(self):
        with self._lock:
            if len(self._fps_times) < 2:
                return 0.0
            span = self._fps_times[-1] - self._fps_times[0]
            if span <= 0:
                return 0.0
            return round((len(self._fps_times) - 1) / span, 1)

    def get_status(self):
        with self._lock:
            age = (time.time() - self._last_frame_ts) if self._last_frame_ts > 0 else None
            simulated_since = self.simulated_since
            last_reprobe_at = self.last_reprobe_at
        return {
            "id": self.camera_id,
            "name": self.camera_name,
            "masked_source": self.masked_source,
            "status": self.status,
            "using_simulated": self.using_simulated,
            "online": self.status in ("ONLINE", "SIMULATED"),
            "hardware_online": self.status == "ONLINE",
            "capture_fps": self.get_capture_fps(),
            "last_frame_age_sec": round(age, 2) if age is not None else None,
            "reconnect_count": self.reconnect_count,
            "last_error": self.last_error,
            "simulated_since": simulated_since,
            "last_reprobe_at": last_reprobe_at,
        }
