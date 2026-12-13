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
                pass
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

    def _open_source(self):
        self._release_cap()
        src = self.source

        try:
            if isinstance(src, int):
                if os.name == "nt":
                    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
                else:
                    cap = cv2.VideoCapture(src)
                if cap is not None and cap.isOpened():
                    try:
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    except Exception:
                        pass
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self._cap = cap
                    self.using_simulated = False
                    self.status = "ONLINE"
                    self.last_error = ""
                    self._offline_alerted = False
                    self._backoff_sec = 1.0
                    return True
                if cap is not None:
                    cap.release()
            else:
                src_str = str(src)
                if src_str.lower().startswith(("rtsp://", "rtsps://")):
                    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
                cap = cv2.VideoCapture(src_str)
                if cap is not None and cap.isOpened():
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    self._cap = cap
                    self.using_simulated = False
                    self.status = "ONLINE"
                    self.last_error = ""
                    self._offline_alerted = False
                    self._backoff_sec = 1.0
                    return True
                if cap is not None:
                    cap.release()
        except Exception as exc:
            self.last_error = str(exc)

        if self.enable_sim_fallback:
            self._cap = SimulatedCamera(
                width=self.width,
                height=self.height,
                label=f"{self.camera_name} [SIMULATED]",
            )
            self.using_simulated = True
            self.status = "SIMULATED"
            self.last_error = f"Source '{self.masked_source}' unavailable; using simulated failover"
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
        self.last_error = f"Unable to open '{self.masked_source}'"
        if not self._offline_alerted:
            self._offline_alerted = True
            self._emit_alert(
                "CAMERA_OFFLINE",
                "HIGH",
                f"Camera '{self.camera_name}' offline",
                details=f"Source: {self.masked_source}",
            )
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

        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                self.status = "RECONNECTING"
                self.reconnect_count += 1
                if not self._open_source():
                    self._stop_event.wait(self._backoff_sec)
                    self._backoff_sec = min(30.0, self._backoff_sec * 2.0)
                    continue

            ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if not ok or frame is None:
                if is_file_source and not self.using_simulated:
                    if self.loop_video and self._cap is not None:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        time.sleep(0.02)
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

            if self.using_simulated or is_file_source:
                time.sleep(0.03)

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
        }
