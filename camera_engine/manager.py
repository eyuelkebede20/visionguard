"""
Multi-Camera Manager
====================
Owns the single-process camera lock (runtime/cameras.lock), DbWriter,
OccupancyCoordinator, and all enabled CameraReader + CameraPipeline instances.
Starts automatically at server boot so tracking runs even with zero browsers open.
"""

import atexit
import logging
import os
import threading
import time

import cv2
import numpy as np
from filelock import FileLock
from filelock import Timeout as FileLockTimeout

from camera_engine.coordinator import OccupancyCoordinator
from camera_engine.pipeline import CameraPipeline
from camera_engine.reader import CameraReader
from database.db_manager import load_settings, validate_camera_configs
from database.db_writer import DbWriter

log = logging.getLogger("visionguard.manager")


class MultiCameraManager:
    """Single-process orchestrator for all enabled local/RTSP camera feeds."""

    def __init__(self, db, settings=None, cloud_dashboard_only=False, project_root=None):
        self.db = db
        self.cloud_dashboard_only = bool(cloud_dashboard_only)
        self.project_root = project_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.settings = settings or load_settings(strict_env=not self.cloud_dashboard_only)

        self.lock_path = os.path.join(self.project_root, "runtime", "cameras.lock")
        self._file_lock = None
        self._lifecycle_lock = threading.Lock()
        self._started = False

        self.db_writer = None
        self.coordinator = None
        self.readers = {}    # cam_id -> CameraReader
        self.pipelines = {}  # cam_id -> CameraPipeline
        self._camera_order = []
        self._index_to_id = {}
        self.active_video_info = None

        if not self.cloud_dashboard_only:
            self.camera_configs = validate_camera_configs(self.settings, strict=False)
        else:
            self.camera_configs = []

        for idx, cfg in enumerate(self.camera_configs):
            self._index_to_id[str(idx)] = cfg["id"]
            if isinstance(cfg["source"], int):
                self._index_to_id[str(cfg["source"])] = cfg["id"]

        atexit.register(self.shutdown)

    def start(self):
        """Acquire exclusive camera lock and start DbWriter, readers, and pipelines."""
        if self.cloud_dashboard_only:
            return False

        with self._lifecycle_lock:
            if self._started:
                return True

            os.makedirs(os.path.dirname(self.lock_path), exist_ok=True)
            lock = FileLock(self.lock_path, timeout=0)
            try:
                lock.acquire()
            except FileLockTimeout as exc:
                raise RuntimeError(
                    f"Another VisionGuard process already owns the cameras ({self.lock_path}). "
                    "Stop the other instance before starting."
                ) from exc
            self._file_lock = lock

            inf_cfg = self.settings.get("inference", {})
            cap_cfg = self.settings.get("capacity", {})
            sec_cfg = self.settings.get("security", {})
            capacity_limit = int(cap_cfg.get("limit", sec_cfg.get("capacity_limit", 50)))
            warning_ratio = float(cap_cfg.get("warning_ratio", sec_cfg.get("capacity_warning_ratio", 0.80)))

            db_path = None if self.db.is_postgres else self.db.db_path
            db_url = self.db.database_url if self.db.is_postgres else None
            self.db_writer = DbWriter(db_path=db_path, database_url=db_url)
            self.db_writer.start()

            self.coordinator = OccupancyCoordinator(
                db=self.db,
                db_writer=self.db_writer,
                capacity_limit=capacity_limit,
                capacity_warning_ratio=warning_ratio,
            )

            self.camera_configs = validate_camera_configs(self.settings, strict=True)
            target_fps = int(inf_cfg.get("target_fps_per_camera", 15))
            device_pref = inf_cfg.get("device", "auto")
            half_pref = bool(inf_cfg.get("half_precision", True))

            self._camera_order = []
            for cfg in self.camera_configs:
                if not cfg.get("enabled", True):
                    continue
                cid = cfg["id"]
                reader = CameraReader(cfg, db_writer=self.db_writer)
                reader.start()
                pipeline = CameraPipeline(
                    cam_cfg=cfg,
                    reader=reader,
                    coordinator=self.coordinator,
                    db_writer=self.db_writer,
                    db_path=db_path,
                    capacity_limit=capacity_limit,
                    target_fps=target_fps,
                    inference_device=device_pref,
                    half_precision=half_pref,
                )
                pipeline.start()
                self.readers[cid] = reader
                self.pipelines[cid] = pipeline
                self._camera_order.append(cid)

            self._started = True
            log.info(
                "MultiCameraManager started %d camera(s): %s",
                len(self._camera_order),
                ", ".join(self._camera_order),
            )
            return True

    def shutdown(self):
        """Gracefully stop pipelines, readers, flush DB queue, and release camera lock."""
        with self._lifecycle_lock:
            for p in self.pipelines.values():
                try:
                    p.stop()
                except Exception:
                    pass
            for r in self.readers.values():
                try:
                    r.stop()
                except Exception:
                    pass
            self.pipelines.clear()
            self.readers.clear()
            self.active_video_info = None

            if self.db_writer is not None:
                try:
                    self.db_writer.flush(timeout=5.0)
                    self.db_writer.stop(timeout=5.0)
                except Exception:
                    pass
                self.db_writer = None

            if self._file_lock is not None:
                try:
                    self._file_lock.release()
                except Exception:
                    pass
                self._file_lock = None
            self._started = False

    def activate_video_source(self, video_path, name=None, loop=True, auto_delete_on_stop=False):
        """Start or replace the dynamic looping 'cam_video' replay reader & AI pipeline."""
        if self.cloud_dashboard_only:
            raise RuntimeError("Video replay is disabled in CLOUD_DASHBOARD_ONLY mode.")

        abs_path = os.path.abspath(video_path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"Video file not found: {abs_path}")

        if not self._started:
            self.start()

        cam_id = "cam_video"
        display_name = (name or f"Video Replay: {os.path.basename(abs_path)}").strip()
        cam_cfg_base = self.settings.get("camera", {})
        track_cfg = self.settings.get("tracking", {})
        inf_cfg = self.settings.get("inference", {})
        cap_cfg = self.settings.get("capacity", {})
        sec_cfg = self.settings.get("security", {})

        cfg = {
            "id": cam_id,
            "name": display_name,
            "source": abs_path,
            "masked_source": os.path.basename(abs_path),
            "role": "entry_exit",
            "direction_mode": "bidirectional",
            "enabled": True,
            "capture_width": int(cam_cfg_base.get("frame_width", 1040)),
            "capture_height": int(cam_cfg_base.get("frame_height", 560)),
            "entry_line_ratio": float(track_cfg.get("entry_line_ratio", 0.42)),
            "exit_line_ratio": float(track_cfg.get("exit_line_ratio", 0.58)),
            "hysteresis_ratio": float(track_cfg.get("hysteresis_ratio", 0.03)),
            "min_displacement_ratio": float(track_cfg.get("min_displacement_ratio", 0.04)),
            "loop": bool(loop),
            "enable_simulated_fallback": False,
            "flow_counting_enabled": bool(self.settings.get("tracking", {}).get("flow_counting_enabled", False)),
        }

        capacity_limit = int(cap_cfg.get("limit", sec_cfg.get("capacity_limit", 50)))
        target_fps = int(inf_cfg.get("target_fps_per_camera", 15))
        device_pref = inf_cfg.get("device", "auto")
        half_pref = bool(inf_cfg.get("half_precision", True))
        db_path = None if self.db.is_postgres else self.db.db_path

        with self._lifecycle_lock:
            old_pipe = self.pipelines.pop(cam_id, None)
            if old_pipe is not None:
                try:
                    old_pipe.stop()
                except Exception:
                    pass
            old_reader = self.readers.pop(cam_id, None)
            if old_reader is not None:
                try:
                    old_reader.stop()
                except Exception:
                    pass

            reader = CameraReader(cfg, db_writer=self.db_writer)
            reader.start()
            pipeline = CameraPipeline(
                cam_cfg=cfg,
                reader=reader,
                coordinator=self.coordinator,
                db_writer=self.db_writer,
                db_path=db_path,
                capacity_limit=capacity_limit,
                target_fps=target_fps,
                inference_device=device_pref,
                half_precision=half_pref,
            )
            pipeline.start()
            self.readers[cam_id] = reader
            self.pipelines[cam_id] = pipeline
            if cam_id not in self._camera_order:
                self._camera_order.append(cam_id)
            self._index_to_id[cam_id] = cam_id

            info = {
                "id": cam_id,
                "name": display_name,
                "filename": os.path.basename(abs_path),
                "path": abs_path,
                "loop": bool(loop),
                "auto_delete_on_stop": bool(auto_delete_on_stop),
            }
            self.active_video_info = info
            log.info("Activated video replay source %s -> %s", cam_id, abs_path)
            return dict(info)

    def stop_video_source(self):
        """Stop and remove the dynamic 'cam_video' replay source if active, deleting temp upload if flagged."""
        cam_id = "cam_video"
        delete_path = None
        with self._lifecycle_lock:
            removed = False
            if self.active_video_info and self.active_video_info.get("auto_delete_on_stop"):
                delete_path = self.active_video_info.get("path")
            old_pipe = self.pipelines.pop(cam_id, None)
            if old_pipe is not None:
                removed = True
                try:
                    old_pipe.stop()
                except Exception:
                    pass
            old_reader = self.readers.pop(cam_id, None)
            if old_reader is not None:
                removed = True
                try:
                    old_reader.stop()
                except Exception:
                    pass
            if cam_id in self._camera_order:
                self._camera_order.remove(cam_id)
            self._index_to_id.pop(cam_id, None)
            self.active_video_info = None
        if delete_path and os.path.isfile(delete_path):
            try:
                os.remove(delete_path)
            except OSError:
                pass
        return removed

    def _resolve_camera_id(self, camera_ref=None):
        if camera_ref is None or camera_ref == "":
            return self._camera_order[0] if self._camera_order else "cam_0"
        ref_str = str(camera_ref).strip()
        if ref_str in self.pipelines:
            return ref_str
        if ref_str in self._index_to_id and self._index_to_id[ref_str] in self.pipelines:
            return self._index_to_id[ref_str]
        return self._camera_order[0] if self._camera_order else ref_str

    def get_camera_list(self):
        if self.cloud_dashboard_only:
            return [
                {"id": "cam_0", "index": "cam_0", "name": "Cam #0 - Main Entrance (Edge Sync)", "online": False, "simulated": False}
            ]

        if self._started and self.pipelines:
            items = []
            for cid in self._camera_order:
                st = self.pipelines[cid].get_status()
                st["index"] = cid
                st["simulated"] = st.get("using_simulated", False)
                items.append(st)
            return items

        return [
            {
                "id": cfg["id"],
                "index": cfg["id"],
                "name": cfg["name"],
                "masked_source": cfg["masked_source"],
                "role": cfg["role"],
                "direction_mode": cfg["direction_mode"],
                "online": False,
                "hardware_online": False,
                "simulated": False,
                "status": "STANDBY",
            }
            for cfg in self.camera_configs
            if cfg.get("enabled", True)
        ]

    def is_camera_online(self):
        if self.cloud_dashboard_only:
            return False
        if self.readers:
            return any(r.status in ("ONLINE", "SIMULATED") for r in self.readers.values())
        return False

    def get_latest_jpeg(self, camera_index=None):
        if self.cloud_dashboard_only or not self.pipelines:
            return None
        cid = self._resolve_camera_id(camera_index)
        pipeline = self.pipelines.get(cid)
        return pipeline.frame_store.get_jpeg() if pipeline else None

    def get_latest_raw_frame(self, camera_index=None):
        if self.cloud_dashboard_only:
            return None
        if not self._started:
            self.start()
        if not self.pipelines:
            return None
        cid = self._resolve_camera_id(camera_index)
        pipeline = self.pipelines.get(cid)
        if not pipeline:
            return None
        for _ in range(15):
            frame = pipeline.frame_store.get_raw_frame()
            if frame is not None:
                return frame
            time.sleep(0.05)
        return None

    def reload_face_model(self):
        for pipeline in self.pipelines.values():
            try:
                pipeline.reload_face_model()
            except Exception:
                pass

    def set_flow_counting_enabled(self, enabled):
        flag = bool(enabled)
        self.settings.setdefault("tracking", {})["flow_counting_enabled"] = flag
        for cfg in self.camera_configs:
            cfg["flow_counting_enabled"] = flag
        for pipeline in self.pipelines.values():
            try:
                pipeline.set_flow_counting_enabled(flag)
            except Exception:
                pass

    def reset_counts(self):
        if self.coordinator is not None:
            self.coordinator.reset_counts()
            for pipeline in self.pipelines.values():
                pipeline.tracker.tracks.clear()
                pipeline.tracker.recent_events.clear()
                pipeline.tracker._sync_from_coordinator()
            return True
        self.db.reset_today_counts()
        return True

    def get_latest_detection(self):
        latest = None
        for pipeline in self.pipelines.values():
            det = pipeline.tracker.get_latest_recognized_employee()
            if det:
                det["camera_id"] = pipeline.camera_id
                det["camera_name"] = pipeline.camera_name
                latest = det
        return latest

    def _get_tracker(self):
        """Return primary pipeline tracker (for /api/recognition/analyze-frame compatibility)."""
        if self.pipelines:
            first_cid = self._camera_order[0]
            return self.pipelines[first_cid].tracker
        return None

    @staticmethod
    def _render_cloud_standby_frame():
        frame = np.full((360, 640, 3), 24, dtype=np.uint8)
        cv2.rectangle(frame, (18, 18), (622, 342), (59, 130, 246), 2)
        cv2.putText(frame, "VISIONGUARD AI - CLOUD DASHBOARD MODE", (42, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
        cv2.putText(frame, "YOLOv8 + Camera Inference: Local Edge Host", (42, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (16, 185, 129), 2)
        return frame

    def generate_mjpeg(self, camera_index=None):
        if self.cloud_dashboard_only:
            while True:
                frame = self._render_cloud_standby_frame()
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                time.sleep(1.0)

        if not self._started:
            self.start()

        cid = self._resolve_camera_id(camera_index)
        while True:
            jpeg_bytes = self.get_latest_jpeg(cid)
            if jpeg_bytes:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
            time.sleep(0.05)
