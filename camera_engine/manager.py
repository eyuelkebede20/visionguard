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
from inference.device import get_gpu_status
from inference.engine import InferenceEngine
from inference.face_recognizer import StagedFaceRecognizer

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
        self.shared_engine = None
        self._shared_cpu_engine = None
        self.shared_face_recognizer = None
        self.vram_budget_warning = None
        self._gpu_camera_limit = None
        self.readers = {}    # cam_id -> CameraReader
        self.pipelines = {}  # cam_id -> CameraPipeline
        self._camera_order = []
        self._index_to_id = {}
        self._paused_camera_ids = set()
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

    def _resolve_runtime_params(self):
        """Extract shared inference, capacity, and database runtime parameters from settings."""
        inf_cfg = self.settings.get("inference", {})
        cap_cfg = self.settings.get("capacity", {})
        sec_cfg = self.settings.get("security", {})
        return {
            "inf_cfg": inf_cfg,
            "capacity_limit": int(cap_cfg.get("limit", sec_cfg.get("capacity_limit", 50))),
            "warning_ratio": float(cap_cfg.get("warning_ratio", sec_cfg.get("capacity_warning_ratio", 0.80))),
            "target_fps": int(inf_cfg.get("target_fps_per_camera", 15)),
            "device_pref": inf_cfg.get("device", "auto"),
            "half_pref": bool(inf_cfg.get("half_precision", True)),
            "enforce_vram_cap": bool(inf_cfg.get("enforce_vram_cap", False)),
            "max_gpu_cameras": inf_cfg.get("max_gpu_cameras"),
            "db_path": None if self.db.is_postgres else self.db.db_path,
            "db_url": self.db.database_url if self.db.is_postgres else None,
        }

    def _build_engine(self, inf_cfg, device_override=None, half_override=None):
        """Construct an InferenceEngine using shared settings with optional device override."""
        yolo_cfg = self.settings.get("yolo", {})
        occ_cfg = self.settings.get("occupancy", {})
        candidate = os.path.join(self.project_root, "yolov8n.pt")
        yolo_path = candidate if os.path.exists(candidate) else "yolov8n.pt"
        return InferenceEngine(
            model_path=yolo_path,
            device=inf_cfg.get("device", "auto") if device_override is None else device_override,
            half=bool(inf_cfg.get("half_precision", True)) if half_override is None else bool(half_override),
            imgsz=int(inf_cfg.get("imgsz", yolo_cfg.get("imgsz", occ_cfg.get("yolo_imgsz", 480)))),
            conf=float(inf_cfg.get("conf", yolo_cfg.get("conf", occ_cfg.get("yolo_conf", 0.35)))),
            iou=float(inf_cfg.get("iou", yolo_cfg.get("iou", occ_cfg.get("yolo_iou", 0.50)))),
            backend=inf_cfg.get("backend", "pytorch"),
            frame_size=(
                int(self.settings.get("camera", {}).get("frame_width", 1040)),
                int(self.settings.get("camera", {}).get("frame_height", 560)),
            ),
        )

    def _get_shared_cpu_engine(self, inf_cfg):
        """Return a shared CPU InferenceEngine for cameras stepped down by VRAM admission control."""
        if self._shared_cpu_engine is None:
            self._shared_cpu_engine = self._build_engine(inf_cfg, device_override="cpu", half_override=False)
        return self._shared_cpu_engine

    def _resolve_camera_compute(self, camera_idx, params):
        """Determine (device, half_precision, shared_engine) for a camera under VRAM admission limits."""
        if self._gpu_camera_limit is not None and camera_idx >= self._gpu_camera_limit:
            if self.shared_engine is not None and getattr(self.shared_engine, "device", "cpu") == "cpu":
                return "cpu", False, self.shared_engine
            return "cpu", False, self._get_shared_cpu_engine(params["inf_cfg"])
        return params["device_pref"], params["half_pref"], self.shared_engine

    def _check_vram_budget(self, enabled_camera_count, device_pref="auto", inf_cfg=None):
        """Check GPU VRAM budget and enforce max_gpu_cameras admission control when configured."""
        self.vram_budget_warning = None
        self._gpu_camera_limit = None
        inf_cfg = inf_cfg if inf_cfg is not None else self.settings.get("inference", {})
        enforce_vram_cap = bool(inf_cfg.get("enforce_vram_cap", False))
        raw_max_gpu = inf_cfg.get("max_gpu_cameras")
        cap_enabled = enforce_vram_cap or (raw_max_gpu is not None and inf_cfg.get("enforce_vram_cap") is not False)
        parsed_max_gpu = max(0, int(raw_max_gpu)) if raw_max_gpu is not None else None

        if str(device_pref or "auto").strip().lower() == "cpu":
            return None
        if enabled_camera_count <= 1 and not (cap_enabled and parsed_max_gpu == 0):
            return None

        try:
            gpu_status = get_gpu_status(self.project_root)
        except Exception:
            log.debug("GPU status probe failed during VRAM budget check", exc_info=True)
            return None

        if not gpu_status.get("cuda_available"):
            return None

        vram_total = gpu_status.get("vram_total_mb")
        is_low_vram = vram_total is not None and float(vram_total) <= 4096.0
        if is_low_vram:
            if cap_enabled:
                gpu_cap = parsed_max_gpu if parsed_max_gpu is not None else 2
                self._gpu_camera_limit = gpu_cap
                if enabled_camera_count > gpu_cap:
                    excess = enabled_camera_count - gpu_cap
                    msg = (
                        f"Low-VRAM GPU detected ({gpu_status.get('device_name', 'CUDA GPU')}: "
                        f"{float(vram_total):.0f} MB <= 4096 MB) with {enabled_camera_count} enabled cameras; "
                        f"enforcing max_gpu_cameras={gpu_cap}, stepping {excess} excess camera(s) down to CPU."
                    )
                else:
                    msg = (
                        f"Low-VRAM GPU detected ({gpu_status.get('device_name', 'CUDA GPU')}: "
                        f"{float(vram_total):.0f} MB <= 4096 MB) with {enabled_camera_count} enabled cameras; "
                        f"sharing a single YOLO/Face model instance (max_gpu_cameras={gpu_cap})."
                    )
            else:
                msg = (
                    f"Low-VRAM GPU detected ({gpu_status.get('device_name', 'CUDA GPU')}: "
                    f"{float(vram_total):.0f} MB <= 4096 MB) with {enabled_camera_count} enabled cameras; "
                    "sharing a single YOLO/Face model instance to stay within VRAM budget."
                )
            self.vram_budget_warning = msg
            log.warning(msg)
            return msg

        if cap_enabled and parsed_max_gpu is not None and enabled_camera_count > parsed_max_gpu:
            self._gpu_camera_limit = parsed_max_gpu
            excess = enabled_camera_count - parsed_max_gpu
            msg = (
                f"Enforcing max_gpu_cameras={parsed_max_gpu} with {enabled_camera_count} enabled cameras; "
                f"stepping {excess} excess camera(s) down to CPU."
            )
            self.vram_budget_warning = msg
            log.warning(msg)
            return msg

        return None

    def _ensure_shared_models(self, inf_cfg=None):
        """Construct the shared InferenceEngine and StagedFaceRecognizer once."""
        inf_cfg = inf_cfg or self.settings.get("inference", {})
        if self.shared_engine is None:
            self.shared_engine = self._build_engine(inf_cfg)
            cam_cfg = self.settings.get("camera", {})
            try:
                self.shared_engine.warmup(cam_cfg.get("frame_width", 1040), cam_cfg.get("frame_height", 560))
            except Exception:
                log.warning("Inference warmup failed; first frames will be slow", exc_info=True)
        if self.shared_face_recognizer is None:
            try:
                self.shared_face_recognizer = StagedFaceRecognizer(self.db, settings=self.settings)
                self.shared_face_recognizer.extract_embedding(np.zeros((160, 160, 3), dtype=np.uint8))
            except Exception as exc:
                log.warning("Shared StagedFaceRecognizer initialization warning: %s", exc, exc_info=True)
                self.shared_face_recognizer = None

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

            params = self._resolve_runtime_params()
            inf_cfg = params["inf_cfg"]
            capacity_limit = params["capacity_limit"]
            warning_ratio = params["warning_ratio"]
            target_fps = params["target_fps"]
            device_pref = params["device_pref"]
            db_path = params["db_path"]
            db_url = params["db_url"]

            self.db_writer = DbWriter(db_path=db_path, database_url=db_url)
            self.db_writer.start()

            self.coordinator = OccupancyCoordinator(
                db=self.db,
                db_writer=self.db_writer,
                capacity_limit=capacity_limit,
                capacity_warning_ratio=warning_ratio,
            )

            self.camera_configs = validate_camera_configs(self.settings, strict=True)
            enabled_cfgs = [cfg for cfg in self.camera_configs if cfg.get("enabled", True)]
            self._check_vram_budget(len(enabled_cfgs), device_pref=device_pref, inf_cfg=inf_cfg)
            if self._gpu_camera_limit == 0 and str(device_pref or "auto").strip().lower() != "cpu":
                self._ensure_shared_models({**inf_cfg, "device": "cpu", "half_precision": False})
            else:
                self._ensure_shared_models(inf_cfg)

            self._camera_order = []
            for idx, cfg in enumerate(enabled_cfgs):
                cid = cfg["id"]
                cam_device, cam_half, cam_engine = self._resolve_camera_compute(idx, params)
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
                    inference_device=cam_device,
                    half_precision=cam_half,
                    shared_engine=cam_engine,
                    shared_face_recognizer=self.shared_face_recognizer,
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
            for cid, p in self.pipelines.items():
                try:
                    p.stop()
                except Exception:
                    log.warning("Error stopping pipeline '%s'", cid, exc_info=True)
            for cid, r in self.readers.items():
                try:
                    r.stop()
                except Exception:
                    log.warning("Error stopping reader '%s'", cid, exc_info=True)
            self.pipelines.clear()
            self.readers.clear()
            self._camera_order.clear()
            self._paused_camera_ids.clear()
            self.active_video_info = None
            self.shared_engine = None
            self._shared_cpu_engine = None
            self.shared_face_recognizer = None
            self.vram_budget_warning = None
            self._gpu_camera_limit = None

            if self.db_writer is not None:
                try:
                    self.db_writer.flush(timeout=5.0)
                    self.db_writer.stop(timeout=5.0)
                except Exception:
                    log.warning("Error shutting down DbWriter", exc_info=True)
                self.db_writer = None

            if self._file_lock is not None:
                try:
                    self._file_lock.release()
                except Exception:
                    log.warning("Error releasing camera file lock", exc_info=True)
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
        params = self._resolve_runtime_params()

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
            "flow_counting_enabled": bool(track_cfg.get("flow_counting_enabled", False)),
        }

        capacity_limit = params["capacity_limit"]
        target_fps = params["target_fps"]
        db_path = params["db_path"]

        with self._lifecycle_lock:
            self._ensure_shared_models(params["inf_cfg"])
            old_pipe = self.pipelines.pop(cam_id, None)
            if old_pipe is not None:
                try:
                    old_pipe.stop()
                except Exception:
                    log.warning("Error stopping previous video pipeline '%s'", cam_id, exc_info=True)
            old_reader = self.readers.pop(cam_id, None)
            if old_reader is not None:
                try:
                    old_reader.stop()
                except Exception:
                    log.warning("Error stopping previous video reader '%s'", cam_id, exc_info=True)

            active_gpu_cams = sum(
                1 for p in self.pipelines.values() if getattr(p.tracker.engine, "device", "cpu") != "cpu"
            )
            cam_device, cam_half, cam_engine = self._resolve_camera_compute(active_gpu_cams, params)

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
                inference_device=cam_device,
                half_precision=cam_half,
                shared_engine=cam_engine,
                shared_face_recognizer=self.shared_face_recognizer,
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
                    log.warning("Error stopping video pipeline '%s'", cam_id, exc_info=True)
            old_reader = self.readers.pop(cam_id, None)
            if old_reader is not None:
                removed = True
                try:
                    old_reader.stop()
                except Exception:
                    log.warning("Error stopping video reader '%s'", cam_id, exc_info=True)
            if cam_id in self._camera_order:
                self._camera_order.remove(cam_id)
            self._index_to_id.pop(cam_id, None)
            self.active_video_info = None
        if delete_path and os.path.isfile(delete_path):
            try:
                os.remove(delete_path)
            except OSError:
                log.warning("Failed deleting temp video file %s", delete_path, exc_info=True)
        return removed

    def pause_live_cameras(self, camera_ids=None):
        """
        Stop active live webcam/RTSP reader & pipeline threads while keeping shared models ready.
        Returns the list of camera IDs paused by this call.
        """
        if self.cloud_dashboard_only:
            return []

        target_set = {str(cid) for cid in camera_ids} if camera_ids is not None else None
        paused_now = []
        with self._lifecycle_lock:
            live_ids = [
                cid for cid in list(self._camera_order)
                if cid != "cam_video" and (target_set is None or cid in target_set)
            ]
            for cid in live_ids:
                pipe = self.pipelines.pop(cid, None)
                if pipe is not None:
                    try:
                        pipe.stop()
                    except Exception:
                        log.warning("Error pausing pipeline '%s'", cid, exc_info=True)
                reader = self.readers.pop(cid, None)
                if reader is not None:
                    try:
                        reader.stop()
                    except Exception:
                        log.warning("Error pausing reader '%s'", cid, exc_info=True)
                if pipe is not None or reader is not None:
                    paused_now.append(cid)
                    self._paused_camera_ids.add(cid)
        if paused_now:
            log.info("Paused live camera pipeline(s): %s", ", ".join(paused_now))
        return paused_now

    def resume_live_cameras(self, camera_ids=None):
        """Restart previously paused live camera readers & pipelines reusing shared models."""
        if self.cloud_dashboard_only:
            return []

        if not self._started:
            self.start()

        target_set = {str(cid) for cid in camera_ids} if camera_ids is not None else None
        resumed_now = []
        params = self._resolve_runtime_params()
        with self._lifecycle_lock:
            self._ensure_shared_models(params["inf_cfg"])
            for idx, cfg in enumerate(self.camera_configs):
                cid = cfg["id"]
                if not cfg.get("enabled", True):
                    continue
                if cid in self.pipelines:
                    self._paused_camera_ids.discard(cid)
                    continue
                if target_set is not None and cid not in target_set:
                    continue
                if target_set is None and self._paused_camera_ids and cid not in self._paused_camera_ids:
                    continue

                runtime_cfg = dict(cfg)
                runtime_cfg["flow_counting_enabled"] = bool(
                    self.settings.get("tracking", {}).get("flow_counting_enabled", False)
                )
                active_gpu_cams = sum(
                    1 for p in self.pipelines.values() if getattr(p.tracker.engine, "device", "cpu") != "cpu"
                )
                cam_device, cam_half, cam_engine = self._resolve_camera_compute(active_gpu_cams or idx, params)
                reader = CameraReader(runtime_cfg, db_writer=self.db_writer)
                reader.start()
                pipeline = CameraPipeline(
                    cam_cfg=runtime_cfg,
                    reader=reader,
                    coordinator=self.coordinator,
                    db_writer=self.db_writer,
                    db_path=params["db_path"],
                    capacity_limit=params["capacity_limit"],
                    target_fps=params["target_fps"],
                    inference_device=cam_device,
                    half_precision=cam_half,
                    shared_engine=cam_engine,
                    shared_face_recognizer=self.shared_face_recognizer,
                )
                pipeline.start()
                self.readers[cid] = reader
                self.pipelines[cid] = pipeline
                if cid not in self._camera_order:
                    self._camera_order.append(cid)
                self._paused_camera_ids.discard(cid)
                resumed_now.append(cid)
        if resumed_now:
            log.info("Resumed live camera pipeline(s): %s", ", ".join(resumed_now))
        return resumed_now

    def is_live_feeds_paused(self):
        return bool(self._paused_camera_ids)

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

        if self._started and (self.pipelines or self._paused_camera_ids):
            items = []
            seen = set()
            for cid in self._camera_order:
                if cid in self.pipelines:
                    st = self.pipelines[cid].get_status()
                    st["index"] = cid
                    st["simulated"] = st.get("using_simulated", False)
                    st["paused"] = False
                    items.append(st)
                    seen.add(cid)
            for cfg in self.camera_configs:
                cid = cfg["id"]
                if not cfg.get("enabled", True) or cid in seen:
                    continue
                is_paused = cid in self._paused_camera_ids
                items.append({
                    "id": cid,
                    "index": cid,
                    "name": cfg["name"],
                    "masked_source": cfg["masked_source"],
                    "role": cfg["role"],
                    "direction_mode": cfg["direction_mode"],
                    "online": False,
                    "hardware_online": False,
                    "simulated": False,
                    "paused": is_paused,
                    "status": "PAUSED" if is_paused else "STANDBY",
                })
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
        if self.shared_face_recognizer is not None:
            try:
                self.shared_face_recognizer.refresh_gallery()
                for pipeline in self.pipelines.values():
                    if pipeline.tracker.staged_recognizer is self.shared_face_recognizer:
                        pipeline.tracker._sync_face_recognizer_attrs()
                        if hasattr(pipeline.tracker, "reset_unknown_tracks"):
                            pipeline.tracker.reset_unknown_tracks()
                    else:
                        pipeline.reload_face_model()
                return
            except Exception:
                log.warning("Shared face recognizer refresh failed; reloading per pipeline", exc_info=True)

        for cid, pipeline in self.pipelines.items():
            try:
                pipeline.reload_face_model()
            except Exception:
                log.warning("Error reloading face model on pipeline '%s'", cid, exc_info=True)

    def set_flow_counting_enabled(self, enabled):
        flag = bool(enabled)
        self.settings.setdefault("tracking", {})["flow_counting_enabled"] = flag
        for cfg in self.camera_configs:
            cfg["flow_counting_enabled"] = flag
        for cid, pipeline in self.pipelines.items():
            try:
                pipeline.set_flow_counting_enabled(flag)
            except Exception:
                log.warning("Error setting flow counting on pipeline '%s'", cid, exc_info=True)

    def set_detection_targeting(
        self,
        target_mode=None,
        yolo_conf=None,
        min_box_area_pct=None,
        similarity_threshold=None,
    ):
        """Apply detection targeting mode, confidence floor, box area gate, and similarity live."""
        if target_mode is not None:
            mode_norm = str(target_mode).strip().lower()
            if mode_norm in ("face_focused", "face_and_body", "body_only"):
                self.settings.setdefault("tracking", {})["detection_target_mode"] = mode_norm
        if yolo_conf is not None:
            conf_val = max(0.10, min(0.95, float(yolo_conf)))
            self.settings.setdefault("inference", {})["conf"] = conf_val
            self.settings.setdefault("yolo", {})["conf"] = conf_val
            if self.shared_engine is not None:
                self.shared_engine.conf = conf_val
            if self._shared_cpu_engine is not None:
                self._shared_cpu_engine.conf = conf_val
        if min_box_area_pct is not None:
            self.settings.setdefault("tracking", {})["min_box_area_pct"] = max(0.0, min(25.0, float(min_box_area_pct)))
        if similarity_threshold is not None:
            sim_val = max(0.20, min(0.90, float(similarity_threshold)))
            self.settings.setdefault("recognition", {})["similarity_threshold"] = sim_val
            if self.shared_face_recognizer is not None:
                self.shared_face_recognizer.similarity_threshold = sim_val

        for cid, pipeline in self.pipelines.items():
            try:
                if hasattr(pipeline, "set_detection_targeting"):
                    pipeline.set_detection_targeting(
                        target_mode=target_mode,
                        yolo_conf=yolo_conf,
                        min_box_area_pct=min_box_area_pct,
                        similarity_threshold=similarity_threshold,
                    )
            except Exception:
                log.warning("Error applying detection targeting on pipeline '%s'", cid, exc_info=True)

    def reset_counts(self):
        if self.coordinator is not None:
            self.coordinator.reset_counts()
            for pipeline in self.pipelines.values():
                if hasattr(pipeline.tracker, "clear_tracks_and_sync"):
                    pipeline.tracker.clear_tracks_and_sync()
                else:
                    pipeline.tracker.tracks.clear()
                    pipeline.tracker.recent_events.clear()
                    pipeline.tracker._sync_from_coordinator()
            return True
        self.db.reset_today_counts()
        return True

    def get_latest_detection(self):
        rank_map = {"KNOWN": 3, "UNCERTAIN": 2, "UNKNOWN": 1}
        latest = None
        latest_rank = 0
        for pipeline in self.pipelines.values():
            det = pipeline.tracker.get_latest_recognized_employee(include_unknown=True)
            if det:
                det["camera_id"] = pipeline.camera_id
                det["camera_name"] = pipeline.camera_name
                det.setdefault(
                    "recognition_backend",
                    pipeline.tracker.staged_recognizer.active_backend
                    if pipeline.tracker.staged_recognizer
                    else "disabled",
                )
                p_type = str(
                    det.get("person_type")
                    or ("KNOWN" if det.get("employee_id") not in (None, "", "UNKNOWN") else "UNKNOWN")
                ).upper()
                det["person_type"] = p_type
                det.setdefault("liveness_ok", True)
                det_rank = rank_map.get(p_type, 0)
                if latest is None or det_rank > latest_rank or (
                    det_rank == latest_rank and float(det.get("last_seen", 0.0)) >= float(latest.get("last_seen", 0.0))
                ):
                    latest = det
                    latest_rank = det_rank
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
