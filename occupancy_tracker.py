"""
Occupancy Tracker Module
========================
Provides real-time person detection, ByteTrack tracking with IoU recovery,
dual boundary line crossing (Entry and Exit) with hysteresis and anti-jitter protection,
CLAHE/low-light LBPH face recognition with multi-frame majority voting,
retroactive attendance logging, occupancy reconciliation, and HUD rendering.
"""

import logging
import os
import queue
import threading
import time
from collections import deque
from datetime import datetime

import cv2

log = logging.getLogger("visionguard.occupancy_tracker")

# Ensure Ultralytics doesn't attempt to write to protected AppData paths in sandboxed environments
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "config")))

from database.db_manager import ROOT_DB_PATH, DatabaseManager, get_face_database_dir, load_settings
from inference.engine import InferenceEngine
from inference.recognition_voter import RecognitionVoter
from utils.snapshot_clusters import owner_face, same_person


def ccw(A, B, C):
    """Determine if three points are in counter-clockwise order."""
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def intersect(A, B, C, D):
    """
    Return True if line segment AB and line segment CD intersect.
    A, B, C, D are (x, y) coordinates.
    """
    return (ccw(A, C, D) != ccw(B, C, D)) and (ccw(A, B, C) != ccw(A, B, D))


def compute_iou(box_a, box_b):
    """Compute Intersection over Union (IoU) between two (x1, y1, x2, y2) bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return float(inter_area) / float(union) if union > 0 else 0.0


MAX_EXTRA_PHOTOS = 5
EXTRA_PHOTO_INTERVAL_SEC = 1.0


class TrackState:
    """State tracking for a single person tracking ID."""

    def __init__(self, track_id, initial_pos, timestamp=None):
        self.track_id = track_id
        self.history = deque(maxlen=20)
        self.history.append(initial_pos)
        self.anchor_pos = initial_pos
        self.state = "OUTSIDE"  # "OUTSIDE", "INSIDE"
        self.has_entered = False
        self.has_exited = False
        self.last_crossing_time = 0.0
        self.last_seen = timestamp or time.time()
        self.first_seen = self.last_seen
        self.person_type = "UNKNOWN"  # "KNOWN", "UNCERTAIN", or "UNKNOWN"
        self.person_id = "UNKNOWN"
        self.person_name = "Unknown Person"
        self.confidence = 0.0
        self.recognition_backend = "disabled"
        self.bbox = None  # (x1, y1, x2, y2)
        self.face_checked = False
        self.face_attempts = 0
        self.max_face_attempts = 15
        self.last_face_attempt_ts = 0.0
        self.face_votes = deque(maxlen=5)
        self.snapshot_saved = False
        self.snapshot_file = None  # primary unknown-visitor photo on disk
        self.clicked_crop = None  # what the operator saw when they clicked this person
        self.pending_crops = []  # extra face photos buffered until the primary one is saved
        self.extra_photo_count = 0
        self.last_extra_photo_ts = None
        self.multiple_id_alerted = False
        self.spoof_alerted = False
        self.spoof_rejected = False
        self.attendance_marked = False
        self.collected_photos = 0
        self.last_photo_collect_ts = 0.0
        self.liveness_score = 1.0
        self.liveness_ok = True

    def update_position(self, pos, bbox=None, timestamp=None):
        self.history.append(pos)
        self.bbox = bbox
        self.last_seen = timestamp or time.time()


class _VoterAttr:
    """Forward recognition-related attributes on OccupancyTracker to self.recognition_voter."""

    def __init__(self, attr_name):
        self.attr_name = attr_name

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        return getattr(instance.recognition_voter, self.attr_name)

    def __set__(self, instance, value):
        setattr(instance.recognition_voter, self.attr_name, value)


class OccupancyTracker:
    """
    Core Occupancy Tracking and Boundary Crossing Engine.
    Handles YOLO + ByteTrack tracking (with IoU recovery), boundary crossing detection
    with hysteresis & anti-jitter protection, multi-frame face recognition voting,
    retroactive attendance updates, occupancy reconciliation, and HUD rendering.
    """

    enable_face_recognition = _VoterAttr("enable_face_recognition")
    staged_recognizer = _VoterAttr("staged_recognizer")
    face_recognizer = _VoterAttr("face_recognizer")
    face_cascade = _VoterAttr("face_cascade")
    label_map = _VoterAttr("label_map")
    clahe = _VoterAttr("clahe")
    recognition_conf_threshold = _VoterAttr("recognition_conf_threshold")
    direct_fallback_threshold = _VoterAttr("direct_fallback_threshold")
    recognition_vote_threshold = _VoterAttr("recognition_vote_threshold")
    max_face_attempts = _VoterAttr("max_face_attempts")
    clahe_clip_limit = _VoterAttr("clahe_clip_limit")
    low_light_luma_threshold = _VoterAttr("low_light_luma_threshold")
    auto_collect_enabled = _VoterAttr("auto_collect_enabled")
    auto_collect_min_similarity = _VoterAttr("auto_collect_min_similarity")
    auto_collect_max_lbph_dist = _VoterAttr("auto_collect_max_lbph_dist")
    auto_collect_cooldown_sec = _VoterAttr("auto_collect_cooldown_sec")
    auto_collect_max_photos = _VoterAttr("auto_collect_max_photos")
    _last_auto_collect_ts = _VoterAttr("_last_auto_collect_ts")
    _unknown_emp_warned = _VoterAttr("_unknown_emp_warned")
    captured_photos_dir = _VoterAttr("captured_photos_dir")
    face_db_dir = _VoterAttr("face_db_dir")

    def __init__(
        self,
        yolo_model_path=None,
        db_path=None,
        enable_face_recognition=True,
        capacity_limit=None,
        camera_id="cam_0",
        camera_name="Main Entrance",
        role="entry_exit",
        direction_mode="bidirectional",
        entry_line_ratio=None,
        exit_line_ratio=None,
        hysteresis_ratio=None,
        min_displacement_ratio=None,
        device=None,
        half_precision=None,
        coordinator=None,
        db_writer=None,
        flow_counting_enabled=None,
        captured_photos_dir=None,
        face_db_dir=None,
        shared_engine=None,
        shared_face_recognizer=None,
    ):
        # 0. Thread-safety lock and bounded async image writer queue
        self._state_lock = threading.RLock()
        self._image_queue = queue.Queue(maxsize=64)
        self._image_writer_stop = threading.Event()
        self._image_writer_thread = None
        self._image_writer_lock = threading.Lock()

        # 1. Load Runtime Settings (with safe fallbacks)
        settings = load_settings()
        yolo_cfg = settings.get("yolo", {})
        inf_cfg = settings.get("inference", {})
        occ_cfg = settings.get("occupancy", {})
        trk_cfg = settings.get("tracking", {})
        rec_cfg = settings.get("recognition", {})
        cap_cfg = settings.get("capacity", {})
        sec_cfg = settings.get("security", {})

        self.camera_id = str(camera_id or "cam_0")
        self.camera_name = str(camera_name or self.camera_id)
        self.role = str(role or "entry_exit").lower()
        self.direction_mode = str(direction_mode or "bidirectional").lower()
        self.coordinator = coordinator
        self.db_writer = db_writer

        self.yolo_conf = float(inf_cfg.get("conf", yolo_cfg.get("conf", occ_cfg.get("yolo_conf", 0.35))))
        self.yolo_iou = float(inf_cfg.get("iou", yolo_cfg.get("iou", occ_cfg.get("yolo_iou", 0.50))))
        self.yolo_imgsz = int(inf_cfg.get("imgsz", yolo_cfg.get("imgsz", occ_cfg.get("yolo_imgsz", 480))))
        req_device = inf_cfg.get("device", "auto") if device is None else device
        req_half = bool(inf_cfg.get("half_precision", True)) if half_precision is None else bool(half_precision)

        self.entry_line_ratio = float(
            entry_line_ratio if entry_line_ratio is not None else trk_cfg.get("entry_line_ratio", occ_cfg.get("entry_line_ratio", 0.42))
        )
        self.exit_line_ratio = float(
            exit_line_ratio if exit_line_ratio is not None else trk_cfg.get("exit_line_ratio", occ_cfg.get("exit_line_ratio", 0.58))
        )
        self.hysteresis_ratio = float(hysteresis_ratio) if hysteresis_ratio is not None else (
            float(trk_cfg["hysteresis_ratio"]) if "hysteresis_ratio" in trk_cfg else None
        )
        self.min_displacement_ratio = float(min_displacement_ratio) if min_displacement_ratio is not None else (
            float(trk_cfg["min_displacement_ratio"]) if "min_displacement_ratio" in trk_cfg else None
        )
        self.hysteresis_px = int(trk_cfg.get("hysteresis_px", occ_cfg.get("hysteresis_px", 6)))
        self.min_displacement_px = int(trk_cfg.get("min_displacement_px", occ_cfg.get("min_displacement_px", 4)))
        self.crossing_cooldown_seconds = float(
            trk_cfg.get("crossing_cooldown_sec", occ_cfg.get("crossing_cooldown_sec", 2.0))
        )
        self.flow_counting_enabled = (
            bool(trk_cfg.get("flow_counting_enabled", False))
            if flow_counting_enabled is None
            else bool(flow_counting_enabled)
        )
        raw_target_mode = str(trk_cfg.get("detection_target_mode", "face_and_body")).strip().lower()
        self.detection_target_mode = (
            raw_target_mode
            if raw_target_mode in ("face_focused", "face_and_body", "body_only")
            else "face_and_body"
        )
        self.min_box_area_pct = max(0.0, min(25.0, float(trk_cfg.get("min_box_area_pct", 0.0) or 0.0)))
        self._base_enable_face_recognition = bool(enable_face_recognition)
        effective_face_recognition = (
            False if self.detection_target_mode == "body_only" else self._base_enable_face_recognition
        )

        resolved_cap = capacity_limit if capacity_limit is not None else cap_cfg.get("limit", sec_cfg.get("capacity_limit", 50))
        self.capacity_limit = int(resolved_cap)
        self.capacity_warning_ratio = float(cap_cfg.get("warning_ratio", sec_cfg.get("capacity_warning_ratio", 0.80)))

        # 1. Database Manager
        self.db = DatabaseManager(db_path=db_path)
        _is_prod_db = (db_path is None) or (os.path.abspath(str(db_path)) == os.path.abspath(ROOT_DB_PATH))
        if captured_photos_dir is not None:
            resolved_captured_dir = captured_photos_dir
        elif _is_prod_db:
            resolved_captured_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captured_photos")
        else:
            resolved_captured_dir = None

        if face_db_dir is not None:
            resolved_face_db_dir = face_db_dir
        elif _is_prod_db:
            resolved_face_db_dir = get_face_database_dir()
        else:
            resolved_face_db_dir = None

        # 2. Inference Engine (YOLO + CUDA/CPU device selection + OOM recovery)
        if shared_engine is not None:
            self.engine = shared_engine
            self.yolo_model_path = getattr(shared_engine, "model_path", yolo_model_path or "yolov8n.pt")
        else:
            if yolo_model_path is None:
                candidate = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.pt")
                if os.path.exists(candidate):
                    yolo_model_path = candidate
                else:
                    yolo_model_path = "yolov8n.pt"
            self.yolo_model_path = yolo_model_path
            self.engine = InferenceEngine(
                model_path=self.yolo_model_path,
                device=req_device,
                half=req_half,
                imgsz=self.yolo_imgsz,
                conf=self.yolo_conf,
                iou=self.yolo_iou,
            )
        self.model = self.engine.model

        # 3. Recognition Voter & Staged Face Recognizer (LBPH / SFace / ArcFace)
        self.recognition_voter = RecognitionVoter(
            db=self.db,
            camera_id=self.camera_id,
            camera_name=self.camera_name,
            enable_face_recognition=effective_face_recognition,
            recognition_conf_threshold=float(rec_cfg.get("confidence_threshold", 150.0)),
            direct_fallback_threshold=float(rec_cfg.get("direct_fallback_threshold", 105.0)),
            recognition_vote_threshold=int(rec_cfg.get("vote_threshold", 2)),
            max_face_attempts=int(rec_cfg.get("max_face_attempts", 15)),
            clahe_clip_limit=float(rec_cfg.get("clahe_clip_limit", 2.0)),
            low_light_luma_threshold=float(rec_cfg.get("low_light_luma_threshold", 75.0)),
            auto_collect_enabled=bool(rec_cfg.get("auto_collect_enabled", True)),
            auto_collect_min_similarity=float(rec_cfg.get("auto_collect_min_similarity", 0.48)),
            auto_collect_max_lbph_dist=float(rec_cfg.get("auto_collect_max_lbph_dist", 65.0)),
            auto_collect_cooldown_sec=float(rec_cfg.get("auto_collect_cooldown_sec", 8.0)),
            auto_collect_max_photos=int(rec_cfg.get("auto_collect_max_photos", 25)),
            captured_photos_dir=resolved_captured_dir,
            face_db_dir=resolved_face_db_dir,
            db_writer=self.db_writer,
            db_call=self._db_call,
            save_pending_snapshot_fn=self.save_pending_snapshot,
            save_alert_crop_fn=self.save_alert_snapshot_crop,
            enqueue_image_write_fn=self._enqueue_image_write,
        )
        if effective_face_recognition:
            if shared_face_recognizer is not None:
                self.recognition_voter.staged_recognizer = shared_face_recognizer
                self._sync_face_recognizer_attrs()
            else:
                self._init_face_recognizer()
        elif shared_face_recognizer is not None:
            self.recognition_voter.staged_recognizer = shared_face_recognizer
            self._sync_face_recognizer_attrs()

        # 4. Active Tracks Dictionary & Synthetic ID Counter for IoU Recovery
        self.tracks = {}
        self._next_synthetic_id = 100000

        # 5. Boundary Lines: ((x1, y1), (x2, y2))
        self.entry_line = None
        self.exit_line = None
        self.frame_width = 1000
        self.frame_height = 550
        self.set_default_boundaries(self.frame_width, self.frame_height)

        # 6. Counters & Metrics (Synchronized & Reconciled with Database)
        today_summary = self.db.get_daily_summary()
        self.current_occupancy = today_summary.get("current_occupancy", 0)
        self.known_inside = today_summary.get("known_inside", 0)
        self.unknown_inside = today_summary.get("unknown_inside", 0)
        self.total_entries = today_summary.get("total_entries", 0)
        self.total_exits = today_summary.get("total_exits", 0)
        self.peak_occupancy = today_summary.get("peak_occupancy", 0)

        # Restart continuity (standalone mode only; with a coordinator the checkpoint is shared).
        self._inside_identities = set()
        self._seeded_known = 0
        self._checkpoint_loaded = False
        self._unknown_reconcile_deadline = time.time() + 15.0
        self._unknown_reconciled = False
        if self.coordinator is None:
            try:
                checkpoint = self.db.get_occupancy_checkpoint(site_id="local")
            except Exception:
                log.debug("Failed to load occupancy checkpoint", exc_info=True)
                checkpoint = None
            if checkpoint:
                self._inside_identities = set(checkpoint.get("known_inside") or [])
                self._seeded_known = max(0, int(checkpoint.get("seeded_known", 0) or 0))
                self.known_inside = len(self._inside_identities) + self._seeded_known
                self.unknown_inside = max(0, int(checkpoint.get("unknown_inside", 0) or 0))
                self.current_occupancy = self.known_inside + self.unknown_inside
                self._checkpoint_loaded = True
                log.info(
                    "[%s] Occupancy checkpoint restored: known=%d seeded=%d unknown=%d",
                    self.camera_id, len(self._inside_identities), self._seeded_known,
                    self.unknown_inside,
                )
        self.reconcile_occupancy(persist=False)

        # 7. Recent Crossing Notifications (for visual banner on video)
        self.recent_events = deque(maxlen=5)
        self.latest_crossing_banner = None
        self.banner_expiry_time = 0.0

        # 8. Capacity Alert State
        self._last_capacity_alert_occ = -1

        print(
            f"[OccupancyTracker:{self.camera_id}] Config: device={self.engine.device}(half={self.engine.half}), "
            f"yolo(conf={self.yolo_conf}, iou={self.yolo_iou}, imgsz={self.yolo_imgsz}), "
            f"role={self.role}, dir={self.direction_mode}, "
            f"lines=({self.entry_line_ratio}, {self.exit_line_ratio}), hysteresis={self.hysteresis_px}px, "
            f"min_disp={self.min_displacement_px}px, cooldown={self.crossing_cooldown_seconds}s, "
            f"rec_backend={self.staged_recognizer.active_backend if self.staged_recognizer else 'disabled'}, "
            f"votes={self.recognition_vote_threshold}, capacity={self.capacity_limit} (warn@{self.capacity_warning_ratio:.0%})"
        )

    def _active_recognition_backend(self):
        return self.recognition_voter.active_backend()

    def _sync_face_recognizer_attrs(self):
        self.recognition_voter.sync_recognizer_attrs()

    def _ensure_image_writer(self):
        with self._image_writer_lock:
            if self._image_writer_thread is not None and self._image_writer_thread.is_alive():
                return
            self._image_writer_stop.clear()
            self._image_writer_thread = threading.Thread(
                target=self._image_writer_loop,
                name=f"ImageWriter-{self.camera_id}",
                daemon=True,
            )
            self._image_writer_thread.start()

    def _image_writer_loop(self):
        while not self._image_writer_stop.is_set() or not self._image_queue.empty():
            try:
                item = self._image_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                self._image_queue.task_done()
                break
            path, img = item
            try:
                parent = os.path.dirname(path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                cv2.imwrite(path, img)
            except Exception:
                log.warning("[%s] Async image write failed for %s", self.camera_id, path, exc_info=True)
            finally:
                self._image_queue.task_done()

    def _enqueue_image_write(self, path, img):
        self._ensure_image_writer()
        try:
            self._image_queue.put_nowait((path, img.copy()))
            return True
        except queue.Full:
            log.warning("[%s] Async image writer queue full (maxsize=64); dropping %s", self.camera_id, path)
            return False

    def flush_image_writer(self, timeout=2.0):
        """Wait up to `timeout` seconds for queued async image writes to finish."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        cond = getattr(self._image_queue, "all_tasks_done", None)
        if cond is not None:
            with cond:
                while self._image_queue.unfinished_tasks:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    cond.wait(timeout=remaining)
            return True
        while self._image_queue.unfinished_tasks:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
        return True

    def shutdown(self, timeout=2.0):
        """Flush pending async image writes and stop the background image writer thread."""
        flushed = self.flush_image_writer(timeout=timeout)
        self._image_writer_stop.set()
        with self._image_writer_lock:
            thread = self._image_writer_thread
            if thread is not None and thread.is_alive():
                try:
                    self._image_queue.put_nowait(None)
                except queue.Full:
                    log.debug("[%s] Image queue full on shutdown sentinel", self.camera_id)
                thread.join(timeout=timeout)
            self._image_writer_thread = None
        return flushed

    def _init_face_recognizer(self):
        """Initialize StagedFaceRecognizer while keeping legacy LBPH attributes synced."""
        self.recognition_voter.init_recognizer(settings=load_settings())

    def refresh_face_gallery(self):
        """Reload the live recognition gallery from DB in-place and re-arm active non-KNOWN tracks."""
        with self._state_lock:
            self.recognition_voter.refresh_gallery(settings=load_settings())
            self.reset_unknown_tracks()

    def reset_unknown_tracks(self):
        """Clear recognition attempt lockouts on non-KNOWN active tracks so new enrollments match immediately."""
        with self._state_lock:
            for track in self.tracks.values():
                if getattr(track, "person_type", "UNKNOWN") != "KNOWN" and not getattr(track, "spoof_rejected", False):
                    track.face_checked = False
                    track.face_attempts = 0
                    track.last_face_attempt_ts = 0.0
                    track.snapshot_saved = False
                    track.person_type = "UNKNOWN"
                    track.person_id = "UNKNOWN"
                    track.person_name = "Unknown Person"
                    track.confidence = 0.0
                    if hasattr(track, "face_votes"):
                        track.face_votes.clear()

    def set_detection_targeting(
        self,
        target_mode=None,
        yolo_conf=None,
        min_box_area_pct=None,
        similarity_threshold=None,
    ):
        """Update detection targeting mode, confidence floor, box-size gate, and similarity threshold live."""
        with self._state_lock:
            if target_mode is not None:
                mode_norm = str(target_mode).strip().lower()
                if mode_norm in ("face_focused", "face_and_body", "body_only"):
                    self.detection_target_mode = mode_norm
                    eff = False if mode_norm == "body_only" else self._base_enable_face_recognition
                    self.enable_face_recognition = eff
                    if eff and self.staged_recognizer is None:
                        self._init_face_recognizer()
                    if mode_norm in ("face_focused", "face_and_body"):
                        self.reset_unknown_tracks()
            if yolo_conf is not None:
                val = max(0.10, min(0.95, float(yolo_conf)))
                self.yolo_conf = val
                if getattr(self, "engine", None) is not None:
                    self.engine.conf = val
            if min_box_area_pct is not None:
                self.min_box_area_pct = max(0.0, min(25.0, float(min_box_area_pct)))
            if similarity_threshold is not None and self.staged_recognizer is not None:
                sim_val = max(0.20, min(0.90, float(similarity_threshold)))
                self.staged_recognizer.similarity_threshold = sim_val

    def _box_passes_filters(self, frame, bbox, box_conf=None):
        """Return True if YOLO detection satisfies configured confidence floor and minimum box area."""
        if box_conf is not None and float(box_conf) < float(self.yolo_conf):
            return False
        if self.min_box_area_pct <= 0.0:
            return True
        x1, y1, x2, y2 = bbox
        fh, fw = frame.shape[:2]
        frame_area = float(max(1, fw * fh))
        box_area = float(max(0, x2 - x1) * max(0, y2 - y1))
        area_pct = (box_area / frame_area) * 100.0
        return area_pct >= float(self.min_box_area_pct)

    def _box_has_detectable_face(self, frame, bbox):
        """Fast check whether a person bounding box currently contains a visible face (used in face_focused mode)."""
        rec = self.staged_recognizer
        if rec is None:
            return True
        x1, y1, x2, y2 = (int(v) for v in bbox)
        fh, fw = frame.shape[:2]
        crop = frame[max(0, y1) : min(fh, y2), max(0, x1) : min(fw, x2)]
        if crop is None or crop.size == 0:
            return False
        try:
            if getattr(rec, "active_backend", "lbph") in ("sface", "arcface_onnx") and hasattr(rec, "detect_largest_face"):
                face_row, _ = rec.detect_largest_face(crop)
                return face_row is not None
            cascade = getattr(rec, "face_cascade", None) or self.face_cascade
            if cascade is not None:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(28, 28))
                return len(faces) > 0
        except Exception:
            log.debug("[%s] Face presence pre-filter failed", self.camera_id, exc_info=True)
        return True

    def set_default_boundaries(self, width, height):
        """Set standard horizontal entry and exit boundaries and scale ratio thresholds."""
        with self._state_lock:
            self.frame_width = width
            self.frame_height = height
            entry_y = int(height * self.entry_line_ratio)
            exit_y = int(height * self.exit_line_ratio)
            self.entry_line = ((0, entry_y), (width, entry_y))
            self.exit_line = ((0, exit_y), (width, exit_y))
            if self.hysteresis_ratio is not None:
                self.hysteresis_px = max(2, int(round(height * self.hysteresis_ratio)))
            if self.min_displacement_ratio is not None:
                self.min_displacement_px = max(1, int(round(height * self.min_displacement_ratio)))

    def _db_call(self, method_name, *args, critical=False, **kwargs):
        if self.db_writer is not None:
            if critical and hasattr(self.db_writer, "enqueue_critical"):
                self.db_writer.enqueue_critical(method_name, *args, **kwargs)
            else:
                self.db_writer.enqueue(method_name, *args, **kwargs)
        elif hasattr(self.db, method_name):
            getattr(self.db, method_name)(*args, **kwargs)

    def set_flow_counting_enabled(self, enabled):
        """Toggle boundary inflow/outflow counting and overlay rendering at runtime."""
        with self._state_lock:
            self.flow_counting_enabled = bool(enabled)

    def _sync_from_coordinator(self):
        if self.coordinator is None:
            return
        m = self.coordinator.get_metrics()
        with self._state_lock:
            self.current_occupancy = m["current_occupancy"]
            self.known_inside = m["known_inside"]
            self.unknown_inside = m["unknown_inside"]
            self.total_entries = m["total_entries"]
            self.total_exits = m["total_exits"]
            self.peak_occupancy = m["peak_occupancy"]

    def get_metrics(self):
        """Return dict of all 6 required dashboard metrics."""
        if self.coordinator is not None:
            return self.coordinator.get_metrics()
        with self._state_lock:
            return {
                "current_occupancy": self.current_occupancy,
                "known_inside": self.known_inside,
                "unknown_inside": self.unknown_inside,
                "total_entries": self.total_entries,
                "total_exits": self.total_exits,
                "peak_occupancy": self.peak_occupancy,
            }

    def get_latest_recognized_employee(self, max_age_sec=30.0, include_unknown=False):
        """Return the most recently seen KNOWN (or UNCERTAIN, or optionally UNKNOWN) track within max_age_sec."""
        now = time.time()
        with self._state_lock:
            known_tracks = [
                t for t in self.tracks.values()
                if t.person_type == "KNOWN"
                and t.person_id
                and t.person_id != "UNKNOWN"
                and (now - t.last_seen) <= max_age_sec
            ]
            if known_tracks:
                latest = max(known_tracks, key=lambda t: t.last_seen)
                return {
                    "employee_id": latest.person_id,
                    "name": latest.person_name,
                    "confidence": float(latest.confidence or 0.0),
                    "person_type": latest.person_type,
                    "recognition_backend": getattr(latest, "recognition_backend", self._active_recognition_backend()),
                    "liveness_ok": bool(getattr(latest, "liveness_ok", True)),
                    "spoof_rejected": bool(getattr(latest, "spoof_rejected", False)),
                    "track_id": latest.track_id,
                    "last_seen": latest.last_seen,
                }
            uncertain_tracks = [
                t for t in self.tracks.values()
                if t.person_type == "UNCERTAIN"
                and (now - t.last_seen) <= max_age_sec
            ]
            if uncertain_tracks:
                latest = max(uncertain_tracks, key=lambda t: t.last_seen)
                return {
                    "employee_id": latest.person_id if latest.person_id not in ("", "UNKNOWN") else None,
                    "name": latest.person_name,
                    "confidence": float(latest.confidence or 0.0),
                    "person_type": latest.person_type,
                    "recognition_backend": getattr(latest, "recognition_backend", self._active_recognition_backend()),
                    "liveness_ok": bool(getattr(latest, "liveness_ok", True)),
                    "spoof_rejected": bool(getattr(latest, "spoof_rejected", False)),
                    "track_id": latest.track_id,
                    "last_seen": latest.last_seen,
                }
            if not include_unknown:
                return None
            unknown_age = min(float(max_age_sec), 10.0)
            unknown_tracks = [
                t for t in self.tracks.values()
                if t.person_type == "UNKNOWN"
                and (now - t.last_seen) <= unknown_age
                and (getattr(t, "face_attempts", 0) > 0 or getattr(t, "face_checked", False))
            ]
            if not unknown_tracks:
                return None
            latest = max(unknown_tracks, key=lambda t: t.last_seen)
            return {
                "employee_id": "UNKNOWN",
                "name": latest.person_name or "Unknown Person",
                "confidence": float(latest.confidence or 0.0),
                "person_type": "UNKNOWN",
                "recognition_backend": getattr(latest, "recognition_backend", self._active_recognition_backend()),
                "liveness_ok": bool(getattr(latest, "liveness_ok", True)),
                "spoof_rejected": bool(getattr(latest, "spoof_rejected", False)),
                "track_id": latest.track_id,
                "last_seen": latest.last_seen,
            }

    def reconcile_occupancy(self, sync_with_tracks=False, persist=True):
        """
        Reconcile occupancy counters so invariants always hold:
        - current_occupancy == known_inside + unknown_inside
        - all counters >= 0
        - peak_occupancy >= current_occupancy
        Optionally reconciles known/unknown counts against active INSIDE tracks.
        """
        with self._state_lock:
            if sync_with_tracks and self.tracks:
                active_inside = [t for t in self.tracks.values() if t.state == "INSIDE" and t.has_entered]
                self.known_inside = sum(1 for t in active_inside if t.person_type == "KNOWN")
                self.unknown_inside = sum(1 for t in active_inside if t.person_type != "KNOWN")

            self.known_inside = max(0, int(self.known_inside))
            self.unknown_inside = max(0, int(self.unknown_inside))
            self.current_occupancy = max(0, self.known_inside + self.unknown_inside)
            self.peak_occupancy = max(int(self.peak_occupancy), self.current_occupancy)

            if persist:
                self._db_call(
                    "update_daily_summary",
                    total_entries=self.total_entries,
                    total_exits=self.total_exits,
                    peak_occupancy=self.peak_occupancy,
                    current_occupancy=self.current_occupancy,
                    known_inside=self.known_inside,
                    unknown_inside=self.unknown_inside,
                    critical=True,
                )
                if self.coordinator is None:
                    self._db_call(
                        "save_occupancy_checkpoint",
                        known_inside=sorted(self._inside_identities),
                        seeded_known=self._seeded_known,
                        unknown_inside=self.unknown_inside,
                        site_id="local",
                        critical=True,
                    )
            return self.get_metrics()

    def _resolve_predicted_label(self, label, conf, max_conf=None):
        """Map an LBPH integer label via label_map.json to an active employee record."""
        return self.recognition_voter.resolve_predicted_label(label, conf, max_conf=max_conf)

    def _attempt_face_recognition(self, frame, bbox):
        """
        Attempt to identify a person face within the person bounding box.
        Returns (person_type, person_id, person_name, confidence).
        """
        return self.recognition_voter.attempt_recognition(frame, bbox)

    def _recover_unassigned_tracks(self, assigned_boxes, unassigned_boxes):
        """
        Recover detections where ByteTrack did not assign box.id (box.id is None)
        using IoU association against active unmatched tracks, or assign synthetic IDs.
        """
        if not unassigned_boxes:
            return assigned_boxes

        assigned_ids = {tid for tid, _ in assigned_boxes}
        active_unmatched = {
            tid: t for tid, t in self.tracks.items()
            if tid not in assigned_ids and t.bbox is not None
        }

        recovered = list(assigned_boxes)
        for u_bbox in unassigned_boxes:
            best_tid = None
            best_iou = 0.35
            for tid, track in active_unmatched.items():
                iou_val = compute_iou(u_bbox, track.bbox)
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_tid = tid

            if best_tid is not None:
                recovered.append((best_tid, u_bbox))
                del active_unmatched[best_tid]
            else:
                self._next_synthetic_id += 1
                recovered.append((self._next_synthetic_id, u_bbox))

        return recovered

    @staticmethod
    def person_crop(frame, bbox, pad=20):
        x1, y1, x2, y2 = (int(v) for v in bbox)
        h, w = frame.shape[:2]
        crop = frame[max(0, y1 - pad) : min(h, y2 + pad), max(0, x1 - pad) : min(w, x2 + pad)]
        return crop if crop.size else None

    def _collect_extra_photo(self, frame, track, curr_time):
        """Grab further face photos of an unknown visitor, spaced out so pose and lighting differ."""
        if (
            not self.enable_face_recognition
            or self.detection_target_mode == "body_only"
            or track.person_type == "KNOWN"
            or not track.bbox
            or track.extra_photo_count + len(track.pending_crops) >= MAX_EXTRA_PHOTOS
            or (track.last_extra_photo_ts is not None and curr_time - track.last_extra_photo_ts < EXTRA_PHOTO_INTERVAL_SEC)
        ):
            return
        track.last_extra_photo_ts = curr_time
        crop = self.person_crop(frame, track.bbox)
        if crop is None:
            return
        rec = self.staged_recognizer
        if getattr(rec, "_yunet", None) is not None:
            if owner_face(rec, crop) is None:
                return
        elif not self._box_has_detectable_face(frame, track.bbox):
            return
        track.pending_crops.append(crop.copy())
        if track.snapshot_file:
            self._flush_extra_photos(track)

    def _flush_extra_photos(self, track):
        """Write buffered photos beside the primary snapshot as <name>__N.jpg (no extra alerts)."""
        stem, ext = os.path.splitext(track.snapshot_file)
        rec = self.staged_recognizer
        reference = owner_face(rec, cv2.imread(track.snapshot_file)) if getattr(rec, "_yunet", None) is not None else None
        for crop in track.pending_crops:
            # The tracker can hop to another person at a scene cut; keep only the same face.
            if reference is not None and not same_person(rec, reference, owner_face(rec, crop)):
                continue
            track.extra_photo_count += 1
            cv2.imwrite(f"{stem}__{track.extra_photo_count}{ext}", crop)
        track.pending_crops = []

    def save_alert_snapshot_crop(self, frame, bbox, track_id, prefix="alert", async_write=False):
        """Save a padded person crop into pending_snapshots and return its stored path without raising an alert."""
        if frame is None or getattr(frame, "size", 0) == 0 or bbox is None:
            return None
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = frame.shape[:2]
        pad = 20
        crop = frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
        if crop.size == 0:
            crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size == 0:
            return None

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"{prefix}_track_{track_id}_{timestamp_str}.jpg"

        base_dir = os.path.dirname(os.path.abspath(__file__))
        db_path_val = getattr(self.db, "db_path", None)
        is_prod_db = (db_path_val is None) or (
            os.path.abspath(str(db_path_val)) == os.path.abspath(ROOT_DB_PATH)
        )
        if is_prod_db:
            snap_dir = os.path.join(base_dir, "reports", "pending_snapshots")
            rel_prefix = "reports/pending_snapshots"
        else:
            snap_dir = os.path.join(os.path.dirname(os.path.abspath(str(db_path_val))), "pending_snapshots")
            rel_prefix = None

        os.makedirs(snap_dir, exist_ok=True)
        abs_path = os.path.join(snap_dir, filename)
        ok_write = cv2.imwrite(abs_path, crop)
        if not ok_write and async_write:
            self._enqueue_image_write(abs_path, crop)

        return f"{rel_prefix}/{filename}" if rel_prefix else abs_path

    def save_pending_snapshot(self, frame, bbox, track_id, async_write=False):
        """Capture unknown visitor snapshot, save to reports/pending_snapshots, and raise security alert."""
        try:
            stored_path = self.save_alert_snapshot_crop(
                frame, bbox, track_id, prefix="pending", async_write=async_write
            )
            if not stored_path:
                return None

            self._db_call(
                "record_pending_snapshot",
                track_id,
                stored_path,
                camera_id=self.camera_id,
                camera_name=self.camera_name,
            )
            self._db_call(
                "record_security_alert",
                alert_type="UNKNOWN_PERSON",
                severity="MEDIUM",
                message=f"Unknown visitor detected on {self.camera_name} (Track #{track_id})",
                track_id=track_id,
                snapshot_path=stored_path,
                camera_id=self.camera_id,
                camera_name=self.camera_name,
            )
            return stored_path
        except Exception:
            log.warning("[%s] save_pending_snapshot failed for track #%s", self.camera_id, track_id, exc_info=True)
            return None

    def _maybe_collect_verified_photo(self, frame, bbox, track, async_write=False):
        """Delegate verified multi-angle photo collection to RecognitionVoter."""
        return self.recognition_voter.maybe_collect_verified_photo(
            frame,
            bbox,
            track,
            async_write=async_write,
            recognize_fn=self._attempt_face_recognition,
        )

    def _on_track_identity_confirmed_inside(self, track, best_id, best_name, avg_conf):
        """Upgrade occupancy counters and entry record when an inside track is confirmed KNOWN."""
        if self.coordinator is not None:
            self.coordinator.upgrade_identity(
                camera_id=self.camera_id,
                track_id=track.track_id,
                person_id=best_id,
                person_name=best_name,
                confidence=avg_conf,
            )
            self._sync_from_coordinator()
            return

        self.unknown_inside = max(0, self.unknown_inside - 1)
        self.known_inside += 1
        self.reconcile_occupancy(persist=True)
        try:
            self.db.upgrade_entry_event_identity(
                track_id=track.track_id,
                person_id=best_id,
                person_name=best_name,
                confidence=avg_conf,
                camera_id=self.camera_id,
            )
        except Exception:
            log.warning("[%s] Failed upgrading entry event identity", self.camera_id, exc_info=True)

    def _update_track_recognition(self, track, frame, bbox, async_write=False):
        """Delegate multi-frame recognition voting and spoof gating to RecognitionVoter."""
        self.recognition_voter.update_track(
            track,
            frame,
            bbox,
            active_tracks=self.tracks,
            async_write=async_write,
            recognize_fn=self._attempt_face_recognition,
            on_confirmed_inside=self._on_track_identity_confirmed_inside,
        )

    def process_frame(self, frame, custom_timestamp=None, annotate=True):
        """
        Process a single video/camera frame:
        1. Run YOLOv8 detection + ByteTrack tracking on GPU/CPU.
        2. Recover unassigned boxes (box.id is None) via IoU association.
        3. Update trajectories and run multi-frame face recognition voting.
        4. Detect boundary line crossings (supporting simultaneous multi-person crossings).
        5. Update occupancy counters, reconcile state, and persist events to the database.
        6. Return annotated frame (if annotate=True) and crossing events.
        """
        with self._state_lock:
            h, w = frame.shape[:2]
            if self.entry_line is None or self.frame_width != w or self.frame_height != h:
                self.set_default_boundaries(w, h)

            curr_time = custom_timestamp or time.time()

            results = self.engine.track(
                frame=frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=(0,),
                conf=self.yolo_conf,
                iou=self.yolo_iou,
                imgsz=self.yolo_imgsz,
                tracker_key=self.camera_id,
            )

            crossing_events_this_frame = []
            assigned_boxes = []
            unassigned_boxes = []

            if results and len(results) > 0 and results[0].boxes is not None:
                for box in results[0].boxes:
                    cls = int(box.cls[0]) if box.cls is not None else 0
                    if cls != 0:
                        continue

                    raw_conf = getattr(box, "conf", None)
                    box_conf = float(raw_conf[0]) if raw_conf is not None and len(raw_conf) > 0 else None
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    if not self._box_passes_filters(frame, (x1, y1, x2, y2), box_conf=box_conf):
                        continue

                    if box.id is not None:
                        assigned_boxes.append((int(box.id[0]), (x1, y1, x2, y2)))
                    else:
                        unassigned_boxes.append((x1, y1, x2, y2))

            all_tracks_in_frame = self._recover_unassigned_tracks(assigned_boxes, unassigned_boxes)

            for track_id, (x1, y1, x2, y2) in all_tracks_in_frame:
                existing_track = self.tracks.get(track_id)
                if (
                    self.detection_target_mode == "face_focused"
                    and (existing_track is None or getattr(existing_track, "person_type", "UNKNOWN") != "KNOWN")
                    and not self._box_has_detectable_face(frame, (x1, y1, x2, y2))
                ):
                    continue

                # Use bounding-box center rather than y2 so close/upper-body webcam views
                # do not pin the tracked anchor to the bottom edge of the frame.
                pos = ((x1 + x2) // 2, (y1 + y2) // 2)

                if track_id not in self.tracks:
                    ts = TrackState(track_id, pos, timestamp=curr_time)
                    ts.max_face_attempts = self.max_face_attempts
                    ts.recognition_backend = (
                        "disabled" if self.detection_target_mode == "body_only" else self._active_recognition_backend()
                    )
                    self.tracks[track_id] = ts

                track = self.tracks[track_id]
                prev_pos = (
                    track.anchor_pos
                    if hasattr(track, "anchor_pos")
                    else (track.history[-1] if len(track.history) > 0 else pos)
                )
                track.update_position(pos, bbox=(x1, y1, x2, y2), timestamp=curr_time)

                if self.enable_face_recognition and self.detection_target_mode != "body_only":
                    self._update_track_recognition(track, frame, (x1, y1, x2, y2), async_write=True)
                else:
                    track.recognition_backend = "disabled"

                if self.flow_counting_enabled:
                    event = self._evaluate_crossing(track, prev_pos, pos, curr_time)
                    if event:
                        crossing_events_this_frame.append(event)
                        track.anchor_pos = pos
                    elif self._should_advance_anchor(track, pos):
                        track.anchor_pos = pos
                else:
                    event = None
                    if (
                        track.person_type == "KNOWN"
                        and track.person_id
                        and track.person_id != "UNKNOWN"
                        and getattr(track, "liveness_ok", True)
                        and not getattr(track, "spoof_rejected", False)
                        and not getattr(track, "attendance_marked", False)
                    ):
                        track.attendance_marked = True
                        try:
                            self._db_call("mark_attendance", track.person_id, camera_id=self.camera_id)
                        except Exception:
                            log.warning("[%s] Failed marking attendance for %s", self.camera_id, track.person_id, exc_info=True)

                # Only flag UNKNOWN_PERSON when face recognition is active and after giving
                # multi-frame voting the full attempt window (or on boundary crossing).
                should_save_unknown = (
                    self.enable_face_recognition
                    and self.detection_target_mode != "body_only"
                    and track.person_type in ("UNKNOWN", "UNCERTAIN")
                    and not track.snapshot_saved
                    and track.bbox
                    and (
                        track.face_checked
                        or event is not None
                    )
                )
                if should_save_unknown:
                    stored = self.save_pending_snapshot(frame, track.bbox, track.track_id, async_write=True)
                    track.snapshot_saved = True
                    if stored:
                        track.snapshot_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), stored)
                        self._flush_extra_photos(track)
                self._collect_extra_photo(frame, track, curr_time)

            # Clean up stale tracks not seen for > 30 seconds
            stale_ids = [tid for tid, t in self.tracks.items() if curr_time - t.last_seen > 30.0]
            for tid in stale_ids:
                del self.tracks[tid]

            if self.flow_counting_enabled:
                self._report_live_occupancy()

            annotated_frame = (
                self.draw_dashboard_overlay(frame, crossing_events_this_frame, curr_time)
                if annotate
                else frame
            )
            return annotated_frame, crossing_events_this_frame

    def _active_inside_tracks(self):
        return [
            (t.track_id, t.person_type, t.person_id)
            for t in self.tracks.values()
            if t.state == "INSIDE" and t.has_entered
        ]

    def _report_live_occupancy(self):
        """Report visible inside tracks so the coordinator can reconcile the unknown count once."""
        now = time.time()
        tracks = self._active_inside_tracks()
        if self.coordinator is not None:
            try:
                self.coordinator.report_live_tracks(self.camera_id, tracks)
            except Exception:
                log.debug("[%s] Failed reporting live tracks to coordinator", self.camera_id, exc_info=True)
            return
        if self._unknown_reconciled or now < self._unknown_reconcile_deadline:
            return
        live_unknown = sum(1 for _tid, ptype, _pid in tracks if ptype != "KNOWN")
        if live_unknown != self.unknown_inside:
            log.info(
                "[%s] occupancy reconciled: unknown %d -> %d (live tracks)",
                self.camera_id, self.unknown_inside, live_unknown,
            )
            self.unknown_inside = live_unknown
            self.reconcile_occupancy(persist=True)
        self._unknown_reconciled = True

    def _enrich_crossing_event(self, event_info, track):
        if event_info is None:
            return None
        event_info.setdefault("person_type", track.person_type)
        event_info["confidence"] = float(track.confidence or 0.0)
        event_info["recognition_backend"] = getattr(
            track, "recognition_backend", self._active_recognition_backend()
        )
        event_info["liveness_ok"] = bool(getattr(track, "liveness_ok", True))
        event_info["spoof_rejected"] = bool(getattr(track, "spoof_rejected", False))
        return event_info

    def _should_advance_anchor(self, track, pos):
        """
        Hold the pre-crossing anchor steady while pos is inside a boundary hysteresis
        zone or below min_displacement_px so multi-frame slow crossings still fire.
        """
        ay = track.anchor_pos[1]
        py = pos[1]
        if abs(py - ay) < self.min_displacement_px:
            return False

        entry_y = self.entry_line[0][1] if self.entry_line else int(self.frame_height * 0.42)
        exit_y = self.exit_line[0][1] if self.exit_line else int(self.frame_height * 0.58)

        if not track.has_entered and ay <= entry_y and entry_y < py < entry_y + self.hysteresis_px:
            return False

        if not track.has_exited and ay >= exit_y and exit_y - self.hysteresis_px < py < exit_y:
            return False

        return True

    def _evaluate_crossing(self, track, prev_pos, curr_pos, curr_time):
        """
        Evaluate whether a track crossed the entry or exit boundary.
        Enforces hysteresis thresholds, anti-jitter displacement guard,
        anti-duplicate state machine, and cooldown timers.
        """
        if prev_pos == curr_pos:
            return None

        # Anti-jitter protection: suppress sub-threshold micro-movements
        if abs(curr_pos[1] - prev_pos[1]) < self.min_displacement_px:
            return None

        # Check cooldown to prevent line-hovering jitter duplicates
        if curr_time - track.last_crossing_time < self.crossing_cooldown_seconds:
            return None

        # -------------------------------------------------------------
        # 1. EVALUATE ENTRY BOUNDARY CROSSING (with hysteresis)
        # -------------------------------------------------------------
        if self.direction_mode != "exit_only" and intersect(prev_pos, curr_pos, self.entry_line[0], self.entry_line[1]):
            entry_y = self.entry_line[0][1]
            if prev_pos[1] <= entry_y and curr_pos[1] >= entry_y + self.hysteresis_px:
                if not track.has_entered:
                    track.state = "INSIDE"
                    track.has_entered = True
                    track.has_exited = False
                    track.last_crossing_time = curr_time

                    if self.coordinator is not None:
                        event_info = self.coordinator.handle_entry(
                            camera_id=self.camera_id,
                            camera_name=self.camera_name,
                            role=self.role,
                            track_id=track.track_id,
                            person_type=track.person_type,
                            person_id=track.person_id,
                            person_name=track.person_name,
                            confidence=track.confidence,
                        )
                        self._sync_from_coordinator()
                        if event_info is not None:
                            self._enrich_crossing_event(event_info, track)
                            self.recent_events.append(event_info)
                            self.latest_crossing_banner = f"+1 ENTRY: #{track.track_id} ({track.person_name})"
                            self.banner_expiry_time = curr_time + 2.5
                        return event_info

                    self.total_entries += 1
                    is_known_pid = (
                        track.person_type == "KNOWN"
                        and track.person_id
                        and track.person_id != "UNKNOWN"
                    )
                    if is_known_pid:
                        if track.person_id in self._inside_identities:
                            # Idempotent re-entry after a restart: do not double-increment.
                            log.info(
                                "[%s] Re-entry for %s already inside; occupancy unchanged",
                                self.camera_id, track.person_id,
                            )
                        else:
                            self._inside_identities.add(track.person_id)
                            self.known_inside += 1
                    else:
                        self.unknown_inside += 1
                    self.reconcile_occupancy(persist=False)

                    warn_threshold = max(1, int(self.capacity_limit * self.capacity_warning_ratio))
                    if self.current_occupancy >= warn_threshold and self.current_occupancy > self._last_capacity_alert_occ:
                        self._last_capacity_alert_occ = self.current_occupancy
                        if hasattr(self.db, "record_security_alert"):
                            if self.current_occupancy > self.capacity_limit:
                                sev = "CRITICAL"
                            elif self.current_occupancy == self.capacity_limit:
                                sev = "HIGH"
                            else:
                                sev = "MEDIUM"
                            self._db_call(
                                "record_security_alert",
                                alert_type="CAPACITY_WARNING",
                                severity=sev,
                                message=f"Occupancy threshold alert: {self.current_occupancy}/{self.capacity_limit}",
                                track_id=track.track_id,
                                details=f"Current occupancy {self.current_occupancy} against capacity limit {self.capacity_limit}",
                                camera_id=self.camera_id,
                                camera_name=self.camera_name,
                                critical=True,
                            )

                    self._db_call(
                        "record_occupancy_event",
                        track_id=track.track_id,
                        person_type=track.person_type,
                        person_id=track.person_id,
                        person_name=track.person_name,
                        event_type="ENTRY",
                        current_occupancy=self.current_occupancy,
                        confidence=track.confidence,
                        camera_id=self.camera_id,
                        camera_name=self.camera_name,
                        critical=True,
                    )
                    if (
                        track.person_type == "KNOWN"
                        and track.person_id
                        and track.person_id != "UNKNOWN"
                        and getattr(track, "liveness_ok", True)
                        and not getattr(track, "spoof_rejected", False)
                    ):
                        self._db_call("mark_attendance", track.person_id, camera_id=self.camera_id)
                    self.reconcile_occupancy(persist=True)

                    event_info = self._enrich_crossing_event(
                        {
                            "track_id": track.track_id,
                            "camera_id": self.camera_id,
                            "event_type": "ENTRY",
                            "person_type": track.person_type,
                            "person_id": track.person_id,
                            "person_name": track.person_name,
                            "current_occupancy": self.current_occupancy,
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        },
                        track,
                    )
                    self.recent_events.append(event_info)
                    self.latest_crossing_banner = f"+1 ENTRY: #{track.track_id} ({track.person_name})"
                    self.banner_expiry_time = curr_time + 2.5
                    return event_info

        # -------------------------------------------------------------
        # 2. EVALUATE EXIT BOUNDARY CROSSING (with hysteresis)
        # -------------------------------------------------------------
        if self.direction_mode != "entry_only" and intersect(prev_pos, curr_pos, self.exit_line[0], self.exit_line[1]):
            exit_y = self.exit_line[0][1]
            is_exit_direction = prev_pos[1] >= exit_y and curr_pos[1] <= exit_y - self.hysteresis_px

            if is_exit_direction and not track.has_exited:
                track.state = "OUTSIDE"
                track.has_exited = True
                track.has_entered = False
                track.last_crossing_time = curr_time

                if self.coordinator is not None:
                    event_info = self.coordinator.handle_exit(
                        camera_id=self.camera_id,
                        camera_name=self.camera_name,
                        role=self.role,
                        track_id=track.track_id,
                        person_type=track.person_type,
                        person_id=track.person_id,
                        person_name=track.person_name,
                        confidence=track.confidence,
                    )
                    self._sync_from_coordinator()
                    if event_info is not None:
                        self._enrich_crossing_event(event_info, track)
                        self.recent_events.append(event_info)
                        self.latest_crossing_banner = f"-1 EXIT: #{track.track_id} ({track.person_name})"
                        self.banner_expiry_time = curr_time + 2.5
                    return event_info

                self.total_exits += 1
                is_known_pid = (
                    track.person_type == "KNOWN"
                    and track.person_id
                    and track.person_id != "UNKNOWN"
                )
                if is_known_pid:
                    if track.person_id in self._inside_identities:
                        self._inside_identities.discard(track.person_id)
                        self.known_inside = max(0, self.known_inside - 1)
                    elif not self._checkpoint_loaded:
                        # Legacy summary seed has no identities, so keep the old decrement.
                        self.known_inside = max(0, self.known_inside - 1)
                else:
                    self.unknown_inside = max(0, self.unknown_inside - 1)
                self.reconcile_occupancy(persist=False)

                self._db_call(
                    "record_occupancy_event",
                    track_id=track.track_id,
                    person_type=track.person_type,
                    person_id=track.person_id,
                    person_name=track.person_name,
                    event_type="EXIT",
                    current_occupancy=self.current_occupancy,
                    confidence=track.confidence,
                    camera_id=self.camera_id,
                    camera_name=self.camera_name,
                    critical=True,
                )
                self.reconcile_occupancy(persist=True)

                event_info = self._enrich_crossing_event(
                    {
                        "track_id": track.track_id,
                        "camera_id": self.camera_id,
                        "event_type": "EXIT",
                        "person_type": track.person_type,
                        "person_id": track.person_id,
                        "person_name": track.person_name,
                        "current_occupancy": self.current_occupancy,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    },
                    track,
                )
                self.recent_events.append(event_info)
                self.latest_crossing_banner = f"-1 EXIT: #{track.track_id} ({track.person_name})"
                self.banner_expiry_time = curr_time + 2.5
                return event_info

        return None

    def draw_dashboard_overlay(self, frame, crossing_events, curr_time):
        """
        Draw visual boundary lines, bounding boxes, labels, trajectory trails,
        crossing flash banners, and HUD metrics panel directly on the video frame.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        if self.flow_counting_enabled:
            # 1. Draw Entry Boundary Line (Vibrant Green)
            p1_entry, p2_entry = self.entry_line
            cv2.line(annotated, p1_entry, p2_entry, (0, 220, 0), 3)
            cv2.putText(
                annotated,
                "--- ENTRY BOUNDARY (INFLOW) --->",
                (20, p1_entry[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            # 2. Draw Exit Boundary Line (Vibrant Red/Crimson)
            p1_exit, p2_exit = self.exit_line
            cv2.line(annotated, p1_exit, p2_exit, (0, 0, 230), 3)
            cv2.putText(
                annotated,
                "<--- EXIT BOUNDARY (OUTFLOW) ---",
                (20, p1_exit[1] + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        # 3. Draw Trajectories and Track Bounding Boxes
        with self._state_lock:
            tracks_snapshot = list(self.tracks.items())
        for tid, track in tracks_snapshot:
            if curr_time - track.last_seen > 1.5:
                continue

            if self.flow_counting_enabled:
                pts = list(track.history)
                for i in range(1, len(pts)):
                    cv2.line(annotated, pts[i - 1], pts[i], (0, 255, 255), 2)

            if track.bbox is not None:
                x1, y1, x2, y2 = track.bbox
                is_known = (track.person_type == "KNOWN")
                is_body_only = (self.detection_target_mode == "body_only")
                box_color = (59, 130, 246) if is_body_only else ((0, 200, 0) if is_known else (255, 140, 0))
                display_name = "Person" if is_body_only else track.person_name

                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

                if self.flow_counting_enabled:
                    status_tag = "INSIDE" if track.state == "INSIDE" else "OUTSIDE"
                    label = f"#{tid} {display_name} [{status_tag}]"
                else:
                    label = f"#{tid} {display_name}"

                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(
                    annotated,
                    (x1, max(0, y1 - 22)),
                    (x1 + tw + 8, y1),
                    box_color,
                    -1,
                )
                cv2.putText(
                    annotated,
                    label,
                    (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # 4. Top Real-Time HUD Overlay (Semi-transparent banner)
        hud_overlay = annotated.copy()
        hud_h = 55 if self.flow_counting_enabled else 42
        cv2.rectangle(hud_overlay, (0, 0), (w, hud_h), (20, 24, 30), -1)
        cv2.addWeighted(hud_overlay, 0.75, annotated, 0.25, 0, annotated)

        if self.flow_counting_enabled:
            hud_text = (
                f"OCCUPANCY: {self.current_occupancy}   |   "
                f"KNOWN: {self.known_inside}   |   "
                f"UNKNOWN: {self.unknown_inside}   |   "
                f"ENTRIES: {self.total_entries}   |   "
                f"EXITS: {self.total_exits}   |   "
                f"PEAK: {self.peak_occupancy}"
            )
            cv2.putText(
                annotated,
                hud_text,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # 5. Crossing Event Notification Banner (if recent)
            if self.latest_crossing_banner and curr_time < self.banner_expiry_time:
                banner_text = self.latest_crossing_banner
                is_entry_banner = "+1" in banner_text
                banner_bg = (0, 160, 0) if is_entry_banner else (0, 0, 200)

                (bw, bh), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
                bx = (w - bw) // 2
                by = h - 35
                cv2.rectangle(annotated, (bx - 12, by - bh - 8), (bx + bw + 12, by + 8), banner_bg, -1)
                cv2.putText(
                    annotated,
                    banner_text,
                    (bx, by),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(
                annotated,
                f"VISIONGUARD AI - FACE RECOGNITION ACTIVE ({self.camera_name})",
                (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (226, 232, 240),
                1,
                cv2.LINE_AA,
            )

        return annotated

    def clear_tracks_and_sync(self):
        """Thread-safe track reset and coordinator metric sync."""
        with self._state_lock:
            self.tracks.clear()
            self.recent_events.clear()
            self._sync_from_coordinator()

    def reset_counts(self):
        """Reset all counters and clear active tracks."""
        with self._state_lock:
            self.current_occupancy = 0
            self.known_inside = 0
            self.unknown_inside = 0
            self.total_entries = 0
            self.total_exits = 0
            self.peak_occupancy = 0
            self._inside_identities.clear()
            self._seeded_known = 0
            self._unknown_reconciled = True
            self.tracks.clear()
            self.recent_events.clear()
            if self.coordinator is not None:
                self.coordinator.reset_counts()
            else:
                self.db.reset_today_counts(site_id="local")
