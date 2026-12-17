"""
Per-Camera AI Inference Pipeline & Lazy FrameStore
==================================================
Runs dedicated OccupancyTracker (own YOLO instance + isolated ByteTrack state)
for one camera at target_fps_per_camera, and encodes annotated JPEGs lazily
only when viewers are actively watching.
"""

import logging
import threading
import time
from collections import deque

import cv2

from occupancy_tracker import OccupancyTracker

log = logging.getLogger("visionguard.pipeline")


class FrameStore:
    """Stores latest frame + lazy JPEG cache keyed by frame sequence."""

    def __init__(self, viewer_ttl_sec=5.0, jpeg_quality=80):
        self.viewer_ttl_sec = float(viewer_ttl_sec)
        self.jpeg_quality = int(jpeg_quality)
        self._lock = threading.Lock()
        self._last_viewer_ts = 0.0
        self._latest_raw = None
        self._latest_annotated = None
        self._latest_jpeg = None
        self._latest_seq = 0
        self._jpeg_seq = -1

    def mark_viewer_active(self):
        with self._lock:
            self._last_viewer_ts = time.time()

    def is_viewer_active(self):
        with self._lock:
            return (time.time() - self._last_viewer_ts) <= self.viewer_ttl_sec

    def publish(self, seq, raw_frame, annotated_frame=None):
        jpeg_bytes = None
        if annotated_frame is not None:
            ok, buf = cv2.imencode(
                ".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
            )
            if ok:
                jpeg_bytes = buf.tobytes()

        with self._lock:
            self._latest_seq = seq
            self._latest_raw = raw_frame
            if annotated_frame is not None:
                self._latest_annotated = annotated_frame
            if jpeg_bytes is not None:
                self._latest_jpeg = jpeg_bytes
                self._jpeg_seq = seq

    def get_jpeg(self):
        self.mark_viewer_active()
        with self._lock:
            if self._latest_jpeg is not None:
                return self._latest_jpeg
            frame = self._latest_annotated if self._latest_annotated is not None else self._latest_raw
            seq = self._latest_seq
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return None
        data = buf.tobytes()
        with self._lock:
            self._latest_jpeg = data
            self._jpeg_seq = seq
        return data

    def get_raw_frame(self):
        self.mark_viewer_active()
        with self._lock:
            return None if self._latest_raw is None else self._latest_raw.copy()


class CameraPipeline:
    """Background tracking pipeline bound to one CameraReader."""

    def __init__(
        self,
        cam_cfg,
        reader,
        coordinator,
        db_writer,
        db_path=None,
        capacity_limit=50,
        target_fps=15,
        inference_device="auto",
        half_precision=True,
        shared_engine=None,
        shared_face_recognizer=None,
    ):
        self.cfg = dict(cam_cfg)
        self.camera_id = self.cfg["id"]
        self.camera_name = self.cfg["name"]
        self.reader = reader
        self.target_fps = max(1, int(target_fps))
        self.frame_store = FrameStore()

        self.tracker = OccupancyTracker(
            db_path=db_path,
            capacity_limit=capacity_limit,
            camera_id=self.camera_id,
            camera_name=self.camera_name,
            role=self.cfg.get("role", "entry_exit"),
            direction_mode=self.cfg.get("direction_mode", "bidirectional"),
            entry_line_ratio=self.cfg.get("entry_line_ratio"),
            exit_line_ratio=self.cfg.get("exit_line_ratio"),
            hysteresis_ratio=self.cfg.get("hysteresis_ratio"),
            min_displacement_ratio=self.cfg.get("min_displacement_ratio"),
            device=inference_device,
            half_precision=half_precision,
            coordinator=coordinator,
            db_writer=db_writer,
            flow_counting_enabled=cam_cfg.get("flow_counting_enabled"),
            shared_engine=shared_engine,
            shared_face_recognizer=shared_face_recognizer,
        )

        self._stop_event = threading.Event()
        self._thread = None
        self._last_seq = 0
        self.dropped_frames = 0
        self.processed_frames = 0
        self._inf_ms_samples = deque(maxlen=30)
        self._fps_times = deque(maxlen=30)

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"CameraPipeline-{self.camera_id}", daemon=True
        )
        self._thread.start()

    def stop(self, timeout=3.0):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        if hasattr(self.tracker, "shutdown"):
            try:
                self.tracker.shutdown(timeout=min(2.0, float(timeout)))
            except Exception:
                log.warning("Tracker shutdown warning on camera '%s'", self.camera_id, exc_info=True)

    def reload_face_model(self):
        if hasattr(self.tracker, "refresh_face_gallery"):
            self.tracker.refresh_face_gallery()
        else:
            self.tracker._init_face_recognizer()

    def set_flow_counting_enabled(self, enabled):
        self.tracker.set_flow_counting_enabled(enabled)

    def set_detection_targeting(
        self,
        target_mode=None,
        yolo_conf=None,
        min_box_area_pct=None,
        similarity_threshold=None,
    ):
        self.tracker.set_detection_targeting(
            target_mode=target_mode,
            yolo_conf=yolo_conf,
            min_box_area_pct=min_box_area_pct,
            similarity_threshold=similarity_threshold,
        )

    def _run(self):
        period = 1.0 / float(self.target_fps)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            frame, seq, _ = self.reader.get_latest_frame()
            if frame is None or seq == self._last_seq:
                self._stop_event.wait(0.015)
                continue

            if self._last_seq > 0 and seq > (self._last_seq + 1):
                self.dropped_frames += (seq - self._last_seq - 1)
            self._last_seq = seq

            need_overlay = self.frame_store.is_viewer_active() or self.processed_frames == 0
            try:
                t_inf0 = time.perf_counter()
                annotated, _ = self.tracker.process_frame(frame, annotate=need_overlay)
                inf_ms = (time.perf_counter() - t_inf0) * 1000.0
                self._inf_ms_samples.append(inf_ms)
                self.processed_frames += 1
                self._fps_times.append(time.time())
                self.frame_store.publish(
                    seq=seq,
                    raw_frame=frame,
                    annotated_frame=annotated if need_overlay else None,
                )
            except Exception as exc:
                log.exception("Pipeline error on camera '%s': %s", self.camera_id, exc)

            elapsed = time.perf_counter() - t0
            sleep_for = period - elapsed
            if sleep_for > 0:
                self._stop_event.wait(sleep_for)

    def get_status(self):
        reader_status = self.reader.get_status()
        avg_ms = (
            round(sum(self._inf_ms_samples) / len(self._inf_ms_samples), 2)
            if self._inf_ms_samples
            else 0.0
        )
        proc_fps = 0.0
        if len(self._fps_times) >= 2:
            span = self._fps_times[-1] - self._fps_times[0]
            if span > 0:
                proc_fps = round((len(self._fps_times) - 1) / span, 1)

        reader_status.update({
            "role": self.cfg.get("role", "entry_exit"),
            "direction_mode": self.cfg.get("direction_mode", "bidirectional"),
            "pipeline_fps": proc_fps,
            "inference_ms": avg_ms,
            "dropped_frames": self.dropped_frames,
            "processed_frames": self.processed_frames,
            "device": self.tracker.engine.device,
            "half": self.tracker.engine.half,
            "recognition_backend": (
                self.tracker.staged_recognizer.active_backend
                if self.tracker.staged_recognizer
                else "disabled"
            ),
        })
        return reader_status
