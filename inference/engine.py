"""Ultralytics YOLO inference wrapper with device selection, warmup, and OOM fallback."""

import logging
import threading

import numpy as np

from inference.device import resolve_device

log = logging.getLogger("visionguard.inference")


def _is_oom_error(exc):
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg or "cublas_status_alloc_failed" in msg


class InferenceEngine:
    """
    Manages a YOLO model instance with resolved CUDA/CPU device, FP16 support,
    warmup, and graceful CUDA OOM recovery (lowering imgsz once, then CPU fallback).
    """

    def __init__(self, model_path="yolov8n.pt", device="auto", half=True, imgsz=480, conf=0.35, iou=0.50):
        from ultralytics import YOLO

        self.model_path = model_path
        self.requested_device = device
        self.device, self.half = resolve_device(device, half=half)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self._lock = threading.Lock()
        self.model = YOLO(self.model_path)
        self.oom_fallbacks = 0
        self._trackers_by_key = {}
        self._use_quantize_arg = self._detect_quantize_support()

    @staticmethod
    def _detect_quantize_support():
        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT

            return "quantize" in DEFAULT_CFG_DICT
        except Exception:
            log.debug("Failed to probe Ultralytics quantize support", exc_info=True)
            return False

    def _precision_kwargs(self, use_half):
        if self._use_quantize_arg:
            return {"quantize": "fp16"} if use_half else {}
        return {"half": bool(use_half)}

    def _step_down_imgsz(self, current):
        if current > 480:
            return 480
        if current > 320:
            return 320
        return current

    def _clear_cuda_cache(self):
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            log.debug("CUDA cache clear skipped", exc_info=True)

    def warmup(self, width=640, height=480):
        """Run one dummy tracked inference so weights/CUDA kernels initialize upfront.

        The first CUDA call can take tens of seconds; without this it stalls the first live frames.
        """
        dummy = np.zeros((int(height), int(width), 3), dtype=np.uint8)
        result = self.track(dummy, tracker_key="__warmup__")
        self._trackers_by_key.pop("__warmup__", None)
        return result

    def _run_with_oom_fallback(self, fn, imgsz):
        active_imgsz = int(imgsz)
        try:
            return fn(self.device, self.half, active_imgsz)
        except Exception as exc:
            if not (self.device != "cpu" and _is_oom_error(exc)):
                raise

            self.oom_fallbacks += 1
            self._clear_cuda_cache()
            smaller = self._step_down_imgsz(active_imgsz)
            if smaller < active_imgsz:
                log.warning(
                    "CUDA OOM at imgsz=%d; stepping down to imgsz=%d and retrying",
                    active_imgsz,
                    smaller,
                )
                self.imgsz = smaller
                try:
                    return fn(self.device, self.half, smaller)
                except Exception as exc2:
                    if not _is_oom_error(exc2):
                        raise

            log.error("CUDA OOM persisted; falling back to CPU for %s", self.model_path)
            self._clear_cuda_cache()
            self.device = "cpu"
            self.half = False
            return fn("cpu", False, smaller)

    def track(
        self,
        frame,
        conf=None,
        iou=None,
        imgsz=None,
        classes=(0,),
        tracker="bytetrack.yaml",
        persist=True,
        tracker_key=None,
    ):
        """Run person detection + ByteTrack tracking with OOM safety and optional per-camera tracker isolation."""
        eff_conf = self.conf if conf is None else float(conf)
        eff_iou = self.iou if iou is None else float(iou)
        eff_imgsz = self.imgsz if imgsz is None else int(imgsz)
        cls_list = list(classes)

        def _invoke(dev, use_half, sz):
            return self.model.track(
                source=frame,
                persist=persist,
                tracker=tracker,
                classes=cls_list,
                conf=eff_conf,
                iou=eff_iou,
                imgsz=sz,
                device=dev,
                verbose=False,
                **self._precision_kwargs(use_half),
            )

        with self._lock:
            if tracker_key is not None:
                predictor = getattr(self.model, "predictor", None)
                if predictor is not None:
                    if tracker_key in self._trackers_by_key:
                        predictor.trackers = self._trackers_by_key[tracker_key]
                    else:
                        predictor.trackers = []
                        if hasattr(predictor, "vid_path"):
                            predictor.vid_path = [""]

            res = self._run_with_oom_fallback(_invoke, eff_imgsz)

            if tracker_key is not None:
                predictor = getattr(self.model, "predictor", None)
                if predictor is not None and hasattr(predictor, "trackers"):
                    self._trackers_by_key[tracker_key] = list(predictor.trackers)
            return res

    def predict(self, source, conf=None, iou=None, imgsz=None, classes=(0,)):
        """Run detection without stateful tracking (supports single frame or batch list)."""
        eff_conf = self.conf if conf is None else float(conf)
        eff_iou = self.iou if iou is None else float(iou)
        eff_imgsz = self.imgsz if imgsz is None else int(imgsz)
        cls_list = list(classes)

        def _invoke(dev, use_half, sz):
            return self.model.predict(
                source=source,
                classes=cls_list,
                conf=eff_conf,
                iou=eff_iou,
                imgsz=sz,
                device=dev,
                verbose=False,
                **self._precision_kwargs(use_half),
            )

        with self._lock:
            return self._run_with_oom_fallback(_invoke, eff_imgsz)
