"""
GPU & CUDA Pre-Flight Verification Tool
=======================================
Checks PyTorch CUDA availability, OpenCV cv2.face readiness, downloads/loads
yolov8n.pt if missing, runs a real warmup inference on the resolved device,
and writes runtime/compute.json.
"""

import argparse
import json
import os
import sys
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2  # noqa: E402

from inference.device import get_gpu_status, resolve_device  # noqa: E402
from inference.engine import InferenceEngine  # noqa: E402


def run_gpu_check(device_pref="auto", half=True, imgsz=480, skip_warmup=False, write_json=True):
    has_cv2_face = hasattr(cv2, "face")
    has_yunet = hasattr(cv2, "FaceDetectorYN")
    has_sface = hasattr(cv2, "FaceRecognizerSF")

    device, use_half = resolve_device(device_pref, half=half)
    gpu_info = get_gpu_status(project_root=PROJECT_ROOT)

    yolo_path = os.path.join(PROJECT_ROOT, "yolov8n.pt")
    warmup_ok = False
    warmup_ms = None
    error_msg = None

    if not skip_warmup:
        import time

        try:
            engine = InferenceEngine(
                model_path=yolo_path,
                device=device,
                half=use_half,
                imgsz=int(imgsz),
            )
            t0 = time.perf_counter()
            engine.warmup(width=640, height=480)
            warmup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            device = engine.device
            use_half = engine.half
            warmup_ok = True
        except Exception as exc:
            error_msg = str(exc)

    payload = {
        "device": device,
        "half": bool(use_half),
        "torch": gpu_info.get("torch_version"),
        "cuda": gpu_info.get("cuda_version"),
        "cuda_available": bool(gpu_info.get("cuda_available")),
        "device_name": gpu_info.get("device_name"),
        "vram_total_mb": gpu_info.get("vram_total_mb"),
        "cv2_version": cv2.__version__,
        "cv2_face": has_cv2_face,
        "cv2_yunet": has_yunet,
        "cv2_sface": has_sface,
        "yolo_present": os.path.exists(yolo_path) and os.path.getsize(yolo_path) > 0,
        "warmup_ok": warmup_ok if not skip_warmup else None,
        "warmup_ms": warmup_ms,
        "error": error_msg,
        "checked_at": datetime.now().isoformat(timespec="seconds"),
    }

    if write_json:
        out_dir = os.path.join(PROJECT_ROOT, "runtime")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "compute.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    return payload


def main():
    parser = argparse.ArgumentParser(description="Verify CUDA/CPU inference and OpenCV readiness.")
    parser.add_argument("--device", default="auto", help="Preferred device: auto | cuda:0 | cpu")
    parser.add_argument("--no-half", action="store_true", help="Disable FP16 on CUDA")
    parser.add_argument("--imgsz", type=int, default=480, help="Warmup inference image size")
    parser.add_argument("--skip-warmup", action="store_true", help="Skip dummy YOLO inference warmup")
    parser.add_argument("--require-cuda", action="store_true", help="Exit 1 if CUDA is unavailable")
    args = parser.parse_args()

    res = run_gpu_check(
        device_pref=args.device,
        half=not args.no_half,
        imgsz=args.imgsz,
        skip_warmup=args.skip_warmup,
    )
    print(json.dumps(res, indent=2))
    if not res["cv2_face"]:
        print("[ERROR] cv2.face missing (opencv-contrib-python required).", file=sys.stderr)
        sys.exit(1)
    if args.require_cuda and not str(res["device"]).startswith("cuda"):
        print("[ERROR] CUDA required but resolved device is", res["device"], file=sys.stderr)
        sys.exit(1)
    if not args.skip_warmup and not res["warmup_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
