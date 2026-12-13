"""
Deprecated Standalone Real-Time Face Recognition CLI Helper
===========================================================
This legacy entrypoint previously ran an independent LBPH + raw-SQL loop.
It is now a deprecated wrapper that delegates to `StagedFaceRecognizer` and
`DatabaseManager` without top-level side effects on import.

Prefer running the full application via `wsgi.py` (web console) or `main.py`
(desktop application).
"""

import argparse
import logging
import os
import sys
import warnings

import cv2

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from database.db_manager import DatabaseManager, load_settings  # noqa: E402
from inference.face_recognizer import StagedFaceRecognizer  # noqa: E402

log = logging.getLogger("visionguard.recognition.legacy_cli")

_DEPRECATION_MSG = (
    "models.recognition.real_time_recognition is deprecated and will be removed in a future release; "
    "use wsgi.py (Flask web console) or main.py (desktop console) instead."
)


def run_deprecated_realtime_loop(camera_source=0, backend=None, settings=None, mark_attendance_fn=None):
    """
    Deprecated CLI helper delegating recognition to `StagedFaceRecognizer` + `DatabaseManager`.
    """
    warnings.warn(_DEPRECATION_MSG, DeprecationWarning, stacklevel=2)
    log.warning(_DEPRECATION_MSG)

    cfg = settings if settings is not None else load_settings()
    if backend:
        cfg.setdefault("recognition", {})["backend"] = backend

    db = DatabaseManager()
    recognizer = StagedFaceRecognizer(db, settings=cfg)
    recorded = set()

    camera = cv2.VideoCapture(camera_source)
    if not camera.isOpened():
        log.error("Cannot open camera source %r", camera_source)
        return 1

    try:
        while True:
            ret, frame = camera.read()
            if not ret or frame is None:
                break

            res = recognizer.recognize_crop_detailed(frame)
            p_type = res["person_type"]
            p_id = res["person_id"]
            p_name = res["person_name"]
            score = res["score"]

            if p_type == "KNOWN" and p_id not in recorded:
                if mark_attendance_fn is not None:
                    mark_attendance_fn(p_id)
                elif hasattr(db, "mark_attendance"):
                    db.mark_attendance(p_id)
                recorded.add(p_id)

            color = (0, 255, 0) if p_type == "KNOWN" else (0, 165, 255) if p_type == "UNCERTAIN" else (0, 0, 255)
            label = f"{p_id} | {p_name}" if p_type in ("KNOWN", "UNCERTAIN") else "Unknown"
            cv2.putText(frame, f"{label} ({res['backend']}: {score:.2f})", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.imshow("VisionGuard AI (Deprecated CLI)", frame)

            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


def main():
    parser = argparse.ArgumentParser(description="Deprecated standalone recognition CLI (use wsgi.py or main.py).")
    parser.add_argument("--camera", default="0", help="Camera index or stream URL (default: 0)")
    parser.add_argument("--backend", default=None, choices=["lbph", "sface", "arcface_onnx"])
    args = parser.parse_args()
    source = int(args.camera) if args.camera.isdigit() else args.camera
    raise SystemExit(run_deprecated_realtime_loop(camera_source=source, backend=args.backend))


if __name__ == "__main__":
    main()
