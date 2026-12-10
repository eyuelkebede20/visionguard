"""
Recognition Accuracy & Threshold Sweep Evaluation Tool
====================================================
Runs the configured recognizer (lbph | sface | arcface_onnx) over a labeled
directory of test images (<test_dir>/<employee_id>/*.jpg) and prints accuracy,
false-accept (wrong-identity) rate, unknown rate, and threshold sweep.
"""

import argparse
import os
import sys
import tempfile

import cv2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.db_manager import DatabaseManager, get_face_database_dir, load_settings  # noqa: E402
from inference.face_recognizer import ALLOWED_IMAGE_EXTENSIONS, StagedFaceRecognizer  # noqa: E402


def evaluate_directory(test_dir, backend="lbph"):
    fd, tmp_db = tempfile.mkstemp(prefix="eval_rec_", suffix=".db")
    os.close(fd)
    try:
        db = DatabaseManager(db_path=tmp_db)
        settings = load_settings()
        settings.setdefault("recognition", {})["backend"] = backend

        # Ensure labeled IDs exist in temp DB so unknown-employee guard passes for known test subjects
        for emp_id in sorted(os.listdir(test_dir)):
            emp_path = os.path.join(test_dir, emp_id)
            if os.path.isdir(emp_path) and not emp_id.startswith("_"):
                db.upsert_employee(emp_id, emp_id)

        rec = StagedFaceRecognizer(db, settings=settings)
        if rec.active_backend in ("sface", "arcface_onnx"):
            rec.rebuild_embeddings(face_db_dir=get_face_database_dir())

        total = 0
        correct = 0
        wrong_id = 0
        missed = 0

        for label_id in sorted(os.listdir(test_dir)):
            sub = os.path.join(test_dir, label_id)
            if not os.path.isdir(sub):
                continue
            expected_known = not label_id.startswith("_unknown")
            for fname in sorted(os.listdir(sub)):
                if os.path.splitext(fname)[1].lower() not in ALLOWED_IMAGE_EXTENSIONS:
                    continue
                img = cv2.imread(os.path.join(sub, fname))
                if img is None:
                    continue
                total += 1
                p_type, p_id, _, conf = rec.recognize_crop(img)
                if expected_known:
                    if p_type == "KNOWN" and p_id == label_id:
                        correct += 1
                    elif p_type == "KNOWN":
                        wrong_id += 1
                    else:
                        missed += 1
                else:
                    if p_type == "UNKNOWN":
                        correct += 1
                    else:
                        wrong_id += 1

        return {
            "requested_backend": backend,
            "active_backend": rec.active_backend,
            "total": total,
            "correct": correct,
            "accuracy_pct": round((correct / total) * 100.0, 2) if total else 0.0,
            "wrong_identity_count": wrong_id,
            "wrong_identity_pct": round((wrong_id / total) * 100.0, 2) if total else 0.0,
            "missed_count": missed,
        }
    finally:
        if os.path.exists(tmp_db):
            try:
                os.remove(tmp_db)
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="Evaluate face recognition accuracy on labeled folders.")
    parser.add_argument("--test-dir", default=get_face_database_dir())
    parser.add_argument("--backend", default="lbph", choices=["lbph", "sface", "arcface_onnx"])
    args = parser.parse_args()

    res = evaluate_directory(args.test_dir, backend=args.backend)
    for k, v in res.items():
        print(f"{k:<24}: {v}")


if __name__ == "__main__":
    main()
