import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime

import cv2
import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from database.db_manager import (
    DatabaseManager,
    DuplicatePersonError,
    get_face_database_dir,
    get_face_trainer_path,
    get_label_map_path,
)
from models.recognition.face_quality import evaluate_face_image_quality
from models.recognition.train_model import train_face_model


def _load_biometric_checker(trainer_path=None, label_map_path=None):
    """Load LBPH recognizer, label_map, and Haar cascade if a trained model exists."""
    t_path = trainer_path or get_face_trainer_path()
    lm_path = label_map_path or get_label_map_path()
    if not (hasattr(cv2, "face") and os.path.exists(t_path) and os.path.exists(lm_path)):
        return None, {}, None
    try:
        rec = cv2.face.LBPHFaceRecognizer_create()
        rec.read(t_path)
        with open(lm_path, "r", encoding="utf-8") as f:
            lmap = {str(k): str(v) for k, v in json.load(f).items()}
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        return rec, lmap, cascade
    except Exception:
        return None, {}, None


def detect_duplicate_face_identity(
    frame,
    target_employee_id,
    recognizer=None,
    label_map=None,
    face_cascade=None,
    threshold=105.0,
):
    """
    Check if a captured face already belongs to a different registered employee ID.
    Returns (existing_employee_id, confidence) if a duplicate identity is detected, else (None, None).
    """
    if recognizer is None or face_cascade is None or not label_map:
        return None, None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if float(np.mean(gray)) < 75.0:
        inv_gamma = 1.0 / 1.6
        lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
        gray = cv2.LUT(gray, lut)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    proc = clahe.apply(gray)

    faces = face_cascade.detectMultiScale(proc, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
    rois = [clahe.apply(cv2.resize(proc[fy:fy + fh, fx:fx + fw], (200, 200))) for (fx, fy, fw, fh) in faces]
    if not rois:
        rois = [clahe.apply(cv2.resize(proc, (200, 200)))]

    target_norm = str(target_employee_id or "").strip().lower()
    for roi in rois:
        label, conf = recognizer.predict(roi)
        matched_id = label_map.get(str(label))
        if matched_id and matched_id.strip().lower() != target_norm and float(conf) < float(threshold):
            return matched_id, float(conf)
    return None, None


def capture_faces_for_employee(
    employee_id=None,
    max_images=20,
    camera_index=0,
    face_db_dir=None,
    db_path=None,
    auto_capture=False,
    capture_interval_sec=0.45,
):
    """
    Capture up to max_images face frames.
    - When auto_capture=True, automatically captures frames whenever a clear single face passes
      evaluate_face_image_quality() without pressing SPACE.
    - When employee_id is omitted, captures into a temporary folder and prompts for the person's
      Full Name, Department, and Position at the end, then registers & trains the model.
    """
    db = DatabaseManager(db_path=db_path)
    face_root = face_db_dir or get_face_database_dir()
    canonical_id = None
    staging_dir = None

    if employee_id and str(employee_id).strip():
        clean_id = str(employee_id).strip()
        emp = db.get_employee(clean_id)
        if not emp:
            raise ValueError(
                f"Employee ID '{clean_id}' is not registered in database. Register employee first or omit --employee-id."
            )
        canonical_id = emp["employee_id"]
        save_folder = os.path.join(face_root, canonical_id)
    else:
        staging_dir = os.path.join(APP_DIR, "config", "temp", f"cli_capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        save_folder = staging_dir

    os.makedirs(save_folder, exist_ok=True)
    rec, lmap, cascade = _load_biometric_checker()

    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        print(f"Cannot open webcam (index {camera_index}).")
        return 0, save_folder

    count = 0
    last_capture_ts = 0.0
    status_hint = "Align face in frame..." if auto_capture else "Press SPACE to capture, ESC to finish"

    try:
        while count < max_images:
            ret, frame = camera.read()
            if not ret or frame is None:
                break

            display = frame.copy()
            now_ts = time.time()

            if auto_capture and (now_ts - last_capture_ts) >= capture_interval_sec:
                ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok_enc:
                    q_ok, q_info = evaluate_face_image_quality(buf.tobytes())
                    if q_ok:
                        dup_id, dup_conf = detect_duplicate_face_identity(
                            frame, canonical_id or "", recognizer=rec, label_map=lmap, face_cascade=cascade
                        )
                        if dup_id and not canonical_id:
                            status_hint = f"Matches existing {dup_id} (conf={dup_conf:.1f})"
                        else:
                            count += 1
                            last_capture_ts = now_ts
                            filename = os.path.join(save_folder, f"face_{count:02d}.jpg")
                            cv2.imwrite(filename, frame)
                            fx, fy, fw, fh = q_info["face_box"]
                            cv2.rectangle(display, (fx, fy), (fx + fw, fy + fh), (16, 185, 129), 2)
                            status_hint = f"Auto-captured {count}/{max_images}"
                            print(f"Saved: {filename}")
                    else:
                        status_hint = q_info.get("reason", "Adjust face position")

            banner = f"{'AUTO ' if auto_capture else ''}CAPTURE ({canonical_id or 'NEW PERSON'}) [{count}/{max_images}]"
            cv2.putText(display, banner, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (16, 185, 129), 2)
            cv2.putText(display, status_hint[:68], (16, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imshow("VisionGuard AI - Face Capture", display)

            key = cv2.waitKey(1) & 0xFF
            if key == 32 and not auto_capture:
                dup_id, dup_conf = detect_duplicate_face_identity(
                    frame, canonical_id or "", recognizer=rec, label_map=lmap, face_cascade=cascade
                )
                if dup_id and canonical_id:
                    print(
                        f"WARNING: Face matches existing employee '{dup_id}' (conf={dup_conf:.2f}). "
                        f"Update {dup_id} instead of enrolling a duplicate employee."
                    )
                    continue
                count += 1
                filename = os.path.join(save_folder, f"face{count}.jpg")
                cv2.imwrite(filename, frame)
                print(f"Saved: {filename}")

            if key == 27:  # ESC
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    if staging_dir and count > 0:
        print("\n=== Face Capture Complete — Assign Person Details ===")
        name = input("Enter Full Name (leave blank to cancel): ").strip()
        if not name:
            shutil.rmtree(staging_dir, ignore_errors=True)
            print("Enrollment cancelled; temporary captures removed.")
            return 0, None
        dept = input("Department (optional): ").strip()
        pos = input("Position (optional): ").strip()
        try:
            created = db.register_employee(name=name, department=dept, position=pos)
            canonical_id = created["employee_id"]
            final_folder = os.path.join(face_root, canonical_id)
            os.makedirs(final_folder, exist_ok=True)
            for fn in sorted(os.listdir(staging_dir)):
                shutil.move(os.path.join(staging_dir, fn), os.path.join(final_folder, fn))
            shutil.rmtree(staging_dir, ignore_errors=True)
            save_folder = final_folder
            ok, msg = train_face_model(dataset_path=face_root)
            print(f"Enrolled {created['name']} ({canonical_id}) with {count} image(s). Retrain={ok}: {msg}")
        except (DuplicatePersonError, ValueError) as exc:
            shutil.rmtree(staging_dir, ignore_errors=True)
            print(f"Enrollment aborted: {exc}")
            return 0, None
    elif staging_dir:
        shutil.rmtree(staging_dir, ignore_errors=True)

    print(f"Face Capture Complete ({count} images saved to {save_folder})")
    return count, save_folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture employee face samples (manual or automatic).")
    parser.add_argument("--employee-id", default=None, help="Existing employee ID (omit to set name at the end)")
    parser.add_argument("--count", type=int, default=10, help="Number of images to capture")
    parser.add_argument("--auto", action="store_true", help="Automatically capture quality-verified face frames")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    args = parser.parse_args()

    capture_faces_for_employee(
        employee_id=args.employee_id,
        max_images=args.count,
        camera_index=args.camera,
        auto_capture=args.auto,
    )
