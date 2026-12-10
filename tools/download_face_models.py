"""
Download & Verify OpenCV Zoo YuNet + SFace ONNX Models
======================================================
Fetches official permissive ONNX face detection (YuNet) and face embedding
(SFace) weights into models/onnx/ and verifies OpenCV loads both cleanly.
"""

import os
import sys
import urllib.request

import cv2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ONNX_DIR = os.path.join(PROJECT_ROOT, "models", "onnx")

MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}


def download_and_verify(target_dir=ONNX_DIR):
    os.makedirs(target_dir, exist_ok=True)
    for fname, url in MODELS.items():
        dest = os.path.join(target_dir, fname)
        if os.path.isfile(dest) and os.path.getsize(dest) > 50_000:
            print(f"[OK] Present: {dest} ({os.path.getsize(dest)} bytes)")
            continue
        tmp = dest + ".part"
        print(f"[DOWNLOAD] {fname} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "VisionGuardAI/3.1"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp, dest)
        print(f"[OK] Saved: {dest} ({os.path.getsize(dest)} bytes)")

    yunet_path = os.path.join(target_dir, "face_detection_yunet_2023mar.onnx")
    sface_path = os.path.join(target_dir, "face_recognition_sface_2021dec.onnx")
    det = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), 0.55, 0.3, 5000)
    rec = cv2.FaceRecognizerSF.create(sface_path, "")
    if det is None or rec is None:
        raise RuntimeError("Failed to initialize OpenCV FaceDetectorYN / FaceRecognizerSF.")
    print("[VERIFIED] OpenCV YuNet + SFace loaded cleanly.")
    return True


if __name__ == "__main__":
    try:
        download_and_verify()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
