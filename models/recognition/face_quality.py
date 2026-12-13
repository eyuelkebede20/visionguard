"""
Face Enrollment Quality Validation
==================================
Validates uploaded face images before enrollment into the biometric dataset:
- Valid image decoding and minimum frame resolution
- Exposure / brightness bounds on raw grayscale
- Exactly one clear front-facing face detected (preferring YuNet ONNX with Haar cascade fallback)
- Minimum face bounding-box dimensions
- Sharpness / focus via Laplacian variance on raw face ROI
"""

import logging
import os
import threading

import cv2
import numpy as np

log = logging.getLogger("visionguard.face_quality")

_DEFAULT_CASCADE = None
_ALT2_CASCADE = None
_YUNET_DETECTOR = None
_YUNET_LOCK = threading.RLock()
_YUNET_INPUT_SIZE = 320
_YUNET_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models",
    "onnx",
    "face_detection_yunet_2023mar.onnx",
)


def _get_yunet():
    """Return cached OpenCV YuNet detector when available on disk, else None."""
    global _YUNET_DETECTOR
    if not hasattr(cv2, "FaceDetectorYN") or not os.path.isfile(_YUNET_MODEL_PATH):
        return None
    with _YUNET_LOCK:
        if _YUNET_DETECTOR is None:
            try:
                _YUNET_DETECTOR = cv2.FaceDetectorYN.create(
                    _YUNET_MODEL_PATH,
                    "",
                    (_YUNET_INPUT_SIZE, _YUNET_INPUT_SIZE),
                    0.55,
                    0.3,
                    5000,
                )
            except Exception as exc:
                log.warning("YuNet quality detector init failed; falling back to Haar: %s", exc)
                return None
        return _YUNET_DETECTOR


def _yunet_detect_boxes(bgr_img, min_face_dim):
    """Detect face boxes [(x, y, w, h), ...] using YuNet on a fixed 320x320 letterboxed canvas."""
    detector = _get_yunet()
    if detector is None or bgr_img is None or getattr(bgr_img, "size", 0) == 0:
        return []
    h, w = bgr_img.shape[:2]
    if h < 20 or w < 20:
        return []

    target = _YUNET_INPUT_SIZE
    scale = min(float(target) / float(w), float(target) / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(bgr_img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)
    ox = (target - nw) // 2
    oy = (target - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized

    try:
        with _YUNET_LOCK:
            _, raw_faces = detector.detect(canvas)
    except cv2.error as exc:
        log.warning("YuNet quality detection error (w=%s, h=%s): %s", w, h, exc)
        return []

    if raw_faces is None or len(raw_faces) == 0:
        return []

    min_noise_dim = max(12, int(min_face_dim) // 2)
    boxes = []
    for row in raw_faces:
        fx = max(0, int(round((float(row[0]) - ox) / scale)))
        fy = max(0, int(round((float(row[1]) - oy) / scale)))
        fw = int(round(float(row[2]) / scale))
        fh = int(round(float(row[3]) / scale))
        if fw >= min_noise_dim and fh >= min_noise_dim:
            # YuNet returns a tight inner-face box; expand slightly to match full-face ROI bounds
            px = int(round(fw * 0.15))
            py = int(round(fh * 0.10))
            ex1 = max(0, fx - px)
            ey1 = max(0, fy - py)
            ex2 = min(w, fx + fw + px)
            ey2 = min(h, fy + fh + py)
            boxes.append((ex1, ey1, ex2 - ex1, ey2 - ey1))
    return boxes


def _get_cascades():
    global _DEFAULT_CASCADE, _ALT2_CASCADE
    if _DEFAULT_CASCADE is None:
        _DEFAULT_CASCADE = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    if _ALT2_CASCADE is None:
        _ALT2_CASCADE = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
        )
    return _DEFAULT_CASCADE, _ALT2_CASCADE


def _detect_faces_robust(gray_raw, min_face_dim, bgr_img=None):
    """
    Detect faces preferring OpenCV YuNet ONNX (when available) for face counting/boxes,
    falling back cleanly to CLAHE-enhanced Haar cascades with padded portrait fallback.
    """
    if bgr_img is None:
        if getattr(gray_raw, "ndim", 2) == 3:
            bgr_img = gray_raw
            gray_for_haar = cv2.cvtColor(gray_raw, cv2.COLOR_BGR2GRAY)
        else:
            bgr_img = cv2.cvtColor(gray_raw, cv2.COLOR_GRAY2BGR)
            gray_for_haar = gray_raw
    else:
        gray_for_haar = gray_raw

    # 1. Preferred YuNet ONNX face detector
    if bgr_img is not None and getattr(bgr_img, "size", 0) > 0:
        yunet_faces = _yunet_detect_boxes(bgr_img, min_face_dim)
        if yunet_faces:
            return yunet_faces, 0
        pad = max(36, int(min(bgr_img.shape[:2]) * 0.25))
        padded_bgr = cv2.copyMakeBorder(bgr_img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        yunet_padded = _yunet_detect_boxes(padded_bgr, min_face_dim)
        if yunet_padded:
            return yunet_padded, pad

    # 2. Haar cascade fallback (when YuNet is unavailable or edge-case misses)
    enhanced = gray_for_haar
    if float(np.mean(enhanced)) < 75.0:
        inv_gamma = 1.0 / 1.6
        lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
        enhanced = cv2.LUT(enhanced, lut)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(enhanced)

    default_c, alt2_c = _get_cascades()
    min_sz = (int(min_face_dim), int(min_face_dim))

    for cascade in (default_c, alt2_c):
        if cascade is None or cascade.empty():
            continue
        faces = cascade.detectMultiScale(enhanced, scaleFactor=1.1, minNeighbors=3, minSize=min_sz)
        if len(faces) > 0:
            return faces, 0

    # Fallback for tightly cropped portrait photos
    pad = max(36, int(min(enhanced.shape[:2]) * 0.25))
    padded = cv2.copyMakeBorder(enhanced, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    for cascade in (default_c, alt2_c):
        if cascade is None or cascade.empty():
            continue
        faces = cascade.detectMultiScale(padded, scaleFactor=1.1, minNeighbors=3, minSize=min_sz)
        if len(faces) > 0:
            return faces, pad

    return (), 0


def evaluate_face_image_quality(
    image_bytes,
    min_image_dim=120,
    min_face_dim=48,
    min_blur_variance=30.0,
    min_luma=15.0,
    max_luma=235.0,
):
    """
    Inspect raw image bytes for biometric enrollment suitability.

    Returns (passed: bool, details: dict) where details contains 'reason' and metrics.
    """
    if not image_bytes:
        return False, {"reason": "Empty image file."}

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return False, {"reason": "Unreadable or corrupted image file."}

    h, w = bgr.shape[:2]
    if min(h, w) < int(min_image_dim):
        return False, {
            "reason": f"Image resolution too low ({w}x{h}; minimum {min_image_dim}x{min_image_dim}px)."
        }

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    frame_luma = float(np.mean(gray))
    if frame_luma < float(min_luma) or frame_luma > float(max_luma):
        return False, {
            "reason": f"Poor lighting/exposure (brightness={frame_luma:.1f}; expected {min_luma:.0f}-{max_luma:.0f}).",
            "brightness": round(frame_luma, 2),
        }

    faces, pad = _detect_faces_robust(gray, min_face_dim, bgr_img=bgr)
    if len(faces) == 0:
        return False, {
            "reason": "No clear front-facing face detected (minimum 48x48px face required)."
        }
    if len(faces) > 1:
        return False, {
            "reason": f"Multiple faces detected ({len(faces)}); upload single-person photos only."
        }

    fx, fy, fw, fh = [int(v) for v in faces[0]]
    fx = max(0, fx - pad)
    fy = max(0, fy - pad)
    fw = min(w - fx, fw)
    fh = min(h - fy, fh)
    if min(fw, fh) < int(min_face_dim):
        return False, {
            "reason": f"Detected face too small ({fw}x{fh}px; minimum {min_face_dim}px)."
        }

    face_roi = gray[fy : fy + fh, fx : fx + fw]
    blur_var = float(cv2.Laplacian(face_roi, cv2.CV_64F).var())
    face_luma = float(np.mean(face_roi))

    if blur_var < float(min_blur_variance):
        return False, {
            "reason": f"Image too blurry (sharpness={blur_var:.1f} < {min_blur_variance:.1f}).",
            "sharpness": round(blur_var, 2),
            "brightness": round(face_luma, 2),
        }

    if face_luma < float(min_luma) or face_luma > float(max_luma):
        return False, {
            "reason": f"Poor face lighting/exposure (brightness={face_luma:.1f}; expected {min_luma:.0f}-{max_luma:.0f}).",
            "sharpness": round(blur_var, 2),
            "brightness": round(face_luma, 2),
        }

    return True, {
        "reason": "OK",
        "face_box": (fx, fy, fw, fh),
        "sharpness": round(blur_var, 2),
        "brightness": round(face_luma, 2),
        "resolution": f"{w}x{h}",
    }
