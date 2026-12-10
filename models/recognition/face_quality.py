"""
Face Enrollment Quality Validation
==================================
Validates uploaded face images before enrollment into the biometric dataset:
- Valid image decoding and minimum frame resolution
- Exposure / brightness bounds on raw grayscale
- Exactly one clear front-facing face detected (with CLAHE + padded portrait fallback)
- Minimum face bounding-box dimensions
- Sharpness / focus via Laplacian variance on raw face ROI
"""

import cv2
import numpy as np

_DEFAULT_CASCADE = None
_ALT2_CASCADE = None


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


def _detect_faces_robust(gray_raw, min_face_dim):
    """Detect faces using CLAHE-enhanced grayscale with padded-crop and alt2 fallbacks."""
    enhanced = gray_raw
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

    faces, pad = _detect_faces_robust(gray, min_face_dim)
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
