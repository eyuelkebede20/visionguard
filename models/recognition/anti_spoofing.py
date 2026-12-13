"""
Heuristic Spoof-Resistance Check (NOT Certified PAD / Liveness Detection)
=======================================================================
Advisory heuristic spoof-resistance filter that scores face crops and track
motion history using classical image-processing signals:
1. Laplacian sharpness & high-frequency FFT texture ratio
2. Screen glare / specular clipping ratio in HSV color space
3. Multi-frame micro-motion consistency across tracked bounding boxes

IMPORTANT: This module is a lightweight heuristic spoof-resistance check and is
NOT certified Presentation Attack Detection (PAD) or ISO/IEC 30107 biometric
liveness detection. High-quality glare-free printed photos or controlled screen
replays may pass these heuristics; do not rely on it alone for security-critical
or unattended access-control decisions.
"""

import cv2
import numpy as np


def check_face_liveness(
    bgr_crop,
    motion_history=None,
    min_laplacian_var=25.0,
    max_glare_ratio=0.35,
    min_high_freq_ratio=0.08,
):
    """
    Run heuristic spoof-resistance checks (sharpness, FFT frequency ratio, HSV glare,
    and track micro-motion) on a detected person/face crop.

    Note: This is an advisory heuristic spoof-resistance check and NOT certified
    PAD/liveness detection.

    Returns (is_live: bool, liveness_score: float [0-1], reason: str).
    """
    if bgr_crop is None or getattr(bgr_crop, "size", 0) == 0:
        return False, 0.0, "Empty crop"

    h, w = bgr_crop.shape[:2]
    if min(h, w) < 24:
        return False, 0.0, "Crop too small for liveness analysis"

    resized = cv2.resize(bgr_crop, (128, 128))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # 1. Texture / Print-blur sharpness check
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_score = min(1.0, lap_var / 120.0)

    # 2. Frequency-domain detail ratio (detects low-detail prints & moire/blur replays)
    f_shift = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    mag = np.abs(f_shift)
    cy, cx = 64, 64
    yy, xx = np.ogrid[:128, :128]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    total_energy = float(np.sum(mag)) + 1e-6
    high_freq_energy = float(np.sum(mag[dist >= 18.0]))
    high_freq_ratio = high_freq_energy / total_energy
    freq_score = min(1.0, high_freq_ratio / 0.35)

    # 3. Screen glare / over-saturated specular reflection check
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    v_chan = hsv[:, :, 2]
    s_chan = hsv[:, :, 1]
    glare_mask = (v_chan >= 245) & (s_chan <= 35)
    glare_ratio = float(np.mean(glare_mask))
    glare_score = max(0.0, 1.0 - (glare_ratio / max(max_glare_ratio, 0.01)))

    # 4. Multi-frame micro-motion check when >= 4 track positions exist
    motion_score = 0.75
    if motion_history is not None and len(motion_history) >= 4:
        pts = np.array(list(motion_history)[-6:], dtype=np.float32)
        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        avg_step = float(np.mean(diffs))
        if avg_step < 0.05:
            # Perfectly frozen static photo mounted in front of lens
            motion_score = 0.25
        else:
            motion_score = min(1.0, 0.65 + (avg_step / 10.0))

    combined_score = round(
        0.35 * sharpness_score + 0.30 * freq_score + 0.20 * glare_score + 0.15 * motion_score,
        3,
    )

    reasons = []
    if lap_var < min_laplacian_var:
        reasons.append(f"low texture sharpness ({lap_var:.1f})")
    if high_freq_ratio < min_high_freq_ratio:
        reasons.append(f"flat frequency profile ({high_freq_ratio:.3f})")
    if glare_ratio > max_glare_ratio:
        reasons.append(f"screen glare detected ({glare_ratio:.2f})")
    if motion_history is not None and len(motion_history) >= 6 and motion_score <= 0.25:
        reasons.append("static non-moving presentation")

    if reasons and combined_score < 0.45:
        return False, combined_score, "; ".join(reasons)

    if glare_ratio > max_glare_ratio:
        return False, combined_score, f"excessive screen glare ({glare_ratio:.2f})"

    return True, combined_score, "Live subject verified"
