"""
Staged Face Recognition Backends (LBPH, OpenCV YuNet+SFace, ArcFace ONNX)
=========================================================================
Preserves face_quality.py, anti_spoofing.py, and multi-frame voting while
providing a unified `recognize_in_person_crop()` and embedding gallery pipeline.
"""

import json
import logging
import os
import threading
from collections import Counter
from typing import Any, Optional

import cv2
import numpy as np

from database.db_manager import get_face_database_dir, get_face_trainer_path, get_label_map_path

log = logging.getLogger("visionguard.recognition")

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_YUNET_INPUT_SIZE = 320
_EXPECTED_EMBEDDING_DIMS = {"sface": 128, "arcface_onnx": 512}
# OpenCV 5.x's new graph engine can abort natively if concurrent threads mutate/run DNN graphs together.
_OPENCV_DNN_LOCK = threading.RLock()


def _default_onnx_dir():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "onnx")


def _cosine_similarity(vec_a, vec_b):
    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class StagedFaceRecognizer:
    """
    Unified face recognizer supporting:
      - 'lbph'         (Stage A: Haar + CLAHE + OpenCV LBPH, always available fallback)
      - 'sface'        (Stage B: OpenCV YuNet + SFace ONNX, CPU, permissive license)
      - 'arcface_onnx' (Stage C: ONNX Runtime CUDA/CPU ArcFace embeddings)
    """

    def __init__(self, db, settings=None):
        self.db = db
        cfg = (settings or {}).get("recognition", {})
        self.requested_backend = str(cfg.get("backend", "lbph")).strip().lower() or "lbph"
        self.conf_threshold = float(cfg.get("confidence_threshold", 150.0))
        self.direct_fallback_threshold = float(cfg.get("direct_fallback_threshold", 105.0))
        self.clahe_clip_limit = float(cfg.get("clahe_clip_limit", 2.0))
        self.low_light_luma_threshold = float(cfg.get("low_light_luma_threshold", 75.0))

        self.similarity_threshold = float(cfg.get("similarity_threshold", 0.38))
        raw_small_thresh = cfg.get("small_gallery_similarity_threshold")
        self.small_gallery_similarity_threshold = (
            float(raw_small_thresh)
            if raw_small_thresh is not None
            else max(self.similarity_threshold, 0.50)
        )
        self.margin_threshold = float(cfg.get("margin_threshold", 0.05))
        self.onnx_dir = cfg.get("onnx_dir") or _default_onnx_dir()

        self.clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit, tileGridSize=(8, 8))
        self.active_backend = "lbph"

        # Stage A state
        self.lbph_recognizer = None
        self.face_cascade = None
        self.label_map = {}
        self._unknown_emp_warned = set()

        # Stage B / C state
        self._infer_lock = threading.RLock()
        self._yunet = None
        self._sface = None
        self._sface_ort_session = None
        self._sface_ort_input_name = None
        self._sface_ort_provider = None
        self._ort_session = None
        self._ort_input_name = None
        self._ort_provider = None
        self.execution_provider = "CPU"
        self._gallery = {}  # employee_id -> list[np.ndarray]
        self._gallery_matrix = None  # pre-stacked (M, d) float32 unit vectors
        self._gallery_emp_ids = []  # employee_id per row of _gallery_matrix
        self._gallery_snapshot = (0, 0)

        self.reload()

    def reload(self):
        """Initialize the requested backend (and always load LBPH as fallback)."""
        self._init_lbph()
        self.active_backend = "lbph"
        self.execution_provider = "CPU"

        if self.requested_backend == "sface":
            if self._init_sface():
                self.active_backend = "sface"
                self.execution_provider = self._sface_ort_provider or "OpenCV CPU"
                self._load_gallery("sface")
            else:
                log.warning("Requested 'sface' backend unavailable; falling back to 'lbph'")
        elif self.requested_backend == "arcface_onnx":
            if self._init_arcface_onnx():
                self.active_backend = "arcface_onnx"
                self.execution_provider = self._ort_provider or "CPUExecutionProvider"
                self._load_gallery("arcface_onnx")
            else:
                log.warning("Requested 'arcface_onnx' backend unavailable; falling back to 'lbph'")

        return self.active_backend

    def refresh_gallery(self):
        """Reload ONLY the in-memory embedding gallery (and LBPH fallback if active) without re-creating ONNX sessions."""
        with self._infer_lock:
            if self.active_backend in ("sface", "arcface_onnx"):
                self._load_gallery(self.active_backend)
                return sum(len(v) for v in self._gallery.values())
            self._init_lbph()
            return len(self.label_map)

    # ------------------------------------------------------------------
    # Stage A: LBPH (Baseline & Fallback)
    # ------------------------------------------------------------------
    def _init_lbph(self):
        self.lbph_recognizer = None
        self.face_cascade = None
        self.label_map = {}
        try:
            if not hasattr(cv2, "face"):
                return False
            rec = cv2.face.LBPHFaceRecognizer_create()
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            trainer_path = get_face_trainer_path()
            if not os.path.exists(trainer_path):
                alt_trainer = os.path.join(base_dir, "models", "face_trainer.yml")
                trainer_path = alt_trainer if os.path.exists(alt_trainer) else None

            lm_candidates = []
            if trainer_path:
                lm_candidates.append(os.path.join(os.path.dirname(trainer_path), "label_map.json"))
            lm_candidates.extend([get_label_map_path(), os.path.join(base_dir, "models", "label_map.json")])
            for lm_path in lm_candidates:
                if lm_path and os.path.exists(lm_path):
                    try:
                        with open(lm_path, "r", encoding="utf-8") as f:
                            raw = json.load(f)
                        self.label_map = {str(k): str(v) for k, v in raw.items()}
                        break
                    except Exception:
                        log.debug("Failed reading LBPH label_map %s", lm_path, exc_info=True)

            if self.label_map and hasattr(self.db, "get_employee"):
                orphaned = [
                    f"{lbl}->{eid}"
                    for lbl, eid in sorted(self.label_map.items())
                    if self.db.get_employee(eid) is None
                ]
                if orphaned:
                    log.warning(
                        "Stale LBPH label_map entries without active employee records (%d): %s",
                        len(orphaned),
                        ", ".join(orphaned),
                    )

            if trainer_path and os.path.exists(trainer_path):
                rec.read(trainer_path)
                self.lbph_recognizer = rec
                self.face_cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
                return True
        except Exception as exc:
            log.warning("LBPH init warning: %s", exc)
        return False

    def _preprocess_gray(self, bgr_crop):
        gray_raw = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
        is_low_light = float(np.mean(gray_raw)) < self.low_light_luma_threshold
        if is_low_light:
            inv_gamma = 1.0 / 1.6
            lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
            gray_raw = cv2.LUT(gray_raw, lut)
        return self.clahe.apply(gray_raw), is_low_light

    def _resolve_lbph_label(self, label, conf, max_conf=None):
        threshold = self.conf_threshold if max_conf is None else max_conf
        if conf >= threshold:
            return None
        emp_id = self.label_map.get(str(label))
        if not emp_id:
            return None
        emp = self.db.get_employee(emp_id)
        if emp is None:
            if emp_id not in self._unknown_emp_warned:
                self._unknown_emp_warned.add(emp_id)
                log.warning("Ignoring LBPH match for non-existent employee '%s'", emp_id)
            return None
        return "KNOWN", emp_id, emp["name"], float(conf)

    def _recognize_lbph(self, crop):
        if self.lbph_recognizer is None or self.face_cascade is None:
            return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0

        crop_h, crop_w = crop.shape[:2]
        gray, is_low_light = self._preprocess_gray(crop)
        min_neighbors = 3 if is_low_light else 4
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=min_neighbors, minSize=(30, 30)
        )
        if len(faces) == 0 and min_neighbors > 3:
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30)
            )

        if len(faces) > 0:
            sorted_faces = sorted(
                faces,
                key=lambda f: (0 if (f[1] + f[3] * 0.5) <= crop_h * 0.70 else 1, -(f[2] * f[3])),
            )
            best_resolved = None
            for (fx, fy, fw, fh) in sorted_faces:
                face_roi = cv2.resize(gray[fy : fy + fh, fx : fx + fw], (200, 200))
                face_roi = self.clahe.apply(face_roi)
                label, conf = self.lbph_recognizer.predict(face_roi)
                resolved = self._resolve_lbph_label(label, conf)
                if resolved and (best_resolved is None or resolved[3] < best_resolved[3]):
                    best_resolved = resolved
            if best_resolved is not None:
                return best_resolved
        else:
            if crop_h > crop_w * 1.4:
                upper_h = min(crop_h, max(int(crop_h * 0.55), int(crop_w * 1.1)))
                fallback_gray = gray[:upper_h, :]
            else:
                fallback_gray = gray
            direct_roi = cv2.resize(fallback_gray, (200, 200))
            direct_roi = self.clahe.apply(direct_roi)
            label, conf = self.lbph_recognizer.predict(direct_roi)
            resolved = self._resolve_lbph_label(label, conf, max_conf=self.direct_fallback_threshold)
            if resolved:
                return resolved

        return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0

    # ------------------------------------------------------------------
    # Stage B: OpenCV YuNet + SFace
    # ------------------------------------------------------------------
    def _init_yunet(self):
        if not hasattr(cv2, "FaceDetectorYN"):
            return False
        det_path = os.path.join(self.onnx_dir, "face_detection_yunet_2023mar.onnx")
        if not os.path.isfile(det_path):
            return False
        try:
            with _OPENCV_DNN_LOCK:
                self._yunet = cv2.FaceDetectorYN.create(
                    det_path, "", (_YUNET_INPUT_SIZE, _YUNET_INPUT_SIZE), 0.55, 0.3, 5000
                )
            return True
        except Exception as exc:
            log.warning("YuNet init failed: %s", exc)
            self._yunet = None
            return False

    def _create_ort_cuda_session(self, onnx_path):
        """Initialize an ONNX Runtime session preferring CUDAExecutionProvider when available."""
        try:
            try:
                import torch  # noqa: F401
            except Exception:
                log.debug("Optional torch preload skipped", exc_info=True)
            import onnxruntime as ort

            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    log.debug("ONNX Runtime DLL preload skipped", exc_info=True)

            sess_opts = ort.SessionOptions()
            sess_opts.log_severity_level = 3
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
            active = session.get_providers()
            provider_name = active[0] if active else "CPUExecutionProvider"
            input_name = session.get_inputs()[0].name
            return session, input_name, provider_name
        except Exception as exc:
            log.debug("ORT session init skipped for %s: %s", os.path.basename(onnx_path), exc)
            return None, None, None

    def _init_sface(self):
        if not hasattr(cv2, "FaceRecognizerSF") or not self._init_yunet():
            return False
        rec_path = os.path.join(self.onnx_dir, "face_recognition_sface_2021dec.onnx")
        if not os.path.isfile(rec_path):
            return False
        try:
            with _OPENCV_DNN_LOCK:
                self._sface = cv2.FaceRecognizerSF.create(rec_path, "")
        except Exception as exc:
            log.warning("SFace init failed: %s", exc)
            self._sface = None
            return False

        # Prefer CUDA ONNX Runtime for GPU-accelerated SFace feature extraction (1.0 cosine parity with RGB [0..255])
        self._sface_ort_session = None
        self._sface_ort_input_name = None
        self._sface_ort_provider = "OpenCV CPU"
        session, inp_name, provider_name = self._create_ort_cuda_session(rec_path)
        if session is not None and provider_name == "CUDAExecutionProvider":
            self._sface_ort_session = session
            self._sface_ort_input_name = inp_name
            self._sface_ort_provider = provider_name
            log.info("SFace ONNX initialized with GPU provider: %s", provider_name)
        return True

    # ------------------------------------------------------------------
    # Stage C: ONNX Runtime GPU ArcFace
    # ------------------------------------------------------------------
    def _init_arcface_onnx(self):
        rec_path = os.path.join(self.onnx_dir, "arcface.onnx")
        if not os.path.isfile(rec_path):
            return False
        session, inp_name, provider_name = self._create_ort_cuda_session(rec_path)
        if session is None:
            log.warning("ArcFace ONNX init failed for %s", rec_path)
            self._ort_session = None
            return False
        self._ort_session = session
        self._ort_input_name = inp_name
        self._ort_provider = provider_name
        log.info("ArcFace ONNX initialized with provider: %s", self._ort_provider)
        self._init_yunet()
        return True

    # ------------------------------------------------------------------
    # Embedding Extraction & Margin-Checked Gallery Matching
    # ------------------------------------------------------------------
    def _yunet_detect_fixed(self, img):
        """Run YuNet on a fixed 320x320 letterboxed canvas so graph tensor shapes never mutate."""
        if img is None or getattr(img, "size", 0) == 0 or self._yunet is None:
            return None
        h, w = img.shape[:2]
        if h < 20 or w < 20:
            return None
        target = _YUNET_INPUT_SIZE
        scale = min(float(target) / float(w), float(target) / float(h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((target, target, 3), 114, dtype=np.uint8)
        ox = (target - nw) // 2
        oy = (target - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized

        with _OPENCV_DNN_LOCK:
            _, faces = self._yunet.detect(canvas)
        if faces is None or len(faces) == 0:
            return None

        best = max(faces, key=lambda r: float(r[2]) * float(r[3])).copy()
        for idx in (0, 4, 6, 8, 10, 12):
            best[idx] = (best[idx] - ox) / scale
        for idx in (1, 5, 7, 9, 11, 13):
            best[idx] = (best[idx] - oy) / scale
        best[2] = best[2] / scale
        best[3] = best[3] / scale
        return best

    def _detect_largest_face_sface(self, bgr_img):
        if bgr_img is None or getattr(bgr_img, "size", 0) == 0 or self._yunet is None:
            return None, bgr_img
        h, w = bgr_img.shape[:2]
        if h < 20 or w < 20:
            return None, bgr_img

        try:
            # Try full crop first
            best = self._yunet_detect_fixed(bgr_img)
            if best is not None:
                return best, bgr_img

            # If full-body portrait, focus on upper 62% head region
            if h > w * 1.25:
                head_crop = np.ascontiguousarray(bgr_img[: max(40, int(h * 0.62)), :])
                best_h = self._yunet_detect_fixed(head_crop)
                if best_h is not None:
                    return best_h, head_crop

            # Padded fallback for tightly cropped enrollment portraits
            pad = max(24, int(min(h, w) * 0.25))
            padded = cv2.copyMakeBorder(bgr_img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            best_p = self._yunet_detect_fixed(padded)
            if best_p is not None:
                return best_p, padded
        except cv2.error as exc:
            log.warning("YuNet detection error (w=%s, h=%s): %s", w, h, exc)

        return None, bgr_img

    def detect_largest_face(self, bgr_img):
        """Thread-safe public helper returning (face_row, ref_img) when a face is detected."""
        with self._infer_lock:
            return self._detect_largest_face_sface(bgr_img)

    def extract_embedding(self, bgr_img: np.ndarray, allow_unaligned: bool = True) -> Optional[np.ndarray]:
        """Extract a normalized 1D float32 embedding for the active embedding backend (using CUDA ORT when active)."""
        if bgr_img is None or getattr(bgr_img, "size", 0) == 0:
            return None

        if self.active_backend == "sface" and self._sface is not None:
            with self._infer_lock, _OPENCV_DNN_LOCK:
                face_row, ref_img = self._detect_largest_face_sface(bgr_img)
                if face_row is not None:
                    aligned = self._sface.alignCrop(ref_img, face_row)
                elif allow_unaligned:
                    aligned = cv2.resize(bgr_img, (112, 112))
                else:
                    return None
                if self._sface_ort_session is not None:
                    rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
                    blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
                    feat = (
                        self._sface_ort_session.run(None, {self._sface_ort_input_name: blob})[0]
                        .reshape(-1)
                        .astype(np.float32)
                    )
                else:
                    feat = self._sface.feature(aligned).reshape(-1).astype(np.float32)
            norm = float(np.linalg.norm(feat))
            return (feat / norm) if norm > 1e-8 else None

        if self.active_backend == "arcface_onnx" and self._ort_session is not None:
            with self._infer_lock, _OPENCV_DNN_LOCK:
                face_row, ref_img = self._detect_largest_face_sface(bgr_img)
                if face_row is not None:
                    x, y, fw, fh = [int(v) for v in face_row[:4]]
                    x1, y1 = max(0, x), max(0, y)
                    x2, y2 = min(ref_img.shape[1], x1 + max(1, fw)), min(ref_img.shape[0], y1 + max(1, fh))
                    roi = ref_img[y1:y2, x1:x2]
                elif allow_unaligned:
                    roi = bgr_img
                else:
                    return None
                if roi.size == 0:
                    return None
                rgb = cv2.cvtColor(cv2.resize(roi, (112, 112)), cv2.COLOR_BGR2RGB).astype(np.float32)
                rgb = (rgb - 127.5) / 128.0
                blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
                out = (
                    self._ort_session.run(None, {self._ort_input_name: blob})[0]
                    .reshape(-1)
                    .astype(np.float32)
                )
            norm = float(np.linalg.norm(out))
            return (out / norm) if norm > 1e-8 else None

        return None

    def _rebuild_gallery_index_locked(self):
        """Stack gallery vectors into a contiguous L2-normalized (M, d) float32 matrix."""
        rows = []
        emp_ids = []
        target_dim = None
        for eid, vecs in self._gallery.items():
            for vec in vecs:
                arr = np.asarray(vec, dtype=np.float32).reshape(-1)
                if arr.size == 0 or not np.all(np.isfinite(arr)):
                    log.warning("Skipping non-finite or empty gallery vector for employee '%s'", eid)
                    continue
                norm = float(np.linalg.norm(arr))
                if norm <= 1e-8:
                    log.warning("Skipping zero-norm gallery vector for employee '%s'", eid)
                    continue
                if target_dim is None:
                    target_dim = arr.size
                elif arr.size != target_dim:
                    log.warning(
                        "Skipping mismatched gallery vector for employee '%s' (dim=%d, expected=%d)",
                        eid,
                        arr.size,
                        target_dim,
                    )
                    continue
                rows.append((arr / norm).astype(np.float32))
                emp_ids.append(str(eid))
        if rows:
            self._gallery_matrix = np.vstack(rows).astype(np.float32, copy=False)
            self._gallery_emp_ids = emp_ids
        else:
            self._gallery_matrix = None
            self._gallery_emp_ids = []
        self._gallery_snapshot = (len(self._gallery), sum(len(v) for v in self._gallery.values()))

    def _load_gallery(self, model_name):
        parsed = []
        if hasattr(self.db, "get_face_embeddings"):
            rows = self.db.get_face_embeddings(model_name=model_name)
            for r in rows:
                eid = str(r["employee_id"])
                raw = r.get("embedding")
                if not raw:
                    log.warning("Skipping empty embedding BLOB for employee '%s'", eid)
                    continue
                try:
                    raw_bytes = bytes(raw)
                except (TypeError, ValueError):
                    log.warning("Skipping unreadable embedding BLOB for employee '%s'", eid)
                    continue
                if len(raw_bytes) == 0 or len(raw_bytes) % 4 != 0:
                    log.warning(
                        "Skipping corrupted embedding BLOB for employee '%s' (byte_len=%d)",
                        eid,
                        len(raw_bytes),
                    )
                    continue
                vec = np.frombuffer(raw_bytes, dtype=np.float32).copy()
                if vec.size == 0 or not np.all(np.isfinite(vec)):
                    log.warning("Skipping non-finite embedding for employee '%s'", eid)
                    continue
                norm = float(np.linalg.norm(vec))
                if norm <= 1e-8:
                    log.warning("Skipping zero-norm embedding for employee '%s'", eid)
                    continue
                row_dim = r.get("dim")
                if row_dim is not None:
                    try:
                        if vec.size != int(row_dim):
                            log.warning(
                                "Skipping embedding for employee '%s' (dim=%d != declared dim=%s)",
                                eid,
                                vec.size,
                                row_dim,
                            )
                            continue
                    except (TypeError, ValueError):
                        log.warning("Skipping embedding with invalid declared dim=%r for '%s'", row_dim, eid)
                        continue
                parsed.append((eid, (vec / norm).astype(np.float32)))

        expected_dim = _EXPECTED_EMBEDDING_DIMS.get(model_name)
        if expected_dim is None and parsed:
            expected_dim = Counter(v.size for _, v in parsed).most_common(1)[0][0]

        gallery = {}
        for eid, vec in parsed:
            if expected_dim is not None and vec.size != expected_dim:
                log.warning(
                    "Skipping embedding for employee '%s' with mismatched dim=%d (expected=%d for model '%s')",
                    eid,
                    vec.size,
                    expected_dim,
                    model_name,
                )
                continue
            gallery.setdefault(eid, []).append(vec)

        with self._infer_lock:
            self._gallery = gallery
            self._rebuild_gallery_index_locked()

    def _match_embedding_internal(self, query_vec):
        """
        Match embedding against gallery using vectorized cosine similarity, returning
        (person_type, person_id, person_name, score, margin).
        """
        with self._infer_lock:
            if not self._gallery:
                return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0, None
            snapshot = (len(self._gallery), sum(len(v) for v in self._gallery.values()))
            if self._gallery_matrix is None or self._gallery_snapshot != snapshot:
                self._rebuild_gallery_index_locked()
            matrix = self._gallery_matrix
            emp_ids = self._gallery_emp_ids
            num_employees = len(self._gallery)

        if query_vec is None or matrix is None or not emp_ids:
            return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0, None

        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.size == 0 or not np.all(np.isfinite(q)):
            return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0, None
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-8:
            return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0, None
        q = (q / q_norm).astype(np.float32, copy=False)

        if q.size != matrix.shape[1]:
            log.warning(
                "Query embedding dim=%d does not match gallery dim=%d; returning UNKNOWN",
                q.size,
                matrix.shape[1],
            )
            return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0, None

        try:
            sims = matrix @ q
        except Exception as exc:
            log.warning("Vectorized gallery matmul failed: %s", exc)
            return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0, None

        best_by_emp = {}
        for idx, sim_val in enumerate(sims.tolist()):
            eid = emp_ids[idx]
            prev = best_by_emp.get(eid)
            if prev is None or sim_val > prev:
                best_by_emp[eid] = sim_val

        scores = sorted(((score, eid) for eid, score in best_by_emp.items()), reverse=True)
        if not scores:
            return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0, None

        best_score, best_eid = scores[0]
        second_score = scores[1][0] if len(scores) > 1 else -1.0
        margin = round(float(best_score - second_score), 4) if len(scores) > 1 else None

        effective_threshold = (
            max(self.similarity_threshold, self.small_gallery_similarity_threshold)
            if num_employees < 2
            else self.similarity_threshold
        )

        if best_score < effective_threshold:
            return "UNKNOWN", "UNKNOWN", "Unknown Person", float(best_score), margin

        emp = self.db.get_employee(best_eid)
        raw_active = emp.get("is_active", 1) if emp is not None else 0
        is_active = 1 if raw_active is None else int(raw_active)
        if emp is None or is_active == 0:
            return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0, margin

        if len(scores) > 1 and (best_score - second_score) < self.margin_threshold:
            return "UNCERTAIN", best_eid, emp["name"], round(float(best_score), 4), margin

        return "KNOWN", best_eid, emp["name"], round(float(best_score), 4), margin

    def match_embedding(self, query_vec: Optional[np.ndarray]) -> tuple[str, str, str, float]:
        """
        Match embedding against gallery using max similarity per employee,
        enforcing small-gallery floor when <2 employees and UNCERTAIN on small margin.
        """
        p_type, p_id, p_name, score, _ = self._match_embedding_internal(query_vec)
        return p_type, p_id, p_name, score

    def rebuild_embeddings(self, face_db_dir: Optional[str] = None, incremental: bool = False) -> int:
        """
        Extract and persist embeddings for employees in face_database/.
        When incremental=True, reuses existing DB embeddings for unchanged (employee_id, source_file)
        pairs and prunes deleted files/employees instead of re-encoding the entire dataset.
        """
        if self.active_backend not in ("sface", "arcface_onnx"):
            return 0
        root = face_db_dir or get_face_database_dir()
        if not os.path.isdir(root):
            return 0

        existing_by_emp: dict[str, set[str]] = {}
        if incremental and hasattr(self.db, "get_face_embeddings"):
            for r in self.db.get_face_embeddings(model_name=self.active_backend):
                eid = str(r["employee_id"])
                existing_by_emp.setdefault(eid, set()).add(str(r.get("source_file") or ""))
        elif hasattr(self.db, "clear_face_embeddings"):
            self.db.clear_face_embeddings(model_name=self.active_backend)

        disk_by_emp = {}
        for emp_id in sorted(os.listdir(root)):
            emp_dir = os.path.join(root, emp_id)
            if not os.path.isdir(emp_dir):
                continue
            if self.db.get_employee(emp_id) is None:
                continue
            files = [
                fn
                for fn in sorted(os.listdir(emp_dir))
                if os.path.splitext(fn)[1].lower() in ALLOWED_IMAGE_EXTENSIONS
            ]
            if files:
                disk_by_emp[emp_id] = files

        if incremental and hasattr(self.db, "clear_face_embeddings"):
            # Drop embeddings for deactivated/deleted employees or folders whose file list shrank/changed
            for old_eid, old_files in existing_by_emp.items():
                cur_files = set(disk_by_emp.get(old_eid, ()))
                removed_files = old_files - cur_files
                if old_eid not in disk_by_emp or removed_files:
                    self.db.clear_face_embeddings(model_name=self.active_backend, employee_id=old_eid)
                    existing_by_emp[old_eid] = set()

        saved = 0
        reused = 0
        for emp_id, files in disk_by_emp.items():
            emp_dir = os.path.join(root, emp_id)
            already = existing_by_emp.get(emp_id, set()) if incremental else set()
            for fname in files:
                if incremental and fname in already:
                    reused += 1
                    continue
                img = cv2.imread(os.path.join(emp_dir, fname))
                if img is None:
                    continue
                vec = self.extract_embedding(img, allow_unaligned=True)
                if vec is not None and hasattr(self.db, "save_face_embedding"):
                    self.db.save_face_embedding(
                        employee_id=emp_id,
                        model_name=self.active_backend,
                        model_version="v1",
                        embedding_bytes=vec.astype(np.float32).tobytes(),
                        quality_score=1.0,
                        source_file=fname,
                    )
                    saved += 1
        self._load_gallery(self.active_backend)
        return (saved + reused) if incremental else saved

    def add_gallery_embedding(
        self,
        employee_id: str,
        bgr_img: np.ndarray,
        source_file: str = "",
        db_writer: Any = None,
    ) -> bool:
        """Extract and incrementally store a new verified embedding for an active employee."""
        if self.active_backend not in ("sface", "arcface_onnx"):
            return False
        vec = self.extract_embedding(bgr_img, allow_unaligned=False)
        if vec is None:
            return False
        emb_bytes = vec.astype(np.float32).tobytes()
        if db_writer is not None:
            db_writer.enqueue(
                "save_face_embedding",
                employee_id=str(employee_id),
                model_name=self.active_backend,
                model_version="v1",
                embedding_bytes=emb_bytes,
                quality_score=1.0,
                source_file=str(source_file or ""),
            )
        elif hasattr(self.db, "save_face_embedding"):
            self.db.save_face_embedding(
                employee_id=str(employee_id),
                model_name=self.active_backend,
                model_version="v1",
                embedding_bytes=emb_bytes,
                quality_score=1.0,
                source_file=str(source_file or ""),
            )
        with self._infer_lock:
            if not np.all(np.isfinite(vec)) or float(np.linalg.norm(vec)) <= 1e-8:
                return False
            if self._gallery_matrix is not None and vec.size != self._gallery_matrix.shape[1]:
                log.warning(
                    "Skipping add_gallery_embedding for '%s': dim=%d != gallery dim=%d",
                    employee_id,
                    vec.size,
                    self._gallery_matrix.shape[1],
                )
                return False
            self._gallery.setdefault(str(employee_id), []).append(vec)
            self._rebuild_gallery_index_locked()
        return True

    def recognize_crop_detailed(self, bgr_crop: Optional[np.ndarray]) -> dict[str, Any]:
        """Recognize a person in a BGR crop and return result dict with backend and margin attribution."""
        if bgr_crop is None or getattr(bgr_crop, "size", 0) == 0:
            return {
                "person_type": "UNKNOWN",
                "person_id": "UNKNOWN",
                "person_name": "Unknown Person",
                "score": 0.0,
                "backend": self.active_backend,
                "margin": None,
            }
        if self.active_backend in ("sface", "arcface_onnx"):
            vec = self.extract_embedding(bgr_crop, allow_unaligned=False)
            if vec is None:
                return {
                    "person_type": "UNKNOWN",
                    "person_id": "UNKNOWN",
                    "person_name": "Unknown Person",
                    "score": 0.0,
                    "backend": self.active_backend,
                    "margin": None,
                }
            p_type, p_id, p_name, score, margin = self._match_embedding_internal(vec)
            if p_type == "KNOWN":
                return {
                    "person_type": p_type,
                    "person_id": p_id,
                    "person_name": p_name,
                    "score": score,
                    "backend": self.active_backend,
                    "margin": margin,
                }
            if not self._gallery:
                lbph_type, lbph_id, lbph_name, lbph_score = self._recognize_lbph(bgr_crop)
                return {
                    "person_type": lbph_type,
                    "person_id": lbph_id,
                    "person_name": lbph_name,
                    "score": lbph_score,
                    "backend": "lbph" if lbph_type == "KNOWN" else self.active_backend,
                    "margin": None,
                }
            return {
                "person_type": p_type,
                "person_id": p_id,
                "person_name": p_name,
                "score": score,
                "backend": self.active_backend,
                "margin": margin,
            }

        p_type, p_id, p_name, score = self._recognize_lbph(bgr_crop)
        return {
            "person_type": p_type,
            "person_id": p_id,
            "person_name": p_name,
            "score": score,
            "backend": self.active_backend,
            "margin": None,
        }

    def recognize_crop(self, bgr_crop: Optional[np.ndarray]) -> tuple[str, str, str, float]:
        """Recognize a person inside a BGR bounding-box crop."""
        detail = self.recognize_crop_detailed(bgr_crop)
        return detail["person_type"], detail["person_id"], detail["person_name"], detail["score"]
