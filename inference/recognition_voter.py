"""
Face Recognition Voting & Anti-Spoof Gating
===========================================
Encapsulates multi-frame rolling identity voting, liveness / anti-spoof
gating (SPOOF_SUSPECTED), duplicate/conflicting identity alerts (MULTIPLE_ID),
KNOWN / UNCERTAIN / UNKNOWN track classification, and verified auto-collection.
"""

import logging
import os
import time
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

from inference.face_recognizer import StagedFaceRecognizer
from models.recognition.anti_spoofing import check_face_liveness
from models.recognition.face_quality import evaluate_face_image_quality

log = logging.getLogger("visionguard.recognition_voter")


def _extract_bbox_crop(frame, bbox):
    """Safely extract a clamped BGR crop from `frame` for `bbox`."""
    if frame is None or getattr(frame, "size", 0) == 0 or bbox is None:
        return None
    x1, y1, x2, y2 = (int(v) for v in bbox)
    fh, fw = frame.shape[:2]
    cx1 = max(0, x1)
    cy1 = max(0, y1)
    cx2 = min(fw, x2)
    cy2 = min(fh, y2)
    crop = frame[cy1:cy2, cx1:cx2]
    return crop if crop.size > 0 else None


class RecognitionVoter:
    """
    Coordinates per-track face recognition voting, anti-spoof gating,
    KNOWN/UNCERTAIN/UNKNOWN state transitions, and verified photo collection.
    """

    def __init__(
        self,
        db,
        camera_id="cam_0",
        camera_name="Main Entrance",
        enable_face_recognition=True,
        recognition_conf_threshold=150.0,
        direct_fallback_threshold=105.0,
        recognition_vote_threshold=2,
        max_face_attempts=15,
        recheck_interval_sec=3.0,
        clahe_clip_limit=2.0,
        low_light_luma_threshold=75.0,
        auto_collect_enabled=True,
        auto_collect_min_similarity=0.48,
        auto_collect_max_lbph_dist=65.0,
        auto_collect_cooldown_sec=8.0,
        auto_collect_max_photos=25,
        captured_photos_dir=None,
        face_db_dir=None,
        db_writer=None,
        db_call=None,
        save_pending_snapshot_fn=None,
        save_alert_crop_fn=None,
        enqueue_image_write_fn=None,
    ):
        self.db = db
        self.camera_id = str(camera_id or "cam_0")
        self.camera_name = str(camera_name or self.camera_id)
        self.enable_face_recognition = bool(enable_face_recognition)

        self.recognition_conf_threshold = float(recognition_conf_threshold)
        self.direct_fallback_threshold = float(direct_fallback_threshold)
        self.recognition_vote_threshold = int(recognition_vote_threshold)
        self.max_face_attempts = int(max_face_attempts)
        self.recheck_interval_sec = max(0.25, float(recheck_interval_sec))
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.low_light_luma_threshold = float(low_light_luma_threshold)
        self.clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit, tileGridSize=(8, 8))

        self.auto_collect_enabled = bool(auto_collect_enabled)
        self.auto_collect_min_similarity = float(auto_collect_min_similarity)
        self.auto_collect_max_lbph_dist = float(auto_collect_max_lbph_dist)
        self.auto_collect_cooldown_sec = float(auto_collect_cooldown_sec)
        self.auto_collect_max_photos = int(auto_collect_max_photos)
        self.captured_photos_dir = captured_photos_dir
        self.face_db_dir = face_db_dir

        self.db_writer = db_writer
        self._db_call = db_call or self._default_db_call
        self._save_pending_snapshot_fn = save_pending_snapshot_fn
        self._save_alert_crop_fn = save_alert_crop_fn
        self._enqueue_image_write_fn = enqueue_image_write_fn

        self._last_auto_collect_ts = {}
        self._unknown_emp_warned = set()

        self.staged_recognizer = None
        self.face_recognizer = None
        self.face_cascade = None
        self.label_map = {}

    def _default_db_call(self, method_name, *args, critical=False, **kwargs):
        if self.db_writer is not None:
            if critical and hasattr(self.db_writer, "enqueue_critical"):
                self.db_writer.enqueue_critical(method_name, *args, **kwargs)
            else:
                self.db_writer.enqueue(method_name, *args, **kwargs)
        elif hasattr(self.db, method_name):
            getattr(self.db, method_name)(*args, **kwargs)

    def active_backend(self):
        if self.staged_recognizer is not None:
            return getattr(self.staged_recognizer, "active_backend", "lbph")
        if self.face_recognizer is not None:
            return "lbph"
        return "disabled"

    def sync_recognizer_attrs(self):
        if self.staged_recognizer is None:
            self.face_recognizer = None
            self.face_cascade = None
            self.label_map = {}
            return
        self.face_recognizer = self.staged_recognizer.lbph_recognizer
        self.face_cascade = self.staged_recognizer.face_cascade
        self.label_map = dict(self.staged_recognizer.label_map)

    def init_recognizer(self, settings=None):
        """Initialize StagedFaceRecognizer while keeping legacy LBPH attributes synced."""
        try:
            self.staged_recognizer = StagedFaceRecognizer(self.db, settings=settings)
            self.sync_recognizer_attrs()
        except Exception as exc:
            log.warning("Face Recognizer initialization warning: %s", exc, exc_info=True)
            self.face_recognizer = None

    def refresh_gallery(self, settings=None):
        """Reload the live recognition gallery from DB in-place without re-creating ONNX sessions."""
        if self.staged_recognizer is None:
            return self.init_recognizer(settings=settings)
        try:
            self.staged_recognizer.refresh_gallery()
            self.sync_recognizer_attrs()
        except Exception:
            log.warning("[%s] refresh_gallery failed; re-initializing recognizer", self.camera_id, exc_info=True)
            self.init_recognizer(settings=settings)

    def preprocess_gray(self, bgr_crop):
        """Convert crop to grayscale and apply low-light gamma + CLAHE normalization."""
        gray_raw = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
        is_low_light = float(np.mean(gray_raw)) < self.low_light_luma_threshold
        if is_low_light:
            inv_gamma = 1.0 / 1.6
            lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
            gray_raw = cv2.LUT(gray_raw, lut)
        gray_enhanced = self.clahe.apply(gray_raw)
        return gray_enhanced, is_low_light

    def resolve_predicted_label(self, label, conf, max_conf=None):
        """Map an LBPH integer label via label_map to an active employee record."""
        threshold = self.recognition_conf_threshold if max_conf is None else max_conf
        if conf >= threshold:
            return None
        emp_id = self.label_map.get(str(label))
        if not emp_id:
            return None
        emp = self.db.get_employee(emp_id)
        if not emp:
            if emp_id not in self._unknown_emp_warned:
                self._unknown_emp_warned.add(emp_id)
                log.warning(
                    "[%s] LBPH label %s -> '%s' has no active employee record in database; treating as UNKNOWN.",
                    self.camera_id,
                    label,
                    emp_id,
                )
            return None
        return "KNOWN", emp_id, emp["name"], float(conf)

    def attempt_recognition(self, frame, bbox):
        """
        Attempt to identify a person face within the person bounding box.
        Returns (person_type, person_id, person_name, confidence).
        """
        try:
            crop = _extract_bbox_crop(frame, bbox)
            if crop is None:
                return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0

            if self.staged_recognizer is not None and self.staged_recognizer.active_backend in ("sface", "arcface_onnx"):
                res = self.staged_recognizer.recognize_crop(crop)
                p_type, p_id, p_name, conf = res[0], res[1], res[2], res[3]
                if p_type == "UNKNOWN" and float(conf or 0.0) >= float(
                    getattr(self.staged_recognizer, "similarity_threshold", 0.38)
                ):
                    p_type = "UNCERTAIN"
                return p_type, p_id, p_name, conf

            if self.face_recognizer is None or self.face_cascade is None:
                return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0

            crop_h, crop_w = crop.shape[:2]
            gray, is_low_light = self.preprocess_gray(crop)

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
                    face_roi = gray[fy : fy + fh, fx : fx + fw]
                    face_roi = cv2.resize(face_roi, (200, 200))
                    face_roi = self.clahe.apply(face_roi)
                    label, conf = self.face_recognizer.predict(face_roi)

                    resolved = self.resolve_predicted_label(label, conf)
                    if resolved and (best_resolved is None or resolved[3] < best_resolved[3]):
                        best_resolved = resolved
                if best_resolved is not None:
                    return best_resolved

            if len(faces) == 0:
                if crop_h > crop_w * 1.4:
                    upper_h = min(crop_h, max(int(crop_h * 0.55), int(crop_w * 1.1)))
                    fallback_gray = gray[:upper_h, :]
                else:
                    fallback_gray = gray
                direct_roi = cv2.resize(fallback_gray, (200, 200))
                direct_roi = self.clahe.apply(direct_roi)
                label, conf = self.face_recognizer.predict(direct_roi)
                resolved = self.resolve_predicted_label(label, conf, max_conf=self.direct_fallback_threshold)
                if resolved:
                    return resolved

        except Exception:
            log.debug("[%s] Face recognition attempt failed", self.camera_id, exc_info=True)

        return "UNKNOWN", "UNKNOWN", "Unknown Person", 0.0

    def check_liveness_and_gate(
        self,
        track,
        frame,
        bbox,
        candidate_id,
        *,
        crop=None,
        async_write=False,
        save_snapshot_on_spoof=True,
        reset_identity_on_spoof=True,
        context_label="recognition",
    ):
        """
        Evaluate anti-spoof liveness on `crop` (or `frame`/`bbox`) and gate `track`.
        Returns True if liveness passed (or no crop available), False if spoof suspected.
        """
        if crop is None:
            crop = _extract_bbox_crop(frame, bbox)
        if crop is None:
            return True

        is_live, liveness_score, liveness_reason = check_face_liveness(crop, motion_history=track.history)
        track.liveness_score = liveness_score
        track.liveness_ok = bool(is_live)
        if is_live:
            return True

        track.spoof_rejected = True
        if reset_identity_on_spoof:
            track.person_type = "UNKNOWN"
            track.person_id = "UNKNOWN"
            track.person_name = "Unknown Person"

        log.warning(
            "[%s] SPOOF_SUSPECTED blocked (%s) for %s (Track #%s, score=%.3f): %s",
            self.camera_id,
            context_label,
            candidate_id,
            track.track_id,
            liveness_score,
            liveness_reason,
        )

        if not getattr(track, "spoof_alerted", False):
            track.spoof_alerted = True
            snap_path = None
            if save_snapshot_on_spoof and self._save_pending_snapshot_fn is not None:
                snap_path = self._save_pending_snapshot_fn(frame, bbox, track.track_id, async_write=async_write)
                if snap_path:
                    track.snapshot_saved = True
            if hasattr(self.db, "record_security_alert"):
                try:
                    alert_kwargs = {
                        "alert_type": "SPOOF_SUSPECTED",
                        "severity": "CRITICAL",
                        "message": f"Potential spoofing attack blocked for {candidate_id} (Track #{track.track_id})",
                        "track_id": track.track_id,
                        "details": f"Liveness score {liveness_score:.2f}: {liveness_reason}",
                        "camera_id": self.camera_id,
                        "camera_name": self.camera_name,
                    }
                    if snap_path is not None:
                        alert_kwargs["snapshot_path"] = snap_path
                    self._db_call("record_security_alert", **alert_kwargs)
                except Exception:
                    log.warning("[%s] Failed recording SPOOF_SUSPECTED alert", self.camera_id, exc_info=True)
        return False

    def _emit_multiple_id_alert(self, track, message, details, frame=None, bbox=None, async_write=False):
        if getattr(track, "multiple_id_alerted", False):
            return
        track.multiple_id_alerted = True
        if not hasattr(self.db, "record_security_alert"):
            return
        snap_path = None
        if frame is not None and bbox is not None and self._save_alert_crop_fn is not None:
            try:
                snap_path = self._save_alert_crop_fn(
                    frame, bbox, track.track_id, prefix="multiple_id", async_write=async_write
                )
            except Exception:
                log.debug("[%s] Failed capturing MULTIPLE_ID snapshot", self.camera_id, exc_info=True)
        try:
            alert_kwargs = {
                "alert_type": "MULTIPLE_ID",
                "severity": "HIGH",
                "message": message,
                "track_id": track.track_id,
                "details": details,
                "camera_id": self.camera_id,
                "camera_name": self.camera_name,
            }
            if snap_path is not None:
                alert_kwargs["snapshot_path"] = snap_path
            self._db_call("record_security_alert", **alert_kwargs)
        except Exception:
            log.warning("[%s] Failed recording MULTIPLE_ID alert", self.camera_id, exc_info=True)

    def maybe_collect_verified_photo(self, frame, bbox, track, async_write=False, recognize_fn=None):
        """
        Save verified multi-angle photographs of an already-identified person into
        captured_photos/<emp_id>/ and face_database/<emp_id>/ when certainty, liveness,
        quality, and cooldown checks pass.
        """
        if not (self.enable_face_recognition and self.auto_collect_enabled):
            return False
        if getattr(track, "spoof_rejected", False) or not getattr(track, "liveness_ok", True):
            return False
        if not self.captured_photos_dir and not self.face_db_dir:
            return False

        emp_id = track.person_id
        if not emp_id or emp_id == "UNKNOWN" or getattr(track, "collected_photos", 0) >= 3:
            return False

        now = time.time()
        if (now - getattr(track, "last_photo_collect_ts", 0.0)) < 1.5:
            return False
        if (now - self._last_auto_collect_ts.get(emp_id, 0.0)) < self.auto_collect_cooldown_sec:
            return False

        crop = _extract_bbox_crop(frame, bbox)
        if crop is None:
            return False

        recognizer = recognize_fn or self.attempt_recognition
        p_type, match_id, _, conf = recognizer(frame, bbox)
        if p_type != "KNOWN" or match_id != emp_id:
            return False

        backend = self.active_backend()
        if backend in ("sface", "arcface_onnx"):
            if float(conf or 0.0) < self.auto_collect_min_similarity:
                return False
        elif float(conf or 999.0) > self.auto_collect_max_lbph_dist:
            return False

        if not self.check_liveness_and_gate(
            track,
            frame,
            bbox,
            emp_id,
            crop=crop,
            async_write=async_write,
            save_snapshot_on_spoof=False,
            reset_identity_on_spoof=False,
            context_label="auto-collect",
        ):
            return False

        ok_enc, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok_enc:
            return False
        q_ok, q_info = evaluate_face_image_quality(buf.tobytes())
        if not q_ok or "face_box" not in q_info:
            return False

        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        fx, fy, fw, fh = q_info["face_box"]
        pad = max(16, int(max(fw, fh) * 0.25))
        ch, cw = crop.shape[:2]
        face_crop = crop[max(0, fy - pad) : min(ch, fy + fh + pad), max(0, fx - pad) : min(cw, fx + fw + pad)]
        if face_crop.size == 0:
            face_crop = crop

        saved_any = False
        if self.captured_photos_dir:
            cap_folder = os.path.join(self.captured_photos_dir, emp_id)
            os.makedirs(cap_folder, exist_ok=True)
            existing_cap = [
                f for f in os.listdir(cap_folder) if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png")
            ]
            if len(existing_cap) < self.auto_collect_max_photos:
                cap_path = os.path.join(cap_folder, f"{emp_id}_{ts_tag}.jpg")
                self._write_image(cap_path, crop, async_write=async_write)
                saved_any = True

        if self.face_db_dir:
            train_folder = os.path.join(self.face_db_dir, emp_id)
            os.makedirs(train_folder, exist_ok=True)
            existing_train = [
                f for f in os.listdir(train_folder) if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png")
            ]
            if len(existing_train) < self.auto_collect_max_photos:
                fname = f"auto_{ts_tag}.jpg"
                train_path = os.path.join(train_folder, fname)
                self._write_image(train_path, face_crop, async_write=async_write)
                if self.staged_recognizer is not None and backend in ("sface", "arcface_onnx"):
                    self.staged_recognizer.add_gallery_embedding(
                        emp_id, face_crop, source_file=fname, db_writer=self.db_writer
                    )
                saved_any = True

        if saved_any:
            track.collected_photos = getattr(track, "collected_photos", 0) + 1
            track.last_photo_collect_ts = now
            self._last_auto_collect_ts[emp_id] = now
        return saved_any

    def _write_image(self, path, img, async_write=False):
        if async_write and self._enqueue_image_write_fn is not None:
            self._enqueue_image_write_fn(path, img)
        else:
            cv2.imwrite(path, img)

    def update_track(
        self,
        track,
        frame,
        bbox,
        *,
        active_tracks=None,
        async_write=False,
        recognize_fn=None,
        on_confirmed_inside=None,
    ):
        """
        Perform multi-frame rolling recognition voting until vote threshold or max attempts.
        Returns True if the track was newly confirmed as KNOWN on this call, False otherwise.
        """
        track.recognition_backend = self.active_backend()

        if track.person_type == "KNOWN":
            if getattr(track, "liveness_ok", True) and not getattr(track, "spoof_rejected", False):
                self.maybe_collect_verified_photo(
                    frame, bbox, track, async_write=async_write, recognize_fn=recognize_fn
                )
            return False
        if track.face_attempts >= track.max_face_attempts:
            last_try = float(getattr(track, "last_face_attempt_ts", 0.0) or 0.0)
            if (
                not getattr(track, "spoof_rejected", False)
                and last_try > 0.0
                and (time.time() - last_try) >= self.recheck_interval_sec
            ):
                track.face_attempts = 0
                track.face_checked = False
                if hasattr(track, "face_votes"):
                    track.face_votes.clear()
            else:
                return False

        track.face_attempts += 1
        track.last_face_attempt_ts = time.time()
        recognizer = recognize_fn or self.attempt_recognition
        p_type, p_id, p_name, conf = recognizer(frame, bbox)

        if p_type == "UNCERTAIN":
            track.person_type = "UNCERTAIN"
            if p_id and p_id != "UNKNOWN":
                track.person_id = p_id
                track.person_name = p_name or p_id
            track.confidence = float(conf or 0.0)
            if track.face_attempts >= track.max_face_attempts:
                track.face_checked = True
            return False

        if p_type != "KNOWN":
            if track.person_type == "UNKNOWN":
                track.confidence = float(conf or 0.0)
            if track.face_attempts >= track.max_face_attempts:
                track.face_checked = True
            return False

        if not self.check_liveness_and_gate(
            track,
            frame,
            bbox,
            p_id,
            async_write=async_write,
            save_snapshot_on_spoof=True,
            reset_identity_on_spoof=True,
            context_label="recognition",
        ):
            return False

        track.face_votes.append((p_id, p_name, conf))

        vote_counts = Counter(v[0] for v in track.face_votes)
        if len(vote_counts) > 1:
            self._emit_multiple_id_alert(
                track,
                message=f"Conflicting face identities detected on Track #{track.track_id}",
                details=f"Candidate IDs: {', '.join(sorted(vote_counts.keys()))}",
                frame=frame,
                bbox=bbox,
                async_write=async_write,
            )

        best_id, best_count = vote_counts.most_common(1)[0]
        if (
            best_count >= self.recognition_vote_threshold
            and getattr(track, "liveness_ok", True)
            and not getattr(track, "spoof_rejected", False)
        ):
            matching_votes = [v for v in track.face_votes if v[0] == best_id]
            best_name = matching_votes[-1][1]
            avg_conf = sum(v[2] for v in matching_votes) / len(matching_votes)

            if active_tracks:
                dup_tracks = [
                    t.track_id
                    for t in active_tracks.values()
                    if t.track_id != track.track_id
                    and t.person_type == "KNOWN"
                    and t.person_id == best_id
                ]
                if dup_tracks:
                    self._emit_multiple_id_alert(
                        track,
                        message=f"Duplicate identity {best_id} ({best_name}) on multiple tracks",
                        details=f"Tracks claiming {best_id}: #{track.track_id}, "
                        + ", ".join(f"#{tid}" for tid in dup_tracks),
                        frame=frame,
                        bbox=bbox,
                        async_write=async_write,
                    )

            was_inside = track.state == "INSIDE" and track.has_entered
            track.person_type = "KNOWN"
            track.person_id = best_id
            track.person_name = best_name
            track.confidence = avg_conf
            track.face_checked = True

            if was_inside and on_confirmed_inside is not None:
                on_confirmed_inside(track, best_id, best_name, avg_conf)
            return True

        if track.face_attempts >= track.max_face_attempts:
            track.face_checked = True
        return False
