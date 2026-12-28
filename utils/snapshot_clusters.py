"""
Unknown-Person Snapshot Clustering & Gallery Grouping
=====================================================
Groups active unknown/identity security alert snapshots belonging to the same
individual using SFace neural embeddings (with safe perceptual fallback and
mtime caching) so operators can review a whole photo gallery, remove non-matching
images, and approve & assign all matching alerts in one bulk operation.
"""

import glob
import logging
import os
import threading
from collections import OrderedDict

import cv2
import numpy as np

log = logging.getLogger(__name__)

_MAX_FEATURE_CACHE_ENTRIES = 2000
_CACHE_LOCK = threading.Lock()
_FEATURE_CACHE: OrderedDict[tuple[str, int], tuple[str, np.ndarray]] = OrderedDict()


def _cosine(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _extract_feature(abs_path, recognizer=None):
    """Return (kind: 'emb'|'hist', normalized_vec) cached by file path & mtime."""
    if not abs_path or not os.path.isfile(abs_path):
        return None
    try:
        mtime_ns = os.stat(abs_path).st_mtime_ns
    except OSError:
        return None

    key = (abs_path, mtime_ns)
    with _CACHE_LOCK:
        cached = _FEATURE_CACHE.get(key)
        if cached is not None:
            _FEATURE_CACHE.move_to_end(key)
            return cached

    img = cv2.imread(abs_path)
    if img is None or getattr(img, "size", 0) == 0:
        return None

    feat = None
    if recognizer is not None and getattr(recognizer, "active_backend", "lbph") in ("sface", "arcface_onnx"):
        try:
            emb = recognizer.extract_embedding(img, allow_unaligned=False)
            if emb is not None:
                feat = ("emb", emb.astype(np.float32))
        except Exception as exc:
            log.debug("SFace/ArcFace embedding extraction failed for %s: %s", abs_path, exc, exc_info=True)
            feat = None

    if feat is None:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (16, 16)).reshape(-1).astype(np.float32)
        small = small - float(np.mean(small))
        norm = float(np.linalg.norm(small))
        if norm > 1e-8:
            feat = ("hist", small / norm)

    if feat is not None:
        with _CACHE_LOCK:
            if key in _FEATURE_CACHE:
                _FEATURE_CACHE.move_to_end(key)
            _FEATURE_CACHE[key] = feat
            while len(_FEATURE_CACHE) > _MAX_FEATURE_CACHE_ENTRIES:
                _FEATURE_CACHE.popitem(last=False)
    return feat


def owner_face(recognizer, image):
    """Tight crop of the face belonging to the person a box was drawn around, or None.

    A person crop often includes someone standing behind, so a face near the edge or low down is
    ignored. Profiles and backs of heads are refused too: their embeddings match almost anyone.
    """
    if image is None or getattr(recognizer, "_yunet", None) is None:
        return None
    face_row, ref = recognizer.detect_largest_face(image)
    if face_row is None:
        return None
    x, y, w, h = (int(v) for v in face_row[:4])
    height, width = ref.shape[:2]
    if not 0.2 <= (x + w / 2) / width <= 0.8 or (y + h / 2) / height > 0.75:
        return None
    # YuNet rows continue with right eye, left eye, nose, mouth corners (x, y each), then the score.
    right_eye, left_eye, nose = float(face_row[4]), float(face_row[6]), float(face_row[8])
    eye_gap = abs(left_eye - right_eye)
    nose_position = (nose - min(right_eye, left_eye)) / max(eye_gap, 1.0)
    if float(face_row[14]) < 0.7 or eye_gap < 0.2 * w or not -0.2 <= nose_position <= 1.2:
        return None
    pad = max(16, int(max(w, h) * 0.25))
    face = ref[max(0, y - pad) : min(height, y + h + pad), max(0, x - pad) : min(width, x + w + pad)]
    return face if face.size else None


def same_person(recognizer, face_a, face_b):
    """True unless embeddings are available and say the two faces are different people."""
    if getattr(recognizer, "active_backend", "lbph") not in ("sface", "arcface_onnx"):
        return True
    a = recognizer.extract_embedding(face_a)
    b = recognizer.extract_embedding(face_b)
    if a is None or b is None:
        return False
    return _cosine(a, b) >= float(getattr(recognizer, "similarity_threshold", 0.38))


def extra_photo_paths(abs_path):
    """Further photos of the same visitor, stored beside the primary snapshot as <name>__N.<ext>."""
    if not abs_path:
        return []
    stem, ext = os.path.splitext(abs_path)
    found = glob.glob(f"{glob.escape(stem)}__*{ext}")
    return sorted(found, key=lambda p: (len(p), p))


def is_identity_alert(alert):
    """True for an ACTIVE alert about a person's identity (the only kind bulk review may assign)."""
    if str(alert.get("status", "")).upper() != "ACTIVE":
        return False
    a_type = str(alert.get("alert_type", "")).upper()
    return a_type in ("UNKNOWN_PERSON", "MULTIPLE_ID", "SPOOF_ATTEMPT", "SPOOF_SUSPECTED") or "UNKNOWN" in a_type or "SPOOF" in a_type


def group_active_non_photo_alerts(alerts, grouped_alert_ids):
    """Group remaining ACTIVE alerts without valid snapshot photos by (alert_type, camera_name)."""
    grouped = {}
    excluded = set(int(x) for x in (grouped_alert_ids or ()))
    for al in alerts or []:
        if str(al.get("status", "")).upper() != "ACTIVE":
            continue
        aid = int(al["id"])
        if aid in excluded:
            continue
        a_type = str(al.get("alert_type") or "SYSTEM_ALERT").upper()
        cam = str(al.get("camera_name") or "System").strip() or "System"
        key = (a_type, cam)
        if key not in grouped:
            grouped[key] = {
                "group_id": f"sys_{len(grouped) + 1}",
                "alert_type": a_type,
                "camera_name": cam,
                "severity": str(al.get("severity") or "MEDIUM").upper(),
                "alert_ids": [],
                "latest": al,
                "items": [],
            }
        grp = grouped[key]
        grp["alert_ids"].append(aid)
        grp["items"].append(al)

    result = []
    for grp in grouped.values():
        grp["count"] = len(grp["alert_ids"])
        result.append(grp)
    return result


def cluster_active_identity_alerts(
    alerts,
    pending_snapshots,
    resolve_path_fn,
    build_url_fn,
    recognizer=None,
    emb_threshold=0.36,
    hist_threshold=0.92,
):
    """
    Cluster ACTIVE identity alerts (that have snapshot images) into person groups.

    Returns (clusters: list[dict], grouped_alert_ids: set[int]).
    """
    snap_by_path = {}
    for s in pending_snapshots or []:
        sp = str(s.get("snapshot_path") or "").strip()
        if sp and sp not in snap_by_path:
            snap_by_path[sp] = s

    candidates = []
    for al in alerts or []:
        if not is_identity_alert(al):
            continue
        snap_path = al.get("snapshot_path")
        snap_url = al.get("snapshot_url") or (build_url_fn(snap_path) if snap_path else "")
        abs_path = resolve_path_fn(snap_path) if snap_path else None
        if not snap_url or not abs_path:
            continue
        feat = _extract_feature(abs_path, recognizer=recognizer)
        linked_snap = snap_by_path.get(str(snap_path or "").strip())
        extras = []
        for extra in extra_photo_paths(abs_path):
            extra_url = build_url_fn(extra)
            if extra_url:
                extras.append({
                    "file": os.path.basename(extra),
                    "url": extra_url,
                    "feat": _extract_feature(extra, recognizer=recognizer),
                })
        candidates.append({
            "extras": extras,
            "alert": al,
            "alert_id": int(al["id"]),
            "snapshot_id": int(linked_snap["id"]) if linked_snap else None,
            "snapshot_path": snap_path,
            "snapshot_url": snap_url,
            "abs_path": abs_path,
            "feat": feat,
        })

    clusters = []
    grouped_ids = set()

    for cand in candidates:
        c_feat = cand["feat"]
        c_path = cand["snapshot_path"]
        c_date = cand["alert"].get("date", "")
        item = {
            "alert_id": cand["alert_id"],
            "snapshot_id": cand["snapshot_id"],
            "snapshot_url": cand["snapshot_url"],
            "snapshot_path": c_path,
            "track_id": cand["alert"].get("track_id"),
            "date": cand["alert"].get("date", ""),
            "time": cand["alert"].get("time", ""),
            "camera_name": cand["alert"].get("camera_name") or "Main Camera",
            "message": cand["alert"].get("message", ""),
            "extras": [{"file": x["file"], "url": x["url"]} for x in cand["extras"]],
        }

        # Best match against any member (not just the first capture) keeps one person in one group
        # when pose or lighting drifts between captures.
        best_grp, best_score = None, 0.0
        for grp in clusters:
            if c_path in grp["_paths"]:
                best_grp = grp
                break
            if c_feat is None:
                continue
            c_kind, c_vec = c_feat
            threshold = float(emb_threshold if c_kind == "emb" else hist_threshold)
            for m_kind, m_vec, m_date in grp["_feats"]:
                if m_kind != c_kind or (c_kind == "hist" and m_date != c_date):
                    continue
                score = _cosine(c_vec, m_vec)
                if score >= threshold and score > best_score:
                    best_grp, best_score = grp, score

        if best_grp is None:
            idx = len(clusters) + 1
            best_grp = {
                "cluster_id": f"grp_{idx}",
                "index": idx,
                "label": f"Unknown Visitor #{idx}",
                "_feats": [],
                "_paths": set(),
                "items": [],
            }
            clusters.append(best_grp)

        best_grp["items"].append(item)
        best_grp["_paths"].add(c_path)
        for feat in [c_feat] + [x["feat"] for x in cand["extras"]]:
            if feat is not None:
                best_grp["_feats"].append((feat[0], feat[1], c_date))
        grouped_ids.add(cand["alert_id"])

    # Enrich clusters with counts, unique preview thumbs, and optional match hint
    final_clusters = []
    for grp in clusters:
        suggestion = None
        embeddings = [vec for kind, vec, _ in grp["_feats"] if kind == "emb"]
        if recognizer is not None and embeddings and getattr(recognizer, "_gallery", None):
            try:
                best = None
                for vec in embeddings:
                    p_type, pid, pname, sim = recognizer.match_embedding(vec)
                    if p_type == "KNOWN" and pid and pid != "UNKNOWN" and (best is None or sim > best[2]):
                        best = (pid, pname, sim)
                if best is not None:
                    suggestion = {"employee_id": best[0], "name": best[1], "similarity": round(float(best[2]), 3)}
            except Exception as exc:
                log.debug("Cluster match hint lookup failed: %s", exc, exc_info=True)

        items = grp["items"]
        final_clusters.append({
            "cluster_id": grp["cluster_id"],
            "index": grp["index"],
            "label": grp["label"],
            "count": sum(1 + len(it["extras"]) for it in items),
            "alert_ids": [it["alert_id"] for it in items],
            "representative": items[0],
            "captures": items,
            "suggestion": suggestion,
        })

    return final_clusters, grouped_ids
