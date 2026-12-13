"""
Unknown-Person Snapshot Clustering & Gallery Grouping
=====================================================
Groups active unknown/identity security alert snapshots belonging to the same
individual using SFace neural embeddings (with safe perceptual fallback and
mtime caching) so operators can review a whole photo gallery, remove non-matching
images, and approve & assign all matching alerts in one bulk operation.
"""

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
        if str(al.get("status", "")).upper() != "ACTIVE":
            continue
        a_type = str(al.get("alert_type", "")).upper()
        if a_type not in ("UNKNOWN_PERSON", "MULTIPLE_ID", "SPOOF_ATTEMPT") and "UNKNOWN" not in a_type:
            continue
        snap_path = al.get("snapshot_path")
        snap_url = al.get("snapshot_url") or (build_url_fn(snap_path) if snap_path else "")
        abs_path = resolve_path_fn(snap_path) if snap_path else None
        if not snap_url or not abs_path:
            continue
        feat = _extract_feature(abs_path, recognizer=recognizer)
        linked_snap = snap_by_path.get(str(snap_path or "").strip())
        candidates.append({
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
        placed = False
        c_feat = cand["feat"]
        c_path = cand["snapshot_path"]
        c_date = cand["alert"].get("date", "")

        for grp in clusters:
            # Exact same snapshot path always belongs to same cluster
            if c_path and c_path in grp["_paths"]:
                placed = True
            elif c_feat is not None and grp["_rep_feat"] is not None:
                c_kind, c_vec = c_feat
                g_kind, g_vec = grp["_rep_feat"]
                if c_kind == g_kind == "emb" and _cosine(c_vec, g_vec) >= float(emb_threshold):
                    placed = True
                elif c_kind == g_kind == "hist" and c_date == grp["_date"] and _cosine(c_vec, g_vec) >= float(hist_threshold):
                    placed = True

            if placed:
                grp["items"].append({
                    "alert_id": cand["alert_id"],
                    "snapshot_id": cand["snapshot_id"],
                    "snapshot_url": cand["snapshot_url"],
                    "snapshot_path": c_path,
                    "track_id": cand["alert"].get("track_id"),
                    "date": cand["alert"].get("date", ""),
                    "time": cand["alert"].get("time", ""),
                    "camera_name": cand["alert"].get("camera_name") or "Main Camera",
                    "message": cand["alert"].get("message", ""),
                })
                grp["_paths"].add(c_path)
                grouped_ids.add(cand["alert_id"])
                break

        if not placed:
            idx = len(clusters) + 1
            clusters.append({
                "cluster_id": f"grp_{idx}",
                "index": idx,
                "label": f"Unknown Visitor #{idx}",
                "_rep_feat": c_feat,
                "_date": c_date,
                "_paths": {c_path},
                "items": [{
                    "alert_id": cand["alert_id"],
                    "snapshot_id": cand["snapshot_id"],
                    "snapshot_url": cand["snapshot_url"],
                    "snapshot_path": c_path,
                    "track_id": cand["alert"].get("track_id"),
                    "date": cand["alert"].get("date", ""),
                    "time": cand["alert"].get("time", ""),
                    "camera_name": cand["alert"].get("camera_name") or "Main Camera",
                    "message": cand["alert"].get("message", ""),
                }],
            })
            grouped_ids.add(cand["alert_id"])

    # Enrich clusters with counts, unique preview thumbs, and optional match hint
    final_clusters = []
    for grp in clusters:
        seen_urls = set()
        unique_items = []
        for it in grp["items"]:
            unique_items.append(it)
            if it["snapshot_url"] not in seen_urls:
                seen_urls.add(it["snapshot_url"])

        suggestion = None
        if recognizer is not None and grp["_rep_feat"] is not None and grp["_rep_feat"][0] == "emb":
            try:
                if getattr(recognizer, "_gallery", None):
                    p_type, pid, pname, sim = recognizer.match_embedding(grp["_rep_feat"][1])
                    if p_type == "KNOWN" and pid and pid != "UNKNOWN":
                        suggestion = {"employee_id": pid, "name": pname, "similarity": round(float(sim), 3)}
            except Exception as exc:
                log.debug("Cluster match hint lookup failed: %s", exc, exc_info=True)

        final_clusters.append({
            "cluster_id": grp["cluster_id"],
            "index": grp["index"],
            "label": grp["label"],
            "count": len(unique_items),
            "alert_ids": [it["alert_id"] for it in unique_items],
            "representative": unique_items[0],
            "captures": unique_items,
            "suggestion": suggestion,
        })

    return final_clusters, grouped_ids
