"""
Recognition Accuracy, Threshold Sweep & Subgroup Evaluation Tool
================================================================
Runs the configured recognizer (lbph | sface | arcface_onnx) over a labeled
directory of test images (<test_dir>/<employee_id>/*.jpg, with optional
_unknown* folders for impostor/negative probes) and computes:
- Accuracy, precision, recall, F1, FAR, FRR, wrong-identity rate, uncertain count
- Threshold sweep (--sweep) with estimated Equal Error Rate (EER)
- Per-subgroup metrics (--metadata-csv) for demographic/lighting evaluation
- Optional JSON report export (--json-out)
"""

import argparse
import csv
import json
import os
import sys
import tempfile

import cv2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.db_manager import DatabaseManager, get_face_database_dir, load_settings  # noqa: E402
from inference.face_recognizer import ALLOWED_IMAGE_EXTENSIONS, StagedFaceRecognizer  # noqa: E402


def _compute_metrics(outcomes):
    """
    Compute recognition metrics from a sequence of (expected_known, label_id, p_type, p_id) tuples.
    """
    total = len(outcomes)
    tp = 0
    wrong_id = 0
    missed = 0
    uncertain = 0
    fa_unk = 0
    tr = 0
    p_known = 0
    p_unknown = 0

    for expected_known, label_id, p_type, p_id in outcomes:
        if p_type == "UNCERTAIN":
            uncertain += 1
        if expected_known:
            p_known += 1
            if p_type == "KNOWN" and p_id == label_id:
                tp += 1
            elif p_type == "KNOWN":
                wrong_id += 1
            else:
                missed += 1
        else:
            p_unknown += 1
            if p_type == "KNOWN":
                fa_unk += 1
            else:
                tr += 1

    correct = tp + tr
    total_wrong_id = wrong_id + fa_unk
    predicted_known = tp + wrong_id + fa_unk
    precision = (tp / predicted_known) if predicted_known > 0 else 0.0
    recall = (tp / p_known) if p_known > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    far = (fa_unk / p_unknown) if p_unknown > 0 else ((wrong_id / p_known) if p_known > 0 else 0.0)
    frr = (missed / p_known) if p_known > 0 else 0.0

    return {
        "total": total,
        "known_probes": p_known,
        "unknown_probes": p_unknown,
        "correct": correct,
        "accuracy_pct": round((correct / total) * 100.0, 2) if total else 0.0,
        "wrong_identity_count": total_wrong_id,
        "wrong_identity_pct": round((total_wrong_id / total) * 100.0, 2) if total else 0.0,
        "missed_count": missed,
        "uncertain_count": uncertain,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "far": round(far, 4),
        "frr": round(frr, 4),
    }


def _load_metadata_csv(csv_path):
    """
    Load optional subgroup metadata CSV keyed by `employee_id` and/or `filename`.
    Returns (by_filename, by_employee, subgroup_columns).
    """
    by_filename = {}
    by_employee = {}
    subgroup_cols = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return by_filename, by_employee, subgroup_cols
        subgroup_cols = [c for c in reader.fieldnames if c and c not in ("employee_id", "filename")]
        for row in reader:
            attrs = {c: str(row.get(c) or "").strip() for c in subgroup_cols if str(row.get(c) or "").strip()}
            if not attrs:
                continue
            fname = str(row.get("filename") or "").strip().replace("\\", "/")
            emp_id = str(row.get("employee_id") or "").strip()
            if fname:
                by_filename[fname] = attrs
                by_filename.setdefault(os.path.basename(fname), attrs)
            if emp_id:
                by_employee[emp_id] = attrs
    return by_filename, by_employee, subgroup_cols


def _compute_subgroup_metrics(samples, outcomes, metadata_csv):
    """Compute per-subgroup metrics using metadata CSV mappings."""
    if not metadata_csv:
        return {}
    by_filename, by_employee, subgroup_cols = _load_metadata_csv(metadata_csv)
    if not subgroup_cols:
        return {}

    grouped = {}
    for sample, outcome in zip(samples, outcomes, strict=True):
        label_id = sample["label_id"]
        fname = sample["filename"]
        rel_key = f"{label_id}/{fname}"
        attrs = {}
        if label_id in by_employee:
            attrs.update(by_employee[label_id])
        if fname in by_filename:
            attrs.update(by_filename[fname])
        if rel_key in by_filename:
            attrs.update(by_filename[rel_key])

        for col in subgroup_cols:
            val = attrs.get(col)
            if val:
                grouped.setdefault(f"{col}={val}", []).append(outcome)

    return {group_key: _compute_metrics(group_outcomes) for group_key, group_outcomes in sorted(grouped.items())}


def _resolve_gallery_dir(test_dir, gallery_dir):
    if gallery_dir:
        return gallery_dir
    default_dir = get_face_database_dir()
    if os.path.isdir(default_dir):
        if os.path.abspath(test_dir) == os.path.abspath(default_dir):
            return default_dir
        test_emp_ids = {
            d for d in os.listdir(test_dir)
            if os.path.isdir(os.path.join(test_dir, d)) and not d.startswith("_")
        }
        default_emp_ids = {
            d for d in os.listdir(default_dir)
            if os.path.isdir(os.path.join(default_dir, d)) and not d.startswith("_")
        }
        if test_emp_ids & default_emp_ids:
            return default_dir
    return test_dir


def _collect_samples(test_dir, rec):
    """Read labeled test images once and extract embeddings for embedding backends."""
    samples = []
    use_embeddings = rec.active_backend in ("sface", "arcface_onnx")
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
            vec = rec.extract_embedding(img, allow_unaligned=False) if use_embeddings else None
            samples.append(
                {
                    "label_id": label_id,
                    "filename": fname,
                    "expected_known": expected_known,
                    "img": None if use_embeddings else img,
                    "vec": vec,
                }
            )
    return samples


def _evaluate_samples(rec, samples):
    """Run recognition over pre-collected samples at current recognizer thresholds."""
    use_embeddings = rec.active_backend in ("sface", "arcface_onnx")
    outcomes = []
    for s in samples:
        if use_embeddings:
            if s["vec"] is None:
                p_type, p_id = "UNKNOWN", "UNKNOWN"
            else:
                p_type, p_id, _, _ = rec.match_embedding(s["vec"])
        else:
            p_type, p_id, _, _ = rec.recognize_crop(s["img"])
        outcomes.append((s["expected_known"], s["label_id"], p_type, p_id))
    return outcomes


def _estimate_eer(sweep_rows):
    """Estimate Equal Error Rate (FAR == FRR) and corresponding threshold from sweep rows."""
    if not sweep_rows:
        return None, None
    for i in range(len(sweep_rows) - 1):
        r1 = sweep_rows[i]
        r2 = sweep_rows[i + 1]
        d1 = r1["far"] - r1["frr"]
        d2 = r2["far"] - r2["frr"]
        if d1 == 0.0:
            return r1["far"], r1["threshold"]
        if d1 * d2 <= 0.0:
            denom = abs(d1) + abs(d2)
            alpha = (abs(d1) / denom) if denom > 1e-12 else 0.5
            eer = r1["far"] + alpha * (r2["far"] - r1["far"])
            thresh = r1["threshold"] + alpha * (r2["threshold"] - r1["threshold"])
            return round(eer, 4), round(thresh, 4)

    closest = min(sweep_rows, key=lambda r: abs(r["far"] - r["frr"]))
    return round((closest["far"] + closest["frr"]) / 2.0, 4), closest["threshold"]


def _build_threshold_grid(min_thresh, max_thresh, step):
    if step <= 0:
        raise ValueError("step must be positive")
    thresholds = []
    cur = float(min_thresh)
    limit = float(max_thresh) + (float(step) * 1e-6)
    while cur <= limit:
        thresholds.append(round(cur, 4))
        cur += float(step)
    return thresholds


def _setup_recognizer(test_dir, backend, gallery_dir):
    fd, tmp_db = tempfile.mkstemp(prefix="eval_rec_", suffix=".db")
    os.close(fd)

    db = DatabaseManager(db_path=tmp_db)
    settings = load_settings()
    settings.setdefault("recognition", {})["backend"] = backend

    resolved_gallery = _resolve_gallery_dir(test_dir, gallery_dir)
    for root_dir in (test_dir, resolved_gallery):
        if root_dir and os.path.isdir(root_dir):
            for emp_id in sorted(os.listdir(root_dir)):
                emp_path = os.path.join(root_dir, emp_id)
                if os.path.isdir(emp_path) and not emp_id.startswith("_"):
                    db.upsert_employee(emp_id, emp_id)

    rec = StagedFaceRecognizer(db, settings=settings)
    if rec.active_backend in ("sface", "arcface_onnx"):
        rec.rebuild_embeddings(face_db_dir=resolved_gallery)
    return rec, tmp_db


def _cleanup_temp_db(tmp_db):
    if tmp_db and os.path.exists(tmp_db):
        try:
            os.remove(tmp_db)
        except OSError:
            pass


def evaluate_directory(test_dir, backend="lbph", gallery_dir=None, metadata_csv=None):
    """Evaluate recognition accuracy and biometric error rates on a labeled test directory."""
    tmp_db = None
    try:
        rec, tmp_db = _setup_recognizer(test_dir, backend, gallery_dir)
        samples = _collect_samples(test_dir, rec)
        outcomes = _evaluate_samples(rec, samples)
        metrics = _compute_metrics(outcomes)
        res = {
            "requested_backend": backend,
            "active_backend": rec.active_backend,
            **metrics,
        }
        if metadata_csv:
            res["subgroups"] = _compute_subgroup_metrics(samples, outcomes, metadata_csv)
        return res
    finally:
        _cleanup_temp_db(tmp_db)


def sweep_thresholds(
    test_dir,
    backend="sface",
    gallery_dir=None,
    min_thresh=0.20,
    max_thresh=0.80,
    step=0.02,
    metadata_csv=None,
):
    """Sweep recognition thresholds across [min_thresh, max_thresh] and estimate EER."""
    tmp_db = None
    try:
        rec, tmp_db = _setup_recognizer(test_dir, backend, gallery_dir)
        samples = _collect_samples(test_dir, rec)
        baseline_outcomes = _evaluate_samples(rec, samples)
        baseline_metrics = _compute_metrics(baseline_outcomes)
        if metadata_csv:
            baseline_metrics["subgroups"] = _compute_subgroup_metrics(samples, baseline_outcomes, metadata_csv)

        thresholds = _build_threshold_grid(min_thresh, max_thresh, step)
        sweep_rows = []
        orig_sim = rec.similarity_threshold
        orig_conf = rec.conf_threshold
        try:
            for thresh in thresholds:
                if rec.active_backend in ("sface", "arcface_onnx"):
                    rec.similarity_threshold = thresh
                else:
                    rec.conf_threshold = thresh
                outcomes = _evaluate_samples(rec, samples)
                row = {"threshold": thresh, **_compute_metrics(outcomes)}
                sweep_rows.append(row)
        finally:
            rec.similarity_threshold = orig_sim
            rec.conf_threshold = orig_conf

        eer, eer_thresh = _estimate_eer(sweep_rows)
        return {
            "requested_backend": backend,
            "active_backend": rec.active_backend,
            "total": len(samples),
            "eer": eer,
            "eer_threshold": eer_thresh,
            "baseline": baseline_metrics,
            "sweep": sweep_rows,
        }
    finally:
        _cleanup_temp_db(tmp_db)


def main():
    parser = argparse.ArgumentParser(description="Evaluate face recognition accuracy and sweep thresholds.")
    parser.add_argument("--test-dir", default=get_face_database_dir())
    parser.add_argument("--gallery-dir", default=None, help="Optional gallery directory (defaults to face_database or test-dir)")
    parser.add_argument("--backend", default="lbph", choices=["lbph", "sface", "arcface_onnx"])
    parser.add_argument("--sweep", action="store_true", help="Run threshold sweep and estimate EER")
    parser.add_argument("--min-thresh", type=float, default=0.20)
    parser.add_argument("--max-thresh", type=float, default=0.80)
    parser.add_argument("--step", type=float, default=0.02)
    parser.add_argument("--metadata-csv", default=None, help="Optional CSV mapping employee_id or filename to subgroups")
    parser.add_argument("--json-out", default=None, help="Optional output path to write JSON evaluation report")
    args = parser.parse_args()

    if args.sweep:
        res = sweep_thresholds(
            args.test_dir,
            backend=args.backend,
            gallery_dir=args.gallery_dir,
            min_thresh=args.min_thresh,
            max_thresh=args.max_thresh,
            step=args.step,
            metadata_csv=args.metadata_csv,
        )
        print(f"requested_backend       : {res['requested_backend']}")
        print(f"active_backend          : {res['active_backend']}")
        print(f"total                   : {res['total']}")
        print(f"estimated_eer           : {res['eer']} (at threshold={res['eer_threshold']})")
        print("\nthresh  | acc%   | prec   | rec    | f1     | FAR    | FRR")
        print("-" * 64)
        for row in res["sweep"]:
            print(
                f"{row['threshold']:<7.2f} | {row['accuracy_pct']:<6.2f} | {row['precision']:<6.4f} | "
                f"{row['recall']:<6.4f} | {row['f1']:<6.4f} | {row['far']:<6.4f} | {row['frr']:<6.4f}"
            )
        subgroups = res["baseline"].get("subgroups") or {}
    else:
        res = evaluate_directory(
            args.test_dir,
            backend=args.backend,
            gallery_dir=args.gallery_dir,
            metadata_csv=args.metadata_csv,
        )
        for k, v in res.items():
            if k != "subgroups":
                print(f"{k:<24}: {v}")
        subgroups = res.get("subgroups") or {}

    if subgroups:
        print("\nSubgroup Breakdown:")
        print("subgroup                 | n   | acc%   | FAR    | FRR    | f1")
        print("-" * 68)
        for name, gm in subgroups.items():
            print(
                f"{name:<24} | {gm['total']:<3} | {gm['accuracy_pct']:<6.2f} | "
                f"{gm['far']:<6.4f} | {gm['frr']:<6.4f} | {gm['f1']:<6.4f}"
            )

    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
