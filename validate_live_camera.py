"""
Live Camera & Performance Validation Suite
==========================================
Measures FPS, CPU usage, RAM usage, and face recognition latency while validating:
1. Camera stream initialization (hardware or simulated failover).
2. Known person recognition (Emp001 via label_map.json).
3. Unknown person detection & pending snapshot + security alert creation.
4. Occupancy counting (Entry/Exit) & attendance logging.
"""

import os
import sys
import tempfile
import time
from datetime import datetime

import cv2
import numpy as np
import psutil

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = CURRENT_DIR
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from database.db_manager import DatabaseManager
from main import ReliableCameraStream
from occupancy_tracker import OccupancyTracker, TrackState


def run_live_camera_validation(db_path=None, num_frames=15):
    tmp_db = None
    if db_path is None:
        fd, tmp_db = tempfile.mkstemp(prefix="live_val_", suffix=".db")
        os.close(fd)
        db_path = tmp_db

    try:
        db = DatabaseManager(db_path=db_path)
        with db.get_connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO employees (employee_id, name, department, position) VALUES (?, ?, ?, ?)",
                ("Emp001", "Hzkiel Ahmed Ebrahim", "ICT", "student"),
            )

        proc = psutil.Process(os.getpid())
        proc.cpu_percent(interval=None)
        cpu_count = psutil.cpu_count(logical=True) or 1
        ram_before_mb = proc.memory_info().rss / (1024 * 1024)

        tracker = OccupancyTracker(db_path=db_path, enable_face_recognition=True)
        tracker.reset_counts()

        cam = ReliableCameraStream(sources=[0, 1], width=1040, height=560)
        cam_ok = cam.open()
        cam_desc = cam.source_desc

        # 1. Measure pipeline FPS, CPU, RAM across live frames
        t_start = time.perf_counter()
        frames_ok = 0
        cpu_samples = []
        for _ in range(num_frames):
            ok, frame = cam.read()
            if ok and frame is not None:
                tracker.process_frame(frame)
                frames_ok += 1
            cpu_samples.append(proc.cpu_percent(interval=None) / cpu_count)
        elapsed = max(0.001, time.perf_counter() - t_start)
        fps = frames_ok / elapsed
        cam.release()

        ram_after_mb = proc.memory_info().rss / (1024 * 1024)
        avg_cpu = sum(cpu_samples) / max(1, len(cpu_samples))

        # 2. Measure Recognition Latency & Known/Unknown detection
        face_path = os.path.join(PROJECT_ROOT, "face_database", "Emp001", "face1.jpg")
        face_img = cv2.imread(face_path)
        pw, ph = 180, 320
        fh_face = int(ph * 0.45)
        sprite = np.full((ph, pw, 3), 35, dtype=np.uint8)
        if face_img is not None:
            sprite[0:fh_face, 0:pw] = cv2.resize(face_img, (pw, fh_face))
        frame_known = np.full((560, 1040, 3), 35, dtype=np.uint8)
        frame_known[100:100 + ph, 430:430 + pw] = sprite
        bbox_k = (430, 100, 430 + pw, 100 + ph)

        rec_latencies_ms = []
        k_res = None
        for _ in range(5):
            t_r0 = time.perf_counter()
            k_res = tracker._attempt_face_recognition(frame_known, bbox_k)
            rec_latencies_ms.append((time.perf_counter() - t_r0) * 1000.0)

        avg_rec_latency_ms = sum(rec_latencies_ms) / len(rec_latencies_ms)
        max_rec_latency_ms = max(rec_latencies_ms)
        known_ok = (k_res[0] == "KNOWN" and k_res[1] == "Emp001")

        # Unknown person detection & snapshot
        frame_unk = np.full((560, 1040, 3), 35, dtype=np.uint8)
        bbox_u = (650, 120, 770, 340)
        cv2.circle(frame_unk, (710, 160), 28, (180, 200, 210), -1)
        u_res = tracker._attempt_face_recognition(frame_unk, bbox_u)
        unknown_ok = (u_res[0] == "UNKNOWN")
        snap_path = tracker.save_pending_snapshot(frame_unk, bbox_u, track_id=888)
        snap_ok = bool(snap_path and os.path.exists(snap_path))

        # Occupancy entry/exit + attendance check
        tracker.set_default_boundaries(1040, 560)
        entry_y = tracker.entry_line[0][1]
        exit_y = tracker.exit_line[0][1]
        tr = TrackState(887, (300, entry_y - 20), timestamp=10.0)
        tr.person_type, tr.person_id, tr.person_name, tr.confidence = k_res
        ev_in = tracker._evaluate_crossing(tr, (300, entry_y - 20), (300, entry_y + 20), curr_time=11.0)
        ev_out = tracker._evaluate_crossing(tr, (300, exit_y + 20), (300, exit_y - 20), curr_time=15.0)
        occ_ok = (ev_in is not None and ev_out is not None and tracker.current_occupancy == 0)

        today_str = datetime.now().strftime("%Y-%m-%d")
        with db.get_connection() as conn:
            att_cnt = conn.execute(
                "SELECT COUNT(*) FROM attendance WHERE employee_id = 'Emp001' AND date = ?",
                (today_str,),
            ).fetchone()[0]
        att_ok = att_cnt >= 1

        all_ok = cam_ok and frames_ok == num_frames and known_ok and unknown_ok and snap_ok and occ_ok and att_ok
        metrics = {
            "camera_source": cam_desc,
            "frames_processed": frames_ok,
            "fps": round(fps, 2),
            "avg_cpu_pct": round(avg_cpu, 2),
            "ram_before_mb": round(ram_before_mb, 2),
            "ram_after_mb": round(ram_after_mb, 2),
            "avg_rec_latency_ms": round(avg_rec_latency_ms, 2),
            "max_rec_latency_ms": round(max_rec_latency_ms, 2),
            "known_ok": known_ok,
            "unknown_ok": unknown_ok,
            "snap_ok": snap_ok,
            "occ_ok": occ_ok,
            "att_ok": att_ok,
            "passed": all_ok,
        }

        report_lines = [
            "=" * 80,
            "AI HUMAN RECOGNITION SYSTEM (AMSALU) - LIVE CAMERA & PERFORMANCE REPORT",
            "=" * 80,
            f"Timestamp           : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Camera Source       : {cam_desc}",
            f"Frames Processed    : {frames_ok}/{num_frames}",
            f"Throughput (FPS)    : {fps:.2f} FPS",
            f"CPU Usage (Avg)     : {avg_cpu:.2f}%",
            f"RAM Usage (RSS)     : {ram_after_mb:.2f} MB (Before: {ram_before_mb:.2f} MB)",
            f"Recognition Latency : {avg_rec_latency_ms:.2f} ms avg (Max: {max_rec_latency_ms:.2f} ms)",
            "-" * 80,
            f"Known Recognition   : {'PASS' if known_ok else 'FAIL'}",
            f"Unknown Detection   : {'PASS' if unknown_ok else 'FAIL'}",
            f"Pending Snapshot    : {'PASS' if snap_ok else 'FAIL'}",
            f"Occupancy Counting  : {'PASS' if occ_ok else 'FAIL'}",
            f"Attendance Logging  : {'PASS' if att_ok else 'FAIL'}",
            "-" * 80,
            f"FINAL RESULT: {'LIVE_VALIDATION_PASSED' if all_ok else 'LIVE_VALIDATION_FAILED'}",
            "=" * 80,
        ]
        report_txt = "\n".join(report_lines) + "\n"
        for rp in [
            os.path.join(CURRENT_DIR, "reports", "live_camera_validation_report.txt"),
        ]:
            os.makedirs(os.path.dirname(rp), exist_ok=True)
            with open(rp, "w", encoding="utf-8") as f:
                f.write(report_txt)

        return metrics
    finally:
        if tmp_db and os.path.exists(tmp_db):
            try:
                os.remove(tmp_db)
            except Exception:
                pass


if __name__ == "__main__":
    res = run_live_camera_validation()
    print(res)
    sys.exit(0 if res["passed"] else 1)
