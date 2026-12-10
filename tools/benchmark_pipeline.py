"""
Multi-Camera Full Pipeline Benchmark Tool
========================================
Runs N concurrent simulated or video-file camera pipelines through
MultiCameraManager and reports per-camera FPS, dropped frames, CPU %, and VRAM.
"""

import argparse
import json
import os
import sys
import tempfile
import time

import psutil

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from camera_engine.manager import MultiCameraManager  # noqa: E402
from database.db_manager import DatabaseManager, load_settings  # noqa: E402
from inference.device import get_gpu_status  # noqa: E402


def run_pipeline_benchmark(num_cameras=2, duration_sec=15.0, video_source=None, device="auto", target_fps=15):
    fd, tmp_db = tempfile.mkstemp(prefix="bench_pipe_", suffix=".db")
    os.close(fd)
    try:
        db = DatabaseManager(db_path=tmp_db)
        settings = load_settings()
        settings["inference"]["device"] = device
        settings["inference"]["target_fps_per_camera"] = int(target_fps)
        settings["cameras"] = [
            {
                "id": f"bench_cam_{i}",
                "name": f"Bench Cam #{i}",
                "source": video_source if video_source else 990 + i,  # force simulated failover if no file
                "loop": bool(video_source),
                "enabled": True,
                "role": "entry_exit",
                "direction_mode": "bidirectional",
                "capture_width": 1040,
                "capture_height": 560,
                "enable_simulated_fallback": True,
            }
            for i in range(num_cameras)
        ]

        mgr = MultiCameraManager(db=db, settings=settings, cloud_dashboard_only=False, project_root=PROJECT_ROOT)
        mgr.lock_path = tmp_db + ".lock"
        mgr.start()

        # Wait up to 15s for every camera pipeline to complete its first warmup frame
        deadline = time.time() + 15.0
        while time.time() < deadline:
            statuses = mgr.get_camera_list()
            if statuses and all(c.get("processed_frames", 0) >= 1 for c in statuses):
                break
            time.sleep(0.25)

        proc = psutil.Process(os.getpid())
        proc.cpu_percent(interval=None)
        time.sleep(max(2.0, float(duration_sec)))
        cpu_pct = round(proc.cpu_percent(interval=None) / (psutil.cpu_count() or 1), 1)
        cam_status = mgr.get_camera_list()
        gpu_status = get_gpu_status(PROJECT_ROOT)
        mgr.shutdown()

        return {
            "num_cameras": num_cameras,
            "duration_sec": duration_sec,
            "cpu_pct": cpu_pct,
            "gpu": gpu_status,
            "cameras": cam_status,
        }
    finally:
        for p in (tmp_db, tmp_db + ".lock"):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass


def main():
    parser = argparse.ArgumentParser(description="Benchmark multi-camera pipeline throughput.")
    parser.add_argument("--cameras", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--video", default=None, help="Optional video file path to loop on all cameras")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fps", type=int, default=15)
    args = parser.parse_args()

    res = run_pipeline_benchmark(
        num_cameras=args.cameras,
        duration_sec=args.seconds,
        video_source=args.video,
        device=args.device,
        target_fps=args.fps,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
