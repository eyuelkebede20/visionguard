"""
YOLOv8 Inference Benchmark Tool (CPU vs CUDA, Batch Sizes & Multi-Instance)
=============================================================================
Replaces planning estimates with real measurements on this machine:
mean/p95 ms per frame, effective FPS, peak VRAM (MB), and process CPU %.
"""

import argparse
import os
import statistics
import sys
import time

import numpy as np
import psutil

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from inference.device import get_gpu_status  # noqa: E402
from inference.engine import InferenceEngine  # noqa: E402


def benchmark_config(model_path, device, half, imgsz, batch_size, iterations=30):
    engine = InferenceEngine(model_path=model_path, device=device, half=half, imgsz=imgsz)
    if engine.device != device and device.startswith("cuda"):
        return None

    frames = [np.random.randint(0, 255, (560, 1040, 3), dtype=np.uint8) for _ in range(batch_size)]
    # Warmup
    for _ in range(5):
        engine.predict(frames[0] if batch_size == 1 else frames)

    try:
        import torch

        if engine.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    latencies_ms = []

    for _ in range(iterations):
        t0 = time.perf_counter()
        engine.predict(frames[0] if batch_size == 1 else frames)
        if engine.device.startswith("cuda"):
            try:
                import torch

                torch.cuda.synchronize()
            except Exception:
                pass
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    cpu_pct = round(proc.cpu_percent(interval=None) / (psutil.cpu_count() or 1), 1)
    peak_vram_mb = None
    try:
        import torch

        if engine.device.startswith("cuda") and torch.cuda.is_available():
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    except Exception:
        pass

    mean_batch_ms = statistics.mean(latencies_ms)
    p95_batch_ms = sorted(latencies_ms)[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))]
    per_frame_ms = mean_batch_ms / float(batch_size)
    fps = 1000.0 / max(0.01, per_frame_ms)

    return {
        "device": engine.device,
        "half": engine.half,
        "imgsz": imgsz,
        "batch": batch_size,
        "mean_batch_ms": round(mean_batch_ms, 2),
        "p95_batch_ms": round(p95_batch_ms, 2),
        "per_frame_ms": round(per_frame_ms, 2),
        "throughput_fps": round(fps, 1),
        "peak_torch_vram_mb": peak_vram_mb,
        "cpu_pct": cpu_pct,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark YOLOv8n on CPU and CUDA.")
    parser.add_argument("--imgsz", type=int, default=480)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()

    model_path = os.path.join(PROJECT_ROOT, "yolov8n.pt")
    gpu_info = get_gpu_status(PROJECT_ROOT)
    print("Host GPU:", gpu_info.get("device_name"), "| CUDA available:", gpu_info.get("cuda_available"))

    cases = [("cpu", False, 1), ("cpu", False, 2)]
    if gpu_info.get("cuda_available"):
        cases.extend([
            ("cuda:0", True, 1),
            ("cuda:0", True, 2),
            ("cuda:0", True, 4),
        ])

    print(f"{'Device':<8} {'FP16':<6} {'Batch':<6} {'BatchMean(ms)':<14} {'P95(ms)':<10} {'PerFrame(ms)':<13} {'FPS':<8} {'VRAM(MB)':<10} {'CPU%'}")
    print("-" * 92)
    for dev, half, bs in cases:
        res = benchmark_config(model_path, dev, half, args.imgsz, bs, iterations=args.iterations)
        if res is None:
            continue
        print(
            f"{res['device']:<8} {str(res['half']):<6} {res['batch']:<6} "
            f"{res['mean_batch_ms']:<14} {res['p95_batch_ms']:<10} {res['per_frame_ms']:<13} "
            f"{res['throughput_fps']:<8} {str(res['peak_torch_vram_mb']):<10} {res['cpu_pct']}"
        )


if __name__ == "__main__":
    main()
