"""CUDA device resolution and GPU telemetry helpers with safe CPU fallback."""

import json
import logging
import os

log = logging.getLogger("visionguard.gpu")


def resolve_device(pref="auto", half=True):
    """
    Resolve target PyTorch device and FP16 flag.

    Returns (device_str, use_half) where half is always False on CPU.
    """
    pref_str = "auto" if pref is None else str(pref).strip().lower()
    want_cuda = pref_str in ("auto", "") or pref_str.startswith("cuda") or pref_str.isdigit()

    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception as exc:
        cuda_ok = False
        if want_cuda:
            log.warning("PyTorch CUDA probe failed (%s); falling back to CPU", exc)

    if want_cuda and cuda_ok:
        if pref_str in ("auto", ""):
            dev = "cuda:0"
        elif pref_str.isdigit():
            dev = f"cuda:{pref_str}"
        else:
            dev = pref_str
        return dev, bool(half)

    if want_cuda and pref_str not in ("cpu",):
        log.warning("CUDA requested (%s) but unavailable; using CPU", pref_str or "auto")
    return "cpu", False


def _read_compute_json(project_root=None):
    root = project_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "runtime", "compute.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def get_gpu_status(project_root=None):
    """
    Return safe GPU & CUDA runtime telemetry for /system-health and /api/health/gpu.

    Uses pynvml (nvidia-ml-py) when available and falls back to torch.cuda.mem_get_info().
    Never raises on CPU-only or driver-less hosts.
    """
    status = {
        "cuda_available": False,
        "device_name": "CPU",
        "torch_version": "unknown",
        "cuda_version": None,
        "vram_used_mb": None,
        "vram_total_mb": None,
        "vram_free_mb": None,
        "gpu_util_pct": None,
        "driver_version": None,
        "compute_profile": _read_compute_json(project_root),
        "telemetry_source": "none",
    }

    try:
        import torch

        status["torch_version"] = str(getattr(torch, "__version__", "unknown"))
        status["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
        status["cuda_available"] = bool(torch.cuda.is_available())
        if status["cuda_available"]:
            status["device_name"] = torch.cuda.get_device_name(0)
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                status["vram_total_mb"] = round(total_b / (1024 * 1024), 1)
                status["vram_free_mb"] = round(free_b / (1024 * 1024), 1)
                status["vram_used_mb"] = round((total_b - free_b) / (1024 * 1024), 1)
                status["telemetry_source"] = "torch.cuda"
            except Exception:
                pass
    except Exception:
        pass

    # Enrich with pynvml (nvidia-ml-py) if installed and driver responds
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="ignore")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            drv = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(drv, bytes):
                drv = drv.decode("utf-8", errors="ignore")

            status["device_name"] = status["device_name"] if status["cuda_available"] else str(name)
            status["vram_used_mb"] = round(mem.used / (1024 * 1024), 1)
            status["vram_total_mb"] = round(mem.total / (1024 * 1024), 1)
            status["vram_free_mb"] = round(mem.free / (1024 * 1024), 1)
            status["gpu_util_pct"] = int(util.gpu)
            status["driver_version"] = str(drv)
            status["telemetry_source"] = "pynvml"
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        pass

    return status
