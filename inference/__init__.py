"""GPU device resolution, telemetry, inference engine, and staged face recognition."""

from inference.device import get_gpu_status, resolve_device
from inference.engine import InferenceEngine

__all__ = ["InferenceEngine", "get_gpu_status", "resolve_device"]
