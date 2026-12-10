"""Single-PC Multi-Camera Capture, Tracking, and Coordination Engine."""

from camera_engine.coordinator import OccupancyCoordinator
from camera_engine.manager import MultiCameraManager

__all__ = ["MultiCameraManager", "OccupancyCoordinator"]
