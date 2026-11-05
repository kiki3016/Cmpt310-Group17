"""Object detector: finds objects in the camera image."""
from .segment import BoxDetection, find_box, preprocess, threshold_objects

__all__ = ["BoxDetection", "find_box", "preprocess", "threshold_objects"]
