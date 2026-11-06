"""Object detector: finds objects in the camera image."""
from .features import FEATURE_NAMES, extract_features, feature_vector
from .segment import (
    BoxDetection,
    Detection,
    DetectionResult,
    clean_mask,
    detect,
    find_box,
    find_objects,
    preprocess,
    threshold_objects,
)

__all__ = [
    "BoxDetection", "Detection", "DetectionResult",
    "clean_mask", "detect", "find_box", "find_objects", "preprocess", "threshold_objects",
    "FEATURE_NAMES", "extract_features", "feature_vector",
]
