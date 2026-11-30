"""Object detector: finds objects in the camera image."""
from .features import FEATURE_NAMES, extract_features, feature_vector
from .segment import (
    BoxDetection,
    Detection,
    DetectionResult,
    clean_mask,
    detect,
    boxes_mask,
    find_box,
    find_boxes,
    find_objects,
    kmeans_foreground,
    kmeans_objects,
    preprocess,
    threshold_objects,
)

__all__ = [
    "BoxDetection", "Detection", "DetectionResult",
    "boxes_mask", "clean_mask", "detect", "find_box", "find_boxes", "find_objects", "preprocess", "threshold_objects",
    "kmeans_foreground", "kmeans_objects",
    "FEATURE_NAMES", "extract_features", "feature_vector",
]

from .seeing import SeenBox, SeenObject, SeenScene, Seeing  # noqa: E402  (needs classifier)

__all__ += ["Seeing", "SeenBox", "SeenObject", "SeenScene"]
