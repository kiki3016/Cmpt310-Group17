"""Measure colour and shape features for one detected blob.

Everything here is computed from the image only (never from the Scene), so
the same code runs at training time and when the robot is used for real.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .segment import Detection

COLOUR_FEATURES = [
    "hue_cos", "hue_sin",   # mean hue as a direction (hue wraps: red is near 0 AND 360)
    "sat_mean",             # 0-1, unaffected by our lighting
    "val_mean",             # 0-1 brightness, DOES change with lighting
    "chroma_r", "chroma_g", # R/(R+G+B), G/(R+G+B): colour with brightness divided out
]
SHAPE_FEATURES = [
    "area",              # pixels (similar for all shapes by design; mostly size)
    "circularity",       # 4*pi*A/P^2: circle ~0.9, square ~0.78, triangle ~0.6
    "n_vertices",        # corners after polygon simplification
    "solidity",          # A / convex hull area (dips for merged blobs)
    "rect_fill",         # A / min rotated rectangle: square ~1, circle ~0.79, triangle ~0.5
    "circle_fill",       # A / min enclosing circle: circle ~1, square ~0.64, triangle ~0.41
    "triangle_fill",     # A / min enclosing triangle: triangle ~1
    "aspect",            # short / long side of the min rotated rectangle
]
FEATURE_NAMES = COLOUR_FEATURES + SHAPE_FEATURES


def _interior(mask: np.ndarray, px: int = 2) -> np.ndarray:
    """Shrink the mask by ``px`` so edge pixels (a table/object blend) don't
    skew the mean colour. Falls back to the full mask for tiny blobs."""
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    inner = cv2.erode(mask.astype(np.uint8), k).astype(bool)
    return inner if inner.sum() >= 30 else mask


def colour_features(det: Detection, image_rgb: np.ndarray, hsv: np.ndarray) -> dict:
    m = _interior(det.mask)
    h = hsv[..., 0][m].astype(np.float64) * (2 * math.pi / 180.0)  # OpenCV hue 0-179 -> radians
    s = hsv[..., 1][m].astype(np.float64) / 255.0
    v = hsv[..., 2][m].astype(np.float64) / 255.0
    rgb = image_rgb[m].astype(np.float64)
    total = rgb.sum(axis=1)
    total[total == 0] = 1.0
    return {
        "hue_cos": float(np.cos(h).mean()),
        "hue_sin": float(np.sin(h).mean()),
        "sat_mean": float(s.mean()),
        "val_mean": float(v.mean()),
        "chroma_r": float((rgb[:, 0] / total).mean()),
        "chroma_g": float((rgb[:, 1] / total).mean()),
    }


def shape_features(det: Detection) -> dict:
    c = det.contour
    area = cv2.contourArea(c)
    perim = cv2.arcLength(c, True)
    hull_area = cv2.contourArea(cv2.convexHull(c))
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    _, radius = cv2.minEnclosingCircle(c)
    tri_area, _ = cv2.minEnclosingTriangle(c.astype(np.float32))
    approx = cv2.approxPolyDP(c, 0.04 * perim, True)
    return {
        "area": float(area),
        "circularity": float(4 * math.pi * area / perim ** 2) if perim else 0.0,
        "n_vertices": int(len(approx)),
        "solidity": float(area / hull_area) if hull_area else 0.0,
        "rect_fill": float(area / (rw * rh)) if rw * rh else 0.0,
        "circle_fill": float(area / (math.pi * radius ** 2)) if radius else 0.0,
        "triangle_fill": float(area / tri_area) if tri_area else 0.0,
        "aspect": float(min(rw, rh) / max(rw, rh)) if max(rw, rh) else 0.0,
    }


def extract_features(det: Detection, image_rgb: np.ndarray, hsv: np.ndarray) -> dict:
    """All features for one detection, keyed by FEATURE_NAMES."""
    return {**colour_features(det, image_rgb, hsv), **shape_features(det)}


def feature_vector(features: dict) -> np.ndarray:
    """Dict -> fixed-order numpy vector (FEATURE_NAMES order), for the KNN."""
    return np.array([features[n] for n in FEATURE_NAMES], dtype=np.float64)
