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
# Measured on the whole outline: good for whole objects, misleading when part is hidden.
OUTLINE_FEATURES = [
    "area",              # pixels (similar for all shapes by design; mostly size)
    "circularity",       # 4*pi*A/P^2: circle ~0.9, square ~0.78, triangle ~0.6
    "n_vertices",        # corners after polygon simplification
    "solidity",          # A / convex hull area (dips for merged blobs)
    "rect_fill",         # A / min rotated rectangle: square ~1, circle ~0.79, triangle ~0.5
    "circle_fill",       # A / min enclosing circle: circle ~1, square ~0.64, triangle ~0.41
    "triangle_fill",     # A / min enclosing triangle: triangle ~1
    "aspect",            # short / long side of the min rotated rectangle
]
# Measured only on the "free" outline (next to the table, not another object),
# so a cut made by an object on top doesn't change them.
FREE_EDGE_FEATURES = [
    "free_frac",         # share of the outline that is free (1 = nothing touching)
    "min_corner_angle",  # sharpest real corner: triangle ~60, square ~90, circle 180 (none)
    "straight_frac",     # share of the free outline on long straight edges: circle ~0
    "circle_fit_err",    # RMS distance to best-fit circle / radius: circle ~0.01, square ~0.11, triangle ~0.22
]
FEATURE_NAMES = COLOUR_FEATURES + OUTLINE_FEATURES + FREE_EDGE_FEATURES
# Features the shape KNN uses: all 12, picked by grouped CV on the K-means
# dataset (which has partly hidden objects in training). Trained on whole
# objects only, the 3 free-edge shape features alone did better.
SHAPE_FEATURES = OUTLINE_FEATURES + FREE_EDGE_FEATURES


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


def _free_runs(pts: np.ndarray, free: np.ndarray) -> tuple[list[np.ndarray], bool]:
    """Split the (looped) outline into runs of consecutive free points.
    Returns (runs, closed); closed=True means the whole outline is free."""
    if free.all():
        return [pts], True
    start = int(np.argmin(free))  # start on a blocked point so no run wraps around
    order = np.roll(np.arange(len(pts)), -start)
    runs, cur = [], []
    for ok, p in zip(free[order], pts[order]):
        if ok:
            cur.append(p)
        elif cur:
            runs.append(np.array(cur))
            cur = []
    if cur:
        runs.append(np.array(cur))
    return runs, False


def _corner_angles(seg: np.ndarray, L: np.ndarray, r: float, closed: bool) -> list[float]:
    """Angle (degrees) between consecutive long edges (>= 0.5r) of a polyline.
    Short edges in between (< 0.3r, e.g. a corner rounded by blur) are skipped."""
    long_idx = np.nonzero(L >= 0.5 * r)[0]
    pairs = list(zip(long_idx[:-1], long_idx[1:]))
    if closed and len(long_idx) > 1:
        pairs.append((long_idx[-1], long_idx[0] + len(L)))  # wrap around
    angles = []
    for i, j in pairs:
        between = sum(L[k % len(L)] for k in range(i + 1, j))
        if between >= 0.3 * r:  # a curve, not a corner
            continue
        a, b = -seg[i], seg[j % len(L)]
        cos = np.dot(a, b) / (L[i] * L[j % len(L)])
        angles.append(math.degrees(math.acos(np.clip(cos, -1.0, 1.0))))
    return angles


def free_edge_features(det: Detection, fg: np.ndarray | None = None, gap: int = 4) -> dict:
    """Shape features from the free outline only.

    fg: HxW bool of all detected objects. Outline points within ``gap`` px of
    another object are treated as occlusion edges and skipped. None = all free.
    """
    pts = det.contour[:, 0, :]
    r = math.sqrt(max(cv2.contourArea(det.contour), 1.0) / math.pi)  # equal-area radius
    if fg is None:
        free = np.ones(len(pts), bool)
    else:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
        near_other = cv2.dilate((fg & ~det.mask).astype(np.uint8), k).astype(bool)
        free = ~near_other[pts[:, 1], pts[:, 0]]
    out = {"free_frac": float(free.mean()), "min_corner_angle": 180.0,
           "straight_frac": 0.0, "circle_fit_err": 0.5}
    if free.sum() < 10:  # almost nothing free: leave the defaults
        return out

    # corners and straight edges: simplify each free run to a polyline
    runs, closed = _free_runs(pts, free)
    eps = max(1.5, 0.04 * r)
    angles, straight, total = [], 0.0, 0.0
    for run in runs:
        if len(run) < 8:
            continue
        poly = cv2.approxPolyDP(run.reshape(-1, 1, 2).astype(np.int32), eps, closed)[:, 0, :]
        poly = poly.astype(np.float64)
        if closed:
            poly = np.vstack([poly, poly[:1]])  # add the closing edge
        seg = np.diff(poly, axis=0)
        L = np.hypot(seg[:, 0], seg[:, 1])
        total += L.sum()
        straight += L[L >= 0.9 * r].sum()  # circle chords stay well below 0.9r
        angles += _corner_angles(seg, L, r, closed)
    if angles:
        out["min_corner_angle"] = float(min(angles))
    if total:
        out["straight_frac"] = float(straight / total)

    # least-squares circle fit: x^2 + y^2 = 2ax + 2by + c
    p = pts[free].astype(np.float64)
    A = np.column_stack([2 * p, np.ones(len(p))])
    (a, b, c), *_ = np.linalg.lstsq(A, (p ** 2).sum(axis=1), rcond=None)
    R = math.sqrt(max(c + a * a + b * b, 1e-9))
    err = np.hypot(p[:, 0] - a, p[:, 1] - b) - R
    out["circle_fit_err"] = float(min(np.sqrt((err ** 2).mean()) / R, 0.5))
    return out


def detections_mask(detections: list[Detection]) -> np.ndarray | None:
    """Union of all detection masks: the ``fg`` argument for extract_features.
    (Not DetectionResult.mask: edge pixels trimmed off a detection would look
    like a neighbouring object.)"""
    if not detections:
        return None
    return np.logical_or.reduce([d.mask for d in detections])


def extract_features(det: Detection, image_rgb: np.ndarray, hsv: np.ndarray,
                     fg: np.ndarray | None = None) -> dict:
    """All features for one detection, keyed by FEATURE_NAMES.

    fg: HxW bool of all detected objects (use detections_mask), to find
    occlusion edges. Leave None for a single isolated object.
    """
    return {**colour_features(det, image_rgb, hsv), **shape_features(det),
            **free_edge_features(det, fg)}


def feature_vector(features: dict) -> np.ndarray:
    """Dict -> fixed-order numpy vector (FEATURE_NAMES order), for the KNN."""
    return np.array([features[n] for n in FEATURE_NAMES], dtype=np.float64)
