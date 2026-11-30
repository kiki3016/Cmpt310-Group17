"""
Segmentation: colour thresholding + contours (baseline), or K-means (milestone 2).

Input:  an RGB image (HxWx3 uint8), exactly what sim.render(scene) returns.
        It never sees the Scene object.
Output: a list of detected objects plus every box (scenes have 1-3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Union

import cv2
import numpy as np

from .kmeans import KMeans


def preprocess(image_rgb: np.ndarray, blur: str = "median", ksize: int = 5) -> np.ndarray:
    """Blur the image lightly, then convert it to HSV.

    Returns an HxWx3 uint8 HSV image in OpenCV's ranges:
    H 0-179 (hue, degrees / 2), S 0-255 (saturation), V 0-255 (brightness).

    blur: "median" (default; keeps object edges sharp), "gaussian", or "none".
    The input must be RGB. Images loaded with cv2.imread are BGR, so convert
    them first with cv2.cvtColor(img, cv2.COLOR_BGR2RGB).
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError("expected an HxWx3 uint8 RGB image")
    if blur == "median":
        img = cv2.medianBlur(image_rgb, ksize)
    elif blur == "gaussian":
        img = cv2.GaussianBlur(image_rgb, (ksize, ksize), 0)
    elif blur == "none":
        img = image_rgb
    else:
        raise ValueError(f"unknown blur {blur!r}")
    return cv2.cvtColor(img, cv2.COLOR_RGB2HSV)


# --------------------------------------------------------------- find_box

@dataclass
class BoxDetection:
    bbox: tuple[int, int, int, int]   # (x, y, w, h) of the box's outer edge
    center: tuple[float, float]       # where the arm should drop things
    contour: np.ndarray               # outline from cv2.findContours
    mask: np.ndarray                  # HxW bool: area to ignore when finding objects
    side: str = ""                    # table edge it sits on: "top" | "bottom" | "left" | "right"
    sides: tuple[str, ...] = ()       # every edge it touches (2 if it sits in a corner)


SIDES = ("left", "top", "right", "bottom")


def _edge_gaps(bbox: tuple[int, int, int, int], shape: tuple[int, int]) -> dict[str, float]:
    x, y, w, h = bbox
    H, W = shape
    return {"left": x, "top": y, "right": W - (x + w), "bottom": H - (y + h)}


def _assign_sides(gaps: list[dict[str, float]], tol: float = 3.0) -> tuple[list[str], list[tuple[str, ...]]]:
    """Pick one side per box.

    A box touches an edge if that gap is within ``tol`` px of its smallest gap
    (boxes sit a fixed margin from their edge, so a corner box touches two).
    The sim puts at most one box per side, so when a box is ambiguous we pick
    the side no other box needs; among equal choices, the smallest total gap.
    """
    touching = [tuple(sd for sd in SIDES if g[sd] <= min(g.values()) + tol) for g in gaps]
    best, best_cost = None, None

    def search(i: int, used: set[str], picked: list[str]) -> None:
        nonlocal best, best_cost
        if i == len(gaps):
            cost = sum(gaps[j][sd] for j, sd in enumerate(picked))
            if best_cost is None or cost < best_cost:
                best, best_cost = list(picked), cost
            return
        for sd in touching[i]:
            if sd not in used:
                search(i + 1, used | {sd}, picked + [sd])

    search(0, set(), [])
    if best is None:  # more boxes than free sides: fall back to each box's closest edge
        best = [min(g, key=g.get) for g in gaps]
    return best, touching


def find_boxes(
    hsv: np.ndarray,
    s_thresh: float = 0.25,
    min_area: float = 8000,
    grow: int = 4,
) -> list[BoxDetection]:
    """Find every target box in a preprocessed (HSV) image, largest first.

    1. Mark every pixel more saturated than ``s_thresh`` (0-1). After the
       blur the table stays below ~0.27, while the box floor (~0.37) and wall
       (~0.51) are above, so this catches the whole box plus the objects.
    2. Trace the outer outline of each blob.
    3. A box is any blob that is big (objects are at most ~2,800 px, a box
       at least 10,000 px) and simplifies to four corners.
    4. Fill each outline and grow it by ``grow`` px to cover the blurred edge.
    5. Label each box with the edge it sits on (see _assign_sides; a box in a
       corner touches two edges and lists both in ``sides``).

    The arm is grey (low saturation), so it never shows up here.
    Returns an empty list if nothing box-like is found.
    """
    fg = (hsv[..., 1] > s_thresh * 255).astype(np.uint8) * 255
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    found = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        corners = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(corners) != 4:
            continue
        found.append((area, c))
    found.sort(key=lambda t: -t[0])

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * grow + 1, 2 * grow + 1)) if grow > 0 else None
    boxes = []
    rects = [cv2.boundingRect(c) for _, c in found]
    sides, touching = _assign_sides([_edge_gaps(r, fg.shape) for r in rects])
    for (_, c), side, near in zip(found, sides, touching):
        x, y, w, h = cv2.boundingRect(c)
        mask = np.zeros(fg.shape, np.uint8)
        cv2.drawContours(mask, [c], -1, 255, thickness=cv2.FILLED)
        if k is not None:
            mask = cv2.dilate(mask, k)
        boxes.append(BoxDetection(
            bbox=(x, y, w, h),
            center=(x + w / 2, y + h / 2),
            contour=c,
            mask=mask > 0,
            side=side,
            sides=near,
        ))
    return boxes


def find_box(hsv: np.ndarray, **kwargs) -> BoxDetection | None:
    """The largest box only (kept for old callers; prefer find_boxes)."""
    boxes = find_boxes(hsv, **kwargs)
    return boxes[0] if boxes else None


Boxes = Union[BoxDetection, Sequence[BoxDetection], None]


def boxes_mask(boxes: Boxes, shape: tuple[int, int]) -> np.ndarray:
    """HxW bool: True inside any of the given boxes. Accepts one box, a list, or None."""
    out = np.zeros(shape, bool)
    if boxes is None:
        return out
    if isinstance(boxes, BoxDetection):
        boxes = [boxes]
    for b in boxes:
        out |= b.mask
    return out


# --------------------------------------------------------------- threshold_objects

def threshold_objects(
    hsv: np.ndarray,
    box: Boxes = None,
    s_thresh: float = 0.37,
) -> np.ndarray:
    """Mark object pixels: saturated, and not inside the box area.

    With the box removed, the only boundary left is table vs objects. After
    the blur the table stays below ~0.27 and objects start at ~0.47, so the
    cutoff sits in the middle of that gap. The middle also puts the outline
    close to each object's true edge, where pixels are a table/object mix.

    Returns an HxW uint8 mask: 255 = object, 0 = background. Not cleaned up
    yet; small specks and holes are handled by the next step.
    """
    mask = (hsv[..., 1] > s_thresh * 255).astype(np.uint8) * 255
    mask[boxes_mask(box, mask.shape)] = 0
    return mask


# --------------------------------------------------------------- clean_mask

def clean_mask(mask: np.ndarray, open_size: int = 3, close_size: int = 5) -> np.ndarray:
    """Tidy the object mask with morphology.

    open  (erode then dilate): removes white specks smaller than the kernel.
    close (dilate then erode): fills small black holes inside objects.

    At the default noise level the mask is already almost clean (step 3 found
    ~0 specks and ~0 holes per scene); this is the safety net for noisier
    images. Kernels are kept small so they don't round off triangle tips, and
    the close (5x5) can't bridge the >= 6 px gap the generator leaves between
    non-overlapping objects.
    """
    out = mask
    if open_size > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k)
    if close_size > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k)
    return out


# --------------------------------------------------------------- find_objects

@dataclass
class Detection:
    id: int                            # 1..N within this image (not the generator's id)
    contour: np.ndarray                # outer outline from cv2.findContours
    bbox: tuple[int, int, int, int]    # (x, y, w, h)
    centroid: tuple[float, float]      # (x, y): where the arm should aim
    area: float                        # pixels inside the outline
    mask: np.ndarray                   # HxW bool, filled outline


def find_objects(mask: np.ndarray, min_area: float = 150) -> list[Detection]:
    """One Detection per white blob in the cleaned mask.

    Only outer outlines are traced (RETR_EXTERNAL), and each outline is filled,
    so any hole left inside an object is filled too. Blobs under ``min_area``
    are dropped: the smallest real object is ~800 px (and >= 55% of it stays
    visible), so 150 px only removes leftover noise.

    Overlapping objects come out as ONE detection - the known weakness of this
    baseline.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out: list[Detection] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        m = cv2.moments(c)
        if m["m00"] == 0:
            continue
        filled = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(filled, [c], -1, 255, thickness=cv2.FILLED)
        out.append(Detection(
            id=0,
            contour=c,
            bbox=tuple(int(v) for v in cv2.boundingRect(c)),
            centroid=(m["m10"] / m["m00"], m["m01"] / m["m00"]),
            area=float(area),
            mask=filled > 0,
        ))
    # stable order: top-to-bottom, then left-to-right
    out.sort(key=lambda d: (round(d.centroid[1]), round(d.centroid[0])))
    for i, d in enumerate(out, start=1):
        d.id = i
    return out


# --------------------------------------------------------------- K-means segmentation

def kmeans_foreground(
    hsv: np.ndarray,
    box: Boxes = None,
    sample: int = 20000,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Table vs objects with K-means (k=2) on saturation, instead of a fixed cutoff.

    Returns (uint8 mask 0/255, the saturation cut that was used).
    """
    s = hsv[..., 1].astype(np.float64) / 255.0
    valid = ~boxes_mask(box, s.shape)
    vals = s[valid]
    rng = np.random.default_rng(seed)
    if len(vals) > sample:  # a sample is enough to place 2 centres
        vals = rng.choice(vals, sample, replace=False)
    km = KMeans(k=2, seed=seed).fit(vals)
    cut = float(km.centres_.mean())  # halfway between table and object centres
    return ((s > cut) & valid).astype(np.uint8) * 255, cut


def hue_points(hsv: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Hue of each masked pixel as a point on the unit circle (hue wraps at red).

    Saturation and brightness are left out, so blurred edges and uneven
    lighting don't look like a different colour.
    """
    h = hsv[..., 0][mask].astype(np.float64) * (np.pi / 90.0)  # 0-179 -> radians
    return np.stack([np.cos(h), np.sin(h)], axis=1)


def bisect_colours(
    X: np.ndarray,
    min_dist: float = 0.25,
    min_pixels: int = 150,
    max_depth: int = 3,
    sample: int = 3000,
    seed: int = 0,
) -> np.ndarray:
    """Bisecting K-means: split in two (k=2), keep the split only if the centres
    are >= min_dist apart (0.25 ~ 14 degrees of hue), then retry each half.
    This finds the number of colours per blob. Returns a cluster label per point.
    """
    rng = np.random.default_rng(seed)
    leaves, queue = [], [(np.arange(len(X)), 0)]
    while queue:
        idx, depth = queue.pop()
        if depth < max_depth and len(idx) >= 2 * min_pixels:
            fit_idx = idx if len(idx) <= sample else rng.choice(idx, sample, replace=False)
            km = KMeans(k=2, n_init=2, seed=seed).fit(X[fit_idx])
            if np.linalg.norm(km.centres_[0] - km.centres_[1]) >= min_dist:
                lab = km.predict(X[idx])
                if min((lab == 0).sum(), (lab == 1).sum()) >= min_pixels:
                    queue += [(idx[lab == 0], depth + 1), (idx[lab == 1], depth + 1)]
                    continue
        leaves.append(idx)
    labels = np.empty(len(X), dtype=int)
    for i, idx in enumerate(leaves):
        labels[idx] = i
    return labels


def kmeans_objects(
    hsv: np.ndarray,
    mask: np.ndarray,
    min_area: float = 150,
    min_dist: float = 0.25,
    seed: int = 0,
) -> list[Detection]:
    """Split each foreground blob by colour; one Detection per piece.

    Different-colour overlaps come apart; same-colour overlaps stay one blob.
    """
    n, blob_ids = cv2.connectedComponents((mask > 0).astype(np.uint8))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    out: list[Detection] = []
    for b in range(1, n):
        blob = blob_ids == b
        if blob.sum() < min_area:
            continue
        labels = bisect_colours(hue_points(hsv, blob), min_dist=min_dist, seed=seed)
        if labels.max() == 0:  # one colour: keep the blob whole
            out += find_objects(blob.astype(np.uint8) * 255, min_area)
            continue
        ys, xs = np.nonzero(blob)
        for c in range(labels.max() + 1):
            part = np.zeros(mask.shape, np.uint8)
            part[ys[labels == c], xs[labels == c]] = 255
            part = cv2.morphologyEx(part, cv2.MORPH_OPEN, k_open)  # drop thin edge fringes
            out += find_objects(part, min_area)
    out.sort(key=lambda d: (round(d.centroid[1]), round(d.centroid[0])))
    for i, d in enumerate(out, start=1):
        d.id = i
    return out


# --------------------------------------------------------------- detect (all steps)

@dataclass
class DetectionResult:
    objects: list[Detection]
    box: BoxDetection | None     # largest box (old callers)
    hsv: np.ndarray              # blurred HSV image, reused by feature extraction
    mask: np.ndarray             # cleaned object mask (HxW uint8)
    boxes: list[BoxDetection] = field(default_factory=list)  # every box, largest first


def detect(
    image_rgb: np.ndarray,
    box_thresh: float = 0.25,
    obj_thresh: float = 0.37,
    min_area: float = 150,
    method: str = "threshold",
) -> DetectionResult:
    """Image in, list of objects (+ boxes) out.

    method: "threshold" (baseline) or "kmeans" (K-means foreground + colour split).
    """
    if method not in ("threshold", "kmeans"):
        raise ValueError(f"unknown method {method!r}")
    hsv = preprocess(image_rgb)                          # step 1
    boxes = find_boxes(hsv, s_thresh=box_thresh)         # step 2
    if method == "threshold":
        raw = threshold_objects(hsv, boxes, s_thresh=obj_thresh)  # step 3
    else:
        raw, _ = kmeans_foreground(hsv, boxes)
    mask = clean_mask(raw)                               # step 4
    if method == "threshold":
        objects = find_objects(mask, min_area=min_area)  # step 5
    else:
        objects = kmeans_objects(hsv, mask, min_area=min_area)
    return DetectionResult(objects=objects, box=boxes[0] if boxes else None,
                           hsv=hsv, mask=mask, boxes=boxes)
