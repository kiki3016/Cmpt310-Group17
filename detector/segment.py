"""
Baseline segmentation: colour thresholding + contour detection (OpenCV).

Input:  an RGB image (HxWx3 uint8), exactly what sim.render(scene) returns.
        It never sees the Scene object.
Output: (built up step by step) a list of detected objects plus the box.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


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


def find_box(
    hsv: np.ndarray,
    s_thresh: float = 0.25,
    min_area: float = 8000,
    grow: int = 4,
) -> BoxDetection | None:
    """Find the target box in a preprocessed (HSV) image.

    1. Mark every pixel more saturated than ``s_thresh`` (0-1). After the
       blur the table stays below ~0.27, while the box floor (~0.37) and wall
       (~0.51) are above, so this catches the whole box plus the objects.
    2. Trace the outer outline of each blob.
    3. The box is the largest blob that is big (objects are at most ~2,800 px,
       the box at least 10,000 px) and simplifies to four corners.
    4. Fill that outline and grow it by ``grow`` px to cover the blurred edge.

    Returns None if nothing box-like is found.
    """
    fg = (hsv[..., 1] > s_thresh * 255).astype(np.uint8) * 255
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best, best_area = None, 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area <= best_area:
            continue
        corners = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(corners) != 4:
            continue
        best, best_area = c, area
    if best is None:
        return None

    x, y, w, h = cv2.boundingRect(best)
    mask = np.zeros(fg.shape, np.uint8)
    cv2.drawContours(mask, [best], -1, 255, thickness=cv2.FILLED)
    if grow > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * grow + 1, 2 * grow + 1))
        mask = cv2.dilate(mask, k)
    return BoxDetection(
        bbox=(x, y, w, h),
        center=(x + w / 2, y + h / 2),
        contour=best,
        mask=mask > 0,
    )


# --------------------------------------------------------------- threshold_objects

def threshold_objects(
    hsv: np.ndarray,
    box: BoxDetection | None = None,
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
    if box is not None:
        mask[box.mask] = 0
    return mask
