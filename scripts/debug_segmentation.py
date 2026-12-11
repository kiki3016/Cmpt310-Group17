"""
    Save a side-by-side picture of each segmentation stage for one scene.
    original image | after blur | saturation channel (S) | detected box |
    object mask | cleaned mask | detected objects
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from detector.segment import (boxes_mask, clean_mask, find_boxes, find_objects, kmeans_foreground, kmeans_objects,
                              preprocess, threshold_objects)
from sim import SceneConfig, SceneGenerator, render


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.rectangle(img, (0, 0), (8 + 9 * len(text), 22), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def gray3(channel: np.ndarray) -> np.ndarray:
    return np.repeat(channel[..., None], 3, axis=2)


def box_panel(img: np.ndarray, boxes) -> np.ndarray:
    """Camera image with the ignored (masked) area shaded and every box outlined."""
    out = img.copy()
    if not boxes:
        return label(out, "4. box: NOT FOUND")
    shade = out.copy()
    shade[boxes_mask(boxes, out.shape[:2])] = (0, 200, 255)
    out = cv2.addWeighted(shade, 0.35, out, 0.65, 0)
    for box in boxes:
        cv2.drawContours(out, [box.contour], -1, (0, 160, 255), 2)
        cx, cy = (int(round(v)) for v in box.center)
        cv2.drawMarker(out, (cx, cy), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
    return label(out, f"4. {len(boxes)} box(es) found + masked out")


def objects_panel(img: np.ndarray, objects, boxes) -> np.ndarray:
    """Camera image with each detection's outline, id and centroid."""
    out = img.copy()
    for box in boxes:
        cv2.drawContours(out, [box.contour], -1, (0, 160, 255), 2)
    for d in objects:
        cv2.drawContours(out, [d.contour], -1, (0, 0, 0), 2)
        cx, cy = (int(round(v)) for v in d.centroid)
        cv2.drawMarker(out, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 10, 2)
        x, y, _, _ = d.bbox
        cv2.putText(out, str(d.id), (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
    return label(out, f"7. {len(objects)} objects found")


def grid(panels: list[np.ndarray], cols: int = 3) -> np.ndarray:
    """Arrange panels in rows of ``cols``, padding the last row with grey."""
    blank = np.full_like(panels[0], 60)
    while len(panels) % cols:
        panels = panels + [blank]
    rows = [np.hstack(panels[i:i + cols]) for i in range(0, len(panels), cols)]
    return np.vstack(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--blur", default="median", choices=["median", "gaussian", "none"])
    ap.add_argument("--thresh", type=float, default=0.37, help="object saturation cutoff (0-1)")
    ap.add_argument("--method", default="threshold", choices=["threshold", "kmeans"])
    ap.add_argument("--overlap-prob", type=float, default=SceneConfig().overlap_prob)
    ap.add_argument("--out", default="screenshots/seg_debug.png")
    args = ap.parse_args()

    scene = SceneGenerator(SceneConfig(overlap_prob=args.overlap_prob)).generate(seed=args.seed)
    img = render(scene)                                   # RGB
    hsv = preprocess(img, blur=args.blur)
    blurred = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    boxes = find_boxes(hsv)
    if args.method == "threshold":
        mask = threshold_objects(hsv, boxes, s_thresh=args.thresh)
        mask_title = f"5. object mask (S > {args.thresh:.2f})"
    else:
        mask, cut = kmeans_foreground(hsv, boxes)
        mask_title = f"5. K-means k=2 mask (S > {cut:.2f})"
    cleaned = clean_mask(mask)
    objects = find_objects(cleaned) if args.method == "threshold" else kmeans_objects(hsv, cleaned)

    panels = [
        label(img, "1. camera image"),
        label(blurred, f"2. {args.blur} blur 5x5"),
        label(gray3(hsv[..., 1]), "3. saturation (bright = vivid)"),
        box_panel(img, boxes),
        label(gray3(mask), mask_title),
        label(gray3(cleaned), "6. cleaned (open 3, close 5)"),
        objects_panel(img, objects, boxes),
    ]
    sheet = grid(panels)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("saved", out)
    for box in boxes:
        print(f"box side={box.side} bbox={box.bbox} center=({box.center[0]:.1f}, {box.center[1]:.1f})")
    if not boxes:
        print("box not found")
    print(f"object pixels: {int((mask > 0).sum())}")
    print(f"objects found: {len(objects)} (scene has {len(scene.objects)})")
    for d in objects:
        print(f"  {d.id}: centroid=({d.centroid[0]:.1f}, {d.centroid[1]:.1f}) area={d.area:.0f} bbox={d.bbox}")


if __name__ == "__main__":
    main()
