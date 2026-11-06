"""
    Save a side-by-side picture of each segmentation stage for one scene.
    original image | after blur | saturation channel (S) | detected box |
    object mask
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from detector.segment import find_box, preprocess, threshold_objects
from sim import SceneGenerator, render


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.rectangle(img, (0, 0), (8 + 9 * len(text), 22), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def gray3(channel: np.ndarray) -> np.ndarray:
    return np.repeat(channel[..., None], 3, axis=2)


def box_panel(img: np.ndarray, box) -> np.ndarray:
    """Camera image with the ignored (masked) area shaded and the box outlined."""
    out = img.copy()
    if box is None:
        return label(out, "4. box: NOT FOUND")
    shade = out.copy()
    shade[box.mask] = (0, 200, 255)
    out = cv2.addWeighted(shade, 0.35, out, 0.65, 0)
    cv2.drawContours(out, [box.contour], -1, (0, 160, 255), 2)
    cx, cy = (int(round(v)) for v in box.center)
    cv2.drawMarker(out, (cx, cy), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
    return label(out, "4. box found + masked out")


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
    ap.add_argument("--out", default="screenshots/seg_debug.png")
    args = ap.parse_args()

    scene = SceneGenerator().generate(seed=args.seed)
    img = render(scene)                                   # RGB
    hsv = preprocess(img, blur=args.blur)
    blurred = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    box = find_box(hsv)
    mask = threshold_objects(hsv, box, s_thresh=args.thresh)

    panels = [
        label(img, "1. camera image"),
        label(blurred, f"2. {args.blur} blur 5x5"),
        label(gray3(hsv[..., 1]), "3. saturation (bright = vivid)"),
        box_panel(img, box),
        label(gray3(mask), f"5. object mask (S > {args.thresh:.2f})"),
    ]
    sheet = grid(panels)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("saved", out)
    if box is not None:
        print(f"box bbox={box.bbox} center=({box.center[0]:.1f}, {box.center[1]:.1f})")
    else:
        print("box not found")
    print(f"object pixels: {int((mask > 0).sum())}")


if __name__ == "__main__":
    main()
