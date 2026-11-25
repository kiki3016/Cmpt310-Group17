"""Attach ground-truth labels to detections (training/evaluation only).

This is the only detector code that looks at the generator's answers. The
robot itself never calls it: it is used to label the dataset and to score
how well the detector did.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sim import BOX_ID, Scene

from .segment import Detection

# Meaning of each status (also written into the dataset JSON):
STATUS_HELP = {
    "matched": "exactly one true object inside, and the blob fits it (IoU >= 0.5): usable for training",
    "merged": "two or more true objects joined into one blob (overlap); no single label",
    "poor_fit": "one true object inside, but the blob outline fits it badly (IoU < 0.5)",
    "false_positive": "no true object inside the blob",
}


@dataclass
class Match:
    status: str
    object_ids: list[int] = field(default_factory=list)  # generator ids inside the blob
    iou: float = 0.0                                     # vs the single object (matched/poor_fit)


def match_detections(
    detections: list[Detection],
    id_map: np.ndarray,
    min_cover: float = 0.5,
    min_iou: float = 0.5,
) -> tuple[list[Match], list[int]]:
    """Match each detection to the true objects it contains.

    A true object counts as "inside" a blob if at least ``min_cover`` of its
    visible pixels fall inside the blob.

    Returns (one Match per detection, ids of true objects no blob contains).
    """
    visible = {int(i): int(n) for i, n in zip(*np.unique(id_map, return_counts=True))
               if i not in (0, BOX_ID)}
    found: set[int] = set()
    matches: list[Match] = []
    for det in detections:
        ids, counts = np.unique(id_map[det.mask], return_counts=True)
        inside = [int(i) for i, n in zip(ids, counts)
                  if i not in (0, BOX_ID) and n >= min_cover * visible[int(i)]]
        found.update(inside)
        if not inside:
            matches.append(Match("false_positive"))
        elif len(inside) > 1:
            matches.append(Match("merged", sorted(inside)))
        else:
            gt = id_map == inside[0]
            inter = int((det.mask & gt).sum())
            iou = inter / int((det.mask | gt).sum())
            status = "matched" if iou >= min_iou else "poor_fit"
            matches.append(Match(status, inside, round(iou, 4)))
    missed = sorted(set(visible) - found)
    return matches, missed


def labels_for(scene: Scene, match: Match) -> dict | None:
    """{"colour", "shape"} for a single-object match, else None."""
    if match.status not in ("matched", "poor_fit"):
        return None
    o = scene.get(match.object_ids[0])
    return {"colour": o.colour, "shape": o.shape}
