"""Seeing: the vision module the pipeline calls (see pipeline/contracts.py).

    seeing = Seeing()                  # loads the dataset, fits both KNNs once
    scene = seeing.look(sim.render(s)) # SeenScene(objects=[...], boxes=[...])

look() only gets the RGB image, never the Scene. Steps:
  1. detect()            -> object blobs + every box (detector/segment.py)
  2. extract_features()  -> colour + shape features per blob
  3. colour KNN, shape KNN -> exact sim labels ("red", "square", ...)
  4. size = equal-area radius in px, the same definition the sim uses
  5. each box -> its side and drop point (box centre)

Coordinates are pixels, origin top-left, x right, y down.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from classifier import KNNClassifier

from .features import detections_mask, extract_features
from .segment import detect

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data" / "dataset_kmeans.json"


@dataclass(frozen=True)
class SeenObject:
    colour: str          # sim COLOURS label
    shape: str           # sim SHAPES label
    x: float             # centre, px
    y: float
    size: float          # equal-area radius, px
    area: float = 0.0    # visible pixels
    colour_conf: float = 1.0  # share of KNN votes for the chosen label
    shape_conf: float = 1.0


@dataclass(frozen=True)
class SeenBox:
    side: str            # "top" | "bottom" | "left" | "right"
    x: float             # drop point (box centre), px
    y: float
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h)
    sides: tuple[str, ...] = ()  # every edge it touches; a corner box is e.g. ("right", "bottom")


@dataclass
class SeenScene:
    objects: list[SeenObject] = field(default_factory=list)
    boxes: list[SeenBox] = field(default_factory=list)


class Seeing:
    """Detector + KNN classifiers behind the pipeline's look(image) contract."""

    def __init__(self, dataset: str | Path = DEFAULT_DATASET, method: str = "kmeans",
                 k_colour: int = 5, k_shape: int = 5):
        self.method = method
        data = json.loads(Path(dataset).read_text())
        info = data["info"]
        names = info["feature_names"]
        rows = [r for r in data["samples"] if r["status"] == "matched" and r["label"]]
        X = np.array([[r["features"][n] for n in names] for r in rows], dtype=np.float64)
        colours = np.array([r["label"]["colour"] for r in rows])
        shapes = np.array([r["label"]["shape"] for r in rows])

        # same per-task feature subsets the dataset was built and evaluated with
        self._colour_feats = list(info["colour_features"])
        self._shape_feats = list(info["shape_features"])
        cidx = [names.index(f) for f in self._colour_feats]
        sidx = [names.index(f) for f in self._shape_feats]
        # every labelled sample (train + test): this is the deployed model
        self._colour = KNNClassifier(k=k_colour).fit(X[:, cidx], colours)
        self._shape = KNNClassifier(k=k_shape).fit(X[:, sidx], shapes)

    def look(self, image: np.ndarray) -> SeenScene:
        result = detect(image, method=self.method)
        fg = detections_mask(result.objects)

        objects = []
        for det in result.objects:
            f = extract_features(det, image, result.hsv, fg=fg)
            cv = np.array([[f[n] for n in self._colour_feats]])
            sv = np.array([[f[n] for n in self._shape_feats]])
            cp = self._colour.predict_proba(cv)[0]
            sp = self._shape.predict_proba(sv)[0]
            objects.append(SeenObject(
                colour=str(self._colour.classes_[int(np.argmax(cp))]),
                shape=str(self._shape.classes_[int(np.argmax(sp))]),
                x=float(det.centroid[0]),
                y=float(det.centroid[1]),
                size=math.sqrt(det.area / math.pi),
                area=float(det.area),
                colour_conf=float(cp.max()),
                shape_conf=float(sp.max()),
            ))

        boxes = [SeenBox(side=b.side, x=float(b.center[0]), y=float(b.center[1]), bbox=b.bbox,
                         sides=b.sides)
                 for b in result.boxes]
        return SeenScene(objects=objects, boxes=boxes)
