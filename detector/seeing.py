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

# tracked in git (data/ is not): python scripts/export_seeing_model.py
DEFAULT_MODEL = Path(__file__).resolve().parent / "seeing_model.npz"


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

    def __init__(self, model: str | Path = DEFAULT_MODEL, method: str = "kmeans",
                 k_colour: int = 3, k_shape: int = 1):
        """
        model:  detector/seeing_model.npz (default), or a dataset .json from
                scripts/build_dataset.py
        k_*:    defaults = grouped 5-fold CV picks in results/knn_pipeline/knn_results.json
        """
        self.method = method
        Xc, Xs, colours, shapes = self._load(Path(model))
        # every labelled sample (train + test): this is the deployed model
        self._colour = KNNClassifier(k=k_colour).fit(Xc, colours)
        self._shape = KNNClassifier(k=k_shape).fit(Xs, shapes)

    def _load(self, path: Path):
        if path.suffix == ".npz":
            m = np.load(path)
            self._colour_feats = [str(f) for f in m["colour_features"]]
            self._shape_feats = [str(f) for f in m["shape_features"]]
            return (m["X_colour"].astype(np.float64), m["X_shape"].astype(np.float64),
                    m["colour"].astype(str), m["shape"].astype(str))
        data = json.loads(path.read_text())
        info = data["info"]
        rows = [r for r in data["samples"] if r["status"] == "matched" and r["label"]]
        # same per-task feature subsets the dataset was built and evaluated with
        self._colour_feats = list(info["colour_features"])
        self._shape_feats = list(info["shape_features"])
        Xc = np.array([[r["features"][n] for n in self._colour_feats] for r in rows], dtype=np.float64)
        Xs = np.array([[r["features"][n] for n in self._shape_feats] for r in rows], dtype=np.float64)
        return (Xc, Xs, np.array([r["label"]["colour"] for r in rows]),
                np.array([r["label"]["shape"] for r in rows]))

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
