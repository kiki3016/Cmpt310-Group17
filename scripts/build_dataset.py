"""Build the labelled feature dataset for the KNN classifier, as JSON.

    python scripts/build_dataset.py --labelled 3000 --out data/dataset.json

For each generated scene:
  1. render the camera image                    (sim)
  2. run the baseline detector on the image     (detector.segment.detect)
  3. measure features of each detected blob     (detector.features)
  4. label each blob from the generator's truth (detector.matching)

Features come from the image only; labels come from the generator. Scenes are
split 80/20 into train/test per scene, so no scene appears in both.
Stops once ``--labelled`` blobs with status "matched" have been collected.

JSON layout:
{
  "info":    { description, settings, feature names, status meanings },
  "summary": { counts per split / status / colour / shape },
  "scenes":  [ { scene_id, seed, split, n_true_objects, n_detections,
                 missed_object_ids, box_found } ],
  "samples": [ { sample_id, scene_id, split, detection_id, status,
                 label: {colour, shape} | null, object_ids, iou,
                 bbox, centroid, features: {name: value} } ]
}
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from detector.features import COLOUR_FEATURES, FEATURE_NAMES, SHAPE_FEATURES, detections_mask, extract_features
from detector.matching import STATUS_HELP, labels_for, match_detections
from detector.segment import detect
from sim import SceneConfig, SceneGenerator, render
from sim.render import object_mask


def _r(x: float, nd: int = 5) -> float:
    return round(float(x), nd)


def build(labelled: int, seed: int, test_frac: float, cfg: SceneConfig | None = None,
          method: str = "threshold") -> dict:
    cfg = cfg or SceneConfig()
    gen = SceneGenerator(cfg, seed=seed)
    split_rng = np.random.default_rng(seed + 1)

    scenes, samples = [], []
    n_matched = 0
    scene_id = 0
    while n_matched < labelled:
        scene = gen.generate()
        img, id_map = render(scene, return_id_map=True)
        result = detect(img, method=method)
        fg = detections_mask(result.objects)
        matches, missed = match_detections(result.objects, id_map)
        split = "test" if split_rng.random() < test_frac else "train"
        # share of each object left visible (1 = nothing on top), for analysis only
        vis = {o.id: (id_map == o.id).sum() / max(1, object_mask(o, scene.width, scene.height).sum())
               for o in scene.objects}

        scenes.append({
            "scene_id": scene_id,
            "seed": scene.seed,
            "split": split,
            "n_true_objects": len(scene.objects),
            "n_detections": len(result.objects),
            "missed_object_ids": missed,
            "box_found": result.box is not None,
        })
        for det, m in zip(result.objects, matches):
            feats = extract_features(det, img, result.hsv, fg=fg)
            samples.append({
                "sample_id": len(samples),
                "scene_id": scene_id,
                "split": split,
                "detection_id": det.id,
                "status": m.status,
                "label": labels_for(scene, m),
                "object_ids": m.object_ids,
                "iou": m.iou,
                "visible_frac": _r(vis[m.object_ids[0]], 4) if m.status == "matched" else None,
                "bbox": list(det.bbox),
                "centroid": [_r(det.centroid[0], 2), _r(det.centroid[1], 2)],
                "features": {k: (v if isinstance(v, int) else _r(v)) for k, v in feats.items()},
            })
            n_matched += m.status == "matched"
        scene_id += 1
        if scene_id % 100 == 0:
            print(f"  {scene_id} scenes, {n_matched} matched samples")

    return {
        "info": {
            "description": f"Features measured from detected blobs ({method} segmentation), "
                           "labelled from the scene generator. "
                           "Train the classifier on split=='train' and status=='matched'.",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "generator_seed": seed,
            "generator": {"noise_std": cfg.noise_std, "colour_jitter": cfg.colour_jitter,
                          "min_size": cfg.min_size, "max_size": cfg.max_size,
                          "overlap_prob": cfg.overlap_prob},
            "test_frac": test_frac,
            "split_by": "scene",
            "feature_names": FEATURE_NAMES,
            "colour_features": COLOUR_FEATURES,
            "shape_features": SHAPE_FEATURES,
            "colours": list(cfg.colours),
            "shapes": list(cfg.shapes),
            "status_meanings": STATUS_HELP,
            "detector": {"method": method, "box_thresh": 0.25, "obj_thresh": 0.37,
                         "blur": "median 5x5", "open": 3, "close": 5, "min_area": 150},
        },
        "summary": summarise(scenes, samples),
        "scenes": scenes,
        "samples": samples,
    }


def summarise(scenes: list[dict], samples: list[dict]) -> dict:
    matched = [s for s in samples if s["status"] == "matched"]
    return {
        "n_scenes": len(scenes),
        "n_true_objects": sum(s["n_true_objects"] for s in scenes),
        "n_samples": len(samples),
        "n_missed_objects": sum(len(s["missed_object_ids"]) for s in scenes),
        "box_not_found": sum(not s["box_found"] for s in scenes),
        "status": dict(Counter(s["status"] for s in samples)),
        "matched_by_split": dict(Counter(s["split"] for s in matched)),
        "matched_by_colour": dict(sorted(Counter(s["label"]["colour"] for s in matched).items())),
        "matched_by_shape": dict(sorted(Counter(s["label"]["shape"] for s in matched).items())),
        "matched_partly_hidden": sum((s.get("visible_frac") or 1.0) < 0.99 for s in matched),
    }


def load_dataset(path: str | Path, split: str | None = None, status: str = "matched"):
    """Read the JSON back as numpy arrays for the classifier.

    Returns X (n x n_features), colour labels, shape labels, and the samples.
    """
    data = json.loads(Path(path).read_text())
    rows = [s for s in data["samples"]
            if (split is None or s["split"] == split) and (status is None or s["status"] == status)]
    names = data["info"]["feature_names"]
    X = np.array([[r["features"][n] for n in names] for r in rows], dtype=np.float64)
    colours = np.array([r["label"]["colour"] if r["label"] else "" for r in rows])
    shapes = np.array([r["label"]["shape"] if r["label"] else "" for r in rows])
    return X, colours, shapes, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/dataset.json")
    ap.add_argument("--labelled", type=int, default=3000,
                    help="stop once this many 'matched' (usable) samples exist")
    ap.add_argument("--seed", type=int, default=310)
    ap.add_argument("--test-frac", type=float, default=0.2)
    # difficulty knobs (defaults = the normal generator); e.g. a harder stress-test set:
    #   --noise 24 --jitter 35 --min-size 10 --max-size 18
    d = SceneConfig()
    ap.add_argument("--noise", type=float, default=d.noise_std, help="pixel noise std")
    ap.add_argument("--jitter", type=int, default=d.colour_jitter, help="+/- RGB variation per object")
    ap.add_argument("--min-size", type=float, default=d.min_size)
    ap.add_argument("--max-size", type=float, default=d.max_size)
    ap.add_argument("--overlap-prob", type=float, default=d.overlap_prob)
    ap.add_argument("--method", default="threshold", choices=["threshold", "kmeans"],
                    help="segmentation; kmeans keeps overlapping objects as training samples")
    args = ap.parse_args()

    cfg = SceneConfig(noise_std=args.noise, colour_jitter=args.jitter,
                      min_size=args.min_size, max_size=args.max_size,
                      overlap_prob=args.overlap_prob)
    data = build(args.labelled, args.seed, args.test_frac, cfg, method=args.method)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1))
    s = data["summary"]
    print(f"saved {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"scenes {s['n_scenes']}, true objects {s['n_true_objects']}, detections {s['n_samples']}")
    print(f"status: {s['status']}")
    print(f"missed objects: {s['n_missed_objects']}, box not found: {s['box_not_found']}")
    print(f"matched by split: {s['matched_by_split']}")
    print(f"matched by colour: {s['matched_by_colour']}")
    print(f"matched by shape: {s['matched_by_shape']}")
    print(f"matched and partly hidden: {s['matched_partly_hidden']}")


if __name__ == "__main__":
    main()
