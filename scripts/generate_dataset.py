"""Generate a labelled synthetic dataset of tabletop scenes.

    python scripts/generate_dataset.py --objects 3000 --out data/synth

Writes:
    out/images/scene_00000.png   camera image (noise + lighting)
    out/masks/scene_00000.png    instance map: pixel value = object id,
                                 0 = table, 255 = box (read as greyscale)
    out/scenes.jsonl             one full Scene per line (Scene.from_dict)
    out/labels.csv               one row per object, with a train/test split
                                 assigned per scene (no scene leaks across)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pygame

from sim import SceneConfig, SceneGenerator, array_to_surface, object_labels, render

FIELDS = [
    "scene_id", "split", "image", "mask", "object_id", "shape", "colour",
    "r", "g", "b", "x", "y", "size", "rotation", "z",
    "bbox_x", "bbox_y", "bbox_w", "bbox_h",
    "area_full", "area_visible", "visible_frac",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--objects", type=int, default=3000, help="stop once this many objects are generated")
    ap.add_argument("--seed", type=int, default=310)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--clean", action="store_true", help="no noise / uneven lighting")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    gen = SceneGenerator(SceneConfig(), seed=args.seed)
    split_rng = np.random.default_rng(args.seed + 1)

    n_obj = n_scene = 0
    counts: dict[str, int] = {}
    with open(out / "labels.csv", "w", newline="") as fcsv, open(out / "scenes.jsonl", "w") as fjs:
        writer = csv.DictWriter(fcsv, fieldnames=FIELDS)
        writer.writeheader()
        while n_obj < args.objects:
            scene = gen.generate()
            img, id_map = render(scene, clean=args.clean, return_id_map=True)
            name = f"scene_{n_scene:05d}.png"
            pygame.image.save(array_to_surface(img), str(out / "images" / name))
            pygame.image.save(array_to_surface(np.repeat(id_map[..., None], 3, axis=2)),
                              str(out / "masks" / name))
            fjs.write(json.dumps({"scene_id": n_scene, **scene.to_dict()}) + "\n")

            split = "test" if split_rng.random() < args.test_frac else "train"
            for lab in object_labels(scene, id_map):
                bx, by, bw, bh = lab["bbox"]
                writer.writerow({
                    "scene_id": n_scene, "split": split,
                    "image": f"images/{name}", "mask": f"masks/{name}",
                    "object_id": lab["id"], "shape": lab["shape"], "colour": lab["colour"],
                    "r": lab["rgb"][0], "g": lab["rgb"][1], "b": lab["rgb"][2],
                    "x": round(lab["x"], 2), "y": round(lab["y"], 2),
                    "size": round(lab["size"], 2), "rotation": round(lab["rotation"], 2),
                    "z": lab["z"], "bbox_x": bx, "bbox_y": by, "bbox_w": bw, "bbox_h": bh,
                    "area_full": lab["area_full"], "area_visible": lab["area_visible"],
                    "visible_frac": lab["visible_frac"],
                })
                key = f"{lab['colour']} {lab['shape']}"
                counts[key] = counts.get(key, 0) + 1
                n_obj += 1
            n_scene += 1
            if n_scene % 100 == 0:
                print(f"{n_scene} scenes, {n_obj} objects")

    print(f"Done: {n_scene} scenes, {n_obj} objects -> {out}")
    for k in sorted(counts):
        print(f"  {k:16s} {counts[k]}")


if __name__ == "__main__":
    main()
