"""Save the training rows Seeing needs into a small file that git tracks.

    python scripts/build_dataset.py --method kmeans --out data/dataset_pipeline.json
    python scripts/export_seeing_model.py --dataset data/dataset_pipeline.json

data/ is git-ignored, so the pipeline can't rely on it. This writes
detector/seeing_model.npz: the colour- and shape-feature matrices and labels
of every 'matched' sample (train + test), plus the feature names. KNN has no
weights, so these rows ARE the model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="data/dataset_pipeline.json")
    ap.add_argument("--out", default=str(ROOT / "detector" / "seeing_model.npz"))
    args = ap.parse_args()

    data = json.loads(Path(args.dataset).read_text())
    info = data["info"]
    rows = [r for r in data["samples"] if r["status"] == "matched" and r["label"]]
    cf, sf = list(info["colour_features"]), list(info["shape_features"])
    np.savez_compressed(
        args.out,
        colour_features=np.array(cf), shape_features=np.array(sf),
        X_colour=np.array([[r["features"][n] for n in cf] for r in rows], dtype=np.float32),
        X_shape=np.array([[r["features"][n] for n in sf] for r in rows], dtype=np.float32),
        colour=np.array([r["label"]["colour"] for r in rows]),
        shape=np.array([r["label"]["shape"] for r in rows]),
        source=np.array(str(args.dataset)),
    )
    print(f"saved {args.out} ({Path(args.out).stat().st_size / 1e3:.0f} KB, {len(rows)} samples)")


if __name__ == "__main__":
    main()
