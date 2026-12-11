"""
    Plot end-to-end recognition by overlap group for the three detector versions.
        python scripts/plot_progress.py --out results/progress.png

    Reads the overlap_results.json files written by scripts/eval_overlap.py:
        results/overlap_baseline_default, results/overlap_baseline        threshold detector
        results/overlap_kmeans_default,   results/overlap_kmeans          K-means detector, KNN from data/dataset.json
        results/overlap_final_default,    results/overlap_final           K-means detector, KNN from data/dataset_kmeans.json
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["isolated", "near (<6 px)", "on top", "hidden <20%", "hidden 20-45%"]
VERSIONS = [
    ("threshold baseline", "overlap_baseline", "#b9cde8"),
    ("K-means detector", "overlap_kmeans", "#5b8fd1"),
    ("K-means, retrained KNN", "overlap_final", "#1d4f91"),
]


def load(folder: str) -> dict:
    return json.loads((ROOT / "results" / folder / "overlap_results.json").read_text())["summary"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/progress.png")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    for ax, (suffix, title) in zip(axes, [("_default", "overlap 0.25"), ("", "overlap 0.6")]):
        x = np.arange(len(GROUPS) + 1)
        w = 0.27
        for i, (name, folder, colour) in enumerate(VERSIONS):
            s = load(folder + suffix)
            vals = [s["by_group"][g]["end_to_end_acc"] * 100 for g in GROUPS] + [s["all"]["end_to_end_acc"] * 100]
            bars = ax.bar(x + (i - 1) * w, np.nan_to_num(vals), w, label=name, color=colour)
            ax.text(bars[-1].get_x() + w / 2, vals[-1] + 1.5, f"{vals[-1]:.0f}", ha="center", fontsize=8)
        ax.set_xticks(x, GROUPS + ["all"], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 108)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% of objects correct (colour and shape)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = ROOT / args.out
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
