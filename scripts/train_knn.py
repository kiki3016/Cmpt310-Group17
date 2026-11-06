"""Train and evaluate the from-scratch KNN for colour and shape, and compare
it with scikit-learn's KNeighborsClassifier.

    python scripts/train_knn.py --dataset data/dataset.json --out results

Steps, for each task (colour, shape):
  1. load the 'matched' samples; train = split 'train' (80%), test = 'test' (20%)
  2. choose k by 5-fold cross-validation on the TRAINING set only, with folds
     grouped by scene (objects from one scene never sit in two folds)
  3. fit on the whole training set with that k, predict the test set
  4. report accuracy, macro-F1, per-class scores and the confusion matrix
  5. run scikit-learn's KNN with the same k and scaling and compare
     predictions, scores and speed

Writes  results/knn_results.json, results/knn_confusion.png, results/knn_cv.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from build_dataset import load_dataset
from classifier import KNNClassifier, evaluate, format_confusion, macro_f1
from detector.features import COLOUR_FEATURES, FEATURE_NAMES, SHAPE_FEATURES

K_GRID = [1, 3, 5, 7, 9, 11, 15, 21, 31]
TASKS = {
    "colour": COLOUR_FEATURES,
    "shape": SHAPE_FEATURES,
}


def group_folds(groups: np.ndarray, n_folds: int, seed: int) -> list[np.ndarray]:
    """Split unique scene ids into n_folds groups; return a test mask per fold."""
    rng = np.random.default_rng(seed)
    scenes = rng.permutation(np.unique(groups))
    return [np.isin(groups, chunk) for chunk in np.array_split(scenes, n_folds)]


def choose_k(X, y, groups, labels, n_folds=5, seed=0) -> tuple[int, list[dict]]:
    """Cross-validated macro-F1 for each k. Pick the best; on a tie, the
    LARGER k, because more neighbours voting is less sensitive to a single
    odd training example."""
    folds = group_folds(groups, n_folds, seed)
    table = []
    for k in K_GRID:
        scores = []
        for test_mask in folds:
            knn = KNNClassifier(k=k).fit(X[~test_mask], y[~test_mask])
            scores.append(macro_f1(y[test_mask], knn.predict(X[test_mask]), labels))
        table.append({"k": k, "cv_macro_f1": float(np.mean(scores)), "cv_std": float(np.std(scores))})
    best = max(table, key=lambda r: (round(r["cv_macro_f1"], 6), r["k"]))
    return best["k"], table


def run_task(name, feats, path, k_arg, seed) -> dict:
    idx = [FEATURE_NAMES.index(f) for f in feats]
    Xtr, ctr, str_, rtr = load_dataset(path, split="train")
    Xte, cte, ste, rte = load_dataset(path, split="test")
    ytr, yte = (ctr, cte) if name == "colour" else (str_, ste)
    Xtr, Xte = Xtr[:, idx], Xte[:, idx]
    groups = np.array([r["scene_id"] for r in rtr])
    labels = sorted(set(ytr) | set(yte))

    if k_arg == "auto":
        k, cv_table = choose_k(Xtr, ytr, groups, labels, seed=seed)
    else:
        k, cv_table = int(k_arg), []

    # ours
    t0 = time.perf_counter()
    ours = KNNClassifier(k=k).fit(Xtr, ytr)
    pred = ours.predict(Xte)
    t_ours = time.perf_counter() - t0

    out = {
        "task": name, "features": feats, "k": k, "cv": cv_table,
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "ours": {**evaluate(yte, pred, labels), "seconds": t_ours},
    }

    # scikit-learn, same k, same scaling, brute-force search
    try:
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        t0 = time.perf_counter()
        sk = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, algorithm="brute"))
        sk.fit(Xtr, ytr)
        sk_pred = sk.predict(Xte)
        t_sk = time.perf_counter() - t0
        out["sklearn"] = {**evaluate(yte, sk_pred, labels), "seconds": t_sk}
        out["agreement"] = float(np.mean(pred == sk_pred))
    except ImportError:
        out["sklearn"] = None
        out["agreement"] = None

    # where do mistakes happen? (useful for the report)
    wrong = np.nonzero(pred != yte)[0]
    out["mistakes"] = [{"sample_id": rte[i]["sample_id"], "scene_id": rte[i]["scene_id"],
                        "true": str(yte[i]), "pred": str(pred[i])} for i in wrong]
    return out


def print_task(r: dict) -> None:
    o, s = r["ours"], r["sklearn"]
    print(f"\n=== {r['task'].upper()}  ({len(r['features'])} features, k={r['k']}, "
          f"train {r['n_train']}, test {r['n_test']}) ===")
    if r["cv"]:
        print("5-fold CV on train (grouped by scene), macro-F1:")
        print("   " + "  ".join(f"k={c['k']}: {c['cv_macro_f1']:.4f}" for c in r["cv"]))
    print(f"{'':12s}{'accuracy':>10s}{'macro-F1':>10s}{'time (s)':>10s}")
    print(f"{'ours':12s}{o['accuracy']:10.4f}{o['macro_f1']:10.4f}{o['seconds']:10.4f}")
    if s:
        print(f"{'sklearn':12s}{s['accuracy']:10.4f}{s['macro_f1']:10.4f}{s['seconds']:10.4f}")
        print(f"predictions identical: {r['agreement']:.2%}")
    print("per class (ours):  " + "  ".join(
        f"{lab} F1={v['f1']:.3f}" for lab, v in o["per_class"].items()))
    print("confusion matrix (ours), rows = true, columns = predicted:")
    print(format_confusion(o["confusion_matrix"], o["labels"]))
    if r["mistakes"]:
        print(f"mistakes: {[(m['true'], m['pred']) for m in r['mistakes']]}")
    n = r["n_test"]
    err = (1 - o["accuracy"]) * n
    if err == 0:
        print(f"0 errors in {n}: true error rate <= {3 / n:.2%} with 95% confidence (rule of three)")


def save_figures(results: list[dict], out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures")
        return

    # confusion matrices: one row per task, ours vs sklearn
    cols = 2 if results[0]["sklearn"] else 1
    fig, axes = plt.subplots(len(results), cols, figsize=(5.2 * cols, 4.6 * len(results)), squeeze=False)
    for row, r in enumerate(results):
        for col, who in enumerate(["ours", "sklearn"][:cols]):
            ax = axes[row][col]
            cm = np.array(r[who]["confusion_matrix"])
            labels = r[who]["labels"]
            ax.imshow(cm, cmap="Blues")
            for i in range(len(labels)):
                for j in range(len(labels)):
                    v = cm[i, j]
                    ax.text(j, i, str(v), ha="center", va="center",
                            color="white" if v > cm.max() / 2 else "black", fontsize=10)
            ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
            ax.set_yticks(range(len(labels)), labels)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            title = "NumPy KNN (ours)" if who == "ours" else "scikit-learn KNN"
            ax.set_title(f"{r['task']}: {title}\nacc {r[who]['accuracy']:.3f}, "
                         f"macro-F1 {r[who]['macro_f1']:.3f}, k={r['k']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "knn_confusion.png", dpi=130)
    plt.close(fig)

    # CV curve
    if all(r["cv"] for r in results):
        fig, ax = plt.subplots(figsize=(6, 3.6))
        lowest = 1.0
        for r in results:
            ks = [c["k"] for c in r["cv"]]
            mean = np.array([c["cv_macro_f1"] for c in r["cv"]])
            std = np.array([c["cv_std"] for c in r["cv"]])
            # +/- 1 std across folds, clipped so the bar never goes above F1 = 1
            yerr = [std, np.minimum(std, 1.0 - mean)]
            ax.errorbar(ks, mean, yerr=yerr, marker="o", capsize=3,
                        label=f"{r['task']} (chosen k={r['k']})")
            lowest = min(lowest, float((mean - std).min()))
        # keep at least a 5-point window so tiny differences aren't exaggerated
        ax.set_ylim(min(0.95, lowest - 0.005), 1.002)
        ax.set_xlabel("k (neighbours)")
        ax.set_ylabel("CV macro-F1")
        ax.set_title("Choosing k: 5-fold CV on the training set")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "knn_cv.png", dpi=130)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="data/dataset.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--k", default="auto", help="'auto' (cross-validate) or a number")
    ap.add_argument("--features", default="task", choices=["task", "all"],
                    help="task: colour features for colour, shape features for shape; all: all 14 for both")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name, feats in TASKS.items():
        feats = FEATURE_NAMES if args.features == "all" else feats
        r = run_task(name, feats, args.dataset, args.k, args.seed)
        print_task(r)
        results.append(r)

    (out_dir / "knn_results.json").write_text(json.dumps(
        {"dataset": str(args.dataset), "features_mode": args.features, "tasks": results}, indent=1))
    save_figures(results, out_dir)
    print(f"\nsaved {out_dir / 'knn_results.json'}, {out_dir / 'knn_confusion.png'}, {out_dir / 'knn_cv.png'}")


if __name__ == "__main__":
    main()
