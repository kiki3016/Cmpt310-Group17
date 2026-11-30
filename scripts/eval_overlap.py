"""

    python scripts/eval_overlap.py --scenes 400 --overlap-prob 0.6 --out results/overlap_baseline

Objects are grouped by how much they take part in an overlap, using the
generator's ground truth (never used by the robot itself):

  isolated       no other object within 6 px (the generator's normal gap)
  near (<6 px)   doesn't overlap, but another object is within 6 px
  on top        overlaps another object but is fully visible
  hidden <20%    80-99% of its area visible
  hidden 20-45%  55-80% visible (the generator never hides more than 45%)

and, for overlapping objects, by whether an overlapping partner has the SAME
colour label, which matters for step 3 (K-means on colour can split two
differently coloured objects but not two same-coloured ones).

It also runs an "oracle mask" check: the same KNN given each object's TRUE
visible pixels. That separates the two problems: segmentation (blobs merge)
and features (a partly hidden shape no longer looks like its class).

Evaluation scenes use a different seed from the training data and, by
default, a higher overlap probability so every group has enough objects.
Writes overlap_results.json, overlap_summary.md and overlap_baseline.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import numpy as np

from build_dataset import load_dataset
from classifier import KNNClassifier
from detector.features import (COLOUR_FEATURES, FEATURE_NAMES, SHAPE_FEATURES, detections_mask,
                               extract_features, feature_vector)
from detector.matching import match_detections
from detector.segment import Detection, detect
from sim import BOX_ID, SceneConfig, SceneGenerator, render
from sim.render import object_mask
from train_knn import choose_k

GROUPS = ["isolated", "near (<6 px)", "on top", "hidden <20%", "hidden 20-45%"]
SEG = ["matched", "merged", "poor_fit", "missed"]
NEAR_PX = 6  # the generator's normal gap between non-overlapping objects


def overlap_group(visible_frac: float, partners: list[int], near: list[int]) -> str:
    if not partners:
        return "near (<6 px)" if near else "isolated"
    if visible_frac >= 0.99:
        return "on top"
    if visible_frac >= 0.80:
        return "hidden <20%"
    return "hidden 20-45%"


def train_models(path: Path, seed: int):
    """Colour KNN and shape KNN, same features / k selection as train_knn.py."""
    Xtr, ctr, shtr, rows = load_dataset(path, split="train")
    groups = np.array([r["scene_id"] for r in rows])
    models = {}
    for task, feats, y in (("colour", COLOUR_FEATURES, ctr), ("shape", SHAPE_FEATURES, shtr)):
        idx = [FEATURE_NAMES.index(f) for f in feats]
        k, _ = choose_k(Xtr[:, idx], y, groups, sorted(set(y)), seed=seed)
        models[task] = (KNNClassifier(k=k).fit(Xtr[:, idx], y), idx, k)
        print(f"{task} KNN: k={k}, trained on {len(y)} matched blobs")
    return models


def oracle_detection(visible: np.ndarray) -> Detection | None:
    """A Detection built from the object's TRUE visible pixels (perfect segmentation).

    Used only to ask: if step 3 separated this object perfectly, would the
    current features + KNN still classify its partly hidden shape correctly?
    """
    m = visible.astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    mom = cv2.moments(c)
    if mom["m00"] == 0:
        return None
    filled = np.zeros(m.shape, np.uint8)
    cv2.drawContours(filled, [c], -1, 255, thickness=cv2.FILLED)
    return Detection(id=0, contour=c, bbox=tuple(int(v) for v in cv2.boundingRect(c)),
                     centroid=(mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]),
                     area=float(cv2.contourArea(c)), mask=filled > 0)


def classify(models, det, img, hsv, fg=None) -> dict:
    v = feature_vector(extract_features(det, img, hsv, fg=fg))[None, :]
    p = {}
    for task, (knn, idx, _) in models.items():
        proba = knn.predict_proba(v[:, idx])[0]
        p[task] = str(knn.classes_[int(np.argmax(proba))])
        p[task + "_conf"] = float(proba.max())
    return p


def evaluate_scenes(models, n_scenes: int, seed: int, cfg: SceneConfig, method: str = "threshold"):
    gen = SceneGenerator(cfg, seed=seed)
    objects, merged_blobs = [], []
    for s in range(n_scenes):
        scene = gen.generate()
        img, id_map = render(scene, return_id_map=True)
        result = detect(img, method=method)
        matches, missed = match_detections(result.objects, id_map)

        # classify every blob once
        fg = detections_mask(result.objects)
        preds = [classify(models, det, img, result.hsv, fg) for det in result.objects]
        true_fg = (id_map > 0) & (id_map < BOX_ID)  # oracle uses the true object pixels

        # which blob holds each true object
        blob_of = {}
        for b, m in enumerate(matches):
            for oid in m.object_ids:
                blob_of[oid] = b

        full = {o.id: object_mask(o, scene.width, scene.height) for o in scene.objects}
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * NEAR_PX + 1, 2 * NEAR_PX + 1))
        grown = {i: cv2.dilate(m.astype(np.uint8), kern).astype(bool) for i, m in full.items()}
        for o in scene.objects:
            visible = int((id_map == o.id).sum())
            partners = [p.id for p in scene.objects
                        if p.id != o.id and bool((full[o.id] & full[p.id]).any())]
            near = [p.id for p in scene.objects
                    if p.id != o.id and p.id not in partners and bool((grown[o.id] & full[p.id]).any())]
            vf = visible / max(1, int(full[o.id].sum()))
            b = blob_of.get(o.id)
            status = "missed" if b is None else matches[b].status
            pred = preds[b] if b is not None else {}
            colour_ok = pred.get("colour") == o.colour
            shape_ok = pred.get("shape") == o.shape
            od = oracle_detection(id_map == o.id)
            op = classify(models, od, img, result.hsv, true_fg) if od is not None else {}
            objects.append({
                "scene": s, "object_id": o.id, "colour": o.colour, "shape": o.shape,
                "visible_frac": round(vf, 4),
                "group": overlap_group(vf, partners, near),
                "n_partners": len(partners),
                "n_near": len(near),
                "same_colour_partner": any(scene.get(p).colour == o.colour for p in partners),
                "seg_status": status,
                "pred_colour": pred.get("colour"), "pred_shape": pred.get("shape"),
                "colour_ok": colour_ok, "shape_ok": shape_ok,
                "end_to_end_ok": status == "matched" and colour_ok and shape_ok,
                "oracle_pred_colour": op.get("colour"), "oracle_pred_shape": op.get("shape"),
                "oracle_colour_ok": op.get("colour") == o.colour,
                "oracle_shape_ok": op.get("shape") == o.shape,
            })

        for b, m in enumerate(matches):
            if m.status != "merged":
                continue
            members = [(scene.get(i).colour, scene.get(i).shape) for i in m.object_ids]
            p = preds[b]
            merged_blobs.append({
                "n_objects": len(members),
                "same_colour": len({c for c, _ in members}) == 1,
                "pred_is_a_member": (p["colour"], p["shape"]) in members,
                "colour_conf": p["colour_conf"], "shape_conf": p["shape_conf"],
            })
        if (s + 1) % 100 == 0:
            print(f"  {s + 1}/{n_scenes} scenes")
    return objects, merged_blobs


def rate(rows, key) -> float:
    return float(np.mean([r[key] for r in rows])) if rows else float("nan")


def summarise(objects, merged_blobs) -> dict:
    def block(rows):
        seg = {k: sum(r["seg_status"] == k for r in rows) for k in SEG}
        matched = [r for r in rows if r["seg_status"] == "matched"]
        return {
            "n": len(rows),
            "seg_counts": seg,
            "seg_rates": {k: (v / len(rows) if rows else float("nan")) for k, v in seg.items()},
            "classifier_acc_on_matched": {
                "colour": rate(matched, "colour_ok"), "shape": rate(matched, "shape_ok"),
                "both": float(np.mean([r["colour_ok"] and r["shape_ok"] for r in matched])) if matched else float("nan"),
            },
            "end_to_end_acc": rate(rows, "end_to_end_ok"),
            "oracle_mask_acc": {"colour": rate(rows, "oracle_colour_ok"),
                                "shape": rate(rows, "oracle_shape_ok")},
        }

    overlapping = [r for r in objects if r["n_partners"] > 0]
    out = {
        "all": block(objects),
        "by_group": {g: block([r for r in objects if r["group"] == g]) for g in GROUPS},
        "overlapping_by_partner_colour": {
            "different colour": block([r for r in overlapping if not r["same_colour_partner"]]),
            "same colour": block([r for r in overlapping if r["same_colour_partner"]]),
        },
    }
    if merged_blobs:
        matched_conf = [min(r["colour_conf"], r["shape_conf"]) for r in merged_blobs]
        out["merged_blobs"] = {
            "n": len(merged_blobs),
            "pred_matches_one_member": rate(merged_blobs, "pred_is_a_member"),
            "mean_min_vote_share": float(np.mean(matched_conf)),
            "share_unanimous_vote": float(np.mean([c >= 0.999 for c in matched_conf])),
        }
    return out


def to_markdown(summary: dict, args, ks: dict) -> str:
    pct = lambda x: "-" if x != x else f"{100 * x:.1f}%"  # noqa: E731 (nan -> "-")
    lines = [
        "# Overlap baseline (Milestone 2, step 1)",
        "",
        f"Detector: {args.method}. KNN k: colour={ks['colour']}, shape={ks['shape']} "
        f"(trained on `{args.train_dataset}` train split).",
        f"Evaluation: {args.scenes} new scenes, seed {args.seed}, overlap_prob {args.overlap_prob}. "
        "Every true object is scored, not just cleanly separated blobs.",
        "",
        "| group | objects | matched | merged | poor fit | missed | KNN acc on matched (colour+shape) | end-to-end |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def row(name, b):
        r = b["seg_rates"]
        return (f"| {name} | {b['n']} | {pct(r['matched'])} | {pct(r['merged'])} | {pct(r['poor_fit'])} | "
                f"{pct(r['missed'])} | {pct(b['classifier_acc_on_matched']['both'])} | {pct(b['end_to_end_acc'])} |")

    for g in GROUPS:
        lines.append(row(g, summary["by_group"][g]))
    lines.append(row("**all**", summary["all"]))
    lines += ["", "If segmentation were perfect (KNN given each object's true visible pixels):", "",
              "| group | colour acc | shape acc |", "|---|---|---|"]
    for g in GROUPS:
        a = summary["by_group"][g]["oracle_mask_acc"]
        lines.append(f"| {g} | {pct(a['colour'])} | {pct(a['shape'])} |")
    lines += ["", "Overlapping objects only, by partner colour:", "",
              "| partner | objects | matched | merged | end-to-end |", "|---|---|---|---|---|"]
    for name, b in summary["overlapping_by_partner_colour"].items():
        r = b["seg_rates"]
        lines.append(f"| {name} | {b['n']} | {pct(r['matched'])} | {pct(r['merged'])} | {pct(b['end_to_end_acc'])} |")
    if "merged_blobs" in summary:
        m = summary["merged_blobs"]
        lines += ["", f"Merged blobs: {m['n']}. The KNN still outputs a label for every one of them: "
                  f"{pct(m['pred_matches_one_member'])} match one of the objects inside, and "
                  f"{pct(m['share_unanimous_vote'])} get a unanimous vote from all k neighbours, so "
                  "the vote share cannot be used to flag a merged blob."]
    return "\n".join(lines) + "\n"


def save_figure(summary: dict, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figure")
        return
    groups = GROUPS
    colours = {"matched": "#3b7dd8", "poor_fit": "#9db9e6", "merged": "#d8573b", "missed": "#999999"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    bottom = np.zeros(len(groups))
    for k in ["matched", "poor_fit", "merged", "missed"]:
        vals = np.array([summary["by_group"][g]["seg_rates"][k] for g in groups]) * 100
        vals = np.nan_to_num(vals)
        ax1.bar(groups, vals, bottom=bottom, label=k.replace("_", " "), color=colours[k])
        bottom += vals
    ax1.set_ylabel("% of true objects")
    ax1.set_title("Segmentation outcome by overlap group")
    ax1.legend(fontsize=8, loc="lower left")
    ax1.tick_params(axis="x", labelsize=8)

    x = np.arange(len(groups))
    w = 0.27
    e2e = [summary["by_group"][g]["end_to_end_acc"] * 100 for g in groups]
    o_col = [summary["by_group"][g]["oracle_mask_acc"]["colour"] * 100 for g in groups]
    o_shp = [summary["by_group"][g]["oracle_mask_acc"]["shape"] * 100 for g in groups]
    ax2.bar(x - w, np.nan_to_num(e2e), w, label="end-to-end now (colour+shape)", color="#d8573b")
    ax2.bar(x, np.nan_to_num(o_col), w, label="perfect mask: colour", color="#9db9e6")
    ax2.bar(x + w, np.nan_to_num(o_shp), w, label="perfect mask: shape", color="#3b7dd8")
    ax2.set_xticks(x, groups, fontsize=8)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("% correct")
    ax2.set_title("Current pipeline vs KNN on perfectly segmented objects")
    ax2.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dataset", default="data/dataset.json",
                    help="built by scripts/build_dataset.py (default settings, seed 310)")
    ap.add_argument("--scenes", type=int, default=400, help="number of evaluation scenes")
    ap.add_argument("--seed", type=int, default=9310, help="evaluation seed (different from training)")
    ap.add_argument("--overlap-prob", type=float, default=0.6,
                    help="generator overlap probability for evaluation scenes (default config: 0.25)")
    ap.add_argument("--method", default="threshold", choices=["threshold", "kmeans"],
                    help="segmentation method passed to detector.detect")
    ap.add_argument("--out", default="results/overlap_baseline")
    args = ap.parse_args()

    path = Path(args.train_dataset)
    if not path.exists():
        sys.exit(f"{path} not found; build it first: python scripts/build_dataset.py --out {path}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = train_models(path, seed=0)
    ks = {t: m[2] for t, m in models.items()}
    cfg = SceneConfig(overlap_prob=args.overlap_prob)
    objects, merged_blobs = evaluate_scenes(models, args.scenes, args.seed, cfg, args.method)
    summary = summarise(objects, merged_blobs)

    md = to_markdown(summary, args, ks)
    (out_dir / "overlap_summary.md").write_text(md)
    (out_dir / "overlap_results.json").write_text(json.dumps({
        "settings": {**vars(args), "k": ks},
        "summary": summary,
        "objects": objects,
        "merged_blobs": merged_blobs,
    }, indent=1))
    save_figure(summary, out_dir / "overlap_baseline.png")
    print("\n" + md)
    print(f"saved {out_dir}/overlap_summary.md, overlap_results.json, overlap_baseline.png")


if __name__ == "__main__":
    main()
