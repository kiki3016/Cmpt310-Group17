import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import numpy as np

from build_dataset import build, load_dataset
from detector.features import FEATURE_NAMES, detections_mask, extract_features
from detector.matching import match_detections
from detector.segment import clean_mask, detect, find_objects
from sim import SceneGenerator, render


# ---------------------------------------------------------------- steps 4-5

def test_clean_mask_removes_specks_and_fills_holes():
    m = np.zeros((100, 100), np.uint8)
    m[30:70, 30:70] = 255
    m[50, 50] = 0          # 1-px hole inside the object
    m[5, 5] = 255          # 1-px speck on the table
    out = clean_mask(m)
    assert out[50, 50] == 255 and out[5, 5] == 0


def test_find_objects_one_per_separate_object():
    s = SceneGenerator().generate(seed=0)   # 9 objects, none overlapping (pipeline generator)
    r = detect(render(s))
    assert len(r.objects) == len(s.objects)
    assert [d.id for d in r.objects] == list(range(1, len(r.objects) + 1))


def test_overlapping_objects_merge():
    s = SceneGenerator().generate(seed=3)   # 6 objects, two overlapping pairs (pipeline generator)
    img, ids = render(s, return_id_map=True)
    r = detect(img)
    matches, missed = match_detections(r.objects, ids)
    assert len(r.objects) < len(s.objects)
    assert sum(m.status == "merged" for m in matches) == 2
    assert missed == []


def test_find_objects_drops_tiny_blobs():
    m = np.zeros((100, 100), np.uint8)
    cv2.circle(m, (50, 50), 20, 255, -1)
    m[2:6, 2:6] = 255      # 16 px
    assert len(find_objects(m)) == 1


# ---------------------------------------------------------------- features

def _shape_feats(draw):
    img = np.full((200, 200, 3), 190, np.uint8)
    draw(img)
    r = detect(img)
    assert len(r.objects) == 1
    return extract_features(r.objects[0], img, r.hsv)


def test_shape_features_separate_shapes():
    red = (205, 45, 45)
    sq = _shape_feats(lambda im: cv2.rectangle(im, (70, 70), (130, 130), red, -1))
    ci = _shape_feats(lambda im: cv2.circle(im, (100, 100), 32, red, -1))
    tri = _shape_feats(lambda im: cv2.fillPoly(im, [np.array([[100, 50], [150, 140], [50, 140]])], red))
    assert sq["n_vertices"] == 4 and tri["n_vertices"] == 3
    assert ci["circle_fill"] > sq["circle_fill"] > tri["circle_fill"]
    assert sq["rect_fill"] > 0.95 and tri["triangle_fill"] > 0.95
    assert set(sq) == set(FEATURE_NAMES)


def test_free_edge_features_with_occlusion():
    """Red square with a blue circle covering one corner: the free outline
    still shows the square's 90-degree corners, and the circle still fits a circle."""
    img = np.full((200, 200, 3), 190, np.uint8)
    cv2.rectangle(img, (60, 60), (130, 130), (205, 45, 45), -1)
    cv2.circle(img, (135, 135), 28, (45, 85, 205), -1)
    r = detect(img, method="kmeans")
    assert len(r.objects) == 2
    fg = detections_mask(r.objects)
    feats = [extract_features(d, img, r.hsv, fg=fg) for d in r.objects]
    sq, ci = sorted(feats, key=lambda f: f["hue_cos"], reverse=True)  # red first
    assert sq["free_frac"] < 0.95 and ci["free_frac"] < 0.95
    assert 80 < sq["min_corner_angle"] < 100
    assert sq["circle_fit_err"] > 0.06 and sq["straight_frac"] > 0.6
    assert ci["circle_fit_err"] < 0.04 and ci["straight_frac"] < 0.2


def test_red_hue_wraps():
    """Red sits at hue ~0/360, so its mean direction points along +cos."""
    f = _shape_feats(lambda im: cv2.circle(im, (100, 100), 32, (205, 45, 45), -1))
    assert f["hue_cos"] > 0.9


# ---------------------------------------------------------------- dataset

def test_build_dataset_small(tmp_path):
    data = build(labelled=40, seed=5, test_frac=0.3)
    path = tmp_path / "ds.json"
    path.write_text(json.dumps(data))

    samples = data["samples"]
    assert sum(s["status"] == "matched" for s in samples) >= 40
    for s in samples:
        assert set(s["features"]) == set(FEATURE_NAMES)
        assert (s["label"] is None) == (s["status"] in ("merged", "false_positive"))
    # split is per scene: a scene's samples all share one split
    by_scene = {}
    for s in samples:
        by_scene.setdefault(s["scene_id"], set()).add(s["split"])
    assert all(len(v) == 1 for v in by_scene.values())

    X, colours, shapes, rows = load_dataset(path, split="train")
    assert X.shape == (len(rows), len(FEATURE_NAMES))
    assert all(c in data["info"]["colours"] for c in colours)
    assert all(s in data["info"]["shapes"] for s in shapes)


def test_build_dataset_is_reproducible():
    a = build(labelled=10, seed=8, test_frac=0.2)
    b = build(labelled=10, seed=8, test_frac=0.2)
    assert a["samples"] == b["samples"]
