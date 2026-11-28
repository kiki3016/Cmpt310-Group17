import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from detector.kmeans import KMeans
from detector.matching import match_detections
from detector.segment import detect, find_box, kmeans_foreground, preprocess, threshold_objects
from sim import BOX_ID, SceneConfig, SceneGenerator, render, render_id_map


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


def test_preprocess_shape():
    img = render(SceneGenerator().generate(seed=1))
    hsv = preprocess(img)
    assert hsv.shape == img.shape and hsv.dtype == np.uint8


def test_find_box_matches_ground_truth():
    gen = SceneGenerator(seed=11)
    for _ in range(30):
        s = gen.generate()
        img, ids = render(s, return_id_map=True)
        box = find_box(preprocess(img))
        assert box is not None
        assert _iou(box.bbox, (s.box.x, s.box.y, s.box.w, s.box.h)) > 0.95
        # mask covers every box pixel and no object pixel
        assert box.mask[ids == BOX_ID].all()
        assert not box.mask[(ids > 0) & (ids < BOX_ID)].any()


def test_find_box_with_object_inside():
    s = SceneGenerator().generate(seed=3)
    s.objects[0].x, s.objects[0].y = s.box.center
    box = find_box(preprocess(render(s)))
    assert box is not None
    assert abs(box.center[0] - s.box.center[0]) < 2 and abs(box.center[1] - s.box.center[1]) < 2


def test_find_box_returns_none_without_box():
    s = SceneGenerator().generate(seed=3)
    s.box.x = s.box.y = -1000  # move the box off-screen
    assert find_box(preprocess(render(s))) is None


def test_threshold_objects_matches_true_pixels():
    gen = SceneGenerator(seed=21)
    tp = fp = fn = 0
    for _ in range(20):
        s = gen.generate()
        img, ids = render(s, return_id_map=True)
        hsv = preprocess(img)
        box = find_box(hsv)
        m = threshold_objects(hsv, box) > 0
        gt = (ids > 0) & (ids < BOX_ID)
        tp += (m & gt).sum()
        fp += (m & ~gt).sum()
        fn += (~m & gt).sum()
        assert not m[box.mask].any()  # nothing inside the box area
    assert tp / (tp + fn) > 0.99      # caught almost every object pixel
    assert tp / (tp + fp) > 0.99      # almost nothing marked that isn't an object


def test_threshold_objects_output_format():
    hsv = preprocess(render(SceneGenerator().generate(seed=2)))
    m = threshold_objects(hsv, find_box(hsv))
    assert m.dtype == np.uint8 and m.shape == hsv.shape[:2]
    assert set(np.unique(m)) <= {0, 255}


# ------------------------------------------------------------------ K-means

def test_kmeans_finds_separated_groups():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [5, 5], [0, 5]])
    X = np.vstack([c + 0.3 * rng.standard_normal((50, 2)) for c in centres])
    km = KMeans(k=3, seed=0).fit(X)
    # every true group ends up in exactly one cluster
    for g in range(3):
        assert len(set(km.labels_[g * 50:(g + 1) * 50])) == 1
    assert len(set(km.labels_)) == 3


def test_kmeans_foreground_matches_true_pixels():
    gen = SceneGenerator(seed=21)
    tp = fp = fn = 0
    for _ in range(20):
        s = gen.generate()
        img, ids = render(s, return_id_map=True)
        hsv = preprocess(img)
        m = kmeans_foreground(hsv, find_box(hsv))[0] > 0
        gt = (ids > 0) & (ids < BOX_ID)
        tp += (m & gt).sum()
        fp += (m & ~gt).sum()
        fn += (~m & gt).sum()
    assert tp / (tp + fn) > 0.99
    assert tp / (tp + fp) > 0.99


def test_kmeans_splits_different_colour_overlaps():
    gen = SceneGenerator(SceneConfig(overlap_prob=0.6), seed=5)
    n_matched = {"threshold": 0, "kmeans": 0}
    for _ in range(15):
        s = gen.generate()
        img, ids = render(s, return_id_map=True)
        for method in n_matched:
            matches, _ = match_detections(detect(img, method=method).objects, ids)
            n_matched[method] += sum(m.status == "matched" for m in matches)
    assert n_matched["kmeans"] > 1.5 * n_matched["threshold"]
