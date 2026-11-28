import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pytest

from classifier import (KNNClassifier, StandardScaler, accuracy, confusion_matrix, evaluate,
                        macro_f1, per_class_scores)


def _hard_data(seed=0, n=600, d=6, classes=4):
    """Overlapping blobs, so a KNN makes plenty of mistakes."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 0.7, (classes, d))
    y = rng.integers(0, classes, n)
    X = centres[y] + rng.normal(0, 1.0, (n, d))
    X[:, 0] *= 500  # one feature on a much bigger scale, like 'area'
    names = np.array(["delta", "alpha", "charlie", "bravo"])[:classes]
    return X, names[y]


# ---------------------------------------------------------------- KNN

def test_scaler_mean_zero_std_one():
    X, _ = _hard_data()
    Z = StandardScaler().fit_transform(X)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9) and np.allclose(Z.std(axis=0), 1)


def test_k1_memorises_training_set():
    X, y = _hard_data()
    assert KNNClassifier(k=1).fit(X, y).score(X, y) == 1.0


def test_simple_vote():
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0]])
    y = np.array(["a", "a", "a", "b", "b"])
    knn = KNNClassifier(k=3, scale=False).fit(X, y)
    assert list(knn.predict([[0.5], [10.5]])) == ["a", "b"]


def test_tie_goes_to_alphabetically_first_label():
    X = np.array([[0.0], [2.0]])
    y = np.array(["zebra", "apple"])
    assert KNNClassifier(k=2, scale=False).fit(X, y).predict([[1.0]])[0] == "apple"


def test_distance_weighting_exact_match_wins():
    X = np.array([[0.0], [1.0], [1.1]])
    y = np.array(["a", "b", "b"])
    knn = KNNClassifier(k=3, weights="distance", scale=False).fit(X, y)
    assert knn.predict([[0.0]])[0] == "a"


def test_bad_k_rejected():
    X, y = _hard_data(n=10)
    with pytest.raises(ValueError):
        KNNClassifier(k=0)
    with pytest.raises(ValueError):
        KNNClassifier(k=11).fit(X, y)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("k", [1, 2, 5, 15])
def test_matches_sklearn_including_mistakes(k, weights):
    sk = pytest.importorskip("sklearn.neighbors")
    from sklearn.preprocessing import StandardScaler as SkScaler
    X, y = _hard_data(seed=k)
    Xtr, Xte, ytr, yte = X[:450], X[450:], y[:450], y[450:]
    ours = KNNClassifier(k=k, weights=weights).fit(Xtr, ytr).predict(Xte)
    s = SkScaler().fit(Xtr)
    theirs = sk.KNeighborsClassifier(k, weights=weights, algorithm="brute").fit(
        s.transform(Xtr), ytr).predict(s.transform(Xte))
    assert accuracy(yte, ours) < 0.95          # the test is only meaningful with errors
    assert np.array_equal(ours, theirs)


def test_batching_does_not_change_results():
    X, y = _hard_data()
    a = KNNClassifier(k=5).fit(X[:400], y[:400]).predict(X[400:])
    b = KNNClassifier(k=5, batch_size=7).fit(X[:400], y[:400]).predict(X[400:])
    assert np.array_equal(a, b)


# ---------------------------------------------------------------- metrics

def test_metrics_by_hand():
    y_true = ["cat", "cat", "cat", "dog", "dog", "fox"]
    y_pred = ["cat", "cat", "dog", "dog", "fox", "fox"]
    labels = ["cat", "dog", "fox"]
    cm = confusion_matrix(y_true, y_pred, labels)
    assert cm.tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    pc = per_class_scores(cm)
    # cat: P=2/2, R=2/3 -> F1=0.8 ; dog: P=1/2, R=1/2 -> 0.5 ; fox: P=1/2, R=1 -> 2/3
    assert np.allclose(pc["f1"], [0.8, 0.5, 2 / 3])
    assert np.isclose(macro_f1(y_true, y_pred, labels), (0.8 + 0.5 + 2 / 3) / 3)
    assert np.isclose(accuracy(y_true, y_pred), 4 / 6)


def test_metrics_match_sklearn():
    m = pytest.importorskip("sklearn.metrics")
    X, y = _hard_data(seed=3)
    pred = KNNClassifier(k=3).fit(X[:400], y[:400]).predict(X[400:])
    labels = sorted(set(y))
    e = evaluate(y[400:], pred, labels)
    assert np.isclose(e["macro_f1"], m.f1_score(y[400:], pred, average="macro"))
    assert e["confusion_matrix"] == m.confusion_matrix(y[400:], pred, labels=labels).tolist()


def test_class_never_predicted_has_f1_zero():
    pc = per_class_scores(confusion_matrix(["a", "b"], ["a", "a"], ["a", "b"]))
    assert pc["f1"][1] == 0.0


# ---------------------------------------------------------------- training script

def test_group_folds_keep_scenes_together():
    from train_knn import group_folds
    groups = np.repeat(np.arange(50), 4)
    folds = group_folds(groups, 5, seed=0)
    assert np.array_equal(np.sum(folds, axis=0), np.ones(len(groups)))  # each row in exactly one fold
    for f in folds:
        assert not set(groups[f]) & set(groups[~f])


def test_run_task_end_to_end(tmp_path):
    from build_dataset import build
    from detector.features import COLOUR_FEATURES
    from train_knn import run_task
    path = tmp_path / "ds.json"
    path.write_text(json.dumps(build(labelled=120, seed=4, test_frac=0.25)))
    r = run_task("colour", COLOUR_FEATURES, path, "auto", seed=0)
    assert r["k"] in [c["k"] for c in r["cv"]]
    assert 0.9 <= r["ours"]["accuracy"] <= 1.0
    assert r["n_test"] == sum(sum(row) for row in r["ours"]["confusion_matrix"])
