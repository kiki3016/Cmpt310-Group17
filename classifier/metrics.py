"""Classification metrics, from scratch in NumPy."""
from __future__ import annotations

import numpy as np


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, labels) -> np.ndarray:
    """cm[i, j] = number of objects whose true label is labels[i]
    and that were predicted as labels[j]. Diagonal = correct."""
    pos = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[pos[t], pos[p]] += 1
    return cm


def per_class_scores(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Precision, recall, F1 and support for each class from a confusion matrix.

    precision = of everything predicted as X, how much really was X
    recall    = of everything that really was X, how much was found
    F1        = harmonic mean of the two
    """
    tp = np.diag(cm).astype(float)
    pred_pos = cm.sum(axis=0).astype(float)   # column sums
    actual = cm.sum(axis=1).astype(float)     # row sums (support)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_pos > 0, tp / pred_pos, 0.0)
        recall = np.where(actual > 0, tp / actual, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": actual.astype(int)}


def macro_f1(y_true, y_pred, labels) -> float:
    """Average of the per-class F1 scores (every class counts equally)."""
    return float(per_class_scores(confusion_matrix(y_true, y_pred, labels))["f1"].mean())


def evaluate(y_true, y_pred, labels) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels)
    pc = per_class_scores(cm)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": float(pc["f1"].mean()),
        "per_class": {lab: {"precision": float(pc["precision"][i]), "recall": float(pc["recall"][i]),
                            "f1": float(pc["f1"][i]), "support": int(pc["support"][i])}
                      for i, lab in enumerate(labels)},
        "labels": list(labels),
        "confusion_matrix": cm.tolist(),
    }


def format_confusion(cm, labels) -> str:
    """Plain-text confusion matrix: rows = true label, columns = predicted."""
    cm = np.asarray(cm)
    w = max(7, max(len(l) for l in labels) + 1)
    head = "true \\ pred".ljust(w + 2) + "".join(l[:w - 1].rjust(w) for l in labels)
    rows = [lab.ljust(w + 2) + "".join(str(v).rjust(w) for v in cm[i]) for i, lab in enumerate(labels)]
    return "\n".join([head] + rows)
