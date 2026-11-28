"""K-nearest-neighbours classifier, written from scratch in NumPy.

    knn = KNNClassifier(k=5).fit(X_train, y_train)
    y_pred = knn.predict(X_test)

How it predicts one object:
  1. scale every feature to mean 0 / std 1 (using the TRAINING data's
     mean and std), so a feature measured in pixels (area ~2000) doesn't
     drown out one measured 0-1 (saturation);
  2. measure the Euclidean distance to every training example;
  3. take the k closest;
  4. majority vote of their labels (ties -> the alphabetically first label,
     the same rule scikit-learn uses).
"""
from __future__ import annotations

import numpy as np


class StandardScaler:
    """Rescale each feature to mean 0, standard deviation 1."""

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0  # constant feature: leave as is
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class KNNClassifier:
    def __init__(self, k: int = 5, weights: str = "uniform", scale: bool = True,
                 batch_size: int = 1024):
        """
        k:        number of neighbours that vote
        weights:  "uniform" (each neighbour 1 vote) or "distance" (vote = 1/distance)
        scale:    standardise features first (recommended)
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.k = k
        self.weights = weights
        self.scale = scale
        self.batch_size = batch_size

    # ------------------------------------------------------------ training

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        """KNN has no real training: it just remembers the (scaled) data."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if len(X) != len(y):
            raise ValueError("X and y have different lengths")
        if self.k > len(X):
            raise ValueError(f"k={self.k} is larger than the training set ({len(X)})")
        self.scaler_ = StandardScaler().fit(X) if self.scale else None
        self.X_ = self._prep(X)
        self.classes_, self.y_idx_ = np.unique(y, return_inverse=True)  # sorted labels
        self._X_sq = (self.X_ ** 2).sum(axis=1)
        return self

    def _prep(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return self.scaler_.transform(X) if self.scaler_ is not None else X

    # ------------------------------------------------------------ neighbours

    def _distances(self, Q: np.ndarray) -> np.ndarray:
        """Euclidean distance from each query row to each training row.

        Uses |q - x|^2 = |q|^2 + |x|^2 - 2 q.x so the whole batch is one
        matrix multiply instead of a Python loop.
        """
        d2 = (Q ** 2).sum(axis=1)[:, None] + self._X_sq[None, :] - 2.0 * Q @ self.X_.T
        np.maximum(d2, 0.0, out=d2)  # tiny negatives from rounding
        return np.sqrt(d2)

    def kneighbors(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distances, indices) of the k nearest training rows, nearest first."""
        Q = self._prep(X)
        all_d, all_i = [], []
        for s in range(0, len(Q), self.batch_size):
            d = self._distances(Q[s:s + self.batch_size])
            # argpartition finds the k smallest without fully sorting each row
            idx = np.argpartition(d, self.k - 1, axis=1)[:, :self.k]
            dk = np.take_along_axis(d, idx, axis=1)
            order = np.argsort(dk, axis=1, kind="stable")
            all_i.append(np.take_along_axis(idx, order, axis=1))
            all_d.append(np.take_along_axis(dk, order, axis=1))
        return np.vstack(all_d), np.vstack(all_i)

    # ------------------------------------------------------------ prediction

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Share of the (weighted) vote each class gets; columns follow classes_."""
        dist, idx = self.kneighbors(X)
        labels = self.y_idx_[idx]                       # (n, k) class index per neighbour
        if self.weights == "uniform":
            w = np.ones_like(dist)
        else:
            with np.errstate(divide="ignore"):
                w = 1.0 / dist
            exact = np.isinf(w)                         # a neighbour at distance 0
            rows = exact.any(axis=1)
            w[rows] = exact[rows].astype(float)         # then only exact matches vote
        votes = np.zeros((len(labels), len(self.classes_)))
        np.add.at(votes, (np.arange(len(labels))[:, None], labels), w)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        # argmax returns the first (alphabetically smallest) class on a tie
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))
