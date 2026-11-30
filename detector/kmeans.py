"""K-means clustering, written from scratch in NumPy.

    km = KMeans(k=3, seed=0).fit(X)
    labels = km.predict(X)
"""
from __future__ import annotations

import numpy as np


def _sq_dist(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Squared distance from each row of X to each centre (n x k)."""
    d = (X ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2.0 * X @ C.T
    return np.maximum(d, 0.0)


class KMeans:
    def __init__(self, k: int, n_init: int = 3, max_iter: int = 50, tol: float = 1e-6,
                 seed: int | None = 0):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k, self.n_init, self.max_iter, self.tol = k, n_init, max_iter, tol
        self.rng = np.random.default_rng(seed)

    def _init_centres(self, X: np.ndarray) -> np.ndarray:
        # k-means++: each new centre is picked with probability ~ distance^2
        C = [X[self.rng.integers(len(X))]]
        for _ in range(1, self.k):
            d = _sq_dist(X, np.array(C)).min(1)
            if d.sum() == 0:  # fewer distinct points than k
                C.append(X[self.rng.integers(len(X))])
            else:
                C.append(X[self.rng.choice(len(X), p=d / d.sum())])
        return np.array(C, dtype=np.float64)

    def _run_once(self, X: np.ndarray):
        C = self._init_centres(X)
        for _ in range(self.max_iter):
            labels = _sq_dist(X, C).argmin(1)
            new = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j]
                            for j in range(self.k)])
            shift = np.abs(new - C).max()
            C = new
            if shift < self.tol:
                break
        d = _sq_dist(X, C)
        labels = d.argmin(1)
        return C, labels, float(d[np.arange(len(X)), labels].sum())

    def fit(self, X: np.ndarray) -> "KMeans":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        if len(X) < self.k:
            raise ValueError(f"need at least k={self.k} points, got {len(X)}")
        # keep the restart with the lowest inertia (sum of squared distances)
        best = min((self._run_once(X) for _ in range(self.n_init)), key=lambda r: r[2])
        self.centres_, self.labels_, self.inertia_ = best
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        return _sq_dist(X, self.centres_).argmin(1)
