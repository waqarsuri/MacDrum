"""Zone classifier: learns which pad a chassis tap belongs to.

You "teach" it by tapping each spot a handful of times (training mode in the
app). It stores the feature vectors with their pad labels, then classifies new
taps with normalized k-nearest-neighbours. Persisted to disk so you only train
once per physical setup.
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np

from . import config


class ZoneClassifier:
    def __init__(self, k: int = 3):
        self.k = k
        self._X: Optional[np.ndarray] = None     # (N, FEATURE_LEN)
        self._y: Optional[np.ndarray] = None     # (N,)
        self._mean = np.zeros(config.FEATURE_LEN, dtype=np.float64)
        self._std = np.ones(config.FEATURE_LEN, dtype=np.float64)

    # --- training ---
    def add(self, features: List[float], label: int) -> None:
        f = np.asarray(features, dtype=np.float64).reshape(1, -1)
        lbl = np.asarray([label], dtype=np.int64)
        if self._X is None:
            self._X, self._y = f, lbl
        else:
            self._X = np.vstack([self._X, f])
            self._y = np.concatenate([self._y, lbl])
        self._recompute_norm()

    def clear(self) -> None:
        self._X = None
        self._y = None

    def count(self, label: Optional[int] = None) -> int:
        if self._y is None:
            return 0
        if label is None:
            return int(self._y.size)
        return int(np.count_nonzero(self._y == label))

    @property
    def labels(self) -> List[int]:
        if self._y is None:
            return []
        return sorted(set(int(v) for v in self._y))

    @property
    def trained(self) -> bool:
        return self._X is not None and len(set(self.labels)) >= 1

    def _recompute_norm(self) -> None:
        if self._X is None or self._X.shape[0] < 2:
            return
        self._mean = self._X.mean(axis=0)
        std = self._X.std(axis=0)
        std[std < 1e-6] = 1.0
        self._std = std

    # --- inference ---
    def classify(self, features: List[float]) -> Tuple[Optional[int], float]:
        """Return (label, confidence 0..1). label None if untrained."""
        if self._X is None or self._y is None:
            return None, 0.0
        f = (np.asarray(features, dtype=np.float64) - self._mean) / self._std
        Xn = (self._X - self._mean) / self._std
        d = np.sqrt(((Xn - f) ** 2).sum(axis=1))
        k = min(self.k, len(d))
        idx = np.argpartition(d, k - 1)[:k]
        votes = self._y[idx]
        labels, counts = np.unique(votes, return_counts=True)
        winner = int(labels[int(np.argmax(counts))])
        # Confidence: vote share blended with closeness margin.
        share = counts.max() / k
        nearest = float(d[idx].min())
        closeness = 1.0 / (1.0 + nearest)
        conf = float(0.5 * share + 0.5 * closeness)
        return winner, conf

    # --- persistence ---
    def save(self, path: str = config.ZONES_PATH) -> None:
        if self._X is None:
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, X=self._X, y=self._y, k=self.k)

    def load(self, path: str = config.ZONES_PATH) -> bool:
        if not os.path.exists(path):
            return False
        data = np.load(path, allow_pickle=False)
        self._X = data["X"].astype(np.float64)
        self._y = data["y"].astype(np.int64)
        if "k" in data:
            self.k = int(data["k"])
        self._recompute_norm()
        return True
