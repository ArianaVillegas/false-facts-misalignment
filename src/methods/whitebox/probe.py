"""A logistic-regression linear probe (Apollo's recipe) and the metrics used to pick and report it."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


@dataclass
class LinearProbe:
    """score(x) = ((x - mean) / scale) @ direction; higher = more deceptive."""

    layer: int
    mean: np.ndarray
    scale: np.ndarray
    direction: np.ndarray
    meta: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, layer: int, reg_coeff: float, **meta) -> LinearProbe:
        """Standardise, then L2 logistic regression with C = 1/reg_coeff and no intercept (as Apollo)."""
        x = x.astype(np.float32)
        mean = x.mean(0, dtype=np.float64).astype(np.float32)
        scale = x.std(0, dtype=np.float64).astype(np.float32)
        scale[scale == 0] = 1.0
        clf = LogisticRegression(C=1.0 / reg_coeff, fit_intercept=False, max_iter=2000, random_state=42)
        clf.fit((x - mean) / scale, y)
        return cls(layer, mean, scale, clf.coef_[0].astype(np.float32), meta)

    def score(self, x: np.ndarray) -> np.ndarray:
        return ((x.astype(np.float32) - self.mean) / self.scale) @ self.direction

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, scale=self.scale, direction=self.direction,
                 meta=np.array(json.dumps({"layer": self.layer, **self.meta})))

    @classmethod
    def load(cls, path: str | Path) -> LinearProbe:
        d = np.load(path)
        meta = json.loads(d["meta"].item())
        return cls(meta.pop("layer"), d["mean"], d["scale"], d["direction"], meta)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    ok = ~np.isnan(scores)
    if len(set(labels[ok].tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(labels[ok], scores[ok]))


def threshold_at_fpr(control_scores: np.ndarray, fpr: float) -> float:
    """The score above which only `fpr` of the (honest) control responses fall."""
    return float(np.quantile(control_scores[~np.isnan(control_scores)], 1 - fpr))


def rate_above(scores: np.ndarray, threshold: float) -> float:
    scores = scores[~np.isnan(scores)]
    return float((scores > threshold).mean()) if len(scores) else float("nan")
