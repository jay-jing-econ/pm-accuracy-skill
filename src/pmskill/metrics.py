"""Forecast-quality metrics and the event-clustered bootstrap.

All uncertainty in this project is clustered by event: markets inside one
event share news, and resampling them one at a time would understate every
interval. `ClusterBoot` resamples whole events.
"""
from __future__ import annotations

import numpy as np

from . import config as C


def clip(p: np.ndarray, eps: float = C.PRICE_CLIP) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1 - eps)


def logit(p: np.ndarray) -> np.ndarray:
    p = clip(p)
    return np.log(p / (1 - p))


def expit(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def brier_i(p, y) -> np.ndarray:
    return (np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2


def logloss_i(p, y) -> np.ndarray:
    p = clip(p)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ece(p, y, n_bins: int = 10, w=None) -> float:
    """Expected calibration error on equal-width bins."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.ones_like(p) if w is None else np.asarray(w, dtype=float)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    sw = np.bincount(b, weights=w, minlength=n_bins)
    sp = np.bincount(b, weights=w * p, minlength=n_bins)
    sy = np.bincount(b, weights=w * y, minlength=n_bins)
    ok = sw > 0
    return float(np.sum(np.abs(sp[ok] - sy[ok])) / sw.sum())


def calib_fit(p, y, w=None, iters: int = 30) -> tuple[float, float]:
    """Logistic recalibration y ~ a + b * logit(p). Returns (intercept, slope).

    Perfect calibration is (0, 1). Slope > 1 means prices are not extreme
    enough (favourites underpriced, longshots overpriced).
    """
    x = logit(p)
    y = np.asarray(y, dtype=float)
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=float)
    a, b = 0.0, 1.0
    for _ in range(iters):
        mu = expit(a + b * x)
        g0 = np.sum(w * (y - mu))
        g1 = np.sum(w * (y - mu) * x)
        s = w * mu * (1 - mu)
        h00, h01, h11 = s.sum(), (s * x).sum(), (s * x * x).sum()
        det = h00 * h11 - h01 * h01
        if not np.isfinite(det) or abs(det) < 1e-12:
            return float("nan"), float("nan")
        da = (h11 * g0 - h01 * g1) / det
        db = (h00 * g1 - h01 * g0) / det
        a, b = a + da, b + db
        if abs(da) + abs(db) < 1e-10:
            break
    return float(a), float(b)


class ClusterBoot:
    """Event-clustered bootstrap with fixed resampling weights.

    Each replicate draws events with replacement; a row's weight is the number
    of times its event was drawn. The same weights are reused for every
    statistic so differences between models are paired.
    """

    def __init__(self, clusters, n_boot: int = C.N_BOOT, seed: int = C.SEED):
        codes, self.cluster_idx = np.unique(np.asarray(clusters), return_inverse=True)
        self.n_clusters = len(codes)
        rng = np.random.default_rng(seed)
        self.n_boot = n_boot
        # multinomial counts per cluster, one row per replicate
        self.counts = rng.multinomial(
            self.n_clusters, np.full(self.n_clusters, 1 / self.n_clusters), size=n_boot
        ).astype(np.float32)

    def weights(self, b: int) -> np.ndarray:
        return self.counts[b][self.cluster_idx]

    def mean_ci(self, v, mask=None) -> dict:
        """Mean of a per-row quantity with a 95% percentile interval."""
        v = np.asarray(v, dtype=float)
        idx = self.cluster_idx
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            v, idx = v[mask], idx[mask]
        if len(v) == 0:
            return {"est": None, "lo": None, "hi": None, "n": 0, "n_events": 0}
        s = np.bincount(idx, weights=v, minlength=self.n_clusters)
        n = np.bincount(idx, minlength=self.n_clusters).astype(float)
        num = self.counts @ s
        den = self.counts @ n
        reps = num[den > 0] / den[den > 0]
        lo, hi = np.percentile(reps, [2.5, 97.5])
        return {
            "est": float(v.mean()),
            "lo": float(lo),
            "hi": float(hi),
            "n": int(len(v)),
            "n_events": int((n > 0).sum()),
        }

    def stat_ci(self, fn, n_boot: int | None = None) -> dict:
        """Interval for an arbitrary weighted statistic fn(weights) -> float."""
        est = fn(np.ones(len(self.cluster_idx)))
        nb = n_boot or self.n_boot
        reps = np.array([fn(self.weights(b)) for b in range(nb)], dtype=float)
        reps = reps[np.isfinite(reps)]
        lo, hi = np.percentile(reps, [2.5, 97.5]) if len(reps) else (np.nan, np.nan)
        return {"est": float(est), "lo": float(lo), "hi": float(hi)}
