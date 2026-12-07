"""Metrics: RMSE, the NASA (PHM08) asymmetric score, and engine-level bootstrap CIs."""

from __future__ import annotations

import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def nasa_score(y_true, y_pred) -> float:
    """Sum of exp(-d/13)-1 for early (d<0) and exp(d/10)-1 for late (d>=0) predictions.

    d = predicted - true. Late predictions cost more: they mean failure before
    maintenance.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0), np.exp(d / 10.0)) - 1.0))


def bootstrap_ci(y_true, y_pred, units, metric=rmse, n: int = 2000, seed: int = 0):
    """95% CI of ``metric`` by resampling whole engines with replacement."""
    y_true, y_pred, units = map(np.asarray, (y_true, y_pred, units))
    rng = np.random.default_rng(seed)
    uniq = np.unique(units)
    rows = {u: np.flatnonzero(units == u) for u in uniq}
    stats = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([rows[u] for u in pick])
        stats.append(metric(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(y_true, y_pred) -> dict[str, float]:
    return {"rmse": rmse(y_true, y_pred), "nasa_score": nasa_score(y_true, y_pred)}


def paired_bootstrap_diff(y_true, pred_a, pred_b, units, metric=rmse, n: int = 2000,
                          seed: int = 0):
    """95% CI of metric(a) - metric(b) on the same rows, resampling whole engines.

    An interval that excludes 0 means the gap between two models survives the
    engine-to-engine variation; one that straddles 0 means it does not.
    """
    y_true, pred_a, pred_b, units = map(np.asarray, (y_true, pred_a, pred_b, units))
    rng = np.random.default_rng(seed)
    uniq = np.unique(units)
    rows = {u: np.flatnonzero(units == u) for u in uniq}
    diffs = []
    for _ in range(n):
        idx = np.concatenate([rows[u] for u in rng.choice(uniq, size=len(uniq), replace=True)])
        diffs.append(metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)
