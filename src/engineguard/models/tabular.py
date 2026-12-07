"""Per-cycle (tabular) models on the condition-corrected features from Step 1."""

from __future__ import annotations

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from engineguard.models.gbm import make_gbm


def make_tabular(kind: str, seed: int, **hp):
    """Return (estimator, uses_cycle_only).

    ``cycle_only`` sees nothing but the flight count: the no-sensor baseline every
    other model has to beat.
    """
    if kind == "cycle_only":
        return LinearRegression(), True
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=hp.get("alpha", 1.0))), False
    if kind == "lightgbm":
        return make_gbm(hp.get("params", {}), seed), False
    raise KeyError(f"unknown tabular model {kind!r}")
