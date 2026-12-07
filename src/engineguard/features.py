"""Causal features: per-flight summaries of condition-corrected sensor residuals.

Pipeline, per engine (unit):

1. **Healthy reference.** On the engine's first ``n_ref`` cycles, fit a small
   regressor from flight conditions (``W``) to each sensor (``X_s``) at the
   row level. This captures how *this* engine responds to altitude, Mach and
   throttle while healthy.
2. **Residuals.** For every row, residual = measured - expected. What is left
   is mostly wear, not flight profile.
3. **Per-cycle summary.** Mean and std of each residual, plus the mean of
   each flight condition, over each flight cycle.
4. **Look-back.** Rolling mean and least-squares slope over the last
   ``window`` cycles.

Every feature at cycle t uses data from cycles <= t only. Cycles inside the
reference period (<= n_ref) are dropped, because their residuals come from a
model fitted on them; a deployed system would start predicting after n_ref
flights too.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

META_COLS = ["unit", "cycle", "Fc", "RUL"]


def _reference_model():
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree=2), Ridge(alpha=1.0))


def residualize(df: pd.DataFrame, w_cols: list[str], s_cols: list[str], n_ref: int) -> pd.DataFrame:
    """Return a copy of ``df`` with sensor columns replaced by per-engine residuals."""
    out = []
    for _, g in df.groupby("unit", sort=False):
        ref = g[g["cycle"] <= n_ref]
        if ref.empty:
            raise ValueError(f"unit {g['unit'].iat[0]} has no rows in its first {n_ref} cycles")
        model = _reference_model().fit(ref[w_cols].to_numpy(), ref[s_cols].to_numpy())
        r = g.copy()
        r[s_cols] = g[s_cols].to_numpy() - model.predict(g[w_cols].to_numpy())
        out.append(r)
    return pd.concat(out).sort_index()


def cycle_summary(df: pd.DataFrame, w_cols: list[str], s_cols: list[str]) -> pd.DataFrame:
    """One row per (unit, cycle): residual mean/std and flight-condition means."""
    g = df.groupby(["unit", "cycle"], sort=True)
    s_mean = g[s_cols].mean().add_suffix("_mean")
    s_std = g[s_cols].std(ddof=0).add_suffix("_std")
    w_mean = g[w_cols].mean().add_suffix("_mean")
    meta = g[["Fc", "RUL"]].first()
    return pd.concat([meta, s_mean, s_std, w_mean], axis=1).reset_index()


def _rolling_slope(y: pd.Series, window: int) -> pd.Series:
    """Least-squares slope of y against step index over a trailing window."""
    t = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    r = dict(window=window, min_periods=2)
    cov = (y * t).rolling(**r).mean() - y.rolling(**r).mean() * t.rolling(**r).mean()
    var = (t * t).rolling(**r).mean() - t.rolling(**r).mean() ** 2
    return (cov / var).fillna(0.0)


def add_lookback(cyc: pd.DataFrame, cols: list[str], window: int) -> pd.DataFrame:
    """Append trailing rolling mean and slope (per unit) for ``cols``."""
    parts = []
    for _, g in cyc.groupby("unit", sort=False):
        g = g.sort_values("cycle").copy()
        roll = g[cols].rolling(window, min_periods=1).mean().add_suffix(f"_rm{window}")
        slope = pd.DataFrame(
            {f"{c}_sl{window}": _rolling_slope(g[c], window) for c in cols}, index=g.index
        )
        parts.append(pd.concat([g, roll, slope], axis=1))
    return pd.concat(parts).reset_index(drop=True)


def build_features(
    df: pd.DataFrame,
    w_cols: list[str],
    s_cols: list[str],
    n_ref: int = 10,
    window: int = 5,
) -> pd.DataFrame:
    """Raw rows -> one causal feature row per (unit, cycle) after the reference period."""
    res = residualize(df, w_cols, s_cols, n_ref)
    cyc = cycle_summary(res, w_cols, s_cols)
    trend_cols = [f"{c}_mean" for c in s_cols]
    feats = add_lookback(cyc, trend_cols, window)
    feats = feats[feats["cycle"] > n_ref].reset_index(drop=True)
    return feats


def feature_columns(feats: pd.DataFrame) -> list[str]:
    """Model inputs: everything except identifiers and the target."""
    return [c for c in feats.columns if c not in META_COLS]
