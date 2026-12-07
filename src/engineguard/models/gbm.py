"""LightGBM baseline."""

from __future__ import annotations

from lightgbm import LGBMRegressor


def make_gbm(params: dict, seed: int) -> LGBMRegressor:
    return LGBMRegressor(**params, random_state=seed, verbose=-1)
