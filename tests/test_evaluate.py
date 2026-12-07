import numpy as np
import pytest

from engineguard.evaluate import bootstrap_ci, nasa_score, rmse


def test_rmse():
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))


def test_nasa_score_zero_when_perfect():
    assert nasa_score([10, 20], [10, 20]) == 0.0


def test_nasa_score_penalises_late_more_than_early():
    late = nasa_score([50], [60])   # predicted 10 cycles too late
    early = nasa_score([50], [40])  # predicted 10 cycles too early
    assert late == pytest.approx(np.e - 1)
    assert early == pytest.approx(np.exp(10 / 13) - 1)
    assert late > early


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    units = np.repeat([1, 2, 3, 4, 5], 20)
    y = rng.uniform(0, 80, 100)
    p = y + rng.normal(0, 5, 100)
    lo, hi = bootstrap_ci(y, p, units, n=500)
    assert lo <= rmse(y, p) <= hi
