"""The conformal step: MAPIE over precomputed predictions must match the textbook quantile."""

import numpy as np
import pytest

pytest.importorskip("mapie")

from engineguard.conformal import Precomputed, mondrian, split_conformal  # noqa: E402


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.uniform(0, 100, n)
    pred = y + rng.normal(0, 5, n)
    return pred, y


def test_precomputed_looks_up_by_row_id():
    est = Precomputed(np.array([10.0, 20.0, 30.0])).fit()
    assert list(est.predict(np.array([[2], [0]]))) == [30.0, 10.0]


def test_split_conformal_matches_the_calibration_quantile():
    pred, y = _data()
    calib, test = np.arange(200), np.arange(200, 400)
    lo, hi = split_conformal(pred, calib, y[calib], test)
    n = len(calib)
    errors = np.sort(np.abs(y[calib] - pred[calib]))
    q = errors[int(np.ceil((n + 1) * 0.9)) - 1]  # the ceil((n+1) * 0.9)-th smallest error
    assert np.allclose(hi - pred[test], q)
    assert np.allclose(pred[test] - lo, q)


def test_split_conformal_covers_about_90_percent():
    pred, y = _data(n=4000, seed=1)
    calib, test = np.arange(2000), np.arange(2000, 4000)
    lo, hi = split_conformal(pred, calib, y[calib], test)
    cover = np.mean((y[test] >= lo) & (y[test] <= hi))
    assert 0.87 < cover < 0.93


def test_mondrian_widens_the_noisy_group_only():
    rng = np.random.default_rng(2)
    n = 3000
    fc = rng.integers(1, 3, n)
    y = rng.uniform(0, 100, n)
    pred = y + rng.normal(0, np.where(fc == 1, 2.0, 12.0))
    calib, test = np.arange(1500), np.arange(1500, n)
    lo, hi = mondrian(pred, fc, calib, y[calib], test)
    width = hi - lo
    assert width[fc[test] == 2].mean() > 3 * width[fc[test] == 1].mean()
    cover = (y[test] >= lo) & (y[test] <= hi)
    for k in (1, 2):
        assert 0.85 < cover[fc[test] == k].mean() < 0.95
