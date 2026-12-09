import numpy as np
import pandas as pd
import pytest

from engineguard.retrain import conformal_half_width, cross_coverage, run_gates


def _scored(chall_noise, champ_noise=5.0, n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.uniform(0, 80, n)
    return pd.DataFrame({
        "unit": np.repeat([1, 2], n // 2), "cycle": np.tile(np.arange(n // 2), 2), "RUL": y,
        "champion": y + rng.normal(0, champ_noise, n),
        "challenger": y + rng.normal(0, chall_noise, n)})


def _by_name(gates):
    return {g.name: g for g in gates}


def test_half_width_is_the_ceil_n_plus_1_times_level_th_smallest_error():
    errors = np.arange(1, 101, dtype=float)            # 1..100
    assert conformal_half_width(-errors) == 91.0       # ceil(101 * 0.9) = 91st smallest


def test_cross_coverage_is_near_target_for_exchangeable_engines():
    rng = np.random.default_rng(1)
    unit = np.repeat([1, 2, 3], 2000)
    y = rng.uniform(0, 100, 6000)
    pred = y + rng.normal(0, 5, 6000)
    assert 0.88 < cross_coverage(y, pred, unit) < 0.92


def test_equal_models_pass_every_gate():
    s = _scored(chall_noise=5.0)
    g = _by_name(run_gates(s.assign(challenger=s["champion"]), True, True, "ok", n_boot=300))
    assert all(x.passed for x in g.values())


def test_a_clearly_worse_challenger_fails_accuracy_and_safety():
    g = _by_name(run_gates(_scored(chall_noise=15.0), True, True, "ok", n_boot=300))
    assert not g["Accuracy"].passed and not g["Safety"].passed


def test_a_clearly_better_challenger_passes():
    g = _by_name(run_gates(_scored(chall_noise=2.0), True, True, "ok", n_boot=300))
    assert g["Accuracy"].passed and g["Safety"].passed and g["Calibration"].passed


def test_a_challenger_that_is_biased_across_engines_fails_calibration():
    s = _scored(chall_noise=2.0)
    s.loc[s["unit"] == 2, "challenger"] += 25.0        # engine 2 is far off: bands don't transfer
    g = _by_name(run_gates(s, True, True, "ok", n_boot=300))
    assert not g["Calibration"].passed


@pytest.mark.parametrize("same,smoke", [(False, True), (True, False)])
def test_contract_needs_the_same_schema_and_a_passing_smoke_test(same, smoke):
    g = _by_name(run_gates(_scored(5.0), same, smoke, "note", n_boot=300))
    assert not g["Contract"].passed


def test_safety_tolerates_seed_noise_but_not_a_real_regression():
    s = _scored(chall_noise=5.0)
    near = s.assign(challenger=s["champion"] + np.random.default_rng(5).normal(0, 0.3, len(s)))
    assert _by_name(run_gates(near, True, True, "ok", n_boot=300))["Safety"].passed
    assert not _by_name(run_gates(_scored(chall_noise=8.0), True, True, "ok", n_boot=300))[
        "Safety"].passed
