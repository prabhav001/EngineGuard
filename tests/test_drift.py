import numpy as np
import pytest

from engineguard.drift import DriftMonitor, psi


def test_psi_is_near_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 2000)) < 0.05
    assert psi(ref, rng.normal(2, 1, 2000)) > 1.0


def test_monitor_stays_quiet_until_enough_flights_then_flags_a_shift():
    rng = np.random.default_rng(1)
    ref = {"alt": rng.normal(10, 1, 500).tolist(), "mach": rng.normal(0.5, 0.05, 500).tolist()}
    mon = DriftMonitor(ref, threshold=1.5, min_flights=15)
    normal_mach = rng.normal(0.5, 0.05, 15)
    for i in range(14):
        s = mon.update(1, {"alt": 20.0, "mach": float(normal_mach[i])})
    assert s["flag"] is False and s["max_psi"] is None and s["flights_seen"] == 14
    s = mon.update(1, {"alt": 20.0, "mach": float(normal_mach[14])})
    assert s["flag"] is True and s["drifted"] == ["alt"]


def test_monitor_tracks_engines_separately():
    rng = np.random.default_rng(2)
    ref = {"alt": rng.normal(10, 1, 500).tolist()}
    mon = DriftMonitor(ref, threshold=1.5, min_flights=15)
    for v in rng.normal(10, 1, 30):
        ok = mon.update(1, {"alt": float(v)})
    for _ in range(30):
        bad = mon.update(2, {"alt": 30.0})
    assert ok["flag"] is False and bad["flag"] is True


@pytest.mark.parametrize("window", [5, 30])
def test_only_the_recent_window_counts(window):
    rng = np.random.default_rng(3)
    ref = {"alt": rng.normal(10, 1, 500).tolist()}
    mon = DriftMonitor(ref, threshold=1.5, min_flights=5, window=window)
    for _ in range(40):
        mon.update(1, {"alt": 30.0})                      # drifted for a long time
    for v in rng.normal(10, 1, window):
        s = mon.update(1, {"alt": float(v)})              # then back to normal
    assert s["flag"] is False
