import numpy as np
import pandas as pd

from engineguard.data import column_groups, load_split
from engineguard.features import build_features, feature_columns


def _setup(h5_path):
    g = column_groups(h5_path)
    return load_split(h5_path, "dev"), g["W"], g["X_s"]


def test_one_row_per_cycle_after_reference(h5_path):
    df, w, s = _setup(h5_path)
    feats = build_features(df, w, s, n_ref=10, window=5)
    assert not feats.duplicated(["unit", "cycle"]).any()
    assert feats["cycle"].min() == 11
    assert np.isfinite(feats[feature_columns(feats)].to_numpy()).all()
    assert "RUL" not in feature_columns(feats) and "hs" not in feature_columns(feats)


def test_features_are_causal(h5_path):
    """Changing an engine's future must not change its features up to cycle t."""
    df, w, s = _setup(h5_path)
    t = 20
    before = build_features(df, w, s, n_ref=10, window=5)

    tampered = df.copy()
    future = (tampered["unit"] == 2) & (tampered["cycle"] > t)
    rng = np.random.default_rng(1)
    tampered.loc[future, s] = rng.normal(0, 100, (future.sum(), len(s))).astype(np.float32)
    after = build_features(tampered, w, s, n_ref=10, window=5)

    sel = lambda f: f[(f["unit"] == 2) & (f["cycle"] <= t)].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(sel(before), sel(after))
    assert not sel(before).empty
