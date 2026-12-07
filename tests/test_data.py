import pytest

from engineguard.data import column_groups, load_split
from engineguard.validate import validate


def test_load_split_shapes_and_columns(h5_path):
    groups = column_groups(h5_path)
    df = load_split(h5_path, "dev", every=1)
    for col in groups["W"] + groups["X_s"] + ["unit", "cycle", "Fc", "hs", "RUL"]:
        assert col in df.columns
    assert set(df["unit"]) == {2, 5, 10}
    assert df.isna().sum().sum() == 0


def test_downsampling_is_per_unit(h5_path):
    full = load_split(h5_path, "dev", every=1)
    sub = load_split(h5_path, "dev", every=10)
    for u, g in full.groupby("unit"):
        assert (sub["unit"] == u).sum() == -(-len(g) // 10)


def test_validation_passes_and_catches_bad_units(h5_path):
    groups = column_groups(h5_path)
    df = load_split(h5_path, "dev")
    validate(df, groups["W"] + groups["X_s"], {2, 5, 10})
    with pytest.raises(ValueError):
        validate(df, groups["W"] + groups["X_s"], {2, 5})


def test_rejects_unknown_split(h5_path):
    with pytest.raises(ValueError):
        load_split(h5_path, "train")
