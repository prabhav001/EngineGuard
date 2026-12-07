"""Schema checks shared by training and (later) the serving API."""

from __future__ import annotations

import pandas as pd

try:  # pandera >= 0.24 moved the pandas API here
    import pandera.pandas as pa
except ImportError:  # pragma: no cover - older pandera
    import pandera as pa


def raw_schema(numeric_cols: list[str]) -> pa.DataFrameSchema:
    """Schema for a loaded split: no NaNs, non-negative RUL, positive ids."""
    cols = {c: pa.Column(float, nullable=False, coerce=True) for c in numeric_cols}
    cols.update(
        unit=pa.Column(int, pa.Check.gt(0)),
        cycle=pa.Column(int, pa.Check.gt(0)),
        Fc=pa.Column(int, pa.Check.isin([1, 2, 3])),
        hs=pa.Column(int, pa.Check.isin([0, 1])),
        RUL=pa.Column(float, pa.Check.ge(0), coerce=True),
    )
    return pa.DataFrameSchema(cols, strict=False)


def check_cycles_monotonic(df: pd.DataFrame) -> None:
    """Cycles must never decrease within a unit (data arrive in time order)."""
    bad = df.groupby("unit")["cycle"].apply(lambda s: bool((s.diff().dropna() < 0).any()))
    if bad.any():
        raise ValueError(f"cycle decreases within units {bad[bad].index.tolist()}")


def check_units(df: pd.DataFrame, expected: set[int]) -> None:
    """The split must hold exactly the expected engines."""
    found = set(df["unit"].unique().tolist())
    if found != expected:
        raise ValueError(f"expected units {sorted(expected)}, found {sorted(found)}")


def validate(df: pd.DataFrame, numeric_cols: list[str], units: set[int] | None = None):
    raw_schema(numeric_cols).validate(df, lazy=True)
    check_cycles_monotonic(df)
    if units is not None:
        check_units(df, units)
    return df
