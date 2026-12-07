"""Load N-CMAPSS HDF5 files into tidy DataFrames.

The file holds groups ``W`` (flight conditions), ``X_s`` (measured sensors),
``X_v`` (virtual sensors), ``T`` (health parameters), ``Y`` (RUL) and ``A``
(auxiliary: unit, cycle, Fc, hs), each split into ``<group>_dev`` and
``<group>_test`` arrays, with column names in ``<group>_var``.

``T`` and ``X_v`` are never loaded as inputs: ``T`` is simulator ground truth a
real engine cannot report.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

INPUT_GROUPS = ("W", "X_s")
AUX_COLS = ("unit", "cycle", "Fc", "hs")


def _names(f: h5py.File, group: str) -> list[str]:
    raw = np.asarray(f[f"{group}_var"]).ravel()
    return [v.decode() if isinstance(v, bytes) else str(v) for v in raw]


def column_groups(path: str | Path) -> dict[str, list[str]]:
    """Return the column names of each group, read from the ``_var`` keys."""
    with h5py.File(path, "r") as f:
        return {g: _names(f, g) for g in (*INPUT_GROUPS, "A")}


def load_split(path: str | Path, split: str = "dev", every: int = 10) -> pd.DataFrame:
    """Load one split (``dev`` or ``test``) as a DataFrame.

    ``every`` keeps every n-th row *within each unit*, so no gap straddles two
    engines. Columns: flight conditions, sensors, ``unit``, ``cycle``, ``Fc``,
    ``hs`` and the target ``RUL``.
    """
    if split not in {"dev", "test"}:
        raise ValueError(f"split must be 'dev' or 'test', got {split!r}")
    parts = []
    with h5py.File(path, "r") as f:
        for g in (*INPUT_GROUPS, "A"):
            arr = np.asarray(f[f"{g}_{split}"], dtype=np.float32)
            parts.append(pd.DataFrame(arr, columns=_names(f, g)))
        y = np.asarray(f[f"Y_{split}"], dtype=np.float32).ravel()
    df = pd.concat(parts, axis=1)
    df["RUL"] = y
    missing = set(AUX_COLS) - set(df.columns)
    if missing:
        raise KeyError(f"auxiliary columns missing from A_var: {sorted(missing)}")
    df[list(AUX_COLS)] = df[list(AUX_COLS)].astype(int)
    if every > 1:
        keep = df.groupby("unit").cumcount() % every == 0
        df = df[keep]
    return df.reset_index(drop=True)


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, logged with every run so results trace to the data."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()
