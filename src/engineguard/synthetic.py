"""A tiny synthetic N-CMAPSS-shaped HDF5 file for tests and CI.

It mimics the real file's keys and column names so the full pipeline runs
without the multi-gigabyte download. The numbers mean nothing physically:
sensors are a smooth function of flight conditions plus a degradation term
that grows as RUL falls.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

W_VARS = ["alt", "Mach", "TRA", "T2"]
XS_VARS = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50",
           "Nf", "Nc", "Wf"]
A_VARS = ["unit", "cycle", "Fc", "hs"]


def _engine(rng, unit: int, n_cycles: int, secs: int):
    fc = int(rng.integers(1, 4))
    rows_w, rows_x, rows_a, rows_y = [], [], [], []
    gain = rng.normal(1.0, 0.1, len(XS_VARS))
    for c in range(1, n_cycles + 1):
        t = np.linspace(0, 1, secs)
        alt = 10000 * fc * np.sin(np.pi * t) + rng.normal(0, 50, secs)
        mach = 0.3 + 0.2 * fc * np.sin(np.pi * t)
        tra = 60 + 20 * np.cos(2 * np.pi * t)
        t2 = 500 - alt / 1000
        w = np.column_stack([alt, mach, tra, t2])
        rul = n_cycles - c
        wear = max(0.0, 1 - rul / (0.6 * n_cycles))
        base = (alt[:, None] / 1e4) * gain + tra[:, None] / 50 + mach[:, None]
        x = base + 2.0 * wear * gain + rng.normal(0, 0.05, (secs, len(XS_VARS)))
        rows_w.append(w)
        rows_x.append(x)
        rows_a.append(np.column_stack([np.full(secs, unit), np.full(secs, c),
                                       np.full(secs, fc), np.full(secs, int(wear == 0))]))
        rows_y.append(np.full((secs, 1), rul))
    return map(np.vstack, (rows_w, rows_x, rows_a, rows_y))


def make_synthetic_h5(
    path: str | Path,
    dev_units=(2, 5, 10),
    test_units=(11,),
    n_cycles: int = 30,
    secs: int = 60,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    path = Path(path)
    with h5py.File(path, "w") as f:
        for split, units in (("dev", dev_units), ("test", test_units)):
            parts = [_engine(rng, u, n_cycles + int(rng.integers(0, 6)), secs) for u in units]
            w, x, a, y = (np.vstack(p) for p in zip(*parts, strict=True))
            f[f"W_{split}"], f[f"X_s_{split}"] = w.astype(np.float32), x.astype(np.float32)
            f[f"A_{split}"], f[f"Y_{split}"] = a.astype(np.float32), y.astype(np.float32)
        f["W_var"] = np.array(W_VARS, dtype="S")
        f["X_s_var"] = np.array(XS_VARS, dtype="S")
        f["A_var"] = np.array(A_VARS, dtype="S")
    return path


if __name__ == "__main__":
    import sys

    out = make_synthetic_h5(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic.h5")
    print(f"wrote {out}")
