"""Conformal 90% intervals around the RUL models, and how well they cover the test engines.

    python -m engineguard.conformal --config configs/benchmark.yaml --model cnn

Protocol (one run per calibration pair, all 15 pairs of the 6 development engines):

- **Fit**: the other 4 development engines train the point model.
- **Calibrate**: the pair of engines the model never saw. Whole engines, never rows.
- **Test**: engines 11, 14, 15, untouched until the coverage is measured.

Methods, all aiming at 90% coverage:

- ``cnn_split``: split conformal around the CNN (fixed-width band: the 90th percentile of
  the calibration errors).
- ``lgbm_split``: the same around LightGBM, to compare model families.
- ``lgbm_cqr``: conformalized quantile regression with LightGBM (a band whose width follows the
  input).
- ``cnn_mondrian_rul``: split conformal on the CNN with a separate calibration inside each band
  of *predicted* RUL (under 20, 20 to 40, 40 and over). Early-life errors are larger than
  near-failure ones, so one fixed width over-covers late and under-covers early. Predicted
  RUL is known at serving time, unlike the true RUL.

A per-flight-class (Fc) Mondrian split was tried first and cannot work on this data: all six
development engines are flight class 3, while the test engines are 3, 1 and 2, so classes 1 and
2 have no calibration flights.

The trained CNN is not refit by MAPIE: ``Precomputed`` hands MAPIE the per-flight predictions
the network already made, looked up by row, so MAPIE only does the conformal step.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, RegressorMixin

from engineguard.benchmark import Split, load, run_deep, run_tabular
from engineguard.features import feature_columns
from engineguard.train import DEV_UNITS, TEST_UNITS, set_seed

CONFIDENCE = 0.9
MIN_CLASS_CALIB = 20  # fewer calibration flights than this in a group: fall back to pooled
PRED_BINS = [20, 40]  # edges of the predicted-RUL groups used by the Mondrian fix
RUL_BINS = [0, 20, 40, np.inf]
RUL_LABELS = ["0-20", "20-40", "40+"]


class Precomputed(RegressorMixin, BaseEstimator):
    """A fitted regressor whose predictions were made elsewhere, looked up by row id."""

    def __init__(self, preds=None):
        self.preds = preds

    def fit(self, X=None, y=None):
        self.fitted_ = True
        return self

    def predict(self, X):
        return np.asarray(self.preds)[np.asarray(X)[:, 0].astype(int)]


def split_conformal(preds: np.ndarray, calib: np.ndarray, y_calib: np.ndarray,
                    test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MAPIE split conformal over precomputed predictions. Returns (lower, upper) for ``test``."""
    from mapie.regression import SplitConformalRegressor

    m = SplitConformalRegressor(Precomputed(preds).fit(), confidence_level=CONFIDENCE,
                                prefit=True)
    m.conformalize(calib.reshape(-1, 1), y_calib)
    _, iv = m.predict_interval(test.reshape(-1, 1))
    return iv[:, 0, 0], iv[:, 1, 0]


def mondrian(preds: np.ndarray, groups: np.ndarray, calib: np.ndarray, y_calib: np.ndarray,
             test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split conformal calibrated separately inside each group (one label per row).

    A group with fewer than ``MIN_CLASS_CALIB`` calibration rows uses the pooled interval.
    """
    lo, hi = split_conformal(preds, calib, y_calib, test)  # pooled, also the fallback
    for k in np.unique(groups[test]):
        t, c = test[groups[test] == k], calib[groups[calib] == k]
        if len(c) < MIN_CLASS_CALIB:
            continue
        lo_k, hi_k = split_conformal(preds, c, y_calib[groups[calib] == k], t)
        lo[groups[test] == k], hi[groups[test] == k] = lo_k, hi_k
    return lo, hi


def cqr(split: Split, spec: dict, seed: int, n_ref: int, pair, test_units):
    """Conformalized quantile regression with LightGBM. Returns rows with lo, hi, pred."""
    from lightgbm import LGBMRegressor
    from mapie.regression import ConformalizedQuantileRegressor

    tr, ev = split.features()
    cols = feature_columns(tr)
    p = dict(spec.get("params", {}))
    est = LGBMRegressor(objective="quantile", alpha=0.5, random_state=seed, verbose=-1, **p)
    m = ConformalizedQuantileRegressor(est, confidence_level=CONFIDENCE)
    m.fit(tr[cols], tr["RUL"])
    cal = ev[ev["unit"].isin(pair)]
    m.conformalize(cal[cols], cal["RUL"])
    te = ev[ev["unit"].isin(test_units)]
    point, iv = m.predict_interval(te[cols])
    return te[["unit", "cycle", "RUL"]].assign(pred=point, lo=iv[:, 0, 0], hi=iv[:, 1, 0])


def run_pair(pair, dev, test, w_cols, s_cols, cfg, seq_cfg, name, spec, lgbm_spec, seed, device):
    n_ref = cfg["features"]["n_ref"]
    train = dev[~dev["unit"].isin(pair)].reset_index(drop=True)
    ev = pd.concat([dev[dev["unit"].isin(pair)], test]).reset_index(drop=True)
    split = Split(f"pair{pair}", train, ev, w_cols, s_cols, cfg)
    fc = ev.groupby(["unit", "cycle"])["Fc"].first()
    rows = []

    def finish(method, tbl, lo, hi, idx):
        t = tbl.iloc[idx]
        rows.append(t[["unit", "cycle", "RUL", "pred"]].assign(
            method=method, pair=str(pair), lo=np.maximum(lo, 0.0), hi=hi,
            Fc=fc.reindex(pd.MultiIndex.from_frame(t[["unit", "cycle"]])).to_numpy()))

    def calib_test(tbl):
        is_pair = tbl["unit"].isin(pair).to_numpy()
        return np.flatnonzero(is_pair), np.flatnonzero(~is_pair)

    for method, (fam, sp) in {name: ("deep", spec), "lgbm": ("tabular", lgbm_spec)}.items():
        if fam == "deep":
            cycles, _, _ = run_deep(sp, seed, split, seq_cfg, device, log=None)
        else:
            cycles, _, _ = run_tabular(sp, seed, split, cfg["target"]["clip"])
        tbl = cycles[cycles["cycle"] > n_ref].reset_index(drop=True)
        calib, tst = calib_test(tbl)
        preds, y = tbl["pred"].to_numpy(), tbl["RUL"].to_numpy()
        lo, hi = split_conformal(preds, calib, y[calib], tst)
        finish(f"{method}_split", tbl, lo, hi, tst)
        if fam == "deep":
            lo, hi = mondrian(preds, np.digitize(preds, PRED_BINS), calib, y[calib], tst)
            finish(f"{method}_mondrian_rul", tbl, lo, hi, tst)
    te = cqr(split, lgbm_spec, seed, n_ref, pair, sorted(TEST_UNITS))
    te_fc = fc.reindex(pd.MultiIndex.from_frame(te[["unit", "cycle"]])).to_numpy()
    rows.append(te.assign(method="lgbm_cqr", pair=str(pair), lo=np.maximum(te["lo"], 0.0),
                          Fc=te_fc))
    return pd.concat(rows, ignore_index=True)


def coverage_table(iv: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Coverage and width per (method, ``by``), over each calibration pair then summarised."""
    iv = iv.assign(hit=(iv["RUL"] >= iv["lo"]) & (iv["RUL"] <= iv["hi"]),
                   width=iv["hi"] - iv["lo"])
    per_pair = iv.groupby(["method", "pair", *by]).agg(
        coverage=("hit", "mean"), width=("width", "mean"), n=("hit", "size")).reset_index()
    return per_pair.groupby(["method", *by]).agg(
        coverage=("coverage", "mean"), cov_min=("coverage", "min"), cov_max=("coverage", "max"),
        cov_sd=("coverage", "std"), width=("width", "mean"), n=("n", "mean")).reset_index()


def to_md(t: pd.DataFrame, by: list[str]) -> str:
    head = ["Method", *by, "Coverage", "Range over pairs", "Mean width", "Flights"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in t.itertuples():
        keys = [str(getattr(r, b)) for b in by]
        lines.append("| " + " | ".join([r.method, *keys, f"{r.coverage:.1%}",
                                        f"{r.cov_min:.1%} to {r.cov_max:.1%}",
                                        f"{r.width:.1f}", f"{r.n:.0f}"]) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="configs/benchmark.yaml")
    p.add_argument("--model", default="cnn", help="deep model from the config to wrap")
    p.add_argument("--data", help="override data.path")
    p.add_argument("--seed", type=int)
    p.add_argument("--pairs", type=int, help="use only the first N calibration pairs (checks)")
    p.add_argument("--epochs", type=int, help="override sequence.epochs (quick checks)")
    p.add_argument("--device", help="auto, cpu, cuda or mps")
    p.add_argument("--any-units", action="store_true", help="skip the DS02 unit checks (tests)")
    p.add_argument("--out", default="results/conformal")
    args = p.parse_args(argv)

    from engineguard.models.trainer import pick_device

    cfg = yaml.safe_load(Path(args.config).read_text())
    path = args.data or cfg["data"]["path"]
    seed = args.seed if args.seed is not None else cfg["seed"]
    seq_cfg = dict(cfg["sequence"])
    if args.epochs:
        seq_cfg["epochs"] = args.epochs
    device = pick_device(args.device or seq_cfg.get("device", "auto"))

    dev, w_cols, s_cols = load(path, "dev", cfg, None if args.any_units else DEV_UNITS)
    test, _, _ = load(path, "test", cfg, None if args.any_units else TEST_UNITS)
    units = sorted(dev["unit"].unique().tolist())
    pairs = list(itertools.combinations(units, 2))[:args.pairs]
    spec, lgbm_spec = cfg["models"][args.model], cfg["models"]["lightgbm"]

    parts = []
    for k, pair in enumerate(pairs, 1):
        print(f"[{k}/{len(pairs)}] calibrate on engines {pair}", flush=True)
        set_seed(seed)
        parts.append(run_pair(pair, dev, test, w_cols, s_cols, cfg, seq_cfg, args.model, spec,
                              lgbm_spec, seed, device))
    iv = pd.concat(parts, ignore_index=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    iv.to_parquet(out / "intervals.parquet", index=False)
    iv["rul_bin"] = pd.cut(iv["RUL"], RUL_BINS, labels=RUL_LABELS, right=False)
    iv["Fc"] = iv["Fc"].astype("Int64")
    tables = {"overall": [], "engine": ["unit"], "flight_class": ["Fc"], "rul_bin": ["rul_bin"]}
    md = (f"# Conformal intervals ({CONFIDENCE:.0%} target)\n\n"
          f"- Point model: `{args.model}` (and LightGBM); seed {seed}; "
          f"{len(pairs)} calibration pairs of engines {units}\n"
          f"- Test engines: {sorted(TEST_UNITS)}. Coverage is the share of flights whose true RUL "
          f"falls inside the band; width is in flight cycles.\n"
          f"- Range over pairs: lowest and highest coverage across calibration pairs.\n")
    for name, by in tables.items():
        t = coverage_table(iv, by)
        t.to_csv(out / f"summary_conformal_{name}.csv", index=False)
        md += f"\n## By {name.replace('_', ' ')}\n\n" + to_md(t, by)
    (out / "summary_conformal.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
