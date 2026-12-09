"""Train the serving model, calibrate its 90% band, and register it in MLflow.

    python -m engineguard.registry --model cnn                 # build + log + alias @champion
    python -m engineguard.registry --model cnn --no-register   # build the bundle file only
    python -m engineguard.registry --from-bundle artifacts/champion.pt   # register a bundle only

Split (fixed in advance, not chosen by looking at test scores): the point model is fitted on
development engines 2, 5, 10, 16 and calibrated on 18 and 20, like one calibration pair in
``engineguard.conformal``. Test engines are only used to *report* the metrics stored with the
model. The registered model is called ``engineguard-rul``; the API serves its ``champion``
alias, so a new version goes live by moving the alias, and rolls back by moving it back.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from engineguard.benchmark import Split, load, run_deep
from engineguard.conformal import CONFIDENCE, split_conformal
from engineguard.data import file_sha256
from engineguard.drift import calibrate_threshold
from engineguard.evaluate import nasa_score, rmse
from engineguard.train import DEV_UNITS, TEST_UNITS, git_commit, set_seed

MODEL_NAME = "engineguard-rul"
FIT_UNITS = (2, 5, 10, 16)
CALIB_UNITS = (18, 20)
RANGE_MARGIN = 0.10  # widen each sensor's training range by 10% of its span


def sensor_ranges(df: pd.DataFrame, cols: list[str]) -> dict[str, list[float]]:
    lo, hi = df[cols].min(), df[cols].max()
    pad = (hi - lo) * RANGE_MARGIN
    return {c: [float(lo[c] - pad[c]), float(hi[c] + pad[c])] for c in cols}


def drift_reference(df: pd.DataFrame, w_cols: list[str], n_ref: int) -> dict[str, list[float]]:
    """Per-flight mean of each flight condition on the training engines (after the reference
    period): what 'normal' flights looked like, for the drift check."""
    per_flight = df[df["cycle"] > n_ref].groupby(["unit", "cycle"])[w_cols].mean()
    return {c: per_flight[c].astype(float).tolist() for c in w_cols}


def build_bundle(cfg: dict, seq_cfg: dict, name: str, path: str, seed: int, device,
                 any_units: bool = False, fit_units=FIT_UNITS, calib_units=CALIB_UNITS) -> dict:
    n_ref = cfg["features"]["n_ref"]
    dev, w_cols, s_cols = load(path, "dev", cfg, None if any_units else DEV_UNITS)
    test, _, _ = load(path, "test", cfg, None if any_units else TEST_UNITS)
    fit_df = dev[dev["unit"].isin(fit_units)].reset_index(drop=True)
    ev = pd.concat([dev[dev["unit"].isin(calib_units)], test]).reset_index(drop=True)
    split = Split("champion", fit_df, ev, w_cols, s_cols, cfg)
    set_seed(seed)
    cycles, info, bundle = run_deep(cfg["models"][name], seed, split, seq_cfg, device,
                                    log=lambda m: print(m, flush=True))
    tbl = cycles[cycles["cycle"] > n_ref].reset_index(drop=True)
    is_calib = tbl["unit"].isin(calib_units).to_numpy()
    calib, held = np.flatnonzero(is_calib), np.flatnonzero(~is_calib)
    preds, y = tbl["pred"].to_numpy(), tbl["RUL"].to_numpy()
    lo, hi = split_conformal(preds, calib, y[calib], calib[:1])
    band = float((hi[0] - lo[0]) / 2)  # half-width: the calibration quantile of |error|
    covered = np.abs(y[held] - preds[held]) <= band
    cols = w_cols + s_cols
    bundle.update({
        "band": band, "confidence": CONFIDENCE,
        "ranges": sensor_ranges(fit_df, cols),
        "drift_reference": drift_reference(fit_df, w_cols, n_ref),
        "drift_threshold": calibrate_threshold(dev, w_cols, n_ref),
        "meta": {
            "model": name, "seed": seed, "fit_units": list(fit_units),
            "calib_units": list(calib_units), "git_commit": git_commit(),
            "data_sha256": file_sha256(path), "params": info["params"],
            "latency_ms": info["latency_ms"], "n_ref": n_ref,
            "calib_rmse": rmse(y[calib], preds[calib]),
            "test_rmse": rmse(y[held], preds[held]),
            "test_nasa": nasa_score(y[held], preds[held]),
            "test_coverage": float(covered.mean()), "test_width": 2 * band,
            "test_flights": int(len(held)), "calib_flights": int(len(calib)),
        },
    })
    return bundle


def register(bundle_path: Path, meta: dict, cfg: dict, alias: str = "champion") -> str:
    """Log the bundle as an MLflow pyfunc model, register it, and point ``alias`` at it."""
    import os

    import mlflow
    from mlflow import MlflowClient

    from engineguard.serving import RulModel

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run(run_name=f"champion-{meta['model']}"):
        mlflow.log_params({"config": json.dumps(cfg), "model": meta["model"],
                           "seed": meta["seed"], "fit_units": meta["fit_units"],
                           "calib_units": meta["calib_units"], "git_commit": meta["git_commit"],
                           "data_sha256": meta["data_sha256"]})
        mlflow.log_metrics({k: float(meta[k]) for k in (
            "calib_rmse", "test_rmse", "test_nasa", "test_coverage", "test_width",
            "latency_ms")})
        info = mlflow.pyfunc.log_model(
            name="model", python_model=RulModel(), artifacts={"bundle": str(bundle_path)},
            registered_model_name=MODEL_NAME,
            pip_requirements=["numpy", "pandas", "scikit-learn", "torch", "mlflow"])
    client = MlflowClient()
    version = info.registered_model_version
    client.set_registered_model_alias(MODEL_NAME, alias, version)
    return str(version)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="configs/benchmark.yaml")
    p.add_argument("--model", default="cnn")
    p.add_argument("--data", help="override data.path")
    p.add_argument("--seed", type=int)
    p.add_argument("--epochs", type=int, help="override sequence.epochs (quick checks)")
    p.add_argument("--device", help="auto, cpu, cuda or mps")
    p.add_argument("--any-units", action="store_true", help="skip the DS02 unit checks (tests)")
    p.add_argument("--no-register", action="store_true", help="only write the bundle file")
    p.add_argument("--from-bundle", help="register this existing bundle; no data, no training")
    p.add_argument("--fit-units", type=int, nargs="+", default=list(FIT_UNITS))
    p.add_argument("--calib-units", type=int, nargs="+", default=list(CALIB_UNITS))
    p.add_argument("--out", default="artifacts/champion.pt")
    args = p.parse_args(argv)

    import torch

    from engineguard.models.trainer import pick_device

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.from_bundle:
        bundle = torch.load(args.from_bundle, map_location="cpu", weights_only=False)
        version = register(Path(args.from_bundle), bundle["meta"], cfg)
        print(f"registered {MODEL_NAME} version {version} @champion")
        return
    seq_cfg = dict(cfg["sequence"])
    if args.epochs:
        seq_cfg["epochs"] = args.epochs
    device = pick_device(args.device or seq_cfg.get("device", "auto"))
    seed = args.seed if args.seed is not None else cfg["seed"]
    bundle = build_bundle(cfg, seq_cfg, args.model, args.data or cfg["data"]["path"], seed,
                          device, args.any_units, tuple(args.fit_units), tuple(args.calib_units))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out)
    meta = bundle["meta"]
    print(f"wrote {out}\n" + json.dumps(meta, indent=2))
    if not args.no_register:
        print(f"registered {MODEL_NAME} version {register(out, meta, cfg)} @champion")


if __name__ == "__main__":
    main()
