"""Train and evaluate the LightGBM baseline.

    python -m engineguard.train --config configs/gbm.yaml            # LOEO CV on dev engines
    python -m engineguard.train --config configs/gbm.yaml --final    # + score test engines once

Logs config, data hash, git commit, per-fold metrics and the model to MLflow
(set MLFLOW_TRACKING_URI to choose the store; --no-mlflow to skip).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import LeaveOneGroupOut

from engineguard.data import column_groups, file_sha256, load_split
from engineguard.evaluate import bootstrap_ci, nasa_score, rmse, summarize
from engineguard.features import build_features, feature_columns
from engineguard.models.gbm import make_gbm
from engineguard.validate import validate

DEV_UNITS = {2, 5, 10, 16, 18, 20}
TEST_UNITS = {11, 14, 15}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def prepare(path: str, split: str, cfg: dict, expected_units: set[int] | None):
    groups = column_groups(path)
    w_cols, s_cols = groups["W"], groups["X_s"]
    df = load_split(path, split, every=cfg["data"]["every"])
    validate(df, w_cols + s_cols, expected_units)
    feats = build_features(df, w_cols, s_cols, **cfg["features"])
    return feats


def target(feats: pd.DataFrame, clip) -> np.ndarray:
    y = feats["RUL"].to_numpy(float)
    return np.minimum(y, clip) if clip else y


def loeo_cv(feats: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, np.ndarray]:
    X, y = feats[feature_columns(feats)], target(feats, cfg["target"]["clip"])
    groups = feats["unit"].to_numpy()
    oof = np.zeros(len(feats))
    rows = []
    for tr, va in LeaveOneGroupOut().split(X, y, groups):
        model = make_gbm(cfg["model"], cfg["seed"]).fit(X.iloc[tr], y[tr])
        oof[va] = model.predict(X.iloc[va])
        rows.append({"unit": int(groups[va][0]), **summarize(y[va], oof[va]), "n": len(va)})
    return pd.DataFrame(rows), oof


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="configs/gbm.yaml")
    p.add_argument("--data", help="override data.path from the config")
    p.add_argument("--final", action="store_true", help="also score the test engines (run once)")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--any-units", action="store_true", help="skip the DS02 unit check (tests)")
    p.add_argument("--out", default="artifacts")
    args = p.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    path = args.data or cfg["data"]["path"]
    set_seed(cfg["seed"])
    dev_units = None if args.any_units else DEV_UNITS
    test_units = None if args.any_units else TEST_UNITS

    feats = prepare(path, "dev", cfg, dev_units)
    folds, _ = loeo_cv(feats, cfg)
    print("Leave-one-engine-out CV on dev engines:")
    print(folds.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    result = {
        "cv_rmse_mean": float(folds["rmse"].mean()),
        "cv_rmse_std": float(folds["rmse"].std(ddof=0)),
        "cv_nasa_mean": float(folds["nasa_score"].mean()),
    }

    cols = feature_columns(feats)
    y_all = target(feats, cfg["target"]["clip"])
    model = make_gbm(cfg["model"], cfg["seed"]).fit(feats[cols], y_all)

    if args.final:
        test = prepare(path, "test", cfg, test_units)
        y_t, pred = test["RUL"].to_numpy(float), model.predict(test[cols])
        lo, hi = bootstrap_ci(y_t, pred, test["unit"].to_numpy(), seed=cfg["seed"])
        result.update(test_rmse=rmse(y_t, pred), test_rmse_ci_lo=lo, test_rmse_ci_hi=hi,
                      test_nasa=nasa_score(y_t, pred))
        per_unit = test.assign(pred=pred).groupby("unit")[["RUL", "pred"]].apply(
            lambda g: pd.Series(summarize(g["RUL"], g["pred"])))
        print("\nTest engines (scored once):")
        print(per_unit.to_string(float_format=lambda v: f"{v:.2f}"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": cols, "config": cfg}, out / "gbm.joblib")
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print("\n" + json.dumps(result, indent=2))

    if not args.no_mlflow:
        import mlflow

        mlflow.set_experiment(cfg["mlflow"]["experiment"])
        with mlflow.start_run(run_name="gbm-baseline"):
            mlflow.log_params({"config": json.dumps(cfg), "data_sha256": file_sha256(path),
                               "git_commit": git_commit()})
            for r in folds.itertuples():
                mlflow.log_metric(f"fold_{r.unit}_rmse", r.rmse)
            mlflow.log_metrics(result)
            mlflow.log_artifact(str(out / "gbm.joblib"))
    return result


if __name__ == "__main__":
    main()
