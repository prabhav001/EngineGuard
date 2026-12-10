"""Train and compare every model under one protocol.

    python -m engineguard.benchmark --config configs/benchmark.yaml            # CV on dev engines
    python -m engineguard.benchmark --config configs/benchmark.yaml --final    # dev -> test, once
    python -m engineguard.benchmark --models cnn,transformer --seeds 1 --epochs 2   # quick check

The protocol is identical for every model:

- Split: cross-validation folds of dev engines (``cv.folds``: a list of engine
  groups, or ``loeo`` for leave-one-engine-out), or train on all
  dev engines and score test engines 11, 14 and 15 (``--final``, run once).
- Anything fitted (scalers, healthy-reference models) uses training engines only.
- Main metric: RMSE per flight cycle, on cycles after the reference period
  (``cycle > n_ref``): one prediction per flight, made at the end of the flight.
  Window models average their windows inside the flight.
- Also: NASA score on the same rows, and window-level RMSE over every window
  (the literature's usual unit; window models only).
- Every model is trained with the same seeds; results are mean +/- std over seeds.
- Cost: trainable parameters, training seconds, single-prediction CPU latency.

Writes ``runs.csv``, ``predictions.parquet``, ``summary.csv`` and ``summary.md`` to
``--out``; with ``--final`` also every trained model under ``models/``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from engineguard.data import column_groups, file_sha256, load_split
from engineguard.evaluate import bootstrap_ci, nasa_score, paired_bootstrap_diff, rmse
from engineguard.features import build_features, feature_columns, residualize
from engineguard.models.tabular import make_tabular
from engineguard.train import DEV_UNITS, TEST_UNITS, git_commit, set_seed, target
from engineguard.validate import validate


# --------------------------------------------------------------------------- data
class Split:
    """One train/eval split with lazily built, cached views of the data."""

    def __init__(self, name: str, train: pd.DataFrame, evaluate: pd.DataFrame,
                 w_cols: list[str], s_cols: list[str], cfg: dict):
        self.name, self.train, self.eval = name, train, evaluate
        self.w_cols, self.s_cols, self.cfg = w_cols, s_cols, cfg
        self._cache: dict = {}

    def features(self):
        if "feats" not in self._cache:
            kw = self.cfg["features"]
            self._cache["feats"] = tuple(
                build_features(d, self.w_cols, self.s_cols, **kw) for d in (self.train, self.eval))
        return self._cache["feats"]

    def rows(self, inputs: str):
        """Row-level frames for the sequence models: raw readings or residuals."""
        if inputs == "raw":
            return self.train, self.eval
        if inputs == "residual":
            if "resid" not in self._cache:
                n_ref = self.cfg["features"]["n_ref"]
                self._cache["resid"] = tuple(
                    residualize(d, self.w_cols, self.s_cols, n_ref)
                    for d in (self.train, self.eval))
            return self._cache["resid"]
        raise KeyError(f"inputs must be 'raw' or 'residual', got {inputs!r}")


def load(path: str, split: str, cfg: dict, units):
    groups = column_groups(path)
    w_cols, s_cols = groups["W"], groups["X_s"]
    df = load_split(path, split, every=cfg["data"]["every"])
    validate(df, w_cols + s_cols, units)
    return df, w_cols, s_cols


def make_splits(path: str, cfg: dict, final: bool, any_units: bool) -> list[Split]:
    dev, w_cols, s_cols = load(path, "dev", cfg, None if any_units else DEV_UNITS)
    if final:
        test, _, _ = load(path, "test", cfg, None if any_units else TEST_UNITS)
        return [Split("test", dev, test, w_cols, s_cols, cfg)]
    splits = []
    folds = cfg["cv"]["folds"]
    if folds == "loeo":
        folds = [[u] for u in sorted(dev["unit"].unique().tolist())]
    for k, fold in enumerate(folds):
        held = dev["unit"].isin(fold)
        splits.append(Split(f"cv{k}", dev[~held].reset_index(drop=True),
                            dev[held].reset_index(drop=True), w_cols, s_cols, cfg))
    return splits


# ------------------------------------------------------------------------- models
def _hparams(spec: dict, drop: tuple[str, ...]) -> dict:
    return {k: v for k, v in spec.items() if k not in drop}


def _latency(fn, runs: int = 50) -> float:
    for _ in range(3):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def run_tabular(spec: dict, seed: int, split: Split, clip):
    feats_tr, feats_ev = split.features()
    est, cycle_only = make_tabular(spec["kind"], seed, **_hparams(spec, ("family", "kind")))
    cols = ["cycle"] if cycle_only else feature_columns(feats_tr)
    t0 = time.perf_counter()
    est.fit(feats_tr[cols], target(feats_tr, clip))
    train_s = time.perf_counter() - t0
    pred = est.predict(feats_ev[cols])
    one = feats_ev[cols].iloc[:1]
    info = {"params": np.nan, "train_s": train_s,
            "latency_ms": _latency(lambda: est.predict(one)), "window_rmse": np.nan}
    cycles = feats_ev[["unit", "cycle", "RUL"]].assign(pred=pred)
    return cycles, info, {"model": est, "features": cols}


def run_deep(spec: dict, seed: int, split: Split, seq_cfg: dict, device, log):
    import torch

    from engineguard.models.deep import build, n_params
    from engineguard.models.trainer import cpu_latency_ms, fit, predict
    from engineguard.sequences import build_sequences, to_cycles

    inputs = spec.get("inputs", "raw")
    df_tr, df_ev = split.rows(inputs)
    cols = split.w_cols + split.s_cols
    length = seq_cfg["length"]
    tr, scaler = build_sequences(df_tr, cols, length, seq_cfg["train_stride"])
    ev, _ = build_sequences(df_ev, cols, length, seq_cfg["eval_stride"], scaler)
    if len(tr) == 0 or len(ev) == 0:
        raise ValueError(f"no windows of length {length}: flights are too short at "
                         f"data.every={split.cfg['data']['every']}")
    hp = _hparams(spec, ("family", "arch", "inputs", "lr", "weight_decay"))
    seq_cfg = {**seq_cfg, **{k: spec[k] for k in ("lr", "weight_decay") if k in spec}}
    torch.manual_seed(seed)
    model = build(spec["arch"], len(cols), length, **hp)
    y_scale = float(df_tr["RUL"].max()) or 1.0
    t0 = time.perf_counter()
    fit(model, tr, epochs=seq_cfg["epochs"], batch_size=seq_cfg["batch_size"],
        lr=seq_cfg["lr"], weight_decay=seq_cfg["weight_decay"],
        windows_per_epoch=seq_cfg["windows_per_epoch"], y_scale=y_scale, seed=seed,
        device=device, log=log)
    train_s = time.perf_counter() - t0
    pred = predict(model, ev, batch_size=4 * seq_cfg["batch_size"], y_scale=y_scale,
                   device=device)
    meta = ev.window_meta()
    info = {"params": n_params(model), "train_s": train_s,
            "latency_ms": cpu_latency_ms(model, len(cols), length),
            "window_rmse": rmse(meta["RUL"], pred)}
    bundle = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
              "arch": spec["arch"], "hparams": hp, "inputs": inputs, "columns": cols,
              "length": length, "y_scale": y_scale,
              "scaler": {"mean": scaler.mean, "std": scaler.std}}
    return to_cycles(meta, pred), info, bundle


# ------------------------------------------------------------------------ summary
def summarize_runs(preds: pd.DataFrame, runs: pd.DataFrame, final: bool) -> pd.DataFrame:
    """One row per model. Metrics are computed on pooled out-of-fold (or test)
    predictions per seed, then averaged over seeds."""
    per_seed = preds.groupby(["model", "seed"]).apply(
        lambda g: pd.Series({"rmse": rmse(g["RUL"], g["pred"]),
                             "nasa": nasa_score(g["RUL"], g["pred"]),
                             "bias": float((g["pred"] - g["RUL"]).mean()), "n": len(g)}),
        include_groups=False).reset_index()
    agg = per_seed.groupby("model").agg(cycle_rmse=("rmse", "mean"), cycle_rmse_sd=("rmse", "std"),
                                        nasa=("nasa", "mean"), bias=("bias", "mean"),
                                        n_cycles=("n", "first"))
    cost = runs.groupby("model").agg(
        family=("family", "first"), window_rmse=("window_rmse", "mean"),
        params=("params", "first"), train_s=("train_s", "mean"),
        latency_ms=("latency_ms", "median"))
    out = agg.join(cost).sort_values("cycle_rmse")
    out["cycle_rmse_sd"] = out["cycle_rmse_sd"].fillna(0.0)

    if final:
        best = out.index[0]
        ref = preds[preds["model"] == best].set_index(["unit", "cycle", "seed"])["pred"]
        for m, g in preds.groupby("model"):
            lo, hi = bootstrap_ci(g["RUL"], g["pred"], g["unit"])
            out.loc[m, ["ci_lo", "ci_hi"]] = lo, hi
            if m == best:
                continue
            j = g.set_index(["unit", "cycle", "seed"]).join(ref.rename("ref"), how="inner")
            u = j.index.get_level_values("unit")
            d_lo, d_hi = paired_bootstrap_diff(j["RUL"], j["pred"], j["ref"], u)
            out.loc[m, ["delta_lo", "delta_hi"]] = d_lo, d_hi
    return out.reset_index()


def per_engine(preds: pd.DataFrame) -> pd.DataFrame:
    """Cycle RMSE per model and engine (mean over seeds), engines as columns."""
    by = preds.groupby(["model", "unit", "seed"]).apply(
        lambda g: rmse(g["RUL"], g["pred"]), include_groups=False)
    table = by.groupby(["model", "unit"]).mean().unstack("unit")
    table.columns = [f"engine {u}" for u in table.columns]
    return table


def to_markdown(summary: pd.DataFrame, final: bool) -> str:
    head = ["Model", "Family", "Cycle RMSE (mean ± sd over seeds)"]
    if final:
        head += ["95% CI (engines resampled)", "RMSE gap to best, 95% CI"]
    head += ["Bias (+ = late)", "NASA score", "Window RMSE", "Parameters", "Train s",
             "CPU ms / prediction"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in summary.itertuples():
        row = [r.model, r.family, f"{r.cycle_rmse:.2f} ± {r.cycle_rmse_sd:.2f}"]
        if final:
            row.append(f"{r.ci_lo:.2f} to {r.ci_hi:.2f}")
            row.append("best" if np.isnan(getattr(r, "delta_lo", np.nan))
                       else f"{r.delta_lo:+.2f} to {r.delta_hi:+.2f}")
        row += [f"{r.bias:+.2f}", f"{r.nasa:.0f}",
                "–" if np.isnan(r.window_rmse) else f"{r.window_rmse:.2f}",
                "–" if np.isnan(r.params) else f"{int(r.params):,}",
                f"{r.train_s:.1f}", f"{r.latency_ms:.2f}"]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def hardware(device=None) -> str:
    """CPU, and the device the deep models trained on, for the results header."""
    import platform

    cpu = platform.processor() or platform.machine()
    parts = [f"CPU {cpu} ({os.cpu_count()} threads), {platform.system()}"]
    if device is not None:
        import torch

        name = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
        parts.append(f"deep models on {name}, torch {torch.__version__}")
    return "; ".join(parts)


def dirty_note() -> str:
    """Flag results produced from code or configs that differ from the recorded commit.

    Only code paths count: staging or deleting files under results/ is not a code change.
    """
    import subprocess

    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no", "--",
             "src", "configs", "pyproject.toml"],
            text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return ""
    return " (with uncommitted code changes)" if out.strip() else ""


# ---------------------------------------------------------------------------- CLI
def main(argv=None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="configs/benchmark.yaml")
    p.add_argument("--data", help="override data.path")
    p.add_argument("--final", action="store_true", help="train on dev, score test engines once")
    p.add_argument("--models", nargs="+",
                   help="subset of the configured models, comma- or space-separated")
    p.add_argument("--seeds", type=int, help="override the number of seeds")
    p.add_argument("--epochs", type=int, help="override sequence.epochs (quick checks)")
    p.add_argument("--device", help="auto, cpu, cuda or mps")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--any-units", action="store_true", help="skip the DS02 unit checks (tests)")
    p.add_argument("--out", default="results")
    args = p.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    path = args.data or cfg["data"]["path"]
    seq_cfg = dict(cfg["sequence"])
    if args.epochs:
        seq_cfg["epochs"] = args.epochs
    n_seeds = args.seeds or cfg["seeds"]
    seeds = [cfg["seed"] + i for i in range(n_seeds)]
    specs = cfg["models"]
    if args.models:
        # "a,b", "a b" and PowerShell's unquoted a,b (which arrives as "a b") all work
        wanted = [m for arg in args.models for m in arg.split(",") if m]
        unknown = set(wanted) - set(specs)
        if unknown:
            raise SystemExit(f"unknown models {sorted(unknown)}; configured: {sorted(specs)}")
        specs = {m: specs[m] for m in wanted}
    clip, n_ref = cfg["target"]["clip"], cfg["features"]["n_ref"]

    device = None
    if any(s["family"] == "deep" for s in specs.values()):
        try:
            import torch  # noqa: F401
        except ImportError:
            raise SystemExit(
                "The deep models need PyTorch, an optional extra. Install it with:\n"
                "  uv pip install -e \".[dev,deep]\"\n"
                "For an NVIDIA GPU, first install the CUDA build of torch "
                "(https://pytorch.org/get-started/locally/).\n"
                "Or run only the tabular models: --models cycle_only,ridge,lightgbm"
            ) from None
        from engineguard.models.trainer import pick_device

        device = pick_device(args.device or seq_cfg.get("device", "auto"))
        print(f"Sequence models run on: {device}")

    splits = make_splits(path, cfg, args.final, args.any_units)
    out = Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    pred_parts, runs = [], []
    for split in splits:
        for name, spec in specs.items():
            for seed in seeds:
                print(f"[{split.name}] {name}  seed {seed}")
                set_seed(seed)
                if spec["family"] == "tabular":
                    cycles, info, bundle = run_tabular(spec, seed, split, clip)
                else:
                    cycles, info, bundle = run_deep(spec, seed, split, seq_cfg, device,
                                                    log=lambda m: print(m, flush=True))
                cycles = cycles[cycles["cycle"] > n_ref]
                pred_parts.append(cycles.assign(model=name, seed=seed, split=split.name))
                runs.append({"model": name, "family": spec["family"], "split": split.name,
                             "seed": seed, "cycle_rmse": rmse(cycles["RUL"], cycles["pred"]),
                             **info})
                print(f"    cycle RMSE {runs[-1]['cycle_rmse']:.2f}")
                if args.final:
                    ext = "joblib" if spec["family"] == "tabular" else "pt"
                    target_path = out / "models" / f"{name}_seed{seed}.{ext}"
                    if ext == "pt":
                        import torch

                        torch.save(bundle, target_path)
                    else:
                        joblib.dump(bundle, target_path)

    preds, runs_df = pd.concat(pred_parts, ignore_index=True), pd.DataFrame(runs)
    summary = summarize_runs(preds, runs_df, args.final)
    stage = "test" if args.final else "cv"
    preds.to_parquet(out / f"predictions_{stage}.parquet", index=False)
    runs_df.to_csv(out / f"runs_{stage}.csv", index=False)
    summary.to_csv(out / f"summary_{stage}.csv", index=False)
    engines = per_engine(preds).loc[summary["model"]]
    engines.to_csv(out / f"per_engine_{stage}.csv")
    data_sha = file_sha256(path)
    commit = git_commit()
    md = (f"# Benchmark: {'test engines' if args.final else 'cross-validation'}\n\n"
          f"- Code: commit `{commit[:12]}`{dirty_note()}\n"
          f"- Data: `{Path(path).name}`, SHA-256 `{data_sha[:16]}`\n"
          f"- Config: `{args.config}`; seeds {seeds}; models: {', '.join(specs)}\n"
          f"- Hardware: {hardware(device)}\n\n")
    md += to_markdown(summary, args.final)
    head = ["Model", *engines.columns]
    rows = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    rows += ["| " + " | ".join([m, *(f"{v:.2f}" for v in r)]) + " |"
             for m, r in zip(engines.index, engines.to_numpy(), strict=True)]
    md += "\nCycle RMSE per engine (mean over seeds):\n\n" + "\n".join(rows) + "\n"
    (out / f"summary_{stage}.md").write_text(md, encoding="utf-8")
    print("\n" + md)

    if not args.no_mlflow:
        import mlflow

        mlflow.set_experiment(cfg["mlflow"]["experiment"])
        with mlflow.start_run(run_name=f"benchmark-{stage}"):
            mlflow.log_params({"config": json.dumps(cfg), "data_sha256": data_sha,
                               "git_commit": commit, "seeds": json.dumps(seeds)})
            for r in summary.itertuples():
                mlflow.log_metric(f"{r.model}_cycle_rmse", r.cycle_rmse)
            mlflow.log_artifacts(str(out))
    return summary


if __name__ == "__main__":
    main()
