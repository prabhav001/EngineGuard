"""Hyperparameter search (Optuna) using leave-one-engine-out cross-validation only.

    python -m engineguard.tune --models cnn transformer lightgbm --trials 60

The test engines are never loaded here. Rules, so the search stays honest:

- **Objective**: pooled out-of-fold cycle RMSE over the six development engines (the benchmark's
  main metric), one seed per trial.
- **Same budget**: every model gets the same number of trials. Pruned trials count.
- **Frozen inputs**: window length, sampling, epochs and batch size are shared by all models in
  the benchmark protocol, so only the model's own settings, the learning rate and the weight
  decay are searched.
- **Pruning**: after each fold, a trial worse than the median of earlier trials at that point is
  stopped (this saves compute and cannot raise a trial's score).
- **Resumable**: progress is kept in ``<out>/optuna.db``; rerunning continues where it stopped.

Outputs in ``--out``: ``best_<model>.yaml`` (the winning settings as a benchmark model spec),
``runs_tuning_<model>.csv`` (every trial) and ``summary_tuning.md``. Afterwards run
``configs/tuned.yaml`` through ``engineguard.benchmark`` (3 seeds, then ``--final`` once).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from engineguard.benchmark import make_splits, run_deep, run_tabular
from engineguard.evaluate import rmse


def suggest(trial, name: str) -> dict:
    """A model spec (the same shape as an entry of ``models:`` in the benchmark config)."""
    f = trial.suggest_float

    def optimiser() -> dict:       # deep models only: LightGBM has no learning rate to share
        return {"lr": f("lr", 3e-4, 3e-3, log=True),
                "weight_decay": f("weight_decay", 1e-5, 1e-3, log=True)}

    if name == "cnn":
        return {"family": "deep", "arch": "cnn", **optimiser(),
                "filters": trial.suggest_categorical("filters", [8, 10, 16, 24, 32]),
                "kernel": trial.suggest_categorical("kernel", [3, 5, 7, 9, 11]),
                "layers": trial.suggest_int("layers", 2, 5),
                "fc": trial.suggest_categorical("fc", [64, 100, 128, 256]),
                "dropout": f("dropout", 0.0, 0.4)}
    if name == "transformer":
        return {"family": "deep", "arch": "transformer", **optimiser(),
                "d_model": trial.suggest_categorical("d_model", [32, 64, 96, 128]),
                "heads": trial.suggest_categorical("heads", [2, 4]),
                "layers": trial.suggest_int("layers", 1, 4),
                "dropout": f("dropout", 0.0, 0.3)}
    if name == "lightgbm":
        return {"family": "tabular", "kind": "lightgbm", "params": {
            "num_leaves": trial.suggest_int("num_leaves", 4, 63),
            "learning_rate": f("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": f("subsample", 0.5, 1.0), "subsample_freq": 1,
            "colsample_bytree": f("colsample_bytree", 0.5, 1.0),
            "reg_lambda": f("reg_lambda", 1e-3, 10.0, log=True)}}
    raise KeyError(f"no search space for {name!r}; choose cnn, transformer or lightgbm")


def make_objective(name: str, splits, cfg: dict, seq_cfg: dict, device, seed: int):
    import optuna

    n_ref, clip = cfg["features"]["n_ref"], cfg["target"]["clip"]

    def objective(trial) -> float:
        spec, parts = suggest(trial, name), []
        for k, split in enumerate(splits):
            if spec["family"] == "deep":
                cycles, _, _ = run_deep(spec, seed, split, seq_cfg, device, log=None)
            else:
                cycles, _, _ = run_tabular(spec, seed, split, clip)
            parts.append(cycles[cycles["cycle"] > n_ref])
            pooled = pd.concat(parts)
            trial.report(rmse(pooled["RUL"], pooled["pred"]), step=k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return rmse(pooled["RUL"], pooled["pred"])

    return objective


def best_spec(name: str, params: dict) -> dict:
    """Rebuild the winning model spec from an Optuna trial's parameters."""

    class Fixed:
        def __init__(self, p):
            self.p = p

        def suggest_float(self, k, *a, **kw):
            return self.p[k]

        suggest_int = suggest_categorical = suggest_float

    return suggest(Fixed(params), name)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="configs/benchmark.yaml")
    p.add_argument("--models", nargs="+", default=["cnn", "transformer", "lightgbm"])
    p.add_argument("--trials", type=int, default=60, help="trials per model, pruned ones included")
    p.add_argument("--seed", type=int, help="seed for the search and for training")
    p.add_argument("--data", help="override data.path")
    p.add_argument("--epochs", type=int, help="override sequence.epochs (quick checks)")
    p.add_argument("--device", help="auto, cpu, cuda or mps")
    p.add_argument("--any-units", action="store_true", help="skip the DS02 unit checks (tests)")
    p.add_argument("--out", default="results/tuning")
    args = p.parse_args(argv)

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = yaml.safe_load(Path(args.config).read_text())
    path = args.data or cfg["data"]["path"]
    seq_cfg = dict(cfg["sequence"])
    if args.epochs:
        seq_cfg["epochs"] = args.epochs
    seed = args.seed if args.seed is not None else cfg["seed"]
    device = None
    if any(m != "lightgbm" for m in args.models):
        from engineguard.models.trainer import pick_device

        device = pick_device(args.device or seq_cfg.get("device", "auto"))
        print(f"deep models run on: {device}", flush=True)

    splits = make_splits(path, cfg, final=False, any_units=args.any_units)   # CV folds only
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.models:
        db = f"sqlite:///{(out / 'optuna.db').as_posix()}"
        study = optuna.create_study(
            study_name=name, direction="minimize", storage=db, load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1))
        todo = args.trials - len(study.trials)
        print(f"[{name}] {len(study.trials)} trials done, {max(todo, 0)} to go", flush=True)
        if todo > 0:
            def report(study, trial, name=name):
                v = "pruned" if trial.value is None else f"{trial.value:.3f}"
                print(f"  [{name}] trial {trial.number}: {v}  (best {study.best_value:.3f})",
                      flush=True)

            study.optimize(make_objective(name, splits, cfg, seq_cfg, device, seed),
                           n_trials=todo, callbacks=[report])
        trials = study.trials_dataframe()
        trials.to_csv(out / f"runs_tuning_{name}.csv", index=False)
        spec = best_spec(name, study.best_trial.params)
        (out / f"best_{name}.yaml").write_text(yaml.safe_dump({f"{name}_tuned": spec},
                                                              sort_keys=False))
        done = trials[trials["state"] == "COMPLETE"]
        rows.append({"model": name, "trials": len(trials), "complete": len(done),
                     "pruned": int((trials["state"] == "PRUNED").sum()),
                     "best_cv_rmse": study.best_value,
                     "median_complete_rmse": float(np.median(done["value"]))})

    table = pd.DataFrame(rows)
    lines = ["| Model | Trials | Completed | Pruned | Best CV RMSE | Median completed trial |",
             "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r.model} | {r.trials} | {r.complete} | {r.pruned} | {r.best_cv_rmse:.3f} | "
              f"{r.median_complete_rmse:.3f} |" for r in table.itertuples()]
    md = (f"# Hyperparameter search (cross-validation only)\n\n- Config: `{args.config}`; seed "
          f"{seed}; objective: pooled leave-one-engine-out cycle RMSE, one seed per trial\n"
          "- The best CV RMSE is the minimum over many trials on six engines, so it is "
          "optimistic: re-evaluate the winners with 3 seeds before comparing.\n\n"
          + "\n".join(lines) + "\n")
    (out / "summary_tuning.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
