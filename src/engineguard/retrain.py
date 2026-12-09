"""Gated retraining: a new model reaches the API only if it passes every gate.

    python -m engineguard.retrain --seed 43 --label accepted-demo
    python -m engineguard.retrain --epochs 1 --label rejected-demo   # a deliberately weak one

A **challenger** is trained with the same recipe as the champion (``engineguard.registry``).
Both models are then scored on the same flights from the two calibration engines, which neither
trained on, and the challenger must pass four gates:

1. **Accuracy**: not significantly worse. The paired bootstrap 95% CI of
   RMSE(challenger) - RMSE(champion) must not lie entirely above 0. Resampling is by flight:
   with only two engines, resampling engines would be meaningless.
2. **Safety**: NASA score at most 5% above the champion's (late predictions are the costly
   ones). Retraining the same recipe with another seed moves the score by up to about 5%, so a
   stricter rule would reject equal models by chance.
3. **Calibration**: coverage of the 90% band on the calibration engines at least 0.85 (catches a
   broken band), and out-of-sample coverage no more than 5 points below the champion's. The
   out-of-sample figure sets the band on one calibration engine and tests it on the other
   (both ways, then averaged). It is compared with the champion's, not with a fixed bar,
   because with engines as different as 18 and 20 even the champion scores only 77%.
4. **Contract**: same input columns and window length as the champion, and an API smoke test
   with the challenger loaded passes.

Pass: the challenger is registered and the ``champion`` alias moves to it. Fail: the champion
stays and the reasons are written to ``results/retrain/<label>.md``.
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from engineguard.evaluate import nasa_score, paired_bootstrap_diff, rmse
from engineguard.serving import InputError, Predictor

MIN_IN_SAMPLE_COVERAGE = 0.85
MAX_COVERAGE_DROP = 0.05
NASA_TOLERANCE = 0.05
CONFIDENCE = 0.9


@dataclass
class Gate:
    name: str
    rule: str
    value: str
    passed: bool


def flight_readings(df: pd.DataFrame, columns: list[str], n_ref: int):
    """(unit, cycle, RUL, readings) for every flight after the reference period."""
    for (unit, cycle), g in df[df["cycle"] > n_ref].groupby(["unit", "cycle"], sort=True):
        yield int(unit), int(cycle), float(g["RUL"].iloc[0]), g[columns].to_numpy()


def score_flights(champion: Predictor, challenger: Predictor, df: pd.DataFrame,
                  n_ref: int) -> pd.DataFrame:
    """Both models' predictions on every flight both accept (same flights, same order)."""
    rows = []
    for unit, cycle, rul, readings in flight_readings(df, champion.columns, n_ref):
        try:
            rows.append({"unit": unit, "cycle": cycle, "RUL": rul,
                         "champion": champion.predict(readings)["rul"],
                         "challenger": challenger.predict(readings)["rul"]})
        except InputError:
            continue  # a flight either model rejects (too short, out of range) is skipped
    return pd.DataFrame(rows)


def conformal_half_width(errors: np.ndarray, confidence: float = CONFIDENCE) -> float:
    """The ceil((n+1) * confidence)-th smallest error: split conformal's band half-width."""
    e = np.sort(np.abs(errors))
    k = int(np.ceil((len(e) + 1) * confidence)) - 1
    return float(e[min(k, len(e) - 1)])


def cross_coverage(y: np.ndarray, pred: np.ndarray, unit: np.ndarray) -> float:
    """Calibrate the band on one engine, measure coverage on another, over every ordered pair
    of engines, and average."""
    err, units, out = y - pred, np.unique(unit), []
    for cal in units:
        band = conformal_half_width(err[unit == cal])
        for test in units:
            if test != cal:
                out.append(float(np.mean(np.abs(err[unit == test]) <= band)))
    return float(np.mean(out))


def run_gates(scored: pd.DataFrame, same_contract: bool, smoke_ok: bool, smoke_note: str,
              n_boot: int = 2000) -> list[Gate]:
    y = scored["RUL"].to_numpy()
    champ, chall = scored["champion"].to_numpy(), scored["challenger"].to_numpy()
    lo, hi = paired_bootstrap_diff(y, chall, champ, np.arange(len(y)), n=n_boot)
    r_champ, r_chall = rmse(y, champ), rmse(y, chall)
    n_champ, n_chall = nasa_score(y, champ), nasa_score(y, chall)
    cov = cross_coverage(y, chall, scored["unit"].to_numpy())
    cov_champ = cross_coverage(y, champ, scored["unit"].to_numpy())
    err = y - chall
    in_cov = float(np.mean(np.abs(err) <= conformal_half_width(err)))
    return [
        Gate("Accuracy", "95% CI of the RMSE difference (challenger - champion) not entirely "
             "above 0",
             f"RMSE {r_chall:.2f} vs {r_champ:.2f}; difference CI {lo:+.2f} to {hi:+.2f}",
             lo <= 0),
        Gate("Safety", f"NASA score at most {NASA_TOLERANCE:.0%} above the champion's",
             f"{n_chall:.0f} vs {n_champ:.0f}", n_chall <= n_champ * (1 + NASA_TOLERANCE)),
        Gate("Calibration", f"coverage on the calibration engines at least "
             f"{MIN_IN_SAMPLE_COVERAGE:.0%}; out-of-sample coverage within "
             f"{MAX_COVERAGE_DROP * 100:.0f} points of the champion's",
             f"in-sample {in_cov:.1%}; out-of-sample {cov:.1%} (champion {cov_champ:.1%})",
             in_cov >= MIN_IN_SAMPLE_COVERAGE and cov >= cov_champ - MAX_COVERAGE_DROP),
        Gate("Contract", "same input columns and window length; API smoke test passes",
             ("same schema; " if same_contract else "SCHEMA CHANGED; ") + smoke_note,
             same_contract and smoke_ok),
    ]


def smoke_test(challenger: Predictor, readings: np.ndarray) -> tuple[bool, str]:
    """Load the challenger into the real API and ask it for one prediction."""
    from fastapi.testclient import TestClient

    from engineguard.api import create_app

    try:
        with TestClient(create_app(challenger, "challenger")) as c:
            r = c.post("/predict", json={"engine_id": 1, "cycle": 1,
                                         "readings": readings.tolist()})
            body = r.json() if r.status_code == 200 else {}
    except Exception as e:  # any failure to serve is a failed gate
        return False, f"API smoke test raised {type(e).__name__}"
    keys = {"rul", "lower", "upper", "confidence", "drift", "model_version"}
    ok = r.status_code == 200 and keys <= set(body)
    return ok, "API smoke test passed" if ok else f"API smoke test failed ({r.status_code})"


def report(label: str, gates: list[Gate], meta: dict, champion_version: str, promoted: bool,
           n_flights: int) -> str:
    verdict = "ACCEPTED: the challenger became the champion" if promoted else \
        "REJECTED: the champion stays"
    lines = [f"# Retraining decision: {label}", "", f"**{verdict}**", "",
             f"- Challenger: `{meta['model']}`, seed {meta['seed']}, "
             f"{meta['epochs']} epochs, trained on engines {meta['fit_units']}",
             f"- Champion: {champion_version}",
             f"- Compared on {n_flights} flights from calibration engines "
             f"{meta['calib_units']}, which neither model trained on", "",
             "| Gate | Rule | Result | Passed |", "| --- | --- | --- | --- |"]
    lines += [f"| {g.name} | {g.rule} | {g.value} | {'yes' if g.passed else '**no**'} |"
              for g in gates]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="configs/benchmark.yaml")
    p.add_argument("--model", default="cnn")
    p.add_argument("--data", help="override data.path")
    p.add_argument("--seed", type=int, help="challenger seed (default: config seed + 1)")
    p.add_argument("--epochs", type=int, help="challenger epochs (default: from the config)")
    p.add_argument("--device", help="auto, cpu, cuda or mps")
    p.add_argument("--label", default="retrain")
    p.add_argument("--any-units", action="store_true", help="skip the DS02 unit checks (tests)")
    p.add_argument("--dry-run", action="store_true", help="decide but never register")
    p.add_argument("--out", default="results/retrain")
    args = p.parse_args(argv)

    import torch

    from engineguard.api import load_predictor
    from engineguard.benchmark import load
    from engineguard.models.trainer import pick_device
    from engineguard.registry import CALIB_UNITS, build_bundle, register
    from engineguard.train import DEV_UNITS

    cfg = yaml.safe_load(Path(args.config).read_text())
    path = args.data or cfg["data"]["path"]
    seq_cfg = dict(cfg["sequence"])
    if args.epochs:
        seq_cfg["epochs"] = args.epochs
    device = pick_device(args.device or seq_cfg.get("device", "auto"))
    seed = args.seed if args.seed is not None else cfg["seed"] + 1

    champion, champion_version = load_predictor()
    bundle = build_bundle(cfg, seq_cfg, args.model, path, seed, device, args.any_units)
    bundle["meta"]["epochs"] = seq_cfg["epochs"]
    challenger = Predictor(bundle)

    n_ref = cfg["features"]["n_ref"]
    dev, _, _ = load(path, "dev", cfg, None if args.any_units else DEV_UNITS)
    calib_df = dev[dev["unit"].isin(CALIB_UNITS)]
    scored = score_flights(champion, challenger, calib_df, n_ref)
    same = (champion.columns == challenger.columns and champion.length == challenger.length)
    first = scored.iloc[0]   # a flight both models accept: the smoke test must not fail on input
    sample = calib_df[(calib_df["unit"] == first["unit"]) & (calib_df["cycle"] == first["cycle"])]
    smoke_ok, smoke_note = smoke_test(challenger, sample[challenger.columns].to_numpy())
    gates = run_gates(scored, same, smoke_ok, smoke_note)
    promoted = all(g.passed for g in gates)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = report(args.label, gates, bundle["meta"], champion_version, promoted, len(scored))
    (out / f"summary_{args.label}.md").write_text(md, encoding="utf-8")
    print(md)

    challenger_path = Path("artifacts") / "challenger.pt"
    challenger_path.parent.mkdir(exist_ok=True)
    torch.save(bundle, challenger_path)
    if promoted and not args.dry_run:
        version = register(challenger_path, bundle["meta"], cfg)
        shutil.copy(challenger_path, Path("artifacts") / "champion.pt")
        print(f"registered version {version}; alias champion moved")
    elif not promoted:
        print("champion unchanged")


if __name__ == "__main__":
    main()
