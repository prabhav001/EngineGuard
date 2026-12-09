"""Drift monitoring: are the flights coming in like the flights the model was trained on?

    python -m engineguard.drift --bundle artifacts/champion.pt

For each flight condition (altitude, Mach, throttle, inlet temperature) the training engines'
per-flight means are the *reference*. Live per-flight means are compared with it by:

- **PSI** (population stability index): cut the reference into 5 equal-count bins, count how
  the live flights spread over them. 0 means the same spread. A flag is raised when any
  condition's PSI exceeds the threshold, which is calibrated on development engines
  (``calibrate_threshold``), not taken from the usual 0.2 rule of thumb.

Why 5 bins and a pseudo-count: PSI was designed for thousands of rows. We score an engine from
15 to 30 flights. With 10 bins and almost no smoothing, an empty bin adds about 0.7 to the PSI,
and with 10 flights some bin is nearly always empty, so perfectly ordinary data scored a median
PSI of 2.5. Fewer bins plus a +0.5 pseudo-count per bin brings that to about 0.3.
- **KS test** (Kolmogorov-Smirnov): the p-value of a two-sample test, reported next to the PSI.

Drift is a warning about the inputs, not a verdict on the predictions: the model can still be
accurate on drifted data, or inaccurate without drift. ``replay`` measures how the two relate
on the real engines.
"""

from __future__ import annotations

import argparse
from collections import deque

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_THRESHOLD = 0.2
MIN_FLIGHTS = 15      # PSI from fewer flights is mostly noise
WINDOW = 30           # compare the engine's most recent flights only
N_BINS = 5
PSEUDO = 0.5          # pseudo-count added to every live bin: empty bins must not dominate
EPS = 1e-4            # floor for the reference share of a bin


def psi(reference: np.ndarray, live: np.ndarray, bins: int = N_BINS) -> float:
    """Population stability index of ``live`` against ``reference`` (equal-count bins).

    Live bin shares carry a pseudo-count so that small samples don't produce huge scores.
    """
    reference, live = np.asarray(reference, float), np.asarray(live, float)
    inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.concatenate([[-np.inf], inner, [np.inf]])
    expected = np.maximum(np.histogram(reference, edges)[0] / len(reference), EPS)
    counts = np.histogram(live, edges)[0]
    actual = (counts + PSEUDO) / (len(live) + PSEUDO * len(counts))
    return float(np.sum((actual - expected) * np.log(actual / expected)))


class DriftMonitor:
    """Keeps each engine's recent per-flight condition means and compares them with the
    training reference."""

    def __init__(self, reference: dict[str, list[float]], threshold: float = PSI_THRESHOLD,
                 min_flights: int = MIN_FLIGHTS, window: int = WINDOW):
        self.reference = {c: np.asarray(v, float) for c, v in reference.items()}
        self.threshold, self.min_flights, self.window = threshold, min_flights, window
        self.history: dict[int, deque] = {}

    @property
    def columns(self) -> list[str]:
        return list(self.reference)

    def update(self, engine_id: int, flight_means: dict[str, float]) -> dict:
        """Add one flight for ``engine_id`` and return its current drift status."""
        buf = self.history.setdefault(engine_id, deque(maxlen=self.window))
        buf.append([flight_means[c] for c in self.columns])
        return self.status(engine_id)

    def status(self, engine_id: int) -> dict:
        buf = self.history.get(engine_id, ())
        n = len(buf)
        if n < self.min_flights:
            return {"flag": False, "max_psi": None, "flights_seen": n, "drifted": [],
                    "psi": {}, "ks_p": {}}
        live = np.asarray(buf)
        scores = {c: psi(self.reference[c], live[:, i]) for i, c in enumerate(self.columns)}
        ks_p = {c: float(ks_2samp(self.reference[c], live[:, i]).pvalue)
                for i, c in enumerate(self.columns)}
        drifted = [c for c, v in scores.items() if v > self.threshold]
        return {"flag": bool(drifted), "max_psi": max(scores.values()), "flights_seen": n,
                "drifted": drifted, "psi": scores, "ks_p": ks_p}


def flight_means(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Per-flight mean of ``columns`` for every (unit, cycle)."""
    return df.groupby(["unit", "cycle"])[columns].mean().reset_index()


def replay(reference: dict, df: pd.DataFrame, **kw) -> pd.DataFrame:
    """Feed every engine's flights in cycle order; one status row per (engine, flight)."""
    cols = list(reference)
    rows = []
    for unit, g in flight_means(df, cols).groupby("unit"):
        mon = DriftMonitor(reference, **kw)
        for r in g.sort_values("cycle").itertuples(index=False):
            s = mon.update(int(unit), {c: getattr(r, c) for c in cols})
            rows.append({"unit": int(unit), "cycle": int(r.cycle), "flag": s["flag"],
                         "max_psi": s["max_psi"], "drifted": ",".join(s["drifted"])})
    return pd.DataFrame(rows)


def calibrate_threshold(dev: pd.DataFrame, w_cols: list[str], n_ref: int,
                        quantile: float = 0.95, **kw) -> float:
    """A PSI threshold from development engines only (never the test engines).

    Each development engine is replayed against a reference made of the *other* development
    engines, so every flag raised is a false alarm on an engine we know is ordinary. The
    threshold is the ``quantile`` of those PSI scores: about 1 - quantile of ordinary flights
    would flag.
    """
    from engineguard.registry import drift_reference

    scores = []
    for u in sorted(dev["unit"].unique()):
        ref = drift_reference(dev[dev["unit"] != u], w_cols, n_ref)
        st = replay(ref, dev[dev["unit"] == u], threshold=np.inf, **kw)
        scores += st["max_psi"].dropna().tolist()
    return float(np.quantile(scores, quantile))


def summarise(status: pd.DataFrame, fc: pd.Series) -> pd.DataFrame:
    """One row per engine: how often the flag is up, and the strongest PSI seen."""
    out = []
    for unit, g in status.groupby("unit"):
        scored = g[g["max_psi"].notna()]
        flagged = scored[scored["flag"]]
        out.append({"unit": unit, "flight_class": int(fc.get(unit, 0)),
                    "flights": len(g), "scored": len(scored),
                    "share_flagged": float(scored["flag"].mean()) if len(scored) else np.nan,
                    "first_flag_cycle": int(flagged["cycle"].min()) if len(flagged) else None,
                    "median_psi": float(scored["max_psi"].median()) if len(scored) else np.nan,
                    "max_psi": float(scored["max_psi"].max()) if len(scored) else np.nan})
    return pd.DataFrame(out)


def main(argv=None) -> None:
    import yaml

    from engineguard.benchmark import load
    from engineguard.serving import Predictor
    from engineguard.train import DEV_UNITS, TEST_UNITS

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--bundle", default="artifacts/champion.pt")
    p.add_argument("--config", default="configs/benchmark.yaml")
    p.add_argument("--data", help="override data.path")
    p.add_argument("--threshold", type=float,
                   help="PSI threshold; default: the one calibrated into the bundle")
    p.add_argument("--out", default="results/drift")
    args = p.parse_args(argv)

    from pathlib import Path

    cfg = yaml.safe_load(Path(args.config).read_text())
    path = args.data or cfg["data"]["path"]
    pred = Predictor.load(path=args.bundle)
    ref = pred.bundle["drift_reference"]
    fit = set(pred.meta["fit_units"])
    dev, _, _ = load(path, "dev", cfg, DEV_UNITS)
    test, _, _ = load(path, "test", cfg, TEST_UNITS)
    held_dev = dev[~dev["unit"].isin(fit)]  # engines the reference never saw: false-alarm check
    df = pd.concat([held_dev, test])
    threshold = args.threshold or pred.bundle.get("drift_threshold", PSI_THRESHOLD)
    status = replay(ref, df, threshold=threshold)
    fc = df.groupby("unit")["Fc"].first()
    table = summarise(status, fc)
    table["role"] = np.where(table["unit"].isin(TEST_UNITS), "test", "held-out dev (control)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    status.to_csv(out / "runs_drift.csv", index=False)
    table.to_csv(out / "summary_drift.csv", index=False)
    head = ["Engine", "Role", "Flight class", "Flights scored", "Share flagged",
            "First flagged cycle", "Median max PSI", "Max PSI"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in table.itertuples():
        first = "never" if pd.isna(r.first_flag_cycle) else int(r.first_flag_cycle)
        lines.append(f"| {r.unit} | {r.role} | {r.flight_class} | {r.scored} | "
                     f"{r.share_flagged:.0%} | {first} | {r.median_psi:.2f} | {r.max_psi:.2f} |")
    md = (f"# Drift replay (PSI threshold {threshold:.2f})\n\n"
          f"- Reference: per-flight condition means of engines {sorted(fit)} "
          f"({len(next(iter(ref.values())))} flights)\n"
          f"- Window: last {WINDOW} flights per engine, scored from flight {MIN_FLIGHTS}\n\n"
          + "\n".join(lines) + "\n")
    (out / "summary_drift.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
