"""Merge benchmark result folders into one table, with paired CIs across all models.

    python -m engineguard.compare results/baselines results/deep --out results/combined

Each folder comes from ``engineguard.benchmark`` and holds ``predictions_*.parquet`` and
``runs_*.csv``. Models are pooled and scored with the same functions the benchmark uses,
so "gap to best" is measured against the best model of the whole set, not of one folder.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from engineguard.benchmark import per_engine, summarize_runs, to_markdown


def combine(dirs: list[str], stage: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    preds = pd.concat([pd.read_parquet(Path(d) / f"predictions_{stage}.parquet") for d in dirs],
                      ignore_index=True)
    runs = pd.concat([pd.read_csv(Path(d) / f"runs_{stage}.csv") for d in dirs],
                     ignore_index=True)
    return preds, runs


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("dirs", nargs="+", help="benchmark result folders to merge")
    p.add_argument("--out", default="results/combined")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stage in ("cv", "test"):
        preds, runs = combine(args.dirs, stage)
        final = stage == "test"
        summary = summarize_runs(preds, runs, final)
        engines = per_engine(preds).loc[summary["model"]]
        summary.to_csv(out / f"summary_{stage}.csv", index=False)
        engines.to_csv(out / f"per_engine_{stage}.csv")
        head = ["Model", *engines.columns]
        rows = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
        rows += ["| " + " | ".join([m, *(f"{v:.2f}" for v in r)]) + " |"
                 for m, r in zip(engines.index, engines.to_numpy(), strict=True)]
        title = "test engines" if final else "cross-validation"
        md = (f"# Combined benchmark: {title}\n\n"
              f"- Sources: {', '.join(args.dirs)} ({summary['model'].nunique()} models)\n\n"
              + to_markdown(summary, final)
              + "\nCycle RMSE per engine (mean over seeds):\n\n" + "\n".join(rows) + "\n")
        (out / f"summary_{stage}.md").write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
