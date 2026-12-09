"""Fan plots: true RUL, the model's prediction and its 90% conformal band, per test engine.

    python -m engineguard.plots results/conformal --out docs/figures

Reads ``intervals.parquet`` written by ``engineguard.conformal``. Each panel is one test
engine, for one calibration pair (the lowest-numbered engines unless ``--pair`` is given),
so the picture shows what a single deployment would have looked like.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"  # reference palette, light


def fan_plot(iv: pd.DataFrame, method: str, pair: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = iv[(iv["method"] == method) & (iv["pair"] == pair)]
    units = sorted(d["unit"].unique())
    fig, axes = plt.subplots(1, len(units), figsize=(4.2 * len(units), 3.6), sharey=True)
    for ax, u in zip(axes, units, strict=True):
        e = d[d["unit"] == u].sort_values("cycle")
        hit = ((e["RUL"] >= e["lo"]) & (e["RUL"] <= e["hi"])).mean()
        ax.fill_between(e["cycle"], e["lo"], e["hi"], color=BLUE, alpha=0.2, lw=0,
                        label="90% band")
        ax.plot(e["cycle"], e["pred"], color=BLUE, lw=2, label="Prediction")
        ax.plot(e["cycle"], e["RUL"], color=INK, lw=1.5, ls="--", label="True RUL")
        ax.set_title(f"Engine {u}: {hit:.0%} of flights inside the band", fontsize=10,
                     color=INK, loc="left")
        ax.set_xlabel("Flight cycle", color=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED)
    axes[0].set_ylabel("Remaining useful life (cycles)", color=MUTED)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle(f"{method}, calibrated on engines {pair}", fontsize=11, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("folder", help="folder holding intervals.parquet")
    p.add_argument("--out", default="docs/figures")
    p.add_argument("--pair", help="calibration pair as written in the file, e.g. '(2, 5)'")
    p.add_argument("--methods", nargs="+", default=["cnn_split", "cnn_mondrian_rul"])
    args = p.parse_args(argv)

    iv = pd.read_parquet(Path(args.folder) / "intervals.parquet")
    pair = args.pair or sorted(iv["pair"].unique())[0]
    for method in args.methods:
        path = Path(args.out) / f"fan_{method}.png"
        fan_plot(iv, method, pair, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
