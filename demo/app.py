"""EngineGuard demo: replay a held-out engine flight by flight.

    streamlit run demo/app.py

Uses the same Predictor and DriftMonitor as the API, on the three test engines (11, 14, 15) that
the model never saw. The true remaining life is known because the data is a simulation; in real
use it would not be.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _src in (HERE / "src", HERE.parent / "src"):    # assembled Space, or running from the repo
    if _src.exists():
        sys.path.insert(0, str(_src))
        break

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from engineguard.drift import DriftMonitor  # noqa: E402
from engineguard.serving import InputError, Predictor  # noqa: E402

INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
ENGINES = {11: "flight class 3 (like the training engines)",
           14: "flight class 1 (unfamiliar profile)",
           15: "flight class 2 (unfamiliar profile)"}


@st.cache_resource
def load_model() -> Predictor:
    return Predictor.load(HERE / "champion.pt")


@st.cache_data
def replay(unit: int) -> pd.DataFrame:
    """Score every flight of one engine in order, with the drift monitor running alongside."""
    pred, data = load_model(), np.load(HERE / "replay.npz")
    n_ref = int(pred.meta.get("n_ref", 10))
    drift = DriftMonitor(pred.bundle["drift_reference"],
                         threshold=float(pred.bundle.get("drift_threshold", 0.2)))
    cols = list(data["columns"])
    mask = data["unit"] == unit
    readings, cycle, rul = data["readings"][mask], data["cycle"][mask], data["rul"][mask]
    rows = []
    for c in np.unique(cycle):
        if c <= n_ref:                       # the reference period is not scored
            continue
        flight = readings[cycle == c].astype(float)
        true = float(rul[cycle == c][0])
        try:
            out = pred.predict(flight)
        except InputError as e:
            rows.append({"cycle": int(c), "true": true, "error": str(e)})
            continue
        means = dict(zip(cols, flight.mean(axis=0), strict=True))
        status = drift.update(unit, {k: means[k] for k in drift.columns})
        rows.append({"cycle": int(c), "true": true, "prediction": out["rul"],
                     "lower": out["lower"], "upper": out["upper"],
                     "drift": status["flag"], "psi": status["max_psi"],
                     "flights_seen": status["flights_seen"], "drifted": status["drifted"]})
    return pd.DataFrame(rows)


def chart(df: pd.DataFrame, upto: int) -> plt.Figure:
    d = df[df["cycle"] <= upto].dropna(subset=["prediction"])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.fill_between(d["cycle"], d["lower"], d["upper"], color=BLUE, alpha=0.2, lw=0,
                    label="90% band")
    ax.plot(d["cycle"], d["prediction"], color=BLUE, lw=2, label="Prediction")
    ax.plot(d["cycle"], d["true"], color=INK, lw=1.5, ls="--", label="True RUL")
    ax.set_xlim(df["cycle"].min(), df["cycle"].max())
    ax.set_ylim(0, max(df["true"].max(), df["upper"].max()) * 1.05)
    ax.set_xlabel("Flight cycle", color=MUTED)
    ax.set_ylabel("Remaining useful life (cycles)", color=MUTED)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(page_title="EngineGuard demo", page_icon=None)
    st.title("EngineGuard")
    st.write("Predicts how many flights a turbofan engine has left, with a 90% band and a "
             "warning when its flights look unlike the training data. Pick a held-out engine "
             "and step through its life.")

    pred = load_model()
    unit = st.selectbox("Engine", list(ENGINES), index=1,
                        format_func=lambda u: f"Engine {u}: {ENGINES[u]}")
    df = replay(unit)
    cycles = df["cycle"].tolist()
    cycle = st.select_slider("Flight cycle", options=cycles, value=cycles[len(cycles) // 3])
    row = df[df["cycle"] == cycle].iloc[0]

    if "error" in row and isinstance(row["error"], str):
        st.error(f"This flight was rejected by the input checks: {row['error']}")
    else:
        inside = row["lower"] <= row["true"] <= row["upper"]
        a, b, c = st.columns(3)
        a.metric("Predicted RUL", f"{row['prediction']:.0f} cycles",
                 f"band {row['lower']:.0f} to {row['upper']:.0f}", delta_color="off")
        b.metric("True RUL", f"{row['true']:.0f} cycles",
                 "inside the band" if inside else "outside the band", delta_color="off")
        if row["psi"] is None or pd.isna(row["psi"]):
            c.metric("Drift", "collecting", f"{int(row['flights_seen'])} flights so far",
                     delta_color="off")
        else:
            c.metric("Drift", "ALARM" if row["drift"] else "normal",
                     f"PSI {row['psi']:.2f} (alarm above "
                     f"{pred.bundle.get('drift_threshold', 0.2):.2f})", delta_color="off")
        st.pyplot(chart(df, cycle))
        scored = df[df["cycle"] <= cycle].dropna(subset=["prediction"])
        hit = ((scored["true"] >= scored["lower"]) & (scored["true"] <= scored["upper"])).mean()
        st.caption(f"Up to this flight the true RUL was inside the band on {hit:.0%} of flights "
                   "(target 90%).")

    rows = []
    for u in ENGINES:
        d = replay(u).dropna(subset=["prediction"])
        hit = ((d["true"] >= d["lower"]) & (d["true"] <= d["upper"])).mean()
        rows.append({"Engine": u, "Flights scored": len(d),
                     "Inside the 90% band": f"{hit:.0%}",
                     "Drift alarm on": f"{d['drift'].mean():.0%} of flights"})
    with st.expander("How to read this, and what to be careful about"):
        st.markdown(
            f"""
- The model (a small convolutional network, {pred.meta.get('params', 0):,} parameters) was
  trained on engines 2, 5, 10 and 16 and never saw these three engines.
- **The band** is split conformal prediction: plus or minus {pred.band:.1f} cycles, set from
  errors on two other engines. It aims for 90% coverage *on average*, not for every engine.
- **Drift** compares the engine's recent flight conditions with the training flights. Compare the
  two right-hand columns below: drift is a warning about inputs, and it does not reliably predict
  where the band misses.
- Here the true RUL is known because the data is simulated. In real use it only becomes known
  after the engine fails or is torn down.
- Details: `docs/DECISIONS.md` in the repository.
""")
        st.dataframe(pd.DataFrame(rows), hide_index=True)


main()
