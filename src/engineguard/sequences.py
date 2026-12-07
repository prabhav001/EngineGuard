"""Raw-sequence inputs for the deep models: windows of consecutive readings inside one flight.

A window never crosses a flight (cycle) or an engine boundary, and it ends at a
reading the model is allowed to see, so every prediction is causal. Window ends
are anchored to the *end* of each flight, so the last window of every flight
(the moment a maintenance decision would be made) is always present.

Windows are not materialised: ``SequenceSet`` keeps one scaled array of rows and
the row index where each window ends, and gathers batches on demand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Scaler:
    """Per-channel z-score fitted on training engines only."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Scaler:
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std < 1e-8] = 1.0
        return cls(mean.astype(np.float32), std.astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


@dataclass
class SequenceSet:
    x: np.ndarray      # [rows, channels], scaled
    y: np.ndarray      # [rows] RUL
    unit: np.ndarray   # [rows]
    cycle: np.ndarray  # [rows]
    ends: np.ndarray   # [windows] row index of each window's last reading
    length: int

    def __len__(self) -> int:
        return len(self.ends)

    def batch(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Windows ``idx`` as [B, length, channels] and their RUL labels [B]."""
        rows = self.ends[idx][:, None] + np.arange(-self.length + 1, 1)
        return self.x[rows], self.y[self.ends[idx]]

    def window_meta(self) -> pd.DataFrame:
        """unit, cycle and RUL of every window, aligned with predictions."""
        e = self.ends
        return pd.DataFrame({"unit": self.unit[e], "cycle": self.cycle[e], "RUL": self.y[e]})


def window_ends(unit: np.ndarray, cycle: np.ndarray, length: int, stride: int) -> np.ndarray:
    """Row indices where windows end: inside one (unit, cycle) run, every ``stride``-th
    reading counted back from the flight's last reading. Flights shorter than
    ``length`` contribute nothing."""
    change = np.r_[True, (unit[1:] != unit[:-1]) | (cycle[1:] != cycle[:-1])]
    starts = np.flatnonzero(change)
    stops = np.r_[starts[1:], len(unit)]
    parts = [np.arange(t - 1, s + length - 2, -stride)[::-1]
             for s, t in zip(starts, stops, strict=True)]
    parts = [p for p in parts if len(p)]
    return np.concatenate(parts).astype(np.int64) if parts else np.empty(0, np.int64)


def build_sequences(
    df: pd.DataFrame,
    cols: list[str],
    length: int,
    stride: int,
    scaler: Scaler | None = None,
) -> tuple[SequenceSet, Scaler]:
    """Scale ``cols`` (fitting the scaler if none is given) and index the windows.

    ``df`` must be in time order within each unit, as ``load_split`` returns it.
    """
    raw = df[cols].to_numpy(np.float32)
    scaler = scaler or Scaler.fit(raw)
    unit = df["unit"].to_numpy()
    cycle = df["cycle"].to_numpy()
    ends = window_ends(unit, cycle, length, stride)
    seq = SequenceSet(
        x=scaler.transform(raw),
        y=df["RUL"].to_numpy(np.float32),
        unit=unit,
        cycle=cycle,
        ends=ends,
        length=length,
    )
    return seq, scaler


def to_cycles(meta: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """Average window predictions into one prediction per (unit, cycle)."""
    out = meta.assign(pred=pred).groupby(["unit", "cycle"], as_index=False)
    return out.agg(RUL=("RUL", "first"), pred=("pred", "mean"))
