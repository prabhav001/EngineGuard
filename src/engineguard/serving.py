"""Everything needed to answer one prediction request, in one file.

A **bundle** is a dict saved with ``torch.save``. It holds the trained network, the scaler
fitted on training engines, the 90% band half-width from conformal calibration, the sensor
ranges seen in training and the reference distribution used for drift checks. The API loads
this single artifact, so a model can never be served with another model's scaler or band.

``Predictor`` turns one flight's readings into ``RUL +/- band``. It reuses the training code
(``build_sequences``, the same window rule, the same ``predict``), so serving cannot drift
away from how the model was evaluated.
"""

from __future__ import annotations

from pathlib import Path

import mlflow.pyfunc
import numpy as np
import pandas as pd

from engineguard.sequences import Scaler, build_sequences

EVAL_STRIDE = 5  # same as sequence.eval_stride in the benchmark: windows every 5th reading


class InputError(ValueError):
    """The request cannot be scored; the message says why (the API returns it as a 422)."""


class Predictor:
    def __init__(self, bundle: dict):
        import torch

        from engineguard.models.deep import build

        self.bundle = bundle
        self.columns: list[str] = list(bundle["columns"])
        self.length: int = int(bundle["length"])
        self.y_scale: float = float(bundle["y_scale"])
        self.band: float = float(bundle["band"])
        self.confidence: float = float(bundle["confidence"])
        self.ranges: dict = bundle["ranges"]
        self.meta: dict = bundle.get("meta", {})
        self.scaler = Scaler(np.asarray(bundle["scaler"]["mean"], np.float32),
                             np.asarray(bundle["scaler"]["std"], np.float32))
        self.model = build(bundle["arch"], len(self.columns), self.length, **bundle["hparams"])
        self.model.load_state_dict(bundle["state_dict"])
        self.model.eval()
        self._torch = torch

    @classmethod
    def load(cls, path: str | Path) -> Predictor:
        import torch

        # the bundle holds numpy arrays and our own dicts, so it needs full unpickling:
        # only load bundles this project wrote
        return cls(torch.load(path, map_location="cpu", weights_only=False))

    def check(self, readings: np.ndarray) -> None:
        """Raise ``InputError`` unless ``readings`` is a usable (n, channels) array."""
        if readings.ndim != 2 or readings.shape[1] != len(self.columns):
            raise InputError(f"each reading needs {len(self.columns)} values, in the order "
                             f"{self.columns}; got an array of shape {list(readings.shape)}")
        if len(readings) < self.length:
            raise InputError(f"need at least {self.length} readings from the flight, "
                             f"got {len(readings)}")
        if not np.isfinite(readings).all():
            raise InputError("readings contain NaN or infinite values")
        low = np.array([self.ranges[c][0] for c in self.columns])
        high = np.array([self.ranges[c][1] for c in self.columns])
        bad = [self.columns[i] for i in np.flatnonzero(
            ((readings < low) | (readings > high)).any(axis=0))]
        if bad:
            raise InputError(f"values outside the range seen in training for: {bad}")

    def predict(self, readings: np.ndarray) -> dict:
        """RUL and its 90% band for one flight (rows in time order, columns as ``columns``)."""
        from engineguard.models.trainer import predict

        readings = np.asarray(readings, dtype=np.float64)
        self.check(readings)
        df = pd.DataFrame(readings, columns=self.columns).assign(unit=1, cycle=1, RUL=0.0)
        seq, _ = build_sequences(df, self.columns, self.length, EVAL_STRIDE, self.scaler)
        windows = predict(self.model, seq, batch_size=256, y_scale=self.y_scale,
                          device=self._torch.device("cpu"))
        rul = float(np.mean(windows))
        return {"rul": rul, "lower": max(rul - self.band, 0.0), "upper": rul + self.band,
                "n_windows": int(len(windows))}


class RulModel(mlflow.pyfunc.PythonModel):
    """MLflow wrapper: ``load_context`` reads the bundle, ``predict`` scores one flight.

    Input: a DataFrame, one row per reading, one column per channel (any column order).
    Output: a one-row DataFrame with rul, lower, upper, n_windows.
    """

    def load_context(self, context):
        self.predictor = Predictor.load(context.artifacts["bundle"])

    def predict(self, context, model_input, params=None):
        readings = model_input[self.predictor.columns].to_numpy()
        return pd.DataFrame([self.predictor.predict(readings)])
