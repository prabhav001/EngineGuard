import numpy as np
import pandas as pd

from engineguard.sequences import Scaler, build_sequences, to_cycles, window_ends


def _frame():
    # unit 1: cycle 1 has 7 rows, cycle 2 has 3 rows; unit 2: cycle 1 has 6 rows
    unit = np.array([1] * 10 + [2] * 6)
    cycle = np.array([1] * 7 + [2] * 3 + [1] * 6)
    return pd.DataFrame({"unit": unit, "cycle": cycle, "a": np.arange(16.0),
                         "b": np.arange(16.0) * 2, "RUL": np.r_[[5] * 7, [4] * 3, [9] * 6]})


def test_windows_stay_inside_one_flight_and_include_its_end():
    df = _frame()
    ends = window_ends(df["unit"].to_numpy(), df["cycle"].to_numpy(), length=4, stride=2)
    # unit 1 cycle 1 (rows 0-6): ends 4, 6; cycle 2 (rows 7-9) is too short; unit 2 (10-15): 13, 15
    assert ends.tolist() == [4, 6, 13, 15]
    for e in ends:
        rows = df.iloc[e - 3:e + 1]
        assert rows["unit"].nunique() == 1 and rows["cycle"].nunique() == 1


def test_batch_shapes_and_causality():
    seq, scaler = build_sequences(_frame(), ["a", "b"], length=4, stride=1)
    x, y = seq.batch(np.arange(len(seq)))
    assert x.shape == (len(seq), 4, 2) and y.shape == (len(seq),)
    # the last reading of each window is the window's end row
    raw_last = scaler.mean + x[:, -1, :] * scaler.std
    assert np.allclose(raw_last[:, 0], seq.ends)


def test_scaler_fit_on_train_only_and_constant_columns():
    s = Scaler.fit(np.array([[1.0, 3.0], [3.0, 3.0]], dtype=np.float32))
    assert np.allclose(s.transform(np.array([[2.0, 3.0]], dtype=np.float32)), [[0.0, 0.0]])


def test_to_cycles_averages_windows():
    meta = pd.DataFrame({"unit": [1, 1, 1], "cycle": [3, 3, 4], "RUL": [7, 7, 6]})
    out = to_cycles(meta, np.array([6.0, 8.0, 5.0]))
    assert out["pred"].tolist() == [7.0, 5.0] and out["RUL"].tolist() == [7, 6]
