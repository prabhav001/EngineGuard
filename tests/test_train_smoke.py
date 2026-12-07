import json
import math

from engineguard.train import main


def test_smoke_training(h5_path, tmp_path):
    result = main([
        "--config", "configs/gbm.yaml", "--data", str(h5_path), "--final",
        "--no-mlflow", "--any-units", "--out", str(tmp_path),
    ])
    assert all(math.isfinite(v) for v in result.values())
    assert (tmp_path / "gbm.joblib").exists()
    assert json.loads((tmp_path / "metrics.json").read_text())["test_rmse"] > 0
