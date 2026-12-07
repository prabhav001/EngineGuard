import math

import pytest
import yaml

pytest.importorskip("torch")

from engineguard.benchmark import main  # noqa: E402


def test_benchmark_cv_and_final(h5_path, tmp_path):
    cfg = yaml.safe_load(open("configs/benchmark.yaml"))
    cfg["data"]["every"] = 1               # synthetic flights are only 60 rows long
    cfg["cv"]["folds"] = [[2], [5], [10]]
    cfg["sequence"].update(length=20, epochs=1, windows_per_epoch=512, batch_size=64,
                           eval_stride=5, device="cpu")
    cfg_path = tmp_path / "bench.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    common = ["--config", str(cfg_path), "--data", str(h5_path), "--seeds", "2",
              "--no-mlflow", "--any-units"]

    cv = main(common + ["--out", str(tmp_path / "cv")])
    assert set(cv["model"]) == set(cfg["models"])
    assert all(math.isfinite(v) for v in cv["cycle_rmse"])

    final = main(common + ["--final", "--models", "cycle_only,lightgbm,cnn",
                           "--out", str(tmp_path / "final")])
    assert {"ci_lo", "ci_hi", "delta_lo"} <= set(final.columns)
    assert (tmp_path / "final" / "summary_test.md").exists()
    assert (tmp_path / "final" / "models" / "cnn_seed42.pt").exists()
