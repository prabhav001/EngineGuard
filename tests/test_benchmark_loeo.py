import yaml

from engineguard.benchmark import main


def test_loeo_folds_and_per_engine_table(h5_path, tmp_path):
    cfg = yaml.safe_load(open("configs/benchmark.yaml"))
    assert cfg["cv"]["folds"] == "loeo"
    cfg_path = tmp_path / "bench.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    main(["--config", str(cfg_path), "--data", str(h5_path), "--models", "cycle_only,lightgbm",
          "--seeds", "1", "--no-mlflow", "--any-units", "--out", str(tmp_path)])
    md = (tmp_path / "summary_cv.md").read_text()
    assert "engine 2" in md and "engine 10" in md
    runs = (tmp_path / "runs_cv.csv").read_text()
    assert runs.count("cv") == 2 * 3  # 2 models x 3 synthetic dev engines


def test_models_accepts_commas_and_spaces(h5_path, tmp_path):
    common = ["--data", str(h5_path), "--seeds", "1", "--no-mlflow", "--any-units"]
    a = main(common + ["--models", "cycle_only,ridge", "--out", str(tmp_path / "a")])
    b = main(common + ["--models", "cycle_only", "ridge", "--out", str(tmp_path / "b")])
    assert set(a["model"]) == set(b["model"]) == {"cycle_only", "ridge"}
