from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from engineguard.api import create_app  # noqa: E402
from engineguard.registry import build_bundle  # noqa: E402
from engineguard.serving import Predictor  # noqa: E402


@pytest.fixture(scope="module")
def predictor(h5_path):
    import torch

    cfg = yaml.safe_load(open("configs/benchmark.yaml"))
    cfg["data"]["every"] = 1               # synthetic flights are only 60 rows long
    seq = dict(cfg["sequence"], length=20, epochs=1, windows_per_epoch=512, batch_size=64)
    bundle = build_bundle(cfg, seq, "cnn", str(h5_path), 42, torch.device("cpu"), any_units=True,
                          fit_units=(2, 5), calib_units=(10,))
    return Predictor(bundle)


@pytest.fixture
def flight(predictor):
    """A plausible flight: readings from the middle of each channel's allowed range."""
    mid = np.array([np.mean(predictor.ranges[c]) for c in predictor.columns])
    rng = np.random.default_rng(0)
    return (mid + rng.normal(0, 0.01, (predictor.length + 10, len(mid)))).tolist()


@pytest.fixture
def client(predictor):
    with TestClient(create_app(predictor, "test-version")) as c:
        yield c


def test_bundle_records_band_ranges_and_reference(predictor):
    assert predictor.band > 0
    assert set(predictor.ranges) == set(predictor.columns)
    assert all(lo < hi for lo, hi in predictor.ranges.values())
    assert {"test_rmse", "test_coverage", "git_commit", "data_sha256"} <= set(predictor.meta)
    assert predictor.bundle["drift_reference"]


def test_predict_returns_a_band_around_the_estimate(client, flight):
    r = client.post("/predict", json={"engine_id": 7, "cycle": 12, "readings": flight})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["lower"] <= b["rul"] <= b["upper"] or b["lower"] == 0.0
    assert b["upper"] - b["rul"] == pytest.approx(client.get("/model").json()["band_half_width"])
    assert b["model_version"] == "test-version" and b["n_windows"] >= 1


def test_out_of_range_sensor_is_a_422_that_names_the_channel(client, predictor, flight):
    flight[0][1] = 1e9
    r = client.post("/predict", json={"engine_id": 7, "cycle": 12, "readings": flight})
    assert r.status_code == 422
    assert predictor.columns[1] in r.json()["detail"]


def test_too_few_readings_and_wrong_width_are_422(client, predictor, flight):
    short = client.post("/predict", json={"engine_id": 1, "cycle": 1,
                                          "readings": flight[:predictor.length - 1]})
    assert short.status_code == 422 and "at least" in short.json()["detail"]
    narrow = client.post("/predict", json={"engine_id": 1, "cycle": 1,
                                           "readings": [row[:-1] for row in flight]})
    assert narrow.status_code == 422


def test_health_model_and_metrics(client, flight):
    assert client.get("/health").json() == {"status": "ok", "model_version": "test-version"}
    info = client.get("/model").json()
    assert info["columns"] and info["window_length"] == 20 and info["confidence"] == 0.9
    client.post("/predict", json={"engine_id": 1, "cycle": 1, "readings": flight})
    client.post("/predict", json={"engine_id": 1, "cycle": 1, "readings": []})
    text = client.get("/metrics").text
    assert "engineguard_predict_requests_total 1" in text
    assert "engineguard_predict_rejected_total 1" in text


def test_predict_reports_drift_status_and_counts_a_repeated_flight_once(client, predictor, flight):
    first = client.post("/predict", json={"engine_id": 3, "cycle": 1, "readings": flight}).json()
    assert first["drift"]["flights_seen"] == 1 and first["drift"]["flag"] is False
    assert first["drift"]["max_psi"] is None and first["drift"]["threshold"] > 0
    again = client.post("/predict", json={"engine_id": 3, "cycle": 1, "readings": flight}).json()
    assert again["drift"]["flights_seen"] == 1
    nxt = client.post("/predict", json={"engine_id": 3, "cycle": 2, "readings": flight}).json()
    assert nxt["drift"]["flights_seen"] == 2
    assert "engineguard_drift_alerts_total" in client.get("/metrics").text


def test_smoke_test_gate_passes_for_a_working_model_and_fails_for_a_broken_one(predictor, flight):
    from engineguard.retrain import smoke_test

    ok, note = smoke_test(predictor, np.asarray(flight))
    assert ok and "passed" in note
    bad, note = smoke_test(predictor, np.asarray(flight)[:, :-1])   # wrong number of channels
    assert not bad and "failed" in note


def test_registry_can_register_an_existing_bundle_and_move_the_champion_alias(
        predictor, tmp_path, monkeypatch):
    import mlflow
    import torch
    from mlflow import MlflowClient

    from engineguard import registry

    monkeypatch.chdir(tmp_path)                       # keeps mlruns/ out of the repo
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    bundle_path = tmp_path / "champion.pt"
    torch.save(predictor.bundle, bundle_path)
    cfg = yaml.safe_load(open(Path(__file__).parents[1] / "configs" / "smoke.yaml"))
    (tmp_path / "smoke.yaml").write_text(yaml.safe_dump(cfg))
    registry.main(["--config", str(tmp_path / "smoke.yaml"), "--from-bundle", str(bundle_path)])
    registry.main(["--config", str(tmp_path / "smoke.yaml"), "--from-bundle", str(bundle_path)])
    mv = MlflowClient().get_model_version_by_alias(registry.MODEL_NAME, "champion")
    assert int(mv.version) == 2                        # the alias moved to the newest version
    model = mlflow.pyfunc.load_model(f"models:/{registry.MODEL_NAME}@champion")
    assert model.unwrap_python_model().predictor.columns == predictor.columns
