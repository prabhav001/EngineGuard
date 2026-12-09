import pytest
import yaml

optuna = pytest.importorskip("optuna")

from engineguard.benchmark import make_splits, run_deep  # noqa: E402
from engineguard.tune import best_spec, suggest  # noqa: E402

PARAMS = {
    "cnn": {"lr": 1e-3, "weight_decay": 1e-4, "filters": 16, "kernel": 5, "layers": 3, "fc": 128,
            "dropout": 0.2},
    "transformer": {"lr": 1e-3, "weight_decay": 1e-4, "d_model": 64, "heads": 4, "layers": 2,
                    "dropout": 0.1},
    "lightgbm": {"num_leaves": 15, "learning_rate": 0.05, "n_estimators": 100,
                 "min_child_samples": 10, "subsample": 0.8, "colsample_bytree": 0.8,
                 "reg_lambda": 1.0},
}


@pytest.mark.parametrize("name", PARAMS)
def test_best_spec_rebuilds_exactly_what_a_trial_would_have_used(name):
    params = PARAMS[name]
    assert best_spec(name, params) == suggest(optuna.trial.FixedTrial(params), name)


def test_search_spaces_only_produce_models_that_build():
    from engineguard.models.deep import build

    for name in ("cnn", "transformer"):
        spec = best_spec(name, PARAMS[name])
        hp = {k: v for k, v in spec.items() if k not in ("family", "arch", "lr", "weight_decay")}
        model = build(spec["arch"], 18, 50, **hp)
        assert sum(p.numel() for p in model.parameters()) > 0


def test_a_model_spec_can_carry_its_own_learning_rate(h5_path):
    pytest.importorskip("torch")
    import torch

    cfg = yaml.safe_load(open("configs/smoke.yaml"))
    split = make_splits(str(h5_path), cfg, final=False, any_units=True)[0]
    spec = {"family": "deep", "arch": "cnn", "lr": 5e-3, "weight_decay": 1e-3, "filters": 8,
            "kernel": 3, "layers": 2, "fc": 32, "dropout": 0.0}
    cycles, _, bundle = run_deep(spec, 42, split, cfg["sequence"], torch.device("cpu"), log=None)
    assert len(cycles) > 0
    assert "lr" not in bundle["hparams"] and "weight_decay" not in bundle["hparams"]
