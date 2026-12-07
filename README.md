# EngineGuard

Remaining-useful-life (RUL) prediction for turbofan engines on NASA's N-CMAPSS DS02 data. Each
prediction comes with a calibrated 90% interval and is served from a monitored, gated-retraining
API.

> **Status:** Week 1 of 4. The data pipeline, validation, condition-corrected features, LightGBM
> baseline and evaluation harness are done. Next: 1D-CNN, conformal intervals (MAPIE), and the
> MLOps layer (MLflow registry, FastAPI, Docker, drift monitoring).

## Quick start

```bash
# 1. install (Python 3.10+)
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# 2. get the data: see data/README.md, then place data/N-CMAPSS_DS02-006.h5

# 3. cross-validate on the 6 development engines
python -m engineguard.train --config configs/gbm.yaml

# 4. score the held-out engines 11, 14, 15 (do this once per model)
python -m engineguard.train --config configs/gbm.yaml --final

# browse runs
mlflow ui
```

No data yet? Run the whole pipeline on a tiny synthetic file:

```bash
python -m engineguard.synthetic data/synthetic.h5
python -m engineguard.train --data data/synthetic.h5 --any-units --no-mlflow --final
```

## Design decisions

- **Split by engine, never by row.** Development engines 2, 5, 10, 16, 18, 20; test engines 11,
  14, 15. Cross-validation is leave-one-engine-out.
- **Causal features.** A prediction at cycle t uses only cycles up to t. `tests/test_features.py`
  tampers with an engine's future and asserts its past features do not change.
- **Condition-corrected residuals.** Raw sensors mostly track altitude and throttle. Each engine's
  first 10 flights fit a healthy reference model from flight conditions to sensors; features
  are the residuals, summarised per flight with rolling means and slopes.
- **No ground-truth leakage.** Health parameters (`T`), the health-state flag (`hs`) and virtual
  sensors are never inputs.

## Results

_Filled in after running on the real data._

| Model | CV RMSE (cycles) | Test RMSE (95% CI) | Test NASA score | 90% interval coverage |
| --- | --- | --- | --- | --- |
| LightGBM, residual features | | | | |

## Layout

```text
configs/            experiment configs (YAML)
data/               gitignored; download instructions in data/README.md
src/engineguard/    data, validate, features, evaluate, models/, train, synthetic
tests/              unit tests, leakage test, smoke training on synthetic data
```
