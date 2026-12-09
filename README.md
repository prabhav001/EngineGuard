# EngineGuard

Remaining-useful-life (RUL) prediction for turbofan engines on NASA's N-CMAPSS DS02 data. Each
prediction comes with a calibrated 90% interval and is served from a monitored, gated-retraining
API.

> **Status:** Steps 1 to 3 of 5 are done. Data pipeline, validation, condition-corrected
> features and evaluation harness (Step 1); a benchmark of nine models under one protocol
> (Step 2); conformal 90% intervals (Step 3). Next: the MLOps layer (MLflow registry, FastAPI,
> Docker, drift monitoring).

> **New to ML?** `docs/GUIDE.md` explains the concepts and the code from scratch, and
> `docs/DECISIONS.md` records what was decided and why.

## Quick start

```bash
# 1. install (Python 3.10+)
uv venv && source .venv/bin/activate
# uv environments have no pip: always install with `uv pip`, never plain `pip`
# (plain `pip` installs into whichever Python is first on PATH, not this .venv).
# PyTorch: CPU build below; for an NVIDIA GPU use the CUDA command from pytorch.org
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[dev,deep]"

# 2. get the data: see data/README.md, then place data/N-CMAPSS_DS02-006.h5

# 3. cross-validate on the 6 development engines
python -m engineguard.train --config configs/gbm.yaml

# 4. score the held-out engines 11, 14, 15 (do this once per model)
python -m engineguard.train --config configs/gbm.yaml --final

# 5. benchmark every model under the same protocol (CV on dev engines, then test once)
python -m engineguard.benchmark --config configs/benchmark.yaml
python -m engineguard.benchmark --config configs/benchmark.yaml --final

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

## Benchmark protocol

`engineguard.benchmark` trains every model in `configs/benchmark.yaml` the same way:

| Family | Models | Input |
| --- | --- | --- |
| Baselines | `cycle_only` (flight count, no sensors), `ridge`, `lightgbm` | Step 1 per-flight features |
| Sequence | `mlp`, `cnn`, `bilstm`, `dilated_glu`, `transformer` | Windows of 50 raw readings inside one flight |
| Physics-informed | `cnn_residual` | The same windows, condition-corrected |

- Same split, same seeds (3), same scoring rows for every model.
- Main metric: RMSE per flight cycle on cycles after the 10-flight reference period, the moment
  a maintenance decision is made. Window-level RMSE is reported too, for comparison with papers.
- On the test engines: a 95% CI from resampling whole engines, and a paired CI of each model's
  RMSE gap to the best one. A gap whose interval includes 0 is not a real difference.
- Cost columns: trainable parameters, training time, single-prediction CPU latency.

## Results

Nine models, 3 seeds each. CV is leave-one-engine-out on the 6 development engines; test is
engines 11, 14, 15, scored once. Full tables: `results/combined/`.

| Model | CV RMSE (cycles) | Test RMSE (95% CI) | Gap to best (95% CI) | Test NASA score |
| --- | --- | --- | --- | --- |
| transformer | 6.48 | 5.14 (2.39 to 7.89) | best | 93 |
| dilated_glu | 6.32 | 5.20 (2.36 to 7.77) | -0.11 to +0.35 | 93 |
| cnn | 6.28 | 5.25 (2.45 to 7.80) | -0.09 to +0.41 | 95 |
| mlp | 6.26 | 5.25 (2.81 to 7.74) | -0.14 to +0.42 | 97 |
| bilstm | 6.27 | 5.30 (2.32 to 7.94) | -0.07 to +0.45 | 96 |
| lightgbm | 6.12 | 8.32 (5.40 to 10.40) | +0.93 to +8.01 | 209 |
| cnn_residual | 5.75 | 8.74 (5.16 to 11.03) | +0.95 to +8.64 | 234 |
| cycle_only | 10.77 | 9.77 (2.08 to 15.77) | -2.13 to +7.88 | 274 |
| ridge | 11.39 | 10.13 (9.52 to 11.45) | +3.57 to +7.22 | 254 |

- The top five are statistically tied: every gap interval includes 0.
- `lightgbm` and `cnn_residual` use the condition-corrected features and both fail on
  engine 15 (RMSE 10.4 and 11.0, against about 2.4 for the raw-window models).
- `cnn_residual` was best in CV and second worst on test, so CV rank alone is not a safe
  guide. Three test engines is a small sample, hence the wide intervals.

Published DS02 results use different windowing, sampling and RMSE units, so they are listed
separately with each paper's protocol (`docs/LITERATURE.md`) rather than mixed into this table.

## Prediction intervals

90% conformal intervals (MAPIE) around the `cnn`, fitted on 4 development engines and calibrated
on 2, repeated over all 15 pairs, scored on test engines 11, 14, 15. Tables in
`results/conformal/`.

| Method | Coverage (target 90%) | Range over 15 pairs | Mean width (cycles) |
| --- | --- | --- | --- |
| `cnn_split` (fixed width) | 92.7% | 80.2% to 98.3% | 21.6 |
| `cnn_mondrian_rul` (width by predicted RUL) | 86.6% | 70.3% to 100.0% | 16.3 |
| `lgbm_split` | 83.8% | 68.6% to 99.4% | 22.3 |
| `lgbm_cqr` | 70.7% | 28.5% to 98.3% | 22.8 |

![Fan plot: true RUL, prediction and 90% band per test engine](docs/figures/fan_cnn_split.png)

- Where the guarantee fails: engine 11 (82% for `cnn_split`) is worst, not the engines with
  different flight classes (14: 94%, 15: 99.8%). A fixed band covers 100% near failure but only
  81% when RUL is 40 or more.
- A per-flight-class fix is impossible here: all six development engines are class 3.
- Grouping by predicted RUL makes the band adaptive (6 cycles near failure, 29 early) but
  coverage falls under the target. Details in `docs/DECISIONS.md`.

## Serving and drift monitoring

`python -m engineguard.registry` trains the `cnn`, calibrates its 90% band on two engines and
registers it as `engineguard-rul` with the alias `champion` in MLflow. `uvicorn
engineguard.api:app` serves that alias: `POST /predict` (RUL, 90% band, drift status),
`GET /health`, `GET /model`, `GET /metrics`. Readings outside the training range get a 422.

Drift is checked per engine with PSI on the four flight conditions, with an alarm line
calibrated on development engines only. On the test engines it fires on 14 and 15 (flight
classes 1 and 2) and stays quiet on 11 (class 3, like training), yet the interval coverage
is *worst* on 11:

![Drift versus coverage per test engine](docs/figures/drift_vs_coverage.png)

Drift says the inputs look unusual; it did not predict where the intervals fail. Details and a
mistake we caught along the way are in `docs/DECISIONS.md`.

## Gated retraining

`python -m engineguard.retrain` trains a challenger and promotes it only if it passes four gates
(accuracy, safety, calibration, contract) against the champion on flights neither trained on.
Both outcomes are in `results/retrain/`:

| Challenger | Result | Why |
| --- | --- | --- |
| Under-trained (1 epoch) | Rejected | NASA score 125 against the champion's 105 |
| Same recipe, new seed | Accepted, became v3 | RMSE 7.07 vs 7.06, all gates passed |

Two gates were loosened after retraining with four seeds showed their scores move by about 5% on
their own; the reasoning is in `docs/DECISIONS.md`.

## Run it in containers

```bash
python -m engineguard.registry --no-register     # writes artifacts/champion.pt (needs the data)
docker compose up --build                        # MLflow, registration, then the API on :8000
curl http://localhost:8000/health
```

Not yet verified on a machine with Docker: the image has never been built here, so its size (the
build guide targets under 1 GB) is unmeasured. CI builds it and checks `/health` on every push.

## Layout

```text
configs/            experiment configs (YAML)
data/               gitignored; download instructions in data/README.md
src/engineguard/    data, validate, features, sequences, evaluate, train, benchmark, synthetic
  models/           gbm, tabular (baselines), deep (sequence models), trainer
tests/              unit tests, leakage and causality tests, smoke runs on synthetic data
results/            gitignored; benchmark tables, predictions and trained models
```
