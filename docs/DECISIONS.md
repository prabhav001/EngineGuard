# Decisions and run log

A diary of what we decided and why, in plain language. Newest at the bottom. New to the terms
(RMSE, cross-validation, seeds, ...)? Read `docs/GUIDE.md` first; it explains each one.

## Design choices made earlier (also in the README)

| Decision | Why |
| --- | --- |
| **Split by engine, not by row** | Rows from one engine look alike. Mixing them across training and testing lets a model memorise an engine and look better than it is. Splitting by engine tests whether it works on an engine it has never seen. |
| **Dev engines 2, 5, 10, 16, 18, 20; test engines 11, 14, 15** | Dev engines are for building and comparing models. Test engines are a final exam. |
| **Leave-one-engine-out cross-validation** | Train on 5 dev engines, score the 6th, and rotate. It compares models fairly without touching the test engines. |
| **Causal features** | A prediction at flight *t* uses only flights up to *t*, because a real system can't see the future. A unit test enforces this. |
| **No ground-truth inputs** (`T`, `hs`, virtual sensors) | A real engine can't report them. Using them is *leakage*: great scores, useless model. |
| **Main metric: RMSE per flight, after the first 10 flights** | One prediction at the end of each flight is the moment a maintenance decision is made. The first 10 flights are the healthy reference period used to correct the sensors, so they aren't scored. |

## 2026-12-09: the deep-model benchmark

### What we ran

Six neural-network models (`cnn`, `transformer`, `mlp`, `bilstm`, `dilated_glu`, `cnn_residual`),
each trained three times with different **seeds** (42, 43, 44). Two stages:

1. **Cross-validation** on the 6 dev engines, rotating which one is held out.
2. **Final test** on engines 11, 14, 15, scored once.

The three simple "tabular" baselines (`cycle_only`, `ridge`, `lightgbm`) were run earlier and
live in `results/baselines`, so they were not rerun.

### Decisions along the way

- **Baselines and deep models run separately.** The baselines were already done, and rerunning
  them would only repeat the same numbers.
- **A quick timing check came first.** We ran 2 models with 1 seed into `results/scratch` to
  estimate the cost of the full run. That folder is **not committed**: it holds a partial,
  1-seed run, and next to the real results it could be mistaken for one.
- **The time estimate was wrong, and the lesson is worth keeping.** We predicted about 15
  minutes from the quick check (about 4-5 seconds to train a model on one fold). The real run
  took **52 minutes**, with 25-37 seconds per fold. We don't know exactly why the
  quick check was so much faster, so **don't extrapolate training time from a small check**.
- **The test engines were scored once per model.** The first attempt at the final stage never
  started (we didn't find out why) and produced no results, so the test engines were never
  looked at before the rerun.

### Results, in plain words

**Cross-validation (practice exam)**, cycle RMSE, lower is better:

| Model | RMSE | What it means |
| --- | --- | --- |
| `cnn_residual` | 5.75 | Typically about 5.75 flights off. Best in practice. |
| `mlp`, `bilstm`, `cnn` | 6.26 to 6.28 | Almost identical. |
| `dilated_glu` | 6.32 | Same group. |
| `transformer` | 6.48 | A bit worse here. |

The `lightgbm` baseline scored 6.13, so most deep models did **not** beat a much simpler model
in cross-validation.

**Final test (real exam):**

| Model | RMSE | Gap to best (95% interval) |
| --- | --- | --- |
| `transformer` | 5.14 | best |
| `dilated_glu` | 5.20 | -0.11 to +0.35 |
| `cnn` | 5.25 | -0.09 to +0.41 |
| `mlp` | 5.25 | -0.14 to +0.42 |
| `bilstm` | 5.30 | -0.07 to +0.45 |
| `cnn_residual` | 8.74 | +0.95 to +8.64 |

How to read it:

- **The top five are tied.** Each "gap to best" interval includes 0, so the gap could be
  luck. With only three test engines, the data can't separate them. Calling `transformer` "the
  winner" would be an overreach.
- **`cnn_residual` flipped from best to worst.** It scored 5.75 in practice and 8.74 on the test
  engines, mostly because of engine 15 (RMSE 11.00 against about 2.4 for the others). We don't
  know why. One *guess* is that the condition-corrected features don't carry over to that
  engine, but we haven't tested that. The lesson is not to pick a model from the practice score
  alone.
- **Practice and exam scores differ for every model** (about 6.3 vs 5.2 for the top group). The
  test engines may just be easier. Three engines is a small sample.

### Update: baselines on the test engines, and the combined table

The three simple baselines had been scored only in cross-validation. We ran them on the test
engines (about 8 seconds) and merged everything with the new `engineguard/compare.py`, which
scores all nine models together. That makes "gap to best" a gap against the best of all nine.
Their CV predictions weren't saved here, so we reran the baseline CV (seconds); the numbers
matched the committed ones apart from `lightgbm` moving from 6.126 to 6.116.

What changed in our understanding:

- **`lightgbm` looked competitive in CV (6.12) but is clearly worse on test (8.32).** Its gap to
  the best model is +0.93 to +8.01, which excludes 0, so this one *is* a real difference.
- **Two models fail on engine 15, and both use the condition-corrected features:** `lightgbm`
  (10.4) and `cnn_residual` (11.0), against about 2.4 for the raw-window models. That pattern
  supports the earlier guess that the corrected features don't carry over to engine 15, but it
  is still a guess: we haven't tested it. A direct test is to run the raw-window CNN and the
  residual CNN on engine 15 alone and look at where the errors come from.
- **`cycle_only` scores 2.08 on engine 14**, better than every sensor model there. One engine's
  number can flatter a model, so always read the per-engine table.

### Decision: which model goes on to the next step

The build guide says: if the top models are tied, pick the simplest. Five are tied. We pick
**`cnn`**: it has the fewest parameters of the tied group (54,561 against 108,737 to 263,681),
predicts in 0.09 ms, and is the model family the dataset's own paper benchmarked. `mlp` is
faster (0.04 ms) but ignores the order of readings and has five times the parameters. This is a
judgement call and is easy to change, since the interval code in the next step wraps any model.

### Published results

Checked against the THGNN paper: see `docs/LITERATURE.md`. Short version: the numbers we had
were right, but the paper doesn't give enough protocol detail for a head-to-head comparison.

## 2026-12-09: Step 3, conformal intervals

Model wrapped: `cnn` (the pick from the previous section), plus LightGBM for comparison. One
seed (42); the spread we report is across the 15 calibration pairs of engines. Target: 90%.
Code: `src/engineguard/conformal.py`; tables in `results/conformal/`; fan plots in `docs/figures/`.

### Results (test engines 11, 14, 15)

| Method | Coverage | Range over pairs | Mean width (cycles) |
| --- | --- | --- | --- |
| `cnn_split` | 92.7% | 80.2% to 98.3% | 21.6 |
| `cnn_mondrian_rul` | 86.6% | 70.3% to 100.0% | 16.3 |
| `lgbm_split` | 83.8% | 68.6% to 99.4% | 22.3 |
| `lgbm_cqr` | 70.7% | 28.5% to 98.3% | 22.8 |

Per engine for `cnn_split`: engine 11 82.2%, engine 14 94.4%, engine 15 99.8%.
By true RUL for `cnn_split`: 100% when RUL is 0 to 20, 95.8% for 20 to 40, 80.8% for 40+.

### What we learned

- **The guide predicted failure on engines 14 and 15. We found the opposite.** Engines 14 and 15
  (different flight classes from the calibration engines) are covered well. The worst engine is
  11, which has the *same* class as every calibration engine. A likely reason: coverage follows
  how hard an engine is for the model (engine 11's cycle RMSE is 7.9; engine 15's is 2.4), not
  how different its flight profile is. This is an explanation we haven't tested.
- **A fixed-width band is wasteful near failure and too narrow early in life.** It covers 100%
  at RUL 0 to 20 but 80.8% at 40+, because early-life errors are bigger.
- **The Mondrian fix evens that out but costs overall coverage.** Grouping by predicted RUL
  makes the band 6 cycles wide near failure and 29 early on, and coverage by true-RUL group
  becomes 85%, 85% and 90%. But overall coverage drops from 92.7% to 86.6% and engine 11 falls
  to 64.5%. The trade-off is real: honest, adaptive widths, but under the 90% target.
- **The flight-class Mondrian split was tried first and abandoned.** All six development engines
  are class 3, so classes 1 and 2 have no calibration flights. See `docs/GUIDE.md`, section 8.
- **CQR did worst (70.7%).** Quantile models trained on only 4 engines don't transfer well; on
  one pair engine 11 was covered only 6% of the time. On held-out development engines, CQR also
  ranged from 29% to 97%. It's a fragile method with this little data.
- **Single-pair numbers mislead.** The coverage of one calibration pair ranges from 80% to 98%
  for `cnn_split`, which is why we ran all 15.

### Caveats

- Coverage numbers come from 172 flights on 3 engines. The conclusions about *which* engine
  fails are based on very few engines.
- One seed. Averaging the network over more seeds would change the point predictions, not the
  method.
- "Calibrated on 2 engines" is deliberately small; the real system will calibrate on all 6.

## 2026-12-09: Step 4 (part 1), registry and API

### What was built

- `registry.py` trains the serving model, calibrates its band, writes one bundle file and
  registers it in MLflow as `engineguard-rul` with the alias `champion` (now version 1).
- `serving.py` (the predictor) and `api.py` (FastAPI: `/predict`, `/health`, `/model`,
  `/metrics`). Tests: `tests/test_serving.py`.
- Checked live: the real server loaded `engineguard-rul@champion`, and four real test flights
  came back with the true RUL inside the 90% band; an out-of-range sensor returned a 422.

### Decisions

- **Fit on engines 2, 5, 10, 16; calibrate on 18 and 20.** Fixed before looking at any test
  score, so the serving model's calibration wasn't chosen by peeking. The choice is otherwise
  arbitrary. The band is 29.7 cycles wide (the average over all 15 pairs was 21.6), because
  engines 18 and 20 happen to be hard for this model (calibration RMSE 7.1).
- **Test metrics are stored with the model for reporting only** (test RMSE 5.73, 95.3% coverage
  on 172 flights). They were not used to select it. They describe one calibration pair, so don't
  read 95.3% as better than the 92.7% average across all 15 pairs.
- **The fixed-width band (`cnn_split`) is what is served**, not the RUL-grouped Mondrian one,
  because the grouped one fell below the 90% target.
- **Sensor ranges are the training range widened by 10%**; anything outside is rejected.
- **MLflow uses a local SQLite file (`mlflow.db`) and `mlruns/`**, both gitignored. Anyone cloning
  the repo must run the registry step to get a champion.
- **Docker is not installed on this machine**, so the Dockerfile can be written but not built or
  tested here.

### Not done yet in Step 4

Drift monitoring, gated retraining, Docker files, extra CI checks, and a public demo.

### Still undecided

- Whether to test the engine-15 explanation above, or move on.
- Whether to accept the 86.6% of `cnn_mondrian_rul` for adaptive widths, or keep the fixed band.
