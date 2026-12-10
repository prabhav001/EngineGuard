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
  registers it in MLflow as `engineguard-rul` with the alias `champion` (now version 2; see below).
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

## 2026-12-09: Step 4 (part 2), drift monitoring

Code: `src/engineguard/drift.py`; replay table in `results/drift/`; chart
`docs/figures/drift_vs_coverage.png`. The API now returns a `drift` block with every prediction.

### A first result that was wrong, and how we found out

The first replay flagged **every** engine on **100%** of flights, including two development
engines of the same flight class as training. We first blamed the engines ("they fly different
routes"). Two failing unit tests made us check the monitor instead. Simulating data from the
*same* distribution showed the first PSI version scored a median of **2.49** at 10 flights, so
it was measuring small-sample noise. The threshold of 3.07 we had calibrated from it was noise
too. None of those numbers were committed.

Fix: 5 bins instead of 10, a +0.5 pseudo-count per bin, and scoring from 15 flights (not 10).
Ordinary data now scores a median of about 0.3 and a 95th percentile of about 0.5 at 15 to 20
flights. The alarm line was re-calibrated on development engines only: **0.415**.

### Results (replay in cycle order, window of the last 30 flights)

| Engine | Role | Flight class | Share of flights flagged | Median max PSI |
| --- | --- | --- | --- | --- |
| 11 | test | 3 | 0% | 0.25 |
| 14 | test | 1 | 100% (from flight 15) | 3.03 |
| 15 | test | 2 | 100% (from flight 15) | 1.59 |
| 18 | held-out dev (control) | 3 | 23% | 0.37 |
| 20 | held-out dev (control) | 3 | 12% | 0.19 |

- **The flag fires on the two engines whose flight class differs from training (14, 15) and stays
  quiet on engine 11 (same class).** That is the built-in shift in this dataset, detected.
- **The controls false-alarm 12% to 23% of the time**, above the 5% we calibrated for. The
  reference used for the controls has 4 engines, not the 5 used when calibrating, which
  likely makes it a poorer match. A threshold tuned on 6 engines is rough.

### The finding that complicates the story

Drift and interval coverage point in **opposite** directions. The engines that drift (14 and
15) are covered well by the 90% band (94% and 99.8%). The engine that does not drift (11) is the
one with the worst coverage (82%). So here, **drift did not predict where the intervals fail**:
the intervals fail where the model's errors are large (engine 11 has the largest error), not
where the inputs look unusual. The guide expected the two to line up; they don't. A drift alarm is
still a reasonable "check this engine" signal, but it would not have warned us about engine 11.

### Other decisions

- **The champion was rebuilt as version 2** because the drift threshold lives in the bundle.
  It is the same recipe and seed, but GPU training isn't bit-for-bit repeatable: test RMSE
  5.732 (v1: 5.730), test coverage 95.9% on 172 flights (v1: 95.3%).
- **Per-engine state lives in the API process's memory.** A restart forgets each engine's recent
  flights. Fine for this project; a real service would store them.

## 2026-12-09: Step 4 (part 3), gated retraining

Code: `src/engineguard/retrain.py`; decisions in `results/retrain/`. Tests: `tests/test_retrain.py`.

### What the gates are

Accuracy, Safety, Calibration and Contract, described in `docs/GUIDE.md` section 11. Both models
are scored on the same 116 flights from calibration engines 18 and 20 (neither trained on them).

### Two gates were rewritten after the first run, and why

The first version (NASA score "not higher", out-of-sample coverage "at least 85%") **rejected a
challenger that was the same recipe with a different seed** (RMSE 7.07 against 7.06). That meant
the gates were failing on noise, so we measured the noise before touching them:

| Challenger seed | RMSE (champion 7.06) | NASA (champion 105) | Out-of-sample coverage (champion 76.8%) |
| --- | --- | --- | --- |
| 43 | 7.07 | 106 | 76.8% |
| 44 | 7.05 | 104 | 77.7% |
| 45 | 7.19 | 110 | 76.8% |
| 46 | 7.01 | 103 | 76.8% |

- NASA scores vary by about 5% between seeds, so "not higher" rejects equal models by chance.
  The rule is now "at most 5% above".
- Out-of-sample coverage is 76.8% for the champion itself. Engine 18 is easy for the model (RMSE
  2.7) and engine 20 is hard (9.5), so a band set on one cannot transfer to the other at 90%. An
  absolute 85% bar cannot be met by any model here. The gate now requires in-sample coverage of at
  least 85% (a sanity check on the band) and out-of-sample coverage within 5 points of the
  champion's.
- **This is a judgement call, and it was made after seeing the results.** We tried to keep it
  honest by changing the rules only for the two gates where the data showed noise, keeping the
  accuracy gate as written (it correctly flagged seed 45 as slightly worse: difference CI +0.03 to
  +0.22), and checking that the deliberately weak model is still rejected.

### The two outcomes

| Challenger | Accuracy | Safety (NASA) | Calibration | Contract | Result |
| --- | --- | --- | --- | --- | --- |
| Under-trained (1 epoch) | pass (CI -0.30 to +1.75) | **fail** (125 vs 105) | pass | pass | **Rejected**, champion stays |
| Same recipe, seed 43 | pass (CI -0.08 to +0.09) | pass (106 vs 105) | pass | pass | **Accepted**, registered as v3, alias moved |

### Things to know

- **The accuracy gate is permissive with 116 flights**: the under-trained model's RMSE was 7.77
  against 7.06, yet its CI included 0. The safety gate caught it. With more calibration engines
  the accuracy gate would bite harder.
- **The "accepted" challenger is statistically the same model as the champion.** It shows the
  promotion mechanism works; it is not an improvement.
- **The two demos are labelled by what they are** (a deliberately weakened challenger and a
  reseeded clone), not real retraining on new data, since no new data exists here.
- The champion is now **v3**. The drift reference and threshold in its bundle are the same recipe
  as v2.

## 2026-12-09: Step 4 (part 4), Docker, compose and CI

Files: `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `configs/smoke.yaml`, a `docker` job
in `.github/workflows/ci.yml`, and `registry --from-bundle`.

### What was and was not verified

**Docker is not installed on this machine, so the image was never built here.** It is built on GitHub's CI, where the job is now green (see the table).

| Piece | Status |
| --- | --- |
| The registry, API and bundle logic inside the image | Tested (unit tests, and a live run) |
| Serving a bundle through `ENGINEGUARD_BUNDLE`, as the CI job does | Run locally: `/health` answered |
| The compose flow: MLflow server, register the bundle over HTTP, API loads `@champion` | Simulated with three local processes (no containers): it worked |
| The `Dockerfile` | Built on CI; a container started from it with a mounted bundle answers `/health` and `/model` (green on commit `b85620d`) |
| `docker-compose.yml` | **Not run.** Only its logic was simulated; the CI job does not use compose |
| Image size under 1 GB (the build guide's target) | **Not recorded.** CI prints it in the step "Show the image size"; read it there and write it in the README |
| The CI `docker` job | Failed once, then passed. The failure was in the CI step, not the image: `curl --retry` does not retry the connection resets Docker's port mapping gives while the server starts, so `--retry-all-errors` was added. The container logs were not readable to us (they need repo admin rights), so that cause is inferred from the fix working |

### Decisions

- **The model is mounted, not baked in** (`ENGINEGUARD_BUNDLE` or the MLflow alias).
- **`registry --from-bundle`** registers an existing bundle with no data and no training, so a
  fresh container can load a champion. The compose `register` job uses it. Registered models
  keep working across machines because the MLflow server stores artifacts itself
  (`--serve-artifacts`); a local registry stores absolute file paths that only work on the machine
  that made them.
- **The MLflow server lists its allowed host names explicitly** (`mlflow:5000`, localhost) in
  place of `*`. By default it rejects the host name containers use for each other.
- **CI trains on synthetic data with `configs/smoke.yaml`** (one epoch, tiny). Its model is
  meaningless; it only proves the service starts and answers.

### Not done yet in Step 4

A public demo. It needs a hosting account and a place to deploy, which is your decision; see the
README.

## 2026-12-09: the demo (Step 4.7, built, not deployed)

Files: `demo/app.py` (Streamlit), `demo/make_demo_data.py`, `demo/requirements.txt`,
`demo/README.md`.

- **Runs the same `Predictor` and `DriftMonitor` as the API**, in-process, so the page shows real
  model behaviour. The hosted app does not call the API container, which keeps it a single
  free-tier service.
- **It ships a 6.7 MB replay file** of every flight of the three test engines (NASA's public
  simulation data) and the 0.2 MB champion bundle, so it needs neither the 2 GB data file nor an
  MLflow server.
- **The page computes coverage and drift per engine live** from this champion. They differ from
  the 15-pair study (for example engine 11 is covered 88% by this one champion against 82%
  averaged over pairs), because one champion has one calibration pair.
- **Tested** with Streamlit's headless test harness on all three engines.
- **Deployed on Streamlit Community Cloud** by the owner, from this repository (`demo/app.py`): https://engineguard-g28ahjhgyxrumxkrabpp3o.streamlit.app/. We checked that an anonymous request reaches the app page (HTTP 200 after Streamlit's cookie redirects; a first check without cookies looked like a login wall and was not). The page is rendered by JavaScript, so we could not check from the command line that it draws correctly; the app itself was tested headlessly.
- **Hugging Face Spaces was tried and ruled out.** We logged in under the owner's own account and
  tried to create a private Streamlit Space. Streamlit is no longer a Space SDK (only Gradio,
  Docker and static), and Gradio and Docker Spaces on the free tier return `402 Payment
  Required` (PRO subscription). Nothing was created. The Space-packaging script was removed.
  The free route that fits is Streamlit Community Cloud, deployed from GitHub in the browser
  (steps in `demo/README.md`).

## 2026-12-10: hyperparameter tuning

**The idea.** A *hyperparameter* is a setting you choose before training, such as how many filters
a CNN has or how fast it learns. The first benchmark used sensible hand-picked values. Here a
program (Optuna) tried 60 different settings for each of three models and kept the best.

**Rules we fixed before starting**

- Only cross-validation on the six development engines was used to choose settings.
- The same budget (60 trials) for each model: LightGBM, cnn and transformer, the three most
  different kinds.
- The winners were committed to `configs/tuned.yaml` *before* they saw the test engines, then
  scored there once, with 3 seeds.

**Result** (cycle RMSE, lower is better; a negative gap means tuning helped)

| Model | CV: before → after | CV gap, 95% CI | Test: before → after | Test gap, 95% CI |
| --- | --- | --- | --- | --- |
| LightGBM | 6.12 → 5.97 | -0.28 to -0.05 | 8.32 → 8.28 | -0.26 to +0.25 |
| cnn | 6.28 → 6.21 | -0.38 to +0.27 | 5.25 → 5.12 | -0.26 to +0.07 |
| transformer | 6.48 → 6.41 | -0.29 to +0.11 | 5.14 → 5.27 | -0.07 to +0.31 |

**How to read it.** The interval is the range the true gap plausibly lies in. If it includes
zero, we cannot tell the tuned model from the untuned one.

- **On the test engines, tuning made no measurable difference** to any of the three models.
- **The one gain that excludes zero, LightGBM in cross-validation, is not trustworthy on its
  own.** Those are the same engines the search used to pick the settings, so the score is
  flattered. It did not show up on the test engines.
- **The search's best scores were optimistic**, as expected: 5.89, 6.16 and 6.35 with one seed,
  against 5.97, 6.21 and 6.41 when re-run with three. (Picking the luckiest of 60 tries does
  that.)
- **One real side benefit: smaller models.** The tuned transformer has 28,769 parameters against
  108,737, and the tuned cnn 41,041 against 54,561, at the same accuracy.

**Decision.** The champion model stays as it is: there is no evidence a tuned one is better. What
limits accuracy here is more likely the data (six training engines, all of one flight class) than
the settings.

Files: `src/engineguard/tune.py`, `configs/tuned.yaml`, `results/tuning/`, `results/tuned/`,
`results/combined_tuned/`.

### Still undecided

- Whether to test the engine-15 explanation above, or move on.
- Whether to accept the 86.6% of `cnn_mondrian_rul` for adaptive widths, or keep the fixed band.
