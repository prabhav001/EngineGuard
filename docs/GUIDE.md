# EngineGuard explained for beginners

This guide explains the machine-learning ideas behind EngineGuard and shows where each idea lives
in the code. You don't need prior ML knowledge. Terms are defined the first time they appear, and
there is a glossary at the end.

## 1. What problem are we solving?

A jet engine wears out over many flights. If we can predict **how many flights it has left before
it needs maintenance**, an airline can service it just in time: not too early (wasteful) and not
too late (dangerous).

That number is called **RUL**, *remaining useful life*, measured here in **flight cycles**
(one cycle = one flight).

This is a **regression** problem: the model predicts a number (for example "37 flights left"),
not a category such as "healthy" or "broken".

## 2. The data

We use NASA's **N-CMAPSS DS02** dataset: simulated engines flown until they fail.

| Group in the file | Meaning | Used as input? |
| --- | --- | --- |
| `W` | Flight conditions (altitude, Mach number, throttle, ...) | Yes |
| `X_s` | Measured sensors (temperatures, pressures, ...) | Yes |
| `X_v` | "Virtual" sensors a real engine can't measure | **No** |
| `T` | True health parameters from the simulator | **No** |
| `Y` | The answer: RUL | Only as the target |

**Why not use `T` and `X_v`?** A real engine can't report them. A model that used them would score
well in testing and be useless in real life. Using information a real system wouldn't have is
called **leakage**. Code: `src/engineguard/data.py` (see the docstring at the top).

**Engines.** The file has 9 engines. We split them *by engine*:

- **Development (dev) engines** 2, 5, 10, 16, 18, 20: used to build and compare models.
- **Test engines** 11, 14, 15: a final exam, scored once and never used to tune anything.

**Why split by engine and not by row?** Rows from the same engine look very similar, because
neighbouring readings are almost the same. If some of an engine's rows were in training and
others in testing, the model could just memorise that engine and look brilliant. Splitting by
engine tests what we actually care about: *does it work on an engine it has never seen?*

**Downsampling.** Sensors record once per second. `data.every: 10` keeps every 10th reading to
make the data smaller and faster. Code: `load_split` in `data.py`.

## 3. Two ways to feed data to a model

### 3a. Tabular models: one row per flight (`features.py`)

Tabular models (ridge, LightGBM) take a table: one row per flight, one column per feature. We
build those rows in `build_features`:

1. **Healthy reference.** An engine's sensor readings depend mostly on flight conditions: at high
   altitude things read differently. That would drown out the faint signal of wear. So for each
   engine we take its **first 10 flights** (when it is healthy) and fit a small model that learns
   "given these flight conditions, what should each sensor read?" (`_reference_model`, a
   polynomial ridge regression).
2. **Residuals.** For every reading, `residual = measured - expected`. What's left is mostly
   wear. This is the **condition-corrected** idea (`residualize`).
3. **Per-flight summary.** For each flight, the mean and standard deviation of each residual
   (`cycle_summary`).
4. **Look-back.** The average and the **slope** (is it getting worse, and how fast?) over the last
   5 flights (`add_lookback`).

**Causal means no peeking.** A prediction at flight *t* may only use flights up to *t*. In real
use you don't have the future. A test (`tests/test_features.py`) changes an engine's future data
and checks that its past features don't change.

The first 10 flights are dropped from scoring, because the reference model was fitted on them.

### 3b. Sequence models: windows of raw readings (`sequences.py`)

Deep models read **windows** instead: 50 consecutive readings from inside one flight (about 8
minutes of flight at our sampling). Each window is a small grid, 50 time steps by the number of
sensor channels, and the model reads the whole grid.

Rules in the code:

- A window never crosses from one flight or engine into the next (`window_ends`).
- Windows are anchored to the **end** of each flight, so the last window of every flight, the
  moment a maintenance decision is made, is always included.
- **Scaling** (`Scaler`): each channel is shifted and divided so it has mean 0 and spread 1, which
  helps neural networks train. The scaler is fitted on **training engines only**; fitting on
  all data would leak information about the test engines.
- A flight has many windows, so `to_cycles` **averages the window predictions into one
  prediction per flight**.

## 4. The models

| Model | In plain words | Code |
| --- | --- | --- |
| `cycle_only` | Knows only how many flights have happened. No sensors. The floor every other model must beat. | `models/tabular.py` |
| `ridge` | Linear regression with a penalty that keeps weights small (so it doesn't overfit). | same |
| `lightgbm` | Many small decision trees, each correcting the last (**gradient boosting**). Often the strongest model on tables. | `models/gbm.py` |
| `mlp` | A plain neural network: layers of simple units. Ignores the order of readings. | `models/deep.py` |
| `cnn` | A **convolutional** network: slides small filters along time to spot local patterns. | same |
| `bilstm` | A **recurrent** network that reads the window forwards and backwards, keeping a memory. | same |
| `dilated_glu` | Convolutions with gaps (**dilation**) to see further back, plus gates that decide what passes. | same |
| `transformer` | Uses **attention**: every time step looks at every other to decide what matters. | same |
| `cnn_residual` | The same CNN, fed condition-corrected residuals instead of raw sensors. | `inputs: residual` in the config |

**Parameters** are the numbers a model learns. More parameters can fit more complex patterns,
but can also memorise noise. They're listed in the result tables.

## 5. How a neural network is trained (`models/trainer.py`)

Training means adjusting the parameters to shrink the error. The loop in `fit`:

1. Pick a **batch** of 256 random windows.
2. The model makes predictions. Measure the error with **MSE** (mean squared error).
3. **Backpropagation** (`loss.backward()`) works out how each parameter contributed to the error.
4. The **optimizer** (`AdamW`) nudges every parameter to reduce it. The size of the nudge is the
   **learning rate**; a schedule (`OneCycleLR`) starts small, rises, then decays.
5. Repeat. One **epoch** here is 100,000 random windows; we run 20.

Details worth knowing:

- **Target scaling.** RUL is divided by its maximum so numbers stay near 0 to 1 (`y_scale`),
  then multiplied back for predictions.
- **No early stopping.** Training runs a fixed 20 epochs. Stopping when a score looks best would
  need a held-out set to watch, and we don't want any model peeking at the test engines.
- **Dropout** (0.1 in the config) randomly switches off 10% of units while training, which
  reduces overfitting. **Weight decay** also keeps weights small. **Gradient clipping** stops one
  bad batch from causing a huge update.
- **Seeds.** Training uses randomness (starting weights, which windows get picked). A **seed**
  fixes that randomness so a run is repeatable. We train each model with three seeds (42, 43,
  44), because one run might just be lucky.
- **GPU.** `pick_device` uses an NVIDIA GPU if there is one, else the CPU. It is much faster.

## 6. How models are compared fairly (`benchmark.py`)

The rules are the same for every model, so differences come from the model and not the setup.

**Cross-validation (CV).** To compare models *before* touching the test engines, we do
**leave-one-engine-out**: train on 5 dev engines, score the 6th, and repeat so each engine is
the held-out one once (`make_splits`). Every prediction is on an engine the model didn't train on.
This is the cheap "practice exam" used to compare models.

**Final test.** `--final` trains on all 6 dev engines and scores engines 11, 14, 15, **once**.
Reusing test engines to tune models slowly turns them into training data, and the final score
stops being honest.

**Metrics:**

- **RMSE** (root mean squared error): roughly "how many flights off are we, typically?" It's the
  square root of the average squared miss, so big misses count extra. **Lower is better.** Code:
  `rmse` in `evaluate.py`.
- **Bias**: average of (predicted - true). Positive means predicting failure *later* than the
  truth, which is the dangerous direction.
- **NASA score**: an asymmetric penalty that punishes predicting too late more than too early
  (`nasa_score`).
- **Cycle RMSE vs window RMSE**: cycle RMSE is one prediction per flight at its end (the decision
  moment) and is our main metric. Window RMSE scores every window and is what many papers
  report, so it's included for comparison.

**Confidence intervals and the bootstrap.** We have only three test engines, so a score could be
luck. The **bootstrap** (`bootstrap_ci`) redoes the scoring 2,000 times, each time picking
engines at random *with replacement* (so engine 11 might appear twice and engine 14 not at all).
The spread of those scores gives a **95% confidence interval**: a range the true score probably
lies in.

**Paired comparison.** For "is model A really better than model B?", `paired_bootstrap_diff`
computes the difference in RMSE on the same resampled engines. If the interval **includes 0**, the
gap could be luck: we can't call it a real difference. If it excludes 0, it survived the
engine-to-engine variation.

**Cost columns.** Parameters, training time, and **latency** (milliseconds to make one prediction
on a CPU), because a model that is slightly more accurate but 10x slower may not be worth it.

**Provenance.** Each `summary_*.md` records the git commit, a fingerprint of the data (SHA-256)
and the hardware, so a result can be traced to the code and data that produced it.

### Hyperparameter tuning (`tune.py`)

Training learns the model's *weights*. *Hyperparameters* are the choices made before that: number
of layers, learning rate, and so on. Tuning means trying many combinations and keeping the best.

- `suggest()` lists, for each model, which settings may vary and over what range.
- Each *trial* picks one combination and scores it with cross-validation.
- Optuna uses earlier trials to guess which combinations are worth trying next, and stops
  (*prunes*) a trial early if it is clearly behind.
- Progress is saved in `results/tuning/optuna.db`, so a stopped search can be resumed.

The catch: the best of 60 tries is partly luck. So the winner is re-trained with three seeds and
then checked on engines the search never saw. Here the improvement disappeared into the noise,
which is a normal and useful thing to find out.

## 7. Reading the results

See `results/deep/summary_test.md` and `docs/DECISIONS.md` for the actual numbers and what they
mean. Two lessons from this benchmark:

- **Tied models.** Five deep models scored within about 0.2 flights of each other and their gap
  intervals include 0. With three test engines we cannot say which is best.
- **A winner in practice can lose on the exam.** `cnn_residual` had the best CV score but the
  worst test score. This is why we compare on held-out engines and report intervals, and
  don't trust one number.

## 8. Uncertainty: conformal prediction intervals (`conformal.py`)

A model that says "37 flights left" is hiding something: how sure is it? An airline needs
"between 28 and 46 flights, 90% sure". That range is a **prediction interval**.

**Conformal prediction** builds one around any model, with a clear recipe:

1. Train the model on some engines.
2. Take **other engines the model never saw** (the **calibration set**) and measure how wrong it
   was on each flight: the *error* is `|prediction - truth|`.
3. Find the error size that 90% of those flights stayed under, say 10.5 cycles.
4. For any new prediction, report `prediction +/- 10.5`.

If new engines behave like the calibration engines, about 90% of the true values land inside.
That is **coverage**, and 90% is the *target*. The width of the band (here 21 cycles in total)
is the price: a wider band is safer but less useful.

**The catch.** The guarantee holds *on average*, and only if the calibration engines are
"exchangeable" with the new ones, meaning drawn from the same population. It does not promise
90% for each individual engine, and it can fail when engines differ. With only 6 engines to
calibrate on, we measure how much it fails.

How we test it (`conformal.py`):

- Fit the model on 4 development engines, calibrate on the other 2, and score coverage on the
  test engines 11, 14, 15. We repeat this for **all 15 possible pairs** of calibration engines
  and report the spread, because one pair of engines could be lucky or unlucky.
- **MAPIE** is the library that does the conformal step. The network is trained by us, and
  `Precomputed` hands MAPIE the predictions the network already made, so MAPIE only does steps
  2 to 4. A test (`tests/test_conformal.py`) checks MAPIE's answer equals the textbook quantile.

Methods compared:

| Method | What it does |
| --- | --- |
| `cnn_split` | **Split conformal** around the CNN: one fixed band width for every flight. |
| `lgbm_split` | The same around LightGBM. |
| `lgbm_cqr` | **Conformalized quantile regression**: LightGBM is trained to predict the 5th and 95th percentiles directly, then the band is corrected using the calibration engines. The width can vary per flight. |
| `cnn_mondrian_rul` | **Mondrian**: a separate calibration for each group of flights. Ours groups by *predicted* RUL (under 20, 20 to 40, 40+), so the band can be narrow near failure and wide early in life. |

We first tried grouping by flight class (Fc 1, 2, 3). It cannot work here: **all six development
engines are class 3**, so there is nothing to calibrate classes 1 and 2 on. The code silently
fell back to the ordinary interval, which is why the results looked identical. We caught it
because two methods matched to the last digit, which is a sign something isn't doing what its
name says.

## 9. Serving the model: registry and API (`registry.py`, `serving.py`, `api.py`)

Training a model is half the job. Something has to **serve** it: take a request, return a
prediction. This is "MLOps".

**The bundle.** After training, we save one file (`artifacts/champion.pt`) that holds everything
needed to answer a request: the network's weights, the scaler, the width of the 90% band, and the
ranges each sensor had in training. One file means the API can't accidentally use model A's
weights with model B's band.

**MLflow registry.** MLflow is a tool that records every training run (settings, metrics, the
code version, a fingerprint of the data) and keeps a catalogue of models. We register ours as
`engineguard-rul`. A model version can carry an **alias**, a movable label. The alias
`champion` means "the one being served". Promoting a new model is moving the label to it, and
rolling back is moving it back, with no code change.

**The API** (FastAPI) has four endpoints:

| Endpoint | What it does |
| --- | --- |
| `POST /predict` | You send one flight's readings; you get the RUL and a 90% band. |
| `GET /health` | Is it running, and which model version is loaded? |
| `GET /model` | What the champion scored when it was built, and the input columns it expects. |
| `GET /metrics` | Counters (requests, rejections, time spent) for a monitoring system. |

**Input checks.** A request with a sensor value far outside what the model saw in training gets a
clear error (HTTP 422) naming the sensor, not a made-up number. Wrong number of values or too
few readings are rejected the same way. A model asked about data unlike its training data should
say so.

**Same code in serving and training.** `Predictor.predict` builds windows with the same function
the benchmark uses. If serving had its own copy, small differences could make the live model
behave differently from the one we measured.

## 10. Drift monitoring (`drift.py`)

A model is trained on flights that looked a certain way. If the flights it later receives look
different (higher altitude, different throttle patterns), its predictions become less trustworthy
even if nothing is "broken". **Drift monitoring** checks the inputs for that.

**The idea.** Keep the training engines' per-flight averages of each flight condition
(altitude, Mach, throttle, inlet temperature) as the **reference**. For each engine in service,
compare its recent flights with the reference, one condition at a time.

**PSI (population stability index)** measures the comparison. Cut the reference values into
equal-sized bins and count how the new flights spread over those bins. If they spread the same
way, PSI is near 0; the more different the spread, the bigger it gets. A **KS test** (a
standard statistical test of "do these two samples come from the same distribution?") is
reported next to it.

**A mistake worth learning from.** Our first version used the textbook recipe (10 bins, tiny
smoothing). Every engine, including ordinary ones, was flagged on 100% of flights. The cause:
PSI is designed for thousands of rows, and we score an engine from 15 to 30 flights. With few
samples some bins are empty, and an empty bin adds a large penalty. We checked by simulation:
data drawn from *exactly the same distribution* scored a median PSI of 2.5 at 10 flights. The
monitor was measuring its own noise. The fix: 5 bins, a small pseudo-count so empty bins don't
dominate, and waiting for 15 flights. Same-distribution data now scores about 0.3.

**Setting the alarm line without peeking at the test engines.** The textbook "0.2" doesn't suit
this setup. We replay each development engine against a reference built from the *other*
development engines (so every alarm is a false alarm) and take the 95th percentile of the
scores: **0.415**. Test engines play no part in it.

**What the API does.** Every `/predict` response carries a `drift` block (alarm on or off,
the strongest PSI, how many flights the engine has sent, which conditions drifted). `/metrics`
counts alarms. A flight sent twice is counted once.

**Drift is a warning, not a verdict.** It says the inputs look unusual, not that the prediction
is wrong. See `docs/DECISIONS.md` for what we found when we compared the two.

## 11. Gated retraining (`retrain.py`)

Models go stale: new data arrives and you retrain. But a newly trained model is not
automatically a better one. **Gated retraining** means a new model (the **challenger**) only
replaces the live one (the **champion**) if it passes a set of checks, the **gates**. If it
fails, nothing changes in production and the reasons are written down.

We compare both models on the same flights from the two calibration engines, which neither
trained on. The four gates:

| Gate | What it asks | Why |
| --- | --- | --- |
| Accuracy | Is the challenger's RMSE *not significantly worse*? We bootstrap the difference in RMSE and require its 95% interval not to lie entirely above 0. | A tie is acceptable; a real loss is not. |
| Safety | Is its NASA score at most 5% above the champion's? | Late predictions are the costly ones. The 5% leeway is explained below. |
| Calibration | Does the 90% band still cover the calibration engines (at least 85%), and does it transfer between engines as well as the champion's? | A model with a broken band must not ship. |
| Contract | Same input columns and window length, and does the real API still work with it loaded? | A model that crashes the service is not an upgrade. |

**Two gates we had to rethink after seeing data.** We first wrote them strictly: "NASA score not
higher" and "out-of-sample coverage at least 85%". A challenger trained with the *same
recipe* and a different seed was rejected, which is wrong. Retraining the same recipe with 4
different seeds gave NASA scores of 103 to 110 against the champion's 105 (about plus or minus 5%): the
score is noisy, so a strict rule rejects good models by chance. And out-of-sample coverage was
76.8% for the champion itself and for every challenger: engines 18 and 20 differ so much that no
model transfers a band between them at 90%. A fixed 85% bar could never be passed, so we compare
with the champion instead. We changed the rules because the data showed they were measuring noise
and not quality. The under-trained challenger below still fails, which is the check that the
loosened rules haven't become useless.

**Promotion** registers the challenger as a new MLflow version and moves the `champion` alias to it,
so the API serves it at the next start. **Rejection** leaves the alias alone.

## 12. Packaging: Docker, compose and CI

**Docker** packages the service with everything it needs (Python, PyTorch, our code) into an
**image**, so it runs the same on any machine. The `Dockerfile` is *multi-stage*: the first stage
installs everything, the second copies only the finished environment into a small clean image,
which keeps it lean. It runs as a normal user, not root, which limits the damage if something goes
wrong, and it installs the CPU build of PyTorch because the default one drags in gigabytes of GPU
libraries a server without a GPU can't use.

The model is deliberately **not baked into the image**. A model changes often and the image
rarely, so the model is supplied when the container starts.

**Docker Compose** starts several containers together (`docker-compose.yml`):

1. `mlflow`: the registry server.
2. `register`: runs once, putting the bundle file in the registry under the alias `champion`.
3. `api`: starts after step 2 and serves whatever `champion` points to.

**CI** (GitHub Actions, `.github/workflows/ci.yml`) runs on every push. The `test` job runs the
linter and the tests. The `docker` job builds the image, trains a tiny model on the synthetic
data (so CI never needs the real 2 GB file), starts a container with it and checks `/health`
answers.

## 13. Running it

```bash
python -m engineguard.benchmark --config configs/benchmark.yaml            # cross-validation
python -m engineguard.benchmark --config configs/benchmark.yaml --final    # test engines, once
python -m engineguard.benchmark --models cnn transformer --seeds 1 --epochs 2   # quick check
python -m engineguard.compare results/baselines results/deep --out results/combined
python -m engineguard.conformal --model cnn        # 90% intervals, 15 calibration pairs
python -m engineguard.plots results/conformal      # fan plots into docs/figures
python -m engineguard.registry --model cnn         # train, calibrate, register @champion
uvicorn engineguard.api:app --port 8000            # serve the champion
python -m engineguard.drift                        # replay engines through the drift monitor
python -m engineguard.retrain --seed 43            # train a challenger, apply the gates
```

Results go to `results/` (or `--out`). Only the small summary tables are committed to git.

## Glossary

- **Attention**: a way for a model to weigh which parts of its input matter for each decision.
- **Batch**: a small group of examples processed together in one training step.
- **Bias** (here): the average signed error. Not the same as the bias term inside a neuron.
- **Calibration set**: engines used only to measure the model's errors for building intervals.
- **Conformal prediction**: a recipe that turns any model's predictions into intervals with a
  target coverage.
- **Coverage**: the share of true values that fall inside the predicted interval.
- **Bootstrap**: re-sampling your data many times to see how much a score would vary.
- **Cross-validation**: rotating which part of the data is held out, to compare models fairly.
- **Container / image**: a running packaged program / the packaged program it is started from.
- **Drift**: the inputs a model receives no longer look like the ones it was trained on.
- **Champion / challenger**: the model being served / a new model trying to replace it.
- **Epoch**: one pass of training over the chosen examples.
- **Feature**: one input column the model uses.
- **Gate**: a check a new model must pass before it can replace the live one.
- **Leakage**: the model gets information it wouldn't have in real use, so scores look too good.
- **Overfitting**: memorising the training data's noise, then doing badly on new data.
- **Alias** (MLflow): a movable label on a model version, such as `champion`.
- **Bundle**: the single file holding a model and everything it needs to answer requests.
- **PSI** (population stability index): a score of how differently two sets of values spread.
- **Regression**: predicting a number.
- **Residual**: measured minus expected.
- **Seed**: a starting number that makes random choices repeatable.
- **Target**: the thing we predict (here, RUL).
