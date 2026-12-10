# Resume bullets and interview preparation

Everything here uses numbers from this project's own results. Before you quote a number,
check it against the file named next to it, and change it if you rerun anything.

## Resume bullets

Pick the version that matches the job description.

**ML / data science roles**

> Built a remaining-useful-life model for turbofan engines on NASA N-CMAPSS with engine-level
> splits (no row leakage); benchmarked nine models, from a no-sensor baseline to a transformer,
> under one protocol with three seeds. The five best deep models tied at 5.1 to 5.3 cycles RMSE
> on held-out engines (95% bootstrap CI about 2.4 to 7.9), and paired engine-level intervals
> showed LightGBM (8.3) and a condition-corrected CNN (8.7) were genuinely worse.

*Source: `results/combined/summary_test.md`.*

**Applied research / reliability roles**

> Added 90% conformal prediction intervals (MAPIE) and measured them over all 15 calibration
> pairs of engines: 92.7% mean coverage (range 80% to 98%). Showed the shortfall fell on the
> engine most like the calibration data (82%), not on the engines flying different profiles (94%
> and 99.8%), and that a per-flight-class fix was impossible because all training engines share
> one class.

*Source: `results/conformal/summary_conformal.md`.*

**MLOps / ML engineering roles**

> Shipped the model as a FastAPI service backed by an MLflow registry (`champion` alias), with
> input validation (422 on out-of-range sensors), PSI drift monitoring whose alarm line is
> calibrated on development engines only, and gated retraining (accuracy, safety, calibration,
> contract) that rejected an under-trained challenger and promoted an equivalent one.

*Source: `results/drift/`, `results/retrain/`. The CI pipeline (lint, tests, Docker image build
and a `/health` check) is green, so you can mention it.*

### What not to claim

- **Do not say drift predicted where the intervals fail.** It did not: drift fired on engines 14
  and 15, but coverage was worst on engine 11 (see the chart in the README).
- **Do not say the best model is the transformer.** Five models are statistically tied.
- **Do not say it beats published results.** The protocols differ (`docs/LITERATURE.md`).
- **Do not say tuning improved accuracy.** On the test engines every tuned-versus-untuned
  interval included zero.
- **Do not say the Docker image is under 1 GB** until you have read its size from the CI log
  ("Show the image size") and it is.
- **Do not say `docker compose up` was tested in containers.** Its logic was simulated; CI tests
  the image, not compose.

## Interview questions, with answers from this project

Each answer starts with the idea, then gives the evidence from the project.

**Why split by engine and not by row?**
Rows from one engine look almost identical, because neighbouring readings are nearly the same. A
row split lets the model memorise an engine and look better than it is. Splitting by engine asks
the question that matters: does it work on an engine it has never seen? (We also tested this:
`tests/test_features.py` changes an engine's future and checks the past does not change.)

**Why is the NASA score asymmetric?**
A late prediction means the engine fails before maintenance; an early one only costs money. The
score penalises late errors harder (`nasa_score` in `evaluate.py`).

**How do you know your best model isn't just lucky?**
We did not claim a single winner. Five models scored within 0.2 cycles of each other, and every
paired bootstrap interval of their gap to the best included 0. With only three test engines the
data cannot separate them. We chose the simplest (the `cnn`, fewest parameters) instead.

**What does the conformal guarantee actually promise?**
About 90% coverage *on average*, if the calibration and test data are exchangeable (drawn from the
same population). It does not promise 90% for each engine. Ours covered 82% on one engine and
99.8% on another, which is exactly that.

**Where did coverage fail, and why?**
On engine 11 (82%), the engine with the largest error. The guide I started from predicted the
failure on engines 14 and 15, which fly different flight classes. We found the opposite: those
were covered at 94% and 99.8%. Our explanation (coverage follows how hard an engine is for the
model, not how unusual its inputs look) is a hypothesis we did not test.

**Why did a fixed-width band under-cover early in life?**
Early-life errors are larger. A fixed band covered 100% when RUL was 0 to 20 but 81% at 40 or
more. Grouping by predicted RUL (Mondrian) evened that out, but overall coverage fell to 86.6%,
so it is a trade-off, not a fix.

**Did hyperparameter tuning help?**
Not measurably. I ran 60 Optuna trials each for LightGBM, the CNN and the transformer, chose
settings by cross-validation only, froze them, then scored the test engines once. LightGBM
improved in cross-validation (6.12 to 5.97) but not on test (8.32 to 8.28), and the CNN's
5.25 to 5.12 had an interval that included zero. The useful by-product was smaller models: the
transformer went from about 109k to 29k parameters at the same accuracy.
(`results/combined_tuned/`, `docs/DECISIONS.md`)

**What went wrong during the project?** (Interviewers value this one.)
Three real examples:
1. **Drift monitor.** The first version flagged every engine, including ordinary ones. I first
   blamed the engines. Simulating data from the *same* distribution showed my PSI scored a median
   of 2.5, so the monitor was measuring small-sample noise. Fixing the binning gave 0.3.
2. **Flight-class calibration.** It silently did nothing because every training engine is class
   3. I noticed because two methods matched to the last digit.
3. **Retraining gates.** My first gates rejected a model trained with the same recipe and a
   different seed. Measuring four seeds showed the scores move by about 5% on their own, so I
   loosened two gates, said so in the decisions log, and checked an under-trained model was still
   rejected.

**Why residual (condition-corrected) features, and did they help?**
Raw sensors mostly track altitude and throttle, so subtracting what a healthy engine would read
leaves the wear signal. In cross-validation the residual CNN was best (5.75). On the test engines
it was second worst (8.74), mostly because of engine 15 (RMSE 11.0). So the honest answer is:
it helped in CV and did not generalise to one test engine, and we do not yet know why.

**Why do your numbers differ from published ones?**
Papers differ in sampling rate, window length, RUL cap, and whether RMSE is per window or per
flight. The THGNN paper does not state several of these. We report both units and do not claim to
beat anyone (`docs/LITERATURE.md`).

**What does drift monitoring tell you, and what doesn't it?**
It says an engine's inputs look unlike the training flights. It fired on engines 14 and 15 and
not on engine 11. It does not say predictions are wrong: the intervals failed where drift did not
fire. Drift is a warning about inputs, not a verdict on outputs.

**Why aliases and not MLflow stages?**
Stages are deprecated. An alias such as `champion` is a movable label: the API serves
`models:/engineguard-rul@champion`, promotion moves the label, and rollback moves it back.

**What would you change in production?**
Labels (true RUL) only arrive after an engine fails or is torn down, so accuracy monitoring is
delayed and censored. Per-engine drift state would be stored, not held in memory. The retraining
accuracy gate needs far more than two calibration engines to have any teeth (ours was permissive:
the under-trained model's RMSE interval still included 0).

**What is the weakest part of this project?**
Three test engines. Every interval is wide and "which model is best" cannot be answered with
this data. Also: one seed for the conformal study, a Docker image whose size is not recorded, a compose
file never run in containers, and a CI pipeline that failed on every push until I fixed its
install step and then its health check.
