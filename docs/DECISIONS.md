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

### Still undecided

- Whether to test the engine-15 explanation above, or move on.
