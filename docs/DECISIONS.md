# Decisions and run log

One entry per decision or run: what, and why. Newest last. Entries marked (README) restate
choices already recorded in the README's design decisions.

## Design (README)

- **Split by engine, never by row.** Rows from one engine are strongly correlated, so a row
  split leaks. Dev engines 2, 5, 10, 16, 18, 20; test engines 11, 14, 15; CV is
  leave-one-engine-out.
- **Causal features.** A prediction at cycle t uses only cycles up to t, enforced by a test
  that tampers with the future.
- **No ground-truth leakage.** Health parameters, the health-state flag and virtual sensors
  are never inputs.
- **Main metric: RMSE per flight cycle after the 10-flight reference period**, since that is
  the moment a maintenance decision is made. Window RMSE is also reported for comparison
  with papers.

## 2026-12-09: deep-model benchmark

- **Baselines and deep models run separately.** Tabular baselines are in `results/baselines`
  (3 seeds); deep models in `results/deep`. Rerunning the baselines was unnecessary.
- **Timing check before the full run.** A 1-seed run of `cnn` and `transformer` went to
  `results/scratch` (not committed: it would sit beside the real results and look like one).
- **The timing estimate was wrong.** Predicted about 15 min from the scratch run's
  3.7 s and 5.4 s per fold; the CV run took 52 min, with 25-37 s per fold. Do not
  extrapolate training time from a 1-seed check. Keep this in mind for the next sweep.
- **Test engines scored once per model.** The `--final` step ran once, after CV, on the same
  six models. An earlier attempt never started the final step (cause unknown); it was rerun
  from scratch. No test results existed before the rerun.

### Results and what they mean

- CV: `cnn_residual` best (5.75), the other five within 6.26-6.48; `lightgbm` baseline 6.13.
- Test: `transformer` 5.14, then `dilated_glu`, `cnn`, `mlp`, `bilstm` (5.20-5.30). All gaps to
  the best have CIs that include 0, so they are tied. Only three test engines, so the
  intervals are wide.
- `cnn_residual` was best in CV but worst on test (8.74), mostly engine 15 (11.00). The
  cause is not established; the residual features not carrying over is a hypothesis, not a
  finding. Do not pick the model for Step 3 from CV rank alone.

### Open

- Which model gets conformal intervals in Step 3 is not decided.
- Test-engine numbers for the tabular baselines are not yet in one table with the deep ones.
