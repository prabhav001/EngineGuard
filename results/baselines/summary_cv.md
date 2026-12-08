# Benchmark: cross-validation

- Code: commit `73959fc56a0f` (with uncommitted code changes)
- Data: `N-CMAPSS_DS02-006.h5`, SHA-256 `47971a68b239ecb7`
- Config: `configs/benchmark.yaml`; seeds [42, 43, 44]; models: cycle_only, ridge, lightgbm

| Model | Family | Cycle RMSE (mean ± sd over seeds) | Bias (+ = late) | NASA score | Window RMSE | Parameters | Train s | CPU ms / prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | tabular | 6.13 ± 0.08 | -0.19 | 231 | – | – | 0.8 | 1.04 |
| cycle_only | tabular | 10.77 ± 0.00 | -0.33 | 587 | – | – | 0.0 | 0.36 |
| ridge | tabular | 11.39 ± 0.00 | +0.90 | 682 | – | – | 0.0 | 0.74 |

Cycle RMSE per engine (mean over seeds):

| Model | engine 2 | engine 5 | engine 10 | engine 16 | engine 18 | engine 20 |
| --- | --- | --- | --- | --- | --- | --- |
| lightgbm | 3.53 | 8.07 | 6.09 | 7.53 | 3.88 | 5.88 |
| cycle_only | 2.47 | 16.36 | 7.82 | 14.04 | 5.53 | 10.78 |
| ridge | 10.89 | 13.43 | 10.03 | 9.11 | 11.61 | 12.15 |
