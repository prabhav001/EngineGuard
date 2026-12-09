# Benchmark: cross-validation

- Code: commit `5a9432a39791`
- Data: `N-CMAPSS_DS02-006.h5`, SHA-256 `47971a68b239ecb7`
- Config: `configs/benchmark.yaml`; seeds [42, 43, 44]; models: cycle_only, ridge, lightgbm
- Hardware: CPU Intel64 Family 6 Model 183 Stepping 1, GenuineIntel (32 threads), Windows

| Model | Family | Cycle RMSE (mean ± sd over seeds) | Bias (+ = late) | NASA score | Window RMSE | Parameters | Train s | CPU ms / prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | tabular | 6.12 ± 0.03 | -0.19 | 230 | – | – | 0.1 | 1.38 |
| cycle_only | tabular | 10.77 ± 0.00 | -0.33 | 587 | – | – | 0.0 | 0.24 |
| ridge | tabular | 11.39 ± 0.00 | +0.90 | 682 | – | – | 0.0 | 0.58 |

Cycle RMSE per engine (mean over seeds):

| Model | engine 2 | engine 5 | engine 10 | engine 16 | engine 18 | engine 20 |
| --- | --- | --- | --- | --- | --- | --- |
| lightgbm | 3.50 | 8.06 | 6.05 | 7.54 | 3.92 | 5.86 |
| cycle_only | 2.47 | 16.36 | 7.82 | 14.04 | 5.53 | 10.78 |
| ridge | 10.89 | 13.43 | 10.03 | 9.11 | 11.61 | 12.15 |
