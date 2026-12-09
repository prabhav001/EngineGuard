# Benchmark: test engines

- Code: commit `5a9432a39791`
- Data: `N-CMAPSS_DS02-006.h5`, SHA-256 `47971a68b239ecb7`
- Config: `configs/benchmark.yaml`; seeds [42, 43, 44]; models: cycle_only, ridge, lightgbm
- Hardware: CPU Intel64 Family 6 Model 183 Stepping 1, GenuineIntel (32 threads), Windows

| Model | Family | Cycle RMSE (mean ± sd over seeds) | 95% CI (engines resampled) | RMSE gap to best, 95% CI | Bias (+ = late) | NASA score | Window RMSE | Parameters | Train s | CPU ms / prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | tabular | 8.32 ± 0.16 | 5.40 to 10.40 | best | +4.76 | 209 | – | – | 0.1 | 1.01 |
| cycle_only | tabular | 9.77 ± 0.00 | 2.08 to 15.77 | -3.32 to +6.95 | +7.01 | 274 | – | – | 0.0 | 0.26 |
| ridge | tabular | 10.13 ± 0.00 | 9.52 to 11.45 | -0.80 to +4.11 | +2.39 | 254 | – | – | 0.0 | 0.60 |

Cycle RMSE per engine (mean over seeds):

| Model | engine 11 | engine 14 | engine 15 |
| --- | --- | --- | --- |
| lightgbm | 8.82 | 5.40 | 10.40 |
| cycle_only | 15.77 | 2.08 | 8.31 |
| ridge | 11.45 | 9.52 | 9.61 |
