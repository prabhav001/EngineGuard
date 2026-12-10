# Benchmark: test engines

- Code: commit `9aa04fbf92d8`
- Data: `N-CMAPSS_DS02-006.h5`, SHA-256 `47971a68b239ecb7`
- Config: `configs/tuned.yaml`; seeds [42, 43, 44]; models: lightgbm_tuned, cnn_tuned, transformer_tuned
- Hardware: CPU Intel64 Family 6 Model 183 Stepping 1, GenuineIntel (32 threads), Windows; deep models on NVIDIA GeForce RTX 4090, torch 2.15.0+cu132

| Model | Family | Cycle RMSE (mean ± sd over seeds) | 95% CI (engines resampled) | RMSE gap to best, 95% CI | Bias (+ = late) | NASA score | Window RMSE | Parameters | Train s | CPU ms / prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_tuned | deep | 5.12 ± 0.02 | 2.52 to 7.54 | best | +2.33 | 93 | 6.40 | 41,041 | 23.2 | 0.08 |
| transformer_tuned | deep | 5.27 ± 0.04 | 2.47 to 8.20 | -0.39 to +0.66 | +2.49 | 98 | 7.08 | 28,769 | 37.0 | 0.28 |
| lightgbm_tuned | tabular | 8.28 ± 0.08 | 5.38 to 10.14 | +0.85 to +7.62 | +5.14 | 208 | – | – | 0.2 | 1.48 |

Cycle RMSE per engine (mean over seeds):

| Model | engine 11 | engine 14 | engine 15 |
| --- | --- | --- | --- |
| cnn_tuned | 7.54 | 4.53 | 2.52 |
| transformer_tuned | 8.20 | 4.13 | 2.47 |
| lightgbm_tuned | 9.07 | 5.38 | 10.14 |
