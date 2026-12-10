# Benchmark: cross-validation

- Code: commit `9aa04fbf92d8`
- Data: `N-CMAPSS_DS02-006.h5`, SHA-256 `47971a68b239ecb7`
- Config: `configs/tuned.yaml`; seeds [42, 43, 44]; models: lightgbm_tuned, cnn_tuned, transformer_tuned
- Hardware: CPU Intel64 Family 6 Model 183 Stepping 1, GenuineIntel (32 threads), Windows; deep models on NVIDIA GeForce RTX 4090, torch 2.15.0+cu132

| Model | Family | Cycle RMSE (mean ± sd over seeds) | Bias (+ = late) | NASA score | Window RMSE | Parameters | Train s | CPU ms / prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm_tuned | tabular | 5.97 ± 0.07 | -0.10 | 222 | – | – | 0.1 | 1.42 |
| cnn_tuned | deep | 6.21 ± 0.05 | +0.50 | 253 | 7.01 | 41,041 | 27.1 | 0.06 |
| transformer_tuned | deep | 6.41 ± 0.05 | +0.72 | 277 | 7.25 | 28,769 | 32.8 | 0.24 |

Cycle RMSE per engine (mean over seeds):

| Model | engine 2 | engine 5 | engine 10 | engine 16 | engine 18 | engine 20 |
| --- | --- | --- | --- | --- | --- | --- |
| lightgbm_tuned | 3.14 | 7.98 | 6.03 | 7.26 | 3.99 | 5.48 |
| cnn_tuned | 6.16 | 7.19 | 5.03 | 4.96 | 2.23 | 9.37 |
| transformer_tuned | 7.29 | 6.12 | 4.94 | 4.87 | 3.19 | 10.16 |
