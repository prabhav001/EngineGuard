# Benchmark: test engines

- Code: commit `4dc16a04d35a`
- Data: `N-CMAPSS_DS02-006.h5`, SHA-256 `47971a68b239ecb7`
- Config: `configs/benchmark.yaml`; seeds [42, 43, 44]; models: cnn, transformer, mlp, bilstm, dilated_glu, cnn_residual
- Hardware: CPU Intel64 Family 6 Model 183 Stepping 1, GenuineIntel (32 threads), Windows; deep models on NVIDIA GeForce RTX 4090, torch 2.15.0+cu132

| Model | Family | Cycle RMSE (mean ± sd over seeds) | 95% CI (engines resampled) | RMSE gap to best, 95% CI | Bias (+ = late) | NASA score | Window RMSE | Parameters | Train s | CPU ms / prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| transformer | deep | 5.14 ± 0.13 | 2.39 to 7.89 | best | +2.31 | 93 | 6.94 | 108,737 | 37.1 | 0.33 |
| dilated_glu | deep | 5.20 ± 0.04 | 2.36 to 7.77 | -0.11 to +0.35 | +2.16 | 93 | 6.58 | 149,761 | 31.5 | 0.91 |
| cnn | deep | 5.25 ± 0.11 | 2.45 to 7.80 | -0.09 to +0.41 | +2.33 | 95 | 6.68 | 54,561 | 37.3 | 0.09 |
| mlp | deep | 5.25 ± 0.04 | 2.81 to 7.74 | -0.14 to +0.42 | +2.81 | 97 | 6.46 | 263,681 | 30.8 | 0.04 |
| bilstm | deep | 5.30 ± 0.00 | 2.32 to 7.94 | -0.07 to +0.45 | +2.19 | 96 | 6.75 | 150,657 | 23.5 | 0.48 |
| cnn_residual | deep | 8.74 ± 0.40 | 5.16 to 11.03 | +0.95 to +8.64 | +5.76 | 234 | 10.92 | 54,561 | 36.9 | 0.09 |

Cycle RMSE per engine (mean over seeds):

| Model | engine 11 | engine 14 | engine 15 |
| --- | --- | --- | --- |
| transformer | 7.88 | 4.20 | 2.39 |
| dilated_glu | 7.77 | 4.56 | 2.36 |
| cnn | 7.80 | 4.62 | 2.45 |
| mlp | 7.74 | 4.53 | 2.81 |
| bilstm | 7.94 | 4.65 | 2.32 |
| cnn_residual | 9.56 | 5.15 | 11.00 |
