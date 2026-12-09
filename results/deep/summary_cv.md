# Benchmark: cross-validation

- Code: commit `4dc16a04d35a`
- Data: `N-CMAPSS_DS02-006.h5`, SHA-256 `47971a68b239ecb7`
- Config: `configs/benchmark.yaml`; seeds [42, 43, 44]; models: cnn, transformer, mlp, bilstm, dilated_glu, cnn_residual
- Hardware: CPU Intel64 Family 6 Model 183 Stepping 1, GenuineIntel (32 threads), Windows; deep models on NVIDIA GeForce RTX 4090, torch 2.15.0+cu132

| Model | Family | Cycle RMSE (mean ± sd over seeds) | Bias (+ = late) | NASA score | Window RMSE | Parameters | Train s | CPU ms / prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_residual | deep | 5.75 ± 0.07 | +0.20 | 218 | 7.19 | 54,561 | 27.2 | 0.09 |
| mlp | deep | 6.26 ± 0.02 | +0.55 | 257 | 7.16 | 263,681 | 25.6 | 0.04 |
| bilstm | deep | 6.27 ± 0.00 | +0.53 | 264 | 6.96 | 150,657 | 25.8 | 0.48 |
| cnn | deep | 6.28 ± 0.03 | +0.57 | 262 | 6.93 | 54,561 | 25.1 | 0.09 |
| dilated_glu | deep | 6.32 ± 0.04 | +0.47 | 265 | 6.92 | 149,761 | 30.9 | 0.90 |
| transformer | deep | 6.48 ± 0.05 | +0.50 | 280 | 7.40 | 108,737 | 37.3 | 0.34 |

Cycle RMSE per engine (mean over seeds):

| Model | engine 2 | engine 5 | engine 10 | engine 16 | engine 18 | engine 20 |
| --- | --- | --- | --- | --- | --- | --- |
| cnn_residual | 2.44 | 7.73 | 3.88 | 8.87 | 4.04 | 4.92 |
| mlp | 6.10 | 7.11 | 5.03 | 5.29 | 2.45 | 9.51 |
| bilstm | 6.93 | 6.57 | 4.82 | 4.55 | 2.66 | 9.87 |
| cnn | 6.79 | 6.70 | 5.00 | 4.80 | 2.53 | 9.70 |
| dilated_glu | 6.94 | 6.73 | 5.02 | 4.56 | 2.67 | 9.78 |
| transformer | 7.29 | 6.32 | 5.50 | 4.71 | 3.27 | 9.97 |
