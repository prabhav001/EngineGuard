# Combined benchmark: cross-validation

- Sources: results/baselines, results/deep, results/tuned (12 models)

| Model | Family | Cycle RMSE (mean ± sd over seeds) | Bias (+ = late) | NASA score | Window RMSE | Parameters | Train s | CPU ms / prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_residual | deep | 5.75 ± 0.07 | +0.20 | 218 | 7.19 | 54,561 | 27.2 | 0.09 |
| lightgbm_tuned | tabular | 5.97 ± 0.07 | -0.10 | 222 | – | – | 0.1 | 1.42 |
| lightgbm | tabular | 6.12 ± 0.03 | -0.19 | 230 | – | – | 0.1 | 1.38 |
| cnn_tuned | deep | 6.21 ± 0.05 | +0.50 | 253 | 7.01 | 41,041 | 27.1 | 0.06 |
| mlp | deep | 6.26 ± 0.02 | +0.55 | 257 | 7.16 | 263,681 | 25.6 | 0.04 |
| bilstm | deep | 6.27 ± 0.00 | +0.53 | 264 | 6.96 | 150,657 | 25.8 | 0.48 |
| cnn | deep | 6.28 ± 0.03 | +0.57 | 262 | 6.93 | 54,561 | 25.1 | 0.09 |
| dilated_glu | deep | 6.32 ± 0.04 | +0.47 | 265 | 6.92 | 149,761 | 30.9 | 0.90 |
| transformer_tuned | deep | 6.41 ± 0.05 | +0.72 | 277 | 7.25 | 28,769 | 32.8 | 0.24 |
| transformer | deep | 6.48 ± 0.05 | +0.50 | 280 | 7.40 | 108,737 | 37.3 | 0.34 |
| cycle_only | tabular | 10.77 ± 0.00 | -0.33 | 587 | – | – | 0.0 | 0.24 |
| ridge | tabular | 11.39 ± 0.00 | +0.90 | 682 | – | – | 0.0 | 0.58 |

Cycle RMSE per engine (mean over seeds):

| Model | engine 2 | engine 5 | engine 10 | engine 16 | engine 18 | engine 20 |
| --- | --- | --- | --- | --- | --- | --- |
| cnn_residual | 2.44 | 7.73 | 3.88 | 8.87 | 4.04 | 4.92 |
| lightgbm_tuned | 3.14 | 7.98 | 6.03 | 7.26 | 3.99 | 5.48 |
| lightgbm | 3.50 | 8.06 | 6.05 | 7.54 | 3.92 | 5.86 |
| cnn_tuned | 6.16 | 7.19 | 5.03 | 4.96 | 2.23 | 9.37 |
| mlp | 6.10 | 7.11 | 5.03 | 5.29 | 2.45 | 9.51 |
| bilstm | 6.93 | 6.57 | 4.82 | 4.55 | 2.66 | 9.87 |
| cnn | 6.79 | 6.70 | 5.00 | 4.80 | 2.53 | 9.70 |
| dilated_glu | 6.94 | 6.73 | 5.02 | 4.56 | 2.67 | 9.78 |
| transformer_tuned | 7.29 | 6.12 | 4.94 | 4.87 | 3.19 | 10.16 |
| transformer | 7.29 | 6.32 | 5.50 | 4.71 | 3.27 | 9.97 |
| cycle_only | 2.47 | 16.36 | 7.82 | 14.04 | 5.53 | 10.78 |
| ridge | 10.89 | 13.43 | 10.03 | 9.11 | 11.61 | 12.15 |
