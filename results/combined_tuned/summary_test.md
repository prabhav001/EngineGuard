# Combined benchmark: test engines

- Sources: results/baselines, results/deep, results/tuned (12 models)

| Model | Family | Cycle RMSE (mean ± sd over seeds) | 95% CI (engines resampled) | RMSE gap to best, 95% CI | Bias (+ = late) | NASA score | Window RMSE | Parameters | Train s | CPU ms / prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_tuned | deep | 5.12 ± 0.02 | 2.52 to 7.54 | best | +2.33 | 93 | 6.40 | 41,041 | 23.2 | 0.08 |
| transformer | deep | 5.14 ± 0.13 | 2.39 to 7.89 | -0.32 to +0.34 | +2.31 | 93 | 6.94 | 108,737 | 37.1 | 0.33 |
| dilated_glu | deep | 5.20 ± 0.04 | 2.36 to 7.77 | -0.16 to +0.23 | +2.16 | 93 | 6.58 | 149,761 | 31.5 | 0.91 |
| cnn | deep | 5.25 ± 0.11 | 2.45 to 7.80 | -0.07 to +0.26 | +2.33 | 95 | 6.68 | 54,561 | 37.3 | 0.09 |
| mlp | deep | 5.25 ± 0.04 | 2.81 to 7.74 | +0.00 to +0.29 | +2.81 | 97 | 6.46 | 263,681 | 30.8 | 0.04 |
| transformer_tuned | deep | 5.27 ± 0.04 | 2.47 to 8.20 | -0.39 to +0.66 | +2.49 | 98 | 7.08 | 28,769 | 37.0 | 0.28 |
| bilstm | deep | 5.30 ± 0.00 | 2.32 to 7.94 | -0.19 to +0.40 | +2.19 | 96 | 6.75 | 150,657 | 23.5 | 0.48 |
| lightgbm_tuned | tabular | 8.28 ± 0.08 | 5.38 to 10.14 | +0.85 to +7.62 | +5.14 | 208 | – | – | 0.2 | 1.48 |
| lightgbm | tabular | 8.32 ± 0.16 | 5.40 to 10.40 | +0.87 to +7.88 | +4.76 | 209 | – | – | 0.1 | 1.01 |
| cnn_residual | deep | 8.74 ± 0.40 | 5.16 to 11.03 | +0.63 to +8.51 | +5.76 | 234 | 10.92 | 54,561 | 36.9 | 0.09 |
| cycle_only | tabular | 9.77 ± 0.00 | 2.08 to 15.77 | -2.44 to +8.22 | +7.01 | 274 | – | – | 0.0 | 0.26 |
| ridge | tabular | 10.13 ± 0.00 | 9.52 to 11.45 | +3.91 to +7.09 | +2.39 | 254 | – | – | 0.0 | 0.60 |

Cycle RMSE per engine (mean over seeds):

| Model | engine 11 | engine 14 | engine 15 |
| --- | --- | --- | --- |
| cnn_tuned | 7.54 | 4.53 | 2.52 |
| transformer | 7.88 | 4.20 | 2.39 |
| dilated_glu | 7.77 | 4.56 | 2.36 |
| cnn | 7.80 | 4.62 | 2.45 |
| mlp | 7.74 | 4.53 | 2.81 |
| transformer_tuned | 8.20 | 4.13 | 2.47 |
| bilstm | 7.94 | 4.65 | 2.32 |
| lightgbm_tuned | 9.07 | 5.38 | 10.14 |
| lightgbm | 8.82 | 5.40 | 10.40 |
| cnn_residual | 9.56 | 5.15 | 11.00 |
| cycle_only | 15.77 | 2.08 | 8.31 |
| ridge | 11.45 | 9.52 | 9.61 |
