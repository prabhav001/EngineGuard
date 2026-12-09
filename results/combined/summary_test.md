# Combined benchmark: test engines

- Sources: results/baselines, results/deep (9 models)

| Model | Family | Cycle RMSE (mean ± sd over seeds) | 95% CI (engines resampled) | RMSE gap to best, 95% CI | Bias (+ = late) | NASA score | Window RMSE | Parameters | Train s | CPU ms / prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| transformer | deep | 5.14 ± 0.13 | 2.39 to 7.89 | best | +2.31 | 93 | 6.94 | 108,737 | 37.1 | 0.33 |
| dilated_glu | deep | 5.20 ± 0.04 | 2.36 to 7.77 | -0.11 to +0.35 | +2.16 | 93 | 6.58 | 149,761 | 31.5 | 0.91 |
| cnn | deep | 5.25 ± 0.11 | 2.45 to 7.80 | -0.09 to +0.41 | +2.33 | 95 | 6.68 | 54,561 | 37.3 | 0.09 |
| mlp | deep | 5.25 ± 0.04 | 2.81 to 7.74 | -0.14 to +0.42 | +2.81 | 97 | 6.46 | 263,681 | 30.8 | 0.04 |
| bilstm | deep | 5.30 ± 0.00 | 2.32 to 7.94 | -0.07 to +0.45 | +2.19 | 96 | 6.75 | 150,657 | 23.5 | 0.48 |
| lightgbm | tabular | 8.32 ± 0.16 | 5.40 to 10.40 | +0.93 to +8.01 | +4.76 | 209 | – | – | 0.1 | 1.01 |
| cnn_residual | deep | 8.74 ± 0.40 | 5.16 to 11.03 | +0.95 to +8.64 | +5.76 | 234 | 10.92 | 54,561 | 36.9 | 0.09 |
| cycle_only | tabular | 9.77 ± 0.00 | 2.08 to 15.77 | -2.13 to +7.88 | +7.01 | 274 | – | – | 0.0 | 0.26 |
| ridge | tabular | 10.13 ± 0.00 | 9.52 to 11.45 | +3.57 to +7.22 | +2.39 | 254 | – | – | 0.0 | 0.60 |

Cycle RMSE per engine (mean over seeds):

| Model | engine 11 | engine 14 | engine 15 |
| --- | --- | --- | --- |
| transformer | 7.88 | 4.20 | 2.39 |
| dilated_glu | 7.77 | 4.56 | 2.36 |
| cnn | 7.80 | 4.62 | 2.45 |
| mlp | 7.74 | 4.53 | 2.81 |
| bilstm | 7.94 | 4.65 | 2.32 |
| lightgbm | 8.82 | 5.40 | 10.40 |
| cnn_residual | 9.56 | 5.15 | 11.00 |
| cycle_only | 15.77 | 2.08 | 8.31 |
| ridge | 11.45 | 9.52 | 9.61 |
