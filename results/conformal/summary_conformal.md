# Conformal intervals (90% target)

- Point model: `cnn` (and LightGBM); seed 42; 15 calibration pairs of engines [2, 5, 10, 16, 18, 20]
- Test engines: [11, 14, 15]. Coverage is the share of flights whose true RUL falls inside the band; width is in flight cycles.
- Range over pairs: lowest and highest coverage across calibration pairs.

## By overall

| Method | Coverage | Range over pairs | Mean width | Flights |
| --- | --- | --- | --- | --- |
| cnn_mondrian_rul | 86.6% | 70.3% to 100.0% | 16.3 | 172 |
| cnn_split | 92.7% | 80.2% to 98.3% | 21.6 | 172 |
| lgbm_cqr | 70.7% | 28.5% to 98.3% | 22.8 | 172 |
| lgbm_split | 83.8% | 68.6% to 99.4% | 22.3 | 172 |

## By engine

| Method | unit | Coverage | Range over pairs | Mean width | Flights |
| --- | --- | --- | --- | --- | --- |
| cnn_mondrian_rul | 11 | 64.5% | 32.7% to 100.0% | 15.6 | 49 |
| cnn_mondrian_rul | 14 | 93.1% | 81.8% to 100.0% | 18.0 | 66 |
| cnn_mondrian_rul | 15 | 98.1% | 89.5% to 100.0% | 15.0 | 57 |
| cnn_split | 11 | 82.2% | 51.0% to 100.0% | 21.5 | 49 |
| cnn_split | 14 | 94.4% | 86.4% to 100.0% | 21.7 | 66 |
| cnn_split | 15 | 99.8% | 96.5% to 100.0% | 21.5 | 57 |
| lgbm_cqr | 11 | 64.5% | 6.1% to 100.0% | 22.1 | 49 |
| lgbm_cqr | 14 | 68.4% | 42.4% to 100.0% | 20.7 | 66 |
| lgbm_cqr | 15 | 78.8% | 28.1% to 100.0% | 25.8 | 57 |
| lgbm_split | 11 | 76.1% | 49.0% to 100.0% | 22.1 | 49 |
| lgbm_split | 14 | 94.9% | 84.8% to 100.0% | 22.4 | 66 |
| lgbm_split | 15 | 77.5% | 61.4% to 100.0% | 22.3 | 57 |

## By flight class

| Method | Fc | Coverage | Range over pairs | Mean width | Flights |
| --- | --- | --- | --- | --- | --- |
| cnn_mondrian_rul | 1 | 93.1% | 81.8% to 100.0% | 18.0 | 66 |
| cnn_mondrian_rul | 2 | 98.1% | 89.5% to 100.0% | 15.0 | 57 |
| cnn_mondrian_rul | 3 | 64.5% | 32.7% to 100.0% | 15.6 | 49 |
| cnn_split | 1 | 94.4% | 86.4% to 100.0% | 21.7 | 66 |
| cnn_split | 2 | 99.8% | 96.5% to 100.0% | 21.5 | 57 |
| cnn_split | 3 | 82.2% | 51.0% to 100.0% | 21.5 | 49 |
| lgbm_cqr | 1 | 68.4% | 42.4% to 100.0% | 20.7 | 66 |
| lgbm_cqr | 2 | 78.8% | 28.1% to 100.0% | 25.8 | 57 |
| lgbm_cqr | 3 | 64.5% | 6.1% to 100.0% | 22.1 | 49 |
| lgbm_split | 1 | 94.9% | 84.8% to 100.0% | 22.4 | 66 |
| lgbm_split | 2 | 77.5% | 61.4% to 100.0% | 22.3 | 57 |
| lgbm_split | 3 | 76.1% | 49.0% to 100.0% | 22.1 | 49 |

## By rul bin

| Method | rul_bin | Coverage | Range over pairs | Mean width | Flights |
| --- | --- | --- | --- | --- | --- |
| cnn_mondrian_rul | 0-20 | 84.8% | 60.0% to 100.0% | 6.1 | 60 |
| cnn_mondrian_rul | 20-40 | 85.3% | 66.7% to 100.0% | 15.5 | 60 |
| cnn_mondrian_rul | 40+ | 90.3% | 76.9% to 100.0% | 29.1 | 52 |
| cnn_split | 0-20 | 100.0% | 100.0% to 100.0% | 19.4 | 60 |
| cnn_split | 20-40 | 95.8% | 75.0% to 100.0% | 22.7 | 60 |
| cnn_split | 40+ | 80.8% | 63.5% to 94.2% | 22.7 | 52 |
| lgbm_cqr | 0-20 | 77.7% | 5.0% to 100.0% | 23.4 | 60 |
| lgbm_cqr | 20-40 | 62.8% | 5.0% to 100.0% | 19.4 | 60 |
| lgbm_cqr | 40+ | 71.9% | 46.2% to 98.1% | 26.1 | 52 |
| lgbm_split | 0-20 | 100.0% | 100.0% to 100.0% | 20.3 | 60 |
| lgbm_split | 20-40 | 89.1% | 63.3% to 100.0% | 23.4 | 60 |
| lgbm_split | 40+ | 59.0% | 38.5% to 98.1% | 23.4 | 52 |
