# Hyperparameter search (cross-validation only)

- Config: `configs/benchmark.yaml`; seed 42; objective: pooled leave-one-engine-out cycle RMSE, one seed per trial
- The best CV RMSE is the minimum over many trials on six engines, so it is optimistic: re-evaluate the winners with 3 seeds before comparing.

| Model | Trials | Completed | Pruned | Best CV RMSE | Median completed trial |
| --- | --- | --- | --- | --- | --- |
| lightgbm | 60 | 60 | 0 | 5.889 | 6.024 |
| cnn | 60 | 29 | 30 | 6.158 | 6.211 |
| transformer | 60 | 26 | 33 | 6.351 | 6.415 |
