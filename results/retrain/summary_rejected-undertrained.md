# Retraining decision: rejected-undertrained

**REJECTED: the champion stays**

- Challenger: `cnn`, seed 43, 1 epochs, trained on engines [2, 5, 10, 16]
- Champion: engineguard-rul@champion v2
- Compared on 116 flights from calibration engines [18, 20], which neither model trained on

| Gate | Rule | Result | Passed |
| --- | --- | --- | --- |
| Accuracy | 95% CI of the RMSE difference (challenger - champion) not entirely above 0 | RMSE 7.77 vs 7.06; difference CI -0.30 to +1.75 | yes |
| Safety | NASA score at most 5% above the champion's | 125 vs 105 | **no** |
| Calibration | coverage on the calibration engines at least 85%; out-of-sample coverage within 5 points of the champion's | in-sample 91.4%; out-of-sample 75.9% (champion 76.8%) | yes |
| Contract | same input columns and window length; API smoke test passes | same schema; API smoke test passed | yes |
