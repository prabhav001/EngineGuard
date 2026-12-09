# How our numbers compare with published papers

Several papers report results on the same dataset and the same test engines (11, 14, 15). It is
tempting to put their numbers in one table with ours and declare a winner. That would be
misleading, and this page explains why and what we can say instead.

## Why you can't just compare numbers

A score such as "RMSE 6.5" depends on choices the authors make before training:

- **Sampling rate.** The raw data is 1 reading per second. We keep every 10th reading. Others
  may keep more or fewer.
- **Window length and stride.** How many readings a model sees at once, and how far the window
  moves each step. This changes how many test examples there are and which ones.
- **RUL cap.** Some authors cap the target (for example, "any RUL above 60 counts as 60"), which
  makes the task easier. Others don't.
- **What one test example is.** *Per window* means every window is scored. *Per flight cycle*
  (our main metric) means one prediction per flight, at its end, averaged from that flight's
  windows. The same model gets different RMSE under the two.

If two papers differ in any of these, their numbers measure different things.

## What the THGNN paper reports

We read Table 5 of Wen et al., *Temporal and Heterogeneous Graph Neural Network for Remaining
Useful Life Prediction* (arXiv 2405.04336, version v3, 6 Aug 2025). It uses the same DS02 file
and the same split as we do: train on units 2, 5, 10, 16, 18, 20 and test on units 11, 14, 15.

"WT" in the table means the three test engines combined. RMSE (lower is better):

| Method | Unit 11 | Unit 14 | Unit 15 | WT (all three) |
| --- | --- | --- | --- | --- |
| THGNN (the paper's own method) | 4.63 | 5.64 | 4.06 | 5.59 |
| LOGO | 5.73 | 6.72 | 4.54 | 6.07 |
| Informer + RevIN | 5.97 | 7.29 | 4.78 | 5.93 |
| Transformer | 5.86 | 7.69 | 5.34 | 6.54 |
| 2D-CNN | 6.38 | 7.20 | 5.20 | 6.99 |
| Hybrid | 7.86 | 8.11 | 5.79 | 8.06 |
| BLSTM | 8.76 | 8.51 | 5.41 | 8.26 |

(A few of the 20 methods in the paper's table are shown. The paper says most baselines are
reproduced from an earlier study, LOGO, and not rerun.)

The numbers we had earlier from a secondhand source (THGNN 5.59, Transformer 6.54, 2D-CNN 6.99,
Hybrid 8.06, BLSTM 8.26) match the paper's WT column exactly.

## What the paper does *not* tell us

- **Sampling rate:** not stated. It says only that the data is subsampled into five subsets
  and the results are averaged over them.
- **Window length for this dataset:** not stated (the only value given, 50, is for a different
  dataset).
- **Stride and RUL cap:** not stated.
- **Per window or per flight?** The paper does not say. Its formula averages over "samples", and
  the test-sample counts it lists (for example 6,630 for unit 11) are far more than the number of
  flights, so it looks like **per window**. That is our reading, not the paper's wording.

## Putting our results beside theirs, carefully

The closest thing we report is **window RMSE**, which scores every window like the papers
appear to. On the three test engines:

| Our model | Window RMSE (test) | Cycle RMSE (test) |
| --- | --- | --- |
| mlp | 6.46 | 5.25 |
| dilated_glu | 6.58 | 5.20 |
| cnn | 6.68 | 5.25 |
| bilstm | 6.75 | 5.30 |
| transformer | 6.94 | 5.14 |

These sit in the same range as published Transformer (6.54) and 2D-CNN (6.99) results and
above THGNN (5.59). **We can't claim to beat or lose to any of them**, because the windows,
stride and sampling differ and the paper's protocol is incomplete. What is safe to say:

- Our window RMSE is in the same range as published deep models.
- Our cycle RMSE is lower than our window RMSE for every deep model. Averaging a flight's window
  predictions cancels some of the noise, so the two numbers must not be mixed.
- To compare fairly, we'd have to reimplement a paper's method and run it under our protocol.
  That is the "stretch goal" in the build guide.

## One more thing the data shows

`cycle_only` (flight count, no sensors) scores 2.08 on engine 14, better than every sensor model
there (4.2 to 5.4). On engines 11 and 15 it does far worse (15.8 and 8.3). So one engine's
score can be flattering, and that is why we report per-engine errors and not one average.
