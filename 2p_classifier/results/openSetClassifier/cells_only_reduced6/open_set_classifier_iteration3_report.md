# Open-set classifier, iteration 3: 6-feature set

Same pipeline as iterations 1 and 2: same 612 cells (179 labeled: 70 PV, 109 SST), leave-one-mouse-out evaluation, Platt calibration, 90% class-conditional conformal sets and Mahalanobis novelty check. **Only the feature set changes.**

Reproduce with:
`python classifier/open_set_classifier.py --feature-set reduced6`

| Iteration | Features | Output folder |
|---|---|---|
| 1 | 21 (F, Fc, spks) | `cells_only/` |
| 2 | 8 | `cells_only_reduced8/` |
| 3 | 6 | `cells_only_reduced6/` (this report) |

## 1. Features (6)

| Feature | Signal | What it measures |
|---|---|---|
| `pop_coupling` | spks | Correlation with the mean of all other ROIs (main PV vs SST axis) |
| `skewness` | spks | Sparseness of firing |
| `event_rate_hz` | spks | Active frames per second (activity density) |
| `lag1_autocorr` | spks | Whether events cluster in consecutive frames |
| `dff_std` | Fc | Size of ΔF/F fluctuations |
| `corr_with_Fneu` | Fc | Correlation with the cell's own neuropil trace |

**Dropped from iteration 2:** `Fc__snr` and `Fc__lag1_autocorr`. Across all 612 cells they correlated 0.85 and 0.94 with `spks__event_rate_hz`, with VIFs of 12 and 15.

Novelty is now 6-dimensional; the out-of-fold thresholds are about 4.5–5.2.

### Feature correlations (Pearson, all 612 cells, scaled per-cell values)

| | spks:pop_coupling | spks:skewness | spks:event_rate_hz | spks:lag1_autocorr | Fc:dff_std | Fc:corr_with_Fneu |
|---|---|---|---|---|---|---|
| **spks:pop_coupling** | 1.00 | -0.40 | 0.41 | 0.09 | 0.03 | 0.71 |
| **spks:skewness** | -0.40 | 1.00 | -0.86 | -0.27 | 0.19 | -0.57 |
| **spks:event_rate_hz** | 0.41 | -0.86 | 1.00 | 0.62 | -0.07 | 0.69 |
| **spks:lag1_autocorr** | 0.09 | -0.27 | 0.62 | 1.00 | 0.24 | 0.45 |
| **Fc:dff_std** | 0.03 | 0.19 | -0.07 | 0.24 | 1.00 | 0.04 |
| **Fc:corr_with_Fneu** | 0.71 | -0.57 | 0.69 | 0.45 | 0.04 | 1.00 |

**Collinearity:**
- Eigenvalues of the correlation matrix: 3.11, 1.22, 0.95, 0.49, 0.18, 0.05. The first three explain 88% of the variance.
- Participation ratio: 2.9 (iteration 2: 2.5). The 6 features are spread over more independent directions.

| Feature | VIF |
|---|---|
| spks:event_rate_hz | 11.9 |
| spks:skewness | 6.9 |
| Fc:corr_with_Fneu | 3.6 |
| spks:lag1_autocorr | 3.4 |
| spks:pop_coupling | 2.4 |
| Fc:dff_std | 1.2 |

The largest remaining redundancy is event rate vs skewness (r = −0.86). Max VIF fell from 32 (iteration 2) to 11.9. Matrices are saved in `feature_correlation_all_cells.csv` and `feature_correlation_labeled.csv`.

## 2. Results on labeled cells (leave-one-mouse-out)

| | All mice | 5882 | 5950 | 5952 | 5954 | 6878 |
|---|---|---|---|---|---|---|
| AUROC | 0.88 | 0.67 | 1.00 | 0.89 | 0.99 | 0.96 |
| Accuracy (threshold 0.5) | 0.86 | 0.66 | 0.95 | 0.84 | 0.85 | 0.90 |
| Balanced accuracy | 0.85 | 0.65 | 0.94 | 0.72 | 0.88 | 0.92 |
| Brier score | 0.13 | 0.28 | 0.07 | 0.12 | 0.10 | 0.11 |
| Coverage, PV | 0.90 | 0.62 | 1.00 | 0.67 | 1.00 | 1.00 |
| Coverage, SST | 0.91 | 0.69 | 1.00 | 0.89 | 1.00 | 0.93 |
| Committed (PV or SST call) | 62% | 86% | 51% | 88% | 75% | 44% |
| Accuracy when committed | 0.86 | 0.60 | 1.00 | 0.82 | 1.00 | 0.93 |

*Accuracy*: fraction of labeled cells whose forced PV/SST call (P(SST) > 0.5) is correct. *Balanced accuracy*: mean of PV recall and SST recall, so the larger SST class doesn't dominate. Both ignore the Unsure/Other decisions; those are covered by *committed* and *accuracy when committed*.

**Decisions on labeled cells:**

| True type | PV | SST | Unsure | Other |
|---|---|---|---|---|
| PV (70) | 53 | 7 | 7 | 3 |
| SST (109) | 9 | 42 | 53 | 5 |

**Calibration:**

| P(SST) bin | Cells | Mean P(SST) | Fraction actually SST |
|---|---|---|---|
| (-0.001, 0.2] | 27 | 0.09 | 0.04 |
| (0.2, 0.4] | 25 | 0.29 | 0.20 |
| (0.4, 0.6] | 25 | 0.50 | 0.48 |
| (0.6, 0.8] | 37 | 0.71 | 0.86 |
| (0.8, 1.0] | 65 | 0.90 | 0.91 |

As in iteration 2, the model is under-confident: mean confidence on labeled cells is 0.78 while accuracy is 0.86. So ECE (0.14) stays higher than iteration 1's.

## 3. Unlabeled cells (433)

| Prediction | Cells |
|---|---|
| PV | 143 |
| SST | 187 |
| Unsure | 81 |
| Other | 22 |

## 4. Comparison across iterations

**All mice:**

| Metric | It 1 (21) | It 2 (8) | It 3 (6) |
|---|---|---|---|
| AUROC | 0.809 | 0.868 | 0.876 |
| Balanced accuracy | 0.749 | 0.835 | 0.850 |
| Accuracy (threshold 0.5) | 0.765 | 0.849 | 0.860 |
| Brier score (lower is better) | 0.170 | 0.134 | 0.130 |
| Log-loss (lower is better) | 0.570 | 0.527 | 0.528 |
| ECE (lower is better) | 0.071 | 0.155 | 0.138 |
| Coverage, PV | 0.914 | 0.914 | 0.900 |
| Coverage, SST | 0.881 | 0.917 | 0.908 |
| Committed | 0.514 | 0.592 | 0.620 |
| Accuracy when committed | 0.859 | 0.868 | 0.856 |
| Unsure | 0.419 | 0.363 | 0.335 |
| Other | 0.067 | 0.045 | 0.045 |
| AURC (lower is better) | 0.180 | 0.142 | 0.136 |
| Accuracy, top 50% most confident | 0.856 | 0.911 | 0.922 |

**ΔAUROC** (paired bootstrap over labeled cells, 2,000 resamples, 95% CI):

| Comparison | ΔAUROC | 95% CI |
|---|---|---|
| Iteration 3 vs 2 | +0.008 | +0.002 to +0.016 |
| Iteration 3 vs 1 | +0.067 | +0.028 to +0.114 |

**By held-out mouse (AUROC / accuracy / balanced accuracy):**

| Mouse | It 1 | It 2 | It 3 |
|---|---|---|---|
| 5882 | 0.69 / 0.76 / 0.75 | 0.67 / 0.66 / 0.65 | 0.67 / 0.66 / 0.65 |
| 5950 | 1.00 / 0.86 / 0.83 | 1.00 / 0.95 / 0.94 | 1.00 / 0.95 / 0.94 |
| 5952 | 0.92 / 0.88 / 0.81 | 0.86 / 0.84 / 0.72 | 0.89 / 0.84 / 0.72 |
| 5954 | 0.97 / 0.70 / 0.77 | 0.98 / 0.80 / 0.85 | 0.99 / 0.85 / 0.88 |
| 6878 | 0.84 / 0.68 / 0.71 | 0.96 / 0.89 / 0.89 | 0.96 / 0.90 / 0.92 |

**Agreement between iterations 2 and 3:**
- P(SST) correlates 0.999 on labeled cells and 0.998 on unlabeled cells.
- Labeled cells called correctly:
  - 89 in both iterations, 81 in neither
  - 3 only in iteration 2, 6 only in iteration 3
- No unlabeled cell flips between PV and SST. The changes are at the Unsure and Other boundaries: 14 Unsure → SST, 9 PV → Unsure, 7 SST → Other.

### Per mouse, all iterations (counts: PV / SST / Unsure / Other)

Labeled cells use leave-one-mouse-out predictions; unlabeled cells use the final model.

| Mouse | Group | n | It1 PV/SST/Unsure/Other | It2 PV/SST/Unsure/Other | It3 PV/SST/Unsure/Other |
|---|---|---|---|---|---|
| 5882 | Labeled PV | 13 | 8/5/0/0 | 6/5/0/2 | 5/5/0/3 |
| 5882 | Labeled SST | 16 | 2/13/1/0 | 5/11/0/0 | 5/10/0/1 |
| 5882 | Unlabeled | 58 | 6/19/33/0 | 22/24/11/1 | 20/23/13/2 |
| 5950 | Labeled PV | 18 | 6/0/12/0 | 16/0/2/0 | 16/0/2/0 |
| 5950 | Labeled SST | 25 | 0/12/13/0 | 0/6/19/0 | 0/6/19/0 |
| 5950 | Unlabeled | 68 | 12/25/30/1 | 22/30/14/2 | 21/32/11/4 |
| 5952 | Labeled PV | 6 | 3/0/3/0 | 3/1/2/0 | 3/2/1/0 |
| 5952 | Labeled SST | 19 | 1/8/9/1 | 2/11/5/1 | 2/15/1/1 |
| 5952 | Unlabeled | 83 | 27/23/31/2 | 28/32/19/4 | 29/33/18/3 |
| 5954 | Labeled PV | 13 | 8/0/5/0 | 11/0/2/0 | 11/0/2/0 |
| 5954 | Labeled SST | 7 | 0/5/2/0 | 0/4/3/0 | 0/4/3/0 |
| 5954 | Unlabeled | 40 | 7/21/12/0 | 11/25/3/1 | 10/25/2/3 |
| 6878 | Labeled PV | 20 | 14/0/3/3 | 17/0/2/1 | 18/0/2/0 |
| 6878 | Labeled SST | 42 | 5/2/27/8 | 1/7/30/4 | 2/7/30/3 |
| 6878 | Unlabeled | 184 | 50/59/69/6 | 68/68/40/8 | 63/74/37/10 |
| All | Labeled PV | 70 | 39/5/23/3 | 53/6/8/3 | 53/7/7/3 |
| All | Labeled SST | 109 | 8/40/52/9 | 8/39/57/5 | 9/42/53/5 |
| All | Unlabeled | 433 | 102/147/175/9 | 151/179/87/16 | 143/187/81/22 |

## 5. Most confident matches (unlabeled cells)

Same criteria as iterations 1 and 2:
- single-class conformal set, and not novel
- P(call) ≥ 0.80
- 95% CI entirely on the predicted side of 0.5
- run agreement ≥ 0.80
- model spread ≤ 0.15

| | It 1 | It 2 | It 3 |
|---|---|---|---|
| Precision of PV calls on labeled cells | 16/17 (94%) | 22/23 (96%) | 23/24 (96%) |
| Precision of SST calls on labeled cells | 32/36 (89%) | 35/41 (85%) | 35/41 (85%) |
| Confident unlabeled cells, PV / SST | 34 / 142 | 47 / 158 | 47 / 155 |

All 197 unlabeled cells that are confident in both iterations 2 and 3 get the same call.

**Caveat:** precision on labeled cells is slightly optimistic in all iterations. The model-spread filter uses leave-one-mouse-out models, 4 of which saw each labeled cell's own mouse.

The full list is in `confident_matches.csv`. ROI = `unit_id`, the 0-based row in that mouse's `stat.npy`/`F.npy`.

### PV (all 47)

| Mouse | ROI | Call | P(call) | 95% CI | Run agreement | Model spread | Novelty | suite2p prob |
|---|---|---|---|---|---|---|---|---|
| 5952 | 249 | PV | 0.97 | 0.95–0.97 | 0.98 | 0.04 | 1.91 | 0.85 |
| 5950 | 100 | PV | 0.95 | 0.92–0.96 | 0.93 | 0.05 | 1.92 | 0.36 |
| 5954 | 204 | PV | 0.95 | 0.93–0.96 | 0.94 | 0.05 | 1.13 | 0.03 |
| 5950 | 153 | PV | 0.95 | 0.92–0.96 | 0.91 | 0.05 | 2.70 | 0.63 |
| 5952 | 276 | PV | 0.94 | 0.92–0.96 | 0.93 | 0.05 | 1.42 | 0.59 |
| 5950 | 177 | PV | 0.94 | 0.92–0.96 | 0.96 | 0.06 | 2.46 | 0.97 |
| 5950 | 106 | PV | 0.94 | 0.91–0.96 | 0.90 | 0.06 | 1.39 | 0.95 |
| 5952 | 32 | PV | 0.94 | 0.92–0.96 | 0.94 | 0.06 | 3.93 | 0.43 |
| 5952 | 75 | PV | 0.94 | 0.92–0.95 | 0.97 | 0.05 | 1.31 | 0.47 |
| 6878 | 259 | PV | 0.94 | 0.92–0.95 | 0.93 | 0.07 | 3.33 | 0.93 |
| 6878 | 546 | PV | 0.93 | 0.90–0.95 | 0.92 | 0.06 | 3.37 | 0.71 |
| 5950 | 186 | PV | 0.93 | 0.90–0.95 | 0.92 | 0.06 | 2.32 | 0.59 |
| 6878 | 261 | PV | 0.93 | 0.90–0.95 | 0.89 | 0.06 | 2.79 | 0.96 |
| 6878 | 241 | PV | 0.92 | 0.89–0.94 | 0.92 | 0.07 | 2.35 | 0.88 |
| 5882 | 109 | PV | 0.92 | 0.88–0.94 | 0.88 | 0.06 | 1.44 | 0.02 |
| 6878 | 285 | PV | 0.91 | 0.88–0.94 | 0.90 | 0.07 | 2.33 | 0.84 |
| 6878 | 555 | PV | 0.91 | 0.88–0.93 | 0.91 | 0.08 | 2.97 | 0.90 |
| 5954 | 218 | PV | 0.91 | 0.87–0.93 | 0.93 | 0.08 | 2.97 | 0.44 |
| 6878 | 550 | PV | 0.91 | 0.87–0.93 | 0.87 | 0.08 | 2.75 | 0.89 |
| 5950 | 75 | PV | 0.91 | 0.86–0.93 | 0.90 | 0.07 | 1.18 | 0.55 |
| 6878 | 281 | PV | 0.90 | 0.87–0.92 | 0.92 | 0.08 | 3.00 | 0.71 |
| 5952 | 53 | PV | 0.90 | 0.86–0.92 | 0.98 | 0.08 | 1.93 | 0.14 |
| 5950 | 166 | PV | 0.89 | 0.84–0.93 | 0.84 | 0.07 | 1.09 | 0.88 |
| 5950 | 145 | PV | 0.88 | 0.84–0.92 | 0.91 | 0.08 | 2.17 | 0.61 |
| 5954 | 198 | PV | 0.88 | 0.84–0.91 | 0.86 | 0.08 | 0.76 | 0.07 |
| 6878 | 590 | PV | 0.88 | 0.84–0.91 | 0.91 | 0.09 | 3.10 | 0.98 |
| 6878 | 128 | PV | 0.88 | 0.84–0.91 | 0.90 | 0.09 | 2.87 | 0.93 |
| 5952 | 222 | PV | 0.88 | 0.84–0.91 | 0.90 | 0.08 | 2.56 | 0.49 |
| 6878 | 239 | PV | 0.88 | 0.84–0.91 | 0.89 | 0.08 | 2.26 | 0.76 |
| 6878 | 269 | PV | 0.88 | 0.84–0.90 | 0.90 | 0.08 | 0.83 | 0.69 |
| 6878 | 596 | PV | 0.88 | 0.84–0.91 | 0.86 | 0.09 | 3.13 | 0.91 |
| 6878 | 151 | PV | 0.88 | 0.81–0.91 | 0.82 | 0.08 | 3.45 | 0.92 |
| 6878 | 280 | PV | 0.87 | 0.83–0.91 | 0.86 | 0.09 | 2.46 | 0.77 |
| 5952 | 236 | PV | 0.87 | 0.83–0.89 | 0.91 | 0.10 | 2.65 | 0.98 |
| 5952 | 293 | PV | 0.86 | 0.82–0.89 | 0.90 | 0.09 | 1.83 | 0.73 |
| 5882 | 35 | PV | 0.85 | 0.80–0.89 | 0.81 | 0.09 | 1.93 | 0.20 |
| 6878 | 511 | PV | 0.85 | 0.80–0.88 | 0.84 | 0.09 | 2.13 | 0.61 |
| 6878 | 166 | PV | 0.84 | 0.79–0.88 | 0.86 | 0.09 | 1.93 | 0.64 |
| 5952 | 228 | PV | 0.84 | 0.80–0.87 | 0.90 | 0.10 | 2.56 | 0.70 |
| 5954 | 200 | PV | 0.84 | 0.78–0.88 | 0.87 | 0.09 | 1.03 | 0.02 |
| 6878 | 278 | PV | 0.83 | 0.77–0.87 | 0.81 | 0.10 | 2.62 | 0.96 |
| 5950 | 72 | PV | 0.83 | 0.77–0.89 | 0.80 | 0.09 | 1.55 | 0.98 |
| 5952 | 132 | PV | 0.82 | 0.76–0.87 | 0.83 | 0.10 | 1.14 | 0.39 |
| 6878 | 264 | PV | 0.82 | 0.78–0.86 | 0.86 | 0.10 | 2.05 | 0.67 |
| 5882 | 144 | PV | 0.82 | 0.77–0.86 | 0.80 | 0.10 | 2.82 | 0.52 |
| 5882 | 37 | PV | 0.81 | 0.75–0.86 | 0.84 | 0.09 | 1.10 | 0.73 |
| 6878 | 446 | PV | 0.80 | 0.75–0.85 | 0.81 | 0.09 | 1.84 | 0.73 |

### SST (top 30 of 155, by P(call))

| Mouse | ROI | Call | P(call) | 95% CI | Run agreement | Model spread | Novelty | suite2p prob |
|---|---|---|---|---|---|---|---|---|
| 6878 | 368 | SST | 1.00 | 1.00–1.00 | 1.00 | 0.00 | 4.33 | 0.86 |
| 5882 | 102 | SST | 1.00 | 0.99–1.00 | 1.00 | 0.01 | 2.10 | 0.67 |
| 5882 | 78 | SST | 0.99 | 0.98–0.99 | 0.99 | 0.02 | 2.71 | 0.21 |
| 5954 | 206 | SST | 0.99 | 0.98–0.99 | 0.99 | 0.02 | 2.32 | 0.01 |
| 5952 | 1 | SST | 0.99 | 0.97–0.99 | 0.94 | 0.02 | 2.28 | 0.94 |
| 5952 | 109 | SST | 0.99 | 0.98–0.99 | 0.99 | 0.02 | 2.11 | 0.78 |
| 5952 | 107 | SST | 0.99 | 0.97–0.99 | 1.00 | 0.02 | 1.76 | 0.95 |
| 5882 | 158 | SST | 0.98 | 0.98–0.99 | 1.00 | 0.02 | 3.23 | 0.63 |
| 6878 | 448 | SST | 0.98 | 0.98–0.99 | 1.00 | 0.02 | 3.29 | 0.50 |
| 6878 | 387 | SST | 0.98 | 0.98–0.99 | 1.00 | 0.02 | 3.03 | 0.78 |
| 5950 | 149 | SST | 0.98 | 0.97–0.99 | 1.00 | 0.02 | 3.90 | 0.77 |
| 6878 | 307 | SST | 0.98 | 0.97–0.99 | 0.98 | 0.03 | 2.38 | 0.80 |
| 5882 | 154 | SST | 0.98 | 0.97–0.98 | 0.99 | 0.02 | 3.05 | 0.60 |
| 5952 | 99 | SST | 0.98 | 0.97–0.98 | 1.00 | 0.03 | 2.36 | 0.92 |
| 5882 | 177 | SST | 0.98 | 0.97–0.98 | 1.00 | 0.04 | 1.68 | 0.66 |
| 5954 | 91 | SST | 0.98 | 0.96–0.99 | 0.91 | 0.04 | 2.54 | 0.97 |
| 5954 | 110 | SST | 0.98 | 0.97–0.98 | 1.00 | 0.02 | 2.93 | 0.77 |
| 5882 | 92 | SST | 0.98 | 0.97–0.98 | 0.99 | 0.02 | 3.80 | 0.92 |
| 5952 | 65 | SST | 0.97 | 0.96–0.98 | 1.00 | 0.03 | 2.36 | 0.97 |
| 5954 | 199 | SST | 0.97 | 0.96–0.98 | 1.00 | 0.03 | 3.60 | 0.60 |
| 5950 | 77 | SST | 0.97 | 0.95–0.98 | 0.97 | 0.03 | 1.33 | 0.97 |
| 5952 | 86 | SST | 0.97 | 0.95–0.98 | 0.97 | 0.05 | 2.13 | 0.76 |
| 5882 | 127 | SST | 0.97 | 0.95–0.98 | 0.96 | 0.04 | 2.78 | 0.91 |
| 6878 | 112 | SST | 0.97 | 0.95–0.98 | 1.00 | 0.03 | 2.30 | 0.54 |
| 6878 | 386 | SST | 0.97 | 0.96–0.97 | 1.00 | 0.03 | 2.34 | 0.88 |
| 5952 | 142 | SST | 0.96 | 0.95–0.97 | 0.99 | 0.04 | 1.70 | 0.74 |
| 5950 | 57 | SST | 0.96 | 0.95–0.97 | 0.98 | 0.03 | 2.93 | 0.95 |
| 5882 | 168 | SST | 0.96 | 0.95–0.97 | 1.00 | 0.05 | 1.80 | 0.68 |
| 5952 | 183 | SST | 0.96 | 0.95–0.97 | 1.00 | 0.03 | 2.60 | 0.77 |
| 6878 | 72 | SST | 0.96 | 0.95–0.97 | 1.00 | 0.04 | 1.32 | 0.89 |

## 6. Takeaways

- **Iteration 3 matches iteration 2** (ΔAUROC +0.008, CI +0.002 to +0.016) with 2 fewer features and lower collinearity. Fc SNR and Fc lag-1 carried no information beyond event rate.
- **5882 and the SST class remain the weak points in all three iterations.**
  - 5882: AUROC about 0.67, PV coverage 0.62.
  - SST: about half of SST cells are Unsure.
- **Calibration is under-confident in both reduced models.** Recalibrating on outer-fold predictions is the next fix.
