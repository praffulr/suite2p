# Open-set classifier, iteration 2: reduced 8-feature set

Same pipeline as iteration 1 (`results/openSetClassifier/cells_only/`): same 612 cells (179 labeled: 70 PV, 109 SST), same leave-one-mouse-out evaluation, calibration, 90% conformal sets and novelty check. **The only change is the feature set**: 8 features instead of 21.

Reproduce with:
`python classifier/open_set_classifier.py --feature-set reduced8`

## 1. Features (8)

| Feature | Signal | What it measures |
|---|---|---|
| `pop_coupling` | spks | Correlation with the mean of all other ROIs (main PV vs SST axis) |
| `skewness` | spks | Sparseness of firing |
| `event_rate_hz` | spks | Active frames per second |
| `lag1_autocorr` | spks | Whether events cluster in consecutive frames |
| `snr` | Fc | Peak ΔF/F relative to noise |
| `dff_std` | Fc | Size of ΔF/F fluctuations |
| `corr_with_Fneu` | Fc | Correlation with the cell's own neuropil trace |
| `lag1_autocorr` | Fc | Smoothness, reflecting transient kinetics |

Dropped from iteration 1:
- **All F features.** F = Fc + 0.7·Fneu, so F adds only neuropil.
- **`Fc__pop_coupling` and all three `mean_pairwise_corr`.** These correlate 0.94–1.00 with `spks__pop_coupling`.
- **`Fc__skewness`.** Weak.
- **`Fc__frac_negative`.** Almost always 0.
- **`mean_spks`.** Its amplitude depends on expression level.

Scaling, per-cell aggregation and the novelty distance are unchanged. The novelty space is now 8-dimensional, so the out-of-fold thresholds are about 4.8–5.5 (iteration 1: about 6.8–9.8).

## 2. Results on labeled cells (leave-one-mouse-out)

| | All mice | 5882 | 5950 | 5952 | 5954 | 6878 |
|---|---|---|---|---|---|---|
| AUROC | 0.87 | 0.67 | 1.00 | 0.86 | 0.98 | 0.96 |
| Accuracy (threshold 0.5) | 0.85 | 0.66 | 0.95 | 0.84 | 0.80 | 0.89 |
| Balanced accuracy | 0.84 | 0.65 | 0.94 | 0.72 | 0.85 | 0.89 |
| Brier score | 0.13 | 0.28 | 0.07 | 0.12 | 0.12 | 0.12 |
| Coverage, PV | 0.91 | 0.62 | 1.00 | 0.83 | 1.00 | 1.00 |
| Coverage, SST | 0.92 | 0.69 | 1.00 | 0.89 | 1.00 | 0.95 |
| Committed (PV or SST call) | 59% | 93% | 51% | 68% | 75% | 40% |
| Accuracy when committed | 0.87 | 0.63 | 1.00 | 0.82 | 1.00 | 0.96 |

*Accuracy*: fraction of labeled cells whose forced PV/SST call (P(SST) > 0.5) is correct. *Balanced accuracy*: mean of PV recall and SST recall, so the larger SST class doesn't dominate. Both ignore the Unsure/Other decisions; those are covered by *committed* and *accuracy when committed*.

**Decisions on labeled cells:**

| True type | PV | SST | Unsure | Other |
|---|---|---|---|---|
| PV (70) | 53 | 6 | 8 | 3 |
| SST (109) | 8 | 39 | 57 | 5 |

**Calibration:**

| P(SST) bin | Cells | Mean P(SST) | Fraction actually SST |
|---|---|---|---|
| (-0.001, 0.2] | 26 | 0.09 | 0.08 |
| (0.2, 0.4] | 24 | 0.29 | 0.17 |
| (0.4, 0.6] | 28 | 0.50 | 0.46 |
| (0.6, 0.8] | 38 | 0.71 | 0.87 |
| (0.8, 1.0] | 63 | 0.89 | 0.90 |

The model is **under-confident**: on labeled cells, mean confidence is 0.78 while accuracy is 0.85. This is why ECE (0.16) is higher than in iteration 1, even though accuracy and Brier score are better. Platt scaling is fitted on inner-fold models trained on one fewer mouse, which are weaker than the final model.

## 3. Unlabeled cells (433)

| Prediction | Cells |
|---|---|
| PV | 151 |
| SST | 179 |
| Unsure | 87 |
| Other | 16 |

## 4. Comparison with iteration 1 (21 features)

| Metric (all mice) | Iteration 1 (21 features) | Iteration 2 (8 features) | Change |
|---|---|---|---|
| AUROC | 0.809 | 0.868 | +0.059 |
| Balanced accuracy | 0.749 | 0.835 | +0.087 |
| Accuracy (threshold 0.5) | 0.765 | 0.849 | +0.084 |
| Brier score (lower is better) | 0.170 | 0.134 | -0.036 |
| Log-loss (lower is better) | 0.570 | 0.527 | -0.043 |
| ECE (lower is better) | 0.071 | 0.155 | +0.084 |
| Coverage, PV | 0.914 | 0.914 | +0.000 |
| Coverage, SST | 0.881 | 0.917 | +0.037 |
| Committed | 0.514 | 0.592 | +0.078 |
| Accuracy when committed | 0.859 | 0.868 | +0.009 |
| Unsure | 0.419 | 0.363 | -0.056 |
| Other | 0.067 | 0.045 | -0.022 |
| AURC (lower is better) | 0.180 | 0.142 | -0.038 |

- **AUROC gain:** paired bootstrap over labeled cells (2,000 resamples) gives ΔAUROC = +0.059, 95% CI [+0.020, +0.106].
- **By mouse:**
  - 6878 improves the most (AUROC 0.84 → 0.96).
  - 5952 (0.92 → 0.86) and 5882 (0.69 → 0.67) get worse.
  - 5882 is again the weakest mouse; its PV coverage stays at 0.62.

## 5. Most confident matches (unlabeled cells)

Same criteria as iteration 1:
- single-class conformal set, and not novel
- P(call) ≥ 0.80
- 95% CI entirely on the predicted side of 0.5
- run agreement ≥ 0.80
- model spread ≤ 0.15

**Precision of these criteria on labeled cells:**
- PV calls: 22 of 23 correct (96%)
- SST calls: 35 of 41 correct (85%)

Iteration 1, for comparison: PV 16 of 17 (94%), SST 32 of 36 (89%). Iteration 2 lets more cells through at similar precision.

**205 unlabeled cells pass: 47 PV and 158 SST.** All 147 cells that are confident in both iterations get the same call in both.

The full list is in `confident_matches.csv`. ROI = `unit_id`, the 0-based row in that mouse's `stat.npy`/`F.npy`.

### PV (all 47)

| Mouse | ROI | Call | P(call) | 95% CI | Run agreement | Model spread | Novelty | suite2p prob |
|---|---|---|---|---|---|---|---|---|
| 5952 | 249 | PV | 0.96 | 0.95–0.97 | 0.98 | 0.04 | 3.12 | 0.85 |
| 6878 | 259 | PV | 0.94 | 0.92–0.96 | 0.93 | 0.07 | 3.36 | 0.93 |
| 5950 | 177 | PV | 0.94 | 0.92–0.96 | 0.96 | 0.07 | 2.62 | 0.97 |
| 5950 | 153 | PV | 0.94 | 0.92–0.96 | 0.93 | 0.06 | 2.78 | 0.63 |
| 5950 | 100 | PV | 0.94 | 0.92–0.96 | 0.93 | 0.06 | 1.92 | 0.36 |
| 5954 | 204 | PV | 0.94 | 0.92–0.95 | 0.94 | 0.06 | 1.14 | 0.03 |
| 5950 | 106 | PV | 0.94 | 0.91–0.96 | 0.91 | 0.06 | 1.66 | 0.95 |
| 5952 | 276 | PV | 0.94 | 0.91–0.95 | 0.93 | 0.06 | 1.63 | 0.59 |
| 5952 | 75 | PV | 0.93 | 0.91–0.95 | 0.98 | 0.06 | 1.44 | 0.47 |
| 6878 | 261 | PV | 0.93 | 0.91–0.95 | 0.90 | 0.07 | 2.91 | 0.96 |
| 6878 | 546 | PV | 0.93 | 0.90–0.95 | 0.92 | 0.07 | 3.31 | 0.71 |
| 5950 | 186 | PV | 0.93 | 0.90–0.95 | 0.89 | 0.07 | 2.43 | 0.59 |
| 5882 | 109 | PV | 0.92 | 0.89–0.95 | 0.90 | 0.07 | 1.66 | 0.02 |
| 6878 | 555 | PV | 0.92 | 0.89–0.94 | 0.92 | 0.08 | 2.99 | 0.90 |
| 6878 | 285 | PV | 0.92 | 0.89–0.94 | 0.90 | 0.08 | 2.32 | 0.84 |
| 6878 | 241 | PV | 0.92 | 0.88–0.94 | 0.92 | 0.07 | 2.32 | 0.88 |
| 5954 | 218 | PV | 0.91 | 0.88–0.94 | 0.93 | 0.08 | 3.14 | 0.44 |
| 6878 | 550 | PV | 0.91 | 0.88–0.94 | 0.88 | 0.08 | 2.75 | 0.89 |
| 5950 | 75 | PV | 0.90 | 0.86–0.93 | 0.90 | 0.07 | 1.25 | 0.55 |
| 6878 | 281 | PV | 0.90 | 0.87–0.92 | 0.92 | 0.08 | 2.97 | 0.71 |
| 6878 | 590 | PV | 0.89 | 0.85–0.92 | 0.91 | 0.09 | 3.18 | 0.98 |
| 5952 | 53 | PV | 0.89 | 0.86–0.92 | 0.97 | 0.08 | 1.92 | 0.14 |
| 6878 | 596 | PV | 0.89 | 0.85–0.92 | 0.87 | 0.09 | 3.18 | 0.91 |
| 6878 | 128 | PV | 0.89 | 0.85–0.91 | 0.90 | 0.09 | 2.90 | 0.93 |
| 5950 | 166 | PV | 0.88 | 0.83–0.92 | 0.83 | 0.08 | 1.08 | 0.88 |
| 6878 | 269 | PV | 0.88 | 0.85–0.91 | 0.92 | 0.08 | 1.00 | 0.69 |
| 6878 | 280 | PV | 0.88 | 0.84–0.92 | 0.87 | 0.09 | 2.45 | 0.77 |
| 5950 | 145 | PV | 0.88 | 0.84–0.91 | 0.92 | 0.09 | 2.30 | 0.61 |
| 5952 | 222 | PV | 0.88 | 0.84–0.91 | 0.91 | 0.09 | 2.93 | 0.49 |
| 5954 | 198 | PV | 0.88 | 0.84–0.91 | 0.86 | 0.08 | 0.93 | 0.07 |
| 6878 | 239 | PV | 0.88 | 0.84–0.91 | 0.89 | 0.09 | 2.22 | 0.76 |
| 5952 | 236 | PV | 0.88 | 0.85–0.90 | 0.91 | 0.10 | 2.71 | 0.98 |
| 6878 | 151 | PV | 0.87 | 0.81–0.90 | 0.82 | 0.08 | 4.05 | 0.92 |
| 5882 | 35 | PV | 0.85 | 0.81–0.89 | 0.83 | 0.10 | 2.01 | 0.20 |
| 5952 | 293 | PV | 0.85 | 0.81–0.89 | 0.89 | 0.10 | 1.83 | 0.73 |
| 5952 | 228 | PV | 0.85 | 0.81–0.88 | 0.91 | 0.10 | 2.68 | 0.70 |
| 6878 | 511 | PV | 0.85 | 0.80–0.88 | 0.84 | 0.10 | 2.11 | 0.61 |
| 5882 | 144 | PV | 0.84 | 0.80–0.88 | 0.84 | 0.10 | 3.00 | 0.52 |
| 6878 | 166 | PV | 0.84 | 0.79–0.88 | 0.88 | 0.10 | 1.92 | 0.64 |
| 5954 | 200 | PV | 0.84 | 0.79–0.88 | 0.88 | 0.09 | 1.04 | 0.02 |
| 6878 | 278 | PV | 0.83 | 0.77–0.88 | 0.80 | 0.10 | 2.59 | 0.96 |
| 5882 | 37 | PV | 0.83 | 0.78–0.87 | 0.88 | 0.09 | 1.49 | 0.73 |
| 6878 | 264 | PV | 0.83 | 0.78–0.86 | 0.86 | 0.10 | 2.02 | 0.67 |
| 5952 | 132 | PV | 0.82 | 0.75–0.87 | 0.82 | 0.10 | 1.25 | 0.39 |
| 5950 | 169 | PV | 0.82 | 0.77–0.86 | 0.84 | 0.12 | 4.99 | 0.58 |
| 6878 | 446 | PV | 0.81 | 0.77–0.85 | 0.83 | 0.09 | 2.06 | 0.73 |
| 5950 | 72 | PV | 0.81 | 0.74–0.87 | 0.80 | 0.11 | 1.95 | 0.98 |

### SST (top 30 of 158, by P(call))

| Mouse | ROI | Call | P(call) | 95% CI | Run agreement | Model spread | Novelty | suite2p prob |
|---|---|---|---|---|---|---|---|---|
| 6878 | 368 | SST | 1.00 | 1.00–1.00 | 1.00 | 0.00 | 4.54 | 0.86 |
| 5882 | 102 | SST | 0.99 | 0.99–1.00 | 1.00 | 0.02 | 2.14 | 0.67 |
| 5952 | 1 | SST | 0.99 | 0.97–0.99 | 0.94 | 0.02 | 2.54 | 0.94 |
| 5954 | 206 | SST | 0.99 | 0.98–0.99 | 0.99 | 0.03 | 2.46 | 0.01 |
| 5882 | 78 | SST | 0.99 | 0.98–0.99 | 0.99 | 0.03 | 3.14 | 0.21 |
| 5952 | 107 | SST | 0.98 | 0.97–0.99 | 1.00 | 0.03 | 1.86 | 0.95 |
| 6878 | 307 | SST | 0.98 | 0.97–0.99 | 0.99 | 0.03 | 2.66 | 0.80 |
| 5952 | 109 | SST | 0.98 | 0.97–0.99 | 0.98 | 0.03 | 2.37 | 0.78 |
| 5882 | 158 | SST | 0.98 | 0.98–0.98 | 1.00 | 0.02 | 3.20 | 0.63 |
| 6878 | 448 | SST | 0.98 | 0.98–0.98 | 1.00 | 0.02 | 3.28 | 0.50 |
| 6878 | 387 | SST | 0.98 | 0.97–0.99 | 1.00 | 0.02 | 3.00 | 0.78 |
| 5950 | 158 | SST | 0.98 | 0.97–0.99 | 0.96 | 0.02 | 4.95 | 0.52 |
| 5950 | 149 | SST | 0.98 | 0.96–0.99 | 0.99 | 0.03 | 4.26 | 0.77 |
| 5954 | 91 | SST | 0.98 | 0.96–0.99 | 0.90 | 0.04 | 2.64 | 0.97 |
| 5952 | 99 | SST | 0.97 | 0.97–0.98 | 1.00 | 0.03 | 2.44 | 0.92 |
| 5882 | 154 | SST | 0.97 | 0.97–0.98 | 0.99 | 0.03 | 3.05 | 0.60 |
| 5882 | 177 | SST | 0.97 | 0.96–0.98 | 1.00 | 0.04 | 1.74 | 0.66 |
| 5952 | 65 | SST | 0.97 | 0.96–0.98 | 0.99 | 0.03 | 2.41 | 0.97 |
| 5954 | 110 | SST | 0.97 | 0.96–0.98 | 0.98 | 0.03 | 2.89 | 0.77 |
| 5882 | 92 | SST | 0.97 | 0.95–0.97 | 0.99 | 0.03 | 3.86 | 0.92 |
| 5952 | 142 | SST | 0.96 | 0.95–0.97 | 0.99 | 0.04 | 1.78 | 0.74 |
| 5952 | 183 | SST | 0.96 | 0.95–0.97 | 1.00 | 0.03 | 2.65 | 0.77 |
| 5954 | 170 | SST | 0.96 | 0.94–0.97 | 0.91 | 0.06 | 2.04 | 0.03 |
| 6878 | 386 | SST | 0.96 | 0.95–0.97 | 1.00 | 0.04 | 2.34 | 0.88 |
| 5954 | 167 | SST | 0.96 | 0.94–0.97 | 0.96 | 0.05 | 1.72 | 0.02 |
| 6878 | 112 | SST | 0.96 | 0.95–0.97 | 1.00 | 0.04 | 2.35 | 0.54 |
| 5882 | 168 | SST | 0.96 | 0.95–0.97 | 1.00 | 0.05 | 1.86 | 0.68 |
| 5882 | 127 | SST | 0.96 | 0.94–0.97 | 0.96 | 0.04 | 3.12 | 0.91 |
| 5952 | 77 | SST | 0.96 | 0.95–0.97 | 1.00 | 0.04 | 2.43 | 0.84 |
| 5952 | 86 | SST | 0.96 | 0.94–0.97 | 0.97 | 0.05 | 2.39 | 0.76 |
