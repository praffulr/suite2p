# PV / SST open-set classifier: features, method and confident matches

Data: 5 mice, baseline runs only (3 days × 30 runs = 90 runs per mouse). 612 cells: curated cells from `backup/iscell_all` plus all labeled units. For 6878, whose `iscell_all` is empty, cells are ROIs with suite2p probability > 0.5. 179 cells are labeled (70 PV, 109 SST); 433 are unlabeled.

Code: `classifier/open_set_classifier.py` (features from `preproc/compare_signals.py`). Re-run with `python classifier/open_set_classifier.py`.

## 1. Features

Every feature is one number per cell per baseline run. There is no time axis: each feature summarizes a whole run.

Three signals are used:
- **F**: raw suite2p fluorescence (`F.npy`)
- **Fc**: neuropil-corrected fluorescence, `F − 0.7·Fneu` (`neucoeff = 0.7` from `ops.npy`)
- **spks**: suite2p deconvolved activity (`spks.npy`, OASIS, `tau = 0.7 s`)

| Feature | F | Fc | spks | Definition | PV vs SST (labeled cells) |
|---|---|---|---|---|---|
| `pop_coupling` | ✓ | ✓ | ✓ | Pearson correlation between the cell and the mean of all other ROIs in the run (traces z-scored over time; the cell itself excluded) | **Strongest feature.** PV ≫ SST in all 5 mice (Fc: 0.40 vs 0.08) |
| `mean_pairwise_corr` | ✓ | ✓ | ✓ | Average Pearson correlation with every other ROI | PV ≫ SST in all 5 mice; nearly the same information as `pop_coupling` |
| `skewness` | ✓ | ✓ | ✓ | Skewness of the trace values; high means sparse, burst-like activity | spks: SST higher (sparser), all 5 mice |
| `lag1_autocorr` | ✓ | ✓ | ✓ | Correlation of the trace with itself shifted by 1 frame (about 65 ms); smoothness | F/Fc: PV smoother; weak |
| `snr` | ✓ | ✓ | – | 99th percentile of ΔF/F divided by noise (MAD of frame-to-frame differences / 0.6745 / √2). ΔF/F uses the 10th-percentile baseline of the run. | Weak (PV slightly higher) |
| `dff_std` | ✓ | ✓ | – | Standard deviation of ΔF/F | Weak |
| `corr_with_Fneu` | ✓ | ✓ | – | Correlation of the trace with the cell's own neuropil trace | PV higher. Could be leftover neuropil contamination or real local-network coupling. |
| `frac_negative` | – | ✓ | – | Fraction of frames below 0 (checks for neuropil over-subtraction) | Almost always 0; carries no information. Dropped for F because it is constant. |
| `event_rate_hz` | – | – | ✓ | Frames where spks exceeds median + 3 robust SDs, × frame rate | PV more active (3.2 vs 2.6 Hz) |
| `mean_spks` | – | – | ✓ | Mean deconvolved amplitude (arbitrary units) | Weak |

**Total: 21 features** (F: 7, Fc: 8, spks: 6). `F0` (baseline brightness) is computed but excluded from the model, because it reflects expression level and imaging depth rather than cell type.

**Why F/Fc and spks have different feature sets.** ΔF/F-based features (`snr`, `dff_std`), neuropil checks (`corr_with_Fneu`, `frac_negative`) and `F0` need a fluorescence baseline. spks is already baseline-subtracted and neuropil-corrected. Event counting (`event_rate_hz`, `mean_spks`) needs the sparse deconvolved trace.

**Normalization.** Each feature is robust-scaled within each mouse (median and IQR over all of that mouse's cells), then clipped to ±10. This removes mouse-level differences (brightness, neuropil level, overall synchrony) without using any labels.

**Effective dimensionality** is much lower than 21: F and Fc features are highly correlated, and `pop_coupling` ≈ `mean_pairwise_corr`. Most of the PV/SST information is one axis: how strongly a cell follows the population.

## 2. The open-set classifier

The labels are not exhaustive: unlabeled cells include untagged PV and SST cells as well as other cell types. So there is no "Other" class to train on. Instead, a 2-class PV/SST model is given two ways to decline:

1. **Score.** A logistic regression is trained on individual runs. A cell's score is the mean of its 90 run logits.
2. **Calibration.** Platt scaling maps the score to calibrated P(PV) and P(SST). It is fitted on out-of-fold scores from an inner leave-one-mouse-out loop.
3. **Conformal prediction set (90% target coverage, separate threshold per class).** Each class is included if its probability is typical of real cells of that class.
   - `{PV}` → **PV**
   - `{SST}` → **SST**
   - `{PV, SST}` → **Unsure**
   - `{}` → **Other**
4. **Novelty check.** Mahalanobis distance to the nearer of the PV and SST feature distributions. A cell beyond the 95th percentile seen for labeled cells is called **Other**: it resembles neither class.

Per-cell confidence outputs:

| Column | Meaning |
|---|---|
| P(call) | Calibrated probability of the predicted class |
| 95% CI | Interval for that probability from bootstrapping the cell's runs (wide = runs disagree) |
| Run agreement | Fraction of the cell's runs that vote for the call |
| Model spread | SD of P(SST) across the 5 leave-one-mouse-out models (high = depends on which mice were used for training) |
| Novelty | Mahalanobis distance to the nearest class; the threshold is about 7–10 depending on the fold |

### Performance on labeled cells, leave-one-mouse-out

Each mouse is predicted by a model that never saw it.

| | All mice | 5882 | 5950 | 5952 | 5954 | 6878 |
|---|---|---|---|---|---|---|
| AUROC | 0.81 | 0.69 | 1.00 | 0.92 | 0.97 | 0.84 |
| Accuracy (threshold 0.5) | 0.77 | 0.76 | 0.86 | 0.88 | 0.70 | 0.68 |
| Balanced accuracy | 0.75 | 0.75 | 0.83 | 0.81 | 0.77 | 0.71 |
| Accuracy when committed (PV or SST call) | 0.86 | 0.75 | 1.00 | 0.92 | 1.00 | 0.76 |

*Accuracy*: fraction of labeled cells whose forced PV/SST call (P(SST) > 0.5) is correct. *Balanced accuracy*: mean of PV recall and SST recall, so the larger SST class doesn't dominate. Both ignore the Unsure/Other decisions; those are covered by *committed* and *accuracy when committed*.

Overall:
- **Calibration error (ECE):** 0.07
- **Conformal coverage:** 0.91 for PV, 0.88 for SST (target 0.90)
- **Committed:** 51% of cells get a PV or SST call; 42% are Unsure and 7% Other

**On the 433 unlabeled cells:** 102 PV, 147 SST, 175 Unsure, 9 Other.

### Limitations

- The model mainly measures population coupling. "SST" effectively means "weakly coupled, not PV-like", and other weakly coupled cell types (e.g. VIP) may be called SST.
- The novelty check rarely fires on curated cells (labeled-vs-unlabeled AUROC 0.55), so it catches only unusual cells, not other interneuron types.
- 6878's cell set comes from suite2p's automatic classifier, not curation. It is the weakest mouse.
- Coverage guarantees assume a new mouse resembles the training mice.

## 3. Most confident matches (unlabeled cells)

A cell is listed only if **all** of these hold:
- the conformal set is a single class (PV or SST), and the cell is not novel
- P(call) ≥ 0.80
- the 95% CI lies entirely on the predicted side of 0.5
- run agreement ≥ 0.80
- model spread ≤ 0.15

**Precision of these criteria on labeled cells** (leave-one-mouse-out):
- PV calls: 16 of 17 correct (94%)
- SST calls: 32 of 36 correct (89%)

**176 unlabeled cells pass: 34 PV and 142 SST.**

| Mouse | PV | SST |
|---|---|---|
| 5882 | 2 | 18 |
| 5950 | 9 | 23 |
| 5952 | 11 | 23 |
| 5954 | 2 | 21 |
| 6878 | 10 | 57 |

The full list is in `confident_matches.csv`. ROI is the 0-based row index in suite2p's `stat.npy`/`F.npy` (the same index the GUI uses). The `suite2p prob` column is suite2p's automatic classifier probability. Some curated cells score low on it; it is shown for reference only.

### PV (all 34)

| Mouse | ROI | Call | P(call) | 95% CI | Run agreement | Model spread | Novelty | suite2p prob |
|---|---|---|---|---|---|---|---|---|
| 5952 | 32 | PV | 0.95 | 0.94–0.96 | 0.99 | 0.14 | 5.67 | 0.43 |
| 5950 | 106 | PV | 0.92 | 0.91–0.93 | 1.00 | 0.13 | 2.05 | 0.95 |
| 5950 | 186 | PV | 0.92 | 0.91–0.93 | 1.00 | 0.13 | 3.38 | 0.59 |
| 5952 | 75 | PV | 0.92 | 0.90–0.93 | 1.00 | 0.13 | 2.02 | 0.47 |
| 5950 | 177 | PV | 0.91 | 0.90–0.92 | 1.00 | 0.13 | 4.05 | 0.97 |
| 6878 | 269 | PV | 0.90 | 0.88–0.91 | 1.00 | 0.14 | 1.75 | 0.69 |
| 5954 | 204 | PV | 0.89 | 0.87–0.91 | 0.94 | 0.14 | 1.67 | 0.03 |
| 5952 | 276 | PV | 0.88 | 0.86–0.90 | 0.99 | 0.14 | 2.03 | 0.59 |
| 5950 | 100 | PV | 0.88 | 0.85–0.90 | 0.97 | 0.14 | 2.56 | 0.36 |
| 5952 | 132 | PV | 0.87 | 0.85–0.89 | 0.98 | 0.14 | 1.97 | 0.39 |
| 6878 | 555 | PV | 0.86 | 0.83–0.88 | 0.97 | 0.14 | 3.48 | 0.90 |
| 5952 | 293 | PV | 0.86 | 0.84–0.88 | 0.97 | 0.13 | 2.88 | 0.73 |
| 5952 | 143 | PV | 0.86 | 0.83–0.88 | 0.99 | 0.14 | 2.62 | 0.73 |
| 5950 | 166 | PV | 0.85 | 0.81–0.89 | 0.91 | 0.15 | 1.94 | 0.88 |
| 5950 | 153 | PV | 0.85 | 0.82–0.88 | 0.92 | 0.14 | 3.51 | 0.63 |
| 6878 | 151 | PV | 0.85 | 0.80–0.89 | 0.86 | 0.13 | 4.76 | 0.92 |
| 5952 | 228 | PV | 0.85 | 0.83–0.86 | 0.99 | 0.13 | 3.11 | 0.70 |
| 5950 | 75 | PV | 0.84 | 0.81–0.87 | 0.93 | 0.14 | 1.82 | 0.55 |
| 6878 | 596 | PV | 0.84 | 0.82–0.86 | 0.96 | 0.14 | 4.21 | 0.91 |
| 5950 | 145 | PV | 0.84 | 0.81–0.86 | 0.94 | 0.13 | 4.83 | 0.61 |
| 5954 | 198 | PV | 0.83 | 0.80–0.86 | 0.97 | 0.14 | 1.91 | 0.07 |
| 5952 | 157 | PV | 0.82 | 0.78–0.85 | 0.87 | 0.14 | 2.06 | 0.55 |
| 6878 | 261 | PV | 0.82 | 0.80–0.84 | 0.96 | 0.13 | 3.21 | 0.96 |
| 6878 | 546 | PV | 0.82 | 0.79–0.84 | 0.94 | 0.13 | 4.09 | 0.71 |
| 6878 | 280 | PV | 0.82 | 0.79–0.85 | 0.96 | 0.13 | 4.55 | 0.77 |
| 5952 | 179 | PV | 0.81 | 0.79–0.83 | 0.98 | 0.15 | 2.46 | 0.47 |
| 5950 | 169 | PV | 0.81 | 0.78–0.84 | 0.94 | 0.13 | 6.22 | 0.58 |
| 6878 | 519 | PV | 0.81 | 0.77–0.84 | 0.87 | 0.14 | 2.33 | 0.93 |
| 6878 | 571 | PV | 0.81 | 0.78–0.84 | 0.92 | 0.14 | 2.03 | 0.69 |
| 5882 | 109 | PV | 0.81 | 0.78–0.83 | 0.94 | 0.15 | 2.07 | 0.02 |
| 6878 | 259 | PV | 0.81 | 0.78–0.83 | 0.98 | 0.13 | 4.39 | 0.93 |
| 5952 | 236 | PV | 0.81 | 0.78–0.83 | 0.90 | 0.14 | 2.85 | 0.98 |
| 5952 | 301 | PV | 0.80 | 0.78–0.82 | 0.96 | 0.13 | 2.59 | 0.46 |
| 5882 | 39 | PV | 0.80 | 0.77–0.83 | 0.92 | 0.13 | 4.74 | 0.94 |

### SST (top 30 of 142, by P(call))

| Mouse | ROI | Call | P(call) | 95% CI | Run agreement | Model spread | Novelty | suite2p prob |
|---|---|---|---|---|---|---|---|---|
| 5954 | 113 | SST | 0.99 | 0.98–0.99 | 0.99 | 0.05 | 6.30 | 0.13 |
| 5950 | 79 | SST | 0.99 | 0.98–0.99 | 0.96 | 0.05 | 6.89 | 0.74 |
| 5954 | 206 | SST | 0.99 | 0.98–0.99 | 1.00 | 0.06 | 2.99 | 0.01 |
| 6878 | 448 | SST | 0.99 | 0.98–0.99 | 1.00 | 0.06 | 3.66 | 0.50 |
| 5952 | 1 | SST | 0.98 | 0.97–0.99 | 0.98 | 0.06 | 3.39 | 0.94 |
| 5882 | 168 | SST | 0.98 | 0.98–0.99 | 1.00 | 0.06 | 2.69 | 0.68 |
| 6878 | 112 | SST | 0.98 | 0.98–0.99 | 1.00 | 0.06 | 3.48 | 0.54 |
| 5950 | 57 | SST | 0.98 | 0.98–0.99 | 1.00 | 0.06 | 3.15 | 0.95 |
| 5882 | 177 | SST | 0.98 | 0.97–0.98 | 1.00 | 0.07 | 2.83 | 0.66 |
| 6878 | 83 | SST | 0.98 | 0.97–0.98 | 1.00 | 0.07 | 3.13 | 0.50 |
| 6878 | 244 | SST | 0.97 | 0.97–0.98 | 1.00 | 0.07 | 3.99 | 0.65 |
| 6878 | 14 | SST | 0.97 | 0.97–0.98 | 1.00 | 0.07 | 2.99 | 0.65 |
| 6878 | 387 | SST | 0.97 | 0.97–0.98 | 1.00 | 0.06 | 3.35 | 0.78 |
| 5952 | 183 | SST | 0.97 | 0.97–0.98 | 1.00 | 0.07 | 3.02 | 0.77 |
| 5950 | 3 | SST | 0.97 | 0.97–0.98 | 1.00 | 0.07 | 2.31 | 0.98 |
| 6878 | 8 | SST | 0.97 | 0.97–0.97 | 1.00 | 0.07 | 2.26 | 0.81 |
| 5950 | 149 | SST | 0.97 | 0.95–0.98 | 0.97 | 0.07 | 4.75 | 0.77 |
| 6878 | 51 | SST | 0.97 | 0.96–0.97 | 1.00 | 0.07 | 3.05 | 0.51 |
| 5950 | 114 | SST | 0.97 | 0.96–0.98 | 1.00 | 0.07 | 2.60 | 0.63 |
| 5952 | 65 | SST | 0.97 | 0.96–0.98 | 1.00 | 0.07 | 2.81 | 0.97 |
| 5882 | 102 | SST | 0.97 | 0.96–0.98 | 1.00 | 0.07 | 2.64 | 0.67 |
| 5952 | 99 | SST | 0.97 | 0.96–0.97 | 1.00 | 0.07 | 2.69 | 0.92 |
| 5950 | 134 | SST | 0.97 | 0.96–0.97 | 1.00 | 0.07 | 3.21 | 0.59 |
| 5952 | 24 | SST | 0.97 | 0.96–0.98 | 1.00 | 0.08 | 3.59 | 0.42 |
| 5950 | 33 | SST | 0.97 | 0.95–0.98 | 1.00 | 0.07 | 1.69 | 0.90 |
| 6878 | 386 | SST | 0.97 | 0.96–0.97 | 1.00 | 0.07 | 2.60 | 0.88 |
| 6878 | 368 | SST | 0.97 | 0.95–0.97 | 0.98 | 0.13 | 5.13 | 0.86 |
| 5882 | 92 | SST | 0.96 | 0.96–0.97 | 1.00 | 0.07 | 4.28 | 0.92 |
| 5950 | 14 | SST | 0.96 | 0.94–0.98 | 0.97 | 0.07 | 2.13 | 0.92 |
| 6878 | 75 | SST | 0.96 | 0.96–0.97 | 1.00 | 0.08 | 2.31 | 0.57 |

### Suggested validation

Before using these labels for training, spot-check a sample of confident PV and SST calls against anatomy or the red channel. Weight PV calls toward mice where the model is strongest (5950, 5952, 5954), and treat 6878 calls with more caution.
