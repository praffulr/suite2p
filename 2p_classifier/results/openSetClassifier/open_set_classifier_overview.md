# PV vs SST open-set classifier: overview

This classifier separates PV and SST interneurons using only 2-photon activity from suite2p (no morphology). It can also refuse to call a cell, returning **Unsure** or **Other** instead.
The final model is **iteration 3** (6 features). All numbers below come from the saved predictions in [`cells_only_reduced6/`](cells_only_reduced6/). Nothing was rerun.

---

## 1. Data per mouse

| Mouse | Folder | Planes | ROIs (suite2p) | Curated cells (`iscell_all`) | Cells used | PV labeled | SST labeled | Unlabeled cells | Labeled but not in `iscell_all` | Baseline runs |
|---|---|---|---|---|---|---|---|---|---|---|
| 5882 | `5882_ST_30` | 1 | 213 | 86 | 87 | 13 | 16 | 58 | 1 SST | 90 |
| 5950 | `5950_STbeta_30` | 1 | 226 | 111 | 111 | 18 | 25 | 68 | 0 | 90 |
| 5952 | `5952_STbeta_30` | 1 | 314 | 108 | 108 | 6 | 19 | 83 | 0 | 90 |
| 5954 | `5954_ST_30` | 1 | 263 | 59 | 60 | 13 | 7 | 40 | 1 PV | 90 |
| 6878 | `6878_ST_30_combined` | 2 | 607 | 0 (empty)* | 246 | 20 | 42 | 184 | (all 62)* | 90 |
| **Total** | 5 mice | | **1623** | **364** | **612** | **70** | **109** | **433** | | **450** |

- **Labels:** from `backup/iscell_PV` and `backup/iscell_SST`.
- **Cells used:** `iscell_all` ∪ labeled PV ∪ labeled SST.
- **Runs:** baseline runs only (3 days × 30 runs). The 60 PBS and 30 clozapine runs per mouse are excluded.
- **Recording parameters (all mice):** fs ≈ 15.5 Hz, `neucoeff` = 0.7, `tau` = 0.7, baseline = maximin.

\* 6878's `iscell_all` is empty, so its cells are ROIs with suite2p probability > 0.5, plus all labeled units.

---

## 2. Pipeline

![Pipeline schematic](figures/pipeline_schematic.png)

**Key step: within-mouse scaling (box 4).** Each feature is rescaled per mouse:

  x' = (x − median) / IQR

The median and IQR are taken over all cells × runs of that mouse, and the result is clipped to ±10.

- **What it removes:** offsets between mice, such as expression level, imaging depth, zoom and neuropil.
- **Why it doesn't leak:** it uses no labels, so the held-out mouse is scaled the same way without leaking information.
- **How a cell is described:** relative to its own population, for example "more population-coupled than the typical cell in this mouse".

---

## 3. Features (iteration 3: 6 features)

Features are computed per cell per run (90 runs per cell), then scaled within mouse.

| # | Feature | Signal | Definition | Direction (raw medians, PV vs SST) | Within-mouse AUROC† |
|---|---|---|---|---|---|
| 1 | `pop_coupling` | spks | Pearson r between the cell and the mean z-scored trace of **all other ROIs** in the field of view | PV higher (0.17 vs 0.06) | 0.15 |
| 2 | `skewness` | spks | Skewness of the deconvolved trace (sparseness) | SST higher (4.0 vs 3.6) | 0.78 |
| 3 | `event_rate_hz` | spks | Frames above median + 3·MAD/0.6745, × fs | PV higher (3.2 vs 2.6 Hz) | 0.28 |
| 4 | `lag1_autocorr` | spks | Correlation of the trace with itself shifted by one frame | SST slightly higher | 0.65 |
| 5 | `dff_std` | Fc | SD of ΔF/F, where Fc = F − 0.7·Fneu | SST slightly higher | 0.61 |
| 6 | `corr_with_Fneu` | Fc | Pearson r between Fc and the cell's own neuropil trace | PV higher (0.10 vs −0.07) | 0.27 |

† Feature-by-feature AUROC for "SST scores higher than PV", averaged over the 5 mice ([`../dataStatistics/signal_feature_auc.csv`](../dataStatistics/signal_feature_auc.csv)). Values far from 0.5 in either direction are informative. `pop_coupling` is the strongest feature and points the same way in all 5 mice.

---

## 4. Hyperparameters

### Fixed settings (identical in every LOMO fold, set in advance, no hyperparameter search)

| Component | Setting |
|---|---|
| Scaling | Median / IQR within mouse, clip ±10 |
| Per-run classifier | `StandardScaler` + L2 logistic regression, **C = 0.3**, `class_weight = balanced`, `max_iter = 2000` |
| Cell score | Mean of the 90 per-run logits |
| Calibration | Platt scaling (logistic, C = 1e4), fitted on inner leave-one-mouse-out (out-of-fold) cell scores |
| Conformal sets | Class-conditional split conformal, **α = 0.1** (90% coverage per class); nonconformity = 1 − P(true class) |
| Novelty | Mahalanobis distance (Ledoit–Wolf covariance) to the nearest class; threshold at the **95th percentile** of out-of-fold labeled distances |
| Confidence interval | Bootstrap over runs, 500 resamples, seed 0 |

### Values fitted per LOMO fold

| Held-out mouse | Training cells (PV / SST) | Training runs | Platt slope *a* | Platt intercept *b* | Logit at P(SST) = 0.5 | q_PV | q_SST | PV in set if P(SST) ≤ | SST in set if P(SST) ≥ | **Unsure band** (P(SST)) | Novelty threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5882 | 150 (57 / 93) | 13,500 | 2.667 | 0.450 | −0.169 | 0.722 | 0.270 | 0.722 | 0.730 | none (0.722–0.730 → Other) | 4.56 |
| 5950 | 136 (52 / 84) | 12,240 | 1.333 | 0.548 | −0.411 | 0.885 | 0.493 | 0.885 | 0.507 | 0.507 – 0.885 | 4.50 |
| 5952 | 154 (64 / 90) | 13,860 | 1.545 | 0.424 | −0.274 | 0.692 | 0.476 | 0.692 | 0.524 | 0.524 – 0.692 | 5.20 |
| 5954 | 159 (57 / 102) | 14,310 | 1.723 | 0.612 | −0.355 | 0.922 | 0.451 | 0.922 | 0.549 | 0.549 – 0.922 | 4.59 |
| 6878 | 117 (50 / 67) | 10,530 | 1.198 | 0.139 | −0.116 | 0.850 | 0.511 | 0.850 | 0.489 | 0.489 – 0.850 | 4.58 |

- **Platt formula:** P(SST) = σ(*a* · mean logit + *b*). *a* and *b* were recovered exactly from the saved `score` and `p_sst` columns.
- **q_PV / q_SST:** taken from the iteration-3 run log. They match the observed conformal-set boundaries in every fold.
- **All-mice model:** fitted values are in section 6.

---

## 5. Leave-one-mouse-out results (labeled cells)

These are recomputed from [`cells_only_reduced6/lomo_predictions_all_rois.csv`](cells_only_reduced6/lomo_predictions_all_rois.csv).

- Accuracy and balanced accuracy use the P(SST) = 0.5 cutoff.
- Brackets are 95% CIs from 2,000 bootstrap resamples of cells.

| Held-out mouse | Cells (PV / SST) | AUROC | Accuracy | Balanced accuracy | Committed (PV/SST call) | Accuracy when committed |
|---|---|---|---|---|---|---|
| 5882 | 29 (13 / 16) | 0.673 [0.42–0.92] | 0.655 [0.48–0.83] | 0.651 [0.46–0.83] | 86% | 0.60 |
| 5950 | 43 (18 / 25) | 0.996 [0.98–1.00] | 0.953 [0.88–1.00] | 0.944 [0.86–1.00] | 51% | 1.00 |
| 5952 | 25 (6 / 19) | 0.886 [0.69–1.00] | 0.840 [0.68–0.96] | 0.724 [0.48–0.97] | 88% | 0.82 |
| 5954 | 20 (13 / 7) | 0.989 [0.94–1.00] | 0.850 [0.65–1.00] | 0.885 [0.77–1.00] | 75% | 1.00 |
| 6878 | 62 (20 / 42) | 0.961 [0.91–1.00] | 0.903 [0.82–0.97] | 0.915 [0.84–0.98] | 44% | 0.93 |
| **Pooled** | **179 (70 / 109)** | **0.876 [0.81–0.93]** | **0.860 [0.81–0.91]** | **0.850 [0.79–0.90]** | **62%** | **0.86** |
| Mean ± SD over folds | | 0.901 ± 0.120 | 0.840 ± 0.101 | 0.824 ± 0.115 | | |

**Precision (labeled cells, LOMO):** of the cells called PV (or SST), the fraction that truly are PV (or SST). Shown as value (correct / called).

- **0.5 cutoff:** every cell is called PV if P(SST) < 0.5, otherwise SST.
- **Open-set calls:** only cells the model commits to; Unsure and Other are left out.

| Held-out mouse | PV precision, 0.5 cutoff | SST precision, 0.5 cutoff | PV precision, open-set calls | SST precision, open-set calls |
|---|---|---|---|---|
| 5882 | 0.62 (8/13) | 0.69 (11/16) | 0.50 (5/10) | 0.67 (10/15) |
| 5950 | 1.00 (16/16) | 0.93 (25/27) | 1.00 (16/16) | 1.00 (6/6) |
| 5952 | 0.75 (3/4) | 0.86 (18/21) | 0.60 (3/5) | 0.88 (15/17) |
| 5954 | 1.00 (10/10) | 0.70 (7/10) | 1.00 (11/11) | 1.00 (4/4) |
| 6878 | 0.79 (19/24) | 0.97 (37/38) | 0.90 (18/20) | 1.00 (7/7) |
| **Pooled** | **0.84 (56/67)** | **0.88 (98/112)** | **0.85 (53/62)** | **0.86 (42/49)** |

**Decisions on labeled cells (LOMO):**

| True type | → PV | → SST | → Unsure | → Other |
|---|---|---|---|---|
| PV (70) | **53** | 7 | 7 | 3 |
| SST (109) | 9 | **42** | 53 | 5 |

- **5882** is the outlier: its labels disagree with the features even when the model is trained on all mice (in-sample AUROC ≈ 0.67).
- **Without 5882**, AUROC for every held-out mouse is ≥ 0.89.

---

## 6. Model trained on all 5 mice

This is the model used to label the 433 unlabeled cells. Recomputed from [`cells_only_reduced6/final_model_predictions.csv`](cells_only_reduced6/final_model_predictions.csv).

> **In-sample:** these labeled cells were also its training cells, so the numbers are optimistic. They show how well the features fit the labels, not how the model generalizes to a new mouse; section 5 is the honest estimate.

**Fitted values**

| Training cells (PV / SST) | Training runs | Unsure band (P(SST)) | Novelty threshold |
|---|---|---|---|
| 179 (70 / 109) | 16,110 | ≈ 0.52 – 0.73 | 4.52 |

The fixed settings are the same as in section 4. The Unsure band is read off the saved conformal sets: PV is in the set up to P(SST) = 0.732, and SST is in the set from 0.517. Platt *a* / *b* can't be recovered, because the per-cell score isn't saved for this model.

**Results (labeled cells, in-sample)**

| Mouse | Cells (PV / SST) | AUROC | Accuracy | Balanced accuracy | Committed (PV/SST call) | Accuracy when committed |
|---|---|---|---|---|---|---|
| 5882 | 29 (13 / 16) | 0.673 [0.42–0.92] | 0.690 [0.52–0.86] | 0.683 [0.51–0.85] | 93% | 0.63 |
| 5950 | 43 (18 / 25) | 1.000 [1.00–1.00] | 0.977 [0.93–1.00] | 0.980 [0.93–1.00] | 100% | 0.98 |
| 5952 | 25 (6 / 19) | 0.895 [0.72–1.00] | 0.840 [0.68–0.96] | 0.724 [0.48–0.97] | 84% | 0.90 |
| 5954 | 20 (13 / 7) | 0.989 [0.94–1.00] | 0.900 [0.75–1.00] | 0.923 [0.82–1.00] | 85% | 1.00 |
| 6878 | 62 (20 / 42) | 0.976 [0.94–1.00] | 0.919 [0.85–0.98] | 0.888 [0.79–0.97] | 85% | 0.98 |
| **Pooled** | **179 (70 / 109)** | **0.919 [0.86–0.96]** | **0.883 [0.83–0.93]** | **0.868 [0.81–0.92]** | **90%** | **0.91** |
| Mean ± SD over mice | | 0.907 ± 0.123 | 0.865 ± 0.098 | 0.840 ± 0.116 | | |

**Precision (labeled cells, in-sample)**

| Mouse | PV precision, 0.5 cutoff | SST precision, 0.5 cutoff | PV precision, open-set calls | SST precision, open-set calls |
|---|---|---|---|---|
| 5882 | 0.67 (8/12) | 0.71 (12/17) | 0.62 (8/13) | 0.64 (9/14) |
| 5950 | 0.95 (18/19) | 1.00 (24/24) | 0.95 (18/19) | 1.00 (24/24) |
| 5952 | 0.75 (3/4) | 0.86 (18/21) | 0.75 (3/4) | 0.94 (16/17) |
| 5954 | 1.00 (11/11) | 0.78 (7/9) | 1.00 (11/11) | 1.00 (6/6) |
| 6878 | 0.94 (16/17) | 0.91 (41/45) | 0.94 (16/17) | 1.00 (36/36) |
| **Pooled** | **0.89 (56/63)** | **0.88 (102/116)** | **0.88 (56/64)** | **0.94 (91/97)** |

**Decisions on labeled cells (all-mice model):**

| True type | → PV | → SST | → Unsure | → Other |
|---|---|---|---|---|
| PV (70) | **56** | 6 | 8 | 0 |
| SST (109) | 8 | **91** | 8 | 2 |

- **Fewer Unsure calls than LOMO (16 vs 60):** this model's Unsure band (≈ 0.52–0.73) is narrower than most LOMO bands, so it commits on 90% of labeled cells, compared with 62% under LOMO.
- **5882 stays the weakest mouse** even in-sample (AUROC 0.67).

---

## 7. Unsure vs Other

| | **Unsure** | **Other** |
|---|---|---|
| Question it answers | "Which of PV / SST is it?" → *can't tell* | "Is it PV or SST at all?" → *probably neither* |
| Component that decides | Type score + conformal sets (box 5a → 6) | Novelty detector (box 5b → 6) |
| Rule | Conformal set = {PV, SST}: P(SST) falls inside the fold's Unsure band (e.g. 0.49–0.85 for 6878), so both types are plausible at 90% coverage | Mahalanobis distance > novelty threshold (≈ 4.5–5.2), **or** the conformal set is empty (only possible in the 5882 fold) |
| Precedence | Applied only if the cell is not Other | Checked **first**; overrides any PV/SST/Unsure call |
| Where the cell sits | Inside the labeled feature cloud, between the PV and SST clusters | Outside both clusters: an unusual feature combination |
| Likely interpretation | Genuine PV/SST with intermediate activity, or too little signal to separate | Different cell class (e.g. VIP, pyramidal), dendrite or neuropil fragment, or a bad ROI |
| Why it is mostly SST cells | The band lies on the SST side of 0.5: PV is kept up to P(SST) ≈ 0.7–0.9, while SST needs P(SST) ≳ 0.5 *and* PV to be excluded, so SST cells with a PV-like tail land here | No asymmetry; it depends on the feature-space distance |
| Labeled cells (LOMO) | 60 (7 PV, 53 SST) | 8 (3 PV, 5 SST) |
| Labeled cells (all-mice model, in-sample) | 16 (8 PV, 8 SST) | 2 (0 PV, 2 SST) |
| Unlabeled cells (all-mice model) | 81 / 433 | 22 / 433 |
| What to do | Check manually or collect more runs; the cell is probably one of the two types | Check the ROI (mean image, trace) before treating it as either type |

---

**Files:** [`cells_only_reduced6/open_set_classifier_iteration3_report.md`](cells_only_reduced6/open_set_classifier_iteration3_report.md) (full iteration-3 report) · [`per_mouse_iteration_comparison.csv`](per_mouse_iteration_comparison.csv) · LDA / PCA plots in [`cells_only_reduced6/figures/`](cells_only_reduced6/figures/) · suite2p GUI views in [`../suite2p_views/`](../suite2p_views/)
