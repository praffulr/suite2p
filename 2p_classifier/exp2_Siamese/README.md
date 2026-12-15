# Experiment 2: Siamese network on the signal traces (PV vs SST)

**Status:** plan, waiting for review. Nothing has been trained. The only code so far is a read-only data analysis
([`analysis/activity_structure.py`](analysis/activity_structure.py), output in
[`analysis/activity_structure_output.txt`](analysis/activity_structure_output.txt)).

**Goal:** test whether a network trained end to end on the derived signals (`spks`, ΔF/F, neuropil, population
activity) separates PV from SST better than the iteration-3 model (6 hand-made features + logistic regression).

**Scope**
- The 5 training mice only (5882, 5950, 5952, 5954, 6878): 179 labeled cells (70 PV / 109 SST), baseline runs
  (90 per mouse). SOM-Cre data is not used.
- Evaluation is leave-one-mouse-out (LOMO) on exactly the folds used for iteration 3.
- The network is trained on the signal windows themselves. No pretrained embeddings (e.g. MOMENT) and no
  hand-made features go in.

**Result to beat (iteration 3, LOMO, labeled cells)**

| Pooled AUROC | AUROC, mean over held-out mice | Same, without 5882 | Balanced accuracy |
|---|---|---|---|
| 0.876 | 0.901 | 0.958 | 0.850 |

---

## 1. What went wrong in the earlier attempt

The earlier attempt ([`OLD_DONTUSE/encoder/learn_embeddings.py`](../OLD_DONTUSE/encoder/learn_embeddings.py)) was a
1D ResNet with an ArcFace loss on single `spks` windows. Its likely problems, each addressed below:

| Earlier choice | Problem | This plan |
|---|---|---|
| Raw `spks`, no normalization (only 0.8–1.2× amplitude jitter) | `spks` amplitude scales with ROI brightness, which differs by ROI and by mouse, so the network can learn the mouse, not the cell type | Normalization in three levels (section 2) |
| One channel: the cell's own trace | Population coupling, the strongest feature, can't be learned from a single trace | The population activity trace and the cell's neuropil are input channels |
| 512-frame windows, zero-padded when the run is shorter | Most 6878 runs (median 439 frames) were padded with zeros: an artificial quiet stretch that marks the mouse | 256-frame windows (16.5 s) fit every run (shortest 286 frames); no padding |
| Circular shift as augmentation | Joins the end of a window to its start, creating a jump that isn't in the data | Random crop positions instead |
| One held-out mouse (default 5954) or a random 80/20 split, also used for early stopping | A random split leaks the mouse; choosing the stopping point on the test mouse is optimistic | Full LOMO; stopping is decided on an inner mouse, never the test mouse |
| Each window scored separately | A 33 s window is a noisy view of a cell | Cell score = mean over many windows from all 90 runs, as iteration 3 averages its 90 per-run scores |

## 2. Question 1: normalizing across recordings and mice

What differs between recordings, and what each level of normalization removes:

| Source of variation | Affects | Removed by |
|---|---|---|
| Expression level, imaging depth, zoom, PMT gain → ROI brightness | amplitude of F, Fc and `spks` (OASIS output is in F units) | level a |
| Slow drift, bleaching within a run | baseline of F / Fc | level a (running baseline) |
| Mouse-wide offsets (e.g. one mouse has more neuropil or a higher noise floor) | everything, by mouse | level b |
| Number of ROIs in the field of view (213–607) | noise of the population channel | level c |
| Frame rate (15.49–15.62 Hz in the training mice) | time axis | level d |

**Proposed normalization**
- **(a) Per ROI and run, put the signal in noise units.**
  - ΔF/F: subtract a running baseline (maximin, 60 s, the same step suite2p uses before deconvolution), then divide
    by the trace's noise: robust SD of the frame-to-frame difference / √2, as in the existing `snr` feature.
  - `spks`: divide by the same noise level, then compress with `log1p`, because `spks` are heavy-tailed.
  - Result: a value of 5 means "5 × this ROI's noise", whatever the brightness.
- **(b) Per mouse, rescale by the mouse's typical cell.** Divide each channel by the median, across the mouse's cells,
  of that channel's per-cell spread.
  - This is the signal-level version of the within-mouse median/IQR scaling that made iteration 3 transfer between
    mice. It keeps differences between cells of the same mouse (ΔF/F spread was informative, AUROC 0.61) and removes
    offsets between mice.
  - Then clip at ±10, as for the features.
- **(c) Population channel:** z-score per run. It is a mean over many ROIs, so its scale is already comparable.
- **(d) Time base:** resample everything to 15.49 Hz (only 5954 differs, by 1%) and define windows in seconds.

**Ablation (Stage 2):** per-ROI z-score only, versus (a), versus (a) + (b). If z-scoring alone does as well,
amplitude carries no information and the simpler option wins.

**Sanity check before any training:** plot the distribution of each normalized channel per mouse and per type. After
normalization the per-mouse distributions should overlap. A simple probe that predicts the mouse from per-window
summary statistics should drop toward chance (20% for 5 mice).

## 3. Question 2: trimming to the active region

**Measured on the baseline runs of the 5 training mice** (output in
[`analysis/activity_structure_output.txt`](analysis/activity_structure_output.txt)):

1. **Activity is moderately concentrated, not confined to one region.**
   - A cell's busiest 20% of 10 s windows hold 33–48% of its `spks` (an even spread would be 20%).
   - Measured by the fraction of cells active, the busiest 25% of frames hold only 31–35% of events.
   - Within a run, population activity is 7–19% higher in the first tenth and flat after that. It barely changes
     between the 3 days.
2. **Busy periods are only weakly shared between cells, and how much they're shared differs by type.**
   - A cell's busiest windows overlap with other cells' busiest windows at 0.26–0.38, against 0.20 by chance.
   - For PV cells the overlap is 0.30–0.43; for SST cells it is 0.24–0.33.
   - *When* a cell is active, relative to the rest of the population, is itself the PV / SST signal.
3. **Restricting to high-activity periods trades one feature against another.**

   Within-mouse PV vs SST separation, measured as |AUROC − 0.5| averaged over mice:

   | Feature | All frames | High-activity frames only | Low-activity frames only |
   |---|---|---|---|
   | Event rate | 0.22 | 0.27 | 0.16 |
   | Coupling to the other cells | **0.30** | 0.20 | **0.32** |

   Coupling is the stronger feature, and it separates worse in active periods. So trimming to active periods is not
   expected to help overall.

**Why trimming each session probably failed before**
- **It loses the cell's alignment with the population.** Choosing each cell's own active stretch picks different time
  points for different cells, so the timing relative to the population (point 2) is lost.
- **It removes the quiet periods.** Sparseness and event rate (skewness, `event_rate_hz`) describe how active periods
  compare with quiet ones.
- **It leaves fewer windows to train on.**

**Proposed instead**
- **Keep full runs.** Train on random 256-frame crops, as augmentation, and average the predictions over many crops
  from all 90 runs.
- **Give the network the state rather than trimming it.** The population activity trace is an input channel, so the
  network can weigh active and quiet periods itself.
- **One controlled test of trimming (Stage 2 ablation):** crop only from high-activity periods. The periods are defined
  by the population (the same time points for every cell in the field of view), not by each cell. That tests
  trimming without losing alignment.

If "a significant region with high activity" refers to something specific (e.g. part of the full recording including
the PBS / clozapine runs, which are excluded here), point me to an example and I'll add it to the analysis.

## 4. Does a spectrogram representation help?

**Expectation, before testing**
- **The frequency range is narrow.** At 15.5 Hz the spectrum covers 0–7.75 Hz, and a 4 s window (64 frames) gives
  0.25 Hz resolution, about 33 frequency bins.
- **What a single-trace spectrogram can carry:** event rate and burstiness (low-frequency power, spectral slope) and
  kinetics. Kinetics are dominated by the indicator, which is the same for both types, so they should add little.
- **What it loses:** phase, and with it the timing relative to the population. Coupling, the strongest feature,
  disappears unless the cross-spectrum or coherence with the population channel is added.
- **What it could still add:** a 1D CNN can learn any filter bank itself, so a spectrogram only adds a fixed
  front-end: shift invariance plus log compression. With so few labeled cells that inductive bias can help, but it is
  not new information.

**How to test it**
- **Stage 0, without deep learning:** add Welch power-spectrum band powers and cell–population coherence bands as
  features to the existing iteration-3 LOMO pipeline. If they don't add to the linear model, a spectrogram is unlikely
  to rescue a network.
- **Stage 3:** run the same Siamese encoder on log-spectrogram input (each channel, plus coherence with the
  population), against raw-signal input and both together.

## 5. Model

**Input:** one window of 256 frames (16.5 s) × 4 channels:
1. the cell's `spks`
2. the cell's ΔF/F
3. the population activity: mean z-scored `spks` of the field of view's non-cell ROIs, the best reference in the LOMO
   comparison (pooled AUROC 0.891 vs 0.876 for all ROIs; see
   [`results/openSetClassifier/pop_coupling_variants/`](../results/openSetClassifier/pop_coupling_variants/))
4. the cell's own neuropil (`Fneu`), normalized like ΔF/F

**Encoder:** a small 1D CNN shared by both branches.
- Structure: 4 residual blocks, 32–64 channels, kernel 7, dilations 1 / 2 / 4 / 8 (receptive field about 6 s).
- Pooling: global average + max pooling into a 64-d embedding.
- Size: about 60k parameters, kept small on purpose because there are only 179 labeled cells.

**Siamese head (main):** for two windows a and b, P(same type) = σ(MLP([|f(a) − f(b)|, f(a) ⊙ f(b)])), trained with
binary cross-entropy. Variant: supervised contrastive loss (SupCon) on the embeddings, which uses all pairs in a batch.

**Pair sampling, built to block the mouse shortcut**
- **Anchors:** balanced between PV and SST cells. The anchor window comes from any of the cell's 90 runs.
- **Positives (same type):** a cell from a *different* mouse 75% of the time, the same mouse 25% of the time.
- **Negatives (other type):** a cell from the *same* mouse 75% of the time, a different mouse 25% of the time.
- **Never** two windows of the same cell, so the network can't learn cell identity.
- **Equal windows per cell per epoch:** 5882 has 2.8× more baseline frames per cell than 6878 and would otherwise
  dominate.

With these proportions, "same mouse" makes two windows *less* likely to be the same type, so mouse identity can't be
used as a shortcut.

**Augmentation:** random crop position, ±20% amplitude jitter on the amplitude channels, small Gaussian noise, and
masking of 5% of the window.

**Turning it into a classifier:**
- Embed about 200 windows of the test cell.
- Compare each window with reference windows from the training mice's PV and SST cells. Window score = mean
  P(same | PV references) − mean P(same | SST references).
- Cell score = the mean over its windows.
- For the final configuration only, put this score through the existing calibration, conformal sets and novelty check
  (`OpenSetClassifier`), so the PV / SST / Unsure / Other decisions compare directly with iteration 3 (Stage 4).

## 6. Stages

| Stage | What | Answers | Rough cost (CPU) |
|---|---|---|---|
| 0 | Spectral features (Welch band powers, coherence with population) added to the iteration-3 LOMO pipeline | Is there spectral information beyond the 6 features? | 30 min |
| 1 | Shared data module `utils/signal_windows.py`: load, normalize (section 2), window, cache; sanity plots and the mouse probe | Is the normalization doing its job? | half a day of work, 10 min to build (~0.6 GB in memory) |
| 2 | Siamese on raw windows, LOMO × 3 seeds. Ablations: channels (cell only / + population / + neuropil), normalization (3 options), loss (pairs vs SupCon), crops (any vs population-high-activity only) | Does the network beat 0.876? Which inputs matter? Does trimming help? | ~4 h per configuration, ~6–8 configurations |
| 3 | Same encoder on log-spectrogram input, and raw + spectrogram | Does a spectrogram help? | ~4 h per configuration |
| 4 | Best configuration through `OpenSetClassifier` (calibration, conformal, novelty; inner LOMO) | Decisions comparable with iteration 3 | ~1 day |
| 5 (optional) | Self-supervised pretraining on all 612 cells (positives: the same cell in different runs), then the Siamese step | Do the 433 unlabeled cells help? | ~1 day |

Stage 4 needs a small refactor of [`classifier/open_set_classifier.py`](../classifier/open_set_classifier.py) so the
per-run scorer can be swapped out. Iteration-3 outputs must stay identical, and I'll diff them to confirm.

## 7. Evaluation

- **Folds:** outer LOMO with the same 5 folds and the same 179 labeled cells as iteration 3.
- **Early stopping and settings:** decided on one inner mouse inside each training fold, never the held-out mouse.
  Defaults are fixed in advance; the only search is window length (128 / 256 frames).
- **Metrics:** pooled and per-mouse AUROC, balanced accuracy at 0.5 (after calibration), and Brier score. Each is the
  mean ± SD over 3 seeds, because networks trained on 179 cells vary a lot from seed to seed.
- **Comparison with iteration 3:** a bootstrap over cells for the AUROC difference on the same cells, with its 95%
  interval.
- **Mouse leakage check:** a logistic probe that predicts the training mouse from the embeddings. Accuracy near chance
  (25% for 4 mice) means the embedding doesn't encode the recording.
- **Interpretation:** correlation of the network's cell scores with the 6 iteration-3 features, to see whether it
  learned something new or rediscovered them.

## 8. Compute

- **CPU:** 16 cores and 125 GB RAM are enough for this model size; the estimates above assume CPU.
- **GPU:** the GTX 1050 Ti (4 GB, compute capability 6.1) is not usable with the installed torch 2.13 + CUDA 13.0,
  which has no kernels for it. Torch's own warning suggests the CUDA 12.6 build would work. That would go in a
  separate environment, so the current one stays unchanged. It would speed up Stages 2–5 several-fold.

## 9. Risks

- **Too few labeled cells.** 179 labeled cells from 5 mice: one held-out mouse can swing the AUROC (e.g. 5952 has only
  6 PV cells).
- **5882's labels disagree with the features** (iteration 3 AUROC 0.67 even in-sample). It stays in training and in
  the evaluation for comparability, and results are also reported without it.
- **Window views are correlated.** Many windows from 179 cells are not independent samples. Seeds and the bootstrap
  over cells (not windows) account for this.

## 10. Decisions needed before starting

1. **GPU:** set up a separate environment with torch built for CUDA 12.6? Otherwise everything runs on CPU.
2. **Window length:** 256 frames (16.5 s) as the default, with 128 as the only alternative?
3. **Unlabeled cells:** include Stage 5 (self-supervised pretraining on the 433 unlabeled cells)?
4. **Order of work:** run Stage 0 first. It takes 30 minutes and answers part of the spectrogram question before any
   deep learning.

## 11. Planned layout

```
exp2_Siamese/
  README.md                 this plan; findings get added below
  analysis/                 read-only data analyses (activity structure)
  siamese.py                encoder, pair head, pair sampler, training loop
  run_lomo.py               LOMO driver: folds, seeds, ablations, metrics
  results/                  per-configuration metrics and predictions
utils/signal_windows.py     shared with exp3_CNN: loading, normalization, windows
```

## Findings

See [FINDINGS.md](FINDINGS.md).
