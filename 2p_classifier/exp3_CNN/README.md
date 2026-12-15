# Experiment 3: off-the-shelf CNNs with a classification layer (PV vs SST)

**Status:** plan and discussion, waiting for review. Nothing has been trained.

**Goal:** test whether a standard convolutional architecture, with a PV / SST classification layer at the end and
trained directly on the signal windows, matches or beats the iteration-3 model (6 features + logistic regression).
It also serves as a simpler alternative to the Siamese network in [Experiment 2](../exp2_Siamese/README.md).

**Scope:** the same as Experiment 2.
- Data: the 5 training mice, 179 labeled cells, baseline runs, LOMO on the iteration-3 folds. No SOM-Cre data.
- Shared with Experiment 2: the data module (normalization, windows, input channels) and the evaluation, so the
  results compare directly.

**Result to beat:** iteration 3, LOMO pooled AUROC **0.876** (0.901 mean over held-out mice, 0.958 without 5882),
balanced accuracy 0.850.

---

## 1. Candidate architectures

| Model | Type | Size | Input | Why include it |
|---|---|---|---|---|
| **MiniRocket** (Dempster et al., 2021) | Thousands of fixed random convolution kernels + a linear classifier | no trained conv weights | raw windows | The most "out of the box" option: almost no tuning, minutes on CPU, and among the strongest methods on small time-series datasets. Sets the bar for the trained CNNs. |
| **1D ResNet** (Wang et al., 2017) | Residual 1D CNN | ~0.5M parameters | raw windows | The standard deep baseline for time-series classification |
| **InceptionTime** (Ismail Fawaz et al., 2020) | Ensemble of 5 Inception-style 1D CNNs | ~0.4M each | raw windows | Usually the strongest deep model in time-series benchmarks |
| **ResNet-18, ImageNet-pretrained** (torchvision) | 2D CNN, last layer replaced with a 2-class layer | 11M | log-spectrogram images | Tests transfer from images, and the spectrogram question from a second angle |
| **ResNet-18 from scratch** | same | 11M | log-spectrogram images | Separates the effect of pretraining from the architecture |

Each model outputs one logit per window. The cell score is the mean logit over many windows from all 90 runs, which
mirrors iteration 3 averaging its per-run logits.

## 2. Discussion and expectations

1. **Data size will limit these models more than architecture will.**
   - There are 179 labeled cells from 5 mice. Windows multiply the views (about 45k labeled 16.5 s windows) but not
     the independent samples.
   - ResNet-18 has 11M parameters for 179 cells. Without heavy regularization it will memorize cells and mice.
   - So: small widths for the 1D models, a frozen backbone except the last block for ResNet-18, augmentation, and
     early stopping on an inner mouse.
2. **Without the population channel, a CNN has no access to the strongest signal.**
   - Population coupling can't be computed from one trace. In the LOMO comparison, dropping it lowered iteration 3
     from AUROC 0.876 to 0.806, or from 0.958 to 0.845 without 5882
     ([`pop_coupling_variants`](../results/openSetClassifier/pop_coupling_variants/)).
   - A CNN that sees only the cell's own trace should be judged against 0.806, not 0.876.
   - All models therefore get the population activity channel (non-cell ROIs, the best reference) and the cell's
     neuropil, as in Experiment 2.
3. **A plain classifier has no built-in protection against learning the mouse.** The Siamese pair sampling in
   Experiment 2 makes "same mouse" useless as a cue; a classification layer has nothing equivalent. Normalization
   ([exp2 section 2](../exp2_Siamese/README.md#2-question-1-normalizing-across-recordings-and-mice)) and batches
   balanced by mouse and type matter more here. Optional ablation: an adversarial mouse classifier (gradient reversal)
   that penalizes embeddings that reveal the mouse.
4. **ImageNet pretraining is a weak match for these spectrograms.**
   - The images are small: about 33 frequency bins (0–7.75 Hz) × about 60 time bins.
   - ResNet-18's first layers downsample 4× (a stride-2 convolution and max pooling), which would wipe out most of
     that.
   - Either upsample to at least 128 px or change the first layers (stride 1, no max pooling).
   - Natural-image textures transfer poorly to calcium spectrograms; the main expected benefit is regularization.
     Stacking the cell, population and neuropil spectrograms as the 3 colour channels does match the input format.
5. **Expected outcome:**
   - MiniRocket and a small 1D ResNet with the population channel have the best chance of matching iteration 3.
   - ResNet-18 on spectrograms is the least likely to: spectrograms drop the timing relative to the population (see
     [exp2 section 4](../exp2_Siamese/README.md#4-does-a-spectrogram-representation-help)).
   - Beating 0.876 would show that the traces hold information the 6 features miss.
6. **Interpretation:**
   - Correlate each model's cell scores with the 6 iteration-3 features.
   - Use saliency or Grad-CAM over time to see whether the models attend to shared population events or to the cell's
     isolated events.
   - If a CNN only rediscovers the features, the logistic model is the better tool: simpler, calibrated and
     explainable.

## 3. Plan

The work starts after Experiment 2 Stage 1, the shared data module `utils/signal_windows.py`.

| Stage | What | Rough cost |
|---|---|---|
| A | MiniRocket + logistic regression on the 4-channel windows, LOMO | ~1 h on CPU (needs the `aeon` package) |
| B | 1D ResNet and InceptionTime from scratch, LOMO × 3 seeds; ablation without the population channel | ~5–8 h per model on CPU |
| C | ResNet-18 on 3-channel log-spectrogram images: ImageNet-pretrained (fine-tune the last block + new classification layer) vs from scratch | ~1–2 days on CPU; a few hours on GPU |
| D | Best model through `OpenSetClassifier` (calibration, conformal sets, novelty) for PV / SST / Unsure / Other decisions comparable with iteration 3 | ~1 day |

Training details shared by B and C:
- Loss: class-balanced binary cross-entropy.
- Optimizer: AdamW with cosine learning-rate decay.
- Augmentation: as in Experiment 2 (random crops, amplitude jitter, noise, masking).
- Batches: balanced by mouse and type.
- Early stopping on an inner mouse inside each training fold.

## 4. Evaluation

Identical to [exp2 section 7](../exp2_Siamese/README.md#7-evaluation):
- the same 5 LOMO folds and 179 labeled cells
- pooled and per-mouse AUROC, balanced accuracy and Brier score
- mean ± SD over 3 seeds
- a bootstrap over cells for the difference from iteration 3
- a probe that predicts the mouse from the last hidden layer

## 5. Decisions needed before starting

1. **Install `aeon`** (or `sktime`) for MiniRocket? Neither is installed now.
2. **GPU environment:** shared with Experiment 2. Stage C is slow on CPU.
3. **Order:** run A first. It is cheap and shows quickly whether trained CNNs are worth the cost.

## 6. Findings so far

These come from the analyses done while planning. No CNN has been trained yet.

1. **Population coupling is needed, and non-cell ROIs are the best reference** (LOMO on the iteration-3 pipeline):

   | Coupled to | Pooled AUROC | Balanced accuracy |
   |---|---|---|
   | All ROIs (iteration 3) | 0.876 | 0.850 |
   | Non-cell ROIs | 0.891 | 0.859 |
   | Curated cells | 0.838 | 0.769 |
   | Labeled cells | 0.784 | 0.689 |
   | Dropped | 0.806 | 0.712 |

2. **Trimming to active periods is not expected to help** (details in
   [exp2 section 3](../exp2_Siamese/README.md#3-question-2-trimming-to-the-active-region)).
   - Activity is only moderately concentrated: a cell's busiest 20% of 10 s windows hold 33–48% of its `spks`.
   - The timing of a cell's activity relative to the population is itself the PV / SST signal.
   - Coupling separates PV from SST worse in active periods (|AUROC − 0.5| 0.20, vs 0.30 over all frames).
3. **Window length:** 256 frames (16.5 s) fits every baseline run (shortest 286 frames). 512-frame windows would need
   zero-padding in most 6878 runs, which creates an artifact that marks that mouse.
4. **The earlier 1D ResNet + ArcFace attempt** had three problems that this plan avoids
   ([exp2 section 1](../exp2_Siamese/README.md#1-what-went-wrong-in-the-earlier-attempt)): no normalization, no
   population channel, and evaluation on one held-out mouse or a random split.
5. **Hardware:** the GTX 1050 Ti can't be used with the installed torch (no kernels for compute capability 6.1);
   training runs on CPU unless a separate CUDA 12.6 environment is set up.

## 7. Results

See [FINDINGS.md](FINDINGS.md). (The hardware note in point 5 above is resolved: training ran on the GPU in `gpu_env`, torch 2.7.1+cu118.)

## Planned layout

```
exp3_CNN/
  README.md                   this file; results get added in section 7
  minirocket_lomo.py          Stage A
  cnn1d.py                    1D ResNet, InceptionTime (Stage B)
  resnet2d_spectrogram.py     ResNet-18 on spectrogram images (Stage C)
  run_lomo.py                 LOMO driver shared by B and C
  results/
```
