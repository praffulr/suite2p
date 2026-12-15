# Experiment 3: findings (off-the-shelf CNNs with a classification layer, PV vs SST)

The plan is in [README.md](README.md). This file summarizes the results.

**Setup**
- **Data:** the same 179 labeled cells (70 PV, 109 SST) of the 5 training mice and the same leave-one-mouse-out (LOMO)
  folds as iteration 3.
- **Input:** 256-frame windows (16.5 s) of 4 channels: `spks`, `dff`, the non-cell population trace `pop`, and
  neuropil `neu`. Each channel is scaled per mouse.
- **Cell score:** the mean logit over all of the cell's non-overlapping windows.
- **No tuning on the held-out mouse:** a fixed budget of 1500 steps (1000 for ResNet-18), with the same learning rate
  and augmentation for every model, chosen before seeing any result. The model of the last step is evaluated.

## 1. Results

AUROC on the held-out mouse (SST positive). The first three rows are references from the feature-based pipeline.

| Model | 5882 | 5950 | 5952 | 5954 | 6878 | Mean | Mean without 5882 | Pooled | Balanced accuracy |
|---|---|---|---|---|---|---|---|---|---|
| Iteration 3 (6 features, logistic regression) | 0.673 | 0.996 | 0.886 | 0.989 | 0.961 | 0.901 | 0.958 | 0.876 | 0.850 |
| Stage 0: spectral features only ([exp2](../exp2_Siamese/FINDINGS.md)) | 0.774 | 1.000 | 0.930 | 0.945 | 0.945 | 0.919 | 0.955 | 0.919 | 0.864 |
| Stage 0: 6 features + spectral | 0.707 | 1.000 | 0.939 | 0.978 | 0.956 | 0.916 | 0.968 | 0.895 | 0.854 |
| A. MiniRocket + ridge | 0.736 | 0.996 | 0.877 | 0.978 | 0.937 | 0.905 | 0.947 | 0.920 | 0.838 |
| **B. 1D ResNet** (ensemble of 3 seeds) | 0.707 | 1.000 | 0.956 | 0.978 | **0.990** | 0.926 | 0.981 | 0.948 | 0.868 |
| B. 1D ResNet without the `pop` channel | 0.750 | 0.996 | 0.904 | 0.956 | 0.873 | 0.896 | 0.932 | 0.901 | 0.861 |
| B. InceptionTime (ensemble of 3 seeds) | 0.716 | 1.000 | **0.965** | 0.978 | 0.989 | **0.930** | **0.983** | 0.946 | **0.884** |
| C. ResNet-18 on spectrograms, ImageNet-pretrained | 0.731 | 1.000 | 0.912 | **0.989** | 0.985 | 0.923 | 0.971 | **0.949** | 0.878 |
| C. ResNet-18 on spectrograms, from scratch | 0.702 | 1.000 | 0.912 | 0.978 | 0.986 | 0.916 | 0.969 | 0.945 | 0.873 |

Seeds barely matter. The 3 seeds of the 1D ResNet agree to within 0.002 in mean AUROC (0.924, 0.925, 0.926), and
those of InceptionTime to within 0.008 (0.926, 0.931, 0.923). The results are not a lucky initialization.

**Difference from iteration 3**
- 95% intervals from 2000 bootstrap resamples of the cells within each mouse.
- Full table: [`../results/model_comparison/difference_vs_iteration3.csv`](../results/model_comparison/difference_vs_iteration3.csv).

| Model | Δ mean AUROC over mice [95% CI] | Δ pooled AUROC [95% CI] |
|---|---|---|
| MiniRocket | +0.004 [−0.042, +0.053] | +0.044 [−0.014, +0.105] |
| 1D ResNet (3 seeds) | +0.025 [0.000, +0.058] | **+0.072 [+0.033, +0.115]** |
| 1D ResNet without `pop` | −0.005 [−0.058, +0.047] | +0.026 [−0.027, +0.075] |
| InceptionTime (3 seeds) | **+0.029 [+0.002, +0.063]** | **+0.070 [+0.029, +0.114]** |
| ResNet-18 spectrogram, pretrained | +0.022 [−0.004, +0.055] | **+0.073 [+0.027, +0.123]** |
| ResNet-18 spectrogram, scratch | +0.015 [−0.017, +0.051] | **+0.070 [+0.024, +0.115]** |

## 2. What the results say

1. **Trained CNNs beat the 6-feature model, mainly through pooled AUROC.**
   - **Pooled AUROC:** 0.945–0.949 against 0.876, and the interval excludes 0 for every trained CNN.
   - **Mean per-mouse AUROC:** improves by about +0.025. The interval excludes 0 only for InceptionTime (+0.029
     [+0.002, +0.063]) and just touches 0 for the 1D ResNet.
   - **What that means:** CNN scores are on a more comparable scale across mice. A threshold set on 4 mice transfers
     better to the fifth, which is what the pooled number measures. Ranking within one mouse improves less.
   - **Where the per-mouse gain comes from:**
     - 5952: 0.886 → 0.956–0.965 (1D ResNet, InceptionTime).
     - 6878: 0.961 → 0.990.
2. **The architecture barely matters.** The 1D ResNet, InceptionTime and both ResNet-18s land within 0.01 of each
   other on every summary. The limit is the data (179 cells, 5 mice), not the model.
3. **The population channel is essential.** Without `pop`, the 1D ResNet falls back to iteration-3 level (mean 0.896,
   pooled 0.901). The largest loss is on 6878 (0.990 → 0.873). This agrees with the feature-based finding that coupling
   to the population is the strongest single feature.
   - The network learns how the cell's activity relates to the population; the cell's own trace isn't enough.
   - Mouse 5882 is the exception: it gets slightly *better* without `pop` (0.707 → 0.750). This fits the earlier
     observation that coupling separates the two types in the wrong direction in 5882.
4. **Mouse 5882 is unsolved by every model (0.70–0.75).** No architecture, input representation or feature set gets
   5882 above 0.78 (the best is Stage 0 spectral-only, 0.774). Whatever is different about 5882 isn't visible in these
   signals. Its labels, imaging quality or the cells' state are the next things to check.
5. **Spectrograms are as good as raw signals, not better.**
   - The ResNet-18 on log-STFT images of `spks`, `pop` and `neu` matches the 1D models.
   - ImageNet pretraining helps a little (0.923 vs 0.916 mean), and it trains 2.4× faster because only the last block
     and the head learn.
   - This matches the expectation in the README: a spectrogram is a fixed front-end, not new information.
6. **MiniRocket (random convolution features + ridge, no training of the features) is the weakest window model.**
   - Its mean, 0.905, is level with iteration 3, though its pooled AUROC is 0.920.
   - Its features identify the mouse almost perfectly (section 3), so the ridge has to work against mouse differences.

## 3. Do the embeddings encode the mouse?

How well can a cell's embedding (training cells of each fold) predict its mouse (4 mice, chance 0.25) and its type
(chance 0.5)? Measured with a cross-validated logistic regression, giving balanced accuracy averaged over the 5 folds:

| Model | Predicts the mouse | Predicts the type |
|---|---|---|
| 1D ResNet | 0.76 | 0.94 |
| InceptionTime | 0.77 | 0.93 |
| ResNet-18 spectrogram, pretrained | 0.91 | 0.91 |
| MiniRocket features | **0.995** | 0.85 |
| Siamese ([exp2](../exp2_Siamese/FINDINGS.md)) | 0.91 | 0.84 |

The classifier networks trained end to end keep the least mouse identity and the most type information. MiniRocket's
fixed features are dominated by the mouse.

## 4. Figures

**The LDA-plot analogue for each model** (`results/<model>/figures/classifier_axis_seed<k>.png`)
- One panel per held-out mouse.
- **x:** the model's cell score. This is exactly the classifier's decision value, so the vertical line at 0 is the
  decision boundary.
- **y:** the main direction of the cell embeddings orthogonal to the classifier axis, fitted on the fold's training
  cells.
- **Held-out cells:** large markers. Shape is the true type (▲ PV, ■ SST); color is the call (blue PV, orange SST).
- **Training cells of the fold:** faded.

**Files**
- [1D ResNet, seed 0](results/resnet1d/figures/classifier_axis_seed0.png) (also
  [seed 1](results/resnet1d/figures/classifier_axis_seed1.png), [seed 2](results/resnet1d/figures/classifier_axis_seed2.png))
- [1D ResNet without `pop`](results/resnet1d_no_pop/figures/classifier_axis_seed0.png)
- [InceptionTime, seed 0](results/inception/figures/classifier_axis_seed0.png) (also
  [seed 1](results/inception/figures/classifier_axis_seed1.png), [seed 2](results/inception/figures/classifier_axis_seed2.png))
- [ResNet-18 spectrogram, pretrained](results/resnet18_spec_pretrained/figures/classifier_axis_seed0.png)
- [ResNet-18 spectrogram, scratch](results/resnet18_spec_scratch/figures/classifier_axis_seed0.png)
- [MiniRocket](results/minirocket/figures/classifier_axis_seed0.png)
- [All models side by side](../results/model_comparison/model_comparison.png)

**What the 1D ResNet figure shows**
- In 5950, 5954 and 6878 the held-out cells fall on the same sides of 0 as the training cells.
- In 5952 the single misplaced SST cell sits just left of 0.
- In 5882 the held-out cells cluster near 0, with PV and SST mixed. The model is unsure of 5882 rather than
  confidently wrong.

## 5. How much does InceptionTime rely on the population channel?

Two measurements, seed 0, same LOMO folds. All values are AUROC on the held-out mouse.

- **Retrain without `pop`:** `run_cnn.py --channels spks dff neu`. Can the task be solved without it?
- **Test-time occlusion:** `channel_occlusion.py`. How much does the trained 4-channel model use each channel?
  - *Zero:* the channel is set to 0.
  - *Swap:* the channel is replaced by the same channel from a random other window of the same mouse. It stays
    realistic but loses its timing relative to the cell. Averaged over 3 repeats.

| Input | 5882 | 5950 | 5952 | 5954 | 6878 | Mean | Mean without 5882 | Pooled | Balanced accuracy |
|---|---|---|---|---|---|---|---|---|---|
| All 4 channels (intact) | 0.707 | 1.000 | 0.956 | 0.978 | 0.987 | 0.926 | 0.980 | 0.942 | 0.880 |
| Retrained without `pop` | 0.726 | 0.998 | 0.904 | 0.967 | 0.886 | 0.896 | 0.939 | 0.904 | 0.872 |
| `pop` zeroed | 0.697 | 0.842 | 0.868 | 0.945 | 0.511 | **0.773** | 0.792 | 0.706 | 0.521 |
| `pop` swapped | 0.673 | 0.962 | 0.909 | 0.993 | 0.674 | 0.842 | 0.884 | 0.762 | 0.500 |
| `dff` zeroed | 0.692 | 0.922 | 0.649 | 0.912 | 0.855 | 0.806 | 0.835 | 0.804 | 0.696 |
| `dff` swapped | 0.697 | 0.903 | 0.737 | 0.912 | 0.829 | 0.816 | 0.845 | 0.800 | 0.534 |
| `neu` zeroed | 0.736 | 0.996 | 0.737 | 0.923 | 0.933 | 0.865 | 0.897 | 0.737 | 0.580 |
| `neu` swapped | 0.708 | 1.000 | 0.927 | 0.956 | 0.901 | 0.898 | 0.946 | 0.851 | 0.775 |
| `spks` zeroed | 0.712 | 0.982 | 0.781 | 0.956 | 0.975 | 0.881 | 0.923 | 0.904 | 0.849 |
| `spks` swapped | 0.710 | 0.995 | 0.880 | 0.978 | 0.983 | 0.909 | 0.959 | 0.935 | 0.630 |

The intact model reproduces the earlier seed-0 run (0.926 / 0.945 pooled).

1. **`pop` is the input the trained model depends on most.**
   - Zeroing it costs the most mean AUROC of any channel: −0.15.
   - Swapping it with a mismatched `pop` sends every cell to SST (100% called SST, balanced accuracy 0.50). The
     model reads a cell that doesn't follow the population as SST. It uses the **timing** of the cell's activity
     relative to the population, i.e. coupling, and not just the presence of a population trace.
   - 6878 depends on it almost entirely: intact 0.987, zeroed 0.511, swapped 0.674.
2. **Retraining without `pop` gives the same picture as for the 1D ResNet.**
   - Mean falls 0.926 → 0.896 and pooled 0.942 → 0.904, which is iteration-3 level.
   - The losses are in 6878 (−0.10) and 5952 (−0.05). 5882 slightly improves (0.707 → 0.726), as with the ResNet.
   - So the network can partly compensate from the cell's own traces, but not fully.
3. **`dff` is the second most important channel.** Swapped, the mean is 0.816; it carries the 5952 separation
   (0.956 → 0.737).
   - `neu` matters moderately. Zeroing it hurts more than swapping, because 0 is an unusual neuropil level.
   - `spks` matters least, since the model can get most of its information from `dff`.
4. **5954 doesn't need `pop`:** swapped 0.993 against intact 0.978. Its PV and SST cells differ already in their own
   traces.
5. **Caveats**
   - Occluded inputs are outside the training distribution. This is why many conditions shift the threshold
     (balanced accuracy, fraction called SST) much more than the ranking (AUROC).
   - One seed only. Seeds differed by ≤ 0.008 in mean AUROC so far.

Outputs:
- [results/inception_occlusion/occlusion_metrics.csv](results/inception_occlusion/occlusion_metrics.csv)
- per-cell logits in `occlusion_predictions.csv`
- fold models in `models/`
- [results/inception_no_pop/metrics.csv](results/inception_no_pop/metrics.csv)

## 6. Scoring rules and window length (InceptionTime, seed 0)

These test whether the windows should be longer, or combined differently, before building a sequence model (LSTM)
over them.

**Setup**
- **Scoring rules:** [whole_run_inference.py](whole_run_inference.py), on the saved fold models. No retraining.
- **Window sweep:** `run_cnn.py --window --batch --kernels`.
  - The kernels are scaled with the window so the receptive field stays about 80–90% of it: 256 frames → 39/19/9,
    128 → 19/9/5, 64 → 9/5/3.
  - Frames per batch are kept constant: 128 / 256 / 512 windows.
  - The time mask is 5% of the window.
  - The 256-frame models are the seed-0 fold models of the occlusion run.

| Window | Parameters | Training per fold | Scoring | Mean AUROC | Without 5882 | Pooled | Balanced accuracy | 5952 | 5954 |
|---|---|---|---|---|---|---|---|---|---|
| 256 (16.5 s) | 472k | 4.5 min | windows (83% of frames) | 0.926 | 0.980 | 0.942 | 0.880 | 0.956 | 0.978 |
| 256 | | | whole run | 0.928 | 0.983 | 0.946 | 0.884 | 0.965 | 0.978 |
| 128 (8.3 s) | 263k | 4.4 min | windows (92%) | 0.921 | 0.973 | 0.940 | 0.851 | 0.930 | 0.978 |
| 128 | | | whole run | 0.922 | 0.976 | 0.947 | 0.856 | 0.939 | 0.978 |
| 64 (4.1 s) | 165k | 3.5 min | windows (96%) | 0.908 | 0.960 | 0.943 | 0.863 | 0.904 | 0.956 |
| 64 | | | whole run | 0.917 | 0.970 | 0.948 | 0.863 | 0.930 | 0.967 |

Other scoring rules on the 256-frame models (all frames unless noted):

| Scoring rule | Mean AUROC | Pooled |
|---|---|---|
| Median of window logits (83% of frames) | 0.924 | 0.936 |
| 20% trimmed mean (83% of frames) | 0.926 | 0.939 |
| Windows + one end-aligned window per run | 0.924 | 0.944 |
| Whole run, weighted by run length | 0.926 | 0.942 |

Full tables: `results/<tag>/scoring_metrics.csv` for `inception_occlusion`, `inception_w128` and `inception_w64`.

1. **How the windows are scored doesn't matter.**
   - Scoring every frame (end window, or whole runs in one pass) instead of 83% changes AUROC by at most 0.004.
   - Median, trimmed mean and run-length weighting change it by at most 0.006.
   - So the dropped run ends cost nothing, and a learned way of combining windows (attention pooling) has little
     room to help.
2. **Context beyond a few seconds adds little.**
   - From 256 to 64 frames, mean AUROC drops 0.018 (0.926 → 0.908) and pooled AUROC doesn't drop at all.
   - The loss is concentrated in 5952 (0.956 → 0.904) and slightly 5954.
   - With whole-run scoring, which removes the window-edge padding that dominates short windows, the 64-frame model
     reaches 0.917, within 0.011 of the 256-frame model.
   - What separates PV from SST in most mice is visible within about 4 s.
3. **What this means for an LSTM over windows:** the headroom from longer context is small. It is at most about what
   5952 loses between 256 and 64 frames, and nothing for the pooled AUROC.
   - A sequence model would mainly have to beat a mean that already works. I would not build it before the per-mouse
     problems (5882, the 6878 novelty) are understood.
4. **Caveats**
   - One seed. Seeds differed by up to 0.008 in mean AUROC.
   - Shorter windows also mean fewer parameters (472k → 165k), so window length and model size are confounded.

## 7. Open-set classifier with InceptionTime (seed 0, leave-one-mouse-out)

[open_set_inception.py](open_set_inception.py) wraps the seed-0 fold models in the layers of iteration 3's
open-set classifier.

| Layer | How it works here |
|---|---|
| Score | mean window logit |
| Calibration | Platt scaling |
| Conformal sets | class-conditional split conformal, α = 0.1: {PV} / {SST} → call, {PV, SST} → Unsure, {} → Other |
| Novelty | Mahalanobis distance of the mean 128-d embedding to the fold model's training cells; above the 95% quantile of their own distances → Other |
| Per-cell confidence | interval from bootstrapping runs, and run agreement, as in iteration 3 |

**Two compromises, both made without retraining:**
- **Calibration is "cross-fold".** For held-out mouse m, calibration and conformal thresholds are fitted on the
  held-out cells of the other 4 folds. No label of m is used, but those 4 models were trained with m included.
- **The novelty threshold is in-sample.** The network was trained on the cells that define it.

The labeled cells' metrics come from `evaluate()` of iteration 3. Unlabeled ROIs aren't scored, because they are not
in the signal cache.

| All 179 labeled cells | Iteration 3 | InceptionTime, no novelty | InceptionTime, novelty on raw embedding | InceptionTime, novelty on mouse-centered embedding |
|---|---|---|---|---|
| AUROC of calibrated P(SST), pooled | 0.876 | **0.920** | 0.920 | 0.920 |
| Balanced accuracy | 0.850 | **0.878** | 0.878 | 0.878 |
| Calibration error (ECE) / Brier | 0.138 / 0.130 | **0.079 / 0.100** | same | same |
| Conformal coverage PV / SST (target 0.90) | 0.90 / 0.91 | 0.89 / 0.91 | same | same |
| Unsure ({PV, SST}) | 34% | 9% | 4% | 8% |
| Other | 4% | 0% | **55%** | 30% |
| Committed to PV or SST | 62% | **90%** | 41% | 62% |
| Accuracy when committed | 0.856 | **0.889** | 0.904 | 0.865 |
| Accuracy on the 50% / 70% most confident cells | 0.922 / 0.897 | **0.956 / 0.921** | same | same |

Share called Other per mouse (raw / mouse-centered embedding):

| Mouse | 5882 | 5950 | 5952 | 5954 | 6878 |
|---|---|---|---|---|---|
| Raw | 0.66 | 0.09 | 0.84 | 0.05 | 0.85 |
| Mouse-centered | 0.00 | 0.05 | 0.20 | 0.00 | 0.74 |

1. **InceptionTime is a much better score for the open-set classifier.**
   - At the same conformal coverage it commits for 90% of cells instead of 62%, and is more accurate when it does.
   - It is better calibrated, and its conformal sets are mostly single classes (91% against 65%).
   - Iteration 3's large Unsure share (34%) mostly disappears.
2. **Novelty on the raw embedding is not usable.** It calls 55% of the labeled cells Other, mostly in whole mice.
   - The embedding still encodes the mouse (section 3), so a new mouse looks novel.
   - The in-sample threshold makes this worse.
3. **Centering each mouse's embeddings on their own mean fixes it for 4 of 5 mice (0–20% Other).**
   - This is label-free, like iteration 3's within-mouse scaling, with the same assumption that the mouse has a mix
     of cell types.
   - 6878 stays at 74% Other. Its cell list is suite2p probability > 0.5 rather than hand-curated, which may make its
     cells differ from the others beyond a shift.
   - An honest novelty threshold needs out-of-fold distances, i.e. nested retraining (~90 min per seed).
4. **5882 is worse than in iteration 3:** SST coverage 0.44 against 0.69, and accuracy when committed 0.56 against 0.60.
   - The network is confidently wrong there more often. No novelty variant flags it: 0% Other after centering.
5. **Recommended configuration:** InceptionTime score + cross-fold calibration + conformal sets.
   - For novelty, either keep iteration 3's 6-feature novelty or validate an embedding threshold properly first.
   - On the SOM-Cre recordings the mouse-centered variant would be biased, because those mice contain only SST cells.

Outputs: [results/inception_open_set/](results/inception_open_set/)
- `cell_predictions.csv`
- `metrics_summary.csv`
- `comparison_vs_iteration3.csv` (with per-mouse rows)
- `reliability.csv`

## 8. Recommendation

- **Use the 1D ResNet as the window model.** Use 4 channels including `pop`, and an ensemble of 3 seeds. It is
  stable, has the best mean and mean without 5882 (0.926 / 0.981), and is the fastest of the strong models
  (2.5 min per fold on the GTX 1050 Ti).
  - InceptionTime (3 seeds) is marginally higher (mean 0.930 vs 0.926, which is within noise) but 1.8× slower. Use
    it if run time doesn't matter.
  - For the open-set pipeline, its cell score can replace or join the 6 features. Calibration and conformal sets would
    then be refitted on its scores.
- **Caveat: 5 mice is a small test.** The gain over iteration 3 is clear in pooled AUROC but borderline in mean
  per-mouse AUROC. The SOM-Cre recordings are an independent test that would settle it. They are not used here, as
  requested.

## 9. Compute

All runs are on the GTX 1050 Ti (4 GB) in `gpu_env`, fp32. Times are per LOMO fold (5 folds per seed):

| Model | Steps | Time per fold |
|---|---|---|
| MiniRocket (CPU, 8 cores) | — | ~2 min |
| 1D ResNet | 1500 | 2.5 min |
| InceptionTime | 1500 | 4.5 min |
| ResNet-18 spectrogram, pretrained (layer4 + head trained) | 1000 | 2.9 min |
| ResNet-18 spectrogram, scratch | 1000 | 6.8 min |

**Reproduce**

```bash
conda activate gpu_env
CUDA_VISIBLE_DEVICES="" python exp3_CNN/minirocket_lomo.py
python exp3_CNN/run_cnn.py --model resnet1d --seeds 0 1 2
python exp3_CNN/run_cnn.py --model resnet1d --channels spks dff neu --tag resnet1d_no_pop
python exp3_CNN/run_cnn.py --model inception
python exp3_CNN/run_cnn.py --model inception --seeds 1 2 --tag inception_seeds12   # merged with seed 0 by the summary
python exp3_CNN/run_cnn.py --model resnet18_spec_pretrained --channels spks pop neu --steps 1000
python exp3_CNN/run_cnn.py --model resnet18_spec_scratch --channels spks pop neu --steps 1000
python exp3_CNN/run_cnn.py --model inception --channels spks dff neu --tag inception_no_pop
python exp3_CNN/channel_occlusion.py --model inception --seeds 0          # also saves the seed-0 fold models
python exp3_CNN/whole_run_inference.py --tag inception_occlusion
python exp3_CNN/run_cnn.py --model inception --window 128 --batch 256 --kernels 19 9 5 --tag inception_w128 --save-models
python exp3_CNN/run_cnn.py --model inception --window 64 --batch 512 --kernels 9 5 3 --tag inception_w64 --save-models
python exp3_CNN/whole_run_inference.py --tag inception_w128 --window 128 --kernels 19 9 5
python exp3_CNN/whole_run_inference.py --tag inception_w64 --window 64 --kernels 9 5 3
python exp3_CNN/open_set_inception.py --tag inception_occlusion
python utils/summarize_models.py            # base env: figures, comparison table and plot
```
