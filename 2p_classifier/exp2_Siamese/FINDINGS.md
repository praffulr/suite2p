# Experiment 2: findings (Siamese network on the signal traces, PV vs SST)

The plan and the reasoning behind it are in [README.md](README.md). This file summarizes the results.

**Evaluation:** the same 179 labeled cells (70 PV, 109 SST) of the 5 training mice and the same leave-one-mouse-out
(LOMO) folds as iteration 3. No SOM-Cre data is used.

## 1. Question: normalizing across recordings and mice

What was implemented, in [`utils/signal_windows.py`](../utils/signal_windows.py):
- **Per-mouse scaling of each channel.** `spks` as log1p in noise units, `dff` in noise units, the non-cell population
  trace z-scored, neuropil, all clipped at ±20.
- **Mouse- and class-balanced sampling:** each training mouse and type is drawn equally often.

**Does it remove the mouse?** No representation removes it completely (see section 4).
- The CNN classifiers trained end to end keep the least of it: their embeddings predict the mouse at about 0.76
  balanced accuracy, against 0.25 by chance.
- The Siamese embeddings keep more.

## 2. Question: trimming to the active region

Answered by measurement ([`analysis/activity_structure_output.txt`](analysis/activity_structure_output.txt), README
section 3):
- **Activity is only moderately concentrated.**
  - A cell's busiest 20% of 10 s windows hold 33–48% of its `spks`.
  - The population-defined high-activity state, the top 25% of frames, holds only 31–35% of events.
  - Activity is 7–19% higher in the first tenth of a run and flat after that.
- **When a cell is active relative to the population is itself the PV / SST signal.** PV cells' busy windows overlap
  other cells' busy windows more (0.30–0.43) than SST cells' do (0.24–0.33).
- **Coupling, the strongest feature, separates the types worse in high-activity frames.** Its |AUROC − 0.5| is 0.20
  there, against 0.30 over all frames and 0.32 in low-activity frames.

**Conclusion:** don't trim. Use full runs with random 256-frame crops, and give the network the population trace as a
channel so it can weigh active and quiet periods itself. Trimming each cell to its own active stretch, as in the
earlier attempt, also destroys the alignment with the population. That is the likely reason it didn't help.

## 3. Question: does a spectral representation help? (Stage 0)

Welch power-spectrum relative band powers (5 bands) and coherence with the non-cell population (5 bands) were added
to the iteration-3 LOMO pipeline ([`stage0_spectral_features.py`](stage0_spectral_features.py), results in
[`results/stage0/`](results/stage0/)):

| Features | 5882 | 5950 | 5952 | 5954 | 6878 | Mean | Without 5882 | Pooled | Balanced accuracy |
|---|---|---|---|---|---|---|---|---|---|
| Iteration 3 (6 features) | 0.673 | 0.996 | 0.886 | 0.989 | 0.961 | 0.901 | 0.958 | 0.876 | 0.850 |
| + power spectrum | 0.692 | 1.000 | 0.939 | 0.978 | 0.956 | 0.913 | 0.968 | 0.890 | 0.856 |
| + coherence | 0.673 | 0.996 | 0.877 | 0.989 | 0.963 | 0.900 | 0.956 | 0.879 | 0.854 |
| + both | 0.707 | 1.000 | 0.939 | 0.978 | 0.956 | 0.916 | 0.968 | 0.895 | 0.854 |
| **Spectral features only** | **0.774** | 1.000 | 0.930 | 0.945 | 0.945 | **0.919** | 0.955 | **0.919** | **0.864** |

**What this shows**
- **Power-spectrum features help a little;** coherence adds nothing beyond `pop_coupling`.
- **Spectral features alone match the 6 features** (mean 0.919 vs 0.901) and give the best result on the hard mouse
  5882 of any model (0.774). They are also the best calibrated (ECE 0.068 vs 0.138).
- **In network form:** the ResNet-18 on spectrograms matches the raw-signal 1D CNN without beating it
  ([exp3 findings](../exp3_CNN/FINDINGS.md)). A spectral view is as informative as the raw trace, not more.

## 4. Siamese network

**Model:** [`siamese.py`](siamese.py).
- **Encoder:** the 1D ResNet of exp3, plus a 64-d projection.
- **Pair head:** P(same type) from [|a − b|, a·b].
- **Pair sampling:** same-type partners come from a different mouse 75% of the time, and other-type partners from the
  same mouse 75% of the time, so that mouse identity can't be a shortcut.
- **Scoring a cell:** each window is compared with 16 reference windows of every training cell. The window score is
  mean P(same | SST) − mean P(same | PV), and the cell score is the mean over its windows.
- **Budget and channels:** the same 1500-step budget and 4 channels as the CNNs.

| Model | 5882 | 5950 | 5952 | 5954 | 6878 | Mean | Without 5882 | Pooled | Balanced accuracy |
|---|---|---|---|---|---|---|---|---|---|
| Siamese, seed 0 | 0.712 | **0.229** | 0.939 | 0.956 | 0.973 | 0.762 | 0.774 | 0.833 | 0.742 |
| Siamese, seed 1 | 0.697 | 0.996 | 0.939 | 0.967 | **0.914** | 0.903 | 0.954 | 0.884 | 0.805 |
| Siamese, ensemble of the 2 seeds | 0.707 | 0.996 | 0.939 | 0.956 | 0.969 | 0.913 | 0.965 | 0.903 | 0.866 |
| 1D ResNet classifier (exp3, 3 seeds), for comparison | 0.707 | 1.000 | 0.956 | 0.978 | 0.990 | **0.926** | **0.981** | **0.948** | 0.868 |

**Best case: the Siamese network is close to, but below, the classifier with the same encoder.**
- Ensemble of 2 seeds: mean 0.913 vs 0.926, pooled 0.903 vs 0.948.
- Against iteration 3, the ensemble improves pooled AUROC by +0.027 [+0.001, +0.059] and mean per-mouse AUROC by
  +0.012 [−0.020, +0.049].

**It is unstable from seed to seed, where the classifiers are not:**
- Seed 0 failed on 5950 (0.229); seed 1 gets 0.996 on it.
- Seed 1 is weakest on 6878 (0.914 vs 0.973 for seed 0).
- Over the 3 classifier seeds, the per-mouse AUROC of the 1D ResNet varies by at most 0.01.

**The seed-0 5950 fold failed during training; the inverted AUROC isn't a learned reverse signal:**
- **Collapsed scores:** every held-out cell scores 0.02–0.04, a near-constant offset.
- **The training cells are wrong too:** the training cells' own scores are inverted (mean SST −0.021 vs PV −0.004).
- **Highest loss:** its final pair loss, 0.62, is the highest of the 5 folds.
- **The embedding learned mouse identity, not type.** For this fold, the cell embeddings predict the training mouse
  perfectly (balanced accuracy 1.00) but the type only at 0.67. In the
  [figure](results/siamese/figures/classifier_axis_seed0.png), the training cells form separate bands by mouse.

**The same pattern explains the weak fold in seed 1.** For 6878, the embedding predicts the mouse at 1.00 and the type
at 0.81, the lowest of its folds.

**Embeddings across all folds** (cross-validated logistic regression on the training cells' embeddings, balanced
accuracy averaged over the 5 folds; chance is 0.25 for mouse and 0.5 for type):

| Model | Predicts the mouse | Predicts the type |
|---|---|---|
| 1D ResNet classifier (exp3), seed 0 | 0.76 | 0.94 |
| InceptionTime classifier (exp3), seed 1 | 0.76 | 0.94 |
| Siamese, seed 0 | 0.91 | 0.84 |
| Siamese, seed 1 | 0.85 | 0.89 |

In every Siamese run, the fold whose embedding identifies the mouse best is the fold that does worst on its held-out
mouse.

**Why the Siamese setup does worse here**
- **A weaker training signal.** A pair loss teaches "same or different". With only 4 training mice, an easy way to
  lower it is to cluster by recording.
- **The pair sampling resists this but can't prevent it.** It penalizes "same mouse ⇒ same type", but the network can
  still use mouse identity together with within-mouse differences. Whether it does depends on the seed. A classifier
  head trained directly on type with balanced batches doesn't have that route.
- **Siamese networks pay off in few-shot settings with many classes.** Here there are 2 classes and 179 labeled cells,
  so a direct classifier is the better fit.

**Figures:** classifier-axis plots for [seed 0](results/siamese/figures/classifier_axis_seed0.png) and
[seed 1](results/siamese/figures/classifier_axis_seed1.png). They have the same layout as the exp3 figures.
- **x:** the Siamese cell score.
- **y:** the main embedding direction orthogonal to the SST − PV prototype axis.
- Model comparison: [all models side by side](../results/model_comparison/model_comparison.png).

## 5. Conclusions

1. **Normalization:** per-mouse channel scaling plus mouse- and class-balanced sampling is enough for a classifier to
   transfer across mice (exp3 pooled AUROC 0.948). It is not enough to stop a Siamese network from encoding the mouse.
2. **Trimming:** don't. The population-relative timing is the signal, and trimming each cell to its active stretch
   destroys it. Keep full runs and supply the population trace as an input.
3. **Spectral representation:** spectral features alone match the 6-feature model and are best on mouse 5882. As
   network input, spectrograms are as good as raw traces but not better.
4. **Siamese vs classifier:** for 2 classes and 5 mice, the direct classifier (exp3 1D ResNet) is better (pooled
   0.948 vs 0.903) and robust to the seed; the Siamese network is not. A Siamese / metric-learning approach becomes worth revisiting with unlabeled pretraining (deferred, as
   requested) or many more mice. A mouse-adversarial term, such as gradient reversal on a mouse head, would be the
   first thing to add.

## 6. Reproduce

```bash
python exp2_Siamese/analysis/activity_structure.py                 # base env
python exp2_Siamese/stage0_spectral_features.py                    # base env
conda activate gpu_env
python exp2_Siamese/siamese.py --seeds 0                           # ~5 min per fold on the GTX 1050 Ti
python exp2_Siamese/siamese.py --seeds 1 --tag siamese_seed1       # merged with seed 0 by the summary
python utils/summarize_models.py                                   # base env: figures and comparison
```
