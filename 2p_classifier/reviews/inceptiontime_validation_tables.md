# InceptionTime vs iteration 3: per-class validation metrics and data coverage

This file collects, in one place:
- the PV / SST metrics of the two validations, leave-one-mouse-out (LOMO) and leave-one-day-out (LODO), for iteration 3
  (6 features) and InceptionTime (exp3);
- how much of each recording InceptionTime actually scores.

All numbers are recomputed from the saved result files listed under each table.

**Data:** the 5 training mice, 179 labeled cells (70 PV, 109 SST). Each mouse has 90 familiar-environment baseline runs,
30 on each of 3 days.

**Models**
- **Iteration 3:** 6 features, per-run logistic regression, Platt calibration. A cell is called SST if P(SST) > 0.5.
- **InceptionTime:**
  - inputs: 4 channels (`spks`, `dff`, `pop`, `neu`), 256-frame windows (16.5 s);
  - training: 1500 steps;
  - ensemble of 3 seeds (mean cell logit). A cell is called SST if logit > 0.

**Metrics:** SST is the positive class.
- **Precision PV:** of the cells called PV, the share that are PV.
- **Recall PV:** of the PV cells, the share called PV. The same for SST.
- **Balanced accuracy:** the mean of the two recalls.
- AUROC doesn't depend on the threshold; the other metrics do.

---

## 1. Leave-one-mouse-out (generalization to a new mouse)

Train on 4 mice and test on all cells of the 5th, for 5 folds. Each cell is predicted once.

### Pooled over the 179 cells

| Model | AUROC | Accuracy | Precision PV | Recall PV | Precision SST | Recall SST | Balanced accuracy |
|---|---|---|---|---|---|---|---|
| Iteration 3 | 0.876 | 0.860 | 0.836 | 0.800 | 0.875 | 0.899 | 0.850 |
| InceptionTime (3-seed ensemble) | **0.946** | **0.899** | **0.919** | **0.814** | **0.889** | **0.954** | **0.884** |

InceptionTime single seeds, pooled:

| Seed | AUROC | Accuracy | Precision PV | Recall PV | Precision SST | Recall SST | Balanced accuracy |
|---|---|---|---|---|---|---|---|
| 0 | 0.945 | 0.899 | 0.919 | 0.814 | 0.889 | 0.954 | 0.884 |
| 1 | 0.947 | 0.883 | 0.889 | 0.800 | 0.879 | 0.936 | 0.868 |
| 2 | 0.948 | 0.899 | 0.919 | 0.814 | 0.889 | 0.954 | 0.884 |

### Per held-out mouse

| Mouse (PV / SST) | Model | AUROC | Accuracy | Precision PV | Recall PV | Precision SST | Recall SST | Balanced accuracy |
|---|---|---|---|---|---|---|---|---|
| 5882 (13 / 16) | Iteration 3 | 0.673 | 0.655 | 0.615 | 0.615 | 0.688 | 0.688 | 0.651 |
| | InceptionTime | 0.716 | 0.690 | 0.667 | 0.615 | 0.706 | 0.750 | 0.683 |
| 5950 (18 / 25) | Iteration 3 | 0.996 | 0.953 | 1.000 | 0.889 | 0.926 | 1.000 | 0.944 |
| | InceptionTime | 1.000 | 0.977 | 1.000 | 0.944 | 0.962 | 1.000 | 0.972 |
| 5952 (6 / 19) | Iteration 3 | 0.886 | 0.840 | 0.750 | 0.500 | 0.857 | 0.947 | 0.724 |
| | InceptionTime | 0.965 | 0.920 | 1.000 | 0.667 | 0.905 | 1.000 | 0.833 |
| 5954 (13 / 7) | Iteration 3 | 0.989 | 0.850 | 1.000 | 0.769 | 0.700 | 1.000 | 0.885 |
| | InceptionTime | 0.978 | 0.900 | 0.923 | 0.923 | 0.857 | 0.857 | 0.890 |
| 6878 (20 / 42) | Iteration 3 | 0.961 | 0.903 | 0.792 | 0.950 | 0.974 | 0.881 | 0.915 |
| | InceptionTime | 0.989 | 0.935 | 1.000 | 0.800 | 0.913 | 1.000 | 0.900 |

**Sources**
- Iteration 3: `results/openSetClassifier/cells_only_reduced6/lomo_predictions_all_rois.csv`.
- InceptionTime: `exp3_CNN/results/inception/` and `inception_seeds12/lomo_predictions.csv`.

---

## 2. Leave-one-day-out (stability across recording days)

**Design**
- All 5 mice. For each day d (1–3), train on the baseline runs of the other two days, then score every cell from the
  runs of day d.
- The same cells are in training and test, recorded on different days. This measures stability over days, not
  generalization to new cells or mice (LOMO does that).

**Scaling of the inputs**
- Iteration 3: features are scaled within each mouse, separately for the training days and the test day.
- InceptionTime: uses the per-mouse channel scale of the cache, computed over all three days. This is one label-free
  number per channel and mouse.

**Pooled** is over the 537 cell × test-day predictions (179 cells × 3 days).

### Pooled over all cells and test days

| Model | AUROC | Accuracy | Precision PV | Recall PV | Precision SST | Recall SST | Balanced accuracy |
|---|---|---|---|---|---|---|---|
| Iteration 3 | 0.906 | 0.864 | 0.878 | 0.757 | 0.857 | 0.933 | 0.845 |
| InceptionTime (3-seed ensemble) | **0.969** | **0.903** | **0.929** | **0.814** | **0.890** | **0.960** | **0.887** |

InceptionTime single seeds, pooled:

| Seed | AUROC | Accuracy | Precision PV | Recall PV | Precision SST | Recall SST | Balanced accuracy |
|---|---|---|---|---|---|---|---|
| 0 | 0.969 | 0.901 | 0.929 | 0.810 | 0.887 | 0.960 | 0.885 |
| 1 | 0.971 | 0.907 | 0.930 | 0.824 | 0.895 | 0.960 | 0.892 |
| 2 | 0.968 | 0.899 | 0.924 | 0.810 | 0.887 | 0.957 | 0.883 |

### Per test day (all mice, 179 cells per day)

| Test day | Model | AUROC | Accuracy | Precision PV | Recall PV | Precision SST | Recall SST | Balanced accuracy |
|---|---|---|---|---|---|---|---|---|
| 1 | Iteration 3 | 0.906 | 0.855 | 0.879 | 0.729 | 0.843 | 0.936 | 0.832 |
| | InceptionTime | 0.966 | 0.905 | 0.921 | 0.829 | 0.897 | 0.954 | 0.891 |
| 2 | Iteration 3 | 0.913 | 0.888 | 0.879 | 0.829 | 0.894 | 0.927 | 0.878 |
| | InceptionTime | 0.977 | 0.916 | 0.923 | 0.857 | 0.912 | 0.954 | 0.906 |
| 3 | Iteration 3 | 0.902 | 0.849 | 0.877 | 0.714 | 0.836 | 0.936 | 0.825 |
| | InceptionTime | 0.965 | 0.888 | 0.946 | 0.757 | 0.862 | 0.972 | 0.865 |

### Per mouse (pooled over its 3 test days)

| Mouse (PV / SST per day) | Model | AUROC | Accuracy | Precision PV | Recall PV | Precision SST | Recall SST | Balanced accuracy |
|---|---|---|---|---|---|---|---|---|
| 5882 (13 / 16) | Iteration 3 | 0.680 | 0.701 | 0.686 | 0.615 | 0.712 | 0.771 | 0.693 |
| | InceptionTime | 0.803 | 0.793 | 0.862 | 0.641 | 0.759 | 0.917 | 0.779 |
| 5950 (18 / 25) | Iteration 3 | 0.993 | 0.946 | 0.961 | 0.907 | 0.936 | 0.973 | 0.940 |
| | InceptionTime | 0.998 | 0.953 | 0.980 | 0.907 | 0.937 | 0.987 | 0.947 |
| 5952 (6 / 19) | Iteration 3 | 0.852 | 0.827 | 0.727 | 0.444 | 0.844 | 0.947 | 0.696 |
| | InceptionTime | 0.943 | 0.880 | 0.846 | 0.611 | 0.887 | 0.965 | 0.788 |
| 5954 (13 / 7) | Iteration 3 | 0.989 | 0.883 | 1.000 | 0.821 | 0.750 | 1.000 | 0.910 |
| | InceptionTime | 0.983 | 0.900 | 0.946 | 0.897 | 0.826 | 0.905 | 0.901 |
| 6878 (20 / 42) | Iteration 3 | 0.956 | 0.892 | 0.885 | 0.767 | 0.896 | 0.952 | 0.860 |
| | InceptionTime | 0.980 | 0.930 | 0.927 | 0.850 | 0.931 | 0.968 | 0.909 |

**Sources**
- Iteration 3: `results/openSetClassifier/cells_only_reduced6/leave_one_day_out/metrics.csv`.
- InceptionTime: `exp3_CNN/results/inception_lodo/metrics.csv`.
- Both files also have the mean over days, and every mouse × day.

---

## 3. What both validations show

- **InceptionTime is better on every pooled metric in both validations.**
  - The largest gains are AUROC (+0.07 in LOMO, +0.06 in LODO) and PV precision (+0.08 / +0.05).
- **PV is the weaker class for both models:** PV recall is 0.76–0.81, SST recall 0.90–0.96.
  - Both models lean towards calling SST, the majority class (109 of 179).
  - 5952 shows it most: only 6 PV cells, PV recall 0.44–0.67.
- **5882 is the hardest mouse in both validations.**
  - InceptionTime helps there more across days (LODO AUROC 0.80 against 0.68) than across mice (LOMO 0.72 against
    0.67).
- **5954 is the one mouse where iteration 3 is level or slightly ahead** (AUROC 0.989 against 0.978–0.983).
- **Day-to-day variation is small for both:** LODO AUROC 0.902–0.913 for iteration 3 and 0.965–0.977 for
  InceptionTime.
- **Seeds barely matter:** InceptionTime's 3 seeds differ by at most 0.003 in AUROC, and the ensemble equals the best seed.

---

## 4. How much of each recording InceptionTime scores

**Training (all frames used)**
- Each step draws 128 random windows: a random cell, a random run of that cell, a random start within the run.
- Over 1500 steps that is about 192,000 windows, so every part of every run is sampled.

**Scoring (some frames dropped)**
- Each of the cell's 90 runs is cut into non-overlapping windows starting at the beginning of the run.
- Each window is scored on its own, and the cell score is the mean window logit.
- Windows never cross a run boundary. The last `run length mod window length` frames of each run (0 to window − 1)
  are not scored.

### 256-frame windows (16.5 s, the standard model)

| Mouse | Labeled cells | Runs per cell | Median run length | Run length range | Windows per run (median) | Windows per cell (median) | Recording per cell | Frames dropped per run (mean) | Frames scored |
|---|---|---|---|---|---|---|---|---|---|
| 5882 | 29 | 90 | 1,402 frames (90 s) | 555 – 2,357 | 5 | 442 | 134 min | 128 | **91%** |
| 5950 | 43 | 90 | 553 frames (36 s) | 366 – 1,677 | 2 | 167 | 59 min | 137 | **78%** |
| 5952 | 25 | 90 | 642 frames (41 s) | 522 – 1,848 | 2 | 212 | 69 min | 109 | **85%** |
| 5954 | 20 | 90 | 598 frames (38 s) | 366 – 2,262 | 2 | 204 | 68 min | 121 | **83%** |
| 6878 | 62 | 90 | 440 frames (28 s) | 286 – 1,104 | 1 | 137 | 49 min | 113 | **77%** |
| **All** | **179** | | | **286 – 2,357** | | | | | **83%** |

**Why the share differs by mouse**
- Every run loses about 110–140 frames on average, whatever its length.
- So the lost *share* depends on run length: mice with short runs lose the most (6878 and 5950, 22%), and 5882 with
  its long runs loses the least (9%).
- Example: a 439-frame run of 6878 fits one window and drops 183 frames (42%).
- No run is skipped, because the shortest run (286 frames) is longer than a window.

### Shorter windows (window-length sweep, exp3 FINDINGS section 6)

| Mouse | Frames scored, 256-frame windows | 128 frames (8.3 s) | 64 frames (4.1 s) | Windows per run, 128 / 64 (median) | Windows per cell, 128 / 64 (median) |
|---|---|---|---|---|---|
| 5882 | 91% | 96% | 98% | 10 / 21 | 931 / 1,902 |
| 5950 | 78% | 90% | 95% | 4 / 8 | 387 / 821 |
| 5952 | 85% | 91% | 96% | 5 / 10 | 458 / 959 |
| 5954 | 83% | 92% | 96% | 4 / 9 | 456 / 947 |
| 6878 | 77% | 87% | 93% | 3 / 6 | 309 / 659 |
| **All** | **83%** | **92%** | **96%** | | |

### Does scoring every frame matter?

No. These are seed-0 fold models under LOMO, from exp3 FINDINGS section 6:

| Scoring of the 256-frame model | Frames scored | Mean AUROC | Pooled AUROC | Balanced accuracy |
|---|---|---|---|---|
| Non-overlapping windows (standard) | 83% | 0.926 | 0.942 | 0.880 |
| Windows + one window aligned to the end of each run | 100% | 0.924 | 0.944 | 0.877 |
| Whole run in one pass, mean over runs | 100% | 0.928 | 0.946 | 0.884 |

**Sources**
- Coverage: computed from `results/signal_windows/labeled_cells.npz` (run lengths) and `cells.csv`.
- Recording per cell: the baseline frames at 15.49 Hz (5954: 15.62 Hz, 1% faster).
- Scoring rules: `exp3_CNN/results/inception_occlusion/scoring_metrics.csv`.
