# Experiment 4: findings (InceptionTime with SOM-Cre mice added to training)

The design is in [README.md](README.md). All runs use seed 0 and 256-frame windows, with the SOM-Cre data scaled within
each mouse at `tau` = 0.7 s.

**SOM-Cre mice used: 2306, 2307, 2308 and 2310 (121 cells).** 2311 is excluded from all validations: it is the only
SOM-Cre mouse recorded at 7.74 Hz (2 planes), and its per-plane cell lists were never curated (the curated list is in
`suite2p/combined/`). The earlier 5-mouse runs are kept in `results/with_2311/`; section 6 summarizes them.

## 1. Exp4: 3 SOM-Cre mice in training, the 4th held out

Share of the held-out mouse's cells called SST (all its cells are SST):

| Held-out SOM-Cre mouse (cells) | Without SOM-Cre in training (exp3 all-mice model) | **Exp4: window / whole-run scoring** | Exp4 median logit |
|---|---|---|---|
| 2306 (35) | 3% | **100% / 100%** | 4.6 |
| 2307 (27) | 11% | **100% / 100%** | 7.5 |
| 2308 (15) | 13% | **100% / 100%** | 4.3 |
| 2310 (44) | 30% | **100% / 100%** | 4.1 |
| **All 121** | 16% | **100% / 100%** | 4.7 (minimum 2.3) |

## 2. Exp4a: only one SOM-Cre mouse in training

**Setup:** 4 runs. Each trains on the 5 training mice + **one** SOM-Cre mouse (all its cells labeled SST), then scores
all 4 SOM-Cre mice (`run_exp4.py --exp4a`).

Share called SST (window scoring), with the median logit in brackets. *Italic* = the mouse was in training. Whole-run
scoring gives the same shares.

| SOM-Cre mouse in training ↓ / scored → | 2306 (35) | 2307 (27) | 2308 (15) | 2310 (44) | 3 held-out mice pooled |
|---|---|---|---|---|---|
| None (exp3 all-mice model) | 3% | 11% | 13% | 30% | — |
| 2306 | *100%* (5.3) | 100% (6.2) | 100% (3.7) | 100% (3.3) | **100%** |
| 2307 | 100% (3.3) | *100%* (5.6) | 100% (2.8) | 100% (2.9) | **100%** |
| 2308 | 100% (3.5) | 100% (5.2) | *100%* (4.3) | 100% (3.2) | **100%** |
| 2310 | 100% (2.2) | 100% (4.0) | 100% (2.4) | *100%* (3.9) | **100%** |

**One SOM-Cre mouse in training is enough** to make every cell of the other three SST, up from 3–30%, with median
logits of 2–6.

## 3. Controls: are PV cells of a new training mouse still called PV?

**Setup:** each run also holds out one training mouse. Pairs: 2306–5882, 2307–5950, 2308–5952, 2310–5954 (6878 is
never held out now that 2311 is excluded).
- **Exp4 control:** 4 training mice + 3 SOM-Cre mice in training.
- **Exp4a control:** 4 training mice + 1 SOM-Cre mouse in training.

**Comparison:** the same 4 mice under the exp3 leave-one-mouse-out (LOMO) run, seed 0, no SOM-Cre data. Window
scoring.

| Held-out training mouse (PV / SST cells) | AUROC: LOMO / exp4a / exp4 | PV precision: LOMO / exp4a / exp4 | PV recall: LOMO / exp4a / exp4 | SST precision: LOMO / exp4a / exp4 | SST recall: LOMO / exp4a / exp4 |
|---|---|---|---|---|---|
| 5882 (13 / 16) | 0.707 / 0.688 / 0.688 | 0.67 / 0.80 / 0.89 | 0.62 / 0.62 / 0.62 | 0.71 / 0.74 / 0.75 | 0.75 / 0.88 / 0.94 |
| 5950 (18 / 25) | 1.000 / 1.000 / 1.000 | 1.00 / 0.95 / 0.90 | 0.94 / 1.00 / 1.00 | 0.96 / 1.00 / 1.00 | 1.00 / 0.96 / 0.92 |
| 5952 (6 / 19) | 0.956 / 0.956 / 0.965 | 1.00 / 0.80 / 0.63 | 0.67 / 0.67 / 0.83 | 0.91 / 0.90 / 0.94 | 1.00 / 0.95 / 0.84 |
| 5954 (13 / 7) | 0.978 / 0.967 / 0.978 | 0.92 / 0.92 / 0.87 | 0.92 / 0.92 / 1.00 | 0.86 / 0.86 / 1.00 | 0.86 / 0.86 / 0.71 |
| **Pooled (50 / 67)** | **0.929 / 0.920 / 0.911** | **0.89 / 0.89 / 0.85** | **0.82 / 0.84 / 0.88** | **0.87 / 0.89 / 0.91** | **0.93 / 0.93 / 0.88** |

The held-out SOM-Cre mice in the control runs: 100% called SST in every run of both controls.

**What the controls show**
- **The PV / SST ranking on new training mice barely changes.** AUROC is within 0.02 of LOMO for every mouse; pooled
  0.929 → 0.920 (exp4a) → 0.911 (exp4).
- **With one SOM-Cre mouse (exp4a), PV and SST precision and recall are essentially unchanged** (pooled PV 0.89 /
  0.84, SST 0.89 / 0.93).
- **With three SOM-Cre mice (exp4), the threshold moves:** PV recall rises (0.82 → 0.88) and PV precision falls
  (0.89 → 0.85), while SST recall falls (0.93 → 0.88). Most visible in 5952 (6 PV cells: PV precision 1.00 → 0.63)
  and 5954 (SST recall 0.86 → 0.71).
- **5882 stays the weakest mouse** (AUROC about 0.7) in all three runs.

## 4. Caveat: the SOM-Cre result is probably a recording shortcut

**The controls can't rule this out.** They test PV cells of the *training* setup. No PV cells from the *SOM-Cre setup*
(2021, different indicator / ΔF/F scale, hand-drawn ROIs, its own non-cell population) are in training or testing, so
"looks like a SOM-Cre recording" can stand in for "SST" and the controls still pass.

**Signs that it does**
- **SOM-Cre cells score far more confidently than real SST cells of new training mice.**

  | Run | SOM-Cre cells, median logit | Held-out training SST cells: median / maximum | SOM-Cre cells above that maximum |
  |---|---|---|---|
  | Exp4 control | 5.4 | 0.9 / 3.5 | 94% |
  | Exp4a control | 4.1 | 1.1 / 3.8 | 58% |

- **One mouse flips all the others.** In exp4a, a single hand-drawn SOM-Cre mouse takes each of the other three from
  mostly PV (3–30% SST) to 100% SST. A short 40-step smoke run, far too little training to learn cell types, already
  called 73–100% of them SST.
- **The archived 5-mouse exp4a (section 6):** 2311 in training, from the same 2021 setup but with suite2p-detected
  ROIs, transferred almost nothing to the hand-drawn mice (0–32% SST). If the network were learning "SST in the 2021
  setup", 2311 should have helped. What transfers is a property shared by the hand-drawn recordings (ROI shape, how
  `pop` is built from suite2p's own ROIs, their scale).

**What would settle it:** the PV-Cre recordings from the same 2021 setup (`/media/pravuri/HDD Classifier DG1/PV/`:
PV-291, 293, 294, 295, 298, August 2021, with suite2p outputs).
1. **Score their cells with the exp4 / exp4a models.** If they come out SST, the network has learned the setup, not the
   type. No training is needed; about 30 min, mostly building their signal windows.
2. **If it is a shortcut, train with both 2021 lines,** SOM-Cre as SST and PV-Cre as PV, so the setup no longer
   predicts the type.

PV-954, 955 and 956 are from 2025 (the training mice's setup), so they would test something else.

## 5. Bottom line

- **Adding 1–3 SOM-Cre mice to training doesn't hurt PV / SST ranking on new training mice** (pooled AUROC
  0.92 / 0.91 against 0.93).
- **One SOM-Cre mouse leaves PV precision and recall unchanged; three move the threshold** towards PV (PV recall 0.88,
  precision 0.85).
- **Every held-out SOM-Cre cell is called SST** in every run, but the confidence pattern and the one-mouse flip point
  to a recording shortcut. Treat the 100% as an upper bound until 2021 PV-Cre cells have been scored.

## 6. Archived 5-mouse runs (with 2311)

Run before 2311 was excluded; files in `results/with_2311/`.
- **Exp4:** held-out SOM-Cre mouse 100 / 100 / 100 / 100 / 96.5% SST (2306 / 2307 / 2308 / 2310 / 2311). Control
  (5 pairs, including 2311–6878): pooled AUROC 0.942 as under LOMO; PV recall 0.81 → 0.89, PV precision 0.92 → 0.83.
- **Exp4a:**

  | SOM-Cre mouse in training ↓ / scored → | 2306 | 2307 | 2308 | 2310 | 2311 |
  |---|---|---|---|---|---|
  | 2306, 2307, 2308 or 2310 | 100% | 100% | 100% | 100% | 100% |
  | 2311 | 0% | 7% | 0% | 32% | *100%* |

  The 2311 cells in these runs are the uncurated per-plane suite2p cells (57; only 12 of them are in the curated
  `combined` list of 81).

## 7. Files and compute

| | |
|---|---|
| `results/main/` | Exp4: `predictions.csv` (held-out SOM-Cre cells, window and whole-run logits), `metrics.csv`, `timing.csv`, `models/fold_<SOM mouse>.pt` |
| `results/control/` | Exp4 control: the same, plus the held-out training mouse of each run |
| `results/exp4a/` | Exp4a: `predictions.csv` (all 4 SOM-Cre mice per run, with `in_training`), `metrics.csv` (4 × 4), `timing.csv`, `models/train_<SOM mouse>.pt` |
| `results/exp4a_control/` | Exp4a control: the same, plus the held-out training mouse (AUROC, precision and recall in `metrics.csv`) |
| `results/with_2311/` | The archived 5-mouse runs and their logs |
| Logs | `results_main.log`, `results_control.log`, `results_exp4a.log`, `results_exp4a_control.log` |
| Compute | about 4.6 min per run on the GTX 1050 Ti; about 18 min per experiment |
