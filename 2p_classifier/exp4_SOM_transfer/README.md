# Experiment 4: adding SOM-Cre mice to InceptionTime's training data

**Question:** InceptionTime trained on the 5 training mice calls most cells of the SOM-Cre mice PV
([reviews/som_cre_external_test.md](../reviews/som_cre_external_test.md)). Does it generalize to a new SOM-Cre mouse
when other SOM-Cre mice are part of training?

**SOM-Cre mice: 2306, 2307, 2308, 2310.** 2311 is excluded (7.74 Hz, 2 planes; uncurated per-plane cell lists);
`utils/som_cre_windows.load_som` drops it. Earlier 5-mouse runs are in `results/with_2311/`.

## Design

**Exp4 folds:** leave one SOM-Cre mouse out, so 4 runs; each trains on the other 3.

**Exp4a (`--exp4a`):** the reverse: 4 runs, each trains on **one** SOM-Cre mouse and scores all 4 (the other 3 are
held out).

**Training data per fold**
- The 179 labeled cells of the 5 training mice: 70 PV, 109 SST.
- The curated cells of the SOM-Cre training mice (3 in exp4, 1 in exp4a), all labeled SST.

**Test data per run:** every curated cell of the held-out SOM-Cre mice (15–44 cells per mouse, all SST).

**Model:** the exp3 InceptionTime, unchanged.
- Inputs: 4 channels, 256-frame windows, kernels 39/19/9.
- Training: 1500 steps, batch 128, seed 0, the same augmentation.
- Batches: 50 / 50 by type, and balanced by mouse within each type. PV windows come from the 5 training mice; SST
  windows come from the 5 training mice + the SOM-Cre training mice.

**SOM-Cre data:** as in the external test.
- Familiar-environment baseline runs only.
- Spikes re-deconvolved with `tau` = 0.7 s.
- Each mouse scaled by its own channel scale (within-mouse scaling).

**Scoring:** mean logit over non-overlapping windows, and over whole runs; logit > 0 = SST.

**Metric:** the share of the held-out mouse's cells called SST. All its cells are SST, so this is the SST recall.

**Baseline:** the same model trained on the 5 training mice only.
- Within-mouse scaling: 3 / 11 / 13 / 30% SST for 2306 / 2307 / 2308 / 2310.

## Control: does the model learn the recording instead of the cell type?

**The risk**
- The SOM-Cre mice contain only SST cells, and they were recorded in 2021 with a different setup (section 3 of the
  review).
- A network can learn "looks like a SOM-Cre recording → SST".
- That would make every held-out SOM-Cre cell SST without learning anything about SST cells.
- The main run can't detect this, because its test set is all SST.

**The check (`--control`)**
- Each run also holds out one training mouse: 2306–5882, 2307–5950, 2308–5952, 2310–5954 (6878 is never held out).
- `--control` (exp4) and `--exp4a --control` both use these pairs.
- The held-out training mouse, which has PV and SST, shows whether PV cells of a new mouse are still called PV.
- Its AUROC and its PV and SST precision and recall are compared with the exp3 leave-one-mouse-out result (seed 0, no SOM-Cre data).

## Exp4a: one SOM-Cre mouse in training (`--exp4a`)

- 4 runs; each trains on the 5 training mice + one SOM-Cre mouse (all SST).
- Scores all 4 SOM-Cre mice: the 3 not in training are the test; the included one is reported as in-sample.
- Asks whether a single SOM-Cre mouse is enough. `--exp4a --control` also holds out the paired training mouse, for its
  PV / SST precision and recall.

## Files

| File | What it is |
|---|---|
| `run_exp4.py` | The experiment (gpu_env). `CombinedData` joins the two signal caches and balances batches over any set of mice; the shared code in `utils/` is unchanged. |
| `results/{main,control,exp4a,exp4a_control}/` | `predictions.csv`, `metrics.csv`, `timing.csv`, models |
| `results/with_2311/` | Archived 5-mouse runs and logs |
| `results_*.log` | Run logs |
| `FINDINGS.md` | Results |

```bash
conda activate gpu_env
python exp4_SOM_transfer/run_exp4.py              # main (~18 min on the GTX 1050 Ti)
python exp4_SOM_transfer/run_exp4.py --control    # control (~18 min)
python exp4_SOM_transfer/run_exp4.py --exp4a      # one SOM-Cre mouse in training (~18 min)
python exp4_SOM_transfer/run_exp4.py --exp4a --control  # its control (~18 min)
```
