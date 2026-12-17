# Exp7 NuCLR: reproduce the calcium result, then test it on PV / SST

Plan only. Nothing here has been run yet.

`nuclr/` is a clone of https://github.com/nerdslab/nuclr at commit `e46b341` (main, 2026). It is git-ignored in this
repository (a nested repo); to restore it (and optionally build its venv), run `bash exp7_NuCLR/setup_nuclr.sh
[venv_dir]` from `2p_classifier/`, which checks out `e46b3410ee019fd12a343868181c98fc8c32a578`.
Upstream code stays unmodified; our code (converter, wrapper model, configs, plots) goes next to it in `exp7_NuCLR/`.

## What the paper actually reports for calcium

NuCLR (Arora et al., NeurIPS 2025) has one calcium dataset: Bugeon et al. 2022, 17 recordings from 4 mice, V1,
labels from spatial transcriptomics (E / I, and 5 inhibitory subclasses Lamp5, Pvalb, Vip, Sncg, Sst). The 0.72
macro-F1 for Pvalb / Sst / Vip is the Allen Neuropixels (electrophysiology) dataset, not calcium.

Macro-F1, mean ± SD over 5 seeds (Table 1):

| Bugeon | Setting | NuCLR | NeuPRINT | LOLCAT |
|---|---|---|---|---|
| E vs I (2 classes) | Transductive (pretrained on all, labels from same recordings) | 0.811 ± 0.004 | 0.666 | 0.721 |
| | Transductive zero-shot (pretrained on all, leave one mouse out for the probe) | 0.683 ± 0.029 | 0.636 | – |
| | Inductive zero-shot (SB028 never seen) | 0.674 ± 0.056 | – | **0.746** |
| Subclass (5 classes) | Transductive | 0.610 ± 0.025 | 0.495 | 0.290 |
| | Transductive zero-shot | 0.401 ± 0.027 | 0.353 | – |
| | Inductive zero-shot | 0.394 ± 0.056 | – | 0.242 |

Two things to carry into our setting: on a new mouse the 5-way subclass score is about 0.40 (chance 0.20), and a
supervised model (LOLCAT) beats NuCLR on unseen-mouse E vs I. The paper also notes (Appendix C, Fig. 7) that on small
datasets such as Bugeon the embeddings cluster mainly by subject and session, with cell type only inside those clusters.
Our dataset is smaller still (5 mice), so we should expect the same.

## The calcium model, as implemented (`nuclr/src/models/nuclr_v2ga_ca2.py`)

- Input: `df_over_f_norm` = ΔF/F divided by the 99th percentile of the whole recording (one constant per recording,
  so relative amplitudes between cells are kept).
- Window 30 s; sampling rate hard-coded to Bugeon's 4.28 Hz (1 / 0.2334 s) → 128 samples → 32 patches of 4 samples
  (0.93 s). Each patch → `Linear(4, 256)`. No unit embedding table, so it works on unseen neurons.
- 2 temporal attention layers, then 2 × (attention across all neurons of the recording at the same patch, attention over
  time); RoPE on patch index; output = mean over the 32 patches → one 256-d vector per neuron per window.
- Training: two 30 s windows of the same recording at most 240 s apart; positives = the same neuron in both windows,
  negatives = the other neurons in the pair (decoupled InfoNCE, τ 0.2, MLP projector); unit dropout down to 50%.
  AdamW, lr 1.25e-4, batch 16, bf16, ~50k steps (3 h on 4 × H100 in the paper).
- Per-neuron embedding = mean over all windows; a logistic-regression probe on the frozen embeddings gives cell type.
- Needs a CUDA GPU (FlashAttention-2 through PyTorch `varlen_attn`). It cannot run on the local machine (CUDA broken).

## Part 1. UMAP from a calcium checkpoint (Bugeon)

**There is no published checkpoint.** The GitHub release v0.1.0 has no files, and neither the README nor the
project page links weights. So "the checkpoint" has to be trained by us (or requested from the authors).

| Step | What | Where | Output |
|---|---|---|---|
| 1.1 | Environment: a separate `uv` venv from `nuclr/requirements.txt` (Python 3.10, torch 2.10, torch_brain 0.2.1, numpy 1.23.5). Not `gpu_env` / `pvsst`, whose torch and numpy versions these pins would change. | NEMO | `$WS/envs/nuclr` |
| 1.2 | Download Bugeon (figshare 19448531, 0.95 GB), `neuron_metadata.zip` (20 MB), `splits.zip` (9 MB). Preprocess with `preprocess/bugeon/prepare_data.py` (17 h5 files). | NEMO | `$WS/nuclr/data/processed/bugeon_transcriptomic_2022/` |
| 1.3 | Smoke test: `train.py --config-name train_ca data=bugeon_transductive debug=train` for a few hundred steps; measure s/step, and set `num_epochs` so the total is ~50k steps; project wall time before submitting (the exp6 budget lesson). | NEMO, 1 GPU, short job | timing |
| 1.4 | Train the checkpoint used for everything else: transductive pretraining (all 17 recordings), seed 42, `wandb.mode=offline`, 1 GPU (4 GPUs if available, DDP is built in). Optional second run: inductive (SB028 held out). | NEMO sbatch | `ckpt/<run_id>/epoch_*.pt` |
| 1.5 | Embeddings: `utils/forward_all_epochs.sh <run_id> bugeon_transductive` | NEMO | `embs/<run_id>/embs_epoch_*.pt` |
| 1.6 | Reproduction check: `eval_scripts/multi_split_eval.py` with `ei_transductive_zs.pkl` and `subclass_transductive_zs.pkl`, `--class-balance=resample`. Pass if within ~2 SD of Table 1 (E vs I ≥ ~0.62, subclass ≥ ~0.35). | NEMO (CPU) | `results/bugeon_repro.csv` |
| 1.7 | UMAP (`plots/exp7_nuclr_umap.py`, per the plots rule): embeddings of the best epoch, `umap-learn` (n_neighbors 15, min_dist 0.1, cosine), panels coloured by E / I, subclass, subject, recording (paper Fig. 7); plus **predicted outputs**: out-of-fold subclass predictions of the leave-one-mouse-out probe, coloured by predicted class with wrong predictions marked, and the confusion matrix. | local or NEMO | `plots/data/exp7_nuclr_bugeon_umap.csv`, `plots/figures/exp7_nuclr_bugeon_umap.png` |

In parallel (optional, the user's decision since it is outward-facing): ask the authors for their Bugeon checkpoint.
If it arrives, step 1.4 becomes a comparison instead of the only source.

## Part 2. Approaches to replicate it on our PV / SST data

Our data per mouse: one FOV, 213–607 suite2p ROIs, 3 baseline days of 30 runs at 15.49 Hz, of which 25–62 ROIs are
labeled (179 cells: 70 PV, 109 SST, both types in every mouse). That makes 15 recordings (mouse × day). Unlike the
Allen data, every FOV has both labels, so all three of the paper's settings are possible.

### 2.0 Converter (shared by everything below)

`exp7_NuCLR/convert_bartos.py`: one torch_brain `Data` h5 per mouse × day, brainset `bartos_pvsst`:

- `calcium_traces`: the same Fc-based ΔF/F as exp5 (`build_sessions.py`), then the recording-wide 99th-percentile
  scale that NuCLR uses; runs placed on the timeline with gaps (as `prepare_data.py` does with 3600 s offsets), so
  that no 30 s window straddles two runs.
- `units`: id `<mouse>_d<day>_u<roi>` (unique, as the code requires), plus `roi`, `cell_type` (PV / SST / unlabeled),
  `mouse`, `day`; a metadata csv for the probe in the same format as `neuron_metadata/`.
- Population = all ROIs in `F.npy`, or a curated subset (open question, see below).
- Two sampling variants: (a) binned to Bugeon's 4.28 Hz (mean of ~3.6 frames), so the Bugeon checkpoint applies
  unchanged; (b) native 15.49 Hz, which needs a small subclass of the model with the sampling rate as a parameter
  (patch 16 frames = 1.03 s, same token length as exp6; or patch 4 for finer timing).
- Nothing on the data disk is written; outputs go to `exp7_NuCLR/data/` (git-ignored) and to NEMO.

### 2.1 Zero-shot transfer of the Bugeon checkpoint (cheapest, first)

Forward pass of the Part 1 checkpoint over our 15 recordings (variant a). No training. Then:

- UMAP coloured by PV / SST, mouse, day, and lines joining the 3 days of each cell;
- leave-one-mouse-out logistic probe on the per-cell embedding (mean over windows and days): AUROC per cell (our
  metric, comparable to exp5 0.90–0.92 and exp6 0.91) and macro-F1 (the paper's metric);
- how well the embedding predicts the mouse (a small value is good), and how often a day's nearest day is the
  same cell (exp5 9–16%).

Expected: weak, because of a different indicator / rate / preparation, and Bugeon contains few Pvalb / Sst cells.
It answers whether the pretrained "neuron identity" space carries PV vs SST at all.

### 2.2 Pretrain NuCLR on our own data (the main replication)

Self-supervised on our 15 recordings, all ROIs, no labels (transductive). Then the same probe and plots as 2.1.

- **Transductive zero-shot** (paper setting 2): one pretraining run, leave-one-mouse-out probe. Cheapest real test.
- **Inductive zero-shot** (setting 3): pretrain without the held-out mouse, 5 runs. Only if 2.2 transductive is
  promising.
- More unlabeled data, the paper's main lever (scaling with the number of animals): add the SOM-Cre mice
  2306 / 2307 / 2308 / 2310 (never 2311) and the other recordings already on NEMO (`$WS/SOM`, `$WS/PV`), also
  non-baseline days. The SOM-Cre labels then double as the external test, as in exp4.
- Hyperparameters: start from the paper's calcium settings (30 s window, 240 s max distance, dim 256, 2 + 2 layers);
  the only change is the rate / patch from 2.0.

### 2.3 Variants that use what Bugeon lacks (after 2.2)

| Variant | Change | Why |
|---|---|---|
| Cross-day positives | positive pair = the same tracked cell on two different days (needs a custom `TwoViewDataset`) | cell identity that survives across days is exactly what cell type should be; exp5/6 embeddings only matched the same cell 9–16% of the time |
| Input channel | deconvolved `spks` instead of ΔF/F | exp5 used both; the paper's spike-token variant was slightly worse than binned |
| Init from Bugeon | fine-tune the Part 1 checkpoint instead of from scratch | small dataset |
| Context | 60 s window | our cells are sparse at rest |
| Supervised head | train the probe end to end (LOMO) | LOLCAT beat NuCLR on unseen-mouse E vs I, so a supervised reference matters |

### Evaluation, identical for every run

Pooled leave-one-mouse-out AUROC per session and per cell (as exp5/6), macro-F1, per-mouse AUROC, mouse decodability,
same-cell nearest-day rate, UMAP panels; SOM-Cre transfer on 2306 / 2307 / 2308 / 2310 only. Each reported figure and
table gets a script, data and a README row in `plots/`, and a section on the results page.

## Compute

All training on NEMO (`--partition=l40s,rtx,h200`). Before each sbatch, a 200-step benchmark on the same partition sets
the budget; no wall-time promise until then. Our recordings are small (15 recordings × 213–607 neurons), so
pretraining is bounded by step count, not data. The paper's 50k steps took 3 h on 4 × H100, i.e. roughly 8–15 h on one
L40S / H200, to be confirmed by the benchmark.

## Open decisions

1. Checkpoint: train it ourselves on NEMO (assumed above), and / or email the authors for theirs.
2. Separate venv `$WS/envs/nuclr` for the pinned requirements (assumed above; `setup_nuclr.sh` builds it).
3. Population: all ROIs in `F.npy`, or only curated cells (`iscell.npy` flags only 0–59 ROIs per mouse, so where the
   curation is stored needs to be confirmed).
