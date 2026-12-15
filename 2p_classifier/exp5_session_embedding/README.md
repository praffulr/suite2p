# Experiment 5: whole-session models (phase 1 only)

**Question:** Is PV / SST better read from one forward pass over a cell's entire recording day than from 16.5-s
windows whose scores are averaged afterwards?

## Scope (decided 2026-11-26)

- **Phase 1 only.** The later phases of the plan (self-supervised embedding, category discovery) are not started.
- **Data:** the 5 original training mice in `data/`, **the 179 labeled cells only** (70 PV, 109 SST). No unlabeled
  cells, no SOM-Cre or PV-Cre recordings.
- **No population channel.** No statistic from other cells enters a cell's input.
- **`neu` kept, with an ablation** (the same models without `neu`).
- **Phase 0 locally, phase 1 on NEMO 2** (one NVIDIA L40S per job).

## Phase 0: one input per cell and day (`build_sessions.py`)

- **Session** = the 30 baseline runs of one day, joined in recording order. They are one contiguous block of suite2p's
  trace (checked). 3 sessions per cell, **537 sessions**, 12,150–47,153 frames each (13–51 min at 15.49 Hz).
  The 11,657,886 frames in total are exactly the frames of the earlier window cache.
- **Channels**, from the cell's own trace only:

  | Channel | Definition |
  |---|---|
  | `spks` | log1p(deconvolved spks / σ), σ = robust noise of Fc over the whole session (Fc = F − 0.7 · Fneu) |
  | `dff` | (Fc − 10th percentile) / σ; the percentile per run, because separate acquisitions drift |
  | `neu` | (Fneu − 10th percentile) / robust noise of Fneu over the session; percentile per run |
  | run-start marker | 1 at the first frame of each run, 0 elsewhere (added by the loader) |

- **Scale:** each channel is divided by one global, label-free constant (the median per-session SD over all sessions)
  and clipped at ±20. The earlier per-mouse scale used all of a mouse's cells, so it is not used here
  (`--scaling mouse` restores it).
- **Output:** `results/session_inputs/` (`sessions.npz`, `sessions.csv`, `scales.csv`; 134 MB).

## Phase 1: models (`session_models.py`, `run_phase1.py`)

**SessionEncoder** (one forward pass per session):
1. **Stem at the full frame rate:** 3 InceptionTime modules (kernels 39/19/9 + max-pool branch, 32 filters each,
   residual shortcut). GroupNorm instead of BatchNorm, so each session is normalized on its own and sessions of any
   length run without padding.
2. **Learned downsampling ×16** (two strided convolutions) to about 1 token per second.
3. **Context over the whole day:** 2 transformer layers (`attn`) or 10 dilated convolutions with a 34-min receptive
   field (`tcn`).
4. **Attention pooling** to a d-dimensional embedding, then one logit.

**Why downsample?** Only the attention layer needs it. Its cost grows with the square of the length: 47k frames are
2.2 billion pairs per layer and head, against 9 million at 3k tokens. The downsampling is learned and comes after the
full-rate stem. Calcium events last about 1 s, so 1 token per second keeps the structure over minutes that the
context layer is for. The `tcn` variant would not need it; it uses the same tokens so the two are compared fairly.

**Why d = 64?** The embedding size is a capacity choice, not a known optimum. With about 430 training sessions per
fold, smaller is safer. 32, 64 and 128 are all run and all reported. None is selected by its leave-one-mouse-out
score, since that would bias the score upwards.

| Variant | Encoder | Channels | Purpose |
|---|---|---|---|
| `session_attn_d64` | transformer + attention pooling, d 64 | spks, dff, neu | main model |
| `session_attn_d64_noneu` | the same | spks, dff | `neu` ablation |
| `session_attn_d32`, `session_attn_d128` | the same, d 32 / 128 | spks, dff, neu | embedding size |
| `session_tcn_d64` | dilated convolutions + attention pooling | spks, dff, neu | other long-range layer |
| `session_meanpool_d64` | no context layer, mean pooling | spks, dff, neu | control: averaging inside the model |
| `window_avg` | exp3 InceptionTime on random 256-frame windows; session score = mean over its windows | spks, dff, neu | **control: chunk and average, on the same inputs** |
| `window_avg_noneu` | the same | spks, dff | `neu` ablation of the control |

**Training** (fixed in advance; the last step is evaluated):
- Session models: 600 steps of 16 sessions, balanced by type and mouse, any of the cell's 3 days; amplitude jitter,
  noise, 5% time masking; AdamW with a one-cycle learning rate of 1e-3.
- Window control: as in exp3 (1500 steps of 128 windows).
- Seeds 0, 1, 2; leave one mouse out (5 folds).

**Evaluation:** every held-out session gets its own logit (> 0 = SST).
- **Per session** (each day on its own) is the main metric.
- **Per cell** (mean of its 3 day logits) is secondary, for comparison with the earlier all-days averages.

## Running

```bash
# phase 0 (local, seconds)
python exp5_session_embedding/build_sessions.py
# smoke test (local, about 2 min on the GTX 1050 Ti)
python exp5_session_embedding/run_phase1.py --smoke
# phase 1 on NEMO 2 (code and inputs in /work/classic/fr_mr926-mr926_workdir/pvsst/2p_classifier)
jid=$(sbatch --parsable exp5_session_embedding/phase1.sbatch)
sbatch --dependency=afterok:$jid exp5_session_embedding/phase1_summarize.sbatch
```

The NEMO environment is `/work/classic/fr_mr926-mr926_workdir/envs/pvsst`: Python 3.11, PyTorch 2.7.1 (the local
`gpu_env` version) but the **CUDA 12.8** build. The CUDA 11.8 build has no kernels for the RTX PRO 6000 Blackwell
cards of the `rtx` partition ("no kernel image is available"); cu128 covers L40S, H200 and Blackwell (driver 620.70).
numpy 2.3.5, pandas 3.0.6, scipy 1.17.1 and scikit-learn 1.9.1 as locally. Logs are in `/work/classic/fr_mr926-mr926_workdir/pvsst/logs/`.

**Memory:** peak 1.2–1.4 GiB at 4 sessions per batch (smoke test), so about 5 GiB at 16.

## Results (NEMO job 8946545, 2026-11-26; seeds 0, 1, 2; mean ± SD over seeds)

**Per session** (each day scored on its own; 537 sessions per seed):

| Variant | AUROC pooled | AUROC mean over mice | without 5882 | PV precision / recall | SST precision / recall | Final training loss |
|---|---|---|---|---|---|---|
| `window_avg` (control) | 0.888 ± 0.003 | 0.876 | 0.918 | 0.85 / 0.78 | 0.86 / 0.91 | 0.46 |
| `window_avg_noneu` (control) | 0.894 ± 0.001 | 0.885 | 0.912 | 0.85 / 0.77 | 0.86 / 0.91 | 0.54 |
| `session_attn_d32` | **0.897 ± 0.007** | **0.893** | **0.922** | 0.81 / 0.77 | 0.86 / 0.88 | 0.30 |
| `session_attn_d64` | 0.852 ± 0.027 | 0.864 | 0.887 | 0.79 / 0.71 | 0.82 / 0.88 | 0.16 |
| `session_attn_d128` | 0.798 ± 0.064 | 0.801 | 0.823 | 0.73 / 0.57 | 0.76 / 0.86 | 0.05 |
| `session_attn_d64_noneu` | 0.837 ± 0.014 | 0.858 | 0.874 | 0.77 / 0.68 | 0.81 / 0.87 | 0.16 |
| `session_tcn_d64` | 0.866 ± 0.007 | 0.873 | 0.893 | 0.78 / 0.72 | 0.83 / 0.87 | 0.17 |
| `session_meanpool_d64` | 0.890 ± 0.003 | 0.883 | 0.912 | 0.78 / 0.81 | 0.87 / 0.85 | 0.38 |

**Per cell** (mean of the 3 day logits), AUROC pooled: window 0.901, window without `neu` 0.916, attn d32 0.915,
tcn 0.912, mean pooling 0.903, attn d64 0.898, attn d128 0.851.

**Per held-out mouse** (per session, mean over seeds):

| Variant | 5882 | 5950 | 5952 | 5954 | 6878 |
|---|---|---|---|---|---|
| `window_avg` | 0.710 | 0.989 | 0.863 | 0.965 | 0.853 |
| `session_attn_d32` | 0.778 | 0.986 | 0.846 | 0.956 | 0.899 |
| `session_meanpool_d64` | 0.766 | 0.989 | 0.805 | 0.934 | 0.921 |
| `session_tcn_d64` | 0.797 | 0.926 | 0.809 | 0.945 | 0.890 |

**What it shows**
1. **A whole-session input is as good as window averaging, not better.** The best session model (`session_attn_d32`,
   0.897) and the window control (0.888 / 0.894) are within seed noise.
2. **The long-range layer adds nothing measurable.** Mean pooling without any context layer (0.890) matches the
   transformer at d 32 and beats it at d 64 and 128. At these data sizes, what separates PV from SST is local (the
   15-s event structure the stem sees); the order of minutes within a day doesn't add information the model can learn.
3. **Larger session models overfit.** Final training loss falls from 0.30 (d 32) to 0.16 (d 64) and 0.05 (d 128),
   while test AUROC falls from 0.897 to 0.852 and 0.798, with a larger spread over seeds. With about 430 training
   sessions per fold, the model memorizes sessions. So 600 steps is too many for d 64 and 128; d 32 is not "the right
   size" but the least overfitted one. (Reading d 32 as the best is a choice made on the test mice; the monotonic trend
   is the robust finding.)
4. **`neu` doesn't matter.** Session d 64: 0.852 with, 0.837 without; window: 0.888 with, 0.894 without. Both
   differences are within seed noise.
5. **The session models do somewhat better on 5882** (0.77–0.80 against 0.71) and worse on 5952. 5882 is still the
   hardest mouse.
6. **Without the population channel, about 0.89 per session is the level.** Per cell it is about 0.90–0.92, the same
   as the earlier exp3 retrain without `pop` (mean over mice 0.896). The earlier 0.946 needed `pop`.

**Compute:** session models 41–63 s per fold and 3.9–4.9 GiB peak; window control 13–32 s and 0.7 GiB (L40S /
RTX PRO 6000). The whole array took about 16 min once it was running.

**Outputs:** `results/phase1/<variant>/` (`predictions.csv`, `metrics.csv`, `timing.csv`, `embeddings_seed<k>.npz`),
`results/phase1/metrics.csv`, `results/phase1/logs/`.
