# Experiment 6: whole recording day with a bidirectional-LSTM session encoder

**Question.** Does a recurrent context layer, instead of exp5's transformer, change the whole-day PV / SST result?

**Answer (one seed).** No. 0.881 per session and 0.908 per cell (pooled leave-one-mouse-out AUROC), inside the range
of the exp5 models (0.866–0.897 per session, 0.901–0.915 per cell, 3 seeds each). With one seed it can't be ranked
within that range (exp5 seed SD 0.003–0.015).

## Design

Everything except the model is exp5 phase 1, imported unchanged from `exp5_session_embedding/run_phase1.py`: the 537
sessions in `results/session_inputs/` (179 labeled cells × 3 baseline days, 12,150–47,153 frames at 15.49 Hz), channels
`spks`, `dff`, `neu` (global scale, clipped at ±20) plus the run-start marker, no `pop`; balanced batches of 16 sessions
(type 50/50, then a mouse, a cell and one of its 3 days); augmentation; AdamW, one-cycle lr 1e-3, 600 steps; the last
step is evaluated; per cell = mean of the 3 day logits.

Model (`lstm_models.py`, 20,082 parameters, d = 32):

| Stage | What | Parameters |
|---|---|---|
| Front end | Conv1d k 9, 4 → 16 at the full frame rate; Conv1d k 8 s 4, 16 → 32; Conv1d k 8 s 4, 32 → 32; GroupNorm + ReLU after each | 624 + 4,192 + 8,288 |
| Tokens | 1 per 16 frames (1.03 s), 759–2,947 per day; each sees 44 frames (2.8 s) | – |
| Context | bidirectional LSTM, 1 layer, 16 units per direction, packed (padding skipped) | 6,400 |
| Pooling | attention pooling (linear 32 → 16, tanh, linear → 1, softmax over the day) | 545 |
| Head | dropout 0.2, linear 32 → 1 | 33 |

The front end replaces exp5's Inception stem (265,152 parameters with the downsampling), which is too slow on a CPU.
So a gap to exp5 could come from the front end as well as the LSTM; there was none.

## Results (seed 0)

| Held-out mouse | 5882 | 5950 | 5952 | 5954 | 6878 | pooled |
|---|---|---|---|---|---|---|
| BiLSTM, per session | 0.782 | 0.974 | 0.803 | 0.923 | 0.917 | **0.881** |
| exp5 transformer d 32 (mean of 3 seeds) | 0.778 | 0.986 | 0.846 | 0.956 | 0.899 | 0.897 |
| exp5 window average (mean of 3 seeds) | 0.710 | 0.989 | 0.863 | 0.965 | 0.853 | 0.888 |

Per cell: 0.908 (transformer 0.915, window average 0.901). Embeddings: a day's 5 nearest days from other cells share its
type 77% of the time (54% at random); for 15% of days the nearest day is another day of the same cell (transformer d 32:
9%, mean pooling: 16%).

Figures and tables: `plots/exp6_lstm.py` → `exp6_lstm_session/figures/lstm_session_architecture.svg`,
`plots/figures/exp6_lstm_vs_exp5.png`, `plots/data/exp6_{comparison,per_mouse,neighbours}.csv`; on the results page
under "Experiment 6 in detail".

## Compute

Run locally on the CPU (Ryzen 7 3700X; the local GPU was unavailable), seed 0 only, the 5 folds as parallel processes
with 3 threads each: 3 h 12 min wall. The LSTM steps through tokens one at a time, so a step costs about as much as the
longest day in the batch: folds that train on 5882's days (41.5k frames on average) took 190 min, the fold that holds
5882 out 90 min. The 1-hour budget planned from a single-process benchmark was exceeded because 5 processes share 8
physical cores. On a GPU each fold should take minutes; seeds 1 and 2 belong on NEMO.

## Usage (gpu_env, from 2p_classifier/)

```bash
python exp6_lstm_session/run_lstm.py --benchmark 5 --threads 3          # time per step, projected time per fold
for m in 5882 5950 5952 5954 6878; do                                   # one process per held-out mouse
  python exp6_lstm_session/run_lstm.py --seeds 0 --folds $m --threads 3 > exp6_lstm_session/results/log_s0_$m.txt &
done; wait
python exp6_lstm_session/run_lstm.py --summarize                        # merge, metrics.csv, comparison.csv
python plots/exp6_lstm.py --png                                         # diagram, figure, tables
```

Outputs: `results/lstm_d32/` (predictions, timing and embeddings per seed × fold, then merged `predictions.csv`,
`timing.csv`, `embeddings_seed<k>.npz`, `metrics.csv`, `comparison.csv`). These files are git-ignored (csv, npz, txt).
