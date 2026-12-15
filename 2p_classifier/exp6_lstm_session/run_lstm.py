"""Experiment 6: PV / SST from a whole recording day with a bidirectional-LSTM session encoder, leave-one-mouse-out.

Everything except the model is exp5 phase 1, imported unchanged from exp5_session_embedding/run_phase1.py:
  data      results/session_inputs/ (537 sessions = 179 labeled cells x 3 baseline days, 12k-47k frames),
            channels spks, dff, neu (global scale, clipped at +-20) + run-start marker; no population channel
  training  batches of sessions balanced by type and mouse, any of the cell's 3 days; amplitude jitter, noise,
            time masking; AdamW, one-cycle learning rate, gradient clipping; the last step is evaluated
  scoring   one logit per held-out session; per cell = mean of its 3 day logits
So the exp5 results (window-average control 0.888 per session, transformer d 32 0.897, mean pooling 0.890) are the
direct comparison.

Model: exp6_lstm_session/lstm_models.py (light conv front end -> BiLSTM over ~1 token / s -> attention pooling).

Runs on the CPU (the local GPU is unavailable). Budget: about 1 hour of wall time in total; --benchmark measures the
time per training step first, and the seeds run as parallel processes (--threads per process).

Outputs (exp6_lstm_session/results/<tag>/): one predictions / timing / embeddings file per seed x held-out mouse, then
(--summarize) predictions.csv, timing.csv, embeddings_seed<k>.npz (exp5 layout), metrics.csv and comparison.csv
(against exp5).

Usage (gpu_env, from 2p_classifier/):
    python exp6_lstm_session/run_lstm.py --benchmark 5 --threads 5
    for s in 0 1; do for m in 5882 5950 5952 5954 6878; do        # one single-thread process per seed x fold
      python exp6_lstm_session/run_lstm.py --seeds $s --folds $m --threads 1 > exp6_lstm_session/results/log_s${s}_${m}.txt &
    done; done; wait
    python exp6_lstm_session/run_lstm.py --summarize
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path += [str(HERE), str(ROOT / "exp5_session_embedding")]
from lstm_models import RECEPTIVE_FIELD, LSTMSessionEncoder  # noqa: E402
from run_phase1 import MICE, SessionData, binary_metrics, metrics_table, score_sessions, train_session_model  # noqa: E402

VARIANT = "lstm_d32"


def benchmark(sd: SessionData, args) -> None:
    train_ids = np.where(sd.mouse != "5950")[0]
    model = LSTMSessionEncoder(sd.n_sig + 1, d=args.d)
    n = sum(p.numel() for p in model.parameters())
    t0 = time.time()
    train_session_model(model, sd, train_ids, args.benchmark, 0, args.batch, args.lr)
    per_step = (time.time() - t0) / args.benchmark
    t0 = time.time()
    score_sessions(model, sd, np.where(sd.mouse == "5950")[0])
    ev = time.time() - t0
    fold = per_step * args.steps + ev * 537 / 129 / 5
    print(f"[benchmark] {n:,} params, {args.threads} threads: {per_step:.2f} s / step (batch {args.batch}); "
          f"eval of 129 sessions {ev:.1f} s; projected per fold {fold / 60:.1f} min, per seed (5 folds) "
          f"{5 * fold / 60:.1f} min", flush=True)


def run(sd: SessionData, args) -> None:
    out = HERE / "results" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for held in args.folds:
            t0 = time.time()
            test_ids, train_ids = np.where(sd.mouse == held)[0], np.where(sd.mouse != held)[0]
            torch.manual_seed(seed)
            model = LSTMSessionEncoder(sd.n_sig + 1, d=args.d)
            losses = train_session_model(model, sd, train_ids, args.steps, seed, args.batch, args.lr)
            logit, emb = score_sessions(model, sd, test_ids)
            dt = time.time() - t0
            s = sd.sess.iloc[test_ids]
            p = pd.DataFrame({"variant": VARIANT, "seed": seed, "held_out": held, "session": test_ids,
                              "cell": s["cell"].values, "mouse_id": s["mouse_id"].values,
                              "unit_id": s["unit_id"].values, "cell_type": s["cell_type"].values,
                              "y": s["y"].values, "day": s["day"].values, "logit": logit})
            b = binary_metrics(p["y"], p["logit"])
            tm = {"variant": VARIANT, "seed": seed, "held_out": held, "seconds": dt, "peak_gpu_gib": np.nan,
                  "n_params": sum(q.numel() for q in model.parameters()), "final_loss": float(np.mean(losses[-50:])),
                  "threads": args.threads}
            print(f"  [{VARIANT}] seed {seed} held-out {held}: session AUROC {b['auroc']:.3f}  "
                  f"PV prec/rec {b['precision_PV']:.2f}/{b['recall_PV']:.2f}  "
                  f"SST prec/rec {b['precision_SST']:.2f}/{b['recall_SST']:.2f}  "
                  f"loss {tm['final_loss']:.3f}  ({dt / 60:.1f} min)", flush=True)
            # one file per seed x fold, so folds can run as parallel processes
            p.to_csv(out / f"predictions_seed{seed}_{held}.csv", index=False)
            pd.DataFrame([tm]).to_csv(out / f"timing_seed{seed}_{held}.csv", index=False)
            np.savez(out / f"embeddings_seed{seed}_{held}.npz", ids=test_ids, emb=emb)


def summarize(tag: str) -> None:
    out = HERE / "results" / tag
    pred = pd.concat([pd.read_csv(f, dtype={"mouse_id": str}) for f in sorted(out.glob("predictions_seed*_*.csv"))],
                     ignore_index=True)
    pred.to_csv(out / "predictions.csv", index=False)
    pd.concat([pd.read_csv(f) for f in sorted(out.glob("timing_seed*_*.csv"))]).to_csv(out / "timing.csv", index=False)
    for seed in sorted(pred.seed.unique()):                     # exp5 layout: one npz per seed, keys <mouse>_ids/_emb
        z = {}
        for f in sorted(out.glob(f"embeddings_seed{seed}_*.npz")):
            m, e = f.stem.split("_")[-1], np.load(f)
            z[f"{m}_ids"], z[f"{m}_emb"] = e["ids"], e["emb"]
        np.savez(out / f"embeddings_seed{seed}.npz", **z)
    met = metrics_table(pred)
    met.to_csv(out / "metrics.csv", index=False)
    e5 = pd.read_csv(ROOT / "exp5_session_embedding/results/phase1/metrics.csv", dtype={"scope": str})
    both = pd.concat([met, e5[e5.variant.isin(["window_avg", "session_attn_d32", "session_meanpool_d64",
                                                 "session_tcn_d64"])]])
    rows = []
    for (v, unit), g in both[both.scope.isin(["pooled", "mean_over_mice"])].groupby(["variant", "unit"]):
        p = g[g.scope == "pooled"]
        rows.append(dict(variant=v, unit=unit, seeds=p.seed.nunique(), auroc_pooled=p.auroc.mean(),
                         auroc_pooled_sd=p.auroc.std(), auroc_mean_over_mice=g[g.scope == "mean_over_mice"].auroc.mean(),
                         balanced_accuracy=p.balanced_accuracy.mean(), recall_PV=p.recall_PV.mean(),
                         recall_SST=p.recall_SST.mean()))
    cmp_ = pd.DataFrame(rows).sort_values(["unit", "auroc_pooled"], ascending=[False, False])
    cmp_.to_csv(out / "comparison.csv", index=False)
    pd.set_option("display.width", 200)
    print(cmp_.round(3).to_string(index=False))
    mice = met[(met.unit == "session") & met.scope.isin(MICE)].groupby("scope").auroc.mean()
    print("per held-out mouse (per session, mean over seeds):", mice.round(3).to_dict())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--folds", nargs="+", default=list(MICE))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--benchmark", type=int, default=0, help="time this many training steps and stop")
    ap.add_argument("--tag", default=VARIANT)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        return summarize(args.tag)
    torch.set_num_threads(args.threads)
    sd = SessionData()
    print(f"[exp6] CPU, {args.threads} threads; token receptive field {RECEPTIVE_FIELD} frames; seeds {args.seeds}; "
          f"folds {args.folds}; steps {args.steps}; batch {args.batch}", flush=True)
    benchmark(sd, args) if args.benchmark else run(sd, args)


if __name__ == "__main__":
    main()
