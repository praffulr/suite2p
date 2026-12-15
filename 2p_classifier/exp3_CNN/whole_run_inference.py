"""Scoring rules for trained LOMO fold models: whole-run inference and alternatives to the mean over windows.

No training: each saved fold model (results/<tag>/models/fold_<mouse>_seed<k>.pt) scores the cells of its held-out
mouse in several ways:

  windows_mean       non-overlapping windows from the start of each run, mean logit (the standard score;
                     the last run_len mod window frames of each run are not scored)
  windows_median     same windows, median logit
  windows_trimmed    same windows, 20% trimmed mean of the logits (10% cut on each side)
  windows_plus_end   the standard windows plus one window aligned to the end of each run (covers every frame;
                     the end window overlaps the previous one), mean logit
  run_mean           each whole run is one input (the network ends in global average pooling, so any length works);
                     cell score = mean of the 90 run logits
  run_weighted       the same run logits, weighted by run length (= the mean over all time steps of the recording)

Outputs (results/<tag>/): scoring_predictions.csv (cell x rule), scoring_metrics.csv (AUROC per mouse, mean,
without 5882, pooled, balanced accuracy, share of frames scored)

Usage (gpu_env)
-----
    python exp3_CNN/whole_run_inference.py --tag inception_occlusion
    python exp3_CNN/whole_run_inference.py --tag inception_w128 --window 128 --kernels 19 9 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import trim_mean

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE), str(HERE.parent / "utils")]
from lomo_torch import DEV, MICE, WindowData, lomo_metrics  # noqa: E402
from models import make_model  # noqa: E402
from signal_windows import CHANNELS  # noqa: E402

RULES = ("windows_mean", "windows_median", "windows_trimmed", "windows_plus_end", "run_mean", "run_weighted")


@torch.no_grad()
def score_cells(model, data: WindowData, cell_ids: np.ndarray, window: int, batch: int = 1024) -> dict:
    model.eval()
    runs = np.concatenate([np.where(data.run_cell == c)[0] for c in cell_ids])
    # windows: start offsets in X, owner cell, and whether the window is the extra end-aligned one
    st, own, is_end = [], [], []
    for r in runs:
        s = data.run_start[r] + np.arange(0, data.run_len[r] - window + 1, window)
        st.append(s)
        own.append(np.full(len(s), data.run_cell[r]))
        is_end.append(np.zeros(len(s), bool))
        if data.run_len[r] % window:
            st.append([data.run_start[r] + data.run_len[r] - window])
            own.append([data.run_cell[r]])
            is_end.append([True])
    st, own, is_end = np.concatenate(st), np.concatenate(own), np.concatenate(is_end)
    wl = np.concatenate([model(data.windows(st[i:i + batch])).float().cpu().numpy() for i in range(0, len(st), batch)])

    # whole runs, batched over runs of equal length (all cells of a mouse share the run lengths)
    run_logit = np.zeros(len(runs))
    lens = data.run_len[runs]
    for L in np.unique(lens):
        idx = np.where(lens == L)[0]
        for i in range(0, len(idx), 64):
            j = idx[i:i + 64]
            t = torch.as_tensor(data.run_start[runs[j]], device=DEV)[:, None] + torch.arange(int(L), device=DEV)[None]
            x = data.X[:, t].permute(1, 0, 2).contiguous()
            run_logit[j] = model(x).float().cpu().numpy()

    out = {r: np.zeros(len(cell_ids)) for r in RULES}
    frames = {"windows": 0, "windows_plus_end": 0, "total": 0}
    for k, c in enumerate(cell_ids):
        w, e = wl[(own == c) & ~is_end], wl[(own == c) & is_end]
        out["windows_mean"][k] = w.mean()
        out["windows_median"][k] = np.median(w)
        out["windows_trimmed"][k] = trim_mean(w, 0.1)
        out["windows_plus_end"][k] = np.concatenate([w, e]).mean()
        m = data.run_cell[runs] == c
        out["run_mean"][k] = run_logit[m].mean()
        out["run_weighted"][k] = np.average(run_logit[m], weights=lens[m])
        frames["windows"] += len(w) * window
        frames["total"] += lens[m].sum()
    return out, frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="results/<tag>/models/ holds the fold models")
    ap.add_argument("--model", default="inception")
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--kernels", nargs=3, type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = HERE / "results" / args.tag
    data = WindowData(CHANNELS, args.window)

    rows, cover = [], {"windows": 0, "total": 0}
    for held in MICE:
        model = make_model(args.model, len(CHANNELS), args.kernels).to(DEV)
        model.load_state_dict(torch.load(out_dir / "models" / f"fold_{held}_seed{args.seed}.pt", map_location=DEV))
        ids = np.where(data.mouse == held)[0]
        scores, frames = score_cells(model, data, ids, args.window)
        cover["windows"] += frames["windows"]
        cover["total"] += frames["total"]
        for rule, s in scores.items():
            rows.append(pd.DataFrame({"rule": rule, "seed": args.seed, "mouse_id": held,
                                      "unit_id": data.cells["unit_id"].values[ids], "y": data.y[ids], "logit": s}))
        print(f"  [{args.tag}] held-out {held} scored", flush=True)
        del model
        torch.cuda.empty_cache()
    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(out_dir / "scoring_predictions.csv", index=False)
    met = pd.concat([lomo_metrics(g).assign(rule=rule) for rule, g in pred.groupby("rule", sort=False)])
    frac = cover["windows"] / cover["total"]
    met["frac_frames_scored"] = [frac if r.startswith("windows") and r != "windows_plus_end" else 1.0 for r in met["rule"]]
    met.insert(0, "window", args.window)
    met.insert(0, "model", args.tag)
    met = met[["model", "window", "rule"] + [c for c in met.columns if c not in ("model", "window", "rule", "seed")]]
    met.to_csv(out_dir / "scoring_metrics.csv", index=False)
    pd.set_option("display.width", 250)
    print(met.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
