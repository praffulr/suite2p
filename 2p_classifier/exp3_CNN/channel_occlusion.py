"""How much does a trained network rely on each input channel? Test-time occlusion on the held-out mouse (LOMO).

For each held-out mouse, the model is trained on the other 4 mice exactly as in run_cnn.py (all 4 channels, 1500
steps). Each held-out cell is then scored (mean logit over its non-overlapping windows) with the input intact and with
one channel altered:
  zero      the channel is set to 0 (its typical level: pop is z-scored per run, the others sit near 0 at rest)
  swap      the channel is replaced by the same channel of a random other window of the same mouse. The channel keeps
            realistic statistics but loses its timing relative to the other channels (for pop: the cell's events no
            longer line up with the population). 3 repeats with different random swaps.

The drop in AUROC from intact shows how much the trained model uses the channel. Retraining without the channel
(run_cnn.py --channels ...) shows instead how much the task can be solved without it.

Outputs (exp3_CNN/results/<tag>/, default <model>_occlusion/):
  occlusion_predictions.csv   per held-out cell x condition x repeat: logit
  occlusion_metrics.csv       per condition: AUROC per mouse, mean, without 5882, pooled, balanced accuracy, mean |d logit|
  models/fold_<mouse>_seed<k>.pt

Usage (gpu_env)
-----
    python exp3_CNN/channel_occlusion.py --model inception --seeds 0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE), str(HERE.parent / "utils")]
from lomo_torch import DEV, MICE, WindowData, train_classifier  # noqa: E402
from models import make_model  # noqa: E402
from signal_windows import CHANNELS, eval_windows  # noqa: E402

REPEATS = 3


@torch.no_grad()
def cell_logits(model, data: WindowData, cell_ids: np.ndarray, channel: int | None, mode: str, rng, batch=1024):
    starts, owners = eval_windows(data.run_cell, data.run_start, data.run_len, cell_ids)
    donor = rng.permutation(starts) if mode == "swap" else None               # random other window, same mouse
    model.eval()
    out = []
    for i in range(0, len(starts), batch):
        x = data.windows(starts[i:i + batch])
        if mode == "zero":
            x[:, channel] = 0.0
        elif mode == "swap":
            x[:, channel] = data.windows(donor[i:i + batch])[:, channel]
        out.append(model(x).float().cpu().numpy())
    logits = np.concatenate(out)
    pos = {c: k for k, c in enumerate(cell_ids)}
    idx = np.array([pos[c] for c in owners])
    return np.bincount(idx, weights=logits, minlength=len(cell_ids)) / np.bincount(idx, minlength=len(cell_ids))


def summarize(pred: pd.DataFrame) -> pd.DataFrame:
    intact = pred[pred["condition"] == "intact"].set_index(["seed", "mouse_id", "unit_id"])["logit"]
    rows = []
    for (seed, cond, rep), g in pred.groupby(["seed", "condition", "repeat"]):
        r = {"seed": seed, "condition": cond, "repeat": rep}
        for m, gm in g.groupby("mouse_id"):
            r[f"auroc_{m}"] = roc_auc_score(gm["y"], gm["logit"])
        r["auroc_mean"] = np.mean([r[f"auroc_{m}"] for m in MICE])
        r["auroc_mean_without_5882"] = np.mean([r[f"auroc_{m}"] for m in MICE if m != "5882"])
        r["auroc_pooled"] = roc_auc_score(g["y"], g["logit"])
        call = (g["logit"] > 0).astype(int)
        r["balanced_acc"] = 0.5 * ((call[g["y"] == 1] == 1).mean() + (call[g["y"] == 0] == 0).mean())
        r["frac_called_SST"] = call.mean()
        d = g.set_index(["seed", "mouse_id", "unit_id"])["logit"] - intact
        r["mean_abs_dlogit"] = d.abs().mean()
        rows.append(r)
    per_rep = pd.DataFrame(rows)
    return per_rep.drop(columns="repeat").groupby(["seed", "condition"], as_index=False, sort=False).mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="inception")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    out = HERE / "results" / (args.tag or f"{args.model}_occlusion")
    (out / "models").mkdir(parents=True, exist_ok=True)

    data = WindowData(CHANNELS)
    conditions = [("intact", None, "none", 1)] + [(f"{m}_{c}", k, m, 1 if m == "zero" else REPEATS)
                                                   for k, c in enumerate(CHANNELS) for m in ("zero", "swap")]
    rows = []
    for seed in args.seeds:
        for held in MICE:
            t0 = time.time()
            torch.manual_seed(seed)
            test_ids, train_ids = np.where(data.mouse == held)[0], np.where(data.mouse != held)[0]
            model = make_model(args.model, len(CHANNELS)).to(DEV)
            train_classifier(model, data, train_ids, args.steps, seed)
            torch.save(model.state_dict(), out / "models" / f"fold_{held}_seed{seed}.pt")
            rng = np.random.default_rng(1000 + seed)
            for name, ch, mode, n_rep in conditions:
                for rep in range(n_rep):
                    logit = cell_logits(model, data, test_ids, ch, mode, rng)
                    rows.append(pd.DataFrame({"seed": seed, "mouse_id": held, "condition": name, "repeat": rep,
                                              "unit_id": data.cells["unit_id"].values[test_ids],
                                              "y": data.y[test_ids], "logit": logit}))
            g = pd.concat(rows[-sum(c[3] for c in conditions):])
            aucs = {c: roc_auc_score(gc["y"], gc["logit"]) for c, gc in g.groupby("condition", sort=False)}
            print(f"  seed {seed} held-out {held} ({(time.time() - t0) / 60:.1f} min): "
                  + "  ".join(f"{c} {a:.3f}" for c, a in aucs.items()), flush=True)
            del model
            torch.cuda.empty_cache()
        pred = pd.concat(rows, ignore_index=True)                         # rewritten after every seed
        pred.to_csv(out / "occlusion_predictions.csv", index=False)
        met = summarize(pred)
        met.insert(0, "model", args.model)
        met.to_csv(out / "occlusion_metrics.csv", index=False)
    pd.set_option("display.width", 250)
    print(met.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
