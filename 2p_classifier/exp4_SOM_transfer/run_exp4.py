"""Experiment 4: InceptionTime trained on the 5 training mice + 4 SOM-Cre mice, tested on the 5th SOM-Cre mouse.

Leave-one-SOM-mouse-out (5 folds). Each fold trains the exp3 InceptionTime (4 channels, 256-frame windows, kernels
39/19/9, 1500 steps, batch 128, seed 0, the same augmentation) on
  - the 179 labeled cells of the 5 training mice (70 PV, 109 SST), and
  - the curated cells of 4 SOM-Cre mice, all labeled SST,
and scores every curated cell of the held-out SOM-Cre mouse (all SST): mean logit over non-overlapping windows and
over whole runs; > 0 = SST.

Batches are balanced by type (50 / 50) and, within a type, by mouse: PV windows come from the 5 training mice, SST
windows from 9 mice (5 training + 4 SOM-Cre).

Control (--control): the held-out SOM-Cre mouse is paired with one held-out training mouse
(2306-5882, 2307-5950, 2308-5952, 2310-5954; 2311 is excluded), so the fold trains on 4 training + 3 SOM-Cre mice. Because
the SOM-Cre mice contain only SST, a network can learn "SOM-Cre recording -> SST" instead of the cell type; the
held-out training mouse (PV and SST) shows whether PV cells of a new mouse are still called PV. Its AUROC and PV / SST
recall are compared with the same mouse under the exp3 LOMO (seed 0, no SOM-Cre data).

SOM-Cre data: utils/som_cre_windows.py, tau = 0.7 s, within-mouse channel scale (as for every training mouse).

Outputs (exp4_SOM_transfer/results/<tag>/, tag = main or control):
  predictions.csv     every held-out cell: fold, mouse, unit, label, logit (windows, whole run)
  metrics.csv         per fold: SST recall on the held-out SOM-Cre mouse; control: held-out training mouse metrics
  models/fold_<som mouse>.pt, timing.csv

Usage (gpu_env, from 2p_classifier/)
-----
    python exp4_SOM_transfer/run_exp4.py
    python exp4_SOM_transfer/run_exp4.py --control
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
sys.path += [str(ROOT / "utils"), str(ROOT / "exp3_CNN"), str(ROOT / "classifier"), str(ROOT / "preproc")]
from class_metrics import binary_metrics  # noqa: E402
from lomo_torch import DEV, WindowData, train_classifier  # noqa: E402
from models import make_model  # noqa: E402
from signal_windows import CHANNELS, WINDOW, load  # noqa: E402
from som_cre_windows import load_som  # noqa: E402
from whole_run_inference import score_cells  # noqa: E402

TAU = 0.7
TRAIN_MICE = ("5882", "5950", "5952", "5954", "6878")
SOM_MICE = ("SOM2306", "SOM2307", "SOM2308", "SOM2310")  # 2311 excluded (7.74 Hz; load_som drops it)
PAIR = dict(zip(SOM_MICE, TRAIN_MICE))  # control pairs; 6878 is never held out


class CombinedData(WindowData):
    """Training-mouse cache + SOM-Cre cache in one window store; the sampler balances over any set of mice."""

    def __init__(self):
        X1, c1, rc1, rs1, rl1 = load()
        X2, c2, rc2, rs2, rl2 = load_som(TAU, "within_mouse")
        self.cells = pd.concat([c1[["mouse_id", "unit_id", "cell_type", "y"]],
                                c2[["mouse_id", "unit_id", "cell_type", "y"]]], ignore_index=True)
        self.run_cell = np.concatenate([rc1, rc2 + len(c1)])
        self.run_start = np.concatenate([rs1, rs2 + X1.shape[1]])
        self.run_len = np.concatenate([rl1, rl2])
        self.X = torch.from_numpy(np.ascontiguousarray(np.concatenate([X1, X2], axis=1))).to(DEV)
        self.channels = list(CHANNELS)
        self.y = self.cells["y"].values
        self.mouse = self.cells["mouse_id"].values
        self.window = WINDOW
        self.offs = torch.arange(WINDOW, device=DEV)
        self.runs_of = {c: np.where(self.run_cell == c)[0] for c in range(len(self.cells))}
        self.amp_ch = [i for i, c in enumerate(self.channels) if c != "pop"]

    def balanced_sampler(self, cell_ids, rng):
        groups = {yv: [cell_ids[(self.y[cell_ids] == yv) & (self.mouse[cell_ids] == m)]
                       for m in np.unique(self.mouse[cell_ids]) if ((self.y[cell_ids] == yv) & (self.mouse[cell_ids] == m)).any()]
                  for yv in (0, 1)}

        def sample(B: int):
            ys = rng.integers(0, 2, B)
            cells = np.array([rng.choice(groups[yv][rng.integers(len(groups[yv]))]) for yv in ys])
            runs = np.array([rng.choice(self.runs_of[c]) for c in cells])
            starts = self.run_start[runs] + (rng.random(B) * (self.run_len[runs] - WINDOW + 1)).astype(int)
            return self.windows(starts), torch.as_tensor(ys, dtype=torch.float32, device=DEV), cells
        return sample


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--exp4a", action="store_true",
                    help="train on the 5 training mice + ONE SOM-Cre mouse; score all 5 SOM-Cre mice")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    args = ap.parse_args()
    if args.exp4a:
        return run_exp4a(args)
    tag = "control" if args.control else "main"
    out = HERE / "results" / tag
    (out / "models").mkdir(parents=True, exist_ok=True)

    data = CombinedData()
    n_cells = data.cells.groupby("mouse_id").size()
    print(f"[exp4 {tag}] {len(data.cells)} cells: " + ", ".join(f"{m} {n}" for m, n in n_cells.items()), flush=True)
    preds, rows, timing = [], [], []
    for som in SOM_MICE:
        t0 = time.time()
        held = [som] + ([PAIR[som]] if args.control else [])
        train_ids = np.where(~np.isin(data.mouse, held))[0]
        torch.manual_seed(args.seed)
        model = make_model("inception", len(CHANNELS)).to(DEV)
        losses = train_classifier(model, data, train_ids, args.steps, args.seed)
        torch.save(model.state_dict(), out / "models" / f"fold_{som}.pt")
        r = {"fold": som, "train_cells": len(train_ids), "train_PV": int((data.y[train_ids] == 0).sum()),
             "train_SST": int((data.y[train_ids] == 1).sum()), "final_loss": float(np.mean(losses[-50:]))}
        for m in held:
            ids = np.where(data.mouse == m)[0]
            s, _ = score_cells(model, data, ids, WINDOW)
            p = pd.DataFrame({"fold": som, "mouse_id": m, "unit_id": data.cells["unit_id"].values[ids],
                              "cell_type": data.cells["cell_type"].values[ids], "y": data.y[ids],
                              "logit_windows": s["windows_mean"], "logit_whole_run": s["run_mean"]})
            preds.append(p)
            if m == som:
                for k in ("windows", "whole_run"):
                    r[f"som_frac_called_SST_{k}"] = (p[f"logit_{k}"] > 0).mean()
                    r[f"som_median_logit_{k}"] = p[f"logit_{k}"].median()
                r["som_n_cells"] = len(p)
            else:
                b = binary_metrics(p["y"], p["logit_windows"])
                r.update({"control_mouse": m, **{f"control_{k}": v for k, v in b.items()}})
        dt = time.time() - t0
        timing.append({"fold": som, "seconds": dt})
        msg = f"  [exp4 {tag}] held-out {som}: SST called {r['som_frac_called_SST_windows']:.3f} (windows), " \
              f"{r['som_frac_called_SST_whole_run']:.3f} (whole run)"
        if args.control:
            msg += f" | held-out {r['control_mouse']}: AUROC {r['control_auroc']:.3f}  PV recall " \
                   f"{r['control_recall_PV']:.3f}  SST recall {r['control_recall_SST']:.3f}"
        print(msg + f"  ({dt / 60:.1f} min)", flush=True)
        rows.append(r)
        del model
        torch.cuda.empty_cache()
        pd.concat(preds, ignore_index=True).to_csv(out / "predictions.csv", index=False)
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
        pd.DataFrame(timing).to_csv(out / "timing.csv", index=False)

    pred = pd.concat(preds, ignore_index=True)
    somp = pred[pred["mouse_id"].str.startswith("SOM")]
    print(f"\nAll SOM-Cre cells (each from the fold that held its mouse out): SST called "
          f"{(somp['logit_windows'] > 0).mean():.3f} (windows), {(somp['logit_whole_run'] > 0).mean():.3f} (whole run)")
    if args.control:
        ctl = pred[~pred["mouse_id"].str.startswith("SOM")]
        b = binary_metrics(ctl["y"], ctl["logit_windows"])
        print(f"Held-out training mice pooled: AUROC {b['auroc']:.3f}  PV recall {b['recall_PV']:.3f}  "
              f"SST recall {b['recall_SST']:.3f}  balanced accuracy {b['balanced_accuracy']:.3f}")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def run_exp4a(args) -> None:
    """Exp4a: each fold trains on the 5 training mice + ONE SOM-Cre mouse and scores all 5 SOM-Cre mice
    (the 4 others are held out; the included one is in-sample and only reported for reference)."""
    out = HERE / "results" / ("exp4a_control" if args.control else "exp4a")
    (out / "models").mkdir(parents=True, exist_ok=True)
    data = CombinedData()
    preds, rows, timing = [], [], []
    for som in SOM_MICE:
        t0 = time.time()
        others = [m for m in SOM_MICE if m != som]
        held_train = [PAIR[som]] if args.control else []
        train_ids = np.where(~np.isin(data.mouse, others + held_train))[0]
        torch.manual_seed(args.seed)
        model = make_model("inception", len(CHANNELS)).to(DEV)
        losses = train_classifier(model, data, train_ids, args.steps, args.seed)
        torch.save(model.state_dict(), out / "models" / f"train_{som}.pt")
        for m in SOM_MICE:
            ids = np.where(data.mouse == m)[0]
            s, _ = score_cells(model, data, ids, WINDOW)
            p = pd.DataFrame({"train_som": som, "mouse_id": m, "in_training": m == som,
                              "unit_id": data.cells["unit_id"].values[ids], "y": data.y[ids],
                              "logit_windows": s["windows_mean"], "logit_whole_run": s["run_mean"]})
            preds.append(p)
            rows.append({"train_som": som, "test_mouse": m, "in_training": m == som, "n_cells": len(p),
                         "frac_SST_windows": (p["logit_windows"] > 0).mean(),
                         "frac_SST_whole_run": (p["logit_whole_run"] > 0).mean(),
                         "median_logit_windows": p["logit_windows"].median(),
                         "final_loss": float(np.mean(losses[-50:]))})
        if args.control:
            m = PAIR[som]
            ids = np.where(data.mouse == m)[0]
            s, _ = score_cells(model, data, ids, WINDOW)
            p = pd.DataFrame({"train_som": som, "mouse_id": m, "in_training": False,
                              "unit_id": data.cells["unit_id"].values[ids], "y": data.y[ids],
                              "logit_windows": s["windows_mean"], "logit_whole_run": s["run_mean"]})
            preds.append(p)
            b = binary_metrics(p["y"], p["logit_windows"])
            rows.append({"train_som": som, "test_mouse": m, "in_training": False, "n_cells": len(p), **b})
            print(f"  [exp4a control] held-out {m}: AUROC {b['auroc']:.3f}  PV prec/recall {b['precision_PV']:.3f}/"
                  f"{b['recall_PV']:.3f}  SST prec/recall {b['precision_SST']:.3f}/{b['recall_SST']:.3f}", flush=True)
        dt = time.time() - t0
        timing.append({"train_som": som, "seconds": dt})
        r = pd.DataFrame(rows)
        r = r[(r["train_som"] == som) & r["test_mouse"].str.startswith("SOM")]
        print(f"  [exp4a] train +{som}: " + ", ".join(
            f"{t} {f:.2f}{'*' if i else ''}" for t, f, i in r[["test_mouse", "frac_SST_windows", "in_training"]].values)
            + f"  ({dt / 60:.1f} min)", flush=True)
        del model
        torch.cuda.empty_cache()
        pd.concat(preds, ignore_index=True).to_csv(out / "predictions.csv", index=False)
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
        pd.DataFrame(timing).to_csv(out / "timing.csv", index=False)
    r = pd.DataFrame(rows)
    r = r[r["test_mouse"].str.startswith("SOM")]
    print("\nShare called SST (windows); diagonal = mouse was in training")
    print(r.pivot(index="train_som", columns="test_mouse", values="frac_SST_windows").round(3).to_string())


if __name__ == "__main__":
    main()
