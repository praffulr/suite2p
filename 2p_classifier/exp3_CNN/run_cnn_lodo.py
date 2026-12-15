"""Leave-one-day-out validation of the best experiment-3 CNN (InceptionTime, 4 channels).

All 5 mice and all 179 labeled cells are used. For each recording day d (1-3): the network is trained on windows from
the baseline runs of the other two days (balanced by mouse and type, same settings as LOMO: 1500 steps) and each cell
is scored from all non-overlapping windows of its day-d runs (mean logit, > 0 = SST).

The same cells are in training and test, recorded on different days: this measures stability over days, not
generalization to new cells or mice (LOMO does that). The per-mouse channel scale of the cache is computed over all
three days (one label-free number per channel and mouse).

Outputs (exp3_CNN/results/<tag>/, default inception_lodo/): lodo_predictions.csv, metrics.csv, timing.csv

Usage (gpu_env)
-----
    python exp3_CNN/run_cnn_lodo.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE), str(HERE.parent / "utils")]
from class_metrics import binary_metrics  # noqa: E402
from lomo_torch import DEV, WindowData, cell_outputs, train_classifier  # noqa: E402
from models import make_model  # noqa: E402
from signal_windows import CHANNELS, run_days  # noqa: E402


def metrics_table(pred: pd.DataFrame) -> pd.DataFrame:
    def block(p, label):
        rows = []
        for day, g in p.groupby("test_day"):
            rows.append({"test_day": day, "scope": "all_mice", **binary_metrics(g["y"], g["logit"])})
            rows += [{"test_day": day, "scope": m, **binary_metrics(gm["y"], gm["logit"])} for m, gm in g.groupby("mouse_id")]
        met = pd.DataFrame(rows)
        num = met.columns.drop(["test_day", "scope"])
        mean = met.groupby("scope", as_index=False)[num].mean().assign(test_day="mean_over_days")
        pooled = [{"test_day": "pooled", "scope": "all_mice", **binary_metrics(p["y"], p["logit"])}] + \
                 [{"test_day": "pooled", "scope": m, **binary_metrics(g["y"], g["logit"])} for m, g in p.groupby("mouse_id")]
        return pd.concat([met, mean, pd.DataFrame(pooled)], ignore_index=True).assign(seed=label)
    out = [block(g, s) for s, g in pred.groupby("seed")]
    if pred["seed"].nunique() > 1:
        ens = pred.groupby(["test_day", "mouse_id", "unit_id", "y"], as_index=False)["logit"].mean()
        out.append(block(ens, "ensemble"))
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="inception")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or f"{args.model}_lodo"
    out = HERE / "results" / tag
    out.mkdir(parents=True, exist_ok=True)

    data = WindowData(CHANNELS)
    day_of_run = run_days()
    ids = np.arange(len(data.cells))
    all_runs_of = {c: np.where(data.run_cell == c)[0] for c in ids}
    rows, timing = [], []
    for seed in args.seeds:
        for day in (1, 2, 3):
            t0 = time.time()
            data.runs_of = {c: r[day_of_run[r] != day] for c, r in all_runs_of.items()}    # training days only
            torch.manual_seed(seed)
            model = make_model(args.model, len(CHANNELS)).to(DEV)
            losses = train_classifier(model, data, ids, args.steps, seed)
            test_runs = day_of_run == day
            view = SimpleNamespace(run_cell=data.run_cell[test_runs], run_start=data.run_start[test_runs],
                                   run_len=data.run_len[test_runs], windows=data.windows)
            logit, _ = cell_outputs(model, view, ids)
            r = binary_metrics(data.y, logit)
            dt = time.time() - t0
            timing.append({"seed": seed, "test_day": day, "seconds": dt})
            print(f"  [{tag}] seed {seed} test day {day}: AUROC {r['auroc']:.3f}  accuracy {r['accuracy']:.3f}  "
                  f"PV P/R {r['precision_PV']:.3f}/{r['recall_PV']:.3f}  SST P/R {r['precision_SST']:.3f}/"
                  f"{r['recall_SST']:.3f}  final loss {np.mean(losses[-50:]):.3f}  ({dt / 60:.1f} min)", flush=True)
            rows.append(pd.DataFrame({"model": tag, "seed": seed, "test_day": day, "mouse_id": data.mouse,
                                      "unit_id": data.cells["unit_id"].values, "cell_type": data.cells["cell_type"].values,
                                      "y": data.y, "logit": logit}))
            del model
            torch.cuda.empty_cache()
        pred = pd.concat(rows, ignore_index=True)                 # rewritten after every seed (partial results)
        pred.to_csv(out / "lodo_predictions.csv", index=False)
        pd.DataFrame(timing).to_csv(out / "timing.csv", index=False)
        met = metrics_table(pred)
        met.insert(0, "model", tag)
        met.to_csv(out / "metrics.csv", index=False)
    pd.set_option("display.width", 250)
    print(met[met["scope"] == "all_mice"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
