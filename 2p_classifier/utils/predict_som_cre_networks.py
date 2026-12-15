"""External SOM-Cre test of the exp3 (InceptionTime) and exp2 (Siamese) networks, trained on all 5 mice.

  train    python utils/predict_som_cre_networks.py train --model inception --seed 0      (gpu_env)
  predict  python utils/predict_som_cre_networks.py predict --tau 0.7                     (gpu_env)

Training uses all 179 labeled cells with the LOMO settings (1500 steps, same augmentation); the state dict is saved
to results/som_cre_networks/models/<model>_seed<k>.pt. The SOM-Cre windows come from utils/som_cre_windows.py.
A cell's score is the mean over all its non-overlapping windows; > 0 = SST. Every SOM-Cre cell is a true SST cell.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path += [str(ROOT / "utils"), str(ROOT / "exp3_CNN"), str(ROOT / "exp2_Siamese")]
from lomo_torch import DEV, WindowData, cell_outputs, train_classifier  # noqa: E402
from models import make_model  # noqa: E402
from siamese import Siamese, embed_windows, score_cells, train as train_siamese  # noqa: E402
from signal_windows import CHANNELS  # noqa: E402

OUT = ROOT / "results" / "som_cre_networks"
STEPS = 1500


def build_model(name):
    return (Siamese(len(CHANNELS)) if name == "siamese" else make_model(name, len(CHANNELS))).to(DEV)


def train(name: str, seed: int) -> None:
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    data = WindowData(CHANNELS)
    ids = np.arange(len(data.cells))
    torch.manual_seed(seed)
    model = build_model(name)
    fn = train_siamese if name == "siamese" else train_classifier
    losses = fn(model, data, ids, STEPS, seed)
    torch.save(model.state_dict(), OUT / "models" / f"{name}_seed{seed}.pt")
    print(f"[{name} seed {seed}] trained on {len(ids)} cells, final loss {np.mean(losses[-50:]):.3f}", flush=True)


class SomData(WindowData):
    def __init__(self, X, cells, run_cell, run_start, run_len):
        self.X = torch.from_numpy(X).to(DEV)
        self.cells, self.run_cell, self.run_start, self.run_len = cells, run_cell, run_start, run_len
        self.offs = torch.arange(256, device=DEV)


def predict(tau: float) -> None:
    from som_cre_windows import load_som
    data = WindowData(CHANNELS)
    all_ids = np.arange(len(data.cells))
    models = sorted((OUT / "models").glob("*.pt"))
    it3_dir = ROOT / "results" / "openSetClassifier" / "cells_only_reduced6" / "som_cre_test" / f"tau_{tau:g}"
    for scaling in ("within_mouse", "training_reference"):
        X, cells, run_cell, run_start, run_len = load_som(tau, scaling)
        som = SomData(X, cells, run_cell, run_start, run_len)
        ids = np.arange(len(cells))
        pred = cells.copy()
        for f in models:
            name, seed = f.stem.rsplit("_seed", 1)
            model = build_model(name)
            model.load_state_dict(torch.load(f, map_location=DEV))
            model.eval()
            if name == "siamese":
                ref_emb, ref_owner = embed_windows(model, data, all_ids, max_per_cell=16, seed=int(seed) + 1)
                score, _ = score_cells(model, som, ids, ref_emb, torch.as_tensor(data.y[ref_owner], device=DEV))
            else:
                score, _ = cell_outputs(model, som, ids)
            pred[f"{name}_seed{seed}"] = score
        it3 = it3_dir / scaling / "som_cre_predictions.csv"
        if it3.is_file():
            pred = pred.merge(pd.read_csv(it3, dtype={"mouse_id": str})[["mouse_id", "unit_id", "p_sst", "prediction"]]
                              .rename(columns={"p_sst": "iter3_p_sst", "prediction": "iter3_prediction"}),
                              on=["mouse_id", "unit_id"], how="left")
        out = OUT / f"tau_{tau:g}" / scaling
        out.mkdir(parents=True, exist_ok=True)
        pred.to_csv(out / "som_cre_predictions.csv", index=False)
        score_cols = [c for c in pred.columns if "_seed" in c]

        def row(scope, g):
            r = {"scope": scope, "n_cells": len(g)}
            for c in score_cols:
                r[f"{c}_frac_SST"] = (g[c] > 0).mean()
                r[f"{c}_median_score"] = g[c].median()
            if "iter3_p_sst" in g:
                r["iter3_frac_p_sst_gt_0.5"] = (g["iter3_p_sst"] > 0.5).mean()
            return r
        summary = pd.DataFrame([row("all_som_mice", pred)] + [row(m, g) for m, g in pred.groupby("mouse_id")])
        summary.to_csv(out / "som_cre_summary.csv", index=False)
        pd.set_option("display.width", 250)
        print(f"\n=== tau {tau}, scaling {scaling}: share of SOM-Cre cells (all SST) called SST")
        print(summary[["scope", "n_cells"] + [c for c in summary.columns if "frac" in c]].round(3).to_string(index=False))
        del som
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["train", "predict"])
    p.add_argument("--model", choices=["inception", "resnet1d", "siamese"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tau", type=float, default=0.7)
    a = p.parse_args()
    train(a.model, a.seed) if a.mode == "train" else predict(a.tau)
