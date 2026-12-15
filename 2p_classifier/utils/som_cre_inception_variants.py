"""External SOM-Cre test of the InceptionTime variants, each trained once on all 5 training mice (179 labeled cells).

Variants (seed 0, LOMO training settings: 1500 steps, the same augmentation, frames per batch constant):
  w256         4 channels, 256-frame windows, kernels 39/19/9  (= results/som_cre_networks/models/inception_seed0.pt)
  w128         4 channels, 128-frame windows, kernels 19/9/5
  w64          4 channels,  64-frame windows, kernels 9/5/3
  w256_no_pop  3 channels (spks, dff, neu), 256-frame windows

Scoring of each SOM-Cre cell (exp3_CNN/whole_run_inference.py): mean logit over non-overlapping windows ("windows"),
and each whole baseline run as one input, mean over runs ("whole_run"). Logit > 0 = SST; every SOM-Cre cell is SST.

Open-set wrapper on w256 (exp3_CNN/open_set_inception.py): Platt calibration and class-conditional conformal sets
(alpha = 0.1) fitted on the out-of-fold LOMO logits of the 179 training cells (seed-0 fold models with the same
settings; analogous to iteration 3's final model, which is calibrated on inner-LOMO scores). Novelty: Mahalanobis
distance of the mean embedding to the all-mice model's training cells, 95% in-sample threshold, on the raw embedding
and on the mouse-centered embedding (each mouse minus its own mean embedding; for an all-SST mouse this centers on
SST, the same bias as iteration 3's within-mouse scaling).

Scalings of the SOM-Cre channels (utils/som_cre_windows.py): within_mouse (each SOM mouse's own scale, as the model
is used on any new mouse) and training_reference (the mean scale of the training mice). tau = 0.7 s.

Reference: the SST recall of each variant on the 109 SST cells of the training mice under LOMO (same seed).

Outputs (results/som_cre_networks/inception_variants/):
  models/<variant>_seed0.pt
  tau_0.7/<scaling>/predictions.csv   per SOM-Cre cell: logit per variant x scoring, open-set columns, iteration 3
  tau_0.7/summary.csv                 per scaling x variant x scoring x scope (all mice, each mouse)
  tau_0.7/open_set_summary.csv        decisions of the open-set wrapper, same layout as iteration 3's som_cre_summary

Usage (gpu_env)
-----
    python utils/som_cre_inception_variants.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path += [str(ROOT / "utils"), str(ROOT / "exp3_CNN"), str(ROOT / "classifier"), str(ROOT / "preproc")]
from lomo_torch import DEV, WindowData, train_classifier  # noqa: E402
from models import make_model  # noqa: E402
from open_set_classifier import Novelty  # noqa: E402
from open_set_inception import Calibrated, center_by_mouse, decide, fold_outputs  # noqa: E402
from signal_windows import CHANNELS  # noqa: E402
from som_cre_windows import load_som  # noqa: E402
from whole_run_inference import score_cells  # noqa: E402

OUT = ROOT / "results" / "som_cre_networks" / "inception_variants"
EXP3 = ROOT / "exp3_CNN" / "results"
TAU = 0.7
VARIANTS = {  # name: channels, window, kernels, batch, LOMO predictions for the training-mouse SST recall
    "w256": (CHANNELS, 256, None, 128, EXP3 / "inception_occlusion" / "scoring_predictions.csv"),
    "w128": (CHANNELS, 128, (19, 9, 5), 256, EXP3 / "inception_w128" / "scoring_predictions.csv"),
    "w64": (CHANNELS, 64, (9, 5, 3), 512, EXP3 / "inception_w64" / "scoring_predictions.csv"),
    "w256_no_pop": (("spks", "dff", "neu"), 256, None, 128, EXP3 / "inception_no_pop" / "lomo_predictions.csv"),
}


class SomData(WindowData):
    def __init__(self, X, cells, run_cell, run_start, run_len, channels, window):
        self.X = torch.from_numpy(np.ascontiguousarray(X[[CHANNELS.index(c) for c in channels]])).to(DEV)
        self.cells, self.run_cell, self.run_start, self.run_len = cells, run_cell, run_start, run_len
        self.mouse = cells["mouse_id"].values
        self.window = window
        self.offs = torch.arange(window, device=DEV)


def get_model(name: str):
    channels, window, kernels, batch, _ = VARIANTS[name]
    path = OUT / "models" / f"{name}_seed0.pt"
    if not path.is_file():
        old = ROOT / "results" / "som_cre_networks" / "models" / "inception_seed0.pt"
        if name == "w256" and old.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(old, path)
        else:
            data = WindowData(channels, window)
            torch.manual_seed(0)
            model = make_model("inception", len(channels), kernels).to(DEV)
            losses = train_classifier(model, data, np.arange(len(data.cells)), 1500, 0, batch=batch)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), path)
            print(f"[{name}] trained on all 179 cells, final loss {np.mean(losses[-50:]):.3f}", flush=True)
    model = make_model("inception", len(channels), kernels).to(DEV)
    model.load_state_dict(torch.load(path, map_location=DEV))
    return model.eval()


def training_sst_recall(name: str) -> dict:
    p = pd.read_csv(VARIANTS[name][4], dtype={"mouse_id": str})
    out = {}
    for rule, label in (("windows_mean", "windows"), ("run_mean", "whole_run")):
        g = p[p["rule"] == rule] if "rule" in p else (p if label == "windows" else None)
        if g is not None:
            out[label] = (g.loc[g["y"] == 1, "logit"] > 0).mean()
    return out


def main() -> None:
    out_dir = OUT / f"tau_{TAU:g}"
    models = {name: get_model(name) for name in VARIANTS}

    # open-set components of w256: calibration on LOMO out-of-fold logits, novelty on the all-mice model's embedding
    lomo = pd.read_csv(EXP3 / "inception_open_set" / "cell_predictions.csv")
    cal = Calibrated(lomo["score"].values, (lomo["cell_type"] == "SST").astype(int).values)
    train_data = WindowData(CHANNELS)
    tr = fold_outputs(models["w256"], train_data, np.arange(len(train_data.cells)))
    nov_raw = Novelty().fit(tr["emb"], train_data.y)
    thr_raw = float(np.quantile(nov_raw.score(tr["emb"]), 0.95))
    tr_c = center_by_mouse(tr["emb"], train_data.mouse)
    nov_cen = Novelty().fit(tr_c, train_data.y)
    thr_cen = float(np.quantile(nov_cen.score(tr_c), 0.95))
    print(f"open set: q_PV={cal.q[0]:.3f} q_SST={cal.q[1]:.3f}  novelty thresholds raw {thr_raw:.2f}, "
          f"mouse-centered {thr_cen:.2f}", flush=True)
    del train_data

    rows, os_rows = [], []
    for scaling in ("within_mouse", "training_reference"):
        X, cells, run_cell, run_start, run_len = load_som(TAU, scaling)
        pred = cells.copy()
        ids = np.arange(len(cells))
        for name, model in models.items():
            channels, window = VARIANTS[name][:2]
            som = SomData(X, cells, run_cell, run_start, run_len, channels, window)
            s, _ = score_cells(model, som, ids, window)
            pred[f"{name}_windows"] = s["windows_mean"]
            pred[f"{name}_whole_run"] = s["run_mean"]
            if name == "w256":
                o = fold_outputs(model, som, ids)
                pred["os_p_sst"] = cal.p(o["logit"])
                in_pv, in_sst = pred["os_p_sst"] <= cal.q[0], (1 - pred["os_p_sst"]) <= cal.q[1]
                pred["os_conformal_set"] = np.select([in_pv & in_sst, in_pv, in_sst], ["{PV,SST}", "{PV}", "{SST}"],
                                                     default="{}")
                pred["os_novelty_raw"] = nov_raw.score(o["emb"])
                pred["os_novelty_centered"] = nov_cen.score(center_by_mouse(o["emb"], som.mouse))
                pred["os_pred_no_novelty"] = decide(pred["os_conformal_set"], pd.Series(False, index=pred.index))
                pred["os_pred_raw"] = decide(pred["os_conformal_set"], pred["os_novelty_raw"] > thr_raw)
                pred["os_pred_centered"] = decide(pred["os_conformal_set"], pred["os_novelty_centered"] > thr_cen)
            del som
            torch.cuda.empty_cache()
        it3 = (ROOT / "results" / "openSetClassifier" / "cells_only_reduced6" / "som_cre_test" / f"tau_{TAU:g}" /
               scaling / "som_cre_predictions.csv")
        pred = pred.merge(pd.read_csv(it3, dtype={"mouse_id": str})[["mouse_id", "unit_id", "p_sst", "prediction"]]
                          .rename(columns={"p_sst": "iter3_p_sst", "prediction": "iter3_prediction"}),
                          on=["mouse_id", "unit_id"], how="left")
        (out_dir / scaling).mkdir(parents=True, exist_ok=True)
        pred.to_csv(out_dir / scaling / "predictions.csv", index=False)

        groups = [("all_som_mice", pred)] + list(pred.groupby("mouse_id"))
        for name in VARIANTS:
            ref = training_sst_recall(name)
            for scoring in ("windows", "whole_run"):
                col = f"{name}_{scoring}"
                for scope, g in groups:
                    rows.append({"scaling": scaling, "variant": name, "scoring": scoring, "scope": scope,
                                 "n_cells": len(g), "frac_called_SST": (g[col] > 0).mean(),
                                 "median_logit": g[col].median(),
                                 "training_mice_SST_recall_lomo": ref.get(scoring, np.nan)})
        for scope, g in groups:
            r = {"scaling": scaling, "scope": scope, "n_cells": len(g),
                 "frac_p_sst_gt_0.5": (g["os_p_sst"] > 0.5).mean(), "median_p_sst": g["os_p_sst"].median(),
                 "conformal_coverage_SST": g["os_conformal_set"].str.contains("SST").mean(),
                 "brier": ((1 - g["os_p_sst"]) ** 2).mean(),
                 "log_loss": -np.log(np.clip(g["os_p_sst"], 1e-6, 1)).mean()}
            for v in ("no_novelty", "raw", "centered"):
                d = g[f"os_pred_{v}"]
                for k in ("SST", "PV", "Unsure", "Other"):
                    r[f"{v}_frac_{k}"] = (d == k).mean()
                firm = d.isin(["PV", "SST"])
                r[f"{v}_frac_sst_among_committed"] = (d[firm] == "SST").mean() if firm.any() else np.nan
            r["iter3_frac_p_sst_gt_0.5"] = (g["iter3_p_sst"] > 0.5).mean()
            for k in ("SST", "PV", "Unsure", "Other"):
                r[f"iter3_frac_{k}"] = (g["iter3_prediction"] == k).mean()
            os_rows.append(r)

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    os_summary = pd.DataFrame(os_rows)
    os_summary.to_csv(out_dir / "open_set_summary.csv", index=False)
    pd.set_option("display.width", 250)
    wide = summary.pivot_table(index=["scaling", "variant", "scoring", "training_mice_SST_recall_lomo"],
                               columns="scope", values="frac_called_SST", sort=False).round(3)
    print("\nShare of SOM-Cre cells (all SST) called SST:")
    print(wide.to_string())
    print("\nOpen-set wrapper (w256):")
    print(os_summary.set_index(["scaling", "scope"]).T.round(3).to_string())


if __name__ == "__main__":
    main()
