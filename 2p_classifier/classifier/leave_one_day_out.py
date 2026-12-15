"""Leave-one-day-out validation of the iteration-3 open-set classifier (cells only, 6 features).

All 5 mice are used. For each recording day d (1-3): the model is trained on the baseline runs of the other two days
and predicts every cell from the runs of day d. Features are computed per run exactly as in open_set_classifier.py;
scaling within mouse (median / IQR over the mouse's curated cells) uses only the runs of the data set it scales
(training days for the training set, day d for the test set), as each held-out mouse is scaled on its own data in LOMO.

The same cells (and labels) are in training and test, recorded on different days: this measures stability over days,
not generalization to new cells or mice (LOMO does that).

Metrics on labeled cells, from the binary call P(SST) > 0.5: AUROC, accuracy, balanced accuracy, precision and recall
of PV and SST; plus the open-set decisions (share committed to PV / SST and their accuracy).

Outputs (results/openSetClassifier/cells_only_reduced6/leave_one_day_out/):
  lodo_predictions_all_cells.csv   every curated cell x test day: P(SST), open-set prediction, ...
  metrics.csv                      per test day x scope (all mice, each mouse), plus mean over days and pooled

Usage (base env)
-----
    python classifier/leave_one_day_out.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path += [str(ROOT / "classifier"), str(ROOT / "preproc"), str(ROOT / "utils")]
from class_metrics import binary_metrics  # noqa: E402
from compare_signals import build_feature_table  # noqa: E402
from open_set_classifier import CLASSES, KEY, OpenSetClassifier, build_cell_data, load_cell_rois  # noqa: E402

OUT = ROOT / "results" / "openSetClassifier" / "cells_only_reduced6" / "leave_one_day_out"


def metrics_row(g: pd.DataFrame) -> dict:
    y = (g["cell_type"] == "SST").astype(int).values
    r = binary_metrics(y, g["p_sst"].values, 0.5)
    committed = g["prediction"].isin(CLASSES)
    r["frac_committed"] = committed.mean()
    r["acc_when_committed"] = (g.loc[committed, "prediction"] == g.loc[committed, "cell_type"]).mean()
    return r


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    per_run = build_feature_table(ROOT / "data", include_unlabeled=True)
    per_run = per_run.merge(load_cell_rois(ROOT / "data")[KEY], on=KEY)
    preds = []
    for day in sorted(per_run["day"].unique()):
        train = build_cell_data(per_run[per_run["day"] != day], "reduced6")
        test = build_cell_data(per_run[per_run["day"] == day], "reduced6")
        model = OpenSetClassifier().fit(train)
        p = model.predict(test).assign(test_day=day)
        preds.append(p)
        lab = p[p["cell_type"].isin(CLASSES)]
        r = metrics_row(lab)
        print(f"  [test day {day}] {len(lab)} labeled cells: AUROC {r['auroc']:.3f}  accuracy {r['accuracy']:.3f}  "
              f"PV P/R {r['precision_PV']:.3f}/{r['recall_PV']:.3f}  SST P/R {r['precision_SST']:.3f}/{r['recall_SST']:.3f}",
              flush=True)
    pred = pd.concat(preds, ignore_index=True)
    pred.to_csv(OUT / "lodo_predictions_all_cells.csv", index=False)

    lab = pred[pred["cell_type"].isin(CLASSES)]
    rows = []
    for day, g in lab.groupby("test_day"):
        rows.append({"test_day": day, "scope": "all_mice", **metrics_row(g)})
        rows += [{"test_day": day, "scope": m, **metrics_row(gm)} for m, gm in g.groupby("mouse_id")]
    met = pd.DataFrame(rows)
    num = met.columns.drop(["test_day", "scope"])
    mean = met.groupby("scope", as_index=False)[num].mean().assign(test_day="mean_over_days")
    pooled = [{"test_day": "pooled", "scope": "all_mice", **metrics_row(lab)}] + \
             [{"test_day": "pooled", "scope": m, **metrics_row(g)} for m, g in lab.groupby("mouse_id")]
    met = pd.concat([met, mean, pd.DataFrame(pooled)], ignore_index=True)
    met.insert(0, "model", "iteration3_6features")
    met.to_csv(OUT / "metrics.csv", index=False)
    pd.set_option("display.width", 250)
    print(met[met["scope"] == "all_mice"].round(3).to_string(index=False))
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
