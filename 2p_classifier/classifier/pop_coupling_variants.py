"""Leave-one-mouse-out comparison of reference populations for spks population coupling (iteration 3, 6 features).

The current feature correlates each cell's z-scored spks with the leave-self-out mean over ALL suite2p ROIs of the
field of view. Variants change only that reference population; every other feature and setting is iteration 3:

  all_rois   every ROI (current model)
  cells      curated cells only (load_cell_rois: iscell_all + labeled units; 6878: suite2p prob > 0.5 + labeled)
  noncells   ROIs that are not cells (neuropil, dendrites, fragments)
  labeled    labeled PV / SST cells only (needs labels, so not usable on a new mouse; comparison only)
  none       population coupling dropped (5 features)

Outputs (results/openSetClassifier/pop_coupling_variants/): lomo_metrics.csv (pooled and per held-out mouse) and
pop_coupling_per_run.csv (cached variant features).

Usage
-----
    python classifier/pop_coupling_variants.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent / "preproc"))
from compare_signals import _row_corr, build_feature_table, load_labels  # noqa: E402
from open_set_classifier import (CLASSES, KEY, REDUCED6_FEATURES, OpenSetClassifier, build_cell_data,  # noqa: E402
                                 evaluate, load_cell_rois)

ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "data"
OUT_DIR = ROOT / "results" / "openSetClassifier" / "pop_coupling_variants"
SAVED_LOMO = ROOT / "results" / "openSetClassifier" / "cells_only_reduced6" / "metrics_summary.csv"
POP = "spks__pop_coupling"
REFERENCES = ("cells", "noncells", "labeled")


def coupling(z: np.ndarray, units: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Correlation of each unit with the mean z-scored trace of the reference ROIs, leaving the unit itself out."""
    in_ref = np.isin(units, ref)
    total = z[ref].sum(0, keepdims=True)
    n = len(ref) - in_ref.astype(int)                            # reference size per unit after leaving self out
    pop = (total - z[units] * in_ref[:, None]) / n[:, None]
    return _row_corr(z[units], pop)


def pop_coupling_table(base_dir: Path, cell_rois: pd.DataFrame) -> pd.DataFrame:
    """Per-run spks population coupling of every cell, for each reference population."""
    rows = []
    for folder in sorted(p for p in base_dir.iterdir() if (p / "processed.npy").is_file()):
        mouse = folder.name.split("_")[0]
        n_rois = np.load(folder / "iscell.npy").shape[0]
        cells = np.sort(cell_rois.loc[cell_rois["mouse_id"] == mouse, "unit_id"].values)
        refs: Dict[str, np.ndarray] = {
            "cells": cells,
            "noncells": np.setdiff1d(np.arange(n_rois), cells),
            "labeled": np.array(sorted(load_labels(folder))),
        }
        proc = np.load(folder / "processed.npy")
        spks = np.load(folder / "spks.npy", mmap_mode="r")
        print(f"[{folder.name}] {len(cells)} cells, references: " + ", ".join(f"{k} {len(v)}" for k, v in refs.items()))
        for sess in proc[proc["is_baseline"]]:
            x = np.asarray(spks[:, int(sess["frame_start"]):int(sess["frame_end"])], dtype=np.float64)
            z = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
            feats = {k: coupling(z, cells, ref) for k, ref in refs.items()}
            rows.append(pd.DataFrame({"mouse_id": mouse, "unit_id": cells, "day": int(sess["day"]),
                                      "run_id": int(sess["run_id"]), **{f"pop__{k}": v for k, v in feats.items()}}))
    return pd.concat(rows, ignore_index=True)


def lomo(per_run: pd.DataFrame) -> pd.DataFrame:
    """Outer leave-one-mouse-out predictions on labeled cells, as in open_set_classifier.run."""
    data = build_cell_data(per_run, "reduced6")
    mice = data.cells["mouse_id"].values
    preds = [OpenSetClassifier().fit(data.subset(mice != m)).predict(data.subset(mice == m)) for m in np.unique(mice)]
    pred = pd.concat(preds, ignore_index=True)
    return pred[pred["cell_type"].isin(CLASSES)]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cell_rois = load_cell_rois(BASE_DIR)
    per_run = build_feature_table(BASE_DIR, include_unlabeled=True).merge(cell_rois[KEY], on=KEY)

    cache = OUT_DIR / "pop_coupling_per_run.csv"
    if cache.is_file():
        pop = pd.read_csv(cache, dtype={"mouse_id": str})
    else:
        pop = pop_coupling_table(BASE_DIR, cell_rois)
        pop.to_csv(cache, index=False)
    per_run = per_run.merge(pop, on=KEY + ["day", "run_id"], how="left", validate="one_to_one")
    assert per_run[[f"pop__{k}" for k in REFERENCES]].notna().all().all()

    import open_set_classifier as osc
    rows = []
    for variant in ("all_rois",) + REFERENCES + ("none",):
        df = per_run.copy()
        if variant in REFERENCES:
            df[POP] = df[f"pop__{variant}"]
        osc.REDUCED6_FEATURES = [c for c in REDUCED6_FEATURES if not (variant == "none" and c == POP)]
        pred = lomo(df)
        osc.REDUCED6_FEATURES = list(REDUCED6_FEATURES)
        rows.append({"variant": variant, "scope": "pooled", **evaluate(pred)})
        rows += [{"variant": variant, "scope": m, **evaluate(g)} for m, g in pred.groupby("mouse_id")]
        print(f"  {variant:<9} pooled AUROC {rows[-6]['auroc']:.3f}  balanced acc {rows[-6]['balanced_acc']:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "lomo_metrics.csv", index=False)

    # Sanity check: the current variant reproduces the saved iteration-3 LOMO metrics
    saved = pd.read_csv(SAVED_LOMO, dtype={"scope": str}).set_index("scope")
    cur = res[res["variant"] == "all_rois"].set_index("scope").rename(index={"pooled": "all_mice"})
    print(f"\nall_rois vs saved iteration-3 LOMO AUROC, max |diff| = {(cur['auroc'] - saved.loc[cur.index, 'auroc']).abs().max():.2e}")

    per_mouse = res[res["scope"] != "pooled"]
    summary = res[res["scope"] == "pooled"].set_index("variant")[
        ["auroc", "balanced_acc", "brier", "frac_committed", "acc_when_committed", "frac_called_other"]]
    summary["auroc_mean_over_mice"] = per_mouse.groupby("variant")["auroc"].mean()
    summary["auroc_mean_without_5882"] = per_mouse[per_mouse["scope"] != "5882"].groupby("variant")["auroc"].mean()
    pd.set_option("display.width", 250)
    print("\nPooled LOMO metrics on labeled cells:")
    print(summary.round(3).to_string())
    print("\nAUROC per held-out mouse:")
    print(per_mouse.pivot(index="variant", columns="scope", values="auroc").round(3).to_string())
    print(f"\nSaved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
