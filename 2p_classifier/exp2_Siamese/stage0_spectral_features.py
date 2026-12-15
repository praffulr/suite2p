"""Stage 0: do spectral features add anything to the iteration-3 model? (no deep learning)

Per baseline run and cell, two sets of spectral features of the deconvolved trace (spks, z-scored per run):
  psd_*   relative log power (Welch, 64-frame segments ~ 4 s) in 5 bands: 0-0.5, 0.5-1, 1-2, 2-4, 4-Nyquist Hz
  coh_*   magnitude-squared coherence with the population trace (mean z-scored spks of the non-cell ROIs, the
          best reference for population coupling) in the same bands
They are added to the iteration-3 feature table and evaluated with the same leave-one-mouse-out pipeline
(within-mouse scaling, per-run logistic regression, calibration, conformal sets). Variants:
  iteration3          the 6 features (must reproduce the saved iteration-3 LOMO AUROC)
  +psd, +coh, +both   the 6 features plus the spectral ones
  spectral_only       the 10 spectral features alone

Outputs: exp2_Siamese/results/stage0/lomo_metrics.csv, spectral_per_run.csv (cache)

Usage
-----
    python exp2_Siamese/stage0_spectral_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import coherence, welch

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "classifier"), str(ROOT / "preproc")]
from compare_signals import build_feature_table  # noqa: E402
from open_set_classifier import (CLASSES, KEY, REDUCED6_FEATURES, CellData, OpenSetClassifier,  # noqa: E402
                                 evaluate, load_cell_rois, scale_within_mouse)

OUT_DIR = Path(__file__).resolve().parent / "results" / "stage0"
SAVED_LOMO = ROOT / "results" / "openSetClassifier" / "cells_only_reduced6" / "metrics_summary.csv"
BANDS = [(0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, np.inf)]
BAND_NAMES = ["0-0.5", "0.5-1", "1-2", "2-4", "4-nyq"]
PSD = [f"psd_{b}" for b in BAND_NAMES]
COH = [f"coh_{b}" for b in BAND_NAMES]


def spectral_table(base_dir: Path, cell_rois: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for folder in sorted(p for p in base_dir.iterdir() if (p / "processed.npy").is_file()):
        mouse = folder.name.split("_")[0]
        fs = float(np.load(folder / "ops.npy", allow_pickle=True).item()["fs"])
        n_rois = np.load(folder / "iscell.npy").shape[0]
        cells = np.sort(cell_rois.loc[cell_rois["mouse_id"] == mouse, "unit_id"].values)
        noncells = np.setdiff1d(np.arange(n_rois), cells)
        proc = np.load(folder / "processed.npy")
        spks = np.load(folder / "spks.npy", mmap_mode="r")
        print(f"[{folder.name}] {len(cells)} cells, {len(noncells)} non-cell ROIs")
        for s in proc[proc["is_baseline"]]:
            x = np.asarray(spks[:, int(s["frame_start"]):int(s["frame_end"])], np.float64)
            z = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
            pop = z[noncells].mean(0)
            f, p = welch(z[cells], fs=fs, nperseg=64, axis=-1)
            _, c = coherence(z[cells], pop[None, :], fs=fs, nperseg=64, axis=-1)
            rel = p / (p.sum(1, keepdims=True) + 1e-12)
            feats = {}
            for name, (lo, hi) in zip(BAND_NAMES, BANDS):
                band = (f >= lo) & (f < hi) if np.isfinite(hi) else (f >= lo)
                feats[f"psd_{name}"] = np.log(rel[:, band].sum(1) + 1e-9)
                feats[f"coh_{name}"] = c[:, band].mean(1)
            rows.append(pd.DataFrame({"mouse_id": mouse, "unit_id": cells, "day": int(s["day"]),
                                      "run_id": int(s["run_id"]), **feats}))
    return pd.concat(rows, ignore_index=True)


def cell_data(per_run: pd.DataFrame, cols: list[str]) -> CellData:
    """build_cell_data for an arbitrary feature list."""
    runs = scale_within_mouse(per_run, cols)
    cells = runs.groupby(KEY + ["cell_type", "suite2p_prob"], as_index=False)[cols].median()
    return CellData(runs, cells, cols)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = ROOT / "data"
    cell_rois = load_cell_rois(base)
    per_run = build_feature_table(base, include_unlabeled=True).merge(cell_rois[KEY], on=KEY)
    cache = OUT_DIR / "spectral_per_run.csv"
    if cache.is_file():
        spec = pd.read_csv(cache, dtype={"mouse_id": str})
    else:
        spec = spectral_table(base, cell_rois)
        spec.to_csv(cache, index=False)
    per_run = per_run.merge(spec, on=KEY + ["day", "run_id"], how="left", validate="one_to_one")
    assert per_run[PSD + COH].notna().all().all()

    variants = {"iteration3": REDUCED6_FEATURES, "+psd": REDUCED6_FEATURES + PSD, "+coh": REDUCED6_FEATURES + COH,
                "+both": REDUCED6_FEATURES + PSD + COH, "spectral_only": PSD + COH}
    rows = []
    for name, cols in variants.items():
        data = cell_data(per_run, list(cols))
        mice = data.cells["mouse_id"].values
        pred = pd.concat([OpenSetClassifier().fit(data.subset(mice != m)).predict(data.subset(mice == m))
                          for m in np.unique(mice)], ignore_index=True)
        pred = pred[pred["cell_type"].isin(CLASSES)]
        pred.assign(variant=name).to_csv(OUT_DIR / f"lomo_predictions_{name}.csv", index=False)
        rows.append({"variant": name, "scope": "pooled", **evaluate(pred)})
        rows += [{"variant": name, "scope": m, **evaluate(g)} for m, g in pred.groupby("mouse_id")]
        print(f"  {name:<14} pooled AUROC {rows[-6]['auroc']:.3f}  balanced acc {rows[-6]['balanced_acc']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "lomo_metrics.csv", index=False)

    saved = pd.read_csv(SAVED_LOMO, dtype={"scope": str}).set_index("scope")
    cur = res[res["variant"] == "iteration3"].set_index("scope").rename(index={"pooled": "all_mice"})
    print(f"\niteration3 vs saved LOMO AUROC, max |diff| = {(cur['auroc'] - saved.loc[cur.index, 'auroc']).abs().max():.2e}")
    per_mouse = res[res["scope"] != "pooled"]
    summary = res[res["scope"] == "pooled"].set_index("variant")[["auroc", "balanced_acc", "brier", "frac_committed"]]
    summary["auroc_mean_over_mice"] = per_mouse.groupby("variant")["auroc"].mean()
    summary["auroc_mean_without_5882"] = per_mouse[per_mouse["scope"] != "5882"].groupby("variant")["auroc"].mean()
    pd.set_option("display.width", 220)
    print(summary.round(3).to_string())
    print(per_mouse.pivot(index="variant", columns="scope", values="auroc").round(3).to_string())


if __name__ == "__main__":
    main()
