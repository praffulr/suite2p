"""Test the iteration-3 PV / SST model (6 features, trained on all 5 mice) on SOM-Cre mice.

In a SOM-Cre mouse every GCaMP-expressing cell is SST, so every curated cell is a known SST cell. This is an
external test: other mice, another year, and a different recording setup.

Per mouse, the familiar-environment baseline days of the First20dPeriod recording are used: the days before the
first novel environment in the recording protocol (Linear2Aak only, 20-30 runs per day). Features are computed
exactly as for training: per run over all ROIs of the field of view (both planes for 2-plane mice), then
restricted to iscell cells and scaled within mouse.

The SOM recordings were processed without spike deconvolution (ops spikedetect=False, spks.npy all zeros), so spks
are recomputed here with suite2p's own deconvolution (maximin baseline + OASIS, the training mice's settings) on the
baseline frames of each plane. Nothing on the data disk is changed. --tau sets the indicator decay: 0.7 s as for the
training mice (default), or the 2.0 s set in the SOM recordings' ops.

Scaling (--scaling, default both): the model is trained on features scaled within each mouse (median / IQR over
the mouse's own cells). The SOM-Cre features are scaled in two ways; the model is the same in both:
  within_mouse         the SOM-Cre mouse's own cells (the model as designed; biased against it in an all-SST mouse)
  training_reference   the training mice's median and IQR / 1.349, averaged over the 5 mice (diagnostic)

Outputs (results/openSetClassifier/cells_only_reduced6/som_cre_test/tau_<tau>/):
  som_features_per_run.csv            cached raw per-run features of the SOM cells
  feature_shift.csv                   raw (unscaled) feature medians: training SST / PV cells vs SOM cells
  training_reference_scaling.csv      the reference median and robust SD per feature
  <scaling>/som_cre_predictions.csv   one row per SOM cell: prediction, P(SST), confidence measures
  <scaling>/som_cre_summary.csv       per mouse and pooled: fraction called SST, open-set decisions
  <scaling>/cell_features_scaled.csv  scaled per-cell features of the training cells and the SOM cells (for plots)

Usage
-----
    python classifier/test_som_cre.py
    python classifier/test_som_cre.py --tau 2.0
    python classifier/test_som_cre.py --scaling within_mouse
    python classifier/test_som_cre.py --som-dir "/media/pravuri/HDD Classifier DG1/SOM/SOM_longterm/First20dPeriod"
"""

from __future__ import annotations

import argparse
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import List

import importlib
import types

import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "preproc"))
from compare_signals import build_feature_table, run_features  # noqa: E402
from open_set_classifier import (CLASSES, KEY, REDUCED6_FEATURES, CellData, OpenSetClassifier,  # noqa: E402
                                 _cell_scores, build_cell_data, load_cell_rois)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOM_DIR = Path("/media/pravuri/HDD Classifier DG1/SOM/SOM_longterm/First20dPeriod")
DEFAULT_OUT_DIR = ROOT / "results" / "openSetClassifier" / "cells_only_reduced6" / "som_cre_test"
SAVED_FINAL = ROOT / "results" / "openSetClassifier" / "cells_only_reduced6" / "final_model_predictions.csv"
FAMILIAR_ENV = "Linear2Aak"
SCALINGS = ("within_mouse", "training_reference")


# ==============================================================================
# SOM-Cre data
# ==============================================================================

def _load_dcnv():
    """suite2p.extraction.dcnv without importing the suite2p package (its __init__ needs the full pipeline)."""
    pkg = ROOT.parent / "suite2p"
    for name, path in (("suite2p", pkg), ("suite2p.extraction", pkg / "extraction")):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(path)]
            sys.modules[name] = mod
    return importlib.import_module("suite2p.extraction.dcnv")


def deconvolve(F: np.ndarray, Fneu: np.ndarray, ops: dict, tau: float) -> np.ndarray:
    """suite2p spike deconvolution of F - neucoeff * Fneu, as in the suite2p pipeline."""
    dcnv = _load_dcnv()
    dF = (F - float(ops.get("neucoeff", 0.7)) * Fneu).astype(np.float32)
    dF = dcnv.preprocess(dF, ops["baseline"], ops["win_baseline"], ops["sig_baseline"], ops["fs"],
                         ops["prctile_baseline"], batch_size=1000, device=torch.device("cpu"))
    return dcnv.oasis(dF, 1000, tau, ops["fs"])

def _protocol_rows(xlsx: Path) -> List[List[str]]:
    """Rows of the first sheet of a recording protocol (read from the xlsx XML; no openpyxl needed)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    z = zipfile.ZipFile(xlsx)
    shared = ["".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t"))
              for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)]
    rows = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{{{ns['m']}}}row"):
        vals = [shared[int(c.find("m:v", ns).text)] if c.get("t") == "s" else c.find("m:v", ns).text
                for c in row.findall("m:c", ns) if c.find("m:v", ns) is not None]
        rows.append(vals)
    return rows


def baseline_dates(xlsx: Path) -> List[str]:
    """Dates before the first day with a novel environment (familiar environment only)."""
    env = defaultdict(set)
    for r in _protocol_rows(xlsx):
        if len(r) >= 2 and r[0].isdigit():
            env[r[0]].add(r[1])
    first_novel = min(d for d, e in env.items() if e != {FAMILIAR_ENV})
    return sorted(d for d in env if d < first_novel)


def som_feature_table(rec_dir: Path, tau: float) -> pd.DataFrame:
    """Per-run features of the iscell cells of one SOM-Cre recording, on its baseline days."""
    mouse = "SOM" + rec_dir.name.split("_")[-3]
    dates = baseline_dates(next(rec_dir.glob("*Protocoll.xlsx")))
    planes = sorted(rec_dir.glob("suite2p/plane*"))
    ops = np.load(planes[0] / "ops.npy", allow_pickle=True).item()
    neucoeff, fs = float(ops.get("neucoeff", 0.7)), float(ops["fs"])
    stems = [Path(str(f).replace("\\", "/")).stem for f in ops["filelist"]]
    bounds = np.concatenate([[0], np.cumsum(ops["nframes_per_folder"])])

    # Baseline runs only, concatenated in recording order (suite2p also deconvolves across run boundaries)
    runs = [(i, s) for i, s in enumerate(stems) if s.split("_")[0] in dates]
    slices = [slice(int(bounds[i]), int(bounds[i + 1])) for i, _ in runs]
    offsets = np.concatenate([[0], np.cumsum([sl.stop - sl.start for sl in slices])])

    # All planes' ROIs side by side, as in the combined training recording (population coupling over the FOV)
    F, Fneu, spks, iscell, plane, unit_in_plane = [], [], [], [], [], []
    for k, p in enumerate(planes):
        f = np.concatenate([np.asarray(np.load(p / "F.npy", mmap_mode="r")[:, sl], np.float32) for sl in slices], axis=1)
        fn = np.concatenate([np.asarray(np.load(p / "Fneu.npy", mmap_mode="r")[:, sl], np.float32) for sl in slices], axis=1)
        F.append(f)
        Fneu.append(fn)
        spks.append(deconvolve(f, fn, ops, tau))
        isc = np.load(p / "iscell.npy")
        iscell.append(isc)
        plane.append(np.full(len(isc), k))
        unit_in_plane.append(np.arange(len(isc)))
    F, Fneu, spks = (np.concatenate(x).astype(np.float64) for x in (F, Fneu, spks))
    iscell, plane, unit_in_plane = (np.concatenate(x) for x in (iscell, plane, unit_in_plane))
    cells = np.where(iscell[:, 0] > 0.5)[0]
    print(f"[{mouse}] {len(planes)} plane(s), fs={fs:.2f}, deconvolved with tau={tau}, {len(iscell)} ROIs, "
          f"{len(cells)} cells, {len(runs)} baseline runs on {dates}")

    rows = []
    for (_, stem), a, b in zip(runs, offsets[:-1], offsets[1:]):
        feats = run_features(F[:, a:b], Fneu[:, a:b], spks[:, a:b], cells, neucoeff, fs)
        for j, u in enumerate(cells):
            row = {"mouse_id": mouse, "unit_id": int(u), "cell_type": "SST", "suite2p_prob": float(iscell[u, 1]),
                   "plane": int(plane[u]), "unit_in_plane": int(unit_in_plane[u]),
                   "day": dates.index(stem.split("_")[0]) + 1, "run_id": int(stem.split("_")[-1]),
                   "n_frames": int(b - a)}
            for sig, fd in feats.items():
                for k, v in fd.items():
                    row[f"{sig}__{k}"] = float(v[j])
            rows.append(row)
    return pd.DataFrame(rows)


# ==============================================================================
# Scaling against the training mice
# ==============================================================================

def training_reference(train_runs: pd.DataFrame, cols: List[str]) -> tuple[pd.Series, pd.Series]:
    """Per-feature median and robust SD (IQR / 1.349) of each training mouse, averaged over the training mice."""
    g = train_runs.groupby("mouse_id")[cols]
    return g.median().mean(), ((g.quantile(0.75) - g.quantile(0.25)) / 1.349).mean()


def scale_to_reference(runs: pd.DataFrame, cols: List[str], median: pd.Series, sd: pd.Series,
                       clip: float = 10.0) -> CellData:
    """scale_within_mouse's formula with a fixed reference in place of the mouse's own median / IQR, then the
    per-cell median over runs, as in build_cell_data."""
    df = runs.copy()
    df[cols] = ((df[cols] - median) / (sd + 1e-9)).clip(-clip, clip)
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    cells = df.groupby(KEY + ["cell_type", "suite2p_prob"], as_index=False)[cols].median()
    return CellData(df.reset_index(drop=True), cells, list(cols))


# ==============================================================================
# Main
# ==============================================================================

def confidence_score(pred: pd.DataFrame) -> pd.Series:
    """P(call) - 1.96 * sqrt(sd_runs^2 + sd_models^2), as in utils/select_review_candidates.py."""
    p_call = np.maximum(pred["p_sst"], pred["p_pv"])
    sd_runs = (pred["p_sst_ci_high"] - pred["p_sst_ci_low"]) / 3.92
    return p_call - 1.96 * np.sqrt(sd_runs ** 2 + pred["p_sst_model_std"] ** 2)


def summarize(pred: pd.DataFrame) -> pd.DataFrame:
    def _row(scope, g):
        return {"scope": scope, "n_cells": len(g),
                "frac_p_sst_gt_0.5": (g["p_sst"] > 0.5).mean(), "median_p_sst": g["p_sst"].median(),
                **{f"frac_{k}": (g["prediction"] == k).mean() for k in ("SST", "PV", "Unsure", "Other")},
                "frac_sst_among_committed": (g["prediction"] == "SST").sum() / max(g["prediction"].isin(CLASSES).sum(), 1),
                "median_novelty": g["novelty"].median(), "frac_novel": g["is_novel"].mean()}
    return pd.DataFrame([_row("all_som_mice", pred)] + [_row(m, g) for m, g in pred.groupby("mouse_id")])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", default=str(ROOT / "data"), help="Training mice")
    parser.add_argument("--som-dir", default=str(DEFAULT_SOM_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--tau", type=float, default=0.7, help="Indicator decay (s) for deconvolving the SOM recordings")
    parser.add_argument("--scaling", nargs="+", choices=SCALINGS, default=list(SCALINGS))
    args = parser.parse_args()
    out_dir = Path(args.out_dir) / f"tau_{args.tau:g}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Training data, exactly as open_set_classifier.py --rois cells --feature-set reduced6
    train_runs = build_feature_table(Path(args.base_dir), include_unlabeled=True)
    train_runs = train_runs.merge(load_cell_rois(Path(args.base_dir))[KEY], on=KEY)
    train = build_cell_data(train_runs, "reduced6")
    assert train.cols == REDUCED6_FEATURES, train.cols

    som_cache = out_dir / "som_features_per_run.csv"
    if som_cache.is_file():
        som_runs = pd.read_csv(som_cache, dtype={"mouse_id": str})
    else:
        som_runs = pd.concat([som_feature_table(d, args.tau) for d in sorted(Path(args.som_dir).glob("*_DG_data"))],
                             ignore_index=True)
        som_runs.to_csv(som_cache, index=False)
    som_runs = som_runs[som_runs["mouse_id"] != "SOM2311"]  # 2311 excluded from validations (7.74 Hz)

    # Final model on all 5 training mice, plus the 5 leave-one-mouse-out models for the across-model spread
    final = OpenSetClassifier().fit(train)
    train_mice = train.cells["mouse_id"].values
    lomo_models = [OpenSetClassifier().fit(train.subset(train_mice != m)) for m in np.unique(train_mice)]

    # Sanity check: the refit model reproduces the saved iteration-3 predictions
    saved = pd.read_csv(SAVED_FINAL, dtype={"mouse_id": str})
    check = final.predict(train)[KEY + ["p_sst"]].merge(saved[KEY + ["p_sst"]], on=KEY, suffixes=("", "_saved"))
    max_diff = (check["p_sst"] - check["p_sst_saved"]).abs().max()
    print(f"\nRefit vs saved iteration-3 P(SST) on {len(check)} training cells: max |diff| = {max_diff:.2e}")

    median, sd = training_reference(train_runs, train.cols)
    pd.DataFrame({"median": median, "robust_sd": sd}).to_csv(out_dir / "training_reference_scaling.csv")
    som_data = {
        "within_mouse": lambda: build_cell_data(som_runs[train_runs.columns], "reduced6"),
        "training_reference": lambda: scale_to_reference(som_runs, train.cols, median, sd),
    }
    locations = som_runs.groupby(KEY)[["plane", "unit_in_plane"]].first().reset_index()

    pd.set_option("display.width", 250)
    for scaling in args.scaling:
        som = som_data[scaling]()
        assert som.cols == train.cols, som.cols
        sub_dir = out_dir / scaling
        sub_dir.mkdir(exist_ok=True)

        pred = final.predict(som).assign(novelty_threshold=final.novelty_threshold, scaling=scaling)
        lomo_p = np.array([[m._calibrate(np.array([s.mean()]))[0] for s in _cell_scores(m.clf, som).values()]
                           for m in lomo_models])
        spread = pd.DataFrame(list(_cell_scores(final.clf, som).keys()), columns=KEY).assign(p_sst_model_std=lomo_p.std(0))
        pred = pred.merge(spread, on=KEY)
        pred["confidence_score"] = confidence_score(pred)
        pred = pred.merge(locations, on=KEY)

        cols = KEY + ["plane", "unit_in_plane", "prediction", "p_sst", "p_sst_ci_low", "p_sst_ci_high",
                      "confidence_score", "conformal_set", "run_agreement", "novelty", "novelty_threshold", "is_novel",
                      "p_sst_model_std", "suite2p_prob", "n_runs", "scaling"]
        pred[cols].sort_values(KEY).to_csv(sub_dir / "som_cre_predictions.csv", index=False)
        summary = summarize(pred)
        summary.to_csv(sub_dir / "som_cre_summary.csv", index=False)
        pd.concat([train.cells.assign(dataset="training"), som.cells.assign(dataset="SOM-Cre")], ignore_index=True) \
            .to_csv(sub_dir / "cell_features_scaled.csv", index=False)

        print(f"\n=== SOM-Cre cells (all true SST), scaling: {scaling}")
        print(summary.round(3).to_string(index=False))
        print(pd.crosstab(pred["mouse_id"], pred["prediction"], margins=True).to_string())

    # Raw feature medians: is the SOM recording in the same range as the training cells?
    raw = pd.concat([train_runs.assign(group=train_runs["cell_type"].map({"PV": "train PV", "SST": "train SST"})),
                     som_runs.assign(group="SOM-Cre")])
    shift = raw.dropna(subset=["group"]).groupby(["group", "mouse_id", "unit_id"])[REDUCED6_FEATURES].median() \
        .groupby("group").median().T
    shift.to_csv(out_dir / "feature_shift.csv")
    print("\nRaw feature medians (per-cell medians over runs):")
    print(shift.round(3).to_string())
    print(f"\nSaved outputs to {out_dir}")


if __name__ == "__main__":
    main()
