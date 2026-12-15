"""Where is the activity in the baseline runs, and does restricting to active periods help separate PV from SST?

Read-only analysis of the 5 training mice (baseline runs, curated cells; no model training). Prints:
  1. population state: share of frames / events in the high-activity state (top 25% of the fraction of active cells)
  2. population activity by position within a run and by day
  3. per cell: share of its spks in its busiest 20% of 10 s windows, and how much those windows overlap with other
     cells' busiest windows (chance = 0.20)
  4. within-mouse PV vs SST AUROC of event rate and population coupling computed on high-activity frames,
     low-activity frames and all frames

Usage
-----
    python exp2_Siamese/analysis/activity_structure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path += [str(ROOT / "classifier"), str(ROOT / "preproc")]
from compare_signals import _row_corr, load_labels  # noqa: E402
from open_set_classifier import load_cell_rois  # noqa: E402


def events(x: np.ndarray) -> np.ndarray:
    """Frames above median + 3 MAD / 0.6745, as in the event_rate_hz feature."""
    med = np.median(x, 1, keepdims=True)
    mad = np.median(np.abs(x - med), 1, keepdims=True) + 1e-12
    return x > np.maximum(med + 3 * mad / 0.6745, 0)


def main() -> None:
    cell_rois = load_cell_rois(ROOT / "data")
    auc_rows, prof_rows, run_rows, conc_rows = [], [], [], []
    for folder in sorted(p for p in (ROOT / "data").iterdir() if (p / "processed.npy").is_file()):
        mouse = folder.name.split("_")[0]
        fs = float(np.load(folder / "ops.npy", allow_pickle=True).item()["fs"])
        labels = load_labels(folder)
        cells = np.sort(cell_rois.loc[cell_rois["mouse_id"] == mouse, "unit_id"].values)
        lab = np.array(sorted(labels))
        y = np.array([labels[u] == "SST" for u in lab])
        lab_idx = np.searchsorted(cells, lab)
        proc = np.load(folder / "processed.npy")
        spks = np.load(folder / "spks.npy", mmap_mode="r")

        runs = []
        for s in proc[proc["is_baseline"]]:
            x = np.asarray(spks[cells, int(s["frame_start"]):int(s["frame_end"])], np.float64)
            ev = events(x)
            runs.append((s, x, ev, uniform_filter1d(ev.mean(0), size=max(int(fs), 1))))   # fraction active, 1 s smoothing
        thr_hi = np.quantile(np.concatenate([r[3] for r in runs]), 0.75)

        # 1, 2, 4: population state and state-restricted features
        feats = {k: [] for k in ("rate_all", "rate_hi", "rate_lo", "coup_all", "coup_hi", "coup_lo")}
        for s, x, ev, P in runs:
            hi = P >= thr_hi
            z = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
            pop_loo = (z.sum(0, keepdims=True) - z) / (len(cells) - 1)
            L, zl, pl = ev[lab_idx], z[lab_idx], pop_loo[lab_idx]

            def coup(mask):
                return _row_corr(zl[:, mask], pl[:, mask]) if mask.sum() > 10 else np.full(len(lab), np.nan)

            def rate(mask):
                return L[:, mask].mean(1) * fs if mask.any() else np.full(len(lab), np.nan)

            for name, mask in (("all", np.ones_like(hi)), ("hi", hi), ("lo", ~hi)):
                feats[f"rate_{name}"].append(rate(mask))
                feats[f"coup_{name}"].append(coup(mask))
            bins = np.array_split(np.arange(len(P)), 10)
            prof_rows.append({"mouse": mouse, **{f"bin{i}": P[ix].mean() for i, ix in enumerate(bins)}})
            run_rows.append({"mouse": mouse, "day": int(s["day"]), "P_mean": P.mean(), "frac_hi": hi.mean(),
                             "events_in_hi": ev[:, hi].sum() / max(ev.sum(), 1)})
        for k, v in feats.items():
            auc_rows.append({"mouse": mouse, "feature": k, "auroc_sst": roc_auc_score(y, np.nanmedian(np.array(v), 0))})

        # 3: per-cell concentration in 10 s windows over all baseline runs
        w = int(round(10 * fs))
        M = np.concatenate([x[:, :(x.shape[1] // w) * w].reshape(len(cells), -1, w).sum(2)
                            for _, x, _, _ in runs if x.shape[1] >= w], 1)
        M = M / (M.sum(1, keepdims=True) + 1e-12)
        k = max(int(0.2 * M.shape[1]), 1)
        top = np.zeros_like(M, bool)
        np.put_along_axis(top, np.argsort(M, 1)[:, -k:], True, 1)
        share = np.sort(M, 1)[:, -k:].sum(1)
        overlap = (top.astype(float) @ top.T.astype(float)) / k
        overlap_other = (overlap.sum(1) - np.diag(overlap)) / (len(cells) - 1)        # mean over the other cells
        types = np.array([labels.get(int(u), "Unlabeled") for u in cells])
        for t in ("PV", "SST", "Unlabeled", "all"):
            sel = np.ones(len(cells), bool) if t == "all" else types == t
            conc_rows.append({"mouse": mouse, "type": t, "n_cells": int(sel.sum()), "n_windows": M.shape[1],
                              "share_in_busiest_20pct": np.median(share[sel]),
                              "overlap_with_other_cells": np.median(overlap_other[sel])})

    pd.set_option("display.width", 220)
    rr, pr = pd.DataFrame(run_rows), pd.DataFrame(prof_rows)
    print("1. High-activity state (top 25% of frames by fraction of active cells): share of frames and of events")
    print(rr.groupby("mouse")[["frac_hi", "events_in_hi"]].mean().round(2).to_string())
    print("\n   Share of a run's frames in the high state, 10th / 50th / 90th percentile over runs")
    print(rr.groupby("mouse")["frac_hi"].quantile([0.1, 0.5, 0.9]).unstack().round(2).to_string())
    p = pr.groupby("mouse").mean()
    print("\n2. Population activity by tenth of the run, relative to the run mean")
    print(p.div(p.mean(axis=1), axis=0).round(2).to_string())
    print("\n   Mean fraction of cells active, by day")
    print(rr.groupby(["mouse", "day"])["P_mean"].mean().unstack().round(3).to_string())
    print("\n3. Per cell: share of spks in its busiest 20% of 10 s windows (uniform = 0.20) and overlap of those windows "
          "with other cells' busiest windows (chance = 0.20); medians")
    print(pd.DataFrame(conc_rows).round(3).to_string(index=False))
    res = pd.DataFrame(auc_rows).pivot(index="feature", columns="mouse", values="auroc_sst")
    res["mean"] = res.mean(axis=1)
    res["separation |mean - 0.5|"] = (res["mean"] - 0.5).abs()
    print("\n4. Within-mouse PV vs SST AUROC (SST positive) of per-cell medians over runs")
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
