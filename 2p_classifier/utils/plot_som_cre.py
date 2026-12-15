"""Figures for the SOM-Cre test: suite2p overlays (JPG) and the LDA view of the feature space, per scaling.

Reads the outputs of classifier/test_som_cre.py (results/openSetClassifier/cells_only_reduced6/som_cre_test/
tau_<tau>/<scaling>/) and writes to <scaling>/figures/:

  overlay_<mouse>_plane<k>.jpg   enhanced mean image of each plane with every curated cell outlined by the model's
                                 call (all are true SST) and numbered with its ROI index in that plane's suite2p
                                 output, so it can be found in the suite2p GUI; ROIs that are not cells in thin grey
  lda_<mouse>.png                LD1 vs its orthogonal axis: the mouse's SOM-Cre cells over the training mice's
                                 labeled PV / SST cells
  lda_all_som_mice.png           the 5 mice on one page, same axes
  lda_coordinates.csv            the plotted coordinates

LDA axes: the same as the iteration-3 figures (utils/plot_lda.py, labeled cells): standardization, LD1 and the
orthogonal PC are fitted on the 179 labeled training cells only, and the SOM-Cre cells are projected onto them.
The P(SST) = 0.5 line and the Unsure band are mapped onto LD1 per SOM-Cre mouse, as in plot_lda.py. The axes are a
view only; the classifier is the per-run logistic regression.

Usage
-----
    python utils/plot_som_cre.py                       # tau 0.7, both scalings
    python utils/plot_som_cre.py --tau 2 --scaling within_mouse
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent))
from export_suite2p_views import overlay_png  # noqa: E402
from plot_lda import (PRED_COLORS, SURFACE, TEXT, TEXT_2, _axis_label, _style, classifier_boundaries,  # noqa: E402
                      lda_axes)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "openSetClassifier" / "cells_only_reduced6"
SOM_RESULTS = RESULTS / "som_cre_test"
SAVED_COORDS = RESULTS / "figures" / "lda_coordinates_allmice_labeled.csv"
DEFAULT_SOM_DIR = Path("/media/pravuri/HDD Classifier DG1/SOM/SOM_longterm/First20dPeriod")
KEY = ["mouse_id", "unit_id"]
FEATURES = ["spks__pop_coupling", "spks__skewness", "spks__event_rate_hz", "spks__lag1_autocorr",
            "Fc__dff_std", "Fc__corr_with_Fneu"]
SCALING_TEXT = {
    "within_mouse": "SOM-Cre features scaled within each mouse (the model as designed)",
    "training_reference": "SOM-Cre features scaled to the training mice (diagnostic)",
}
NONCELL = "not a cell (iscell = 0)"
CALLS = {"SST": "called SST (correct)", "PV": "called PV (wrong)", "Unsure": "Unsure", "Other": "Other"}
OVERLAY_STYLE = {
    NONCELL: ("#8a8984", "solid", 0.5),
    CALLS["SST"]: (PRED_COLORS["SST"], "solid", 1.6),
    CALLS["PV"]: (PRED_COLORS["PV"], "solid", 2.4),
    CALLS["Unsure"]: (PRED_COLORS["Unsure"], "dashed", 1.5),
    CALLS["Other"]: (PRED_COLORS["Other"], "dotted", 1.8),
}


def call_counts(pred: pd.DataFrame) -> str:
    counts = pred["prediction"].value_counts()
    return "  ".join(f"{p} {counts.get(p, 0)}" for p in PRED_COLORS)


# ==============================================================================
# Suite2p overlays
# ==============================================================================

def overlays(pred: pd.DataFrame, som_dir: Path, fig_dir: Path, scaling: str, tau: str) -> None:
    for rec in [d for d in sorted(som_dir.glob("*_DG_data")) if "_2311_" not in d.name]:  # 2311 excluded (7.74 Hz)
        mouse = "SOM" + rec.name.split("_")[-3]
        mp = pred[pred["mouse_id"] == mouse]
        for k, plane in enumerate(sorted(rec.glob("suite2p/plane*"))):
            stat = np.load(plane / "stat.npy", allow_pickle=True)
            ops = np.load(plane / "ops.npy", allow_pickle=True).item()
            is_cell = np.load(plane / "iscell.npy")[:, 0] > 0.5
            sub = mp[mp["plane"] == k]
            assert set(np.where(is_cell)[0]) == set(sub["unit_in_plane"]), f"{mouse} plane {k}: cells do not match"
            roi_cat = np.full(len(stat), NONCELL, dtype=object)
            roi_cat[sub["unit_in_plane"].values] = sub["prediction"].map(CALLS).values
            n_sst = int((sub["p_sst"] > 0.5).sum())
            title = (f"SOM-Cre mouse {mouse[3:]}, plane {k}: {len(sub)} curated cells, all SST\n"
                     f"iteration-3 model (trained on the 5 training mice) · {SCALING_TEXT[scaling]} · "
                     f"spikes deconvolved with tau {tau} s\n"
                     f"calls: {call_counts(sub)}   ·   P(SST) > 0.5: {n_sst}/{len(sub)}   ·   "
                     f"numbers = ROI index in suite2p/plane{k}")
            overlay_png(stat, ops, roi_cat, title, fig_dir / f"overlay_{mouse}_plane{k}.jpg", style=OVERLAY_STYLE,
                        labels={int(u): str(int(u)) for u in sub["unit_in_plane"]})


# ==============================================================================
# LDA view
# ==============================================================================

def project(feats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Fit the axes on the labeled training cells (as plot_lda.py) and project the SOM-Cre cells onto them."""
    train = feats[(feats["dataset"] == "training") & feats["cell_type"].isin(["PV", "SST"])].reset_index(drop=True)
    x, y, w, v = lda_axes(train, FEATURES)
    train = train.assign(x=x, y=y)
    som = feats[feats["dataset"] == "SOM-Cre"].reset_index(drop=True)
    Z = StandardScaler().fit(train[FEATURES].values).transform(som[FEATURES].values)
    return train, som.assign(x=Z @ w.values, y=Z @ v.values), w, v


def plot_mouse(ax, train: pd.DataFrame, sub: pd.DataFrame, mouse: str, bounds: dict) -> None:
    _style(ax)
    if np.isfinite(bounds["x_lo"]):
        ax.axvspan(bounds["x_lo"], bounds["x_hi"], color=PRED_COLORS["Unsure"], alpha=0.15, linewidth=0, zorder=0)
    if np.isfinite(bounds["x_50"]):
        ax.axvline(bounds["x_50"], color=TEXT, linewidth=1.4, zorder=1)
    for label, marker in (("PV", "^"), ("SST", "s")):
        t = train[train["cell_type"] == label]
        ax.scatter(t["x"], t["y"], s=26, marker=marker, c=PRED_COLORS[label], alpha=0.22, linewidths=0, zorder=1)
    for pred, color in PRED_COLORS.items():
        s = sub[sub["prediction"] == pred]
        if len(s):
            ax.scatter(s["x"], s["y"], s=58, marker="D", c=color, edgecolors=SURFACE, linewidths=1.0, zorder=3)
    n_sst = int((sub["p_sst"] > 0.5).sum())
    bound_txt = ""
    if np.isfinite(bounds["x_50"]):
        bound_txt = f"\nP(SST)=0.5 at LD1 {bounds['x_50']:+.2f}"
        if np.isfinite(bounds["x_lo"]):
            bound_txt += f";  Unsure band P(SST) {bounds['p_lo']:.2f}–{bounds['p_hi']:.2f}"
    ax.set_title(f"SOM-Cre mouse {mouse[3:]}: {len(sub)} cells, all SST\n"
                 f"predicted: {call_counts(sub)}   P(SST) > 0.5: {n_sst}/{len(sub)}{bound_txt}",
                 fontsize=10, color=TEXT, loc="left")


def legend_handles() -> list:
    handles = [Line2D([], [], linestyle="", marker="D", markersize=7, markerfacecolor=c, markeredgecolor=SURFACE,
                      label=f"SOM-Cre cell, predicted {p}") for p, c in PRED_COLORS.items()]
    handles += [Line2D([], [], linestyle="", marker=m, markersize=7, markerfacecolor=PRED_COLORS[t], alpha=0.35,
                       markeredgecolor="none", label=f"training mice: labeled {t}") for t, m in (("PV", "^"), ("SST", "s"))]
    handles += [Line2D([], [], color=TEXT, linewidth=1.4, label="classifier P(SST) = 0.5"),
                Patch(facecolor=PRED_COLORS["Unsure"], alpha=0.15, edgecolor="none", label="Unsure band")]
    return handles


def lda_figures(feats: pd.DataFrame, pred: pd.DataFrame, fig_dir: Path, scaling: str, tau: str) -> None:
    train, som, w, v = project(feats)

    # The axes must be the ones of the iteration-3 LDA figures
    saved = pd.read_csv(SAVED_COORDS, dtype={"mouse_id": str})
    chk = train.merge(saved[KEY + ["x", "y"]], on=KEY, suffixes=("", "_saved"))
    diff = max((chk["x"] - chk["x_saved"]).abs().max(), (chk["y"] - chk["y_saved"]).abs().max())
    assert len(chk) == len(train) and diff < 1e-6, f"axes differ from the iteration-3 figures (max diff {diff})"

    df = som.merge(pred[KEY + ["prediction", "p_sst", "conformal_set"]], on=KEY, validate="one_to_one")
    mice = sorted(df["mouse_id"].unique())
    bounds = {m: classifier_boundaries(df[df["mouse_id"] == m], pred[pred["mouse_id"] == m]) for m in mice}
    xlabel, ylabel = _axis_label("LD1: PV ← → SST", w), _axis_label("PC1 ⊥ LD1", v)
    allx, ally = pd.concat([train["x"], df["x"]]), pd.concat([train["y"], df["y"]])
    xlim, ylim = (allx.min() - 0.5, allx.max() + 0.5), (ally.min() - 0.5, ally.max() + 0.5)
    header = (f"SOM-Cre cells on the iteration-3 LDA axes · {SCALING_TEXT[scaling]} · tau {tau} s\n"
              "axes fitted on the 179 labeled cells of the training mice; all SOM-Cre cells are true SST")

    for mouse in mice:
        fig, ax = plt.subplots(figsize=(8.4, 6.4), facecolor=SURFACE)
        plot_mouse(ax, train, df[df["mouse_id"] == mouse], mouse, bounds[mouse])
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel(xlabel, fontsize=8.5, color=TEXT_2)
        ax.set_ylabel(ylabel, fontsize=8.5, color=TEXT_2)
        ax.legend(handles=legend_handles(), fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                  labelcolor=TEXT)
        fig.suptitle(header, fontsize=10, weight="bold", color=TEXT, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(fig_dir / f"lda_{mouse}.png", dpi=160, facecolor=SURFACE)
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), facecolor=SURFACE, sharex=True, sharey=True)
    for ax, mouse in zip(axes.flat, mice):
        plot_mouse(ax, train, df[df["mouse_id"] == mouse], mouse, bounds[mouse])
    for ax in axes.flat[len(mice):]:
        ax.set_axis_off()
        ax.legend(handles=legend_handles(), fontsize=10, frameon=False, loc="center", labelcolor=TEXT)
    axes[0, 0].set_xlim(xlim)
    axes[0, 0].set_ylim(ylim)
    fig.suptitle(header, fontsize=12.5, weight="bold", color=TEXT, x=0.01, ha="left")
    fig.supxlabel(xlabel, fontsize=10, color=TEXT_2)
    fig.supylabel(ylabel, fontsize=10, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(fig_dir / "lda_all_som_mice.png", dpi=140, facecolor=SURFACE)
    plt.close(fig)

    df.to_csv(fig_dir / "lda_coordinates.csv", index=False)
    print(f"  LDA: {len(mice)} per-mouse figures + lda_all_som_mice.png (axes match iteration 3, max diff {diff:.1e})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tau", default="0.7", help="Which test_som_cre.py run to plot (folder tau_<tau>)")
    parser.add_argument("--scaling", nargs="+", choices=list(SCALING_TEXT), default=list(SCALING_TEXT))
    parser.add_argument("--som-dir", default=str(DEFAULT_SOM_DIR))
    args = parser.parse_args()

    for scaling in args.scaling:
        run_dir = SOM_RESULTS / f"tau_{args.tau}" / scaling
        fig_dir = run_dir / "figures"
        fig_dir.mkdir(exist_ok=True)
        pred = pd.read_csv(run_dir / "som_cre_predictions.csv", dtype={"mouse_id": str})
        feats = pd.read_csv(run_dir / "cell_features_scaled.csv", dtype={"mouse_id": str})
        print(f"[{scaling}]")
        lda_figures(feats, pred, fig_dir, scaling, args.tau)
        overlays(pred, Path(args.som_dir), fig_dir, scaling, args.tau)
        print(f"  overlays: {len(list(fig_dir.glob('overlay_*.jpg')))} JPGs in {fig_dir}")


if __name__ == "__main__":
    main()
