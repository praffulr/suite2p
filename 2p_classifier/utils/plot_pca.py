"""Per-mouse PCA views of the open-set classifier's feature cloud: PC1 vs PC2 and PC1 vs PC3.

PCA is fitted once on the plotted cells (labeled PV / SST by default) in standardized feature space,
so all mice share the same axes. Color = classifier prediction (PV / SST / Unsure / Other);
marker = ground-truth label. Unlike LD1, the PCs are unsupervised: they show the largest directions
of variation, which need not separate PV from SST.

Both prediction sources are plotted by default:
  - cell_predictions.csv: leave-one-mouse-out predictions for labeled cells
  - final_model_predictions.csv: model trained on all mice (in-sample for labeled cells)
Output names follow plot_lda.py: pca_pc1_pc2_lomo_labeled.png, pca_pc1_pc2_allmice_labeled.png, ...

Usage
-----
    python utils/plot_pca.py                       # iteration 3 (reduced6)
    python utils/plot_pca.py --include-unlabeled
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "classifier"))
sys.path.append(str(Path(__file__).resolve().parent.parent / "preproc"))
from compare_signals import build_feature_table  # noqa: E402
from open_set_classifier import KEY, build_cell_data, load_cell_rois  # noqa: E402
from plot_lda import (DEFAULT_PRED_DIR, LABEL_MARKERS, PRED_COLORS, ROOT, SURFACE, TEXT,  # noqa: E402
                      TEXT_2, _axis_label, _legend_handles, _style, model_tag)

SOURCES = ("cell_predictions.csv", "final_model_predictions.csv")
PC_PAIRS = ((1, 2), (1, 3))


def plot_panel(ax, sub: pd.DataFrame, mouse: str, xcol: str, ycol: str, xlim: tuple, ylim: tuple) -> None:
    """Points outside the shared limits are pinned to the edge (hollow) and counted in the title."""
    _style(ax)
    sub = sub.copy()
    outside = ~(sub[xcol].between(*xlim) & sub[ycol].between(*ylim))
    sub[xcol] = sub[xcol].clip(*xlim)
    sub[ycol] = sub[ycol].clip(*ylim)
    for label in ("Unlabeled", "PV", "SST"):
        for pred, color in PRED_COLORS.items():
            sel = (sub["cell_type"] == label) & (sub["prediction"] == pred)
            for edge, s in ((False, sub[sel & ~outside]), (True, sub[sel & outside])):
                if s.empty:
                    continue
                ax.scatter(s[xcol], s[ycol], s=46 if label == "Unlabeled" else 64, marker=LABEL_MARKERS[label],
                           c=SURFACE if edge else color, edgecolors=color if edge else SURFACE,
                           linewidths=1.6 if edge else 1.0, alpha=0.75 if label == "Unlabeled" else 1.0,
                           zorder=2 if label == "Unlabeled" else 3)
    counts = sub["prediction"].value_counts()
    summary = "  ".join(f"{p} {counts.get(p, 0)}" for p in PRED_COLORS)
    n_pv, n_sst = (sub["cell_type"] == "PV").sum(), (sub["cell_type"] == "SST").sum()
    n_unl = (sub["cell_type"] == "Unlabeled").sum()
    cells_txt = f"{n_pv} labeled PV, {n_sst} labeled SST" + (f", {n_unl} unlabeled" if n_unl else "")
    correct = (sub["prediction"] == sub["cell_type"]).sum()
    acc_txt = f"   correct calls {correct}/{n_pv + n_sst}" if not n_unl else ""
    out_txt = f"\n{outside.sum()} cell(s) off-scale, shown hollow at the edge" if outside.any() else ""
    ax.set_title(f"Mouse {mouse}: {cells_txt}\npredicted: {summary}{acc_txt}{out_txt}",
                 fontsize=10, color=TEXT, loc="left")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", "-b", default=str(ROOT / "data"))
    parser.add_argument("--pred-dir", default=str(DEFAULT_PRED_DIR), help="Folder with the prediction CSVs")
    parser.add_argument("--feature-set", default="reduced6", choices=["full", "reduced8", "reduced6"])
    parser.add_argument("--include-unlabeled", action="store_true",
                        help="Also plot unlabeled cells (default: labeled PV / SST cells only)")
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    fig_dir = pred_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    base = Path(args.base_dir)
    per_run = build_feature_table(base, include_unlabeled=True).merge(load_cell_rois(base)[KEY], on=KEY)
    data = build_cell_data(per_run, args.feature_set)
    cells = data.cells.copy()
    cells["mouse_id"] = cells["mouse_id"].astype(str)
    if not args.include_unlabeled:
        cells = cells[cells["cell_type"].isin(["PV", "SST"])].reset_index(drop=True)
    labels = ("PV", "SST", "Unlabeled") if args.include_unlabeled else ("PV", "SST")
    scope = "" if args.include_unlabeled else "_labeled"

    pca = PCA(n_components=3).fit(StandardScaler().fit_transform(cells[data.cols].values))
    scores = pca.transform(StandardScaler().fit_transform(cells[data.cols].values))
    for i in range(3):
        cells[f"PC{i + 1}"] = scores[:, i]
    loadings = pd.DataFrame(pca.components_.T, index=data.cols, columns=["PC1", "PC2", "PC3"])
    evr = pca.explained_variance_ratio_
    axis_label = {i + 1: _axis_label(f"PC{i + 1} ({100 * evr[i]:.0f}% var)", loadings[f"PC{i + 1}"])
                  for i in range(3)}
    print("Explained variance:", (100 * evr).round(1), "| loadings:\n", loadings.round(2).to_string())
    loadings.assign(**{"explained_var": pd.Series(evr, index=["PC1", "PC2", "PC3"])}).round(3) \
        .to_csv(fig_dir / f"pca_loadings{scope}.csv")

    mice = sorted(cells["mouse_id"].unique())
    pad = 0.5
    for fname in SOURCES:
        suffix, header = model_tag(fname, args.include_unlabeled)
        preds = pd.read_csv(pred_dir / fname)
        preds["mouse_id"] = preds["mouse_id"].astype(str)
        df = cells[KEY + ["cell_type", "PC1", "PC2", "PC3"]].merge(preds[KEY + ["prediction"]], on=KEY, how="inner")
        assert len(df) == len(cells), f"{fname} does not match the feature table"

        for a, b in PC_PAIRS:
            xcol, ycol = f"PC{a}", f"PC{b}"
            fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), facecolor=SURFACE, sharex=True, sharey=True)
            # Shared limits from the central 99% of cells so single outliers don't squash the view
            xlim = (df[xcol].quantile(0.005) - pad, df[xcol].quantile(0.995) + pad)
            ylim = (df[ycol].quantile(0.005) - pad, df[ycol].quantile(0.995) + pad)
            for ax, mouse in zip(axes.flat, mice):
                plot_panel(ax, df[df["mouse_id"] == mouse], mouse, xcol, ycol, xlim, ylim)
            for ax in axes.flat[len(mice):]:
                ax.set_axis_off()
                ax.legend(handles=_legend_handles(labels, boundaries=False), fontsize=10, frameon=False,
                          loc="center", labelcolor=TEXT)
            axes[0, 0].set_xlim(xlim)
            axes[0, 0].set_ylim(ylim)
            fig.suptitle(f"{header}\nPCA of {len(data.cols)} features", fontsize=12, weight="bold",
                         color=TEXT, x=0.01, ha="left")
            fig.supxlabel(axis_label[a], fontsize=10, color=TEXT_2)
            fig.supylabel(axis_label[b], fontsize=10, color=TEXT_2)
            fig.tight_layout()
            out = fig_dir / f"pca_pc{a}_pc{b}{suffix}.png"
            fig.savefig(out, dpi=140, facecolor=SURFACE)
            plt.close(fig)
            print("Saved", out.name)


if __name__ == "__main__":
    main()
