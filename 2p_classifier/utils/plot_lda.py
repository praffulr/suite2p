"""Per-mouse 2-D view of the open-set classifier's feature cloud: LDA axis vs its orthogonal axis.

By default only labeled PV / SST cells are plotted (--include-unlabeled adds the rest).

x = LD1, the linear discriminant that best separates labeled PV from SST.
y = the first principal component of what remains after removing LD1 (orthogonal to it).

Both axes are fitted once on the plotted cells (LDA always on labeled cells only) in standardized
feature space, so all mice share the same axes and can be compared. Color = classifier prediction
(PV / SST / Unsure / Other); marker = ground-truth label (labeled PV / labeled SST / unlabeled).

The axes are a visualization only: they are fitted on all labeled cells, not leave-one-mouse-out,
and the classifier itself uses per-run logistic regression, not LDA.

Classifier boundary overlay (per mouse):
  - solid line: where the classifier's P(SST) crosses 0.5 along LD1
  - shaded band: the Unsure band, between the lowest P(SST) whose conformal set includes SST and
    the highest P(SST) whose conformal set includes PV (read from that mouse's predictions)
P(SST) is mapped to LD1 by a per-mouse linear fit of logit(P(SST)) on LD1, so the overlay is an
approximation of the classifier's decision in this projection.

Usage
-----
    python utils/plot_lda.py                       # iteration 3 (reduced6)
    python utils/plot_lda.py --feature-set reduced8 --pred-dir results/openSetClassifier/cells_only_reduced8

Output names say which model the predictions come from and which cells are shown:
    lda_<mouse>_lomo_labeled.png           leave-one-mouse-out models, labeled cells
    lda_<mouse>_lomo_with_unlabeled.png    labeled: leave-one-mouse-out; unlabeled: all-mice model
    lda_<mouse>_allmice_labeled.png        all-mice model (in-sample), labeled cells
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "classifier"))
sys.path.append(str(Path(__file__).resolve().parent.parent / "preproc"))
from compare_signals import build_feature_table  # noqa: E402
from open_set_classifier import KEY, build_cell_data, load_cell_rois  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRED_DIR = ROOT / "results" / "openSetClassifier" / "cells_only_reduced6"

# Categorical slots 1-4 of the reference palette, in fixed order
PRED_COLORS = {"PV": "#2a78d6", "SST": "#eb6834", "Unsure": "#1baf7a", "Other": "#eda100"}
LABEL_MARKERS = {"PV": "^", "SST": "s", "Unlabeled": "o"}
LABEL_NAMES = {"PV": "labeled PV", "SST": "labeled SST", "Unlabeled": "unlabeled"}
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"


def model_tag(pred_file: str, include_unlabeled: bool) -> tuple[str, str]:
    """(file suffix, figure header) naming the model behind the predictions and the cells shown."""
    scope = "with_unlabeled" if include_unlabeled else "labeled"
    if pred_file == "final_model_predictions.csv":
        return f"_allmice_{scope}", ("All-mice model: trained on all 5 mice, labeled cells are in-sample"
                                     + (" · unlabeled cells included" if include_unlabeled else ""))
    if pred_file == "cell_predictions.csv":
        if include_unlabeled:
            return f"_lomo_{scope}", ("Labeled cells: leave-one-mouse-out models · "
                                      "unlabeled cells: all-mice model")
        return f"_lomo_{scope}", ("Leave-one-mouse-out models: each mouse predicted by the model "
                                  "trained on the other 4 mice")
    return f"_{Path(pred_file).stem}_{scope}", f"Predictions from {pred_file}"


def lda_axes(cells: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
    """Return (x, y) coordinates for every cell plus the loadings of both axes."""
    X = StandardScaler().fit_transform(cells[cols].values)
    lab = cells["cell_type"].isin(["PV", "SST"]).values
    y_lab = (cells.loc[lab, "cell_type"] == "SST").astype(int).values

    lda = LinearDiscriminantAnalysis().fit(X[lab], y_lab)
    w = lda.scalings_[:, 0]
    w = w / np.linalg.norm(w)
    if (X[lab][y_lab == 1] @ w).mean() < (X[lab][y_lab == 0] @ w).mean():
        w = -w                                                 # SST to the right

    # Largest-variance direction orthogonal to w
    resid = X - np.outer(X @ w, w)
    _, _, vt = np.linalg.svd(resid - resid.mean(0), full_matrices=False)
    v = vt[0]
    if v[np.abs(v).argmax()] < 0:
        v = -v                                                 # largest loading positive

    return X @ w, X @ v, pd.Series(w, index=cols), pd.Series(v, index=cols)


def _axis_label(name: str, loadings: pd.Series, k: int = 3) -> str:
    top = loadings.reindex(loadings.abs().sort_values(ascending=False).index)[:k]
    parts = [f"{'+' if v >= 0 else '−'}{abs(v):.2f}·{c.replace('__', ' ')}" for c, v in top.items()]
    return f"{name}  ({'  '.join(parts)})"


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def classifier_boundaries(plotted: pd.DataFrame, mouse_preds: pd.DataFrame) -> dict:
    """Locate the classifier's P(SST)=0.5 crossing and Unsure band on LD1 for one mouse.

    The band edges in P(SST) come from all of the mouse's predictions (conformal sets); the mapping
    from P(SST) to LD1 is a linear fit of logit(P(SST)) on LD1 over the plotted cells.
    """
    out = {"x_50": np.nan, "x_lo": np.nan, "x_hi": np.nan, "p_lo": np.nan, "p_hi": np.nan, "fit_r": np.nan}
    if len(plotted) < 5:
        return out
    p = plotted["p_sst"].clip(0.005, 0.995)
    logit = np.log(p / (1 - p))
    b, a = np.polyfit(plotted["x"], logit, 1)
    if b <= 0:
        return out

    def to_x(prob: float) -> float:
        return (np.log(prob / (1 - prob)) - a) / b

    has_sst = mouse_preds["conformal_set"].str.contains("SST")
    has_pv = mouse_preds["conformal_set"].str.contains("PV")
    out.update(x_50=to_x(0.5), fit_r=float(np.corrcoef(plotted["x"], logit)[0, 1]))
    if has_sst.any() and has_pv.any():
        p_lo, p_hi = mouse_preds.loc[has_sst, "p_sst"].min(), mouse_preds.loc[has_pv, "p_sst"].max()
        if p_lo < p_hi:
            out.update(p_lo=p_lo, p_hi=p_hi, x_lo=to_x(np.clip(p_lo, 0.005, 0.995)),
                       x_hi=to_x(np.clip(p_hi, 0.005, 0.995)))
    return out


def _legend_handles(labels: tuple[str, ...], boundaries: bool = True) -> list:
    handles = [Line2D([], [], linestyle="", marker="o", markersize=8, markerfacecolor=c,
                      markeredgecolor=SURFACE, label=f"predicted {p}") for p, c in PRED_COLORS.items()]
    handles += [Line2D([], [], linestyle="", marker=LABEL_MARKERS[t], markersize=8, markerfacecolor="none",
                       markeredgecolor=TEXT_2, label=LABEL_NAMES[t]) for t in labels]
    if boundaries:
        handles += [Line2D([], [], color=TEXT, linewidth=1.4, label="classifier P(SST) = 0.5"),
                    Patch(facecolor=PRED_COLORS["Unsure"], alpha=0.15, edgecolor="none", label="Unsure band")]
    return handles


def plot_mouse(ax, df: pd.DataFrame, mouse: str, bounds: dict) -> None:
    _style(ax)
    sub = df[df["mouse_id"] == mouse]
    if np.isfinite(bounds["x_lo"]):
        ax.axvspan(bounds["x_lo"], bounds["x_hi"], color=PRED_COLORS["Unsure"], alpha=0.15, linewidth=0, zorder=0)
    if np.isfinite(bounds["x_50"]):
        ax.axvline(bounds["x_50"], color=TEXT, linewidth=1.4, zorder=1)
    # Unlabeled first so labeled cells sit on top
    for label in ("Unlabeled", "PV", "SST"):
        for pred, color in PRED_COLORS.items():
            s = sub[(sub["cell_type"] == label) & (sub["prediction"] == pred)]
            if s.empty:
                continue
            ax.scatter(s["x"], s["y"], s=46 if label == "Unlabeled" else 64, marker=LABEL_MARKERS[label],
                       c=color, edgecolors=SURFACE, linewidths=1.0, alpha=0.75 if label == "Unlabeled" else 1.0,
                       zorder=2 if label == "Unlabeled" else 3)
    counts = sub["prediction"].value_counts()
    summary = "  ".join(f"{p} {counts.get(p, 0)}" for p in PRED_COLORS)
    n_pv, n_sst = (sub["cell_type"] == "PV").sum(), (sub["cell_type"] == "SST").sum()
    n_unl = (sub["cell_type"] == "Unlabeled").sum()
    cells_txt = f"{n_pv} labeled PV, {n_sst} labeled SST" + (f", {n_unl} unlabeled" if n_unl else "")
    correct = (sub["prediction"] == sub["cell_type"]).sum()
    acc_txt = f"   correct calls {correct}/{n_pv + n_sst}" if not n_unl else ""
    bound_txt = ""
    if np.isfinite(bounds["x_50"]):
        bound_txt = f"\nP(SST)=0.5 at LD1 {bounds['x_50']:+.2f}"
        if np.isfinite(bounds["x_lo"]):
            bound_txt += (f";  Unsure band P(SST) {bounds['p_lo']:.2f}–{bounds['p_hi']:.2f} "
                          f"(LD1 {bounds['x_lo']:+.2f} to {bounds['x_hi']:+.2f})")
    ax.set_title(f"Mouse {mouse}: {cells_txt}\npredicted: {summary}{acc_txt}{bound_txt}",
                 fontsize=10, color=TEXT, loc="left")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", "-b", default=str(ROOT / "data"))
    parser.add_argument("--pred-dir", default=str(DEFAULT_PRED_DIR), help="Folder with the prediction CSV")
    parser.add_argument("--pred-file", default="cell_predictions.csv",
                        help="cell_predictions.csv (leave-one-mouse-out for labeled cells) or "
                             "final_model_predictions.csv (model trained on all mice)")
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
        # Axes (standardization, LD1, orthogonal PC) are fitted on labeled cells only
        cells = cells[cells["cell_type"].isin(["PV", "SST"])].reset_index(drop=True)
    labels = ("PV", "SST", "Unlabeled") if args.include_unlabeled else ("PV", "SST")
    suffix, header = model_tag(args.pred_file, args.include_unlabeled)

    x, y, w, v = lda_axes(cells, data.cols)
    cells["x"], cells["y"] = x, y

    preds = pd.read_csv(pred_dir / args.pred_file)
    preds["mouse_id"] = preds["mouse_id"].astype(str)
    df = cells[KEY + ["cell_type", "x", "y"]].merge(preds[KEY + ["prediction", "p_sst", "conformal_set"]],
                                                     on=KEY, how="inner")
    assert len(df) == len(cells), "cell_predictions.csv does not match the feature table"
    bounds = {m: classifier_boundaries(df[df["mouse_id"] == m], preds[preds["mouse_id"] == m])
              for m in sorted(df["mouse_id"].unique())}

    xlabel = _axis_label("LD1: PV ← → SST", w)
    ylabel = _axis_label("PC1 ⊥ LD1", v)
    pad = 0.5
    xlim = (df["x"].min() - pad, df["x"].max() + pad)
    ylim = (df["y"].min() - pad, df["y"].max() + pad)
    mice = sorted(df["mouse_id"].unique())

    # One figure per mouse
    for mouse in mice:
        fig, ax = plt.subplots(figsize=(8, 6.2), facecolor=SURFACE)
        plot_mouse(ax, df, mouse, bounds[mouse])
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel(xlabel, fontsize=8.5, color=TEXT_2)
        ax.set_ylabel(ylabel, fontsize=8.5, color=TEXT_2)
        ax.legend(handles=_legend_handles(labels), fontsize=8, frameon=False, loc="upper left",
                  bbox_to_anchor=(1.01, 1.0), labelcolor=TEXT)
        fig.suptitle(header, fontsize=10.5, weight="bold", color=TEXT, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(fig_dir / f"lda_{mouse}{suffix}.png", dpi=160, facecolor=SURFACE)
        plt.close(fig)

    # All mice on one page, same axes
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), facecolor=SURFACE, sharex=True, sharey=True)
    for ax, mouse in zip(axes.flat, mice):
        plot_mouse(ax, df, mouse, bounds[mouse])
    for ax in axes.flat[len(mice):]:
        ax.set_axis_off()
        ax.legend(handles=_legend_handles(labels), fontsize=10, frameon=False, loc="center", labelcolor=TEXT)
    axes[0, 0].set_xlim(xlim)
    axes[0, 0].set_ylim(ylim)
    fig.suptitle(header, fontsize=13, weight="bold", color=TEXT, x=0.01, ha="left")
    fig.supxlabel(xlabel, fontsize=10, color=TEXT_2)
    fig.supylabel(ylabel, fontsize=10, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(fig_dir / f"lda_all_mice{suffix}.png", dpi=140, facecolor=SURFACE)
    plt.close(fig)

    pd.DataFrame({"LD1": w, "PC1_orthogonal": v}).round(3).to_csv(fig_dir / f"lda_axis_loadings{suffix}.csv")
    df.to_csv(fig_dir / f"lda_coordinates{suffix}.csv", index=False)
    bdf = pd.DataFrame(bounds).T.rename_axis("mouse_id").round(3)
    bdf.to_csv(fig_dir / f"lda_classifier_boundaries{suffix}.csv")
    print("Classifier boundaries on LD1:\n", bdf.to_string())
    print("LD1 loadings:", w.round(2).to_dict())
    print("PC1 ⊥ LD1 loadings:", v.round(2).to_dict())
    print(f"Saved {len(mice)} per-mouse figures + lda_all_mice{suffix}.png to {fig_dir}")


if __name__ == "__main__":
    main()
