"""Export suite2p-GUI view folders that show classifier predictions next to the labels.

--model lomo (default): predictions from the leave-one-mouse-out (LOMO) model that never saw the
    mouse, simulating a new, unseen mouse.
--model all: predictions from the model trained on all mice (labeled cells are in-sample).

Per mouse, writes results/suite2p_views/<lomo|all_mice_model>/<mouse>/ with:
  stat.npy, ops.npy, F.npy, Fneu.npy, spks.npy   copies of the originals (the GUI writes into the
                                                 folder it opens, so originals are never linked)
  iscell.npy          col 0 = 1 for shown categories (left "cells" panel), col 1 = P(call)
  redcell.npy         col 0 = 1 for SST (labeled or predicted): red in the default "random" view
  prediction_hue.npy  per-ROI value for Visualizations > Load custom hue (hsv colormap)
  categories.csv      every classified cell with category, probabilities and confidence measures
  top_matches.csv     the top-k most confident unlabeled PV and the top-k SST (ranked per type)
  overlay.png         mean image with ROI outlines colored by category
  legend.txt          how to open the folder and what the colors mean

Categories
  labeled PV / labeled SST           ground truth from backup/iscell_{PV,SST}
  predicted PV / predicted SST       the top-k most confident unlabeled matches of each type
  labeled PV, model says SST         labeled PV cell whose committed call is SST
  labeled SST, model says PV         labeled SST cell whose committed call is PV
Everything else (other cells, Unsure, Other, non-cells) goes to the "not cells" panel.

Top matches (no fixed threshold): among unlabeled cells with a committed PV / SST call (single-class
conformal set, not novel), the --top-k cells of EACH type are selected, ranked by conformal confidence
(1 - conformal p-value of the other type: how firmly the other type is ruled out, judged against that
type's own labeled calibration cells), then P(call), then run agreement. Ranking per type with
conformal confidence avoids comparing P(PV) with P(SST), whose scales differ between the types.
Per type, the count and the lowest conformal confidence / P(call) among the selected cells
(effective thresholds) are reported in top_matches_summary.csv.

Usage
-----
    python utils/export_suite2p_views.py                     # 5950 (best) and 5882 (worst), LOMO
    python utils/export_suite2p_views.py --model all         # same mice, model trained on all mice
    python utils/export_suite2p_views.py --mice 5950 5952 5954 5882 6878
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import hsv_to_rgb
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "results" / "openSetClassifier" / "cells_only_reduced6"
MODELS = {
    "lomo": ("lomo_predictions_all_rois.csv", "lomo", "leave-one-mouse-out model (never saw this mouse)"),
    "all": ("final_model_predictions.csv", "all_mice_model",
            "model trained on all mice (labeled cells are in-sample)"),
}
DEFAULT_OUT = ROOT / "results" / "suite2p_views"
COPY_FILES = ("stat.npy", "ops.npy", "F.npy", "Fneu.npy", "spks.npy")

# Category -> custom-hue value. Hidden ROIs sit at 0 and labeled SST at 1, so the GUI's 1st-99th
# percentile rescaling maps these values onto the hsv colormap unchanged.
CATEGORIES = {
    "labeled PV": 0.0,
    "predicted PV": 0.2,
    "labeled SST, model says PV": 0.4,
    "labeled PV, model says SST": 0.6,
    "predicted SST": 0.8,
    "labeled SST": 1.0,
}
HIDDEN = "not shown"

# Overlay image style per category (independent of the GUI colormap): colour, line style, width.
# Labeled = solid, predicted = dashed, disagreements = thick solid.
IMAGE_STYLE = {
    "labeled PV": ("#2a78d6", "solid", 1.6),
    "predicted PV": ("#1baf7a", "dashed", 1.4),
    "labeled SST, model says PV": ("#9085e9", "solid", 2.6),
    "labeled PV, model says SST": ("#e87ba4", "solid", 2.6),
    "predicted SST": ("#eda100", "dashed", 1.4),
    "labeled SST": ("#e34948", "solid", 1.6),
}


def gui_hsv_rgb(value: float) -> tuple:
    """Colour the suite2p GUI's hsv colormap gives a normalized value (masks.istat_hsv)."""
    hue = 1 - (value / 1.4 + 0.4 / 1.4)
    return tuple(hsv_to_rgb([hue, 1.0, 1.0]))


def top_matches(pred: pd.DataFrame, k: int) -> pd.Series:
    """Boolean mask of the top-k unlabeled committed, non-novel calls of each type, by conformal confidence."""
    eligible = (pred["cell_type"] == "Unlabeled") & pred["prediction"].isin(["PV", "SST"]) & ~pred["is_novel"]
    chosen = []
    for call in ("PV", "SST"):
        ranked = pred[eligible & (pred["prediction"] == call)].sort_values(["conformal_confidence", "confidence", "run_agreement"], ascending=False)
        chosen.extend(ranked.index[:k])
    return pred.index.isin(chosen)


def categorize(pred: pd.DataFrame, top_k: int) -> pd.DataFrame:
    pred = pred.copy()
    labeled = pred["cell_type"].isin(["PV", "SST"])
    confident = top_matches(pred, top_k)
    pv_as_sst = (pred["cell_type"] == "PV") & (pred["prediction"] == "SST")
    sst_as_pv = (pred["cell_type"] == "SST") & (pred["prediction"] == "PV")
    pred["category"] = np.select(
        [pv_as_sst, sst_as_pv, labeled & (pred["cell_type"] == "PV"), labeled & (pred["cell_type"] == "SST"),
         ~labeled & confident & (pred["prediction"] == "PV"), ~labeled & confident & (pred["prediction"] == "SST")],
        ["labeled PV, model says SST", "labeled SST, model says PV", "labeled PV", "labeled SST", "predicted PV", "predicted SST"],
        default=HIDDEN)
    pred["top_match"] = confident
    return pred


def top_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Selected top matches, ranked within each type by conformal confidence."""
    top = pred[pred["top_match"]].sort_values(["prediction"] + ["conformal_confidence", "confidence", "run_agreement"], ascending=[True, False, False, False])
    top = top.assign(rank=top.groupby("prediction").cumcount() + 1)
    return top[["prediction", "rank", "unit_id", "conformal_confidence", "credibility", "confidence",
                "p_sst_ci_low", "p_sst_ci_high", "run_agreement", "novelty", "suite2p_prob"]] \
        .rename(columns={"confidence": "p_call"})


def type_summary(top: pd.DataFrame) -> dict:
    """Per-type count and effective thresholds (lowest conformal confidence / P(call) among selected cells)."""
    out = {}
    for call in ("PV", "SST"):
        sel = top[top["prediction"] == call]
        out[f"n_{call}"] = len(sel)
        out[f"{call}_threshold"] = round(float(sel["conformal_confidence"].min()), 4) if len(sel) else np.nan
        out[f"{call}_min_p_call"] = round(float(sel["p_call"].min()), 4) if len(sel) else np.nan
        out[f"{call}_min_run_agreement"] = round(float(sel["run_agreement"].min()), 3) if len(sel) else np.nan
    return out


def overlay_png(stat, ops, roi_cat: np.ndarray, title: str, path: Path, style: dict | None = None,
                labels: dict | None = None) -> None:
    """Mean image with ROI outlines per category. style: category -> (colour, line style, width), default
    IMAGE_STYLE; labels: ROI index -> text drawn next to the ROI. The format follows the file extension."""
    style = IMAGE_STYLE if style is None else style
    img = ops.get("meanImgE", ops.get("meanImg"))
    Ly, Lx = img.shape
    fig, ax = plt.subplots(figsize=(Lx / 80 + 2.5, Ly / 80 + 0.6), facecolor="#1a1a19")
    ax.imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
    for name, (color, line, width) in style.items():
        mask = np.zeros((Ly, Lx), bool)
        for i in np.where(roi_cat == name)[0]:
            ok = (stat[i]["ypix"] < Ly) & (stat[i]["xpix"] < Lx)
            mask[stat[i]["ypix"][ok], stat[i]["xpix"][ok]] = True
        if mask.any():
            ax.contour(mask, levels=[0.5], colors=[color], linewidths=width, linestyles=line)
    for i, text in (labels or {}).items():
        y, x = stat[i]["med"]
        ax.text(x + 7, y - 7, text, color=style[roi_cat[i]][0], fontsize=6.5, weight="bold", ha="left", va="bottom")
    handles = [Line2D([], [], color=c, linestyle=st, linewidth=w, label=f"{n} ({(roi_cat == n).sum()})")
               for n, (c, st, w) in style.items()]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, labelcolor="#f0efec",
              fontsize=9)
    ax.set_title(title, color="#f0efec", fontsize=10, loc="left")
    ax.set_axis_off()
    fig.tight_layout()
    jpg = Path(path).suffix.lower() in (".jpg", ".jpeg")
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor(), bbox_inches="tight",
                **({"pil_kwargs": {"quality": 92}} if jpg else {}))
    plt.close(fig)


LEGEND = """suite2p view: mouse {mouse} ({role})
Predictions: {model_desc}.
Predicted PV / SST = the top {top_k} unlabeled matches of each type (committed call, not novel), ranked by
conformal confidence (how firmly the other type is ruled out), then P(call):
  PV : {n_PV} cells, conformal confidence >= {PV_threshold}  (P(PV)  >= {PV_min_p_call})
  SST: {n_SST} cells, conformal confidence >= {SST_threshold}  (P(SST) >= {SST_min_p_call})

Open
  python -m suite2p  ->  File > Load processed data  ->  {folder}/stat.npy
  Left panel  = shown categories ({n_shown} ROIs);  right panel = everything else ({n_hidden} ROIs)
  Default "A: random" view: SST (labeled + predicted) drawn red, PV in other colours
  All categories: Visualizations > Load custom hue for ROIs > prediction_hue.npy, then press "M"
                  (keep the colormap on "hsv")

GUI custom-hue colours (overlay.png uses its own, more distinct colours; see its legend)
  blue-violet  labeled PV                  {n_lab_pv}
  cyan         predicted PV                {n_pred_pv}
  green-cyan   labeled SST, model says PV  {n_sst_pv}   (also red in the default view: SST label)
  yellow-green labeled PV, model says SST  {n_pv_sst}   (not red in the default view: PV label)
  orange       predicted SST               {n_pred_sst}
  red          labeled SST                 {n_lab_sst}

Look up a clicked ROI (its index in the GUI) in categories.csv (unit_id column).
iscell.npy column 1 holds P(call) for shown ROIs, so the GUI probability slider filters by confidence.
"""


def export_mouse(mouse: str, role: str, pred_all: pd.DataFrame, data_dir: Path, out_root: Path,
                 top_k: int, model_desc: str) -> dict:
    folder = next(p for p in data_dir.iterdir() if p.name.split("_")[0] == mouse)
    out = out_root / mouse
    out.mkdir(parents=True, exist_ok=True)
    for f in COPY_FILES:
        shutil.copy2(folder / f, out / f)

    stat = np.load(folder / "stat.npy", allow_pickle=True)
    ops = np.load(folder / "ops.npy", allow_pickle=True).item()
    n_rois = len(stat)

    pred = categorize(pred_all[pred_all["mouse_id"].astype(str) == mouse], top_k)
    roi_cat = np.full(n_rois, HIDDEN, dtype=object)
    roi_cat[pred["unit_id"].values] = pred["category"].values
    p_call = np.zeros(n_rois, np.float32)
    p_call[pred["unit_id"].values] = pred["confidence"].values
    shown = roi_cat != HIDDEN

    iscell = np.column_stack([shown.astype(np.float32), np.where(shown, p_call, 0.0)])
    is_sst = np.isin(roi_cat, ["labeled SST", "predicted SST", "labeled SST, model says PV"])   # red = SST label / SST call
    redcell = np.column_stack([is_sst.astype(np.float32), is_sst.astype(np.float32)])
    hue = np.array([CATEGORIES.get(c, 0.0) for c in roi_cat], np.float32)
    np.save(out / "iscell.npy", iscell)
    np.save(out / "redcell.npy", redcell)
    np.save(out / "prediction_hue.npy", hue)

    cols = ["unit_id", "category", "cell_type", "prediction", "confidence", "p_pv", "p_sst", "p_sst_ci_low",
            "p_sst_ci_high", "run_agreement", "conformal_set", "pvalue_PV", "pvalue_SST", "conformal_confidence", "credibility", "novelty", "is_novel", "top_match",
            "suite2p_prob"]
    pred[cols].sort_values(["category", "confidence"], ascending=[True, False]) \
        .to_csv(out / "categories.csv", index=False)
    top = top_table(pred)
    top.to_csv(out / "top_matches.csv", index=False)
    stale = out / "top10_unlabeled.csv"
    if stale.exists():
        stale.unlink()
    summary = type_summary(top)

    counts = {c: int((roi_cat == c).sum()) for c in CATEGORIES}
    thr = lambda c: f"conf≥{summary[c + '_threshold']:.3f}" if summary[f"n_{c}"] else "none"
    overlay_png(stat, ops, roi_cat,
                f"Mouse {mouse} ({role}): {model_desc}\n"
                f"Top {top_k} unlabeled matches per type: PV {summary['n_PV']} ({thr('PV')}), "
                f"SST {summary['n_SST']} ({thr('SST')})", out / "overlay.png")
    (out / "legend.txt").write_text(LEGEND.format(
        mouse=mouse, role=role, model_desc=model_desc, top_k=top_k, folder=out, **summary,
        n_shown=int(shown.sum()), n_hidden=int((~shown).sum()), n_lab_pv=counts["labeled PV"],
        n_pred_pv=counts["predicted PV"], n_sst_pv=counts["labeled SST, model says PV"], n_pv_sst=counts["labeled PV, model says SST"],
        n_pred_sst=counts["predicted SST"], n_lab_sst=counts["labeled SST"]))

    # Sanity checks
    assert iscell.shape[0] == hue.shape[0] == n_rois == np.load(out / "F.npy", mmap_mode="r").shape[0]
    assert counts["labeled PV"] + counts["labeled SST"] + counts["labeled PV, model says SST"] + counts["labeled SST, model says PV"] == \
        int(pred["cell_type"].isin(["PV", "SST"]).sum())
    return {"mouse": mouse, "role": role, "n_rois": n_rois, "n_classified": len(pred), **counts, "top": top,
            "summary": summary}


def write_summary(out_dir: Path, roles: dict) -> pd.DataFrame:
    """Per-type counts and thresholds for every mouse folder exported under out_dir."""
    rows = [{"mouse": d.name, "role": roles.get(d.name, "mouse"), **type_summary(pd.read_csv(d / "top_matches.csv"))}
            for d in sorted(out_dir.iterdir()) if (d / "top_matches.csv").is_file()]
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "top_matches_summary.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(MODELS), default="lomo",
                        help="'lomo': leave-one-mouse-out predictions; 'all': model trained on all mice")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--mice", nargs="+", default=["5950", "5882"])
    parser.add_argument("--top-k", type=int, default=5, help="Most confident unlabeled matches shown per type")
    args = parser.parse_args()

    pred_file, subdir, model_desc = MODELS[args.model]
    out_dir = Path(args.out_dir) / subdir
    pred_all = pd.read_csv(PRED_DIR / pred_file)
    pred_all["is_novel"] = pred_all["is_novel"].astype(bool)
    roles = {"5950": "best LOMO mouse", "5882": "worst LOMO mouse"}
    results = [export_mouse(m, roles.get(m, "mouse"), pred_all, Path(args.data_dir), out_dir,
                            args.top_k, model_desc) for m in args.mice]
    summary = write_summary(out_dir, roles)

    pd.set_option("display.width", 200)
    for r in results:
        print(f"\n=== {r['mouse']} ({r['role']}): {r['n_rois']} ROIs, {r['n_classified']} classified ===")
        print({k: r[k] for k in CATEGORIES})
        print(r["top"].round(3).to_string(index=False))
    print("\nPer-type counts and effective thresholds:\n", summary.to_string(index=False))
    print(f"\nSaved view folders to {out_dir}")


if __name__ == "__main__":
    main()
