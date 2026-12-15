"""Compare the experiment 2 / 3 models with iteration 3 and plot each model's classification axis.

For every finished model folder (exp3_CNN/results/<tag>/, exp2_Siamese/results/<tag>/):
  figures/classifier_axis_seed<k>.png   one panel per held-out mouse (each from its own leave-one-mouse-out model):
        x = the model's cell score (mean logit over the cell's windows; > 0 = SST; the line at 0 is the decision)
        y = first principal component of the cell embeddings orthogonal to the classifier axis (the linear
            head's weights; for the Siamese model, the SST-minus-PV prototype direction), fitted on that fold's
            training cells
        faint markers = the fold's training cells (true type); solid = held-out cells, colour = call, shape = truth
        This is the analogue of the LDA figures (LD1 vs its orthogonal axis) for the window models.
Across models (results/model_comparison/):
  metrics_all_models.csv     per model and seed (and seed ensemble): AUROC per held-out mouse, mean, without
                             5882, pooled, balanced accuracy at 0
  difference_vs_iteration3.csv  bootstrap (2000 resamples of cells within mouse) 95% CI of the AUROC difference
  model_comparison.png       AUROC per held-out mouse for every model, iteration 3 and Stage 0

Usage
-----
    python utils/summarize_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

sys.path.append(str(Path(__file__).resolve().parent))
from plot_lda import PRED_COLORS, SURFACE, TEXT, TEXT_2, _style  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MICE = ("5882", "5950", "5952", "5954", "6878")
OUT = ROOT / "results" / "model_comparison"
ITER3 = ROOT / "results" / "openSetClassifier" / "cells_only_reduced6" / "lomo_predictions_all_rois.csv"
STAGE0 = ROOT / "exp2_Siamese" / "results" / "stage0"
CELLS = ROOT / "results" / "signal_windows" / "cells.csv"
MODELS = {   # tag -> (folder, description); extra-seed folders are merged into their main model
    "minirocket": ("exp3_CNN", "MiniRocket + ridge (4 channels)"),
    "resnet1d": ("exp3_CNN", "1D ResNet (4 channels)"),
    "resnet1d_no_pop": ("exp3_CNN", "1D ResNet without the population channel"),
    "inception": ("exp3_CNN", "InceptionTime (4 channels)"),
    "resnet18_spec_pretrained": ("exp3_CNN", "ResNet-18 on spectrograms, ImageNet-pretrained"),
    "resnet18_spec_scratch": ("exp3_CNN", "ResNet-18 on spectrograms, from scratch"),
    "siamese": ("exp2_Siamese", "Siamese network (1D ResNet encoder, 4 channels)"),
}
EXTRA = {"inception_seeds12": "inception", "siamese_seed1": "siamese"}


def auroc_table(pred: pd.DataFrame, score: str) -> dict:
    r = {f"auroc_{m}": roc_auc_score(g["y"], g[score]) for m, g in pred.groupby("mouse_id")}
    r["auroc_mean"] = np.mean([r[f"auroc_{m}"] for m in MICE])
    r["auroc_mean_without_5882"] = np.mean([r[f"auroc_{m}"] for m in MICE if m != "5882"])
    r["auroc_pooled"] = roc_auc_score(pred["y"], pred[score])
    return r


def load_predictions() -> dict[str, pd.DataFrame]:
    preds = {}
    for tag, (folder, _) in MODELS.items():
        f = ROOT / folder / "results" / tag / "lomo_predictions.csv"
        if f.is_file():
            preds[tag] = pd.read_csv(f, dtype={"mouse_id": str})
    for extra, main in EXTRA.items():
        f = ROOT / MODELS[main][0] / "results" / extra / "lomo_predictions.csv"
        if f.is_file() and main in preds:
            preds[main] = pd.concat([preds[main], pd.read_csv(f, dtype={"mouse_id": str}).assign(model=main)])
    return preds


def reference_predictions() -> dict[str, pd.DataFrame]:
    cells = pd.read_csv(CELLS, dtype={"mouse_id": str})[["mouse_id", "unit_id", "y"]]
    refs = {}
    it3 = pd.read_csv(ITER3, dtype={"mouse_id": str})
    refs["iteration 3 (6 features)"] = cells.merge(it3[["mouse_id", "unit_id", "p_sst"]], on=["mouse_id", "unit_id"])
    for name, label in (("spectral_only", "Stage 0: spectral only"), ("+both", "Stage 0: 6 features + spectral")):
        f = STAGE0 / f"lomo_predictions_{name}.csv"
        if f.is_file():
            s = pd.read_csv(f, dtype={"mouse_id": str})
            refs[label] = cells.merge(s[["mouse_id", "unit_id", "p_sst"]], on=["mouse_id", "unit_id"])
    for r in refs.values():
        r["logit"] = np.log(r["p_sst"].clip(1e-6, 1 - 1e-6) / (1 - r["p_sst"].clip(1e-6, 1 - 1e-6)))
    return refs


def bootstrap_diff(a: pd.DataFrame, b: pd.DataFrame, n: int = 2000, seed: int = 0) -> dict:
    """AUROC(a) - AUROC(b) on the same cells; resampling cells within each mouse."""
    m = a[["mouse_id", "unit_id", "y", "logit"]].merge(b[["mouse_id", "unit_id", "logit"]], on=["mouse_id", "unit_id"],
                                                         suffixes=("_a", "_b"))
    rng = np.random.default_rng(seed)
    groups = [np.where(m["mouse_id"].values == mm)[0] for mm in MICE]
    y, sa, sb = m["y"].values, m["logit_a"].values, m["logit_b"].values

    def stats(idx_per_mouse):
        per = []
        for idx in idx_per_mouse:
            if len(np.unique(y[idx])) < 2:
                return None
            per.append(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))
        allidx = np.concatenate(idx_per_mouse)
        return np.mean(per), roc_auc_score(y[allidx], sa[allidx]) - roc_auc_score(y[allidx], sb[allidx])

    point = stats(groups)
    boots = [s for s in (stats([rng.choice(g, len(g)) for g in groups]) for _ in range(n)) if s is not None]
    boots = np.array(boots)
    return {"diff_mean_over_mice": point[0], "ci_mean_low": np.percentile(boots[:, 0], 2.5),
            "ci_mean_high": np.percentile(boots[:, 0], 97.5), "diff_pooled": point[1],
            "ci_pooled_low": np.percentile(boots[:, 1], 2.5), "ci_pooled_high": np.percentile(boots[:, 1], 97.5)}


# ------------------------------------------------------------------------------
# Classification-axis figure
# ------------------------------------------------------------------------------

def orthogonal_axis(train_emb, test_emb, w):
    u = w / (np.linalg.norm(w) + 1e-12)
    rt = train_emb - np.outer(train_emb @ u, u)
    mu = rt.mean(0)
    _, _, vt = np.linalg.svd(rt - mu, full_matrices=False)
    v = vt[0]
    ys = lambda e: (e - np.outer(e @ u, u) - mu) @ v  # noqa: E731
    return ys(train_emb), ys(test_emb)


def axis_figure(tag: str, folder: str, desc: str, seed: int, y_all: np.ndarray) -> Path | None:
    res = ROOT / folder / "results" / (tag if seed == 0 or tag not in EXTRA.values() else
                                        next(k for k, v in EXTRA.items() if v == tag))
    files = {m: res / f"fold_{m}_seed{seed}.npz" for m in MICE}
    if not all(f.is_file() for f in files.values()):
        return None
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), facecolor=SURFACE)
    for ax, mouse in zip(axes.flat, MICE):
        z = np.load(files[mouse])
        if tag != "siamese":                     # linear head: the cell score is the mean embedding on the axis
            gap = np.abs(z["test_emb"] @ z["w"] + z["b"] - z["test_logit"]).max()
            assert gap < 1e-3 * (1 + np.abs(z["test_logit"]).max()), f"{tag} {mouse}: score off the axis by {gap}"
        ytr, yte = orthogonal_axis(z["train_emb"], z["test_emb"], z["w"])
        _style(ax)
        ax.axvline(0, color=TEXT, linewidth=1.4, zorder=1)
        ty = y_all[z["train_ids"]]
        for t, mk in ((0, "^"), (1, "s")):
            sel = ty == t
            ax.scatter(z["train_logit"][sel], ytr[sel], s=22, marker=mk, c=PRED_COLORS["PV" if t == 0 else "SST"],
                       alpha=0.18, linewidths=0, zorder=1)
        truth, score = y_all[z["test_ids"]], z["test_logit"]
        call = (score > 0).astype(int)
        for t, mk in ((0, "^"), (1, "s")):
            for c in (0, 1):
                sel = (truth == t) & (call == c)
                if sel.any():
                    ax.scatter(score[sel], yte[sel], s=70, marker=mk, c=PRED_COLORS["PV" if c == 0 else "SST"],
                               edgecolors=SURFACE, linewidths=1.0, zorder=3)
        auc = roc_auc_score(truth, score)
        ax.set_title(f"Held-out mouse {mouse}: {(truth == 0).sum()} PV, {(truth == 1).sum()} SST\n"
                     f"AUROC {auc:.3f}   correct calls {(call == truth).sum()}/{len(truth)} "
                     f"(PV {((call == 0) & (truth == 0)).sum()}/{(truth == 0).sum()}, "
                     f"SST {((call == 1) & (truth == 1)).sum()}/{(truth == 1).sum()})", fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("cell score (> 0 = SST)", fontsize=8.5, color=TEXT_2)
        ax.set_ylabel("PC1 of the embedding ⊥ classifier axis", fontsize=8.5, color=TEXT_2)
    leg = axes.flat[5]
    leg.set_axis_off()
    handles = [Line2D([], [], linestyle="", marker=mk, markersize=8, markerfacecolor=PRED_COLORS[c],
                      markeredgecolor=SURFACE, label=f"held-out {t}, called {c}")
               for t, mk in (("PV", "^"), ("SST", "s")) for c in ("PV", "SST")]
    handles += [Line2D([], [], linestyle="", marker=mk, markersize=8, markerfacecolor=PRED_COLORS[t], alpha=0.3,
                       markeredgecolor="none", label=f"training cells of the fold: {t}") for t, mk in (("PV", "^"), ("SST", "s"))]
    handles.append(Line2D([], [], color=TEXT, linewidth=1.4, label="decision: score = 0"))
    leg.legend(handles=handles, fontsize=10, frameon=False, loc="center", labelcolor=TEXT)
    fig.suptitle(f"{desc}: leave-one-mouse-out, seed {seed}\n"
                 "x = the model's cell score (mean over the cell's windows); y = main direction of the cell embeddings "
                 "orthogonal to the classifier axis (fitted per fold on its training cells)",
                 fontsize=12, weight="bold", color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    out = ROOT / folder / "results" / tag / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"classifier_axis_seed{seed}.png"
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------------
# Comparison figure
# ------------------------------------------------------------------------------

def comparison_figure(rows: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 0.55 * len(rows) + 2.2), facecolor=SURFACE)
    _style(ax)
    cols = [f"auroc_{m}" for m in MICE]
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#9085e9"]
    for i, (_, r) in enumerate(rows.iterrows()):
        yv = len(rows) - 1 - i
        for c, m, col in zip(cols, MICE, colors):
            ax.scatter(r[c], yv, s=46, color=col, zorder=3, label=m if i == 0 else None)
        ax.scatter(r["auroc_pooled"], yv, s=120, marker="|", color=TEXT, linewidths=2.5, zorder=4,
                   label="pooled" if i == 0 else None)
        ax.text(1.005, yv, f"pooled {r['auroc_pooled']:.3f} · mean {r['auroc_mean']:.3f} · w/o 5882 "
                f"{r['auroc_mean_without_5882']:.3f}", va="center", fontsize=8.5, color=TEXT_2,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(list(rows["label"])[::-1], fontsize=9, color=TEXT)
    ax.set_xlim(0.45, 1.01)
    ax.axvline(0.5, color=TEXT_2, linewidth=0.8, linestyle=":")
    ax.set_xlabel("AUROC of the held-out mouse (leave-one-mouse-out, labeled cells)", fontsize=9, color=TEXT_2)
    ax.legend(fontsize=8.5, frameon=False, loc="lower left", ncol=6, labelcolor=TEXT)
    ax.set_title("PV vs SST: every model on the same 5 leave-one-mouse-out folds (seed ensembles where available)",
                 fontsize=11, weight="bold", color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    y_all = pd.read_csv(CELLS, dtype={"mouse_id": str})["y"].values
    preds, refs = load_predictions(), reference_predictions()

    metric_rows, plot_rows, diff_rows = [], [], []
    for name, r in refs.items():
        plot_rows.append({"label": name, **auroc_table(r, "logit")})
    it3 = refs["iteration 3 (6 features)"]
    for tag, p in preds.items():
        for seed, g in p.groupby("seed"):
            metric_rows.append({"model": tag, "seed": seed, **auroc_table(g, "logit"),
                                "balanced_acc": 0.5 * (((g["logit"] > 0) & (g["y"] == 1)).sum() / (g["y"] == 1).sum()
                                                       + ((g["logit"] <= 0) & (g["y"] == 0)).sum() / (g["y"] == 0).sum())})
        ens = p.groupby(["mouse_id", "unit_id", "y"], as_index=False)["logit"].mean()
        n_seeds = p["seed"].nunique()
        if n_seeds > 1:
            metric_rows.append({"model": tag, "seed": "ensemble", **auroc_table(ens, "logit"),
                                "balanced_acc": 0.5 * (((ens["logit"] > 0) & (ens["y"] == 1)).sum() / (ens["y"] == 1).sum()
                                                       + ((ens["logit"] <= 0) & (ens["y"] == 0)).sum() / (ens["y"] == 0).sum())})
        label = f"{MODELS[tag][1]}" + (f" ({n_seeds} seeds)" if n_seeds > 1 else "")
        plot_rows.append({"label": label, **auroc_table(ens, "logit")})
        diff_rows.append({"model": tag, "seeds": n_seeds, **bootstrap_diff(ens, it3)})
        for seed in sorted(p["seed"].unique()):
            path = axis_figure(tag, MODELS[tag][0], MODELS[tag][1], int(seed), y_all)
            if path:
                print(f"  figure: {path.relative_to(ROOT)}")

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUT / "metrics_all_models.csv", index=False)
    diffs = pd.DataFrame(diff_rows)
    diffs.to_csv(OUT / "difference_vs_iteration3.csv", index=False)
    comparison_figure(pd.DataFrame(plot_rows), OUT / "model_comparison.png")
    pd.set_option("display.width", 250)
    print(metrics.round(3).to_string(index=False))
    print(diffs.round(3).to_string(index=False))
    print(pd.DataFrame(plot_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
