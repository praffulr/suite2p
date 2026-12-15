"""Experiment 5 (whole-day session models): figures, embedding statistics and the data behind the report page.

Inputs: exp5_session_embedding/results/phase1/ (metrics.csv, <variant>/predictions.csv, timing.csv,
embeddings_seed<k>.npz). Nothing is retrained.

Embedding statistics (session models only; each fold's model embeds only its own held-out mouse, so all statistics
are computed within one held-out mouse, then averaged over 5 folds x 3 seeds):
  same_cell   share of days whose nearest neighbour (cosine) is another day of the same cell
  purity      share of the 5 nearest days *from other cells* that have the same cell type
  base        the same share for random neighbours from other cells (chance level)
Projection for the explorer / figure: PCA of that fold's embeddings, PC1 flipped so that SST is on the right, each
axis scaled to [-1, 1].

Outputs:
  plots/data/exp5_summary.json        everything the report page draws (metrics, timing, PCA points, statistics)
  plots/data/exp5_neighbours.csv      embedding statistics per variant x seed x held-out mouse
  plots/data/exp5_variant_summary.csv per variant: AUROC per session / per cell (mean, min, max over seeds),
                                      final training loss, parameters, seconds and peak GPU memory per fold
  plots/figures/exp5_auroc.png        AUROC per variant, seeds and mean, per session and per cell
  plots/figures/exp5_overfitting.png  transformer d 32 / 64 / 128: final training loss and test AUROC
  plots/figures/exp5_per_mouse.png    AUROC per held-out mouse (per session, mean of 3 seeds)
  plots/figures/exp5_embeddings.png   PCA of the transformer d 32 day embeddings, seed 0, one panel per held-out mouse

Usage (from 2p_classifier/, any env with numpy, pandas, matplotlib):
    python plots/exp5_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "exp5_session_embedding/results/phase1"
DATA, FIG = ROOT / "plots" / "data", ROOT / "plots" / "figures"
VARIANTS = ["window_avg", "window_avg_noneu", "session_attn_d32", "session_attn_d64", "session_attn_d128",
            "session_attn_d64_noneu", "session_tcn_d64", "session_meanpool_d64"]
NAME = {"window_avg": "Window average", "window_avg_noneu": "Window average, no neu",
        "session_attn_d32": "Transformer, d 32", "session_attn_d64": "Transformer, d 64",
        "session_attn_d128": "Transformer, d 128", "session_attn_d64_noneu": "Transformer, d 64, no neu",
        "session_tcn_d64": "Dilated conv, d 64", "session_meanpool_d64": "Mean pooling, d 64"}
MICE = ["5882", "5950", "5952", "5954", "6878"]
PV, SST, ACC, CTRL = "#2a78d6", "#eb6834", "#1c5cab", "#8a919b"
COLS = ["auroc", "precision_PV", "recall_PV", "precision_SST", "recall_SST", "balanced_accuracy", "auroc_without_5882"]


def build_summary() -> tuple[dict, pd.DataFrame]:
    m = pd.read_csv(R / "metrics.csv", dtype={"scope": str})
    d = {"variants": VARIANTS, "mice": MICE, "metrics": [], "timing": [], "emb": {}, "embstats": []}
    for r in m.itertuples():
        d["metrics"].append(dict(v=r.variant, s=int(r.seed), u=r.unit, sc=r.scope,
                                 **{c: (None if pd.isna(getattr(r, c)) else round(float(getattr(r, c)), 4))
                                    for c in COLS}))
    for v in VARIANTS:
        for r in pd.read_csv(R / v / "timing.csv").itertuples():
            d["timing"].append(dict(v=v, s=int(r.seed), f=str(r.held_out), sec=round(r.seconds, 1),
                                    gib=round(r.peak_gpu_gib, 2), p=int(r.n_params), loss=round(r.final_loss, 4)))
        p = pd.read_csv(R / v / "predictions.csv")
        for seed in (0, 1, 2):
            f = R / v / f"embeddings_seed{seed}.npz"
            if not f.exists():
                continue                                   # window models have no session embedding
            z, ps = np.load(f), p[p.seed == seed].set_index("session")
            for mouse in MICE:
                ids, E = z[f"{mouse}_ids"], z[f"{mouse}_emb"].astype(float)
                q = ps.loc[ids]
                X = E - E.mean(0)
                _, S, Vt = np.linalg.svd(X, full_matrices=False)
                xy, ev = X @ Vt[:2].T, (S ** 2 / (S ** 2).sum())[:2]
                if xy[q.y.values == 1, 0].mean() < xy[q.y.values == 0, 0].mean():
                    xy[:, 0] *= -1
                xy /= np.abs(xy).max(0)
                d["emb"][f"{v}|{seed}|{mouse}"] = dict(
                    ev=[round(e, 3) for e in ev],
                    pts=[[round(a, 3), round(b, 3), int(y), int(c), int(u), int(dy), round(float(lg), 2)]
                         for (a, b), y, c, u, dy, lg in zip(xy, q.y, q.cell, q.unit_id, q.day, q.logit)])
                En = E / np.linalg.norm(E, axis=1, keepdims=True)
                Sm = En @ En.T
                np.fill_diagonal(Sm, -9)
                cell, y = q.cell.values, q.y.values
                same_cell = float((cell[Sm.argmax(1)] == cell).mean())
                Sx = Sm.copy()
                Sx[cell[:, None] == cell[None, :]] = -9
                k = np.argsort(-Sx, 1)[:, :5]
                purity = float((y[k] == y[:, None]).mean())
                base = float(np.mean([((y == y[i]) & (cell != cell[i])).sum() / (cell != cell[i]).sum()
                                      for i in range(len(y))]))
                d["embstats"].append(dict(v=v, s=seed, f=mouse, n=len(ids), same_cell=round(same_cell, 3),
                                          purity=round(purity, 3), base=round(base, 3)))
    return d, m


def variant_summary(d: dict, m: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame(d["timing"])
    rows = []
    for v in VARIANTS:
        r = dict(variant=v, name=NAME[v])
        for unit, lab in (("session", "session"), ("cell_day_mean", "cell")):
            a = m[(m.variant == v) & (m.unit == unit) & (m.scope == "pooled")].auroc
            r |= {f"auroc_{lab}_mean": a.mean(), f"auroc_{lab}_min": a.min(), f"auroc_{lab}_max": a.max()}
        tv = t[t.v == v]
        r |= dict(final_loss=tv.loss.mean(), n_params=int(tv.p.iloc[0]), seconds_per_fold=tv.sec.mean(),
                  peak_gpu_gib=tv.gib.mean())
        rows.append(r)
    return pd.DataFrame(rows)


def figures(d: dict, m: pd.DataFrame, vs: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    # 1. AUROC per variant
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, constrained_layout=True)
    order = vs.sort_values("auroc_session_mean").variant.tolist()
    for ax, unit, title in ((axes[0], "session", "Per session (each day alone)"),
                            (axes[1], "cell_day_mean", "Per cell (mean of 3 day logits)")):
        for i, v in enumerate(order):
            a = m[(m.variant == v) & (m.unit == unit) & (m.scope == "pooled")].auroc.values
            c = CTRL if v.startswith("window") else ACC
            ax.hlines(i, a.min(), a.max(), color=c, alpha=.5, lw=2)
            ax.scatter(a, [i] * len(a), color=c, s=14, alpha=.8)
            ax.scatter(a.mean(), i, color=c, s=60, edgecolor="white", zorder=3)
            ax.text(0.952, i, f"{a.mean():.3f}", va="center", fontsize=8.5)
        ax.set_xlim(0.70, 0.96)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("LOMO AUROC, pooled (small dots: seeds 0-2; large: mean)")
        ax.grid(axis="x", color="#eee")
    axes[0].set_yticks(range(len(order)), [NAME[v] for v in order])
    fig.suptitle("Exp5: whole-day session models (blue) vs the window-average control (grey), no pop", fontsize=11)
    fig.savefig(FIG / "exp5_auroc.png", dpi=130)
    plt.close(fig)
    # 2. overfitting
    of = ["session_attn_d32", "session_attn_d64", "session_attn_d128"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    x = np.arange(3)
    axes[0].bar(x, vs.set_index("variant").loc[of, "final_loss"], color=ACC, width=0.45)
    axes[0].set_title("Final training loss (mean of 5 folds x 3 seeds)", fontsize=10)
    for i, v in enumerate(of):
        a = m[(m.variant == v) & (m.unit == "session") & (m.scope == "pooled")].auroc.values
        axes[1].scatter([i] * 3, a, color=ACC, s=18, alpha=.8)
        axes[1].scatter(i, a.mean(), color=ACC, s=60, edgecolor="white", zorder=3)
    axes[1].set_title("Test AUROC per session (seeds and mean)", fontsize=10)
    for ax in axes:
        ax.set_xticks(x, ["d 32", "d 64", "d 128"])
        ax.grid(axis="y", color="#eee")
    fig.savefig(FIG / "exp5_overfitting.png", dpi=130)
    plt.close(fig)
    # 3. per mouse
    h = (m[(m.unit == "session") & m.scope.isin(MICE + ["pooled"])].groupby(["variant", "scope"]).auroc.mean()
         .unstack().loc[VARIANTS, MICE + ["pooled"]])
    fig, ax = plt.subplots(figsize=(8, 4.3), constrained_layout=True)
    im = ax.imshow(h.values, cmap="Blues", vmin=0.7, vmax=1.0, aspect="auto")
    for (r, c), val in np.ndenumerate(h.values):
        ax.text(c, r, f"{val:.3f}", ha="center", va="center", fontsize=8, color="white" if val > 0.86 else "black")
    ax.set_xticks(range(6), MICE + ["pooled"])
    ax.set_yticks(range(len(VARIANTS)), [NAME[v] for v in VARIANTS])
    fig.colorbar(im, ax=ax, shrink=.8, label="AUROC per session, mean of 3 seeds")
    fig.savefig(FIG / "exp5_per_mouse.png", dpi=130)
    plt.close(fig)
    # 4. embeddings
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8), constrained_layout=True)
    for ax, mouse in zip(axes, MICE):
        e = d["emb"][f"session_attn_d32|0|{mouse}"]
        P = np.array(e["pts"])
        for c in np.unique(P[:, 3]):
            q = P[P[:, 3] == c]
            q = q[np.argsort(q[:, 5])]
            ax.plot(q[:, 0], q[:, 1], color="#ccd", lw=0.6, zorder=1)
        ax.scatter(P[:, 0], P[:, 1], c=np.where(P[:, 2] == 1, SST, PV), s=16, edgecolor="white", lw=0.5, zorder=2)
        st = next(s for s in d["embstats"] if s["v"] == "session_attn_d32" and s["s"] == 0 and s["f"] == mouse)
        ax.set_title(f"held-out {mouse}: 5-NN type agreement {st['purity']:.2f} (random {st['base']:.2f})\n"
                     f"nearest = same cell {st['same_cell']:.0%}", fontsize=9)
        ax.set_xlabel(f"PC1 ({e['ev'][0]:.0%} var)")
        ax.set_ylabel(f"PC2 ({e['ev'][1]:.0%} var)")
    fig.suptitle("Exp5 transformer d 32, seed 0: day embeddings of the held-out mouse (blue PV, orange SST; lines join "
                 "a cell's 3 days; axes scaled separately)", fontsize=10.5)
    fig.savefig(FIG / "exp5_embeddings.png", dpi=120)
    plt.close(fig)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    d, m = build_summary()
    (DATA / "exp5_summary.json").write_text(json.dumps(d, separators=(",", ":")))
    es = pd.DataFrame(d["embstats"])
    es.to_csv(DATA / "exp5_neighbours.csv", index=False)
    vs = variant_summary(d, m)
    vs.to_csv(DATA / "exp5_variant_summary.csv", index=False)
    figures(d, m, vs)
    print(es.groupby("v")[["same_cell", "purity", "base"]].mean().round(3))
    print(vs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
