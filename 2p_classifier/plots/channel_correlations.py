"""How redundant are the 4 input channels (spks, dff, pop, neu)? Pairwise correlation per labeled cell.

Input: the signal-window cache used by exp2-4 (results/signal_windows/, utils/signal_windows.py). For each of the 179
labeled cells, all 90 baseline runs are concatenated and the Pearson correlation of every channel pair is computed
  - per frame (15.5 Hz), and
  - on 1-s bins (mean of 16 frames), which ignores sub-second timing differences such as the deconvolution lag.
Correlations are computed within each run and averaged over runs (Fisher z), so differences between runs don't
inflate them. Per pair, the AUROC of the correlation itself for SST vs PV (pooled over the 179 cells) shows whether
the relation between two channels is a cell-type signal (|AUROC - 0.5| large) or just redundancy.

How the channels are derived (utils/signal_windows.run_channels):
  dff  = Fc in noise units, Fc = F - 0.7 * Fneu           (the neuropil-corrected cell trace)
  spks = suite2p deconvolution of Fc, log1p in noise units (a nonlinear function of dff)
  neu  = the cell's neuropil Fneu in noise units
  pop  = mean z-scored spks of the non-cell ROIs            (other ROIs: the only channel not from this cell)

Outputs:
  plots/data/channel_correlations_per_cell.csv   cell x pair x timescale: correlation
  plots/data/channel_correlations_summary.csv    pair x timescale: median and IQR by type, AUROC (SST vs PV)
  plots/figures/channel_correlations.png         correlation matrices (median over cells) and per-pair distributions

Usage (from 2p_classifier/, any env with numpy, pandas, matplotlib, scikit-learn; about 1 min):
    python plots/channel_correlations.py
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "utils"))
from signal_windows import CHANNELS, load  # noqa: E402

DATA, FIG = ROOT / "plots" / "data", ROOT / "plots" / "figures"
PAIRS = list(combinations(range(len(CHANNELS)), 2))
BIN = 16


def corr_rows(x: np.ndarray) -> np.ndarray:
    """Pearson r of every channel pair for one run x (C, T); NaN where a channel is constant."""
    z = x - x.mean(1, keepdims=True)
    sd = np.sqrt((z ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (z @ z.T) / np.outer(sd, sd)
    return np.array([c[i, j] for i, j in PAIRS])


def main() -> None:
    X, cells, run_cell, run_start, run_len = load()
    rows = []
    for c in range(len(cells)):
        per = {"frame": [], "1 s": []}
        for r in np.where(run_cell == c)[0]:
            x = X[:, run_start[r]:run_start[r] + run_len[r]].astype(np.float64)
            per["frame"].append(corr_rows(x))
            n = x.shape[1] // BIN
            per["1 s"].append(corr_rows(x[:, :n * BIN].reshape(len(CHANNELS), n, BIN).mean(2)))
        for scale, v in per.items():
            zr = np.nanmean(np.arctanh(np.clip(np.array(v), -0.999, 0.999)), 0)
            for (i, j), val in zip(PAIRS, np.tanh(zr)):
                rows.append(dict(mouse_id=cells.mouse_id[c], unit_id=cells.unit_id[c], cell_type=cells.cell_type[c],
                                 y=cells.y[c], timescale=scale, pair=f"{CHANNELS[i]}-{CHANNELS[j]}", r=val))
    d = pd.DataFrame(rows)
    DATA.mkdir(parents=True, exist_ok=True)
    d.to_csv(DATA / "channel_correlations_per_cell.csv", index=False)

    summ = []
    for (scale, pair), g in d.groupby(["timescale", "pair"], sort=False):
        q = lambda s: s.quantile([0.25, 0.5, 0.75]).values  # noqa: E731
        a, p, s = q(g.r), q(g.r[g.y == 0]), q(g.r[g.y == 1])
        summ.append(dict(timescale=scale, pair=pair, median_all=a[1], iqr_all=f"{a[0]:.2f}-{a[2]:.2f}",
                         median_PV=p[1], median_SST=s[1], auroc_SST_vs_PV=roc_auc_score(g.y, g.r)))
    summ = pd.DataFrame(summ)
    summ.to_csv(DATA / "channel_correlations_summary.csv", index=False)

    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.6]})
    for ax, (scale, typ) in zip(axes[:3], [("frame", None), ("1 s", 0), ("1 s", 1)]):
        g = d[(d.timescale == scale) & ((d.y == typ) if typ is not None else True)]
        M = np.eye(len(CHANNELS))
        for (i, j) in PAIRS:
            M[i, j] = M[j, i] = g[g.pair == f"{CHANNELS[i]}-{CHANNELS[j]}"].r.median()
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        for (i, j), v in np.ndenumerate(M):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if abs(v) > .6 else "k")
        ax.set_xticks(range(4), CHANNELS)
        ax.set_yticks(range(4), CHANNELS)
        ax.set_title(f"median r, {scale} {'all cells' if typ is None else ('PV' if typ == 0 else 'SST')}", fontsize=10)
    fig.colorbar(im, ax=axes[2], shrink=.8)
    ax = axes[3]
    g = d[d.timescale == "1 s"]
    pairs = [f"{CHANNELS[i]}-{CHANNELS[j]}" for i, j in PAIRS]
    for k, p in enumerate(pairs):
        for t, col, dx in ((0, "#2a78d6", -0.17), (1, "#eb6834", 0.17)):
            v = g[(g.pair == p) & (g.y == t)].r.values
            ax.boxplot(v, positions=[k + dx], widths=0.28, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=col, alpha=.5), medianprops=dict(color="k"))
        a = summ[(summ.timescale == "1 s") & (summ.pair == p)].auroc_SST_vs_PV.iloc[0]
        ax.text(k, 1.02, f"AUROC {a:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(pairs)), pairs, fontsize=9)
    ax.set_ylim(-0.4, 1.08)
    ax.axhline(0, color="#999", lw=.8)
    ax.set_title("1-s correlation per cell (blue PV, orange SST); AUROC of r for SST vs PV", fontsize=10)
    fig.suptitle("Redundancy of the 4 input channels: 179 labeled cells, 90 baseline runs each", fontsize=11)
    fig.savefig(FIG / "channel_correlations.png", dpi=120)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
