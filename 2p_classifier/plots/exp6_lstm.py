"""Experiment 6 (bidirectional-LSTM session encoder): architecture diagram, comparison with exp5, embedding statistics.

Inputs: exp6_lstm_session/results/lstm_d32/ (after `run_lstm.py --summarize`), exp5_session_embedding/results/phase1/.
Parameter count and receptive field are read from exp6_lstm_session/lstm_models.py.

Outputs:
  exp6_lstm_session/figures/lstm_session_architecture.svg (+ .png with --png)
  plots/data/exp6_comparison.csv          LSTM vs exp5 variants: AUROC per session / per cell (mean, SD over seeds)
  plots/data/exp6_per_mouse.csv           AUROC per held-out mouse, per session
  plots/data/exp6_neighbours.csv          embedding statistics as for exp5 (5-NN type agreement, nearest = same cell)
  plots/figures/exp6_lstm_vs_exp5.png     AUROC per session and per cell, seeds and mean, against exp5

Usage (gpu_env, from 2p_classifier/):
    python plots/exp6_lstm.py [--png] [--diagram-only]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "plots"), str(ROOT / "exp6_lstm_session")]
from diagram_svg import Diagram  # noqa: E402

R6 = ROOT / "exp6_lstm_session/results/lstm_d32"
R5 = ROOT / "exp5_session_embedding/results/phase1"
DATA, FIG = ROOT / "plots" / "data", ROOT / "plots" / "figures"
MICE = ["5882", "5950", "5952", "5954", "6878"]
NAME = {"lstm_d32": "BiLSTM, d 32 (exp6)", "window_avg": "Window average (exp5 control)",
        "session_attn_d32": "Transformer, d 32 (exp5)", "session_meanpool_d64": "Mean pooling, d 64 (exp5)",
        "session_tcn_d64": "Dilated conv, d 64 (exp5)"}


def diagram(png: bool) -> None:
    import torch  # noqa: F401
    from lstm_models import RECEPTIVE_FIELD, LSTMSessionEncoder
    m = LSTMSessionEncoder(4, d=32)
    n = lambda x: sum(p.numel() for p in x.parameters())  # noqa: E731
    stem = [n(m.stem[i]) + n(m.stem[i + 1]) for i in (0, 3, 6)]
    d = Diagram(1700, 560)
    d.title("Experiment 6: bidirectional-LSTM session encoder (d = 32)",
            f"  · {n(m):,} parameters · same data, training and scoring as exp5 · CPU")
    d.group(15, 58, 905, 190, "Light convolutional front end (replaces exp5's 128-channel Inception stem, which is "
                              "too slow on a CPU)")
    y, h = 100, 120
    d.box(25, y, 170, h, "inp", ["One recording day", "4 × T", ("spks · dff · neu", "m"), ("+ run-start marker", "m"),
                                 ("T = 12,150–47,153", "m")], 11.5)
    d.box(215, y, 210, h, "inc", ["Conv1d, k = 9 (0.6 s)", "4 → 16, full frame rate", ("GroupNorm + ReLU", "m"),
                                  (f"{stem[0]:,} params", "m")], 11.5)
    d.box(445, y, 210, h, "down", ["Conv1d, k = 8, stride 4", "16 → 32", ("GroupNorm + ReLU", "m"),
                                   (f"{stem[1]:,} params · T → T/4", "m")], 11.5)
    d.box(675, y, 230, h, "down", ["Conv1d, k = 8, stride 4", "32 → 32", ("GroupNorm + ReLU", "m"),
                                   (f"{stem[2]:,} params · T/4 → T/16", "m")], 11.5)
    d.chain([(25, 170), (215, 210), (445, 210), (675, 230)], y + h / 2)
    d.box(945, y, 220, h, "tok", ["Tokens: L × 32", "L = T/16 = 759–2,947", ("1 token per 1.03 s", "m"),
                                  (f"each sees {RECEPTIVE_FIELD} frames ({RECEPTIVE_FIELD / 15.49:.1f} s)", "m")], 11.5)
    d.arrow((905, y + h / 2), (945, y + h / 2))
    d.box(1195, y, 230, h, "tr", ["Bidirectional LSTM", "1 layer, 16 units per direction", ("forward + backward → 32", "m"),
                                  ("packed: padding skipped", "m"), (f"{n(m.lstm):,} params", "m")], 11.5)
    d.arrow((1165, y + h / 2), (1195, y + h / 2))
    d.box(1455, y, 225, h, "pool", ["Attention pooling", "tanh score per token,", "softmax over the day",
                                    (f"{n(m.score):,} params → 32-d", "m")], 11.5)
    d.arrow((1425, y + h / 2), (1455, y + h / 2))
    d.box(1455, 290, 225, 80, "out", ["Head", "dropout 0.2, linear 32 → 1", ("day logit (> 0 = SST)", "m")], 11.5)
    d.arrow((1567, y + h), (1567, 290))
    d.panel(15, 280, 1410, 265, "How it differs from exp5, and why")
    d.lines(30, 322, [
        "• The front end has 13,104 parameters, 5% of exp5's stem + downsampling (265,152): 3 convolutions (4 → 16 → 32 "
        "→ 32) instead of 3 Inception modules with 128 channels.",
        "  Each token therefore sees 2.8 s of signal (exp5: 9.7 s), with far fewer filters. A gap to exp5 can come "
        "from the front end, not only from the LSTM.",
        "• The LSTM is the context layer: it reads the day's tokens in order, forwards and backwards; attention pooling "
        "then weights the tokens as in exp5.",
        "• Why tokens and not frames: an LSTM steps through time one position at a time. Over 47k frames that is slow "
        "and loses gradient;",
        "  over ≤ 2,947 tokens it is practical (CNN + LSTM hybrids for time series: LSTM-FCN, DeepConvLSTM).",
        "• Training, data and scoring are imported unchanged from exp5 phase 1: 600 steps × 16 sessions, balanced by "
        "type and mouse, AdamW, one-cycle lr 1e-3,",
        "  last step evaluated, leave one mouse out. Compute: CPU only (local GPU unavailable); 5 folds as parallel "
        "processes, 3 threads each.",
        "• Code: exp6_lstm_session/lstm_models.py, run_lstm.py. Diagram: plots/exp6_lstm.py.",
    ], 11.5, step=24)
    d.save(ROOT / "exp6_lstm_session/figures/lstm_session_architecture.svg", png)


def neighbours(rdir: Path, variant: str) -> pd.DataFrame:
    p = pd.read_csv(rdir / "predictions.csv")
    rows = []
    for f in sorted(rdir.glob("embeddings_seed?.npz")):
        seed = int(f.stem[-1])
        z, ps = np.load(f), p[p.seed == seed].set_index("session")
        for mouse in MICE:
            if f"{mouse}_ids" not in z:
                continue
            ids, E = z[f"{mouse}_ids"], z[f"{mouse}_emb"].astype(float)
            q = ps.loc[ids]
            En = E / np.linalg.norm(E, axis=1, keepdims=True)
            Sm = En @ En.T
            np.fill_diagonal(Sm, -9)
            cell, y = q.cell.values, q.y.values
            Sx = Sm.copy()
            Sx[cell[:, None] == cell[None, :]] = -9
            k = np.argsort(-Sx, 1)[:, :5]
            rows.append(dict(v=variant, s=seed, f=mouse, same_cell=float((cell[Sm.argmax(1)] == cell).mean()),
                             purity=float((y[k] == y[:, None]).mean()),
                             base=float(np.mean([((y == y[i]) & (cell != cell[i])).sum() / (cell != cell[i]).sum()
                                                 for i in range(len(y))]))))
    return pd.DataFrame(rows)


def results() -> None:
    m6 = pd.read_csv(R6 / "metrics.csv", dtype={"scope": str})
    m5 = pd.read_csv(R5 / "metrics.csv", dtype={"scope": str})
    m = pd.concat([m6, m5[m5.variant.isin(NAME)]])
    rows = []
    for (v, unit), g in m.groupby(["variant", "unit"]):
        p = g[g.scope == "pooled"]
        rows.append(dict(variant=v, name=NAME[v], unit=unit, seeds=p.seed.nunique(), auroc_pooled=p.auroc.mean(),
                         auroc_pooled_sd=p.auroc.std(), auroc_mean_over_mice=g[g.scope == "mean_over_mice"].auroc.mean(),
                         balanced_accuracy=p.balanced_accuracy.mean(), recall_PV=p.recall_PV.mean(),
                         recall_SST=p.recall_SST.mean()))
    c = pd.DataFrame(rows)
    c.to_csv(DATA / "exp6_comparison.csv", index=False)
    pm = (m[(m.unit == "session") & m.scope.isin(MICE)].groupby(["variant", "scope"]).auroc.mean().unstack()
          .loc[list(NAME), MICE])
    pm.to_csv(DATA / "exp6_per_mouse.csv")
    nb = pd.concat([neighbours(R6, "lstm_d32"), pd.read_csv(DATA / "exp5_neighbours.csv")])
    nb.to_csv(DATA / "exp6_neighbours.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True, constrained_layout=True)
    order = list(NAME)[::-1]
    for ax, unit, title in ((axes[0], "session", "Per session (each day alone)"),
                            (axes[1], "cell_day_mean", "Per cell (mean of 3 day logits)")):
        for i, v in enumerate(order):
            a = m[(m.variant == v) & (m.unit == unit) & (m.scope == "pooled")].auroc.values
            col = "#eb6834" if v == "lstm_d32" else ("#8a919b" if v == "window_avg" else "#1c5cab")
            ax.scatter(a, [i] * len(a), color=col, s=16, alpha=.8)
            ax.scatter(a.mean(), i, color=col, s=70, edgecolor="white", zorder=3)
            ax.text(0.952, i, f"{a.mean():.3f} (n={len(a)})", va="center", fontsize=8.5)
        ax.set_xlim(0.78, 0.97)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", color="#eee")
        ax.set_xlabel("LOMO AUROC, pooled (small: seeds; large: mean)")
    axes[0].set_yticks(range(len(order)), [NAME[v] for v in order])
    fig.suptitle("Exp6 BiLSTM session encoder (orange) vs exp5 models; same data, folds and training", fontsize=11)
    fig.savefig(FIG / "exp6_lstm_vs_exp5.png", dpi=130)
    pd.set_option("display.width", 200)
    print(c.round(3).to_string(index=False))
    print(pm.round(3))
    print(nb.groupby("v")[["same_cell", "purity", "base"]].mean().round(3))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--diagram-only", action="store_true")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    diagram(args.png)
    if not args.diagram_only:
        results()


if __name__ == "__main__":
    main()
