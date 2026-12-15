"""Window-by-window logits of three held-out cells: the most confident, the median and the least confident.

Model: the exp3 InceptionTime leave-one-mouse-out fold models of seed 0 (4 channels spks, dff, pop, neu; 256-frame
windows), saved in exp3_CNN/results/inception_occlusion/models/. Exp5 did not save its weights, so these are the
models used. Each held-out cell is scored on every non-overlapping 256-frame window of every baseline run, exactly as
in the LOMO evaluation (utils/signal_windows.eval_windows); the cell means are checked against the saved
`windows_mean` scores (exp3_CNN/results/inception_occlusion/scoring_predictions.csv).

Cells are ranked by |mean logit| over all 179 held-out cells; the top, middle (rank 89) and bottom cell are plotted,
one panel per recording day. x = time within the day's session (the day's runs placed back to back, window centre);
grey verticals = run boundaries; black line = the day's mean logit.

Outputs:
  plots/data/window_logits_exp3_seed0.csv        every window: mouse, cell, unit, y, run, day, window index, start, logit
  plots/data/window_logits_exp3_seed0_picks.csv  the three selected cells with their mean logit and window count
  plots/figures/window_logits_exp3_seed0.png

Usage (gpu_env, from 2p_classifier/; about 2 min on CPU):
    python plots/window_logits.py              # scores the windows (cached in plots/data) and plots
    python plots/window_logits.py --replot     # plot from the cached csv only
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
DATA, FIG = ROOT / "plots" / "data", ROOT / "plots" / "figures"
OUT = DATA / "window_logits_exp3_seed0.csv"
FPS, WIN = 15.49, 256
PV, SST = "#2a78d6", "#eb6834"


def score() -> pd.DataFrame:
    import torch
    sys.path += [str(ROOT / "exp3_CNN"), str(ROOT / "utils")]
    from lomo_torch import DEV, MICE, WindowData
    from models import make_model
    from signal_windows import CHANNELS, run_days

    data, days = WindowData(CHANNELS), run_days()
    rows = []
    for held in MICE:
        m = make_model("inception", len(CHANNELS)).to(DEV)
        m.load_state_dict(torch.load(ROOT / f"exp3_CNN/results/inception_occlusion/models/fold_{held}_seed0.pt",
                                     map_location=DEV))
        m.eval()
        for c in np.where(data.mouse == held)[0]:
            for r in data.runs_of[c]:
                s = data.run_start[r] + np.arange(0, data.run_len[r] - WIN + 1, WIN)
                with torch.no_grad():
                    lg = m(data.windows(s)).float().cpu().numpy().ravel()
                rows.append(pd.DataFrame(dict(mouse=held, cell=c, unit=data.cells["unit_id"].values[c], y=data.y[c],
                                              run=r, day=days[r], wi=np.arange(len(s)),
                                              start_in_run=s - data.run_start[r], logit=lg)))
    return pd.concat(rows, ignore_index=True)


def plot(df: pd.DataFrame) -> None:
    saved = pd.read_csv(ROOT / "exp3_CNN/results/inception_occlusion/scoring_predictions.csv", dtype={"mouse_id": str})
    saved = saved[(saved.rule == "windows_mean") & (saved.seed == 0)]
    cm = df.groupby(["mouse", "cell", "unit", "y"], as_index=False).logit.agg(mean="mean", n="size")
    chk = cm.merge(saved, left_on=["mouse", "unit"], right_on=["mouse_id", "unit_id"])
    print(f"check against saved windows_mean: {len(chk)} cells, max |diff| {np.abs(chk['mean'] - chk['logit']).max():.2e}")
    cm["conf"] = cm["mean"].abs()
    cm = cm.sort_values("conf").reset_index(drop=True)
    picks = [("Most confident", cm.iloc[-1]), ("Median confidence", cm.iloc[len(cm) // 2]),
             ("Least confident", cm.iloc[0])]
    pd.DataFrame([dict(pick=k, mouse=c.mouse, unit=c.unit, true_type="SST" if c.y else "PV",
                       called="SST" if c["mean"] > 0 else "PV", mean_logit=c["mean"], n_windows=c.n)
                  for k, c in picks]).to_csv(DATA / "window_logits_exp3_seed0_picks.csv", index=False)

    fig, axes = plt.subplots(3, 3, figsize=(15, 9.5), sharey="row", constrained_layout=True)
    for i, (lab, c) in enumerate(picks):
        d = df[df.cell == c.cell]
        for j, day in enumerate(sorted(d.day.unique())):
            ax, dd = axes[i, j], d[d.day == day].sort_values(["run", "wi"])
            t, off, bounds = [], 0, []
            for _, g in dd.groupby("run", sort=True):
                t += list((off + g.start_in_run + WIN / 2) / FPS / 60)
                bounds.append(off / FPS / 60)
                off += g.start_in_run.max() + WIN
            t, lg = np.array(t), dd.logit.values
            for b in bounds[1:]:
                ax.axvline(b, color="#d0d4da", lw=0.6, zorder=0)
            ax.axhline(0, color="#555", lw=1)
            ax.plot(t, lg, color="#9aa1aa", lw=0.6, zorder=2)
            ax.scatter(t, lg, c=np.where(lg > 0, SST, PV), s=14, lw=0, zorder=3)
            ax.axhline(lg.mean(), color="k", lw=1.6, zorder=4)
            ax.set_title(f"day {day}: {len(lg)} windows, mean {lg.mean():+.2f}, {np.mean(lg > 0) * 100:.0f}% > 0",
                         fontsize=10)
            ax.grid(axis="y", color="#eee")
            if i == 2:
                ax.set_xlabel("time in session (min; grey lines = run boundaries)")
        axes[i, 0].set_ylabel(f"{lab}\nmouse {c.mouse} unit {c.unit}\ntrue {'SST' if c.y else 'PV'}, called "
                              f"{'SST' if c['mean'] > 0 else 'PV'}\ncell mean {c['mean']:+.2f}\n\n"
                              "window logit (>0 = SST)", fontsize=10)
    fig.suptitle("Exp3 InceptionTime (LOMO, seed 0, 4 channels): logit of every non-overlapping 256-frame window, per "
                 "recording day.\nBlack line = day mean; dot colour = side of the threshold (orange SST, blue PV). "
                 "Cells ranked by |mean logit| over all 179 held-out cells.", fontsize=11)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "window_logits_exp3_seed0.png", dpi=110)
    print(pd.read_csv(DATA / "window_logits_exp3_seed0_picks.csv").round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replot", action="store_true", help="plot from the cached csv without rescoring")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.replot and OUT.exists():
        df = pd.read_csv(OUT, dtype={"mouse": str})
    else:
        df = score()
        df.to_csv(OUT, index=False)
    df["mouse"] = df["mouse"].astype(str)
    plot(df)


if __name__ == "__main__":
    main()
