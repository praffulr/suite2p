"""Experiment 5, phase 1: PV / SST from a whole recording day of one cell, leave-one-mouse-out.

Input: results/session_inputs/ (build_sessions.py). One sample = one labeled cell on one baseline day (all 30 runs,
12k-47k frames), no population channel, no windows, nothing mixed across days. Channels spks, dff, neu (or spks, dff
for the no-neu ablation), divided by one global label-free scale per channel and clipped at +-20, plus a 0/1
run-start marker channel.

Variants (VARIANTS below)
  session_attn_d{32,64,128}   SessionEncoder with transformer context and attention pooling, embedding size d
  session_attn_d64_noneu      the same without the neu channel
  session_tcn_d64             dilated-convolution context instead of the transformer
  session_meanpool_d64        no context layer, mean pooling (control: averaging local features inside the model)
  window_avg[_noneu]          control on the same inputs: the exp3 InceptionTime (6 modules, BatchNorm) trained on
                              random 256-frame windows inside runs (1500 steps, batch 128, as in exp3); a session's
                              score is the mean logit over its non-overlapping windows

Training (session models): batches of 16 sessions balanced by type (50 / 50) and by mouse within a type; any of the
cell's 3 days; amplitude jitter 0.8-1.2, Gaussian noise 0.05, 30% chance of masking 5% of the frames in 13-frame
spans; AdamW, one-cycle learning rate 1e-3, 600 steps, gradient clipping at 1. Fixed in advance; the model of the
last step is evaluated, nothing is chosen on the held-out mouse.

Evaluation: every session of the held-out mouse gets one logit (> 0 = SST).
  per session      each day scored on its own: the main metric
  per cell         mean of the cell's 3 day logits (secondary; comparable to the earlier all-days averages)

Outputs (exp5_session_embedding/results/phase1[_<tag>]/):
  <variant>/predictions.csv     seed, held-out mouse, session, cell, unit, type, day, logit
  <variant>/embeddings_seed<k>.npz   test-session embeddings (session models)
  <variant>/timing.csv          seconds and peak GPU memory per fold
  <variant>/metrics.csv         that variant: seed x unit (session / cell) x scope (pooled, mean over mice, each mouse)
  metrics.csv                   all variants (written at the end of a multi-variant run, or by --summarize)

Usage (gpu_env, from 2p_classifier/)
-----
    python exp5_session_embedding/run_phase1.py                                  # all variants, seed 0
    python exp5_session_embedding/run_phase1.py --variants session_attn_d64 window_avg --seeds 0 1 2
    python exp5_session_embedding/run_phase1.py --smoke                          # 1 fold, a few steps
    python exp5_session_embedding/run_phase1.py --summarize                      # after parallel per-variant jobs
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path += [str(HERE), str(ROOT / "utils"), str(ROOT / "exp3_CNN")]
from class_metrics import binary_metrics  # noqa: E402
from lomo_torch import DEV, MICE, WindowData, train_classifier  # noqa: E402
from models import make_model  # noqa: E402
from session_models import SessionEncoder  # noqa: E402

IN_DIR = ROOT / "results" / "session_inputs"
CHANNELS = ("spks", "dff", "neu")
CLIP = 20.0
WINDOW = 256

ALL3, NO_NEU = ("spks", "dff", "neu"), ("spks", "dff")
VARIANTS = {
    "session_attn_d64":       dict(kind="session", channels=ALL3, d=64, context="attn", pool="attn"),
    "session_attn_d64_noneu": dict(kind="session", channels=NO_NEU, d=64, context="attn", pool="attn"),
    "session_attn_d32":       dict(kind="session", channels=ALL3, d=32, context="attn", pool="attn"),
    "session_attn_d128":      dict(kind="session", channels=ALL3, d=128, context="attn", pool="attn"),
    "session_tcn_d64":        dict(kind="session", channels=ALL3, d=64, context="tcn", pool="attn"),
    "session_meanpool_d64":   dict(kind="session", channels=ALL3, d=64, context="none", pool="mean"),
    "window_avg":             dict(kind="window", channels=ALL3),
    "window_avg_noneu":       dict(kind="window", channels=NO_NEU),
}


class SessionData:
    """All sessions on the GPU: X (C + 1, N) = selected channels (scaled, clipped) + run-start marker."""

    def __init__(self, channels=ALL3, scaling: str = "global"):
        z = np.load(IN_DIR / "sessions.npz")
        self.sess = pd.read_csv(IN_DIR / "sessions.csv", dtype={"mouse_id": str})
        sc = pd.read_csv(IN_DIR / "scales.csv", dtype={"scope": str}).set_index("scope")
        idx = [CHANNELS.index(c) for c in channels]
        X = z["X"][idx].astype(np.float32)
        self.start, self.length = self.sess["start"].values, self.sess["length"].values
        for i, row in self.sess.iterrows():
            s = sc.loc["global" if scaling == "global" else row["mouse_id"], list(channels)].values.astype(np.float32)
            sl = slice(row["start"], row["start"] + row["length"])
            X[:, sl] /= s[:, None]
        np.clip(X, -CLIP, CLIP, out=X)
        self.run_session, self.run_offset = z["run_session"], z["run_offset"]
        self.run_abs = self.start[self.run_session] + self.run_offset
        nxt = np.append(self.run_offset[1:], 0)
        same = np.append(self.run_session[1:] == self.run_session[:-1], False)
        self.run_len = np.where(same, nxt, self.length[self.run_session]) - self.run_offset
        marker = np.zeros((1, X.shape[1]), np.float32)
        marker[0, self.run_abs] = 1.0
        self.n_sig = len(channels)
        self.channels = list(channels)
        self.X = torch.from_numpy(np.concatenate([X, marker])).to(DEV)
        self.y = self.sess["y"].values
        self.mouse = self.sess["mouse_id"].values
        self.cell = self.sess["cell"].values

    def session(self, i: int) -> torch.Tensor:
        return self.X[:, self.start[i]:self.start[i] + self.length[i]]

    def balanced_sampler(self, sess_ids: np.ndarray, rng: np.random.Generator):
        """Type 50 / 50, then a mouse, a cell and one of its days, uniformly."""
        groups = {yv: [np.unique(self.cell[sess_ids][(self.y[sess_ids] == yv) & (self.mouse[sess_ids] == m)])
                       for m in MICE if ((self.y[sess_ids] == yv) & (self.mouse[sess_ids] == m)).any()]
                  for yv in (0, 1)}
        of_cell = {c: sess_ids[self.cell[sess_ids] == c] for c in np.unique(self.cell[sess_ids])}

        def sample(B: int):
            ys = rng.integers(0, 2, B)
            cells = [rng.choice(groups[yv][rng.integers(len(groups[yv]))]) for yv in ys]
            return np.array([rng.choice(of_cell[c]) for c in cells]), torch.as_tensor(ys, dtype=torch.float32,
                                                                                        device=DEV)
        return sample

    def augment(self, x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """x (C + 1, T): amplitude jitter and noise on the signal channels; 30%: mask 5% of frames in 13-frame spans."""
        x = x.clone()
        n, T = self.n_sig, x.shape[1]
        x[:n] *= torch.empty(n, 1, device=DEV).uniform_(0.8, 1.2, generator=gen)
        x[:n] += 0.05 * torch.randn((n, T), device=DEV, generator=gen)
        if torch.rand(1, device=DEV, generator=gen).item() < 0.3:
            L = 13
            k = max(1, int(0.05 * T / L))
            starts = torch.randint(0, T - L, (k,), device=DEV, generator=gen)
            idx = (starts[:, None] + torch.arange(L, device=DEV)[None]).flatten()
            x[:n, idx] = 0.0
        return x


class SessionWindowData(WindowData):
    """The same inputs cut into 256-frame windows inside runs, for the exp3 window model (no marker channel)."""

    def __init__(self, sd: SessionData):
        cells = sd.sess.drop_duplicates("cell").sort_values("cell")
        self.cells = cells[["mouse_id", "unit_id", "cell_type", "y"]].reset_index(drop=True)
        self.X = sd.X[:sd.n_sig].contiguous()
        self.channels = list(sd.channels)
        self.y = self.cells["y"].values
        self.mouse = self.cells["mouse_id"].values
        self.window = WINDOW
        self.offs = torch.arange(WINDOW, device=DEV)
        self.run_cell = sd.cell[sd.run_session]
        self.run_start, self.run_len = sd.run_abs, sd.run_len
        self.runs_of = {c: np.where(self.run_cell == c)[0] for c in range(len(self.cells))}
        self.amp_ch = list(range(len(self.channels)))


def train_session_model(model, data: SessionData, train_ids, steps, seed, batch, lr=1e-3):
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    sample = data.balanced_sampler(train_ids, rng)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    losses = []
    model.train()
    for _ in range(steps):
        ids, y = sample(batch)
        loss = loss_fn(model([data.augment(data.session(i), gen) for i in ids]), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def score_sessions(model, data: SessionData, ids, batch: int = 8):
    model.eval()
    logits, embs = [], []
    for i in range(0, len(ids), batch):
        xs = [data.session(j) for j in ids[i:i + batch]]
        e = model.embed(xs)
        embs.append(e.float().cpu().numpy())
        logits.append(model.head(e).squeeze(-1).float().cpu().numpy())
    return np.concatenate(logits), np.concatenate(embs)


@torch.no_grad()
def score_sessions_windows(model, wd: SessionWindowData, sd: SessionData, ids, batch: int = 1024):
    """Mean logit over the non-overlapping 256-frame windows inside the runs of each session."""
    model.eval()
    out = np.zeros(len(ids))
    for k, s in enumerate(ids):
        runs = np.where(sd.run_session == s)[0]
        st = np.concatenate([sd.run_abs[r] + np.arange(0, sd.run_len[r] - WINDOW + 1, WINDOW) for r in runs])
        out[k] = np.concatenate([model(wd.windows(st[i:i + batch])).float().cpu().numpy()
                                 for i in range(0, len(st), batch)]).mean()
    return out


def metrics_table(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (variant, seed), g in pred.groupby(["variant", "seed"]):
        cell = g.groupby(["mouse_id", "cell"], as_index=False).agg(y=("y", "first"), logit=("logit", "mean"))
        for unit, d in (("session", g), ("cell_day_mean", cell)):
            per_mouse = {m: binary_metrics(dm["y"], dm["logit"]) for m, dm in d.groupby("mouse_id")}
            rows.append({"variant": variant, "seed": seed, "unit": unit, "scope": "pooled",
                         **binary_metrics(d["y"], d["logit"])})
            rows.append({"variant": variant, "seed": seed, "unit": unit, "scope": "mean_over_mice",
                         "auroc": np.mean([r["auroc"] for r in per_mouse.values()]),
                         "auroc_without_5882": np.mean([r["auroc"] for m, r in per_mouse.items() if m != "5882"]),
                         "balanced_accuracy": np.mean([r["balanced_accuracy"] for r in per_mouse.values()])})
            rows += [{"variant": variant, "seed": seed, "unit": unit, "scope": m, **r} for m, r in per_mouse.items()]
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=600, help="session models")
    ap.add_argument("--batch", type=int, default=16, help="session models: sessions per step")
    ap.add_argument("--window-steps", type=int, default=1500)
    ap.add_argument("--scaling", choices=("global", "mouse"), default="global")
    ap.add_argument("--folds", nargs="+", default=list(MICE), help="held-out mice")
    ap.add_argument("--tag", default="")
    ap.add_argument("--smoke", action="store_true", help="1 fold (5950), 20 / 40 steps, batch 4")
    ap.add_argument("--summarize", action="store_true",
                    help="only rebuild metrics.csv from every <variant>/predictions.csv in the output folder")
    args = ap.parse_args()
    if args.smoke:
        args.folds, args.steps, args.window_steps, args.batch = ["5950"], 20, 40, 4
        args.tag = args.tag or "smoke"
    out = HERE / "results" / ("phase1" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        return summarize(out)
    print(f"[phase1] device {DEV}{' ' + torch.cuda.get_device_name(0) if DEV.type == 'cuda' else ''}; "
          f"variants {args.variants}; seeds {args.seeds}; folds {args.folds}; out {out}", flush=True)

    data_cache = {}
    all_pred = []
    for name in args.variants:
        v = VARIANTS[name]
        if v["channels"] not in data_cache:
            data_cache.clear()
            torch.cuda.empty_cache()
            data_cache[v["channels"]] = SessionData(v["channels"], args.scaling)
        sd = data_cache[v["channels"]]
        wd = SessionWindowData(sd) if v["kind"] == "window" else None
        vdir = out / name
        vdir.mkdir(exist_ok=True)
        preds, timing = [], []
        for seed in args.seeds:
            embs = {}
            for held in args.folds:
                t0 = time.time()
                if DEV.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                test_ids = np.where(sd.mouse == held)[0]
                torch.manual_seed(seed)
                if v["kind"] == "session":
                    train_ids = np.where(sd.mouse != held)[0]
                    model = SessionEncoder(sd.n_sig + 1, d=v["d"], context=v["context"], pool=v["pool"]).to(DEV)
                    losses = train_session_model(model, sd, train_ids, args.steps, seed, args.batch)
                    logit, emb = score_sessions(model, sd, test_ids)
                    embs[held] = (test_ids, emb)
                else:
                    train_cells = np.where(wd.mouse != held)[0]
                    model = make_model("inception", sd.n_sig).to(DEV)
                    losses = train_classifier(model, wd, train_cells, args.window_steps, seed)
                    logit = score_sessions_windows(model, wd, sd, test_ids)
                dt = time.time() - t0
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV.type == "cuda" else np.nan
                s = sd.sess.iloc[test_ids]
                p = pd.DataFrame({"variant": name, "seed": seed, "held_out": held, "session": test_ids,
                                  "cell": s["cell"].values, "mouse_id": s["mouse_id"].values,
                                  "unit_id": s["unit_id"].values, "cell_type": s["cell_type"].values,
                                  "y": s["y"].values, "day": s["day"].values, "logit": logit})
                preds.append(p)
                b = binary_metrics(p["y"], p["logit"])
                timing.append({"variant": name, "seed": seed, "held_out": held, "seconds": dt, "peak_gpu_gib": mem,
                               "n_params": sum(q.numel() for q in model.parameters()),
                               "final_loss": float(np.mean(losses[-50:]))})
                print(f"  [{name}] seed {seed} held-out {held}: session AUROC {b['auroc']:.3f}  "
                      f"PV prec/rec {b['precision_PV']:.2f}/{b['recall_PV']:.2f}  "
                      f"SST prec/rec {b['precision_SST']:.2f}/{b['recall_SST']:.2f}  "
                      f"loss {timing[-1]['final_loss']:.3f}  ({dt / 60:.1f} min, peak {mem:.2f} GiB)", flush=True)
                del model
                torch.cuda.empty_cache()
                pd.concat(preds, ignore_index=True).to_csv(vdir / "predictions.csv", index=False)
                pd.DataFrame(timing).to_csv(vdir / "timing.csv", index=False)
            if embs:
                np.savez(vdir / f"embeddings_seed{seed}.npz",
                         **{f"{m}_ids": e[0] for m, e in embs.items()}, **{f"{m}_emb": e[1] for m, e in embs.items()})
        vpred = pd.concat(preds, ignore_index=True)
        metrics_table(vpred).to_csv(vdir / "metrics.csv", index=False)      # each variant writes only its folder
        all_pred.append(vpred)
    if len(args.variants) > 1:
        summarize(out)


def summarize(out: Path) -> None:
    """metrics.csv over all variants found in out/ (safe to run after parallel jobs have finished)."""
    pred = pd.concat([pd.read_csv(f, dtype={"mouse_id": str}) for f in sorted(out.glob("*/predictions.csv"))],
                     ignore_index=True)
    met = metrics_table(pred)
    met.to_csv(out / "metrics.csv", index=False)
    pd.set_option("display.width", 250)
    show = met[(met["scope"].isin(["pooled", "mean_over_mice"]))]
    cols = ["variant", "seed", "unit", "scope", "auroc", "balanced_accuracy", "precision_PV", "recall_PV",
            "precision_SST", "recall_SST"]
    print("\n" + show[[c for c in cols if c in show]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
