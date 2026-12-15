"""Leave-one-mouse-out training and evaluation of window models on the GPU (experiments 2 and 3).

Shared pieces:
  WindowData       the signal-window cache (utils/signal_windows.py) on the GPU, with window cutting
  balanced_sampler random training windows, balanced by type and by mouse (each training mouse and type equally
                   often, any of the cell's baseline runs, random position in the run)
  augment          amplitude jitter (not on the population channel), Gaussian noise, 5% time masking
  cell_outputs     per-cell mean logit and mean embedding over windows
  lomo_metrics     per held-out mouse and pooled AUROC, balanced accuracy at logit 0

No setting is tuned on the held-out mouse: training length, learning rate and augmentation are fixed in advance
and the model of the last step is evaluated.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.append(str(Path(__file__).resolve().parent))
from signal_windows import CHANNELS, WINDOW, eval_windows, load  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MICE = ("5882", "5950", "5952", "5954", "6878")


class WindowData:
    def __init__(self, channels=CHANNELS, window: int = WINDOW):
        X, self.cells, self.run_cell, self.run_start, self.run_len = load()
        self.channels = list(channels)
        self.X = torch.from_numpy(np.ascontiguousarray(X[[CHANNELS.index(c) for c in channels]])).to(DEV)
        self.y = self.cells["y"].values
        self.mouse = self.cells["mouse_id"].values
        self.window = window
        self.offs = torch.arange(window, device=DEV)
        self.runs_of = {c: np.where(self.run_cell == c)[0] for c in range(len(self.cells))}
        self.amp_ch = [i for i, c in enumerate(self.channels) if c != "pop"]

    def windows(self, starts) -> torch.Tensor:
        idx = torch.as_tensor(np.asarray(starts), device=DEV)[:, None] + self.offs[None]
        return self.X[:, idx].permute(1, 0, 2).contiguous()                    # (B, C, W)

    def balanced_sampler(self, cell_ids: np.ndarray, rng: np.random.Generator) -> Callable[[int], tuple]:
        groups = {}
        for yv in (0, 1):
            groups[yv] = [cell_ids[(self.y[cell_ids] == yv) & (self.mouse[cell_ids] == m)]
                          for m in MICE if ((self.y[cell_ids] == yv) & (self.mouse[cell_ids] == m)).any()]

        def sample(B: int):
            ys = rng.integers(0, 2, B)
            cells = np.array([rng.choice(groups[yv][rng.integers(len(groups[yv]))]) for yv in ys])
            runs = np.array([rng.choice(self.runs_of[c]) for c in cells])
            starts = self.run_start[runs] + (rng.random(B) * (self.run_len[runs] - self.window + 1)).astype(int)
            return self.windows(starts), torch.as_tensor(ys, dtype=torch.float32, device=DEV), cells
        return sample

    def augment(self, x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        B, C, W = x.shape
        x = x.clone()
        amp = torch.empty(B, len(self.amp_ch), 1, device=DEV).uniform_(0.8, 1.2, generator=gen)
        x[:, self.amp_ch] *= amp
        x += 0.05 * torch.randn(x.shape, device=DEV, generator=gen)
        mask = torch.rand(B, device=DEV, generator=gen) < 0.3
        if mask.any():
            L = max(1, round(0.05 * W))                                           # 13 frames at W = 256
            start = torch.randint(0, W - L, (B,), device=DEV, generator=gen)
            t = torch.arange(W, device=DEV)[None]
            cut = (t >= start[:, None]) & (t < start[:, None] + L) & mask[:, None]
            x = x.masked_fill(cut[:, None, :], 0.0)
        return x


@torch.no_grad()
def cell_outputs(model, data: WindowData, cell_ids: np.ndarray, max_per_cell: int | None = None,
                 batch: int = 1024, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean logit and mean embedding of each cell over its non-overlapping windows."""
    model.eval()
    starts, owners = eval_windows(data.run_cell, data.run_start, data.run_len, cell_ids, max_per_cell, seed,
                                  getattr(data, "window", WINDOW))
    logits, embs = [], []
    for i in range(0, len(starts), batch):
        e = model.embed(data.windows(starts[i:i + batch]))
        embs.append(e.float().cpu().numpy())
        logits.append(model.head(e).squeeze(-1).float().cpu().numpy())
    logits, embs = np.concatenate(logits), np.concatenate(embs)
    pos = {c: i for i, c in enumerate(cell_ids)}
    idx = np.array([pos[c] for c in owners])
    n = np.bincount(idx, minlength=len(cell_ids))
    cell_logit = np.bincount(idx, weights=logits, minlength=len(cell_ids)) / n
    cell_emb = np.stack([np.bincount(idx, weights=embs[:, j], minlength=len(cell_ids)) for j in range(embs.shape[1])], 1) / n[:, None]
    return cell_logit, cell_emb


def train_classifier(model, data: WindowData, train_ids: np.ndarray, steps: int, seed: int, batch: int = 128,
                     lr: float = 1e-3) -> list[float]:
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    sample = data.balanced_sampler(train_ids, rng)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    losses = []
    model.train()
    for step in range(steps):
        x, y, _ = sample(batch)
        loss = loss_fn(model(data.augment(x, gen)), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    return losses


def run_lomo(name: str, make: Callable[[], torch.nn.Module], data: WindowData, train_fn: Callable, seeds,
             out_dir: Path, head_axis: Callable | None = None, save_models: bool = False) -> pd.DataFrame:
    """Train one model per held-out mouse and seed; save per-cell logits and embeddings.

    train_fn(model, data, train_ids, seed) trains in place and returns the loss curve.
    head_axis(model, train_emb, train_y) -> (w, b): the classifier axis in embedding space for the plots
    (default: the linear head).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, timing = [], []
    for seed in seeds:
        for held in MICE:
            t0 = time.time()
            torch.manual_seed(seed)
            test_ids = np.where(data.mouse == held)[0]
            train_ids = np.where(data.mouse != held)[0]
            model = make().to(DEV)
            losses = train_fn(model, data, train_ids, seed)
            if save_models:
                (out_dir / "models").mkdir(exist_ok=True)
                torch.save(model.state_dict(), out_dir / "models" / f"fold_{held}_seed{seed}.pt")
            test_logit, test_emb = cell_outputs(model, data, test_ids)
            train_logit, train_emb = cell_outputs(model, data, train_ids, max_per_cell=32, seed=seed)
            if head_axis is None:
                w = model.head.weight.detach().cpu().numpy()[0]
                b = float(model.head.bias.detach().cpu().numpy()[0])
            else:
                w, b = head_axis(model, train_emb, data.y[train_ids])
            np.savez(out_dir / f"fold_{held}_seed{seed}.npz", test_ids=test_ids, test_logit=test_logit,
                     test_emb=test_emb, train_ids=train_ids, train_logit=train_logit, train_emb=train_emb, w=w, b=b,
                     losses=np.array(losses))
            auc = roc_auc_score(data.y[test_ids], test_logit)
            dt = time.time() - t0
            timing.append({"seed": seed, "held_out": held, "seconds": dt})
            print(f"  [{name}] seed {seed} held-out {held}: AUROC {auc:.3f}  final loss {np.mean(losses[-50:]):.3f}  "
                  f"({dt / 60:.1f} min)", flush=True)
            rows.append(pd.DataFrame({"model": name, "seed": seed, "mouse_id": held,
                                      "unit_id": data.cells["unit_id"].values[test_ids],
                                      "cell_type": data.cells["cell_type"].values[test_ids],
                                      "y": data.y[test_ids], "logit": test_logit}))
            del model
            torch.cuda.empty_cache()
    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(out_dir / "lomo_predictions.csv", index=False)
    pd.DataFrame(timing).to_csv(out_dir / "timing.csv", index=False)
    return pred


def lomo_metrics(pred: pd.DataFrame, score: str = "logit") -> pd.DataFrame:
    """Per seed: AUROC per held-out mouse, mean over mice, without 5882, pooled; balanced accuracy at 0."""
    rows = []
    for seed, g in pred.groupby("seed"):
        r = {"seed": seed}
        for m, gm in g.groupby("mouse_id"):
            r[f"auroc_{m}"] = roc_auc_score(gm["y"], gm[score])
        r["auroc_mean"] = np.mean([r[f"auroc_{m}"] for m in MICE])
        r["auroc_mean_without_5882"] = np.mean([r[f"auroc_{m}"] for m in MICE if m != "5882"])
        r["auroc_pooled"] = roc_auc_score(g["y"], g[score])
        hard = (g[score] > 0).astype(int)
        r["balanced_acc"] = 0.5 * ((hard[g["y"] == 1] == 1).mean() + (hard[g["y"] == 0] == 0).mean())
        rows.append(r)
    return pd.DataFrame(rows)
