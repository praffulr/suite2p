"""Experiment 2: Siamese network on the 4-channel signal windows, leave-one-mouse-out.

Encoder: the 1D ResNet of experiment 3 (exp3_CNN/models.py) without its classification layer, plus a linear
projection to 64-d. Pair head: P(same type) = sigmoid(MLP([|a - b|, a * b])), trained with binary cross-entropy.

Pair sampling (exp2_Siamese/README.md section 5), per pair:
  anchor    type 50/50, then a training mouse with that type, a cell, a run and a random window position
  partner   same type with probability 0.5; a same-type partner comes from a different mouse 75% of the time,
            an other-type partner from the same mouse 75% of the time; never the anchor cell itself
So "same mouse" makes two windows less likely to be the same type, and mouse identity can't be a shortcut.

Scoring a held-out cell: every window is compared with 16 reference windows of every training cell; window score =
mean P(same | SST references) - mean P(same | PV references); cell score = mean over all its windows (> 0 = SST).

Outputs: exp2_Siamese/results/<tag>/ (same files as exp3_CNN/run_cnn.py)

Usage (gpu_env)
-----
    python exp2_Siamese/siamese.py --seeds 0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parent / "utils"), str(HERE.parent / "exp3_CNN")]
from lomo_torch import DEV, MICE, WindowData, lomo_metrics  # noqa: E402
from models import ResNet1D  # noqa: E402
from signal_windows import CHANNELS, WINDOW, eval_windows  # noqa: E402


class Siamese(nn.Module):
    def __init__(self, cin: int, dim: int = 64):
        super().__init__()
        self.backbone = ResNet1D(cin)
        self.proj = nn.Linear(self.backbone.dim, dim)
        self.pair = nn.Sequential(nn.Linear(2 * dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def embed(self, x):
        return self.proj(self.backbone.embed(x))

    def pair_logit(self, a, b):
        return self.pair(torch.cat([(a - b).abs(), a * b], -1)).squeeze(-1)


def pair_sampler(data: WindowData, train_ids: np.ndarray, rng: np.random.Generator):
    y, mouse = data.y, data.mouse
    by = {(m, t): train_ids[(mouse[train_ids] == m) & (y[train_ids] == t)] for m in MICE for t in (0, 1)}
    by = {k: v for k, v in by.items() if len(v)}
    mice_with = {t: [m for m in MICE if (m, t) in by] for t in (0, 1)}

    def window(cells):
        runs = np.array([rng.choice(data.runs_of[c]) for c in cells])
        return data.run_start[runs] + (rng.random(len(cells)) * (data.run_len[runs] - WINDOW + 1)).astype(int)

    def sample(B: int):
        a_cells, b_cells, same = [], [], rng.random(B) < 0.5
        for i in range(B):
            t = int(rng.integers(2))
            m = mice_with[t][rng.integers(len(mice_with[t]))]
            a = rng.choice(by[(m, t)])
            t_b = t if same[i] else 1 - t
            want_same_mouse = rng.random() < (0.25 if same[i] else 0.75)
            pool_mice = [mm for mm in mice_with[t_b] if (mm == m) == want_same_mouse]
            if want_same_mouse and same[i] and len(by[(m, t)]) < 2:
                pool_mice = []
            if not pool_mice:                                     # fall back to any mouse with that type
                pool_mice = mice_with[t_b]
            mb = pool_mice[rng.integers(len(pool_mice))]
            cand = by[(mb, t_b)]
            cand = cand[cand != a] if len(cand) > 1 else cand
            a_cells.append(a)
            b_cells.append(rng.choice(cand))
        return (data.windows(window(a_cells)), data.windows(window(b_cells)),
                torch.as_tensor(same, dtype=torch.float32, device=DEV))
    return sample


def train(model: Siamese, data: WindowData, train_ids: np.ndarray, steps: int, seed: int, batch: int = 128,
          lr: float = 1e-3) -> list[float]:
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    sample = pair_sampler(data, train_ids, rng)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    model.train()
    for _ in range(steps):
        xa, xb, same = sample(batch)
        e = model.embed(torch.cat([data.augment(xa, gen), data.augment(xb, gen)]))
        loss = loss_fn(model.pair_logit(e[:batch], e[batch:]), same)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def embed_windows(model, data, cell_ids, max_per_cell=None, seed=0, batch=1024):
    model.eval()
    starts, owners = eval_windows(data.run_cell, data.run_start, data.run_len, cell_ids, max_per_cell, seed)
    emb = torch.cat([model.embed(data.windows(starts[i:i + batch])) for i in range(0, len(starts), batch)])
    return emb, owners


@torch.no_grad()
def score_cells(model, data, cell_ids, ref_emb, ref_y, max_per_cell=None, seed=0):
    """Mean over windows of [mean P(same | SST refs) - mean P(same | PV refs)], and the mean embedding per cell."""
    emb, owners = embed_windows(model, data, cell_ids, max_per_cell, seed)
    sst, pv = ref_emb[ref_y == 1], ref_emb[ref_y == 0]
    scores = []
    for i in range(0, len(emb), 256):
        e = emb[i:i + 256]

        def sim(refs):
            a = e[:, None, :].expand(-1, len(refs), -1)
            b = refs[None].expand(len(e), -1, -1)
            return torch.sigmoid(model.pair_logit(a, b)).mean(1)
        scores.append((sim(sst) - sim(pv)).cpu().numpy())
    scores, emb = np.concatenate(scores), emb.cpu().numpy()
    pos = {c: i for i, c in enumerate(cell_ids)}
    idx = np.array([pos[c] for c in owners])
    n = np.bincount(idx, minlength=len(cell_ids))
    cell_score = np.bincount(idx, weights=scores, minlength=len(cell_ids)) / n
    cell_emb = np.stack([np.bincount(idx, weights=emb[:, j], minlength=len(cell_ids)) for j in range(emb.shape[1])], 1) / n[:, None]
    return cell_score, cell_emb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--channels", nargs="+", default=list(CHANNELS), choices=list(CHANNELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--tag", default="siamese")
    args = parser.parse_args()
    out_dir = HERE / "results" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    data = WindowData(args.channels)
    print(f"[{args.tag}] channels {args.channels}, {args.steps} steps, seeds {args.seeds}", flush=True)

    rows, timing = [], []
    for seed in args.seeds:
        for held in MICE:
            t0 = time.time()
            torch.manual_seed(seed)
            test_ids, train_ids = np.where(data.mouse == held)[0], np.where(data.mouse != held)[0]
            model = Siamese(len(args.channels)).to(DEV)
            losses = train(model, data, train_ids, args.steps, seed)
            ref_emb, ref_owner = embed_windows(model, data, train_ids, max_per_cell=16, seed=seed + 1)
            ref_y = torch.as_tensor(data.y[ref_owner], device=DEV)
            test_score, test_emb = score_cells(model, data, test_ids, ref_emb, ref_y)
            train_score, train_emb = score_cells(model, data, train_ids, ref_emb, ref_y, max_per_cell=32, seed=seed)
            w = train_emb[data.y[train_ids] == 1].mean(0) - train_emb[data.y[train_ids] == 0].mean(0)   # prototype axis
            np.savez(out_dir / f"fold_{held}_seed{seed}.npz", test_ids=test_ids, test_logit=test_score,
                     test_emb=test_emb, train_ids=train_ids, train_logit=train_score, train_emb=train_emb, w=w, b=0.0,
                     losses=np.array(losses))
            dt = time.time() - t0
            timing.append({"seed": seed, "held_out": held, "seconds": dt})
            print(f"  [{args.tag}] seed {seed} held-out {held}: AUROC {roc_auc_score(data.y[test_ids], test_score):.3f}  "
                  f"final loss {np.mean(losses[-50:]):.3f}  ({dt / 60:.1f} min)", flush=True)
            rows.append(pd.DataFrame({"model": args.tag, "seed": seed, "mouse_id": held,
                                      "unit_id": data.cells["unit_id"].values[test_ids],
                                      "cell_type": data.cells["cell_type"].values[test_ids],
                                      "y": data.y[test_ids], "logit": test_score}))
            del model
            torch.cuda.empty_cache()
    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(out_dir / "lomo_predictions.csv", index=False)
    pd.DataFrame(timing).to_csv(out_dir / "timing.csv", index=False)
    met = lomo_metrics(pred)
    met.insert(0, "model", args.tag)
    met.to_csv(out_dir / "metrics.csv", index=False)
    pd.set_option("display.width", 220)
    print(met.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
