"""Experiment 3, stage A: MiniRocket + ridge classifier, leave-one-mouse-out (CPU).

Per fold: 48 random non-overlapping 256-frame windows per training cell (4 channels), MiniRocket features
(~10k, fitted on the training windows only), standardization, RidgeClassifierCV with sample weights that balance
mouse x type. Each held-out cell is scored by the mean ridge decision value over all its windows. The ridge
coefficients are the classifier axis for the plots (a cell's score = mean scaled features . coef + intercept).

Outputs: exp3_CNN/results/minirocket/ (same files as run_cnn.py)

Usage (gpu_env, runs on CPU)
-----
    python exp3_CNN/minirocket_lomo.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "utils"))
from lomo_torch import MICE, lomo_metrics  # noqa: E402
from signal_windows import WINDOW, eval_windows, load  # noqa: E402

OUT_DIR = HERE / "results" / "minirocket"
PER_CELL_TRAIN = 48


def cut(X: np.ndarray, starts: np.ndarray) -> np.ndarray:
    return X[:, starts[:, None] + np.arange(WINDOW)[None]].transpose(1, 0, 2).astype(np.float32)


def main(seed: int = 0) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X, cells, run_cell, run_start, run_len = load()
    y, mouse = cells["y"].values, cells["mouse_id"].values
    rows, timing = [], []
    for held in MICE:
        t0 = time.time()
        test_ids, train_ids = np.where(mouse == held)[0], np.where(mouse != held)[0]
        tr_starts, tr_owner = eval_windows(run_cell, run_start, run_len, train_ids, PER_CELL_TRAIN, seed)
        mr = MiniRocket(n_kernels=10_000, n_jobs=8, random_state=seed)
        Ztr = mr.fit_transform(cut(X, tr_starts))
        scaler = StandardScaler().fit(Ztr)
        Ztr = scaler.transform(Ztr)
        ytr = y[tr_owner]
        grp = pd.Series(list(zip(mouse[tr_owner], ytr)))
        weight = (1.0 / grp.map(grp.value_counts())).values
        clf = RidgeClassifierCV(alphas=np.logspace(-1, 6, 15)).fit(Ztr, ytr, sample_weight=weight / weight.mean())

        def cell_scores(ids, max_per_cell=None):
            starts, owner = eval_windows(run_cell, run_start, run_len, ids, max_per_cell, seed)
            Z = np.concatenate([scaler.transform(mr.transform(cut(X, starts[i:i + 4000])))
                                for i in range(0, len(starts), 4000)])
            dec = clf.decision_function(Z)
            pos = {c: i for i, c in enumerate(ids)}
            idx = np.array([pos[c] for c in owner])
            n = np.bincount(idx, minlength=len(ids))
            emb = np.stack([np.bincount(idx, weights=Z[:, j], minlength=len(ids)) for j in range(Z.shape[1])], 1) / n[:, None]
            return np.bincount(idx, weights=dec, minlength=len(ids)) / n, emb.astype(np.float32)

        test_logit, test_emb = cell_scores(test_ids)
        train_logit, train_emb = cell_scores(train_ids, max_per_cell=32)
        np.savez(OUT_DIR / f"fold_{held}_seed{seed}.npz", test_ids=test_ids, test_logit=test_logit, test_emb=test_emb,
                 train_ids=train_ids, train_logit=train_logit, train_emb=train_emb, w=np.ravel(clf.coef_),
                 b=float(np.ravel(clf.intercept_)[0]), losses=np.array([]))
        dt = time.time() - t0
        timing.append({"seed": seed, "held_out": held, "seconds": dt})
        print(f"  [minirocket] held-out {held}: AUROC {roc_auc_score(y[test_ids], test_logit):.3f}  "
              f"alpha {clf.alpha_:.3g}  ({dt / 60:.1f} min)", flush=True)
        rows.append(pd.DataFrame({"model": "minirocket", "seed": seed, "mouse_id": held,
                                  "unit_id": cells["unit_id"].values[test_ids], "cell_type": cells["cell_type"].values[test_ids],
                                  "y": y[test_ids], "logit": test_logit}))
    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(OUT_DIR / "lomo_predictions.csv", index=False)
    pd.DataFrame(timing).to_csv(OUT_DIR / "timing.csv", index=False)
    met = lomo_metrics(pred)
    met.insert(0, "model", "minirocket")
    met.to_csv(OUT_DIR / "metrics.csv", index=False)
    pd.set_option("display.width", 220)
    print(met.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
