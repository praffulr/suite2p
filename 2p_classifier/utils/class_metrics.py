"""PV / SST classification metrics shared by the validation scripts (SST = positive class)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def binary_metrics(y: np.ndarray, score: np.ndarray, threshold: float = 0.0) -> dict:
    """AUROC of the score; accuracy, balanced accuracy, and precision / recall per class of the call score > threshold."""
    y, score = np.asarray(y).astype(int), np.asarray(score, float)
    call = (score > threshold).astype(int)
    r = {"n": len(y), "n_PV": int((y == 0).sum()), "n_SST": int((y == 1).sum()),
         "auroc": roc_auc_score(y, score) if 0 < y.sum() < len(y) else np.nan,
         "accuracy": (call == y).mean()}
    for k, name in ((0, "PV"), (1, "SST")):
        tp = ((call == k) & (y == k)).sum()
        r[f"precision_{name}"] = tp / max((call == k).sum(), 1) if (call == k).any() else np.nan
        r[f"recall_{name}"] = tp / (y == k).sum() if (y == k).any() else np.nan
    r["balanced_accuracy"] = np.nanmean([r["recall_PV"], r["recall_SST"]])
    return r
