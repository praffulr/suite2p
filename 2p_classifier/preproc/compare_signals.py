"""Compare raw F, neuropil-corrected F (F - neucoeff*Fneu) and spks on baseline sessions.

For every labeled PV / SST cell, signal-quality and activity features are computed per
baseline run and averaged per cell. Outputs:
  - per-cell feature table
  - per-feature PV vs SST AUROC (pooled and per mouse)
  - leave-one-mouse-out logistic regression AUROC per signal type
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "dataStatistics"
SIGNALS = ("F", "Fc", "spks")


def load_labels(folder: Path) -> Dict[int, str]:
    """Map ROI index -> 'PV' / 'SST' from backup/iscell_{PV,SST}/iscell.npy."""
    labels = {}
    for ctype in ("PV", "SST"):
        arr = np.load(folder / "backup" / f"iscell_{ctype}" / "iscell.npy", allow_pickle=True)
        for u in np.where(arr[:, 0] > 0.5)[0]:
            labels[int(u)] = ctype
    return labels


def _dff(x: np.ndarray, pct: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-row dF/F with a percentile baseline over the run. Returns (dff, F0)."""
    f0 = np.percentile(x, pct, axis=1, keepdims=True)
    return (x - f0) / np.maximum(np.abs(f0), 1e-3), f0[:, 0]


def _row_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation between matching rows of a and b (b may be 1 row)."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    num = (a * b).sum(1)
    den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1)) + 1e-12
    return num / den


def _lag1_autocorr(x: np.ndarray) -> np.ndarray:
    return _row_corr(x[:, 1:], x[:, :-1])


def run_features(
    F: np.ndarray, Fneu: np.ndarray, spks: np.ndarray, units: np.ndarray, neucoeff: float, fs: float
) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute features for one baseline run. Arrays are (n_rois, n_frames)."""
    Fc = F - neucoeff * Fneu
    traces = {"F": F, "Fc": Fc, "spks": spks}
    out: Dict[str, Dict[str, np.ndarray]] = {}

    for name, x in traces.items():
        z = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
        pop = z.mean(0, keepdims=True)                       # population mean over all ROIs
        zu = z[units]
        # Leave-self-out population coupling
        n = z.shape[0]
        pop_loo = (pop * n - zu) / (n - 1)
        feats = {
            "pop_coupling": _row_corr(zu, pop_loo),
            # Mean correlation with every other ROI (self-correlation of 1 removed)
            "mean_pairwise_corr": ((zu @ z.T / z.shape[1]).sum(1) - 1.0) / (n - 1),
            "skewness": skew(x[units], axis=1),
            "lag1_autocorr": _lag1_autocorr(x[units]),
        }
        if name == "spks":
            xs = x[units]
            thr = np.median(xs, axis=1, keepdims=True) + 3 * (np.median(np.abs(xs - np.median(xs, 1, keepdims=True)), 1, keepdims=True) + 1e-12) / 0.6745
            feats["event_rate_hz"] = (xs > np.maximum(thr, 0)).mean(1) * fs
            feats["mean_spks"] = xs.mean(1)
        else:
            dff, f0 = _dff(x[units])
            noise = np.median(np.abs(np.diff(dff, axis=1)), axis=1) / 0.6745 / np.sqrt(2)
            feats["snr"] = np.percentile(dff, 99, axis=1) / (noise + 1e-12)
            feats["dff_std"] = dff.std(1)
            feats["F0"] = f0
            feats["frac_negative"] = (x[units] < 0).mean(1)
            feats["corr_with_Fneu"] = _row_corr(x[units], Fneu[units])
        out[name] = feats
    return out


def build_feature_table(base_dir: Path, include_unlabeled: bool = False) -> pd.DataFrame:
    """Per-run features for labeled PV / SST cells, or for every ROI when include_unlabeled."""
    rows: List[dict] = []
    for folder in sorted(p for p in base_dir.iterdir() if (p / "processed.npy").is_file()):
        mouse = folder.name.split("_")[0]
        ops = np.load(folder / "ops.npy", allow_pickle=True).item()
        neucoeff, fs = float(ops.get("neucoeff", 0.7)), float(ops["fs"])
        labels = load_labels(folder)
        n_rois = np.load(folder / "iscell.npy").shape[0]
        units = np.arange(n_rois) if include_unlabeled else np.array(sorted(labels))
        suite2p_prob = np.load(folder / "iscell.npy")[:, 1]
        proc = np.load(folder / "processed.npy")
        base = proc[proc["is_baseline"]]
        F = np.load(folder / "F.npy", mmap_mode="r")
        Fneu = np.load(folder / "Fneu.npy", mmap_mode="r")
        spks = np.load(folder / "spks.npy", mmap_mode="r")
        print(f"[{folder.name}] {len(units)} ROIs ({len(labels)} labeled) x {len(base)} baseline runs")

        for sess in base:
            sl = slice(int(sess["frame_start"]), int(sess["frame_end"]))
            feats = run_features(
                np.asarray(F[:, sl], dtype=np.float64),
                np.asarray(Fneu[:, sl], dtype=np.float64),
                np.asarray(spks[:, sl], dtype=np.float64),
                units, neucoeff, fs,
            )
            for i, u in enumerate(units):
                row = {"mouse_id": mouse, "unit_id": int(u), "cell_type": labels.get(int(u), "Unlabeled"),
                       "suite2p_prob": float(suite2p_prob[u]),
                       "day": int(sess["day"]), "run_id": int(sess["run_id"]),
                       "n_frames": int(sess["n_frames"])}
                for sig, fd in feats.items():
                    for k, v in fd.items():
                        row[f"{sig}__{k}"] = float(v[i])
                rows.append(row)
    return pd.DataFrame(rows)


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2 or not np.isfinite(s).all():
        return np.nan
    return roc_auc_score(y, s)


def _feature_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if "__" in c]


def _model_cols(feat_cols: List[str], sig: str) -> List[str]:
    """Features used by the classifier for a signal type (F0 excluded: brightness, not cell type)."""
    cols = feat_cols if sig == "all" else [c for c in feat_cols if c.startswith(sig + "__")]
    return [c for c in cols if not c.endswith("__F0")]


def lomo_per_run(per_run: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-one-mouse-out logistic regression with every baseline run as its own sample.

    No aggregation over runs: each (cell, run) row is a data point. Features are z-scored
    within mouse over that mouse's labeled (cell, run) rows. Returns the summary table and
    the out-of-fold predictions.
    """
    feat_cols = _feature_cols(per_run)
    df = per_run.copy()
    df[feat_cols] = df.groupby("mouse_id")[feat_cols].transform(lambda s: (s - s.mean()) / (s.std() + 1e-12))
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = (df["cell_type"] == "SST").astype(int).values
    mice = df["mouse_id"].unique()
    len_bins = pd.qcut(df["n_frames"].rank(method="first"), 3, labels=["short", "medium", "long"])

    rows, preds = [], []
    for sig in SIGNALS + ("all",):
        cols = _model_cols(feat_cols, sig)
        scores = np.full(len(df), np.nan)
        for m in mice:
            te = (df["mouse_id"] == m).values
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))
            clf.fit(df.loc[~te, cols].values, y[~te])
            scores[te] = clf.predict_proba(df.loc[te, cols].values)[:, 1]

        pred = df[["mouse_id", "unit_id", "cell_type", "day", "run_id", "n_frames"]].assign(signal=sig, p_sst=scores)
        pred["correct"] = (scores > 0.5).astype(int) == y
        preds.append(pred)

        # Per-cell view of the run-level predictions
        by_cell = pred.groupby(["mouse_id", "unit_id", "cell_type"]).agg(p_mean=("p_sst", "mean"), frac_correct=("correct", "mean"))
        y_cell = (by_cell.index.get_level_values("cell_type") == "SST").astype(int)
        recall = pred.groupby("cell_type")["correct"].mean()

        rows.append({
            "signal": sig,
            "n_features": len(cols),
            "n_samples": len(df),
            "run_auc_pooled": _auc(y, scores),
            **{f"run_auc_{m}": _auc(y[(df["mouse_id"] == m).values], scores[(df["mouse_id"] == m).values]) for m in mice},
            "run_auc_mouse_mean": np.nanmean([_auc(y[(df["mouse_id"] == m).values], scores[(df["mouse_id"] == m).values]) for m in mice]),
            **{f"run_auc_day{d}": _auc(y[(df["day"] == d).values], scores[(df["day"] == d).values]) for d in sorted(df["day"].unique())},
            **{f"run_auc_{b}_runs": _auc(y[(len_bins == b).values], scores[(len_bins == b).values]) for b in ["short", "medium", "long"]},
            "run_balanced_acc": 0.5 * (recall.get("PV", np.nan) + recall.get("SST", np.nan)),
            "run_recall_PV": recall.get("PV", np.nan),
            "run_recall_SST": recall.get("SST", np.nan),
            "cell_auc_from_mean_p": _auc(y_cell, by_cell["p_mean"].values),
            "cell_frac_correct_median": by_cell["frac_correct"].median(),
            "cells_majority_correct": (by_cell["frac_correct"] > 0.5).mean(),
        })
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def summarize(per_run: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feat_cols = _feature_cols(per_run)
    per_cell = per_run.groupby(["mouse_id", "unit_id", "cell_type"], as_index=False)[feat_cols].median()
    y = (per_cell["cell_type"] == "SST").astype(int).values

    # Per-feature AUROC (SST positive). |AUC-0.5| is the separability regardless of direction.
    auc_rows = []
    for c in feat_cols:
        sig, feat = c.split("__")
        pooled = _auc(y, per_cell[c].values)
        per_mouse = [
            _auc((g["cell_type"] == "SST").astype(int).values, g[c].values)
            for _, g in per_cell.groupby("mouse_id")
        ]
        auc_rows.append({
            "signal": sig, "feature": feat,
            "PV_median": per_cell.loc[y == 0, c].median(), "SST_median": per_cell.loc[y == 1, c].median(),
            "auc_pooled": pooled,
            "auc_within_mouse_mean": np.nanmean(per_mouse),
            "same_direction_mice": int(sum(np.sign(np.array(per_mouse) - 0.5) == np.sign(pooled - 0.5))),
        })
    auc_df = pd.DataFrame(auc_rows).sort_values(["feature", "signal"])

    # Leave-one-mouse-out logistic regression per signal type.
    # Features are z-scored within mouse so absolute brightness / mouse offsets are removed.
    z_cell = per_cell.copy()
    z_cell[feat_cols] = per_cell.groupby("mouse_id")[feat_cols].transform(lambda s: (s - s.mean()) / (s.std() + 1e-12))
    lomo_rows = []
    for sig in SIGNALS + ("all",):
        cols = _model_cols(feat_cols, sig)
        scores = np.full(len(z_cell), np.nan)
        for m in z_cell["mouse_id"].unique():
            te = (z_cell["mouse_id"] == m).values
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))
            clf.fit(z_cell.loc[~te, cols].values, y[~te])
            scores[te] = clf.predict_proba(z_cell.loc[te, cols].values)[:, 1]
        per_mouse = {m: _auc(y[(z_cell["mouse_id"] == m).values], scores[(z_cell["mouse_id"] == m).values])
                     for m in z_cell["mouse_id"].unique()}
        lomo_rows.append({"signal": sig, "n_features": len(cols), "lomo_auc_pooled": _auc(y, scores),
                          **{f"auc_{m}": v for m, v in per_mouse.items()}})
    return per_cell, auc_df, pd.DataFrame(lomo_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", "-b", default=str(DEFAULT_BASE_DIR))
    parser.add_argument("--out-dir", "-o", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--per-run", action="store_true",
                        help="Also run leave-one-mouse-out with every baseline run as its own sample (no median).")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_run = build_feature_table(Path(args.base_dir))
    per_cell, auc_df, lomo_df = summarize(per_run)

    per_run.to_csv(out / "signal_features_per_run.csv", index=False)
    per_cell.to_csv(out / "signal_features_per_cell.csv", index=False)
    auc_df.to_csv(out / "signal_feature_auc.csv", index=False)
    lomo_df.to_csv(out / "signal_lomo_auc.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nPer-feature PV vs SST AUROC (SST = positive class), per-cell medians over baseline runs:")
    print(auc_df.round(3).to_string(index=False))
    print("\nLeave-one-mouse-out logistic regression AUROC:")
    print(lomo_df.round(3).to_string(index=False))
    if args.per_run:
        run_df, run_preds = lomo_per_run(per_run)
        run_df.to_csv(out / "signal_lomo_auc_per_run.csv", index=False)
        run_preds.to_csv(out / "signal_lomo_predictions_per_run.csv", index=False)
        print("\nLeave-one-mouse-out logistic regression, each baseline run as a sample (no median):")
        print(run_df.round(3).T.to_string(header=False))
    print(f"\nSaved CSVs to {out}")


if __name__ == "__main__":
    main()
