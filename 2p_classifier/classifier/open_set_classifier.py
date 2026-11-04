"""Open-set PV / SST classifier with calibrated confidence for every ROI.

Labels are not exhaustive: unlabeled ROIs are a mix of untagged PV, SST and other cells,
so "Other" is never trained as a class. Instead a 2-class model is given a reject option:

  1. Per-run logistic regression on baseline-run features; a cell's score is the mean of its
     per-run logits.
  2. Platt calibration of the cell score, fit on out-of-fold (inner leave-one-mouse-out) scores.
  3. Class-conditional (Mondrian) split-conformal prediction sets at level 1 - alpha:
     {PV} / {SST} -> confident call, {PV, SST} -> Unsure, {} -> Other.
  4. Novelty: Mahalanobis distance of the cell's feature vector to the PV and SST
     distributions; cells farther than the out-of-fold `novelty_quantile` of labeled cells
     are called Other.

Confidence reported per cell: calibrated P(PV) / P(SST), a 95% interval from bootstrapping
the cell's runs, the fraction of runs agreeing with the call, the novelty distance, the
conformal set, and the spread of P(SST) across the leave-one-mouse-out models.

Evaluation is leave-one-mouse-out on labeled cells; final predictions for unlabeled ROIs use
a model trained on all mice.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent.parent / "preproc"))
from compare_signals import _feature_cols, _model_cols, build_feature_table  # noqa: E402

DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "openSetClassifier"
CLASSES = ("PV", "SST")
KEY = ["mouse_id", "unit_id"]


# ==============================================================================
# Feature preparation
# ==============================================================================

def scale_within_mouse(per_run: pd.DataFrame, cols: List[str], clip: float = 10.0) -> pd.DataFrame:
    """Robust-scale every feature within mouse over all ROIs (median / IQR), then clip.

    Uses every ROI of the mouse, not just labeled ones, so the normalization does not depend
    on the PV:SST mix and matches what is available for a new, unlabeled mouse.
    """
    df = per_run.copy()

    def _robust(s: pd.Series) -> pd.Series:
        iqr = s.quantile(0.75) - s.quantile(0.25)
        return (s - s.median()) / (iqr / 1.349 + 1e-9)

    df[cols] = df.groupby("mouse_id")[cols].transform(_robust).clip(-clip, clip)
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


@dataclass
class CellData:
    """Run-level rows plus the matching cell-level table (one row per ROI)."""

    runs: pd.DataFrame
    cells: pd.DataFrame
    cols: List[str]

    def subset(self, mask_cells: np.ndarray) -> "CellData":
        cells = self.cells[mask_cells].reset_index(drop=True)
        keys = pd.MultiIndex.from_frame(cells[KEY])
        runs = self.runs[pd.MultiIndex.from_frame(self.runs[KEY]).isin(keys)]
        return CellData(runs.reset_index(drop=True), cells, self.cols)

    @property
    def y(self) -> np.ndarray:
        """1 for SST, 0 for PV, -1 for unlabeled (cell level)."""
        return self.cells["cell_type"].map({"PV": 0, "SST": 1}).fillna(-1).astype(int).values


# Reduced set: one copy of each piece of information. Coupling, sparsity and event statistics
# from spks; signal quality and kinetics from Fc. F (= Fc + neuropil) and duplicate
# coupling / pairwise-correlation copies are dropped.
REDUCED_FEATURES = [
    "spks__pop_coupling", "spks__skewness", "spks__event_rate_hz", "spks__lag1_autocorr",
    "Fc__snr", "Fc__dff_std", "Fc__corr_with_Fneu", "Fc__lag1_autocorr",
]
# Iteration 3: reduced8 minus Fc__snr and Fc__lag1_autocorr, which correlate 0.85-0.94 with
# spks__event_rate_hz (same activity-density axis).
REDUCED6_FEATURES = [
    "spks__pop_coupling", "spks__skewness", "spks__event_rate_hz", "spks__lag1_autocorr",
    "Fc__dff_std", "Fc__corr_with_Fneu",
]
FEATURE_SETS = ("full", "reduced8", "reduced6")


def build_cell_data(per_run: pd.DataFrame, feature_set: str = "full") -> CellData:
    if feature_set == "reduced8":
        cols = list(REDUCED_FEATURES)
    elif feature_set == "reduced6":
        cols = list(REDUCED6_FEATURES)
    else:
        cols = _model_cols(_feature_cols(per_run), "all")
    cols = [c for c in cols if per_run[c].std() > 1e-9]          # drops constant features (frac_negative)
    runs = scale_within_mouse(per_run, cols)
    cells = runs.groupby(KEY + ["cell_type", "suite2p_prob"], as_index=False)[cols].median()
    return CellData(runs, cells, cols)


def load_cell_rois(base_dir: Path) -> pd.DataFrame:
    """ROIs curated as cells per mouse: backup/iscell_all, plus every labeled PV / SST unit.

    Mice with an empty iscell_all fall back to the suite2p classifier probability (> 0.5).
    """
    rows = []
    for folder in sorted(p for p in base_dir.iterdir() if (p / "processed.npy").is_file()):
        mouse = folder.name.split("_")[0]
        curated = np.load(folder / "backup" / "iscell_all" / "iscell.npy")
        source = "iscell_all"
        is_cell = curated[:, 0] > 0.5
        if not is_cell.any():
            is_cell = curated[:, 1] > 0.5
            source = "suite2p_prob>0.5"
        for ctype in CLASSES:
            is_cell |= np.load(folder / "backup" / f"iscell_{ctype}" / "iscell.npy")[:, 0] > 0.5
        rows += [{"mouse_id": mouse, "unit_id": int(u), "cell_source": source} for u in np.where(is_cell)[0]]
    return pd.DataFrame(rows)


# ==============================================================================
# Model
# ==============================================================================

def _cell_scores(clf, data: CellData) -> Dict[tuple, np.ndarray]:
    """Per-run logits grouped by cell -> {(mouse, unit): array of run logits}."""
    logits = clf.decision_function(data.runs[data.cols].values)
    groups = data.runs.assign(_logit=logits).groupby(KEY)["_logit"]
    return {k: g.values for k, g in groups}


def _fit_run_clf(data: CellData):
    lab = data.runs["cell_type"].isin(CLASSES).values
    y = (data.runs.loc[lab, "cell_type"] == "SST").astype(int).values
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))
    return clf.fit(data.runs.loc[lab, data.cols].values, y)


class Novelty:
    """Mahalanobis distance to the nearest of the PV / SST class distributions."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Novelty":
        self.models = [LedoitWolf().fit(X[y == k]) for k in (0, 1)]
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.sqrt(np.min([m.mahalanobis(X) for m in self.models], axis=0))


class OpenSetClassifier:
    """2-class PV / SST model with calibration, conformal sets and novelty rejection."""

    def __init__(self, alpha: float = 0.1, novelty_quantile: float = 0.95, n_boot: int = 500, seed: int = 0):
        self.alpha = alpha
        self.novelty_quantile = novelty_quantile
        self.n_boot = n_boot
        self.seed = seed

    def fit(self, data: CellData) -> "OpenSetClassifier":
        lab = data.subset(data.y >= 0)
        y = lab.y
        mice = lab.cells["mouse_id"].values

        # Out-of-fold cell scores and novelty via inner leave-one-mouse-out
        oof_score = np.full(len(y), np.nan)
        oof_nov = np.full(len(y), np.nan)
        for m in np.unique(mice):
            tr, te = lab.subset(mice != m), lab.subset(mice == m)
            scores = _cell_scores(_fit_run_clf(tr), te)
            oof_score[mice == m] = [scores[tuple(k)].mean() for k in te.cells[KEY].values]
            nov = Novelty().fit(tr.cells[tr.cols].values, tr.y)
            oof_nov[mice == m] = nov.score(te.cells[te.cols].values)

        # Platt calibration of the mean-logit cell score
        self.platt = LogisticRegression(C=1e4).fit(oof_score[:, None], y)

        # Class-conditional conformal thresholds on nonconformity 1 - p(true class)
        p_sst = self.platt.predict_proba(oof_score[:, None])[:, 1]
        p_true = np.where(y == 1, p_sst, 1 - p_sst)
        self.q = {}
        for k in (0, 1):
            s = np.sort(1 - p_true[y == k])
            n = len(s)
            rank = int(np.ceil((n + 1) * (1 - self.alpha)))
            self.q[k] = s[min(rank, n) - 1] if rank <= n else 1.0
        # Calibration nonconformity scores per class, kept for conformal p-values at prediction time
        self.cal_nonconformity = {k: 1 - p_true[y == k] for k in (0, 1)}

        self.novelty_threshold = float(np.quantile(oof_nov, self.novelty_quantile))

        # Final components on all training mice
        self.clf = _fit_run_clf(lab)
        self.novelty = Novelty().fit(lab.cells[lab.cols].values, y)
        self.oof = pd.DataFrame({"score": oof_score, "y": y, "novelty": oof_nov})
        return self

    def _calibrate(self, score: np.ndarray) -> np.ndarray:
        return self.platt.predict_proba(np.asarray(score).reshape(-1, 1))[:, 1]

    def predict(self, data: CellData) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        scores = _cell_scores(self.clf, data)
        # Logit at which the calibrated probability crosses 0.5
        a, b = self.platt.coef_[0, 0], self.platt.intercept_[0]
        t_half = -b / a

        rows = []
        for k in data.cells[KEY].itertuples(index=False):
            run_logits = scores[tuple(k)]
            mean = run_logits.mean()
            boot = run_logits[rng.integers(0, len(run_logits), (self.n_boot, len(run_logits)))].mean(1)
            lo, hi = np.percentile(self._calibrate(boot), [2.5, 97.5])
            rows.append({
                "score": mean, "p_sst_ci_low": lo, "p_sst_ci_high": hi,
                "run_agreement": np.mean(np.sign(run_logits - t_half) == np.sign(mean - t_half)),
                "n_runs": len(run_logits),
            })
        out = pd.concat([data.cells[KEY + ["cell_type", "suite2p_prob"]].reset_index(drop=True), pd.DataFrame(rows)], axis=1)

        out["p_sst"] = self._calibrate(out["score"].values)
        out["p_pv"] = 1 - out["p_sst"]
        in_pv = (1 - out["p_pv"]) <= self.q[0]
        in_sst = (1 - out["p_sst"]) <= self.q[1]
        out["conformal_set"] = np.select(
            [in_pv & in_sst, in_pv, in_sst], ["{PV,SST}", "{PV}", "{SST}"], default="{}")
        out["novelty"] = self.novelty.score(data.cells[data.cols].values)
        out["is_novel"] = out["novelty"] > self.novelty_threshold
        out["prediction"] = np.select(
            [out["is_novel"], out["conformal_set"] == "{PV}", out["conformal_set"] == "{SST}",
             out["conformal_set"] == "{PV,SST}"],
            ["Other", "PV", "SST", "Unsure"], default="Other")
        out["confidence"] = np.maximum(out["p_pv"], out["p_sst"])

        # Class-conditional conformal p-values: how typical the cell is of each class, judged against that
        # class's own calibration cells. Conformal confidence = 1 - p-value of the less plausible class
        # (how firmly the other type is ruled out); credibility = p-value of the more plausible class.
        for k, name in ((0, "PV"), (1, "SST")):
            nc = 1 - out["p_pv" if k == 0 else "p_sst"].values
            cal = self.cal_nonconformity[k]
            out[f"pvalue_{name}"] = ((cal[None, :] >= nc[:, None]).sum(1) + 1) / (len(cal) + 1)
        p_hi = np.maximum(out["pvalue_PV"], out["pvalue_SST"])
        p_lo = np.minimum(out["pvalue_PV"], out["pvalue_SST"])
        out["conformal_confidence"] = 1 - p_lo
        out["credibility"] = p_hi
        return out


# ==============================================================================
# Metrics
# ==============================================================================

def _ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Top-label expected calibration error."""
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins) - 1, 0, n_bins - 1)
    return float(sum(
        (idx == b).mean() * abs(correct[idx == b].mean() - conf[idx == b].mean())
        for b in range(n_bins) if (idx == b).any()))


def _safe_auc(y, s) -> float:
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def evaluate(pred: pd.DataFrame) -> Dict[str, float]:
    """Metrics on labeled cells (pred must contain only PV / SST cells)."""
    y = (pred["cell_type"] == "SST").astype(int).values
    p = pred["p_sst"].values
    hard = (p > 0.5).astype(int)
    correct = hard == y
    true_set = np.where(y == 1, pred["conformal_set"].str.contains("SST"), pred["conformal_set"].str.contains("PV"))
    committed = pred["prediction"].isin(CLASSES).values
    committed_correct = (pred["prediction"].values == pred["cell_type"].values)[committed]

    # Risk-coverage: accuracy on the most confident fraction of cells
    order = np.argsort(-pred["confidence"].values)
    cum_acc = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    rc = {f"acc_at_{int(c * 100)}pct_coverage": cum_acc[max(int(np.ceil(c * len(order))) - 1, 0)]
          for c in (0.5, 0.7, 0.9, 1.0)}

    return {
        "n_cells": len(y), "n_pv": int((y == 0).sum()), "n_sst": int((y == 1).sum()),
        "auroc": _safe_auc(y, p),
        "accuracy": correct.mean(),
        "balanced_acc": 0.5 * (correct[y == 0].mean() + correct[y == 1].mean()) if len(np.unique(y)) == 2 else np.nan,
        "brier": brier_score_loss(y, p) if len(np.unique(y)) == 2 else np.nan,
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]),
        "ece": _ece(pred["confidence"].values, correct),
        "conformal_coverage_PV": true_set[y == 0].mean() if (y == 0).any() else np.nan,
        "conformal_coverage_SST": true_set[y == 1].mean() if (y == 1).any() else np.nan,
        "frac_singleton_set": pred["conformal_set"].isin(["{PV}", "{SST}"]).mean(),
        "frac_ambiguous_set": (pred["conformal_set"] == "{PV,SST}").mean(),
        "frac_empty_set": (pred["conformal_set"] == "{}").mean(),
        "frac_called_other": (pred["prediction"] == "Other").mean(),
        "frac_called_unsure": (pred["prediction"] == "Unsure").mean(),
        "frac_committed": committed.mean(),
        "acc_when_committed": committed_correct.mean() if committed.any() else np.nan,
        "aurc": float(np.mean(1 - cum_acc)),
        **rc,
    }


def reliability_table(pred: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    y = (pred["cell_type"] == "SST").astype(int)
    bins = pd.cut(pred["p_sst"], np.linspace(0, 1, n_bins + 1), include_lowest=True)
    return (pred.assign(is_sst=y, bin=bins).groupby("bin", observed=True)
            .agg(n=("p_sst", "size"), mean_p_sst=("p_sst", "mean"), frac_sst=("is_sst", "mean")).reset_index())


# ==============================================================================
# Pipeline
# ==============================================================================

def run(base_dir: Path, out_dir: Path, alpha: float, novelty_quantile: float, n_boot: int, rois: str = "cells",
        feature_set: str = "full") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_run = build_feature_table(base_dir, include_unlabeled=True)
    if rois == "cells":
        # Features (incl. population coupling) are computed over all ROIs; only cells are
        # scaled, trained on and predicted.
        cell_rois = load_cell_rois(base_dir)
        print("\nCell ROIs per mouse:")
        print(cell_rois.groupby(["mouse_id", "cell_source"]).size().rename("n_cells").to_string())
        per_run = per_run.merge(cell_rois[KEY], on=KEY)
    data = build_cell_data(per_run, feature_set)
    mice = data.cells["mouse_id"].values
    print(f"\n{len(data.cells)} ROIs ({rois}), {int((data.y >= 0).sum())} labeled, {len(data.cols)} features")

    # Outer leave-one-mouse-out: honest predictions for every ROI of the held-out mouse
    lomo_preds, lomo_models = [], []
    for m in np.unique(mice):
        model = OpenSetClassifier(alpha, novelty_quantile, n_boot).fit(data.subset(mice != m))
        lomo_models.append(model)
        pred = model.predict(data.subset(mice == m)).assign(held_out_mouse=m, novelty_threshold=model.novelty_threshold)
        lomo_preds.append(pred)
        print(f"  [LOMO {m}] q_PV={model.q[0]:.3f} q_SST={model.q[1]:.3f} novelty_thr={model.novelty_threshold:.2f}")
    lomo = pd.concat(lomo_preds, ignore_index=True)
    lomo_lab = lomo[lomo["cell_type"].isin(CLASSES)]

    summary = pd.DataFrame([{"scope": "all_mice", **evaluate(lomo_lab)}] +
                           [{"scope": m, **evaluate(g)} for m, g in lomo_lab.groupby("mouse_id")])
    reliability = reliability_table(lomo_lab)

    # Novelty separation of labeled vs unlabeled ROIs (lower bound: unlabeled includes PV / SST)
    is_unlab = (lomo["cell_type"] == "Unlabeled").astype(int)
    likely_cell = lomo["suite2p_prob"] > 0.5
    novelty_auc = {
        "novelty_auc_unlabeled_vs_labeled": _safe_auc(is_unlab, lomo["novelty"]),
        "novelty_auc_unlabeled_vs_labeled_suite2p_cells": _safe_auc(is_unlab[likely_cell], lomo.loc[likely_cell, "novelty"]),
    }

    # Final model on all mice -> predictions for unlabeled ROIs; labeled cells keep their LOMO prediction
    final = OpenSetClassifier(alpha, novelty_quantile, n_boot).fit(data)
    final_pred = final.predict(data).assign(source="final_model", novelty_threshold=final.novelty_threshold)
    # Spread of P(SST) across the leave-one-mouse-out models (each never saw its held-out mouse)
    keys = list(_cell_scores(final.clf, data).keys())
    lomo_p = [model._calibrate(np.array([s.mean() for s in _cell_scores(model.clf, data).values()]))
              for model in lomo_models]
    spread = pd.DataFrame(keys, columns=KEY).assign(p_sst_model_std=np.std(lomo_p, axis=0))
    final_pred = final_pred.merge(spread, on=KEY)

    labeled_lomo = lomo_lab.assign(source="leave_one_mouse_out").drop(columns="held_out_mouse")
    cells_out = pd.concat([
        labeled_lomo.merge(spread, on=KEY),
        final_pred[final_pred["cell_type"] == "Unlabeled"],
    ], ignore_index=True)
    col_order = KEY + ["cell_type", "prediction", "p_pv", "p_sst", "p_sst_ci_low", "p_sst_ci_high", "confidence",
                       "conformal_set", "pvalue_PV", "pvalue_SST", "conformal_confidence", "credibility",
                       "run_agreement", "novelty", "novelty_threshold", "is_novel",
                       "p_sst_model_std", "suite2p_prob", "n_runs", "source"]
    cells_out = cells_out[col_order].sort_values(KEY)

    cells_out.to_csv(out_dir / "cell_predictions.csv", index=False)

    # Model trained on all mice, applied to every cell (labeled cells are in-sample: optimistic)
    final_pred[col_order].sort_values(KEY).to_csv(out_dir / "final_model_predictions.csv", index=False)
    final_lab = final_pred[final_pred["cell_type"].isin(CLASSES)]
    final_summary = pd.DataFrame([{"scope": "all_mice", **evaluate(final_lab)}] +
                                 [{"scope": m, **evaluate(g)} for m, g in final_lab.groupby("mouse_id")])
    final_summary.to_csv(out_dir / "metrics_summary_final_model.csv", index=False)
    reliability_table(final_lab).to_csv(out_dir / "reliability_final_model.csv", index=False)
    lomo.to_csv(out_dir / "lomo_predictions_all_rois.csv", index=False)
    summary.to_csv(out_dir / "metrics_summary.csv", index=False)
    reliability.to_csv(out_dir / "reliability.csv", index=False)
    pd.DataFrame([novelty_auc]).to_csv(out_dir / "novelty_auc.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\nLeave-one-mouse-out metrics on labeled cells (alpha={alpha}, novelty quantile={novelty_quantile}):")
    print(summary.set_index("scope").T.round(3).to_string())
    print("\nReliability (labeled cells, LOMO):")
    print(reliability.round(3).to_string(index=False))
    print("\nNovelty:", {k: round(v, 3) for k, v in novelty_auc.items()})
    print("\nLOMO decisions on labeled cells:")
    print(pd.crosstab(lomo_lab["cell_type"], lomo_lab["prediction"]).to_string())
    unl = final_pred[final_pred["cell_type"] == "Unlabeled"]
    print("\nFinal-model decisions on unlabeled ROIs (all / suite2p_prob > 0.5):")
    print(pd.concat([unl["prediction"].value_counts().rename("all_rois"),
                     unl.loc[unl["suite2p_prob"] > 0.5, "prediction"].value_counts().rename("suite2p_cells")], axis=1)
          .fillna(0).astype(int).to_string())
    print(pd.crosstab(unl["mouse_id"], unl["prediction"]).to_string())
    print(f"\nSaved outputs to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", "-b", default=str(DEFAULT_BASE_DIR))
    parser.add_argument("--out-dir", "-o", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--alpha", type=float, default=0.1, help="Conformal miscoverage (0.1 -> 90%% sets)")
    parser.add_argument("--novelty-quantile", type=float, default=0.95,
                        help="Labeled cells beyond this out-of-fold distance quantile are called Other")
    parser.add_argument("--n-boot", type=int, default=500, help="Run bootstrap resamples per cell")
    parser.add_argument("--rois", choices=["cells", "all"], default="cells",
                        help="'cells': curated cells (backup/iscell_all) + labeled units; 'all': every ROI")
    parser.add_argument("--feature-set", choices=FEATURE_SETS, default="full",
                        help="'full': all 21 features; 'reduced8': 8 non-redundant features; 'reduced6': reduced8 minus Fc snr / lag1")
    args = parser.parse_args()
    out_dir = Path(args.out_dir) / ("cells_only" if args.rois == "cells" else "all_rois")
    if args.feature_set != "full":
        out_dir = out_dir.with_name(f"{out_dir.name}_{args.feature_set}")
    run(Path(args.base_dir), out_dir, args.alpha, args.novelty_quantile, args.n_boot, args.rois, args.feature_set)


if __name__ == "__main__":
    main()
