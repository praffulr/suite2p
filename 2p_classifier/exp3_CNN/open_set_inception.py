"""Open-set wrapper around the InceptionTime LOMO fold models, compared with iteration 3 (6 features).

The layers are those of classifier/open_set_classifier.py, with InceptionTime supplying the score and the embedding:

  1. Score       cell logit = mean over its non-overlapping 256-frame windows (fold model of the cell's held-out mouse)
  2. Calibration Platt scaling of the cell logit
  3. Conformal   class-conditional split conformal at alpha = 0.1 on nonconformity 1 - p(true class):
                 {PV} / {SST} -> call, {PV, SST} -> Unsure, {} -> Other
  4. Novelty     Mahalanobis distance (Ledoit-Wolf, nearest of PV / SST) of the cell's mean 128-d embedding to the fold
                 model's training cells; above the 95% quantile of the training cells' own distances -> Other

Calibration and conformal thresholds for held-out mouse m are fitted on the held-out cells of the other 4 folds, each
scored by its own fold model ("cross-fold"). No label of mouse m is used, but those 4 models were trained with mouse
m included (the strictly nested alternative retrains an inner leave-one-mouse-out loop).

The novelty threshold is in-sample: the network was trained on the cells that define it, so their distances are
smaller than those of new cells, and the threshold calls Other more often than an out-of-fold threshold would.
Variants reported side by side:
  inceptiontime_open_set           novelty on the raw embedding (above)
  inceptiontime_novelty_centered   novelty after subtracting each mouse's mean embedding over its cells (training
                                   mice: each on its own mean; held-out mouse: on its own mean). Label-free, like the
                                   within-mouse feature scaling of iteration 3, and with the same assumption that the
                                   mouse has a mix of cell types.
  inceptiontime_no_novelty         layers 1-3 only

Per-cell confidence as in iteration 3: a 95% interval of P(SST) from bootstrapping the cell's runs (run logit = mean
over the run's windows), and the share of runs agreeing with the call.

Only the 179 labeled cells are in the signal-window cache, so unlabeled ROIs are not scored here.

Outputs (exp3_CNN/results/inception_open_set/):
  cell_predictions.csv     every labeled cell: score, P(SST), interval, conformal set, novelty, prediction
  metrics_summary.csv      iteration-3 metrics (evaluate()) per mouse and all mice, for each variant
  comparison_vs_iteration3.csv   all-mice and per-mouse rows of both models side by side
  reliability.csv

Usage (gpu_env)
-----
    python exp3_CNN/open_set_inception.py --tag inception_occlusion
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path += [str(HERE), str(ROOT / "utils"), str(ROOT / "classifier"), str(ROOT / "preproc")]
from lomo_torch import DEV, MICE, WindowData  # noqa: E402
from models import make_model  # noqa: E402
from open_set_classifier import CLASSES, Novelty, evaluate, reliability_table  # noqa: E402
from signal_windows import CHANNELS, eval_windows  # noqa: E402

ITER3 = ROOT / "results" / "openSetClassifier" / "cells_only_reduced6" / "metrics_summary.csv"
OUT = HERE / "results" / "inception_open_set"


@torch.no_grad()
def fold_outputs(model, data: WindowData, ids: np.ndarray, batch: int = 1024) -> dict:
    """Per cell: mean window logit, mean embedding, and the run logits (mean over each run's windows)."""
    model.eval()
    starts, owners = eval_windows(data.run_cell, data.run_start, data.run_len, ids)
    # run of every window: the run whose [start, start + len) contains the window start
    run_of = np.searchsorted(data.run_start, starts, side="right") - 1
    lg, em = [], []
    for i in range(0, len(starts), batch):
        e = model.embed(data.windows(starts[i:i + batch]))
        em.append(e.float().cpu().numpy())
        lg.append(model.head(e).squeeze(-1).float().cpu().numpy())
    lg, em = np.concatenate(lg), np.concatenate(em)
    out = {"logit": [], "emb": [], "run_logits": []}
    for c in ids:
        m = owners == c
        out["logit"].append(lg[m].mean())
        out["emb"].append(em[m].mean(0))
        r = run_of[m]
        out["run_logits"].append(np.array([lg[m][r == u].mean() for u in np.unique(r)]))
    out["logit"], out["emb"] = np.array(out["logit"]), np.stack(out["emb"])
    return out


class Calibrated:
    """Platt scaling + class-conditional split conformal, exactly as OpenSetClassifier.fit/predict."""

    def __init__(self, score: np.ndarray, y: np.ndarray, alpha: float = 0.1):
        self.platt = LogisticRegression(C=1e4).fit(score[:, None], y)
        p_sst = self.p(score)
        p_true = np.where(y == 1, p_sst, 1 - p_sst)
        self.q, self.cal = {}, {}
        for k in (0, 1):
            s = np.sort(1 - p_true[y == k])
            n = len(s)
            rank = int(np.ceil((n + 1) * (1 - alpha)))
            self.q[k] = s[min(rank, n) - 1] if rank <= n else 1.0
            self.cal[k] = 1 - p_true[y == k]
        self.t_half = -self.platt.intercept_[0] / self.platt.coef_[0, 0]

    def p(self, score) -> np.ndarray:
        return self.platt.predict_proba(np.asarray(score, float).reshape(-1, 1))[:, 1]


def center_by_mouse(emb: np.ndarray, mouse: np.ndarray) -> np.ndarray:
    out = emb.copy()
    for m in np.unique(mouse):
        out[mouse == m] -= emb[mouse == m].mean(0)
    return out


def decide(sets: pd.Series, novel: pd.Series) -> np.ndarray:
    return np.select([novel, sets == "{PV}", sets == "{SST}", sets == "{PV,SST}"], ["Other", "PV", "SST", "Unsure"],
                     default="Other")


def predict(cal: Calibrated, score, run_logits, novelty, threshold, rng, n_boot=500) -> pd.DataFrame:
    out = pd.DataFrame({"score": score, "p_sst": cal.p(score)})
    out["p_pv"] = 1 - out["p_sst"]
    lo, hi, agree = [], [], []
    for s, rl in zip(score, run_logits):
        boot = rl[rng.integers(0, len(rl), (n_boot, len(rl)))].mean(1)
        a, b = np.percentile(cal.p(boot), [2.5, 97.5])
        lo.append(a)
        hi.append(b)
        agree.append(np.mean(np.sign(rl - cal.t_half) == np.sign(s - cal.t_half)))
    out["p_sst_ci_low"], out["p_sst_ci_high"], out["run_agreement"] = lo, hi, agree
    in_pv, in_sst = out["p_sst"] <= cal.q[0], out["p_pv"] <= cal.q[1]
    out["conformal_set"] = np.select([in_pv & in_sst, in_pv, in_sst], ["{PV,SST}", "{PV}", "{SST}"], default="{}")
    out["novelty"], out["novelty_threshold"] = novelty, threshold
    out["is_novel"] = out["novelty"] > threshold
    out["prediction"] = decide(out["conformal_set"], out["is_novel"])
    out["prediction_no_novelty"] = decide(out["conformal_set"], pd.Series(False, index=out.index))
    out["confidence"] = np.maximum(out["p_pv"], out["p_sst"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="inception_occlusion", help="results/<tag>/models/ holds the fold models")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--novelty-quantile", type=float, default=0.95)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = WindowData(CHANNELS)
    cell_type = data.cells["cell_type"].values

    # 1. fold outputs: held-out cells (score, embedding, run logits); training cells (embedding)
    folds = {}
    for held in MICE:
        model = make_model("inception", len(CHANNELS)).to(DEV)
        model.load_state_dict(torch.load(HERE / "results" / args.tag / "models" / f"fold_{held}_seed{args.seed}.pt",
                                         map_location=DEV))
        te, tr = np.where(data.mouse == held)[0], np.where(data.mouse != held)[0]
        folds[held] = {"te": te, "tr": tr, "test": fold_outputs(model, data, te), "train": fold_outputs(model, data, tr)}
        print(f"  fold {held}: {len(te)} held-out cells scored", flush=True)
        del model
        torch.cuda.empty_cache()

    # 2-4. per held-out mouse: cross-fold calibration, embedding novelty, decisions
    rng = np.random.default_rng(args.seed)
    preds = []
    for held, f in folds.items():
        others = [g for m, g in folds.items() if m != held]
        cal = Calibrated(np.concatenate([g["test"]["logit"] for g in others]),
                         np.concatenate([data.y[g["te"]] for g in others]), args.alpha)
        nov = Novelty().fit(f["train"]["emb"], data.y[f["tr"]])
        threshold = float(np.quantile(nov.score(f["train"]["emb"]), args.novelty_quantile))
        p = predict(cal, f["test"]["logit"], f["test"]["run_logits"], nov.score(f["test"]["emb"]), threshold, rng)
        tr_c = center_by_mouse(f["train"]["emb"], data.mouse[f["tr"]])
        nov_c = Novelty().fit(tr_c, data.y[f["tr"]])
        thr_c = float(np.quantile(nov_c.score(tr_c), args.novelty_quantile))
        p["novelty_centered"] = nov_c.score(center_by_mouse(f["test"]["emb"], data.mouse[f["te"]]))
        p["novelty_centered_threshold"] = thr_c
        p["is_novel_centered"] = p["novelty_centered"] > thr_c
        p["prediction_novelty_centered"] = decide(p["conformal_set"], p["is_novel_centered"])
        p.insert(0, "cell_type", cell_type[f["te"]])
        p.insert(0, "unit_id", data.cells["unit_id"].values[f["te"]])
        p.insert(0, "mouse_id", held)
        p["q_PV"], p["q_SST"] = cal.q[0], cal.q[1]
        preds.append(p)
        print(f"  [{held}] q_PV={cal.q[0]:.3f} q_SST={cal.q[1]:.3f} novelty_thr={threshold:.2f}  "
              f"held-out novel {p['is_novel'].mean():.2f} (mouse-centered: thr {thr_c:.2f}, "
              f"novel {p['is_novel_centered'].mean():.2f})", flush=True)
    pred = pd.concat(preds, ignore_index=True)
    pred.to_csv(OUT / "cell_predictions.csv", index=False)

    def summary(p: pd.DataFrame, variant: str) -> pd.DataFrame:
        rows = [{"scope": "all_mice", **evaluate(p)}] + [{"scope": m, **evaluate(g)} for m, g in p.groupby("mouse_id")]
        return pd.DataFrame(rows).assign(model=variant)

    no_nov = pred.assign(prediction=pred["prediction_no_novelty"])
    cen = pred.assign(prediction=pred["prediction_novelty_centered"])
    met = pd.concat([summary(pred, "inceptiontime_open_set"), summary(cen, "inceptiontime_novelty_centered"),
                     summary(no_nov, "inceptiontime_no_novelty")])
    met = met[["model"] + [c for c in met.columns if c != "model"]]
    met.to_csv(OUT / "metrics_summary.csv", index=False)
    reliability_table(pred).to_csv(OUT / "reliability.csv", index=False)

    it3 = pd.read_csv(ITER3).assign(model="iteration3_6features")
    comp = pd.concat([it3, met], ignore_index=True)
    cols = ["model", "scope", "auroc", "accuracy", "balanced_acc", "brier", "log_loss", "ece",
            "conformal_coverage_PV", "conformal_coverage_SST", "frac_singleton_set", "frac_ambiguous_set",
            "frac_called_other", "frac_called_unsure", "frac_committed", "acc_when_committed", "aurc",
            "acc_at_50pct_coverage", "acc_at_70pct_coverage", "acc_at_90pct_coverage"]
    comp = comp[cols].sort_values(["scope", "model"], key=lambda s: s.map({"all_mice": "0"}).fillna(s))
    comp.to_csv(OUT / "comparison_vs_iteration3.csv", index=False)
    pd.set_option("display.width", 250)
    print(comp[comp["scope"] == "all_mice"].set_index("model").T.round(3).to_string())
    for col in ("prediction", "prediction_novelty_centered", "prediction_no_novelty"):
        print(f"\nDecisions on labeled cells ({col}):")
        print(pd.crosstab(pred["cell_type"], pred[col]).to_string())
    print("\nShare called Other per mouse:")
    print(pred.groupby("mouse_id")[["is_novel", "is_novel_centered"]].mean().round(2).to_string())
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
