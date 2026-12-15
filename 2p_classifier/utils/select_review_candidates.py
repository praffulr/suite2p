"""Shortlist the most confident unlabeled PV and SST calls for manual verification by an expert.

Uses the iteration-3 model (6 features) trained on all 5 mice
(results/openSetClassifier/cells_only_reduced6/final_model_predictions.csv); nothing is refit.

Eligibility (gates)
  - committed call: conformal set is {PV} or {SST} and the cell is not novel
  - typical of the labeled cells: novelty <= the 90th percentile of labeled cells' novelty. A linear model's
    probability saturates when a cell lies far out along the PV/SST axis, so near-threshold cells can have
    extreme P(call) while being atypical of either type
  - mouse not in --exclude-mice (default 5882: its labels disagree with the features even in-sample,
    AUROC 0.67, and labeled PVs there are called SST, so its probabilities are not trustworthy)

Ranking score: a conservative probability that the call is right
    confidence_score = P(call) - 1.96 * sqrt(sd_runs^2 + sd_models^2)
  P(call)    calibrated P(PV) or P(SST) of the all-mice model
  sd_runs    spread from bootstrapping the cell's 90 runs (95% CI width / 3.92): is the call stable
             over which runs were recorded?
  sd_models  SD of P(SST) across the 5 leave-one-mouse-out models: is the call stable over which mice
             were used for training?
It is roughly the lower end of a 95% interval for P(call). It is ranked per type, because P(PV) and
P(SST) are on different scales (the calibration favours SST).

Usage
-----
    python utils/select_review_candidates.py
    python utils/select_review_candidates.py --top-k 20 --exclude-mice
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRED_FILE = ROOT / "results" / "openSetClassifier" / "cells_only_reduced6" / "final_model_predictions.csv"
DATA_DIR = ROOT / "data"
OUT_FILE = ROOT / "reviews" / "expert_verification_top10_PV_SST.csv"
CLASSES = ("PV", "SST")


def roi_info(data_dir: Path) -> pd.DataFrame:
    """Plane, median pixel (y, x) as the suite2p GUI shows them, and the original curated cell label of
    every ROI (backup/iscell_all; the top-level iscell.npy was overwritten with a type label in some mice).

    iscell_original: 1 / 0 from the curated list, "no list" for mice whose iscell_all is empty (6878).
    """
    rows = []
    for folder in sorted(p for p in data_dir.iterdir() if (p / "stat.npy").is_file()):
        stat = np.load(folder / "stat.npy", allow_pickle=True)
        curated = np.load(folder / "backup" / "iscell_all" / "iscell.npy")[:, 0] > 0.5
        rows += [{"mouse_id": folder.name.split("_")[0], "unit_id": i, "plane": int(s.get("iplane", 0)),
                  "med_y": int(s["med"][0]), "med_x": int(s["med"][1]),
                  "iscell_original": int(curated[i]) if curated.any() else "no list"}
                 for i, s in enumerate(stat)]
    return pd.DataFrame(rows)


def heuristic_note(max_novelty: float, exclude_mice, top_k: int) -> str:
    return (
        f"HEURISTIC: iteration-3 model (6 features: spks pop_coupling / skewness / event_rate_hz / lag1_autocorr, "
        f"Fc dff_std / corr_with_Fneu) trained on labeled cells of all 5 mice; predictions for unlabeled cells. "
        f"GATES: (1) committed call - conformal set is {{PV}} or {{SST}} (alpha = 0.1) and not novel; "
        f"(2) typical of labeled cells - novelty (Mahalanobis distance to nearest of PV / SST) <= {max_novelty:.2f} "
        f"(90th percentile of labeled cells), since a linear model gives extreme probabilities to atypical cells; "
        f"(3) mice excluded: {', '.join(exclude_mice) or 'none'} (5882 labels disagree with the features even "
        f"in-sample, AUROC 0.67). "
        f"SCORE: confidence_score = P(call) - 1.96 * sqrt(sd_runs^2 + sd_models^2), roughly the lower end of a "
        f"95% interval for P(call). P(call) = Platt-calibrated P(PV) or P(SST); sd_runs = SD of P(call) from "
        f"bootstrapping the cell's 90 baseline runs (stability over which runs were recorded); sd_models = SD of "
        f"P(SST) over the 5 leave-one-mouse-out models (stability over which mice were trained on). Top {top_k} "
        f"per type, ranked separately because P(PV) and P(SST) are on different scales. "
        f"NOTE: mouse 6878 has no curated cell list (backup/iscell_all is empty), so its ROIs were included only "
        f"because suite2p's cell probability > 0.5; please also confirm they are cells before judging PV vs SST."
    )


def score_calls(pred: pd.DataFrame) -> pd.DataFrame:
    df = pred.copy()
    is_sst = df["prediction"] == "SST"
    df["p_call"] = np.where(is_sst, df["p_sst"], df["p_pv"])
    df["p_call_ci_low"] = np.where(is_sst, df["p_sst_ci_low"], 1 - df["p_sst_ci_high"])
    df["p_call_ci_high"] = np.where(is_sst, df["p_sst_ci_high"], 1 - df["p_sst_ci_low"])
    sd_runs = (df["p_sst_ci_high"] - df["p_sst_ci_low"]) / 3.92
    df["confidence_score"] = df["p_call"] - 1.96 * np.sqrt(sd_runs ** 2 + df["p_sst_model_std"] ** 2)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top-k", type=int, default=10, help="Cells per predicted type")
    parser.add_argument("--exclude-mice", nargs="*", default=["5882"])
    parser.add_argument("--novelty-quantile", type=float, default=0.9,
                        help="Max novelty, as a quantile of labeled cells' novelty")
    parser.add_argument("--out", default=str(OUT_FILE))
    args = parser.parse_args()

    pred = pd.read_csv(PRED_FILE, dtype={"mouse_id": str})
    labeled = pred[pred["cell_type"].isin(CLASSES)]
    max_novelty = labeled["novelty"].quantile(args.novelty_quantile)

    cand = score_calls(pred[(pred["cell_type"] == "Unlabeled") & pred["prediction"].isin(CLASSES)])
    eligible = cand[(cand["novelty"] <= max_novelty) & ~cand["mouse_id"].isin(args.exclude_mice)]
    print(f"Unlabeled committed calls: {cand['prediction'].value_counts().to_dict()}; eligible after gates "
          f"(novelty <= {max_novelty:.2f}, excluding mice {args.exclude_mice}): "
          f"{eligible['prediction'].value_counts().to_dict()}")

    top = (eligible.sort_values("confidence_score", ascending=False).groupby("prediction").head(args.top_k)
           .sort_values(["prediction", "confidence_score"], ascending=[True, False]))
    top["rank"] = top.groupby("prediction").cumcount() + 1
    top = top.merge(roi_info(DATA_DIR), on=["mouse_id", "unit_id"], how="left")
    top = top.rename(columns={"prediction": "predicted_type", "p_sst_model_std": "p_sst_sd_across_models"})
    top["comments"] = ""

    cols = ["mouse_id", "unit_id", "plane", "predicted_type", "confidence_score", "comments"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # Last row: how the cells were selected and scored, in the first column
    note = pd.DataFrame([{c: "" for c in cols} | {"mouse_id": heuristic_note(max_novelty, args.exclude_mice, args.top_k)}])
    pd.concat([top[cols].round(3).astype(object), note], ignore_index=True).to_csv(args.out, index=False)

    pd.set_option("display.width", 250)
    print(top[["predicted_type", "rank", "mouse_id", "unit_id", "plane", "confidence_score", "p_call", "p_call_ci_low",
               "p_call_ci_high", "p_sst_sd_across_models", "run_agreement", "novelty", "suite2p_prob",
               "iscell_original"]].round(3).to_string(index=False))
    print(f"\nSaved {len(top)} cells to {args.out}")


if __name__ == "__main__":
    main()
