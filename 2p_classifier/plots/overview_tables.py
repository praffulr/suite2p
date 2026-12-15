"""Cross-experiment comparison tables and figures (PV vs SST, all experiments so far).

Every number is read from a saved result file of the experiment that produced it (listed in the `source` column of
each output table). The only exception is the SOM-Cre external-test shares, which are copied from
reviews/som_cre_external_test.md (their per-variant prediction files are spread over several folders).

Outputs (plots/data/ and plots/figures/):
  performance_overview.csv   one row per approach: input, architecture, pooling to a cell score, LOMO AUROC
                             (pooled, mean over mice, mean without 5882, per mouse), balanced accuracy, delta vs it3
  input_changes.csv          what changing one input did (before -> after), with the model it was measured on
  pooling_methods.csv        how window / token / day scores are combined into a cell score, and what it changes
  other_validations.csv      leave-one-day-out, exp4 controls, SOM-Cre external test, open-set commitment
  overview_auroc.png         dot plot of pooled and mean-over-mice AUROC per approach (LOMO, 179 cells)
  per_mouse_heatmap.png      LOMO AUROC per held-out mouse for the main approaches

Usage (from 2p_classifier/, any env with pandas + matplotlib + scikit-learn):
    python plots/overview_tables.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT / "plots" / "data", ROOT / "plots" / "figures"
MICE = ["5882", "5950", "5952", "5954", "6878"]
OSC = ROOT / "results" / "openSetClassifier"


def row(group, approach, inp, arch, pool, seeds, pooled, per_mouse, bal, source, ref=False):
    pm = {m: float(per_mouse[m]) for m in MICE}
    return dict(group=group, approach=approach, input=inp, architecture=arch, pooling=pool, seeds=seeds,
                auroc_pooled=float(pooled), auroc_mean=np.mean(list(pm.values())),
                auroc_without_5882=np.mean([pm[m] for m in MICE[1:]]), balanced_acc=float(bal),
                **{f"auroc_{m}": pm[m] for m in MICE}, source=source, reference=ref)


def from_osc(path, scope_col="scope", pooled_scope="all_mice", variant=None, vcol="variant"):
    """Open-set-classifier style metrics file: one row per scope (pooled + each mouse)."""
    d = pd.read_csv(path, dtype={scope_col: str})
    if variant is not None:
        d = d[d[vcol] == variant]
    s = d.set_index(scope_col)
    return s.loc[pooled_scope, "auroc"], {m: s.loc[m, "auroc"] for m in MICE}, s.loc[pooled_scope, "balanced_acc"]


def from_cmp(model, seed):
    d = pd.read_csv(ROOT / "results/model_comparison/metrics_all_models.csv", dtype={"seed": str})
    r = d[(d.model == model) & (d.seed == str(seed))].iloc[0]
    return r.auroc_pooled, {m: r[f"auroc_{m}"] for m in MICE}, r.balanced_acc


def from_exp5(variant, unit="cell_day_mean"):
    d = pd.read_csv(ROOT / "exp5_session_embedding/results/phase1/metrics.csv", dtype={"scope": str})
    d = d[(d.variant == variant) & (d.unit == unit)].groupby("scope")[["auroc", "balanced_accuracy"]].mean()
    return d.loc["pooled", "auroc"], {m: d.loc[m, "auroc"] for m in MICE}, d.loc["pooled", "balanced_accuracy"]


def performance_overview() -> pd.DataFrame:
    F = "Feature-based open-set classifier"
    W4 = "256-frame windows (16.5 s) · spks, dff, pop, neu · scaled per mouse"
    MEANWIN = "mean of the window logits over all non-overlapping windows of the 90 runs"
    E5 = "Exp5 · whole-day models (no pop)"
    W3 = "256-frame windows · spks, dff, neu · one global scale per channel"
    DAY = "whole day (30 runs, 12k–47k frames) · spks, dff, neu + run-start marker · global scale"
    rows = [
        row(F, "Iteration 1", "21 features per run (F, Fc, spks), scaled within mouse", "logistic regression per run",
            "mean of the 90 run logits", "–", *from_osc(OSC / "cells_only/metrics_summary.csv"),
            "results/openSetClassifier/cells_only/metrics_summary.csv"),
        row(F, "Iteration 2", "8 features per run", "logistic regression per run", "mean of the 90 run logits", "–",
            *from_osc(OSC / "cells_only_reduced8/metrics_summary.csv"),
            "results/openSetClassifier/cells_only_reduced8/metrics_summary.csv"),
        row(F, "Iteration 3 (reference)", "6 features per run, incl. pop_coupling", "logistic regression per run",
            "mean of the 90 run logits", "–", *from_osc(OSC / "cells_only_reduced6/metrics_summary.csv"),
            "results/openSetClassifier/cells_only_reduced6/metrics_summary.csv", ref=True),
        row(F, "Iteration 3, coupling to non-cell ROIs", "6 features; pop_coupling against non-cell ROIs only",
            "logistic regression per run", "mean of the 90 run logits", "–",
            *from_osc(OSC / "pop_coupling_variants/lomo_metrics.csv", pooled_scope="pooled", variant="noncells"),
            "results/openSetClassifier/pop_coupling_variants/lomo_metrics.csv (noncells)"),
        row(F, "Iteration 3 without pop_coupling", "5 features, no population statistic",
            "logistic regression per run", "mean of the 90 run logits", "–",
            *from_osc(OSC / "pop_coupling_variants/lomo_metrics.csv", pooled_scope="pooled", variant="none"),
            "results/openSetClassifier/pop_coupling_variants/lomo_metrics.csv (none)"),
        row("Exp2 · spectral features and Siamese", "Spectral features only",
            "5 Welch band powers + 5 band coherences with pop, per run", "logistic regression per run",
            "mean of the 90 run logits", "–",
            *from_osc(ROOT / "exp2_Siamese/results/stage0/lomo_metrics.csv", pooled_scope="pooled",
                      variant="spectral_only"), "exp2_Siamese/results/stage0/lomo_metrics.csv (spectral_only)"),
        row("Exp2 · spectral features and Siamese", "Iteration 3 + spectral features",
            "6 features + 10 spectral features per run", "logistic regression per run", "mean of the 90 run logits",
            "–", *from_osc(ROOT / "exp2_Siamese/results/stage0/lomo_metrics.csv", pooled_scope="pooled",
                           variant="+both"), "exp2_Siamese/results/stage0/lomo_metrics.csv (+both)"),
        row("Exp2 · spectral features and Siamese", "Siamese network", W4,
            "1D ResNet encoder + 64-d projection; pair head P(same type)",
            "window: mean P(same | SST refs) − mean P(same | PV refs), 16 reference windows per training cell; "
            "cell: mean over windows", "2-seed ensemble", *from_cmp("siamese", "ensemble"),
            "results/model_comparison/metrics_all_models.csv (siamese, ensemble)"),
        row("Exp3 · CNNs on signal windows", "MiniRocket + ridge", W4,
            "10,000 fixed random convolution kernels + ridge classifier", "mean ridge decision over windows", "seed 0",
            *from_cmp("minirocket", 0), "results/model_comparison/metrics_all_models.csv (minirocket)"),
        row("Exp3 · CNNs on signal windows", "1D ResNet", W4, "residual 1D CNN, global average pooling in the window",
            MEANWIN, "3-seed ensemble", *from_cmp("resnet1d", "ensemble"),
            "results/model_comparison/metrics_all_models.csv (resnet1d, ensemble)"),
        row("Exp3 · CNNs on signal windows", "InceptionTime", W4,
            "6 Inception modules (kernels 39/19/9 + max-pool), 2 residual blocks, global average pooling → 128-d",
            MEANWIN, "3-seed ensemble", *from_cmp("inception", "ensemble"),
            "results/model_comparison/metrics_all_models.csv (inception, ensemble)"),
        row("Exp3 · CNNs on signal windows", "ResNet-18 on spectrograms, ImageNet-pretrained",
            "log-STFT images of spks, pop, neu (17 frequency × 65 time bins) per window",
            "ResNet-18, layer4 + head trained, 2D global average pooling", MEANWIN, "seed 0",
            *from_cmp("resnet18_spec_pretrained", 0),
            "results/model_comparison/metrics_all_models.csv (resnet18_spec_pretrained)"),
        row("Exp3 · CNNs on signal windows", "ResNet-18 on spectrograms, from scratch",
            "log-STFT images of spks, pop, neu", "ResNet-18 trained from scratch", MEANWIN, "seed 0",
            *from_cmp("resnet18_spec_scratch", 0),
            "results/model_comparison/metrics_all_models.csv (resnet18_spec_scratch)"),
        row("Exp3 · CNNs on signal windows", "1D ResNet without pop",
            "256-frame windows · spks, dff, neu · scaled per mouse", "residual 1D CNN", MEANWIN, "seed 0",
            *from_cmp("resnet1d_no_pop", 0), "results/model_comparison/metrics_all_models.csv (resnet1d_no_pop)"),
    ]
    d = pd.read_csv(ROOT / "exp3_CNN/results/inception_no_pop/metrics.csv").iloc[0]
    rows.append(row("Exp3 · CNNs on signal windows", "InceptionTime without pop",
                    "256-frame windows · spks, dff, neu · scaled per mouse", "InceptionTime", MEANWIN, "seed 0",
                    d.auroc_pooled, {m: d[f"auroc_{m}"] for m in MICE}, d.balanced_acc,
                    "exp3_CNN/results/inception_no_pop/metrics.csv"))
    for v, name, inp, arch, pool in [
        ("window_avg", "Window average (exp3 InceptionTime)", W3, "InceptionTime",
         "mean of window logits per day → mean of the 3 day logits"),
        ("window_avg_noneu", "Window average, no neu", "256-frame windows · spks, dff · global scale",
         "InceptionTime", "mean of window logits per day → mean of the 3 day logits"),
        ("session_attn_d32", "Whole day, transformer, d 32", DAY,
         "Inception stem → learned ×16 downsampling → 2 transformer layers",
         "attention pooling over the day's tokens → day logit → mean of the 3 day logits"),
        ("session_attn_d64", "Whole day, transformer, d 64", DAY, "same, d 64", "attention pooling → mean of 3 days"),
        ("session_tcn_d64", "Whole day, dilated convolutions, d 64", DAY,
         "Inception stem → ×16 downsampling → 10 dilated conv layers (reach ≈ 34 min)",
         "attention pooling → mean of 3 days"),
        ("session_meanpool_d64", "Whole day, no context layer, d 64", DAY, "Inception stem → ×16 downsampling",
         "mean over the day's tokens → mean of 3 days"),
    ]:
        rows.append(row(E5, name, inp, arch, pool, "mean of 3 seeds", *from_exp5(v),
                        f"exp5_session_embedding/results/phase1/metrics.csv ({v}, cell_day_mean)"))
    m6 = ROOT / "exp6_lstm_session/results/lstm_d32/metrics.csv"
    if m6.exists():                                     # exp6: same data / training / scoring as exp5
        d6 = pd.read_csv(m6, dtype={"scope": str})
        d6 = d6[d6.unit == "cell_day_mean"].groupby("scope")[["auroc", "balanced_accuracy"]].mean()
        n6 = pd.read_csv(m6).seed.nunique()
        rows.append(row("Exp6 · whole-day LSTM (no pop)", "Whole day, bidirectional LSTM, d 32", DAY,
                        "light conv front end (4 → 16 → 32 → 32, ×16 downsampling) → 1-layer BiLSTM",
                        "attention pooling over the day's tokens → day logit → mean of the 3 day logits",
                        f"mean of {n6} seed{'s' if n6 > 1 else ''}", d6.loc["pooled", "auroc"],
                        {mm: d6.loc[mm, "auroc"] for mm in MICE}, d6.loc["pooled", "balanced_accuracy"],
                        "exp6_lstm_session/results/lstm_d32/metrics.csv (cell_day_mean)"))
    out = pd.DataFrame(rows)
    ref = out[out.reference].iloc[0]
    out["delta_pooled_vs_it3"] = out.auroc_pooled - ref.auroc_pooled
    out["delta_mean_vs_it3"] = out.auroc_mean - ref.auroc_mean
    return out


def input_changes(ov: pd.DataFrame) -> pd.DataFrame:
    A = ov.set_index("approach")
    occ = pd.read_csv(ROOT / "exp3_CNN/results/inception_occlusion/occlusion_metrics.csv").set_index("condition")
    sc = pd.concat([pd.read_csv(ROOT / f"exp3_CNN/results/{t}/scoring_metrics.csv")
                    for t in ("inception_occlusion", "inception_w128", "inception_w64")])
    sc = sc[sc.rule == "windows_mean"].set_index("window")
    rows = []

    def add(change, model, before, after, b, a, source):
        rows.append(dict(change=change, model=model, before=before, after=after, pooled_before=b[0],
                         pooled_after=a[0], mean_before=b[1], mean_after=a[1], source=source))

    pm = lambda n: (A.loc[n, "auroc_pooled"], A.loc[n, "auroc_mean"])  # noqa: E731
    add("Fewer, less redundant features", "feature classifier", "21 features (iteration 1)", "6 features (iteration 3)",
        pm("Iteration 1"), pm("Iteration 3 (reference)"), "metrics_summary.csv of cells_only / cells_only_reduced6")
    add("Remove the population statistic", "feature classifier", "with pop_coupling", "without",
        pm("Iteration 3 (reference)"), pm("Iteration 3 without pop_coupling"), "pop_coupling_variants/lomo_metrics.csv")
    add("Couple to non-cell ROIs instead of all ROIs", "feature classifier", "all ROIs", "non-cell ROIs only",
        pm("Iteration 3 (reference)"), pm("Iteration 3, coupling to non-cell ROIs"),
        "pop_coupling_variants/lomo_metrics.csv")
    add("Add spectral features", "feature classifier", "6 features", "6 + 10 spectral",
        pm("Iteration 3 (reference)"), pm("Iteration 3 + spectral features"), "exp2 stage0/lomo_metrics.csv")
    add("Raw signal windows instead of features", "iteration 3 → InceptionTime", "6 features", "4-channel windows",
        pm("Iteration 3 (reference)"), pm("InceptionTime"), "metrics_all_models.csv")
    i = occ.loc["intact"]
    add("Remove the pop channel (retrain)", "InceptionTime, seed 0", "4 channels", "spks, dff, neu",
        (i.auroc_pooled, i.auroc_mean), pm("InceptionTime without pop"), "occlusion_metrics.csv / inception_no_pop")
    add("Remove the pop channel (retrain)", "1D ResNet, seed 0", "4 channels", "spks, dff, neu",
        (A.loc["1D ResNet", "auroc_pooled"], A.loc["1D ResNet", "auroc_mean"]), pm("1D ResNet without pop"),
        "metrics_all_models.csv")
    for cond, label in [("zero_pop", "pop set to 0"), ("swap_pop", "pop from another window"),
                        ("swap_dff", "dff from another window"), ("swap_neu", "neu from another window"),
                        ("swap_spks", "spks from another window")]:
        o = occ.loc[cond]
        add("Occlude one channel at test time (no retraining)", "InceptionTime, seed 0", "intact", label,
            (i.auroc_pooled, i.auroc_mean), (o.auroc_pooled, o.auroc_mean), "inception_occlusion/occlusion_metrics.csv")
    for w in (128, 64):
        add("Shorter windows (kernels scaled)", "InceptionTime, seed 0", "256 frames (16.5 s)",
            f"{w} frames ({w / 15.49:.1f} s)", (sc.loc[256, "auroc_pooled"], sc.loc[256, "auroc_mean"]),
            (sc.loc[w, "auroc_pooled"], sc.loc[w, "auroc_mean"]), f"inception_w{w}/scoring_metrics.csv")
    add("Spectrogram images instead of raw traces", "InceptionTime → ResNet-18 pretrained", "raw windows",
        "log-STFT images", pm("InceptionTime"), pm("ResNet-18 on spectrograms, ImageNet-pretrained"),
        "metrics_all_models.csv")
    add("Remove neu", "exp5 window average (per cell)", "spks, dff, neu", "spks, dff",
        pm("Window average (exp3 InceptionTime)"), pm("Window average, no neu"), "exp5 phase1/metrics.csv")
    add("Whole day in one pass instead of windows", "exp5 (per cell)", "window average", "transformer d 32",
        pm("Window average (exp3 InceptionTime)"), pm("Whole day, transformer, d 32"), "exp5 phase1/metrics.csv")
    d = pd.DataFrame(rows)
    d["delta_pooled"] = d.pooled_after - d.pooled_before
    d["delta_mean"] = d.mean_after - d.mean_before
    return d


def pooling_methods() -> pd.DataFrame:
    rows = []
    sc = pd.read_csv(ROOT / "exp3_CNN/results/inception_occlusion/scoring_metrics.csv").set_index("rule")
    names = {"windows_mean": "mean of window logits (standard)", "windows_median": "median of window logits",
             "windows_trimmed": "20% trimmed mean of window logits",
             "windows_plus_end": "windows + one end-aligned window per run",
             "run_mean": "whole run in one pass, mean over runs", "run_weighted": "whole run, weighted by run length"}
    for r, n in names.items():
        x = sc.loc[r]
        rows.append(dict(level="Across the windows of a cell (all 3 days)", method=n,
                         model="exp3 InceptionTime 256, seed 0, LOMO", auroc_pooled=x.auroc_pooled,
                         auroc_mean=x.auroc_mean, frames_scored=x.frac_frames_scored,
                         source="exp3_CNN/results/inception_occlusion/scoring_metrics.csv"))
    m = pd.read_csv(ROOT / "exp5_session_embedding/results/phase1/metrics.csv", dtype={"scope": str})
    for v, n in [("window_avg", "mean of the day's window logits"),
                 ("session_meanpool_d64", "learned model, mean over the day's tokens (no context layer)"),
                 ("session_attn_d32", "attention pooling after a transformer, d 32"),
                 ("session_attn_d64", "attention pooling after a transformer, d 64"),
                 ("session_tcn_d64", "attention pooling after dilated convolutions, d 64")]:
        for unit, level in [("session", "Within one day (exp5, each day scored alone)"),
                            ("cell_day_mean", "Then across the 3 days (mean of day logits)")]:
            g = m[(m.variant == v) & (m.unit == unit)].groupby("scope").auroc.mean()
            rows.append(dict(level=level, method=n, model=f"exp5 {v}, mean of 3 seeds, LOMO",
                             auroc_pooled=g["pooled"], auroc_mean=g["mean_over_mice"], frames_scored=np.nan,
                             source=f"exp5_session_embedding/results/phase1/metrics.csv ({v}, {unit})"))
    m6 = ROOT / "exp6_lstm_session/results/lstm_d32/metrics.csv"
    if m6.exists():
        g6 = pd.read_csv(m6, dtype={"scope": str})
        for unit, level in [("session", "Within one day (exp5, each day scored alone)"),
                            ("cell_day_mean", "Then across the 3 days (mean of day logits)")]:
            g = g6[g6.unit == unit].groupby("scope").auroc.mean()
            rows.append(dict(level=level, method="attention pooling after a bidirectional LSTM, d 32 (exp6)",
                             model=f"exp6 lstm_d32, mean of {g6.seed.nunique()} seed(s), LOMO", auroc_pooled=g["pooled"],
                             auroc_mean=g["mean_over_mice"], frames_scored=np.nan,
                             source=f"exp6_lstm_session/results/lstm_d32/metrics.csv ({unit})"))
    return pd.DataFrame(rows)


def other_validations() -> pd.DataFrame:
    rows = []
    l3 = pd.read_csv(OSC / "cells_only_reduced6/leave_one_day_out/metrics.csv", dtype={"test_day": str})
    li = pd.read_csv(ROOT / "exp3_CNN/results/inception_lodo/metrics.csv", dtype={"test_day": str})
    for name, d, src in [("Iteration 3", l3, "cells_only_reduced6/leave_one_day_out/metrics.csv"),
                         ("InceptionTime (mean of 3 seeds)", li, "exp3_CNN/results/inception_lodo/metrics.csv")]:
        p = d[(d.test_day == "pooled") & (d.scope == "all_mice")]
        if p.empty:                       # iteration 3 file has no pooled row: pool its predictions
            pr = pd.read_csv(OSC / "cells_only_reduced6/leave_one_day_out/lodo_predictions_all_cells.csv")
            pr = pr[pr.cell_type.isin(["PV", "SST"])]
            y = (pr.cell_type == "SST").astype(int)
            au = roc_auc_score(y, pr.p_sst)
            call = (pr.p_sst > 0.5).astype(int)
            bal = 0.5 * ((call[y == 1] == 1).mean() + (call[y == 0] == 0).mean())
        else:
            au, bal = p.auroc.mean(), p.balanced_accuracy.mean()
        rows.append(dict(validation="Leave one day out (537 cell-days)", approach=name, value=f"AUROC {au:.3f}",
                         detail=f"balanced accuracy {bal:.3f}", source=src))
    # exp4 controls: the held-out training mouse of each run, pooled over the 4 runs (2311 excluded)
    tm = ["5882", "5950", "5952", "5954"]
    lomo = pd.read_csv(ROOT / "exp3_CNN/results/inception/lomo_predictions.csv", dtype={"mouse_id": str})
    lomo = lomo[lomo.mouse_id.isin(tm)]
    for name, d, col in [("LOMO, no SOM-Cre (exp3 InceptionTime, seed 0)", lomo, "logit"),
                         ("Exp4a control: + 1 SOM-Cre mouse", pd.read_csv(
                             ROOT / "exp4_SOM_transfer/results/exp4a_control/predictions.csv", dtype={"mouse_id": str}),
                          "logit_windows"),
                         ("Exp4 control: + 3 SOM-Cre mice", pd.read_csv(
                             ROOT / "exp4_SOM_transfer/results/control/predictions.csv", dtype={"mouse_id": str}),
                          "logit_windows")]:
        d = d[d.mouse_id.isin(tm)]
        rows.append(dict(validation="PV cells of new training mice, with SOM-Cre mice in training (117 cells, 4 mice)",
                         approach=name, value=f"AUROC {roc_auc_score(d.y, d[col]):.3f}",
                         detail=f"PV recall {((d[col] <= 0) & (d.y == 0)).sum() / (d.y == 0).sum():.2f}",
                         source="exp4_SOM_transfer/results/*/predictions.csv; exp3_CNN/results/inception"))
    for name, share in [("Iteration 3 (6 features)", "69%"), ("InceptionTime 256, window scoring", "16%"),
                        ("InceptionTime 256 without pop", "36%"), ("Exp4: + 3 SOM-Cre mice in training", "100%"),
                        ("Exp4a: + 1 SOM-Cre mouse in training", "100%")]:
        rows.append(dict(validation="SOM-Cre external test: share of the 121 SST cells called SST", approach=name,
                         value=share, detail="exp4/4a: probably a recording shortcut" if "Exp4" in name else "",
                         source="reviews/som_cre_external_test.md (within-mouse scaling)"))
    cmp_ = ROOT / "exp3_CNN/results/inception_open_set/comparison_vs_iteration3.csv"
    for name, path, model in [("Iteration 3", cmp_, "iteration3_6features"),
                              ("InceptionTime score + open-set layers, no novelty", cmp_, "inceptiontime_no_novelty"),
                              ("InceptionTime, novelty on mouse-centered embedding", cmp_,
                               "inceptiontime_novelty_centered")]:
        s = pd.read_csv(path)
        s = s[(s.scope == "all_mice") & (s.model == model)].iloc[0]
        rows.append(dict(validation="Open-set decision on labeled cells (commits PV or SST, else Unsure / Other)",
                         approach=name, value=f"commits {s.frac_committed:.0%}",
                         detail=f"accuracy when committed {s.acc_when_committed:.3f}", source=f"{path.relative_to(ROOT)} ({model})"))
    return pd.DataFrame(rows)


def figures(ov: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    d = ov.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.34 * len(d) + 1.2), constrained_layout=True)
    y = np.arange(len(d))
    ax.hlines(y, d[["auroc_pooled", "auroc_mean"]].min(axis=1), d[["auroc_pooled", "auroc_mean"]].max(axis=1), color="#c9ced6")
    ax.scatter(d.auroc_pooled, y, color="#2a78d6", s=36, label="pooled over 179 cells", zorder=3)
    ax.scatter(d.auroc_mean, y, color="#eb6834", s=36, label="mean over 5 held-out mice", zorder=3)
    ref = ov[ov.reference].iloc[0]
    ax.axvline(ref.auroc_pooled, color="#8a919b", lw=1, ls=":")
    ax.set_yticks(y, [f"{a}  [{g.split(' ·')[0]}]" for a, g in zip(d.approach, d.group)], fontsize=8.5)
    ax.set_xlabel("LOMO AUROC (SST positive); dotted line = iteration 3 pooled")
    ax.set_xlim(0.78, 0.97)
    ax.grid(axis="x", color="#eee")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("PV vs SST, leave-one-mouse-out, 179 labeled cells: every approach so far", fontsize=10.5)
    fig.savefig(FIG / "overview_auroc.png", dpi=130)
    plt.close(fig)

    keep = ["Iteration 3 (reference)", "Spectral features only", "Siamese network", "MiniRocket + ridge", "1D ResNet",
            "InceptionTime", "InceptionTime without pop", "Window average (exp3 InceptionTime)",
            "Whole day, transformer, d 32", "Whole day, dilated convolutions, d 64"]
    h = ov.set_index("approach").loc[keep, [f"auroc_{m}" for m in MICE] + ["auroc_pooled"]]
    fig, ax = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
    im = ax.imshow(h.values, cmap="Blues", vmin=0.65, vmax=1.0, aspect="auto")
    for (r, c), v in np.ndenumerate(h.values):
        ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=8, color="white" if v > 0.86 else "black")
    ax.set_xticks(range(6), MICE + ["pooled"])
    ax.set_yticks(range(len(keep)), keep, fontsize=8.5)
    fig.colorbar(im, ax=ax, shrink=0.8, label="LOMO AUROC")
    ax.set_title("AUROC per held-out mouse (exp5 rows: per cell, mean of 3 seeds)", fontsize=10)
    fig.savefig(FIG / "per_mouse_heatmap.png", dpi=130)
    plt.close(fig)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    ov = performance_overview()
    ov.to_csv(DATA / "performance_overview.csv", index=False)
    input_changes(ov).to_csv(DATA / "input_changes.csv", index=False)
    pooling_methods().to_csv(DATA / "pooling_methods.csv", index=False)
    other_validations().to_csv(DATA / "other_validations.csv", index=False)
    figures(ov)
    pd.set_option("display.width", 200)
    print(ov[["approach", "auroc_pooled", "auroc_mean", "auroc_without_5882", "balanced_acc",
              "delta_pooled_vs_it3"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
