"""Assemble the results page (claude.ai artifact "2PClassifier_BartosLab") from the plots/ outputs.

The page is plots/artifact/template.html with these placeholders filled:
  __T_PERF__    performance overview table        <- plots/data/performance_overview.csv
  __T_INPUTS__  input changes table               <- plots/data/input_changes.csv
  __T_POOL__    pooling methods table             <- plots/data/pooling_methods.csv
  __T_MICE__    per-mouse AUROC table             <- plots/data/performance_overview.csv
  __T_OTHER__   other validations table           <- plots/data/other_validations.csv
  __DATA__      Experiment 5 data (charts drawn in the page's script) <- plots/data/exp5_summary.json
  __ARCHPNG__   exp3 InceptionTime diagram        <- exp3_CNN/figures/inceptiontime_architecture.png
  __WL_PNG__, __WL_PICKS__, __WL_CODE__   window-logits figure, its 3 cells, and its plotting code
                <- plots/figures/window_logits_exp3_seed0.png, plots/data/window_logits_exp3_seed0_picks.csv,
                   plots/window_logits.py
  __SE_SVG__    Experiment 5 SessionEncoder diagram <- exp5_session_embedding/figures/session_encoder_architecture.svg
                (made by plots/exp5_architecture_diagram.py)
  __EXP6_SVG__, __EXP6_PNG__, __EXP6_TABLE__   Experiment 6 (BiLSTM) diagram, comparison figure and table
                <- exp6_lstm_session/figures/lstm_session_architecture.svg, plots/figures/exp6_lstm_vs_exp5.png,
                   plots/data/exp6_{comparison,per_mouse,neighbours}.csv (made by plots/exp6_lstm.py)
The narrative text is written in the template.

Usage (from 2p_classifier/):
    python plots/overview_tables.py && python plots/exp5_figures.py     # refresh the data first
    python plots/artifact/build_artifact.py                              # -> plots/artifact/2PClassifier_BartosLab.html
"""

from __future__ import annotations

import base64
import html
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "plots" / "data"
MICE = ["5882", "5950", "5952", "5954", "6878"]
e = html.escape


def f3(x) -> str:
    return "–" if pd.isna(x) else f"{x:.3f}"


def signed(x) -> str:
    if pd.isna(x):
        return "–"
    cls = "pos" if x > 0.0005 else "neg" if x < -0.0005 else ""
    return f'<span class="{cls}">{x:+.3f}</span>'


def bar(x, lo=0.75, hi=1.0, px=70) -> str:
    w = max(2, round((x - lo) / (hi - lo) * px))
    return f'<div class="bar"><i style="width:{w}px"></i><span>{x:.3f}</span></div>'


def perf_table(ov: pd.DataFrame) -> str:
    h = ['<table class="ov"><thead><tr><th>Approach</th><th>Pooled AUROC</th><th>Δ pooled vs it. 3</th>'
         '<th>Mean over mice</th><th>Without 5882</th><th>Balanced accuracy</th><th>Input</th>'
         '<th>Architecture</th><th>Pooling to a cell score</th><th>Seeds</th></tr></thead><tbody>']
    for g, d in ov.groupby("group", sort=False):
        h.append(f'<tr class="grp"><td colspan="10">{e(g)}</td></tr>')
        for r in d.itertuples():
            h.append(f'<tr class="{"ref" if r.reference else ""}"><td class="txt app">{e(r.approach)}</td>'
                     f'<td class="num">{bar(r.auroc_pooled)}</td><td class="num">{signed(r.delta_pooled_vs_it3)}</td>'
                     f'<td class="num">{f3(r.auroc_mean)}</td><td class="num">{f3(r.auroc_without_5882)}</td>'
                     f'<td class="num">{f3(r.balanced_acc)}</td><td class="txt">{e(r.input)}</td>'
                     f'<td class="txt">{e(r.architecture)}</td><td class="txt">{e(r.pooling)}</td>'
                     f'<td class="txt">{e(r.seeds)}</td></tr>')
    return "".join(h) + "</tbody></table>"


def inputs_table(d: pd.DataFrame) -> str:
    h = ['<table class="ov plain"><thead><tr><th>Change</th><th>Δ pooled</th><th>Pooled AUROC</th><th>Δ mean</th>'
         '<th>Mean over mice</th><th>Before → after</th><th>Measured on</th></tr></thead><tbody>']
    for r in d.itertuples():
        h.append(f'<tr><td class="txt app">{e(r.change)}</td><td class="num">{signed(r.delta_pooled)}</td>'
                 f'<td class="num">{f3(r.pooled_before)} → {f3(r.pooled_after)}</td><td class="num">{signed(r.delta_mean)}</td>'
                 f'<td class="num">{f3(r.mean_before)} → {f3(r.mean_after)}</td>'
                 f'<td class="txt">{e(r.before)} → {e(r.after)}</td><td class="txt">{e(r.model)}</td></tr>')
    return "".join(h) + "</tbody></table>"


def pool_table(d: pd.DataFrame) -> str:
    h = ['<table class="ov plain"><thead><tr><th>Pooling method</th><th>Pooled AUROC</th>'
         '<th>Mean over mice</th><th>Frames scored</th><th>Model</th></tr></thead><tbody>']
    for lvl, g in d.groupby("level", sort=False):
        h.append(f'<tr class="grp"><td colspan="5">{e(lvl)}</td></tr>')
        for r in g.itertuples():
            fs = "–" if pd.isna(r.frames_scored) else f"{r.frames_scored:.0%}"
            h.append(f'<tr><td class="txt app">{e(r.method)}</td>'
                     f'<td class="num">{bar(r.auroc_pooled, 0.80)}</td><td class="num">{f3(r.auroc_mean)}</td>'
                     f'<td class="num">{fs}</td><td class="txt">{e(r.model)}</td></tr>')
    return "".join(h) + "</tbody></table>"


def mice_table(ov: pd.DataFrame) -> str:
    keep = ["Iteration 3 (reference)", "Spectral features only", "Siamese network", "MiniRocket + ridge", "1D ResNet",
            "InceptionTime", "InceptionTime without pop", "Window average (exp3 InceptionTime)",
            "Whole day, transformer, d 32", "Whole day, dilated convolutions, d 64"]
    d = ov.set_index("approach").loc[keep]
    counts = {"5882": "13 / 16", "5950": "18 / 25", "5952": "6 / 19", "5954": "13 / 7", "6878": "20 / 42"}
    h = ['<table><thead><tr><th>Approach</th>' + "".join(f"<th>{m}<br><span style=\"font-weight:400\">{counts[m]}</span></th>"
                                                       for m in MICE) +
         '<th>Pooled<br><span style="font-weight:400">70 / 109</span></th></tr></thead><tbody>']
    for name, r in d.iterrows():
        cells = []
        for c in [f"auroc_{m}" for m in MICE] + ["auroc_pooled"]:
            k = max(0.0, min(1.0, (r[c] - 0.65) / 0.35))
            cells.append(f'<td class="hm" style="background:color-mix(in oklab, var(--seq-hi) {round(k * 100)}%, '
                         f'var(--seq-lo));color:var({"--on-hi" if k > .5 else "--on-lo"})">{r[c]:.3f}</td>')
        h.append(f'<tr><td><span class="vname">{e(name)}<small>{e(r.group.split(" ·")[0])}</small></span></td>'
                 + "".join(cells) + "</tr>")
    return "".join(h) + "</tbody></table>"


def other_table(d: pd.DataFrame) -> str:
    h = ['<table class="ov plain"><thead><tr><th>Approach</th><th>Result</th><th>Detail</th></tr></thead><tbody>']
    for v, g in d.groupby("validation", sort=False):
        h.append(f'<tr class="grp"><td colspan="3">{e(v)}</td></tr>')
        for r in g.itertuples():
            det = "" if pd.isna(r.detail) else r.detail
            h.append(f'<tr><td class="txt app">{e(r.approach)}</td><td class="num">{e(r.value)}</td>'
                     f'<td class="txt">{e(det)}</td></tr>')
    return "".join(h) + "</tbody></table>"


def picks_table(d: pd.DataFrame) -> str:
    h = ['<table class="ov plain" style="min-width:0"><thead><tr><th>Pick</th><th>Mouse</th><th>Unit</th>'
         '<th>True type</th><th>Called</th><th>Mean logit</th><th>Windows</th></tr></thead><tbody>']
    for r in d.itertuples():
        h.append(f'<tr><td class="txt app">{e(r.pick)}</td><td class="num">{r.mouse}</td><td class="num">{r.unit}</td>'
                 f'<td class="txt">{r.true_type}</td><td class="txt">{r.called}</td>'
                 f'<td class="num">{r.mean_logit:+.2f}</td><td class="num">{r.n_windows}</td></tr>')
    return "".join(h) + "</tbody></table>"


def uri(rel: str, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode((ROOT / rel).read_bytes()).decode()


def kmeans_table() -> str:
    f = DATA / "exp1_moment_kmeans_by_mouse.csv"
    if not f.exists():
        return ""
    d = pd.read_csv(f, dtype={"mouse_id": str})
    h = ['<table class="ov plain" style="min-width:0;margin-top:10px"><thead><tr><th>Mouse</th><th>ROIs</th>'
         '<th>Runs</th><th>Cluster 0</th><th>Cluster 1</th></tr></thead><tbody>']
    for r in d.itertuples():
        h.append(f'<tr><td class="txt app">{r.mouse_id}</td><td class="num">{r.n_units}</td><td class="num">{r.n_runs:,}</td>'
                 f'<td class="num">{getattr(r, "_2"):,} ({getattr(r, "_2") / r.n_runs:.0%})</td>'
                 f'<td class="num">{getattr(r, "_3"):,} ({getattr(r, "_3") / r.n_runs:.0%})</td></tr>')
    return "".join(h) + "</tbody></table>"


def exp6_table() -> str:
    """Exp6 BiLSTM against the exp5 models: AUROC per session / per cell, per held-out mouse, embedding statistics."""
    c = pd.read_csv(DATA / "exp6_comparison.csv")
    pm = pd.read_csv(DATA / "exp6_per_mouse.csv", index_col=0, dtype={"variant": str})
    nb = pd.read_csv(DATA / "exp6_neighbours.csv").groupby("v")[["same_cell", "purity"]].mean()
    mice = list(pm.columns)
    h = ['<table class="ov plain" style="min-width:760px"><thead><tr><th>Model</th><th>Seeds</th><th>Per session</th>'
         '<th>Per cell</th>' + "".join(f"<th>{m}</th>" for m in mice) +
         '<th>5-NN same type</th><th>Nearest = same cell</th></tr></thead><tbody>']
    for v in ["lstm_d32", "session_attn_d32", "session_meanpool_d64", "session_tcn_d64", "window_avg"]:
        g = c[c.variant == v].set_index("unit")
        name = g.name.iloc[0]
        row = f'<tr><td class="txt{" app" if v == "lstm_d32" else ""}">{e(name)}</td>'
        row += f'<td class="num">{int(g.seeds.iloc[0])}</td>'
        row += f'<td class="num">{f3(g.loc["session", "auroc_pooled"])}</td><td class="num">{f3(g.loc["cell_day_mean", "auroc_pooled"])}</td>'
        row += "".join(f'<td class="num">{f3(pm.loc[v, m])}</td>' for m in mice)
        if v in nb.index:
            row += f'<td class="num">{nb.loc[v, "purity"]:.0%}</td><td class="num">{nb.loc[v, "same_cell"]:.0%}</td>'
        else:
            row += '<td class="num">–</td><td class="num">–</td>'
        h.append(row + "</tr>")
    return "".join(h) + "</tbody></table>"


def main() -> None:
    ov = pd.read_csv(DATA / "performance_overview.csv", dtype=str, keep_default_na=False)
    for c in ov.columns:
        if c.startswith(("auroc", "balanced", "delta")):
            ov[c] = ov[c].astype(float)
    ov["reference"] = ov["reference"] == "True"
    t = (HERE / "template.html").read_text()
    data = (DATA / "exp5_summary.json").read_text()
    assert "</" not in data
    png = base64.b64encode((ROOT / "exp3_CNN/figures/inceptiontime_architecture.png").read_bytes()).decode()
    t = (t.replace("__T_PERF__", perf_table(ov))
          .replace("__T_INPUTS__", inputs_table(pd.read_csv(DATA / "input_changes.csv")))
          .replace("__T_POOL__", pool_table(pd.read_csv(DATA / "pooling_methods.csv")))
          .replace("__T_MICE__", mice_table(ov))
          .replace("__T_OTHER__", other_table(pd.read_csv(DATA / "other_validations.csv")))
          .replace("__DATA__", data)
          .replace("__ARCHPNG__", "data:image/png;base64," + png)
          .replace("__WL_PNG__", "data:image/png;base64," + base64.b64encode(
              (ROOT / "plots/figures/window_logits_exp3_seed0.png").read_bytes()).decode())
          .replace("__WL_PICKS__", picks_table(pd.read_csv(DATA / "window_logits_exp3_seed0_picks.csv")))
          .replace("__WL_CODE__", e((ROOT / "plots/window_logits.py").read_text()))
          .replace("__EXP1_SVG__", uri("plots/figures/exp1_moment_arcface_architecture.svg", "image/svg+xml"))
          .replace("__PROP_SVG__", uri("plots/figures/proposal_session_contrastive.svg", "image/svg+xml"))
          .replace("__EXP1_IMG_RUNS__", uri("plots/figures/exp1_moment_runs_k2.jpg", "image/jpeg"))
          .replace("__EXP1_IMG_UNITS__", uri("plots/figures/exp1_moment_units_k2.jpg", "image/jpeg"))
          .replace("__EXP1_IMG_ARC__", uri("plots/figures/exp1_arcface_hypersphere.jpg", "image/jpeg"))
          .replace("__EXP1_KMEANS__", kmeans_table())
          .replace("__SE_SVG__", "data:image/svg+xml;base64," + base64.b64encode(
              (ROOT / "exp5_session_embedding/figures/session_encoder_architecture.svg").read_bytes()).decode())
          .replace("__EXP6_SVG__", uri("exp6_lstm_session/figures/lstm_session_architecture.svg", "image/svg+xml"))
          .replace("__EXP6_PNG__", uri("plots/figures/exp6_lstm_vs_exp5.png", "image/png"))
          .replace("__EXP6_TABLE__", exp6_table()))
    assert not any(k in t for k in ("__T_", "__DATA__", "__ARCHPNG__", "__WL_", "__SE_", "__EXP1_", "__PROP_", "__EXP6_"))
    out = HERE / "2PClassifier_BartosLab.html"
    out.write_text(t)
    print(f"{out.relative_to(ROOT)}: {len(t) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
