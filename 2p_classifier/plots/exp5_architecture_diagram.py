"""Architecture diagram of the Experiment 5 SessionEncoder (transformer variant), in the style of the exp3
InceptionTime diagram (exp3_CNN/figures/inceptiontime_architecture.drawio).

It shows how the InceptionTime-style CNN stem hands its output to the transformer: stem (full frame rate) ->
learned x16 downsampling -> token sequence -> 2 transformer layers -> attention pooling -> head, with insets for one
Inception module, one transformer layer, and the attention pooling + head.

Every parameter count is read from the model itself (exp5_session_embedding/session_models.py instantiated on the
CPU), the session lengths from results/session_inputs/sessions.csv when present, and the AUROCs from
exp5_session_embedding/results/phase1/metrics.csv. Receptive fields follow from the kernel sizes and strides.

Outputs:
  exp5_session_embedding/figures/session_encoder_architecture.svg
  exp5_session_embedding/figures/session_encoder_architecture.png   (with --png; rendered with headless Chromium)

Usage (gpu_env or any env with torch, from 2p_classifier/):
    python plots/exp5_architecture_diagram.py [--d 32] [--png]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "exp5_session_embedding"))
OUT = ROOT / "exp5_session_embedding" / "figures"
W, H = 1700, 1015
FONT = "Helvetica, Arial, sans-serif"
# drawio palette, as in the exp3 diagram
C = dict(inp=("#dae8fc", "#6c8ebf"), inc=("#ffe6cc", "#d79b00"), add=("#d5e8d4", "#82b366"),
         down=("#fff2cc", "#d6b656"), tok=("#f5f5f5", "#666666"), tr=("#b1ddf0", "#10739e"),
         pool=("#e1d5e7", "#9673a6"), out=("#f8cecc", "#b85450"), panel=("#fafafa", "#bbbbbb"))
SVG: list[str] = []
DASH = ' stroke-dasharray="6 4"'


def text(x, y, s, size=12, anchor="start", color="#222", weight="normal", italic=False):
    it = ' font-style="italic"' if italic else ""
    SVG.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" text-anchor="{anchor}" fill="{color}" '
               f'font-weight="{weight}"{it}>{escape(s)}</text>')


def box(x, y, w, h, kind, lines, size=12, rx=8, dashed=False, align="middle"):
    fill, stroke = C[kind]
    da = DASH if dashed else ""
    SVG.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
               f'stroke-width="1.2"{da}/>')
    lh = size * 1.3
    y0 = y + h / 2 - (len(lines) - 1) * lh / 2 + size * 0.35
    for i, ln in enumerate(lines):
        s, st = (ln, "n") if isinstance(ln, str) else ln
        if i == 0 and isinstance(ln, str):
            st = "b"
        text(x + w / 2 if align == "middle" else x + 10, y0 + i * lh, s, size - (0.5 if st == "m" else 0),
             "middle" if align == "middle" else "start", "#777" if st == "m" else "#222", "bold" if st == "b" else "normal")


def group(x, y, w, h, label):
    SVG.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="none" stroke="#999" '
               f'stroke-dasharray="5 4"/>')
    text(x + 8, y + 16, label, 11, color="#666")


def panel(x, y, w, h, title):
    SVG.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{C["panel"][0]}" stroke="{C["panel"][1]}"/>')
    text(x + 14, y + 24, title, 12.5, weight="bold")


def arrow(*pts, dashed=False, color="#333"):
    d = "M" + " L".join(f"{x},{y}" for x, y in pts)
    da, mk = (DASH if dashed else ""), ("ahg" if color != "#333" else "ah")
    SVG.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.3"{da} marker-end="url(#{mk})"/>')


def line(*pts, color="#333", dashed=False):
    d = "M" + " L".join(f"{x},{y}" for x, y in pts)
    da = DASH if dashed else ""
    SVG.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.3"{da}/>')


def plus(cx, cy, r, lines):
    SVG.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{C["add"][0]}" stroke="{C["add"][1]}" stroke-width="1.2"/>')
    for i, s in enumerate(lines):
        text(cx, cy + 4 + (i - (len(lines) - 1) / 2) * 13, s, 11, "middle")


def facts(d: int) -> dict:
    import torch  # noqa: F401
    from session_models import SessionEncoder
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    m = SessionEncoder(4, d=d, context="attn", pool="attn")
    L = m.ctx.layers[0]
    f = dict(total=n(m), mod1=n(m.stem.mods[0]), mod2=n(m.stem.mods[1]), short=n(m.stem.short),
             down1=n(m.stem.down[0]) + n(m.stem.down[1]), down2=n(m.stem.down[3]) + n(m.stem.down[4]),
             layer=n(L), mha=n(L.self_attn), ffn=n(L.linear1) + n(L.linear2), ln=n(L.norm1) + n(L.norm2),
             score=n(m.score), head=n(m.head), heads=L.self_attn.num_heads)
    f["totals"] = {dd: n(SessionEncoder(4, d=dd)) for dd in (32, 64, 128)}
    f["layers_by_d"] = {dd: n(SessionEncoder(4, d=dd).ctx.layers[0]) for dd in (64, 128)}
    f["tcn"] = n(SessionEncoder(4, d=64, context="tcn"))
    f["meanpool"] = n(SessionEncoder(4, d=64, context="none", pool="mean"))
    sess = ROOT / "results/session_inputs/sessions.csv"
    if sess.exists():
        s = pd.read_csv(sess)
        f["tmin"], f["tmax"] = int(s["length"].min()), int(s["length"].max())
    else:
        f["tmin"], f["tmax"] = 12150, 47153
    import torch
    with torch.no_grad():
        f["lmin"] = m.stem(torch.zeros(1, 4, f["tmin"])).shape[-1]
        f["lmax"] = m.stem(torch.zeros(1, 4, f["tmax"])).shape[-1]
    met = pd.read_csv(ROOT / "exp5_session_embedding/results/phase1/metrics.csv")
    g = met[(met.unit == "session") & (met.scope == "pooled")].groupby("variant").auroc.mean()
    f["auc_d"], f["auc_win"] = g[f"session_attn_d{d}"], g["window_avg"]
    # receptive field in frames: 3 modules with kernel 39 (stride 1), then 2 convs kernel 8 stride 4
    rf = 1 + 3 * 38
    f["rf_stem"] = rf
    f["rf_tok"] = rf + 7 * 1 + 7 * 4
    return f


def draw(d: int, f: dict) -> str:
    SVG.clear()
    SVG.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    SVG.append('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
               'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker>'
               '<marker id="ahg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
               'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#82b366"/></marker></defs>')
    SVG.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    fps = 15.49
    c = lambda x: f"{x:,}"  # noqa: E731
    title = escape(f"Experiment 5 SessionEncoder (transformer, d = {d}): PV vs SST from one cell's whole recording day")
    sub = escape(f"  · {c(f['total'])} parameters · per-session LOMO AUROC {f['auc_d']:.3f} "
                 f"(window average {f['auc_win']:.3f})")
    SVG.append(f'<text x="20" y="32" font-family="{FONT}" font-size="16" fill="#222"><tspan font-weight="bold">'
               f'{title}</tspan><tspan font-size="14.5">{sub}</tspan></text>')

    # ---------- row 1: CNN stem + downsampling (frames) ----------
    y, h = 125, 90
    box(20, y, 155, h, "inp", ["Input: one recording day", "4 × T", ("spks · dff · neu", "m"), ("+ run-start marker", "m"),
                               (f"T = {c(f['tmin'])}–{c(f['tmax'])}", "m")], 11.5)
    group(195, 100, 625, 140, "CNN stem: 3 Inception modules + 1 residual shortcut, at the full frame rate")
    for i, (x, cin, p) in enumerate([(215, 4, f["mod1"]), (395, 128, f["mod2"]), (575, 128, f["mod2"])]):
        box(x, y, 155, h, "inc", [f"Inception module {i + 1}", f"{cin} → 128", (f"{c(p)} params", "m"),
                                  ("GroupNorm", "m")], 12)
    plus(775, 170, 25, ["+", "ReLU"])
    line((97, y), (97, 82), (775, 82), color="#82b366", dashed=True)
    arrow((775, 82), (775, 144), dashed=True, color="#82b366")
    text(436, 76, f"shortcut: 1×1 conv + GroupNorm (4 → 128), {c(f['short'])} params", 11, "middle", "#4f7f3a")
    for a, b in [(175, 215), (370, 395), (550, 575), (730, 749)]:
        arrow((a, 170), (b, 170))
    group(840, 100, 400, 140, "Learned ×16 downsampling: two strided convolutions")
    box(855, y, 180, h, "down", ["Conv1d, kernel 8, stride 4", f"128 → {d}", ("GroupNorm + ReLU", "m"),
                                 (f"{c(f['down1'])} params · T → T/4", "m")], 11.5)
    box(1045, y, 180, h, "down", ["Conv1d, kernel 8, stride 4", f"{d} → {d}", ("GroupNorm + ReLU", "m"),
                                  (f"{c(f['down2'])} params · T/4 → T/16", "m")], 11.5)
    arrow((800, 170), (855, 170))
    text(827, 160, "128 × T", 10.5, "middle", "#555")
    arrow((1035, 170), (1045, 170))
    box(1275, y, 205, h, "tok", ["CNN output: d × L", f"L = T/16 = {c(f['lmin'])}–{c(f['lmax'])}",
                                 ("one token per 16 frames (1.03 s)", "m"),
                                 (f"each token sees {f['rf_tok']} frames ({f['rf_tok'] / fps:.1f} s)", "m")], 11.5)
    arrow((1225, 170), (1275, 170))
    text(20, 262, "Every Inception module keeps the length ('same' padding): 128 channels × T frames. GroupNorm "
                  "normalizes each session on its own, so sessions of any length pass through the CNN one at a time, "
                  "without padding.", 11, color="#555")

    # ---------- hand-off ----------
    line((1377, 215), (1377, 300), (97, 300))
    arrow((97, 300), (97, 345))
    text(737, 292, "Hand-off from CNN to transformer: transpose (d, L) → (L, d) · pad the batch's 16 sessions to the "
                   "longest L and build a padding mask · add fixed sinusoidal positions", 11.5, "middle", "#333",
         italic=True)

    # ---------- row 2: transformer + pooling + head (tokens) ----------
    y2 = 345
    box(20, y2, 175, 88, "tok", ["Tokens + positions", "L × d", ("sinusoidal positions (fixed)", "m"),
                                 ("padding mask", "m")], 11.5)
    group(215, 315, 440, 135, f"Context over the whole day: transformer encoder, 2 layers")
    for i, x in enumerate((235, 445)):
        box(x, y2, 190, 88, "tr", [f"Transformer layer {i + 1}", f"self-attention ({f['heads']} heads)",
                                   "+ feed-forward", ("pre-norm, 2 residual adds", "m"), (f"{c(f['layer'])} params", "m")],
            11.5)
    box(690, y2, 185, 88, "pool", ["Attention pooling", "one weight per token,", "softmax over the day",
                                   (f"{c(f['score'])} params", "m")], 11.5)
    box(905, y2, 150, 88, "pool", ["Day embedding", f"d = {d}", ("saved; shown in the", "m"),
                                   ("embedding explorer", "m")], 11.5)
    box(1085, y2, 165, 88, "pool", ["Head", f"dropout 0.2, linear {d} → 1", (f"{c(f['head'])} params", "m")], 11.5)
    box(1280, y2, 140, 88, "out", ["Day logit", "> 0 → SST", ("one per day", "m")], 11.5)
    box(1450, y2, 230, 88, "out", ["Cell score", "mean of the cell's 3 day logits", ("(per-cell metric)", "m")], 11.5)
    for a, b in [(195, 235), (425, 445), (635, 690), (875, 905), (1055, 1085), (1250, 1280), (1420, 1450)]:
        arrow((a, y2 + 44), (b, y2 + 44))
    rf_s, rf_t = f["rf_stem"], f["rf_tok"]
    text(20, 478, f"Receptive field: one stem output frame sees {rf_s} frames ({rf_s / fps:.1f} s) · one token sees "
                  f"{rf_t} frames ({rf_t / fps:.1f} s) · after the transformer, every token can draw on the whole day "
                  f"({f['lmin'] ** 2 / 1e6:.1f}–{f['lmax'] ** 2 / 1e6:.1f} million token pairs per head and layer).",
         11.5, color="#333")

    # ---------- inset a: Inception module ----------
    panel(20, 500, 600, 500, "Inside one Inception module (all 3 identical apart from the input width Cin)")
    box(40, 735, 125, 62, "inp", ["Module input", "Cin × T", ("Cin = 4 or 128", "m")], 11.5)
    box(205, 617, 130, 50, "down", ["Bottleneck", "1×1 conv, Cin → 32"], 11.5)
    for yy, k in ((560, 39), (620, 19), (680, 9)):
        box(365, yy, 130, 44, "inc", [f"Conv1d, k = {k} ({k / fps:.1f} s)", "32 → 32"], 11)
    box(205, 840, 130, 44, "down", ["MaxPool", "k = 3, stride 1"], 11.5)
    box(365, 840, 130, 44, "inc", ["1×1 conv", "Cin → 32"], 11)
    box(520, 640, 85, 76, "tok", ["Concat", "4 × 32", "= 128"], 11.5)
    box(520, 770, 85, 70, "add", ["GroupNorm", "8 groups", "+ ReLU"], 11)
    line((165, 766), (185, 766), (185, 642))
    arrow((185, 642), (205, 642))
    line((185, 766), (185, 862))
    arrow((185, 862), (205, 862))
    line((335, 642), (350, 642), (350, 582))
    line((350, 642), (350, 702))
    for yy in (582, 642, 702):
        arrow((350, yy), (365, yy))
    arrow((335, 862), (365, 862))
    line((495, 582), (507, 582), (507, 862), (495, 862))
    for yy in (642, 702):
        line((495, yy), (507, yy))
    arrow((507, 678), (520, 678))
    arrow((562, 716), (562, 770))
    text(562, 860, "→ 128 × T", 11.5, "middle")
    text(40, 930, "All convolutions 'same' padding, no bias. Kernel lengths in seconds at 15.49 Hz: slow, medium and",
         11, color="#555")
    text(40, 946, "fast structure; the max-pool branch passes the strongest local value. Same module as exp3, but with",
         11, color="#555")
    text(40, 962, f"GroupNorm instead of BatchNorm. Module 1: {c(f['mod1'])} params; modules 2 and 3: "
                  f"{c(f['mod2'])} each.", 11, color="#555")

    # ---------- inset b: transformer layer ----------
    panel(640, 500, 540, 500, "Inside one transformer layer (pre-norm; layers 1 and 2 identical)")
    cx, bw = 800, 200
    bx = cx - bw / 2
    box(bx, 540, bw, 34, "tok", [f"Tokens in · L × {d}"], 11.5)
    box(bx, 590, bw, 28, "tr", ["LayerNorm"], 11.5)
    box(bx, 632, bw, 62, "tr", ["Multi-head self-attention", (f"{f['heads']} heads × {d // f['heads']} dims", "m"),
                                ("Q, K, V from every token", "m"), ("padded tokens masked", "m")], 10.5)
    box(bx, 708, bw, 26, "tok", [("Dropout 0.1", "n")], 11)
    plus(cx, 760, 14, ["+"])
    box(bx, 790, bw, 28, "tr", ["LayerNorm"], 11.5)
    box(bx, 832, bw, 56, "tr", ["Feed-forward, each token alone", (f"linear {d} → {2 * d} · ReLU · dropout", "m"),
                                (f"linear {2 * d} → {d}", "m")], 11)
    box(bx, 902, bw, 26, "tok", [("Dropout 0.1", "n")], 11)
    plus(cx, 950, 14, ["+"])
    for a, b in [(574, 590), (618, 632), (694, 708), (734, 746), (818, 832), (888, 902), (928, 936)]:
        arrow((cx, a), (cx, b))
    arrow((cx, 774), (cx, 790))
    line((bx, 557), (675, 557), (675, 760), color="#82b366")
    arrow((675, 760), (786, 760), color="#82b366")
    line((cx, 782), (675, 782), (675, 950), color="#82b366")
    arrow((675, 950), (786, 950), color="#82b366")
    text(818, 954, f"→ L × {d}", 11.5)
    tx = 925
    for i, s in enumerate(["Self-attention is the only place where", "different moments of the day interact:",
                           "every token is compared with every other", "token of the same day. Padded positions",
                           "of shorter sessions are masked out.", "",
                           "The feed-forward block works on each", "token separately.", "",
                           f"Parameters per layer (d = {d}):", f"attention {c(f['mha'])} · feed-forward {c(f['ffn'])}",
                           f"· 2 LayerNorms {c(f['ln'])} = {c(f['layer'])}",
                           f"(d = 64: {c(f['layers_by_d'][64])}; d = 128: {c(f['layers_by_d'][128])})", "",
                           "Green: residual connections.", "No final LayerNorm after layer 2."]):
        text(tx, 560 + i * 17, s, 11, color="#333")

    # ---------- inset c: attention pooling + head ----------
    panel(1200, 500, 480, 235, "Attention pooling and head")
    box(1215, 540, 80, 54, "tok", ["H", f"L × {d}"], 11.5)
    box(1315, 540, 175, 54, "pool", ["Token score", (f"linear {d} → {d // 2} · tanh", "m"), (f"linear {d // 2} → 1", "m")],
        11)
    box(1510, 540, 155, 54, "pool", ["Mask padding (−∞),", "softmax over L", ("→ weights w (L)", "m")], 11)
    box(1215, 630, 175, 54, "pool", ["Weighted sum", "e = Σ w_l · h_l", (f"→ day embedding ({d})", "m")], 11)
    box(1410, 630, 120, 54, "pool", ["Dropout 0.2", f"linear {d} → 1"], 11)
    box(1550, 630, 115, 54, "out", ["Day logit"], 11.5)
    arrow((1295, 567), (1315, 567))
    arrow((1490, 567), (1510, 567))
    line((1587, 594), (1587, 612), (1350, 612))
    arrow((1350, 612), (1350, 630))
    arrow((1255, 594), (1255, 630))
    arrow((1390, 657), (1410, 657))
    arrow((1530, 657), (1550, 657))
    text(1215, 712, f"Score network {c(f['score'])} params, head {c(f['head'])}. Mean-pooling variant: w = 1/L for "
                    "every token.", 11, color="#555")

    # ---------- inset d: variants ----------
    panel(1200, 750, 480, 250, "Variants and training")
    t = f["totals"]
    for i, s in enumerate([f"Transformer, d 32 / 64 / 128: {c(t[32])} / {c(t[64])} / {c(t[128])} params",
                           "Dilated convolutions instead of the transformer (d 64): 10 residual",
                           "blocks, kernel 3, dilations 1–512, GroupNorm, ReLU, dropout 0.1;",
                           f"reach 2,047 tokens ≈ 34 min; {c(f['tcn'])} params",
                           f"No context layer, mean pooling (d 64): {c(f['meanpool'])} params",
                           "No-neu ablation: input 3 × T (spks, dff, marker)", "",
                           "Training: 600 steps of 16 sessions, balanced by type and mouse;",
                           "AdamW, one-cycle lr 1e-3; leave one mouse out, seeds 0–2.",
                           "Code: exp5_session_embedding/session_models.py",
                           "Diagram: plots/exp5_architecture_diagram.py"]):
        text(1215, 795 + i * 17, s, 11, color="#333")
    SVG.append("</svg>")
    return "\n".join(SVG)


def to_png(svg_path: Path, png_path: Path) -> bool:
    exe = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
    if exe is None:
        return False
    with tempfile.TemporaryDirectory(dir=Path.home()) as tmp:          # snap chromium can't read /tmp
        page = Path(tmp) / "diagram.html"
        page.write_text(f'<html><body style="margin:0">{svg_path.read_text()}</body></html>')
        shot = Path(tmp) / "diagram.png"
        subprocess.run([exe, "--headless", "--disable-gpu", "--no-sandbox", f"--window-size={W},{H}",
                        "--hide-scrollbars", f"--screenshot={shot}", page.as_uri()], capture_output=True, timeout=120)
        if shot.exists():
            shutil.copy(shot, png_path)
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, default=32, choices=(32, 64, 128))
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    f = facts(args.d)
    svg = OUT / "session_encoder_architecture.svg"
    svg.write_text(draw(args.d, f))
    print(svg.relative_to(ROOT), {k: v for k, v in f.items() if k not in ("totals", "layers_by_d")})
    if args.png:
        png = OUT / "session_encoder_architecture.png"
        print(png.relative_to(ROOT) if to_png(svg, png) else "PNG export skipped: no Chromium found")


if __name__ == "__main__":
    main()
