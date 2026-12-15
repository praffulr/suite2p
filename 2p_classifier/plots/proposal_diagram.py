"""Diagram of the proposed (not yet run) self-supervised session-embedding experiment.

Pretraining: two recording days of the same unit are a positive pair; other units of the same mouse and day are the
negatives (InfoNCE). Input: 2 channels, spks + pop (or spks + neu). Encoder: the exp5 SessionEncoder (Inception stem
-> x16 downsampling -> context -> attention pooling), with a recurrent (BiGRU / LSTM) context as one option.
Downstream, on frozen embeddings: PV / SST linear probe (leave one mouse out), clustering with an open number of
clusters, cross-day re-identification, SOM-Cre transfer.

Output: plots/figures/proposal_session_contrastive.svg (+ .png with --png)

Usage (from 2p_classifier/):
    python plots/proposal_diagram.py [--png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "plots"))
from diagram_svg import Diagram  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args()
    d = Diagram(1700, 900)
    d.title("Proposed: self-supervised session embeddings from the same unit across days",
            "  · plan, not run · encoder = exp5 SessionEncoder with 2 input channels")

    # ---------- pretraining ----------
    d.group(15, 58, 1670, 330, "Pretraining (no labels; all curated cells of the 5 training mice, 3 baseline days each)")
    for i, (yy, day) in enumerate(((95, "a"), (235, "b"))):
        d.box(25, yy, 190, 110, "inp", [f"Unit u, day {day}", "2 × T", ("spks + pop", "m"), ("(or spks + neu)", "m"),
                                        ("whole day, 12k–47k frames", "m")], 11.5)
    # shared encoder
    d.group(245, 82, 830, 278, "Shared encoder (same weights for every session): exp5 SessionEncoder, d = 32")
    d.box(265, 120, 170, 90, "inc", ["Inception stem", "3 modules + shortcut", ("2 → 128 channels", "m"),
                                     ("full frame rate", "m")], 11.5)
    d.box(455, 120, 170, 90, "down", ["×16 downsampling", "2 strided convs", ("→ L × d tokens", "m"),
                                      ("1 token / 1.03 s", "m")], 11.5)
    d.box(645, 108, 210, 114, "tr", ["Context (one of)", "none (mean pooling)", "transformer, 2 layers",
                                     "BiGRU / LSTM, 1–2 layers", ("see the recurrent inset", "m")], 11.5)
    d.box(875, 120, 180, 90, "pool", ["Attention pooling", "→ session embedding", ("z (d = 32)", "m")], 11.5)
    d.chain([(265, 170), (455, 170), (645, 210), (875, 180)], 165)
    d.text(660, 262, "The same encoder embeds day a and day b of unit u, and the other units in the batch.", 11,
           color="#555")
    d.text(660, 280, "Per-session GroupNorm: no statistic is shared across sessions.", 11, color="#555")
    d.arrow((215, 150), (265, 150))
    d.line((215, 290), (240, 290), (240, 190))
    d.arrow((240, 190), (265, 190))
    # projection + loss
    d.box(1105, 120, 170, 90, "pool", ["Projection head", "MLP d → d → 64", ("used only for the loss", "m")], 11.5)
    d.arrow((1055, 165), (1105, 165))
    d.box(1305, 95, 365, 160, "out", ["InfoNCE (contrastive) loss", "positive: the same unit on another day",
                                      "negatives: other units of the same mouse", "and the same day (hard negatives)",
                                      ("cosine similarity, temperature τ", "m"),
                                      ("batch: e.g. 16 units × 2 days of one mouse", "m")], 11.5)
    d.arrow((1275, 165), (1305, 165))
    d.panel(1105, 270, 565, 108, "Why negatives from the same mouse and day")
    d.lines(1120, 312, ["pop is identical for every unit of a field of view on a day, so it cannot identify a unit:",
                        "the encoder has to use how the unit's spks relate to pop (the coupling signal).",
                        "Same-mouse negatives remove the mouse shortcut that broke the exp2 Siamese network."], 11)

    # ---------- downstream ----------
    d.group(15, 410, 1670, 175, "Downstream, encoder frozen (pretrained without labels)")
    d.box(25, 450, 210, 110, "pool", ["Session embeddings", "every curated cell × 3 days", ("(≈ 612 cells: 179", "m"),
                                      ("labeled + 433 unlabeled)", "m")], 11.5)
    outs = [(275, "out", ["PV vs SST linear probe", "logistic regression on z", ("leave one mouse out", "m"),
                          ("vs exp5 supervised 0.897", "m")]),
            (620, "out", ["Clustering, open number", "GMM / HDBSCAN", ("categories not known", "m"),
                          ("in advance", "m")]),
            (965, "out", ["Cross-day re-identification", "nearest neighbour across days", ("exp5 supervised: 4–16%", "m")]),
            (1310, "out", ["SOM-Cre transfer", "share of the 121 SST cells", ("called SST by the probe", "m")])]
    for x, k, ln in outs:
        d.box(x, 450, 320, 110, k, ln, 11.5)
    d.line((235, 505), (255, 505))
    d.line((255, 470), (255, 540))
    for x, _, _ in outs[:1]:
        d.arrow((255, 505), (x, 505))
    d.line((255, 430), (255, 470))
    d.line((255, 430), (1470, 430))
    for x, _, _ in outs[1:]:
        d.arrow((x + 160, 430), (x + 160, 450))

    # ---------- inset: recurrent context ----------
    d.panel(15, 605, 830, 285, "Recurrent context option: bidirectional GRU / LSTM over the tokens")
    xs = [60 + i * 150 for i in range(5)]
    labels = ["h₁", "h₂", "h₃", "…", "h_L"]
    for x, lab in zip(xs, labels):
        d.box(x, 645, 90, 34, "tok", [lab], 12)
        d.box(x, 705, 90, 34, "tr", [("→ GRU", "n")], 11.5)
        d.box(x, 755, 90, 34, "tr", [("← GRU", "n")], 11.5)
        d.box(x, 815, 90, 34, "pool", [("concat", "n")], 11.5)
        d.arrow((x + 45, 679), (x + 45, 705))
        d.line((x + 45, 739), (x + 45, 755))
        d.arrow((x + 45, 789), (x + 45, 815))
    for a, b in zip(xs, xs[1:]):
        d.arrow((a + 90, 722), (b, 722))
        d.arrow((b, 772), (a + 90, 772))
    d.text(30, 875, "Forward and backward hidden states (d/2 each) are concatenated per token, then attention-pooled "
                    "as before. Runs over L = 759–2,947 tokens, not 47k frames.", 11, color="#555")

    # ---------- inset: why tokens, not frames ----------
    d.panel(860, 605, 825, 285, "Notes")
    d.lines(875, 650, [
        "• Recurrent nets step through time one position at a time: on 47k raw frames this is slow and gradients",
        "  vanish; on ~1 token per second (the downsampled stem output) it is practical, as in CNN + LSTM",
        "  hybrids for time-series classification (LSTM-FCN, DeepConvLSTM).",
        "• Expected effect on PV / SST: small. In exp5 the transformer, dilated convolutions and plain mean pooling",
        "  all reached ≈ 0.89 per session; the recurrent option is a fourth context layer, mainly of interest for",
        "  the unsupervised embedding.",
        "• spks + neu instead of spks + pop: neu is the cell's own neighbourhood, so across days it may identify",
        "  the unit by its location (a shortcut for this objective); neu and pop correlate r ≈ 0.67 at 1 s.",
        "• Evaluate before trusting: probe AUROC, cluster agreement with PV / SST, and how much of the embedding",
        "  still encodes the mouse (decode the mouse from z; exp3 supervised: 0.76 balanced accuracy).",
    ], 11.5, step=19)
    d.save(ROOT / "plots" / "figures" / "proposal_session_contrastive.svg", args.png)


if __name__ == "__main__":
    main()
