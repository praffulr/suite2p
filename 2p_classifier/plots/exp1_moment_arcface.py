"""Experiment 1 (Sep-Oct 2026, archived in OLD_DONTUSE/): MOMENT foundation-model embeddings + clustering, and a 1D
ResNet trained with an ArcFace (angular-margin) loss. Architecture diagram, result figures and one table.

Archived code (not rerun here):
  OLD_DONTUSE/encoder/create_moment_embeddings.py   MOMENT-1-large embeddings of each baseline run's spks
  OLD_DONTUSE/encoder/learn_embeddings.py           1D ResNet + ArcFace head (PV vs SST)
  OLD_DONTUSE/visualization/find_clusters.py, visualization.py, visualize_hypersphere.py   the original figures
Original figures: OLD_DONTUSE/moment_encoder_results/*.png (5-10 MB each); clustering outputs in
/home/pravuri/Desktop/Data_2P_F_data/clustering_results/ (outside the repo).

This script:
  1. draws the architecture of both pipelines   -> plots/figures/exp1_moment_arcface_architecture.svg (+ .png)
  2. copies the three key original figures at web size -> plots/figures/exp1_*.jpg
  3. tabulates the run-level k-means clusters by mouse  -> plots/data/exp1_moment_kmeans_by_mouse.csv
     (from the saved clustering output, when that folder is present)
Parameter count of the 1D ResNet is read from the archived model class.

Usage (gpu_env, from 2p_classifier/):
    python plots/exp1_moment_arcface.py [--png]
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "plots"))
from diagram_svg import Diagram  # noqa: E402

OLD = ROOT / "OLD_DONTUSE"
FIG, DATA = ROOT / "plots" / "figures", ROOT / "plots" / "data"
CLUST = Path("/home/pravuri/Desktop/Data_2P_F_data/clustering_results")
FIGS = {"exp1_moment_runs_k2.jpg": "cluster_k2_true_labels_overlay.png",
        "exp1_moment_units_k2.jpg": "cluster_k2_true_labels_overlay_unit_embedding.png",
        "exp1_arcface_hypersphere.jpg": "hypersphere_training_vs_heldout_comparison.png"}


def resnet_params() -> int:
    sys.path.insert(0, str(OLD / "encoder"))
    import learn_embeddings as L
    return sum(p.numel() for p in L.ResNet1D().parameters())


def diagram(n_params: int, png: bool) -> None:
    d = Diagram(1700, 640)
    d.title("Experiment 1 (Sep–Oct 2026): MOMENT embeddings and ArcFace metric learning on spks",
            "  · archived in OLD_DONTUSE/ · no leave-one-mouse-out score")
    # A: MOMENT
    d.group(15, 58, 1670, 200, "A · MOMENT foundation model, frozen (no training) → unsupervised clustering")
    xs = [(25, 175), (220, 185), (425, 250), (695, 185), (900, 200), (1120, 205), (1345, 330)]
    y, h = 95, 120
    d.box(xs[0][0], y, xs[0][1], h, "inp", ["One baseline run", "of one ROI", ("spks only", "m"), ("286–2,357 frames", "m")])
    d.box(xs[1][0], y, xs[1][1], h, "down", ["Linear interpolation", "to 512 steps", ("time axis rescaled", "m"), ("per run", "m")])
    d.box(xs[2][0], y, xs[2][1], h, "frozen", ["MOMENT-1-large (frozen)", "T5-large transformer encoder",
                                   ("512 steps → 64 patches of 8", "m"), ("d = 1,024; pretrained on", "m"),
                                   ("public time-series collections", "m")], 11.5)
    d.box(xs[3][0], y, xs[3][1], h, "pool", ["Mean over patches", "→ run embedding", ("1,024-d", "m")])
    d.box(xs[4][0], y, xs[4][1], h, "pool", ["Unit embedding", "(optional)", ("mean over the unit's", "m"), ("runs", "m")])
    d.box(xs[5][0], y, xs[5][1], h, "tok", ["UMAP (cosine) +", "k-means, k = 2", ("also GMM, HDBSCAN,", "m"),
                                ("agglomerative", "m")], 11.5)
    d.box(xs[6][0], y, xs[6][1], h, "out", ["Compare clusters with labels", "PV / SST share per cluster",
                                ("Fisher's exact test", "m")])
    d.chain([(x, w) for x, w in xs], y + h / 2)
    # B: ArcFace
    d.group(15, 285, 1670, 225, "B · 1D ResNet trained with an ArcFace loss (supervised metric learning, PV vs SST)")
    y, h = 325, 120
    bx = [(25, 150), (190, 135), (340, 135), (490, 140), (645, 150), (810, 150), (975, 150), (1140, 165),
          (1320, 190), (1525, 150)]
    d.box(bx[0][0], y, bx[0][1], h, "inp", ["Window of spks", "1 × 512 frames", ("33 s, 1 channel", "m"),
                                ("random crop (train)", "m"), ("centre crop (eval)", "m")], 11.5)
    d.box(bx[1][0], y, bx[1][1], h, "inc", ["Stem", "conv k = 7", "1 → 64", ("BN + GELU", "m")], 11.5)
    d.box(bx[2][0], y, bx[2][1], h, "inc", ["Stage 1", "2 residual blocks", "64 ch, k = 5", ("stride 1", "m")], 11.5)
    d.box(bx[3][0], y, bx[3][1], h, "inc", ["Stage 2", "2 residual blocks", "128 ch", ("stride 2", "m")], 11.5)
    d.box(bx[4][0], y, bx[4][1], h, "inc", ["Stage 3", "2 residual blocks", "256 ch", ("stride 2, dilation 2", "m")], 11.5)
    d.box(bx[5][0], y, bx[5][1], h, "inc", ["Stage 4", "2 residual blocks", "512 ch", ("stride 2, dilation 2", "m")], 11.5)
    d.box(bx[6][0], y, bx[6][1], h, "pool", ["Global average", "+ max pooling", ("concatenated", "m"), ("→ 1,024", "m")], 11.5)
    d.box(bx[7][0], y, bx[7][1], h, "pool", ["Embedding", "dropout, linear", "1,024 → 128, BN", ("128-d", "m")], 11.5)
    d.box(bx[8][0], y, bx[8][1], h, "pool", ["ArcFace head", "L2-normalize, cosine to", "2 class prototypes",
                                 ("scale s = 30, margin m = 0.35 rad", "m"), ("(≈ 20°) on the true class", "m")], 11.5)
    d.box(bx[9][0], y, bx[9][1], h, "out", ["Cross-entropy", "PV vs SST", ("early stopping on", "m"), ("validation loss", "m")], 11.5)
    d.chain(bx, y + h / 2)
    d.text(25, 478, f"Encoder {n_params:,} parameters. Trained on 4 mice (5882, 5950, 5952, 5954); 6878 excluded from "
                    "training and used as the held-out test mouse. Unit embedding = mean over the unit's windows, "
                    "plotted against the 2 prototypes.", 11, color="#555")
    # bottom panel
    d.panel(15, 530, 1670, 100, "How the later experiments differ")
    d.lines(30, 575, ["Inputs: spks only here; from exp2 on, 4 aligned channels (spks, dff, pop, neu), with the "
                      "population channel turning out to be the strongest signal.",
                      "Time scale: MOMENT stretched every run to 512 steps; later models keep the 15.5 Hz frame rate. "
                      "Evaluation: from iteration 1 on, every model is scored by leave-one-mouse-out."], 11.5)
    d.save(FIG / "exp1_moment_arcface_architecture.svg", png)


def figures() -> None:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    for out, src in FIGS.items():
        im = Image.open(OLD / "moment_encoder_results" / src).convert("RGB")
        im.thumbnail((1800, 1800))
        im.save(FIG / out, quality=85)


def kmeans_by_mouse() -> None:
    f = CLUST / "combined_baseline_spike_dataset_embeddings_kmeans_clustered.pkl"
    if not f.exists():
        print("clustering output not found; table skipped")
        return
    df = pd.DataFrame(pickle.load(open(f, "rb"))).drop(columns="embedding")
    t = pd.crosstab(df.mouse_id, df.cluster_id)
    t["n_runs"], t["n_units"] = t.sum(axis=1), df.groupby("mouse_id").unit_id.nunique()
    t.to_csv(DATA / "exp1_moment_kmeans_by_mouse.csv")
    print(t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    diagram(resnet_params(), args.png)
    figures()
    kmeans_by_mouse()


if __name__ == "__main__":
    main()
