"""Visualize learned ArcFace hypersphere geometry separating Training Mice (4 mice) and Held-Out Mouse (6878).

Generates a publication-grade side-by-side comparison:
1. 4 Training Mice (5882, 5950, 5952, 5954): In-distribution interneuron clustering.
2. Held-Out Mouse (6878): Out-of-distribution generalization evaluated in the exact
   same hypersphere coordinate frame and class prototype vectors (W_PV, W_SST).
"""

from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
import torch

DEFAULT_BASE_DIR = Path("/home/pravuri/Desktop/Data_2P_F_data")
DEFAULT_EMBEDDINGS_FILE = DEFAULT_BASE_DIR / "combined_baseline_spike_dataset_embeddings.pkl"
DEFAULT_CHECKPOINT_FILE = (
    Path(__file__).resolve().parent.parent / "moment_encoder_results" / "checkpoints" / "resnet1d_arcface_best.pt"
)
DEFAULT_OUTPUT_IMAGE = (
    Path(__file__).resolve().parent.parent / "moment_encoder_results" / "hypersphere_training_vs_heldout_comparison.png"
)


def load_labels_for_units(base_dir: Path) -> Dict[Tuple[str, int], str]:
    """Scan mouse directories and map (mouse_id, unit_id) -> 'PV' | 'SST' | 'Other'."""
    label_map: Dict[Tuple[str, int], str] = {}
    for folder in sorted(base_dir.iterdir()):
        if not folder.is_dir() or folder.name.startswith(".") or folder.name in ("clustering_results", "moment_embeddingsa"):
            continue
        mouse_id = folder.name.split("_")[0]
        pv_cands = [folder / "backup/iscell_PV/iscell.npy", folder / "backup/iscell_pv/iscell.npy"]
        sst_cands = [folder / "backup/iscell_SST/iscell.npy", folder / "backup/iscell_sst/iscell.npy"]

        pv_idx = set()
        for p in pv_cands:
            if p.is_file():
                arr = np.load(p, allow_pickle=True)
                pv_idx = set(np.where((arr[:, 0] == 1) | (arr[:, 0] > 0.5))[0])
                break

        sst_idx = set()
        for p in sst_cands:
            if p.is_file():
                arr = np.load(p, allow_pickle=True)
                sst_idx = set(np.where((arr[:, 0] == 1) | (arr[:, 0] > 0.5))[0])
                break

        total_units = 0
        for cand in [folder / "iscell.npy", folder / "spks.npy"]:
            if cand.is_file():
                arr = np.load(cand, mmap_mode="r" if cand.name == "spks.npy" else None)
                total_units = arr.shape[0]
                break

        for u in range(total_units):
            is_pv = u in pv_idx
            is_sst = u in sst_idx
            if is_pv and not is_sst:
                label_map[(mouse_id, u)] = "PV"
            elif is_sst and not is_pv:
                label_map[(mouse_id, u)] = "SST"
            else:
                label_map[(mouse_id, u)] = "Other"

    return label_map


def plot_side_by_side_hypersphere(
    embeddings_path: Path = DEFAULT_EMBEDDINGS_FILE,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_FILE,
    base_dir: Path = DEFAULT_BASE_DIR,
    output_path: Path = DEFAULT_OUTPUT_IMAGE,
    heldout_mouse: str = "6878",
):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load Embeddings
    print(f"[Loader] Loading embeddings from: {embeddings_path}")
    with open(embeddings_path, "rb") as f:
        records = pickle.load(f)

    # 2. Map Labels
    label_map = load_labels_for_units(base_dir)

    df_rows = []
    embs = []
    for i, r in enumerate(records):
        m_id = str(r["mouse_id"])
        u_id = int(r["unit_id"])
        df_rows.append({
            "record_idx": i,
            "mouse_id": m_id,
            "unit_id": u_id,
            "cell_type": label_map.get((m_id, u_id), "Other"),
        })
        embs.append(r["embedding"])

    meta_df = pd.DataFrame(df_rows)
    raw_embs = np.array(embs, dtype=np.float32)

    # 3. Aggregate per physical neuron
    print("[Aggregation] Aggregating session embeddings per physical neuron...")
    unit_groups = meta_df.groupby(["mouse_id", "unit_id"])
    agg_embs = []
    agg_types = []
    agg_mice = []
    for (m, u), grp in unit_groups:
        idx = grp["record_idx"].to_numpy()
        mean_emb = raw_embs[idx].mean(axis=0)
        mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-9)
        agg_embs.append(mean_emb)
        agg_types.append(grp["cell_type"].iloc[0])
        agg_mice.append(m)

    embs_norm = np.array(agg_embs, dtype=np.float32)
    cell_types = np.array(agg_types)
    mouse_ids = np.array(agg_mice)

    # Filter to only PV and SST interneurons
    labeled_mask = np.isin(cell_types, ["PV", "SST"])
    embs_norm = embs_norm[labeled_mask]
    cell_types = cell_types[labeled_mask]
    mouse_ids = mouse_ids[labeled_mask]

    # Split into Training Mice vs Held-Out Mouse
    mask_train = mouse_ids != heldout_mouse
    mask_heldout = mouse_ids == heldout_mouse

    n_pv_train = ((cell_types == "PV") & mask_train).sum()
    n_sst_train = ((cell_types == "SST") & mask_train).sum()
    n_pv_heldout = ((cell_types == "PV") & mask_heldout).sum()
    n_sst_heldout = ((cell_types == "SST") & mask_heldout).sum()

    print(f"[Dataset Split] 4 Training Mice: {mask_train.sum()} units ({n_pv_train} PV, {n_sst_train} SST)")
    print(f"[Dataset Split] Held-Out Mouse {heldout_mouse}: {mask_heldout.sum()} units ({n_pv_heldout} PV, {n_sst_heldout} SST)")

    # 4. Load learned ArcFace weights (class prototypes W_PV and W_SST)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    print(f"[Loader] Loading ArcFace prototypes from checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    weights = ckpt["arc_head_state_dict"]["weight"].numpy()
    w_pv = weights[0] / (np.linalg.norm(weights[0]) + 1e-9)
    w_sst = weights[1] / (np.linalg.norm(weights[1]) + 1e-9)

    center_cos = float(np.dot(w_pv, w_sst))
    center_angle_deg = math.degrees(math.acos(max(min(center_cos, 1.0), -1.0)))
    margin_rad = 0.35
    margin_deg = math.degrees(margin_rad)
    print(f"[Geometry] Angular separation between W_PV and W_SST: {center_angle_deg:.2f}° (Margin: {margin_deg:.1f}°)")

    # 5. Build Unified 3D and 2D Orthonormal Basis
    # Axis 1: W_PV
    u1 = w_pv
    # Axis 2: Orthogonal component of W_SST
    u2_raw = w_sst - np.dot(w_sst, u1) * u1
    u2 = u2_raw / (np.linalg.norm(u2_raw) + 1e-9)
    # Axis 3: Principal residual variance on the training mice
    train_embs = embs_norm[mask_train]
    rem_train = train_embs - np.outer(np.dot(train_embs, u1), u1) - np.outer(np.dot(train_embs, u2), u2)
    pca_3rd = PCA(n_components=1).fit(rem_train)
    u3 = pca_3rd.components_[0]
    u3 = u3 / (np.linalg.norm(u3) + 1e-9)

    basis_3d = np.vstack([u1, u2, u3])  # (3, 128)
    basis_2d = np.vstack([u1, u2])      # (2, 128)

    # 3D projections on sphere surface
    embs_3d = np.dot(embs_norm, basis_3d.T)
    embs_3d = normalize(embs_3d, norm="l2")

    w_pv_3d = np.dot(w_pv, basis_3d.T)
    w_pv_3d = w_pv_3d / np.linalg.norm(w_pv_3d)
    w_sst_3d = np.dot(w_sst, basis_3d.T)
    w_sst_3d = w_sst_3d / np.linalg.norm(w_sst_3d)

    # 2D projections on prototype plane
    proj_2d = np.dot(embs_norm, basis_2d.T)
    angles_2d = np.arctan2(proj_2d[:, 1], proj_2d[:, 0])
    circle_x = np.cos(angles_2d)
    circle_y = np.sin(angles_2d)

    w_pv_2d = np.dot(w_pv, basis_2d.T)
    w_sst_2d = np.dot(w_sst, basis_2d.T)

    # Geodesic angles relative to W_PV prototype
    cos_to_pv = np.dot(embs_norm, w_pv)
    angles_to_pv_deg = np.degrees(np.arccos(np.clip(cos_to_pv, -1.0, 1.0)))

    # Compute Statistics for Train and Held-Out
    pv_train_deg = angles_to_pv_deg[mask_train & (cell_types == "PV")]
    sst_train_deg = angles_to_pv_deg[mask_train & (cell_types == "SST")]
    pv_heldout_deg = angles_to_pv_deg[mask_heldout & (cell_types == "PV")]
    sst_heldout_deg = angles_to_pv_deg[mask_heldout & (cell_types == "SST")]

    # ==========================================================================
    # Set up 6-Panel Comparative Figure: 3 rows x 2 columns
    # ==========================================================================
    fig = plt.figure(figsize=(24, 18), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    color_pv = "#E63946"     # Crimson Red
    color_sst = "#1D3557"    # Deep Navy Blue

    phi, theta = np.mgrid[0.0 : np.pi : 30j, 0.0 : 2.0 * np.pi : 30j]
    x_s = np.sin(phi) * np.cos(theta)
    y_s = np.sin(phi) * np.sin(theta)
    z_s = np.cos(phi)

    # --------------------------------------------------------------------------
    # ROW 1: 3D Unit Spheres (Training vs Held-Out)
    # --------------------------------------------------------------------------
    # 1A: Training Mice 3D Sphere
    ax1a = fig.add_subplot(3, 2, 1, projection="3d")
    ax1a.set_facecolor("#FAFAFA")
    ax1a.plot_wireframe(x_s, y_s, z_s, color="#CCCCCC", alpha=0.18, linewidth=0.6)

    m_pv_tr = mask_train & (cell_types == "PV")
    m_sst_tr = mask_train & (cell_types == "SST")
    ax1a.scatter(
        embs_3d[m_sst_tr, 0], embs_3d[m_sst_tr, 1], embs_3d[m_sst_tr, 2],
        color=color_sst, alpha=0.92, s=70, marker="s", edgecolors="white", linewidths=0.8,
        label=f"SST (N={m_sst_tr.sum()})"
    )
    ax1a.scatter(
        embs_3d[m_pv_tr, 0], embs_3d[m_pv_tr, 1], embs_3d[m_pv_tr, 2],
        color=color_pv, alpha=0.92, s=70, marker="o", edgecolors="white", linewidths=0.8,
        label=f"PV (N={m_pv_tr.sum()})"
    )
    ax1a.quiver(0, 0, 0, w_pv_3d[0], w_pv_3d[1], w_pv_3d[2], color=color_pv, linewidth=3.2, arrow_length_ratio=0.12)
    ax1a.quiver(0, 0, 0, w_sst_3d[0], w_sst_3d[1], w_sst_3d[2], color=color_sst, linewidth=3.2, arrow_length_ratio=0.12)
    ax1a.text(w_pv_3d[0]*1.15, w_pv_3d[1]*1.15, w_pv_3d[2]*1.15, r"$W_{PV}$", color=color_pv, fontsize=12, fontweight="bold")
    ax1a.text(w_sst_3d[0]*1.15, w_sst_3d[1]*1.15, w_sst_3d[2]*1.15, r"$W_{SST}$", color=color_sst, fontsize=12, fontweight="bold")
    ax1a.set_title(f"A1: 4 Training Mice (5882, 5950, 5952, 5954) on S²\n(N = {mask_train.sum()} units)", fontsize=13, fontweight="bold", pad=12)
    ax1a.set_xlim([-1.1, 1.1]); ax1a.set_ylim([-1.1, 1.1]); ax1a.set_zlim([-1.1, 1.1])
    ax1a.legend(loc="upper right", frameon=True, fontsize=10)
    ax1a.view_init(elev=20, azim=45)

    # 1B: Held-Out Mouse 6878 3D Sphere
    ax1b = fig.add_subplot(3, 2, 2, projection="3d")
    ax1b.set_facecolor("#FAFAFA")
    ax1b.plot_wireframe(x_s, y_s, z_s, color="#CCCCCC", alpha=0.18, linewidth=0.6)

    m_pv_ho = mask_heldout & (cell_types == "PV")
    m_sst_ho = mask_heldout & (cell_types == "SST")
    ax1b.scatter(
        embs_3d[m_sst_ho, 0], embs_3d[m_sst_ho, 1], embs_3d[m_sst_ho, 2],
        color=color_sst, alpha=0.92, s=70, marker="s", edgecolors="white", linewidths=0.8,
        label=f"SST (N={m_sst_ho.sum()})"
    )
    ax1b.scatter(
        embs_3d[m_pv_ho, 0], embs_3d[m_pv_ho, 1], embs_3d[m_pv_ho, 2],
        color=color_pv, alpha=0.92, s=70, marker="o", edgecolors="white", linewidths=0.8,
        label=f"PV (N={m_pv_ho.sum()})"
    )
    ax1b.quiver(0, 0, 0, w_pv_3d[0], w_pv_3d[1], w_pv_3d[2], color=color_pv, linewidth=3.2, arrow_length_ratio=0.12)
    ax1b.quiver(0, 0, 0, w_sst_3d[0], w_sst_3d[1], w_sst_3d[2], color=color_sst, linewidth=3.2, arrow_length_ratio=0.12)
    ax1b.text(w_pv_3d[0]*1.15, w_pv_3d[1]*1.15, w_pv_3d[2]*1.15, r"$W_{PV}$", color=color_pv, fontsize=12, fontweight="bold")
    ax1b.text(w_sst_3d[0]*1.15, w_sst_3d[1]*1.15, w_sst_3d[2]*1.15, r"$W_{SST}$", color=color_sst, fontsize=12, fontweight="bold")
    ax1b.set_title(f"A2: Held-Out Test Mouse ({heldout_mouse}) on S²\n(N = {mask_heldout.sum()} units - Generalization Test)", fontsize=13, fontweight="bold", pad=12)
    ax1b.set_xlim([-1.1, 1.1]); ax1b.set_ylim([-1.1, 1.1]); ax1b.set_zlim([-1.1, 1.1])
    ax1b.legend(loc="upper right", frameon=True, fontsize=10)
    ax1b.view_init(elev=20, azim=45)

    # --------------------------------------------------------------------------
    # ROW 2: 2D Angular Prototype Plane Cross-Section (Slide 72)
    # --------------------------------------------------------------------------
    theta_pv = math.atan2(w_pv_2d[1], w_pv_2d[0])
    wedge_thetas = np.linspace(theta_pv - margin_rad, theta_pv + margin_rad, 40)

    # 2A: Training Mice 2D Plane
    ax2a = fig.add_subplot(3, 2, 3)
    ax2a.set_facecolor("#FAFAFA")
    circ_a = plt.Circle((0, 0), 1.0, color="#CCCCCC", fill=False, linewidth=1.8, linestyle="--")
    ax2a.add_patch(circ_a)

    ax2a.scatter(circle_x[m_sst_tr], circle_y[m_sst_tr], color=color_sst, alpha=0.9, s=80, marker="s", edgecolors="white", label=f"SST (N={m_sst_tr.sum()})")
    ax2a.scatter(circle_x[m_pv_tr], circle_y[m_pv_tr], color=color_pv, alpha=0.9, s=80, marker="o", edgecolors="white", label=f"PV (N={m_pv_tr.sum()})")

    ax2a.annotate("", xy=(w_pv_2d[0], w_pv_2d[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color_pv, lw=2.8, mutation_scale=20))
    ax2a.annotate("", xy=(w_sst_2d[0], w_sst_2d[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color_sst, lw=2.8, mutation_scale=20))
    ax2a.text(w_pv_2d[0]*1.15, w_pv_2d[1]*1.15, r"$\mathbf{W}_{PV}$", color=color_pv, fontsize=14, fontweight="bold", ha="center")
    ax2a.text(w_sst_2d[0]*1.15, w_sst_2d[1]*1.15, r"$\mathbf{W}_{SST}$", color=color_sst, fontsize=14, fontweight="bold", ha="center")
    ax2a.plot(np.cos(wedge_thetas), np.sin(wedge_thetas), color=color_pv, lw=3.0, alpha=0.85, label=f"ArcFace Margin m ({margin_deg:.1f}°)")

    ax2a.set_title(f"B1: Training Mice Angular Prototype Plane\n(Arc Distance: {center_angle_deg:.1f}°)", fontsize=13, fontweight="bold", pad=12)
    ax2a.set_xlim([-1.35, 1.35]); ax2a.set_ylim([-1.35, 1.35]); ax2a.set_aspect("equal")
    ax2a.grid(True, linestyle=":", alpha=0.45); ax2a.legend(loc="upper left", frameon=True, fontsize=9.5)

    # 2B: Held-Out Mouse 6878 2D Plane
    ax2b = fig.add_subplot(3, 2, 4)
    ax2b.set_facecolor("#FAFAFA")
    circ_b = plt.Circle((0, 0), 1.0, color="#CCCCCC", fill=False, linewidth=1.8, linestyle="--")
    ax2b.add_patch(circ_b)

    ax2b.scatter(circle_x[m_sst_ho], circle_y[m_sst_ho], color=color_sst, alpha=0.9, s=80, marker="s", edgecolors="white", label=f"SST (N={m_sst_ho.sum()})")
    ax2b.scatter(circle_x[m_pv_ho], circle_y[m_pv_ho], color=color_pv, alpha=0.9, s=80, marker="o", edgecolors="white", label=f"PV (N={m_pv_ho.sum()})")

    ax2b.annotate("", xy=(w_pv_2d[0], w_pv_2d[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color_pv, lw=2.8, mutation_scale=20))
    ax2b.annotate("", xy=(w_sst_2d[0], w_sst_2d[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color_sst, lw=2.8, mutation_scale=20))
    ax2b.text(w_pv_2d[0]*1.15, w_pv_2d[1]*1.15, r"$\mathbf{W}_{PV}$", color=color_pv, fontsize=14, fontweight="bold", ha="center")
    ax2b.text(w_sst_2d[0]*1.15, w_sst_2d[1]*1.15, r"$\mathbf{W}_{SST}$", color=color_sst, fontsize=14, fontweight="bold", ha="center")
    ax2b.plot(np.cos(wedge_thetas), np.sin(wedge_thetas), color=color_pv, lw=3.0, alpha=0.85, label=f"ArcFace Margin m ({margin_deg:.1f}°)")

    ax2b.set_title(f"B2: Held-Out Mouse ({heldout_mouse}) Angular Prototype Plane\n(Evaluating Zero-Shot Prototype Alignment)", fontsize=13, fontweight="bold", pad=12)
    ax2b.set_xlim([-1.35, 1.35]); ax2b.set_ylim([-1.35, 1.35]); ax2b.set_aspect("equal")
    ax2b.grid(True, linestyle=":", alpha=0.45); ax2b.legend(loc="upper left", frameon=True, fontsize=9.5)

    # --------------------------------------------------------------------------
    # ROW 3: Geodesic Angle Distributions (Histograms)
    # --------------------------------------------------------------------------
    bins = np.linspace(0, 180, 45)

    # 3A: Training Mice Histogram
    ax3a = fig.add_subplot(3, 2, 5)
    ax3a.set_facecolor("#FAFAFA")
    ax3a.hist(sst_train_deg, bins=bins, density=True, alpha=0.65, color=color_sst, edgecolor="white", label=f"SST (μ = {sst_train_deg.mean():.1f}° ± {sst_train_deg.std():.1f}°)")
    ax3a.hist(pv_train_deg, bins=bins, density=True, alpha=0.75, color=color_pv, edgecolor="white", label=f"PV (μ = {pv_train_deg.mean():.1f}° ± {pv_train_deg.std():.1f}°)")
    ax3a.axvline(center_angle_deg, color=color_sst, linestyle="--", linewidth=2.2, label=f"W_SST Center ({center_angle_deg:.1f}°)")
    ax3a.axvline(margin_deg, color=color_pv, linestyle=":", linewidth=2.2, label=f"Margin Bound m ({margin_deg:.1f}°)")
    ax3a.set_title(f"C1: 4 Training Mice Geodesic Angle θ from W_PV\n(Separation Δθ = {sst_train_deg.mean() - pv_train_deg.mean():.1f}°)", fontsize=13, fontweight="bold", pad=12)
    ax3a.set_xlabel("Angular Distance θ from W_PV Prototype (degrees)", fontsize=11)
    ax3a.set_ylabel("Probability Density", fontsize=11)
    ax3a.set_xlim([0, 180]); ax3a.grid(True, linestyle=":", alpha=0.45); ax3a.legend(loc="upper right", frameon=True, fontsize=9.5)

    # 3B: Held-Out Mouse 6878 Histogram
    ax3b = fig.add_subplot(3, 2, 6)
    ax3b.set_facecolor("#FAFAFA")
    ax3b.hist(sst_heldout_deg, bins=bins, density=True, alpha=0.65, color=color_sst, edgecolor="white", label=f"SST (μ = {sst_heldout_deg.mean():.1f}° ± {sst_heldout_deg.std():.1f}°)")
    ax3b.hist(pv_heldout_deg, bins=bins, density=True, alpha=0.75, color=color_pv, edgecolor="white", label=f"PV (μ = {pv_heldout_deg.mean():.1f}° ± {pv_heldout_deg.std():.1f}°)")
    ax3b.axvline(center_angle_deg, color=color_sst, linestyle="--", linewidth=2.2, label=f"W_SST Center ({center_angle_deg:.1f}°)")
    ax3b.axvline(margin_deg, color=color_pv, linestyle=":", linewidth=2.2, label=f"Margin Bound m ({margin_deg:.1f}°)")
    ax3b.set_title(f"C2: Held-Out Mouse ({heldout_mouse}) Geodesic Angle θ from W_PV\n(Separation Δθ = {sst_heldout_deg.mean() - pv_heldout_deg.mean():.1f}°)", fontsize=13, fontweight="bold", pad=12)
    ax3b.set_xlabel("Angular Distance θ from W_PV Prototype (degrees)", fontsize=11)
    ax3b.set_ylabel("Probability Density", fontsize=11)
    ax3b.set_xlim([0, 180]); ax3b.grid(True, linestyle=":", alpha=0.45); ax3b.legend(loc="upper right", frameon=True, fontsize=9.5)

    plt.suptitle(
        f"ArcFace Latent Hypersphere: 4 Training Mice vs. Held-Out Mouse ({heldout_mouse}) Generalization",
        fontsize=17, fontweight="bold", y=0.99
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.97])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\n[Success] Successfully saved comparative hypersphere visualization to:\n  -> {output_path}")

    # Also save individual standalone images for convenience
    out_train = output_path.parent / "hypersphere_4_training_mice.png"
    out_heldout = output_path.parent / f"hypersphere_heldout_mouse_{heldout_mouse}.png"
    _save_single_population_figure(
        embs_3d[mask_train], circle_x[mask_train], circle_y[mask_train], angles_to_pv_deg[mask_train],
        cell_types[mask_train], w_pv_3d, w_sst_3d, w_pv_2d, w_sst_2d, center_angle_deg, margin_rad,
        title_prefix="4 Training Mice (5882, 5950, 5952, 5954)", output_file=out_train
    )
    _save_single_population_figure(
        embs_3d[mask_heldout], circle_x[mask_heldout], circle_y[mask_heldout], angles_to_pv_deg[mask_heldout],
        cell_types[mask_heldout], w_pv_3d, w_sst_3d, w_pv_2d, w_sst_2d, center_angle_deg, margin_rad,
        title_prefix=f"Held-Out Test Mouse ({heldout_mouse})", output_file=out_heldout
    )

    return output_path


def _save_single_population_figure(
    embs_3d: np.ndarray,
    circle_x: np.ndarray,
    circle_y: np.ndarray,
    angles_to_pv_deg: np.ndarray,
    cell_types: np.ndarray,
    w_pv_3d: np.ndarray,
    w_sst_3d: np.ndarray,
    w_pv_2d: np.ndarray,
    w_sst_2d: np.ndarray,
    center_angle_deg: float,
    margin_rad: float,
    title_prefix: str,
    output_file: Path,
):
    """Save a clean 3-panel figure for a single mouse population."""
    fig = plt.figure(figsize=(20, 6.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    color_pv = "#E63946"
    color_sst = "#1D3557"
    margin_deg = math.degrees(margin_rad)

    mask_pv = cell_types == "PV"
    mask_sst = cell_types == "SST"

    # Panel 1: 3D Sphere
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.set_facecolor("#FAFAFA")
    phi, theta = np.mgrid[0.0 : np.pi : 30j, 0.0 : 2.0 * np.pi : 30j]
    ax1.plot_wireframe(np.sin(phi)*np.cos(theta), np.sin(phi)*np.sin(theta), np.cos(phi), color="#CCCCCC", alpha=0.18, linewidth=0.6)
    ax1.scatter(embs_3d[mask_sst, 0], embs_3d[mask_sst, 1], embs_3d[mask_sst, 2], color=color_sst, alpha=0.92, s=70, marker="s", edgecolors="white", label=f"SST (N={mask_sst.sum()})")
    ax1.scatter(embs_3d[mask_pv, 0], embs_3d[mask_pv, 1], embs_3d[mask_pv, 2], color=color_pv, alpha=0.92, s=70, marker="o", edgecolors="white", label=f"PV (N={mask_pv.sum()})")
    ax1.quiver(0, 0, 0, w_pv_3d[0], w_pv_3d[1], w_pv_3d[2], color=color_pv, linewidth=3.2, arrow_length_ratio=0.12)
    ax1.quiver(0, 0, 0, w_sst_3d[0], w_sst_3d[1], w_sst_3d[2], color=color_sst, linewidth=3.2, arrow_length_ratio=0.12)
    ax1.set_title("3D Unit Hypersphere Projection (S²)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlim([-1.1, 1.1]); ax1.set_ylim([-1.1, 1.1]); ax1.set_zlim([-1.1, 1.1])
    ax1.legend(loc="upper right", fontsize=9.5)
    ax1.view_init(elev=20, azim=45)

    # Panel 2: 2D Plane
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.set_facecolor("#FAFAFA")
    circ = plt.Circle((0, 0), 1.0, color="#CCCCCC", fill=False, linewidth=1.8, linestyle="--")
    ax2.add_patch(circ)
    ax2.scatter(circle_x[mask_sst], circle_y[mask_sst], color=color_sst, alpha=0.9, s=80, marker="s", edgecolors="white", label=f"SST (N={mask_sst.sum()})")
    ax2.scatter(circle_x[mask_pv], circle_y[mask_pv], color=color_pv, alpha=0.9, s=80, marker="o", edgecolors="white", label=f"PV (N={mask_pv.sum()})")
    ax2.annotate("", xy=(w_pv_2d[0], w_pv_2d[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color_pv, lw=2.8, mutation_scale=20))
    ax2.annotate("", xy=(w_sst_2d[0], w_sst_2d[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color_sst, lw=2.8, mutation_scale=20))
    theta_pv = math.atan2(w_pv_2d[1], w_pv_2d[0])
    wedge_thetas = np.linspace(theta_pv - margin_rad, theta_pv + margin_rad, 40)
    ax2.plot(np.cos(wedge_thetas), np.sin(wedge_thetas), color=color_pv, lw=3.0, alpha=0.85, label=f"Margin m ({margin_deg:.1f}°)")
    ax2.set_title(f"2D Angular Prototype Plane (Arc: {center_angle_deg:.1f}°)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlim([-1.35, 1.35]); ax2.set_ylim([-1.35, 1.35]); ax2.set_aspect("equal")
    ax2.grid(True, linestyle=":", alpha=0.45); ax2.legend(loc="upper left", fontsize=9)

    # Panel 3: Angular Distance Distribution
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.set_facecolor("#FAFAFA")
    bins = np.linspace(0, 180, 40)
    pv_deg = angles_to_pv_deg[mask_pv]
    sst_deg = angles_to_pv_deg[mask_sst]
    ax3.hist(sst_deg, bins=bins, density=True, alpha=0.65, color=color_sst, edgecolor="white", label=f"SST (μ={sst_deg.mean():.1f}° ± {sst_deg.std():.1f}°)")
    ax3.hist(pv_deg, bins=bins, density=True, alpha=0.75, color=color_pv, edgecolor="white", label=f"PV (μ={pv_deg.mean():.1f}° ± {pv_deg.std():.1f}°)")
    ax3.axvline(center_angle_deg, color=color_sst, linestyle="--", linewidth=2.0, label=f"W_SST ({center_angle_deg:.1f}°)")
    ax3.axvline(margin_deg, color=color_pv, linestyle=":", linewidth=2.0, label=f"Margin m ({margin_deg:.1f}°)")
    ax3.set_title(f"Geodesic Angle from W_PV (Δθ = {sst_deg.mean() - pv_deg.mean():.1f}°)", fontsize=12, fontweight="bold", pad=10)
    ax3.set_xlabel("Angular Distance θ from W_PV (degrees)", fontsize=10.5)
    ax3.set_ylabel("Probability Density", fontsize=10.5)
    ax3.set_xlim([0, 180]); ax3.grid(True, linestyle=":", alpha=0.45); ax3.legend(loc="upper right", fontsize=9)

    plt.suptitle(f"ArcFace Hypersphere: {title_prefix}", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Export] Saved standalone figure: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Visualize ArcFace hypersphere separating training mice and held-out mouse.")
    parser.add_argument("--embeddings", type=str, default=str(DEFAULT_EMBEDDINGS_FILE))
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT_FILE))
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_BASE_DIR))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_IMAGE))
    parser.add_argument("--heldout-mouse", type=str, default="6878", help="Mouse ID to treat as left-out test mouse (default: 6878).")

    args = parser.parse_args()
    plot_side_by_side_hypersphere(
        embeddings_path=Path(args.embeddings),
        checkpoint_path=Path(args.checkpoint),
        base_dir=Path(args.data_dir),
        output_path=Path(args.output),
        heldout_mouse=args.heldout_mouse,
    )


if __name__ == "__main__":
    main()
