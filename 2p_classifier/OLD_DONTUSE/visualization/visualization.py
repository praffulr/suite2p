"""Overlay unsupervised clustering (k=2) with ground-truth PV and SST cell labels.

This script:
1. Loads 2P spike embeddings (from /home/pravuri/Desktop/Data_2P_F_data/).
2. Retrieves or fits unsupervised K-Means clustering with k=2.
3. Automatically fetches ground-truth PV and SST labels from each mouse folder's
   'backup/iscell_PV/iscell.npy' and 'backup/iscell_SST/iscell.npy'.
4. Matches true labels to units in the embedding dataset.
5. Generates a comprehensive single image showing units separated into clusters
   with true cell-type labels clearly marked by color, marker, and statistics.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

# Import utilities from find_clusters if available
sys.path.append(str(Path(__file__).resolve().parent))
try:
    from find_clusters import (
        DEFAULT_DATA_DIR,
        DEFAULT_EMBEDDINGS_FILE,
        compute_2d_projection,
        find_embeddings_file,
        load_embeddings,
        preprocess_embeddings,
    )
except ImportError:
    DEFAULT_DATA_DIR = Path("/home/pravuri/Desktop/Data_2P_F_data")
    DEFAULT_EMBEDDINGS_FILE = DEFAULT_DATA_DIR / "combined_baseline_spike_dataset_embeddings.pkl"

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent.parent / "moment_encoder_results"


# ==============================================================================
# 1. Ground-Truth PV & SST Label Fetching
# ==============================================================================

def find_iscell_path(folder: Path, cell_type: str) -> Optional[Path]:
    """Locate iscell.npy for a given cell type (e.g., 'PV' or 'SST') in a mouse folder."""
    cell_type_upper = cell_type.upper()
    cell_type_lower = cell_type.lower()

    candidates = [
        # Primary user path: folder / "backup" / "iscell_PV" / "iscell.npy"
        folder / "backup" / f"iscell_{cell_type_upper}" / "iscell.npy",
        folder / "backup" / f"iscell_{cell_type_lower}" / "iscell.npy",
        folder / f"iscell_{cell_type_upper}" / "iscell.npy",
        folder / f"iscell_{cell_type_lower}" / "iscell.npy",
    ]

    for p in candidates:
        if p.is_file():
            return p

    # Search recursively for matching patterns
    for p in folder.glob(f"**/iscell_{cell_type_upper}*/iscell.npy"):
        if p.is_file():
            return p
    for p in folder.glob(f"**/iscell_{cell_type_lower}*/iscell.npy"):
        if p.is_file():
            return p
    for p in folder.glob(f"**/*{cell_type_upper}*/iscell.npy"):
        if p.is_file():
            return p

    return None


def load_iscell_flags(iscell_path: Path) -> np.ndarray:
    """Load iscell.npy and return 1D boolean array indicating positive units."""
    arr = np.load(iscell_path, allow_pickle=True)
    if arr.ndim == 2:
        # Standard Suite2p iscell format: col 0 is binary flag (1 or 0), col 1 is probability
        return (arr[:, 0] == 1) | (arr[:, 0] > 0.5)
    elif arr.ndim == 1:
        return (arr == 1) | (arr > 0.5)
    else:
        raise ValueError(f"Unexpected shape for iscell.npy in {iscell_path}: {arr.shape}")


def build_mouse_unit_label_map(
    base_data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
) -> Dict[str, Dict[int, str]]:
    """Scan mouse folders in base_data_dir and build a dictionary mapping (mouse_id, unit_id) -> true label.

    Returns
    -------
    dict
        Nested dict: {mouse_key: {unit_id: 'PV' | 'SST' | 'PV+SST' | 'Other'}}
    """
    base_dir = Path(base_data_dir).expanduser().resolve()
    print(f"[LabelLoader] Scanning mouse folders in {base_dir} for PV and SST ground-truth labels...")

    mouse_folders = [f for f in sorted(base_dir.iterdir()) if f.is_dir() and not f.name.startswith(".")]

    label_map: Dict[str, Dict[int, str]] = {}
    found_summary: List[Dict[str, Any]] = []

    for folder in mouse_folders:
        pv_path = find_iscell_path(folder, "PV")
        sst_path = find_iscell_path(folder, "SST")

        if not pv_path and not sst_path:
            continue

        pv_flags = load_iscell_flags(pv_path) if pv_path else np.array([], dtype=bool)
        sst_flags = load_iscell_flags(sst_path) if sst_path else np.array([], dtype=bool)

        max_units = max(len(pv_flags), len(sst_flags))
        if max_units == 0:
            continue

        units_dict: Dict[int, str] = {}
        n_pv = 0
        n_sst = 0
        n_double = 0

        for u in range(max_units):
            is_pv = bool(pv_flags[u]) if u < len(pv_flags) else False
            is_sst = bool(sst_flags[u]) if u < len(sst_flags) else False

            if is_pv and is_sst:
                units_dict[u] = "PV+SST"
                n_double += 1
            elif is_pv:
                units_dict[u] = "PV"
                n_pv += 1
            elif is_sst:
                units_dict[u] = "SST"
                n_sst += 1
            else:
                units_dict[u] = "Other"

        # Register mapping under multiple keys so matching works whether mouse_id is "5882" or "5882_ST_30"
        folder_stem = folder.name
        mouse_id_parsed = folder_stem.split("_")[0]

        label_map[folder_stem] = units_dict
        label_map[mouse_id_parsed] = units_dict

        found_summary.append({
            "folder": folder.name,
            "mouse_id": mouse_id_parsed,
            "total_units": max_units,
            "PV": n_pv,
            "SST": n_sst,
            "PV+SST": n_double,
            "pv_path": str(pv_path) if pv_path else "None",
            "sst_path": str(sst_path) if sst_path else "None",
        })

    summary_df = pd.DataFrame(found_summary)
    print("\n--- Ground-Truth Label Discovery Summary ---")
    if not summary_df.empty:
        print(summary_df[["folder", "mouse_id", "total_units", "PV", "SST", "PV+SST"]].to_string(index=False))
    else:
        print("Warning: No mouse folders with iscell_PV or iscell_SST found!")

    return label_map


def assign_true_labels_to_dataframe(
    df: pd.DataFrame,
    label_map: Dict[str, Dict[int, str]],
) -> pd.Series:
    """Attach true cell-type label to each record in the embeddings metadata dataframe."""
    labels = []
    unmapped_count = 0

    for _, row in df.iterrows():
        mouse_raw = str(row.get("mouse_id", "")).strip()
        unit_raw = row.get("unit_id", None)

        if unit_raw is None or pd.isna(unit_raw):
            labels.append("Unknown")
            unmapped_count += 1
            continue

        unit_id = int(unit_raw)

        # Lookup in label_map
        matched_dict = label_map.get(mouse_raw, None)
        if matched_dict is None:
            # Try splitting by underscore
            mouse_stem = mouse_raw.split("_")[0]
            matched_dict = label_map.get(mouse_stem, None)

        if matched_dict is not None and unit_id in matched_dict:
            labels.append(matched_dict[unit_id])
        else:
            labels.append("Unlabeled")
            unmapped_count += 1

    if unmapped_count > 0:
        print(f"[LabelMatcher] Notice: {unmapped_count}/{len(df)} records could not be mapped to PV/SST (assigned 'Unlabeled').")

    return pd.Series(labels, index=df.index, name="true_label")


# ==============================================================================
# 2. Embeddings & k=2 Clustering Ingestion
# ==============================================================================

def get_or_compute_k2_clustering(
    embeddings_file: Union[str, Path],
    base_data_dir: Path,
    dim_red_2d: str = "umap",
    pca_dim: int = 50,
    force_recluster: bool = False,
    random_state: int = 42,
) -> Tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    """Retrieve existing k=2 clustered embeddings or compute k=2 K-Means clustering.

    Returns
    -------
    embeddings : np.ndarray
        Array of shape (N, D).
    meta_df : pd.DataFrame
        Metadata dataframe containing mouse_id, unit_id, cluster_id, etc.
    cluster_labels : np.ndarray
        1D array of shape (N,) with cluster assignments (0 or 1).
    X_2d : np.ndarray
        2D projection coordinates of shape (N, 2).
    """
    emb_path = Path(embeddings_file).expanduser().resolve()
    # Check 2p_classifier/results first, then fallback to base_data_dir / "clustering_results"
    candidate_clustered = DEFAULT_RESULTS_DIR / f"{emb_path.stem}_kmeans_clustered.pkl"
    if not candidate_clustered.is_file():
        fallback_clustered = Path(base_data_dir).expanduser().resolve() / "clustering_results" / f"{emb_path.stem}_kmeans_clustered.pkl"
        if fallback_clustered.is_file():
            candidate_clustered = fallback_clustered

    loaded_clustered = False
    meta_df = None
    cluster_labels = None
    X_2d = None
    raw_emb = None

    if candidate_clustered.is_file() and not force_recluster:
        print(f"[ClusterLoader] Found precomputed clustering at {candidate_clustered}...")
        with open(candidate_clustered, "rb") as f:
            records = pickle.load(f)
        if len(records) > 0 and "cluster_id" in records[0]:
            meta_df = pd.DataFrame(records)
            unique_k = meta_df["cluster_id"].nunique()
            if unique_k == 2 and "proj_dim1" in meta_df.columns and "proj_dim2" in meta_df.columns:
                print(f"[ClusterLoader] Loaded existing k=2 clustering ({len(meta_df)} samples).")
                cluster_labels = meta_df["cluster_id"].to_numpy()
                X_2d = np.column_stack([meta_df["proj_dim1"].to_numpy(), meta_df["proj_dim2"].to_numpy()])
                raw_emb = np.stack([np.asarray(r["embedding"]) for r in records]) if "embedding" in records[0] else None
                loaded_clustered = True

    if not loaded_clustered:
        print("[ClusterLoader] Computing fresh k=2 K-Means clustering...")
        raw_emb, meta_df, _ = load_embeddings(emb_path)

        # Preprocess: L2 normalize and reduce via PCA
        X_proc, _ = preprocess_embeddings(
            raw_emb,
            normalize_l2=True,
            standardize=False,
            pca_components=pca_dim,
            random_state=random_state,
        )

        # 2D projection
        X_2d = compute_2d_projection(X_proc, method=dim_red_2d, random_state=random_state)

        # K-Means with k=2
        kmeans = KMeans(n_clusters=2, init="k-means++", n_init=20, random_state=random_state)
        cluster_labels = kmeans.fit_predict(X_proc)

        meta_df["cluster_id"] = cluster_labels
        meta_df["proj_dim1"] = X_2d[:, 0]
        meta_df["proj_dim2"] = X_2d[:, 1]

    return raw_emb, meta_df, cluster_labels, X_2d


# ==============================================================================
# 3. High-Impact Visualization Generator
# ==============================================================================

def generate_cluster_true_labels_figure(
    X_2d: np.ndarray,
    cluster_labels: np.ndarray,
    true_labels: np.ndarray,
    meta_df: pd.DataFrame,
    output_path: Path,
    title_suffix: str = "",
) -> None:
    """Generate a single publication-grade image overlaying clusters and true PV/SST labels.

    The figure contains:
    - Panel A: Cluster 0 with true cell labels marked with distinct colors & markers.
    - Panel B: Cluster 1 with true cell labels marked with distinct colors & markers.
    - Panel C: Global 2D overlay with cluster partition boundaries and PV/SST markers.
    - Panel D: Composition breakdown & statistical enrichment (bar chart + contingency).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Style & Color Palette
    # True labels: PV (Crimson Red), SST (Cerulean Blue), PV+SST (Violet), Other (Light Grey)
    color_palette = {
        "PV": "#E63946",       # Vibrant Coral / Crimson Red
        "SST": "#1D3557",      # Deep Cerulean / Indigo Blue
        "PV+SST": "#9B5DE5",   # Violet / Purple
        "Other": "#ADB5BD",    # Muted Slate Grey
        "Unlabeled": "#CED4DA",# Very light grey
    }

    marker_palette = {
        "PV": "o",       # Circle
        "SST": "^",      # Triangle
        "PV+SST": "D",   # Diamond
        "Other": ".",    # Small point
        "Unlabeled": ".",
    }

    size_palette = {
        "PV": 42,
        "SST": 46,
        "PV+SST": 48,
        "Other": 14,
        "Unlabeled": 14,
    }

    alpha_palette = {
        "PV": 0.90,
        "SST": 0.90,
        "PV+SST": 0.95,
        "Other": 0.30,
        "Unlabeled": 0.25,
    }

    # Ensure clean label values
    clean_true_labels = np.array([lbl if lbl in color_palette else "Other" for lbl in true_labels])

    # Cluster sizes
    n_cl0 = int((cluster_labels == 0).sum())
    n_cl1 = int((cluster_labels == 1).sum())

    # Create master 2x2 figure (Single comprehensive image)
    fig, axes = plt.subplots(2, 2, figsize=(18, 15))
    fig.patch.set_facecolor("#FFFFFF")

    # --------------------------------------------------------------------------
    # Helper to plot a cluster panel
    # --------------------------------------------------------------------------
    def plot_cluster_panel(ax: plt.Axes, target_cluster: int, title: str, accent_color: str):
        ax.set_facecolor("#FAFAFA")
        is_in_cluster = (cluster_labels == target_cluster)
        opp_cluster = 1 - target_cluster

        # Plot opposing cluster faintly in background for spatial context
        ax.scatter(
            X_2d[~is_in_cluster, 0],
            X_2d[~is_in_cluster, 1],
            c="#E9ECEF",
            s=10,
            alpha=0.25,
            edgecolors="none",
            label=f"Cluster {opp_cluster} (background)",
            zorder=1,
        )

        # Plot "Other / Unlabeled" first in foreground
        other_mask = is_in_cluster & (clean_true_labels == "Other")
        if other_mask.any():
            ax.scatter(
                X_2d[other_mask, 0],
                X_2d[other_mask, 1],
                c=color_palette["Other"],
                s=size_palette["Other"],
                alpha=alpha_palette["Other"],
                marker=marker_palette["Other"],
                edgecolors="none",
                label=f"Other/Unlabeled (N={other_mask.sum()})",
                zorder=2,
            )

        # Plot PV and SST units prominently on top
        for cell_type in ["PV", "SST", "PV+SST"]:
            type_mask = is_in_cluster & (clean_true_labels == cell_type)
            if type_mask.any():
                count = type_mask.sum()
                pct = (count / is_in_cluster.sum()) * 100
                ax.scatter(
                    X_2d[type_mask, 0],
                    X_2d[type_mask, 1],
                    c=color_palette[cell_type],
                    s=size_palette[cell_type],
                    alpha=alpha_palette[cell_type],
                    marker=marker_palette[cell_type],
                    edgecolors="#222222",
                    linewidth=0.7,
                    label=f"{cell_type} ({count} | {pct:.1f}%)",
                    zorder=5,
                )

        ax.set_title(title, fontsize=13, fontweight="bold", pad=10, color=accent_color)
        ax.set_xlabel("Projection Dim 1", fontsize=10)
        ax.set_ylabel("Projection Dim 2", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4, color="#D0D0D0")
        ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=9)

        # Stats text box inside panel
        pv_count = (is_in_cluster & (clean_true_labels == "PV")).sum()
        sst_count = (is_in_cluster & (clean_true_labels == "SST")).sum()
        labeled_total = pv_count + sst_count
        pv_purity = (pv_count / labeled_total * 100) if labeled_total > 0 else 0
        sst_purity = (sst_count / labeled_total * 100) if labeled_total > 0 else 0

        info_text = (
            f"Total Units: {is_in_cluster.sum()}\n"
            f"PV+ : {pv_count} ({pv_purity:.1f}% of labeled)\n"
            f"SST+ : {sst_count} ({sst_purity:.1f}% of labeled)"
        )
        ax.text(
            0.03,
            0.04,
            info_text,
            transform=ax.transAxes,
            fontsize=9.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFFFFF", edgecolor="#CCCCCC", alpha=0.9),
            zorder=10,
        )

    # --------------------------------------------------------------------------
    # PANEL A: Cluster 0
    # --------------------------------------------------------------------------
    plot_cluster_panel(
        axes[0, 0],
        target_cluster=0,
        title=f"Panel A: Cluster 0 Units (N = {n_cl0}) with True PV / SST Labels",
        accent_color="#C0392B",
    )

    # --------------------------------------------------------------------------
    # PANEL B: Cluster 1
    # --------------------------------------------------------------------------
    plot_cluster_panel(
        axes[0, 1],
        target_cluster=1,
        title=f"Panel B: Cluster 1 Units (N = {n_cl1}) with True PV / SST Labels",
        accent_color="#2980B9",
    )

    # --------------------------------------------------------------------------
    # PANEL C: Global 2D Overlay with Cluster Decision Boundary / Hull
    # --------------------------------------------------------------------------
    ax_c = axes[1, 0]
    ax_c.set_facecolor("#FAFAFA")

    # Cluster background density shading / scatter
    cl0_mask = (cluster_labels == 0)
    cl1_mask = (cluster_labels == 1)

    ax_c.scatter(
        X_2d[cl0_mask, 0],
        X_2d[cl0_mask, 1],
        c="#FADBD8",
        s=22,
        alpha=0.35,
        edgecolors="none",
        label=f"Cluster 0 Region (N={n_cl0})",
        zorder=1,
    )
    ax_c.scatter(
        X_2d[cl1_mask, 0],
        X_2d[cl1_mask, 1],
        c="#D4E6F1",
        s=22,
        alpha=0.35,
        edgecolors="none",
        label=f"Cluster 1 Region (N={n_cl1})",
        zorder=1,
    )

    # Overlay labeled PV, SST, and Double units across the entire space
    for cell_type in ["PV", "SST", "PV+SST"]:
        mask = (clean_true_labels == cell_type)
        if mask.any():
            ax_c.scatter(
                X_2d[mask, 0],
                X_2d[mask, 1],
                c=color_palette[cell_type],
                s=size_palette[cell_type] * 1.2,
                alpha=alpha_palette[cell_type],
                marker=marker_palette[cell_type],
                edgecolors="#111111",
                linewidth=0.8,
                label=f"True {cell_type} (Total N={mask.sum()})",
                zorder=6,
            )

    # Plot Cluster Centroids
    cent0 = X_2d[cl0_mask].mean(axis=0)
    cent1 = X_2d[cl1_mask].mean(axis=0)
    ax_c.scatter(cent0[0], cent0[1], marker="X", s=180, c="#922B21", edgecolors="#FFFFFF", linewidth=1.5, zorder=8)
    ax_c.scatter(cent1[0], cent1[1], marker="X", s=180, c="#1B4F72", edgecolors="#FFFFFF", linewidth=1.5, zorder=8)
    ax_c.text(cent0[0], cent0[1] + 0.3, "Centroid 0", fontsize=10, fontweight="bold", color="#922B21", ha="center")
    ax_c.text(cent1[0], cent1[1] + 0.3, "Centroid 1", fontsize=10, fontweight="bold", color="#1B4F72", ha="center")

    ax_c.set_title("Panel C: Global Embedding Space with Cluster Separation & True Labels", fontsize=13, fontweight="bold", pad=10)
    ax_c.set_xlabel("Projection Dim 1", fontsize=10)
    ax_c.set_ylabel("Projection Dim 2", fontsize=10)
    ax_c.grid(True, linestyle="--", alpha=0.4, color="#D0D0D0")
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=9)

    # --------------------------------------------------------------------------
    # PANEL D: Cluster Composition Breakdown & Statistical Analysis
    # --------------------------------------------------------------------------
    ax_d = axes[1, 1]
    ax_d.set_facecolor("#FFFFFF")

    # Build contingency table
    df_eval = pd.DataFrame({
        "cluster_id": [f"Cluster {c}" for c in cluster_labels],
        "true_label": clean_true_labels,
    })

    # Cross-tabulate counts
    ct_counts = pd.crosstab(df_eval["cluster_id"], df_eval["true_label"])
    for col in ["PV", "SST", "Other"]:
        if col not in ct_counts.columns:
            ct_counts[col] = 0

    # Labeled only breakdown
    labeled_mask = np.isin(clean_true_labels, ["PV", "SST"])
    pv0 = int(((cluster_labels == 0) & (clean_true_labels == "PV")).sum())
    sst0 = int(((cluster_labels == 0) & (clean_true_labels == "SST")).sum())
    pv1 = int(((cluster_labels == 1) & (clean_true_labels == "PV")).sum())
    sst1 = int(((cluster_labels == 1) & (clean_true_labels == "SST")).sum())

    total_pv = pv0 + pv1
    total_sst = sst0 + sst1

    # Contingency matrix for Fisher's test (PV vs SST across clusters)
    table_2x2 = np.array([[pv0, sst0], [pv1, sst1]])
    if total_pv > 0 and total_sst > 0:
        odds_ratio, p_value = stats.fisher_exact(table_2x2)
    else:
        odds_ratio, p_value = 1.0, 1.0

    # Bar chart for labeled interneuron distribution
    x_positions = np.arange(2)
    bar_width = 0.35

    pv_counts_bar = [pv0, pv1]
    sst_counts_bar = [sst0, sst1]

    rects1 = ax_d.bar(
        x_positions - bar_width / 2,
        pv_counts_bar,
        bar_width,
        label="PV+ Units",
        color=color_palette["PV"],
        edgecolor="#222222",
        linewidth=0.8,
    )
    rects2 = ax_d.bar(
        x_positions + bar_width / 2,
        sst_counts_bar,
        bar_width,
        label="SST+ Units",
        color=color_palette["SST"],
        edgecolor="#222222",
        linewidth=0.8,
    )

    # Add count labels on top of bars
    for rect in rects1:
        h = rect.get_height()
        ax_d.annotate(f"{h}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")
    for rect in rects2:
        h = rect.get_height()
        ax_d.annotate(f"{h}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax_d.set_xticks(x_positions)
    ax_d.set_xticklabels([f"Cluster 0\n(N={n_cl0})", f"Cluster 1\n(N={n_cl1})"], fontsize=11, fontweight="bold")
    ax_d.set_ylabel("Number of Labeled Units", fontsize=11)
    ax_d.set_title("Panel D: Ground-Truth PV vs SST Distribution across Clusters", fontsize=13, fontweight="bold", pad=10)
    ax_d.grid(axis="y", linestyle="--", alpha=0.5)
    ax_d.legend(loc="upper right", frameon=True, fontsize=10)

    # Inset statistical summary box
    p_str = f"{p_value:.2e}" if p_value < 0.001 else f"{p_value:.4f}"
    stat_summary = (
        f"Statistical Analysis (Fisher's Exact Test):\n"
        f"-----------------------------------------\n"
        f"PV Total: {total_pv} | SST Total: {total_sst}\n"
        f"Cluster 0: {pv0} PV ({(pv0/total_pv*100 if total_pv else 0):.1f}%), {sst0} SST ({(sst0/total_sst*100 if total_sst else 0):.1f}%)\n"
        f"Cluster 1: {pv1} PV ({(pv1/total_pv*100 if total_pv else 0):.1f}%), {sst1} SST ({(sst1/total_sst*100 if total_sst else 0):.1f}%)\n"
        f"Odds Ratio: {odds_ratio:.2f} | p-value: {p_str}\n"
    )
    ax_d.text(
        0.04,
        0.55,
        stat_summary,
        transform=ax_d.transAxes,
        fontsize=9.5,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#F8F9FA", edgecolor="#BDC3C7", alpha=0.95),
        zorder=10,
    )

    # Master title
    fig.suptitle(
        f"Unsupervised Spike Embedding Clustering (k=2) vs Ground-Truth Interneuron Labels (PV & SST){title_suffix}",
        fontsize=16,
        fontweight="bold",
        y=0.99,
    )

    plt.tight_layout(rect=[0, 0.02, 1, 0.97])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n[Plotting] Successfully saved comprehensive single image to:\n  -> {output_path}")


# ==============================================================================
# 4. Pipeline Execution & Reporting
# ==============================================================================

def run_visualization_pipeline(
    base_data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
    embeddings_file: Optional[Union[str, Path]] = None,
    output_image: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    dim_red_2d: str = "umap",
    pca_dim: int = 50,
    unit_level_aggregation: bool = False,
    agg_mode: str = "majority",
    force_recluster: bool = False,
    random_state: int = 42,
) -> Path:
    """Run full label extraction, k=2 clustering, and single image generation."""
    base_dir = Path(base_data_dir).expanduser().resolve()

    if embeddings_file is None:
        embeddings_path = find_embeddings_file(base_dir)
    else:
        embeddings_path = Path(embeddings_file).expanduser().resolve()

    # Step 1: Ingest k=2 clustering & 2D projection
    raw_emb, meta_df, cluster_labels, X_2d = get_or_compute_k2_clustering(
        embeddings_file=embeddings_path,
        base_data_dir=base_dir,
        dim_red_2d=dim_red_2d,
        pca_dim=pca_dim,
        force_recluster=force_recluster,
        random_state=random_state,
    )

    # Step 2: Ingest true PV & SST labels from mouse folders
    label_map = build_mouse_unit_label_map(base_dir)
    true_labels_series = assign_true_labels_to_dataframe(meta_df, label_map)
    meta_df["true_label"] = true_labels_series.to_numpy()

    # Optional: Aggregate per physical unit (mouse_id, unit_id)
    if unit_level_aggregation and "unit_id" in meta_df.columns and "mouse_id" in meta_df.columns:
        if agg_mode == "embedding":
            print("[Aggregation] Mode: 'embedding' -> Averaging raw 1024D embeddings per unit in latent space...")
            if raw_emb is None:
                raw_emb, _, _ = load_embeddings(embeddings_path)

            unit_groups = meta_df.groupby(["mouse_id", "unit_id"])
            agg_emb_list = []
            agg_records = []

            for (m, u), grp in unit_groups:
                idx_array = grp["record_idx"].to_numpy().astype(int) if "record_idx" in grp.columns else grp.index.to_numpy()
                mean_vec = raw_emb[idx_array].mean(axis=0)
                agg_emb_list.append(mean_vec)

                session_clusters = grp["cluster_id"].to_numpy()
                maj_cluster = grp["cluster_id"].mode()[0]
                stability = (session_clusters == maj_cluster).mean() * 100

                agg_records.append({
                    "mouse_id": m,
                    "unit_id": u,
                    "true_label": grp["true_label"].iloc[0],
                    "n_sessions": len(grp),
                    "session_majority_cluster": maj_cluster,
                    "cluster_stability_pct": stability,
                })

            agg_emb_arr = np.stack(agg_emb_list)
            # Re-normalize mean embedding vectors
            agg_emb_norm = normalize(agg_emb_arr, norm="l2")

            # Project and cluster directly on the 1,623 unit mean vectors
            print(f"[Aggregation] Fitting PCA & k=2 K-Means on {len(agg_emb_norm)} unit mean vectors...")
            X_proc, _ = preprocess_embeddings(
                agg_emb_norm,
                normalize_l2=True,
                pca_components=pca_dim,
                random_state=random_state,
            )
            X_2d = compute_2d_projection(X_proc, method=dim_red_2d, random_state=random_state)

            kmeans = KMeans(n_clusters=2, init="k-means++", n_init=20, random_state=random_state)
            cluster_labels = kmeans.fit_predict(X_proc)

            meta_df = pd.DataFrame(agg_records)
            meta_df["cluster_id"] = cluster_labels
            meta_df["proj_dim1"] = X_2d[:, 0]
            meta_df["proj_dim2"] = X_2d[:, 1]
            clean_true_labels = meta_df["true_label"].to_numpy()
            title_suffix = " [Unique Units: 1024D Latent Mean Aggregation]"
            print(f"[Aggregation] Reduced to {len(meta_df)} unique physical units (1024D latent mean).")
            print(f"[Aggregation] Mean session-to-session cluster stability: {meta_df['cluster_stability_pct'].mean():.2f}%")

        else:  # agg_mode == "majority"
            print("[Aggregation] Mode: 'majority' -> Taking majority cluster vote and 2D spatial mean per unit...")
            unit_groups = meta_df.groupby(["mouse_id", "unit_id"])
            agg_records = []
            agg_X2d = []

            for (m, u), grp in unit_groups:
                session_clusters = grp["cluster_id"].to_numpy()
                maj_cluster = grp["cluster_id"].mode()[0]
                stability = (session_clusters == maj_cluster).mean() * 100
                t_label = grp["true_label"].iloc[0]
                avg_x = grp["proj_dim1"].mean()
                avg_y = grp["proj_dim2"].mean()

                agg_records.append({
                    "mouse_id": m,
                    "unit_id": u,
                    "cluster_id": maj_cluster,
                    "true_label": t_label,
                    "proj_dim1": avg_x,
                    "proj_dim2": avg_y,
                    "n_sessions": len(grp),
                    "cluster_stability_pct": stability,
                })
                agg_X2d.append([avg_x, avg_y])

            meta_df = pd.DataFrame(agg_records)
            cluster_labels = meta_df["cluster_id"].to_numpy()
            X_2d = np.array(agg_X2d)
            clean_true_labels = meta_df["true_label"].to_numpy()
            title_suffix = " [Unique Units: Majority Vote Aggregation]"
            print(f"[Aggregation] Reduced to {len(meta_df)} unique physical units (Majority vote).")
            print(f"[Aggregation] Mean session-to-session cluster stability: {meta_df['cluster_stability_pct'].mean():.2f}%")
    else:
        clean_true_labels = meta_df["true_label"].to_numpy()
        title_suffix = " [All Session Unit Embeddings]"

    # Step 3: Determine output path
    target_results_dir = Path(output_dir).expanduser().resolve() if output_dir else DEFAULT_RESULTS_DIR
    target_results_dir.mkdir(parents=True, exist_ok=True)

    if output_image is None:
        if unit_level_aggregation:
            out_path = target_results_dir / f"cluster_k2_true_labels_overlay_unit_{agg_mode}.png"
        else:
            out_path = target_results_dir / "cluster_k2_true_labels_overlay.png"
    else:
        out_image_path = Path(output_image)
        if out_image_path.is_absolute() or len(out_image_path.parts) > 1:
            out_path = out_image_path.expanduser().resolve()
        else:
            out_path = target_results_dir / out_image_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

    # Step 4: Generate the single master image
    generate_cluster_true_labels_figure(
        X_2d=X_2d,
        cluster_labels=cluster_labels,
        true_labels=clean_true_labels,
        meta_df=meta_df,
        output_path=out_path,
        title_suffix=title_suffix,
    )

    # Step 5: Print detailed statistical summary to stdout
    print("\n" + "=" * 72)
    print("      FINAL CLUSTER (k=2) vs TRUE CELL-TYPE LABEL SUMMARY")
    print("=" * 72)
    print(f"Data Representation: {title_suffix.strip(' []')}")
    print("NOTE: Table 1 above shows UNIQUE PHYSICAL NEURONS (ROIs in iscell.npy).")
    print("      The table below shows SESSION-LEVEL EMBEDDING SAMPLES in the dataset,")
    print("      where each physical neuron is recorded across multiple baseline runs.")
    print("-" * 72)
    crosstab_full = pd.crosstab(meta_df["cluster_id"], meta_df["true_label"], margins=True)
    print(crosstab_full.to_string())

    labeled_sub = meta_df[meta_df["true_label"].isin(["PV", "SST"])]
    if not labeled_sub.empty:
        crosstab_norm = pd.crosstab(
            labeled_sub["cluster_id"],
            labeled_sub["true_label"],
            normalize="index",
        ) * 100
        print("\n--- Labeled Interneuron Purity (%) per Cluster ---")
        print(crosstab_norm.round(2).to_string())

    # If currently in session-level mode, also calculate and show the unique physical unit summary
    if not unit_level_aggregation and "unit_id" in meta_df.columns and "mouse_id" in meta_df.columns:
        print("\n" + "-" * 72)
        print("--- UNIQUE PHYSICAL NEURONS (Collapsing sessions via majority vote) ---")
        print("-" * 72)
        unit_summary = meta_df.groupby(["mouse_id", "unit_id"]).agg({
            "true_label": "first",
            "cluster_id": lambda s: s.mode()[0],
        }).reset_index()

        ct_units = pd.crosstab(unit_summary["cluster_id"], unit_summary["true_label"], margins=True)
        print(ct_units.to_string())

        labeled_units = unit_summary[unit_summary["true_label"].isin(["PV", "SST"])]
        if not labeled_units.empty:
            ct_units_norm = pd.crosstab(
                labeled_units["cluster_id"],
                labeled_units["true_label"],
                normalize="index",
            ) * 100
            print("\n--- Unique Physical Unit Interneuron Purity (%) ---")
            print(ct_units_norm.round(2).to_string())

    print("=" * 72 + "\n")
    return out_path


# ==============================================================================
# 5. CLI Interface
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Overlay unsupervised k=2 clustering with ground-truth PV and SST labels.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--base-dir",
        "-b",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help="Base folder containing Data_2P_F_data mouse folders and embeddings.",
    )
    parser.add_argument(
        "--embeddings",
        "-e",
        type=str,
        default=None,
        help="Path to embeddings file. If None, automatically located in base-dir.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Path to save the generated single visualization image. If None, saves to --output-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_RESULTS_DIR),
        help="Directory to save visualization images and results.",
    )
    parser.add_argument(
        "--dim-red-2d",
        type=str,
        default="umap",
        choices=["umap", "tsne", "pca"],
        help="2D projection method for embedding space.",
    )
    parser.add_argument(
        "--pca-dim",
        type=int,
        default=50,
        help="PCA components retained before clustering.",
    )
    parser.add_argument(
        "--unit-level",
        action="store_true",
        help="Aggregate session embeddings per unique physical neuron (mouse_id, unit_id).",
    )
    parser.add_argument(
        "--agg-mode",
        type=str,
        default="majority",
        choices=["majority", "embedding"],
        help="Aggregation strategy: 'majority' (majority vote on session clusters + 2D mean), "
             "or 'embedding' (mean of raw 1024D embeddings per unit in latent space before clustering).",
    )
    parser.add_argument(
        "--force-recluster",
        action="store_true",
        help="Force recomputing K-Means k=2 even if precomputed clustering exists.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )

    args = parser.parse_args()

    run_visualization_pipeline(
        base_data_dir=args.base_dir,
        embeddings_file=args.embeddings,
        output_image=args.output,
        output_dir=args.output_dir,
        dim_red_2d=args.dim_red_2d,
        pca_dim=args.pca_dim,
        unit_level_aggregation=args.unit_level,
        agg_mode=args.agg_mode,
        force_recluster=args.force_recluster,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
