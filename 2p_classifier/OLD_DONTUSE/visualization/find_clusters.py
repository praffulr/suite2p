"""Unsupervised clustering pipeline for 2P neural spike embeddings.

This module loads high-dimensional embeddings (e.g., extracted by MOMENT foundation
model or autoencoders) stored in /home/pravuri/Desktop/Data_2P_F_data/, performs
preprocessing and dimensionality reduction, evaluates optimal cluster counts,
executes unsupervised clustering (K-Means, HDBSCAN, GMM, or Agglomerative),
analyzes cluster distributions across mice/sessions, and generates diagnostic plots.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, normalize

# Optional dependencies with graceful fallbacks
try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

try:
    from sklearn.cluster import HDBSCAN
    HAS_HDBSCAN = True
except ImportError:
    try:
        import hdbscan
        HDBSCAN = hdbscan.HDBSCAN
        HAS_HDBSCAN = True
    except ImportError:
        HAS_HDBSCAN = False


DEFAULT_DATA_DIR = Path("/home/pravuri/Desktop/Data_2P_F_data")
DEFAULT_EMBEDDINGS_FILE = DEFAULT_DATA_DIR / "combined_baseline_spike_dataset_embeddings.pkl"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent.parent / "moment_encoder_results"


# ==============================================================================
# 1. Data Loading & Extraction
# ==============================================================================

def find_embeddings_file(data_path: Union[str, Path] = DEFAULT_DATA_DIR) -> Path:
    """Locate embeddings file in data directory or validate provided path."""
    path = Path(data_path).expanduser().resolve()
    if path.is_file():
        return path

    # Search common candidate names in directory
    candidates = [
        path / "combined_baseline_spike_dataset_embeddings.pkl",
        *sorted(path.glob("*embeddings*.pkl")),
        *sorted(path.glob("*embedding*.pkl")),
        *sorted(path.glob("*embeddings*.npy")),
    ]

    for cand in candidates:
        if cand.is_file():
            print(f"[DataLoader] Found embeddings file: {cand}")
            return cand

    raise FileNotFoundError(f"No embeddings file found in {path}. Checked candidates: {candidates}")


def load_embeddings(
    file_path: Union[str, Path],
) -> Tuple[np.ndarray, pd.DataFrame, List[Dict[str, Any]]]:
    """Load embeddings and metadata from a .pkl or .npy file.

    Handles:
    - List of dicts: [{'mouse_id': ..., 'unit_id': ..., 'day_id': ..., 'session_id': ..., 'embedding': np.ndarray}, ...]
    - Dict with 'embeddings' and metadata keys
    - Raw numpy array (N, D)

    Returns
    -------
    embeddings : np.ndarray
        Array of shape (N, D) containing the embedding vectors.
    meta_df : pd.DataFrame
        DataFrame with metadata per embedding record.
    raw_records : list of dict
        Original records list (or reconstructed dicts).
    """
    path = Path(file_path).expanduser().resolve()
    print(f"[DataLoader] Loading data from {path}...")

    if path.suffix == ".npy":
        arr = np.load(path)
        meta_df = pd.DataFrame({"sample_id": np.arange(len(arr))})
        return arr, meta_df, [{"sample_id": i} for i in range(len(arr))]

    with open(path, "rb") as f:
        data = pickle.load(f)

    if isinstance(data, list):
        if len(data) == 0:
            raise ValueError(f"Empty dataset in {path}")

        first = data[0]
        if isinstance(first, dict) and "embedding" in first:
            embeddings = np.stack([np.asarray(item["embedding"], dtype=np.float32) for item in data])
            meta_rows = []
            for i, item in enumerate(data):
                row = {k: v for k, v in item.items() if k != "embedding"}
                row["record_idx"] = i
                meta_rows.append(row)
            meta_df = pd.DataFrame(meta_rows)
            raw_records = data
        elif isinstance(first, (np.ndarray, list)):
            embeddings = np.asarray(data, dtype=np.float32)
            meta_df = pd.DataFrame({"record_idx": np.arange(len(data))})
            raw_records = [{"record_idx": i} for i in range(len(data))]
        else:
            raise TypeError(f"Unsupported record format in list: {type(first)}")

    elif isinstance(data, dict):
        if "embeddings" in data:
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        elif "embedding" in data:
            embeddings = np.asarray(data["embedding"], dtype=np.float32)
        else:
            raise KeyError("Dictionary must contain 'embeddings' or 'embedding' key.")

        meta_dict = {k: v for k, v in data.items() if k not in ["embeddings", "embedding"]}
        meta_df = pd.DataFrame(meta_dict) if meta_dict else pd.DataFrame({"record_idx": np.arange(len(embeddings))})
        raw_records = meta_df.to_dict(orient="records")
    else:
        raise TypeError(f"Unsupported object type in {path}: {type(data)}")

    # Sanity checks
    if np.isnan(embeddings).any() or np.isinf(embeddings).any():
        print("[DataLoader] Warning: Embeddings contain NaN or Inf values! Replacing NaNs with 0.")
        embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"[DataLoader] Successfully loaded {embeddings.shape[0]} samples with dimension {embeddings.shape[1]}.")
    print(f"[DataLoader] Available metadata columns: {list(meta_df.columns)}")
    return embeddings, meta_df, raw_records


# ==============================================================================
# 2. Preprocessing & Dimensionality Reduction
# ==============================================================================

def preprocess_embeddings(
    embeddings: np.ndarray,
    normalize_l2: bool = True,
    standardize: bool = False,
    pca_components: Optional[int] = 50,
    random_state: int = 42,
) -> Tuple[np.ndarray, Optional[PCA]]:
    """Preprocess high-dimensional embeddings for clustering.

    Parameters
    ----------
    embeddings : np.ndarray
        Raw embeddings matrix (N, D).
    normalize_l2 : bool
        Whether to L2-normalize vectors (recommended for transformer / cosine representations).
    standardize : bool
        Whether to z-score features.
    pca_components : int or None
        Number of PCA components to retain. If None or >= D, PCA is skipped.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    X_processed : np.ndarray
        Processed feature matrix ready for clustering.
    pca_model : PCA or None
        Fitted PCA model if PCA was performed.
    """
    X = embeddings.copy()

    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    if normalize_l2:
        X = normalize(X, norm="l2")

    pca_model = None
    if pca_components is not None and pca_components < X.shape[1] and pca_components < X.shape[0]:
        print(f"[Preproc] Running PCA: reducing from {X.shape[1]} to {pca_components} components...")
        pca_model = PCA(n_components=pca_components, random_state=random_state)
        X = pca_model.fit_transform(X)
        exp_var = np.sum(pca_model.explained_variance_ratio_) * 100
        print(f"[Preproc] Total explained variance by {pca_components} PCs: {exp_var:.2f}%")

    return X, pca_model


def compute_2d_projection(
    X: np.ndarray,
    method: str = "umap",
    random_state: int = 42,
) -> np.ndarray:
    """Project features down to 2D for visualization (UMAP, t-SNE, or PCA)."""
    method = method.lower()

    if method == "umap" and HAS_UMAP:
        print("[DimRed] Computing 2D UMAP projection...")
        reducer = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, metric="cosine", random_state=random_state)
        return reducer.fit_transform(X)

    elif method in ["tsne", "umap"]:
        if method == "umap" and not HAS_UMAP:
            print("[DimRed] Notice: umap-learn not installed. Falling back to t-SNE...")
        from sklearn.manifold import TSNE
        print("[DimRed] Computing 2D t-SNE projection...")
        reducer = TSNE(n_components=2, perplexity=30, random_state=random_state, max_iter=1000)
        return reducer.fit_transform(X)

    else:
        print("[DimRed] Computing 2D PCA projection...")
        reducer = PCA(n_components=2, random_state=random_state)
        return reducer.fit_transform(X)


# ==============================================================================
# 3. Clustering & Optimal K Selection
# ==============================================================================

def evaluate_kmeans_range(
    X: np.ndarray,
    k_range: range = range(2, 11),
    sample_size_eval: int = 10000,
    random_state: int = 42,
) -> Dict[str, List[float]]:
    """Evaluate K-Means across a range of k values using multiple metrics."""
    results = {
        "k": [],
        "silhouette": [],
        "davies_bouldin": [],
        "calinski_harabasz": [],
        "inertia": [],
    }

    # Downsample for fast silhouette computation on large datasets
    if X.shape[0] > sample_size_eval:
        rng = np.random.default_rng(random_state)
        eval_idx = rng.choice(X.shape[0], size=sample_size_eval, replace=False)
        X_eval = X[eval_idx]
    else:
        X_eval = X
        eval_idx = np.arange(X.shape[0])

    print(f"[Clustering] Evaluating K-Means for k in [{min(k_range)}, {max(k_range)}]...")
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels = kmeans.fit_predict(X)

        labels_eval = labels[eval_idx]
        sil = silhouette_score(X_eval, labels_eval)
        db = davies_bouldin_score(X_eval, labels_eval)
        ch = calinski_harabasz_score(X_eval, labels_eval)

        results["k"].append(k)
        results["silhouette"].append(float(sil))
        results["davies_bouldin"].append(float(db))
        results["calinski_harabasz"].append(float(ch))
        results["inertia"].append(float(kmeans.inertia_))

        print(f"  k={k:2d} | Silhouette: {sil:.4f} (higher better) | Davies-Bouldin: {db:.4f} (lower better) | Inertia: {kmeans.inertia_:.1f}")

    return results


def run_clustering(
    X: np.ndarray,
    method: str = "kmeans",
    n_clusters: Optional[int] = None,
    k_range: range = range(2, 11),
    random_state: int = 42,
) -> Tuple[np.ndarray, Any, Optional[Dict[str, List[float]]]]:
    """Run specified clustering method and return cluster labels.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (N, D).
    method : str
        One of 'kmeans', 'hdbscan', 'gmm', or 'agglomerative'.
    n_clusters : int or None
        Number of clusters. If None and method is 'kmeans'/'gmm', automatically selected via silhouette/BIC.
    k_range : range
        Range of k to test for automated selection.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    labels : np.ndarray
        Array of shape (N,) containing cluster assignment for each sample.
    model : object
        Fitted clustering model.
    eval_metrics : dict or None
        Metrics dictionary if parameter search was run.
    """
    method = method.lower()
    eval_metrics = None

    if method == "kmeans":
        if n_clusters is None:
            eval_metrics = evaluate_kmeans_range(X, k_range=k_range, random_state=random_state)
            best_idx = int(np.argmax(eval_metrics["silhouette"]))
            n_clusters = eval_metrics["k"][best_idx]
            print(f"[Clustering] Optimal k automatically chosen by Silhouette score: k={n_clusters}")

        print(f"[Clustering] Fitting final KMeans with k={n_clusters}...")
        model = KMeans(n_clusters=n_clusters, init="k-means++", n_init=15, random_state=random_state)
        labels = model.fit_predict(X)

    elif method == "hdbscan":
        if not HAS_HDBSCAN:
            raise ImportError("HDBSCAN is not installed. Please install scikit-learn>=1.3 or pip install hdbscan")
        print("[Clustering] Fitting HDBSCAN (density-based)...")
        model = HDBSCAN(min_cluster_size=20, min_samples=10)
        labels = model.fit_predict(X)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        noise_count = (labels == -1).sum()
        print(f"[Clustering] HDBSCAN found {n_clusters} clusters ({noise_count} noise/outlier points).")

    elif method == "gmm":
        if n_clusters is None:
            print("[Clustering] Evaluating GMM with BIC...")
            bics = []
            models = []
            for k in k_range:
                gmm = GaussianMixture(n_components=k, covariance_type="diag", random_state=random_state)
                gmm.fit(X)
                bics.append(gmm.bic(X))
                models.append(gmm)
            best_idx = int(np.argmin(bics))
            model = models[best_idx]
            n_clusters = k_range[best_idx]
            print(f"[Clustering] Selected GMM components by lowest BIC: k={n_clusters}")
            labels = model.predict(X)
        else:
            model = GaussianMixture(n_components=n_clusters, covariance_type="diag", random_state=random_state)
            labels = model.fit_predict(X)

    elif method == "agglomerative":
        if n_clusters is None:
            n_clusters = 5
        print(f"[Clustering] Fitting Agglomerative Clustering with k={n_clusters}...")
        model = AgglomerativeClustering(n_clusters=n_clusters, metric="cosine", linkage="average")
        labels = model.fit_predict(X)

    else:
        raise ValueError(f"Unknown clustering method: {method}. Choose from 'kmeans', 'hdbscan', 'gmm', 'agglomerative'")

    return labels, model, eval_metrics


# ==============================================================================
# 4. Diagnostic Visualization & Profiling
# ==============================================================================

def _get_colormap(name: str, lut: Optional[int] = None):
    """Retrieve colormap with cross-version compatibility for matplotlib."""
    if hasattr(matplotlib, "colormaps"):
        cmap = matplotlib.colormaps[name]
        return cmap.resampled(lut) if lut else cmap
    return plt.cm.get_cmap(name, lut)


def plot_clustering_diagnostics(
    X_2d: np.ndarray,
    labels: np.ndarray,
    meta_df: pd.DataFrame,
    eval_metrics: Optional[Dict[str, List[float]]],
    output_dir: Path,
    prefix: str = "cluster",
) -> None:
    """Generate and save publication-grade diagnostic plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    unique_labels = sorted(list(set(labels)))
    n_clusters = len([c for c in unique_labels if c != -1])

    # 1. K-Evaluation curve (if available)
    if eval_metrics is not None and len(eval_metrics["k"]) > 1:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        ks = eval_metrics["k"]

        # Silhouette
        axes[0].plot(ks, eval_metrics["silhouette"], "o-", color="#1f77b4", linewidth=2)
        axes[0].set_title("Silhouette Score (higher = better)", fontsize=11, fontweight="bold")
        axes[0].set_xlabel("Number of Clusters (k)")
        axes[0].set_ylabel("Score")
        axes[0].grid(True, linestyle="--", alpha=0.5)

        # Davies-Bouldin
        axes[1].plot(ks, eval_metrics["davies_bouldin"], "s-", color="#d62728", linewidth=2)
        axes[1].set_title("Davies-Bouldin Index (lower = better)", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Number of Clusters (k)")
        axes[1].set_ylabel("Score")
        axes[1].grid(True, linestyle="--", alpha=0.5)

        # Inertia (Elbow)
        axes[2].plot(ks, eval_metrics["inertia"], "^-", color="#2ca02c", linewidth=2)
        axes[2].set_title("Inertia / Elbow Curve", fontsize=11, fontweight="bold")
        axes[2].set_xlabel("Number of Clusters (k)")
        axes[2].set_ylabel("Sum of Squared Distances")
        axes[2].grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        eval_path = output_dir / f"{prefix}_k_evaluation.png"
        plt.savefig(eval_path, dpi=300)
        plt.close()
        print(f"[Plotting] Saved k-evaluation plot to {eval_path}")

    # 2. 2D Cluster Space Scatter Plot
    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = _get_colormap("tab20", max(len(unique_labels), 10))

    for idx, cluster_id in enumerate(unique_labels):
        mask = (labels == cluster_id)
        if cluster_id == -1:
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c="#b0b0b0", label="Noise (-1)", alpha=0.25, s=12)
        else:
            count = mask.sum()
            pct = (count / len(labels)) * 100
            ax.scatter(
                X_2d[mask, 0],
                X_2d[mask, 1],
                color=cmap(idx % 20),
                label=f"Cluster {cluster_id} ({count} | {pct:.1f}%)",
                alpha=0.6,
                s=18,
                edgecolors="none",
            )

    ax.set_title(f"Unsupervised Clustering (k={n_clusters} clusters)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left", frameon=True, fontsize=9)
    plt.tight_layout()
    cluster_2d_path = output_dir / f"{prefix}_2d_projection.png"
    plt.savefig(cluster_2d_path, dpi=300)
    plt.close()
    print(f"[Plotting] Saved 2D cluster scatter to {cluster_2d_path}")

    # 3. Mouse / Animal Distribution in 2D Space
    if "mouse_id" in meta_df.columns:
        fig, ax = plt.subplots(figsize=(9, 7))
        mice = meta_df["mouse_id"].astype(str).unique()
        mouse_cmap = _get_colormap("Set1", len(mice))

        for idx, mouse in enumerate(sorted(mice)):
            mask = (meta_df["mouse_id"].astype(str) == mouse).to_numpy()
            ax.scatter(
                X_2d[mask, 0],
                X_2d[mask, 1],
                color=mouse_cmap(idx),
                label=f"Mouse {mouse} (N={mask.sum()})",
                alpha=0.5,
                s=16,
                edgecolors="none",
            )

        ax.set_title("Embedding Space Colored by Mouse ID (Batch Check)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left", frameon=True, fontsize=9)
        plt.tight_layout()
        mouse_2d_path = output_dir / f"{prefix}_mouse_distribution_2d.png"
        plt.savefig(mouse_2d_path, dpi=300)
        plt.close()
        print(f"[Plotting] Saved mouse distribution plot to {mouse_2d_path}")

    # 4. Cluster Composition Breakdown per Mouse
    if "mouse_id" in meta_df.columns:
        df_temp = meta_df.copy()
        df_temp["cluster_id"] = labels
        # Exclude noise points if HDBSCAN
        df_temp = df_temp[df_temp["cluster_id"] != -1]

        crosstab = pd.crosstab(df_temp["cluster_id"], df_temp["mouse_id"].astype(str), normalize="index") * 100
        fig, ax = plt.subplots(figsize=(10, 5))
        crosstab.plot(kind="bar", stacked=True, ax=ax, colormap="Set2", edgecolor="black", linewidth=0.5)
        ax.set_title("Mouse Composition per Cluster (%)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Cluster ID")
        ax.set_ylabel("Percentage (%)")
        ax.legend(title="Mouse ID", bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        comp_path = output_dir / f"{prefix}_composition_per_cluster.png"
        plt.savefig(comp_path, dpi=300)
        plt.close()
        print(f"[Plotting] Saved composition breakdown to {comp_path}")


# ==============================================================================
# 5. Pipeline Orchestrator & Exporter
# ==============================================================================

def run_unsupervised_clustering(
    embeddings_path: Optional[Union[str, Path]] = None,
    method: str = "kmeans",
    n_clusters: Optional[int] = None,
    k_min: int = 2,
    k_max: int = 12,
    pca_dim: Optional[int] = 50,
    normalize_l2: bool = True,
    dim_red_2d: str = "umap",
    output_dir: Optional[Union[str, Path]] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Complete end-to-end unsupervised clustering pipeline."""
    # Resolve input path
    target_path = find_embeddings_file(embeddings_path or DEFAULT_DATA_DIR)
    if output_dir is None:
        output_dir = DEFAULT_RESULTS_DIR
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    raw_emb, meta_df, raw_records = load_embeddings(target_path)

    # Preprocess & reduce for clustering
    X_proc, pca_model = preprocess_embeddings(
        raw_emb,
        normalize_l2=normalize_l2,
        pca_components=pca_dim,
        random_state=random_state,
    )

    # 2D projection for visualization
    X_2d = compute_2d_projection(X_proc, method=dim_red_2d, random_state=random_state)

    # Perform clustering
    labels, model, eval_metrics = run_clustering(
        X_proc,
        method=method,
        n_clusters=n_clusters,
        k_range=range(k_min, k_max + 1),
        random_state=random_state,
    )

    # Attach cluster assignments and 2D coordinates to metadata
    meta_df["cluster_id"] = labels
    meta_df["proj_dim1"] = X_2d[:, 0]
    meta_df["proj_dim2"] = X_2d[:, 1]

    # Calculate cluster summary statistics
    cluster_counts = pd.Series(labels).value_counts().sort_index()
    print("\n--- Cluster Size Distribution ---")
    for cl_id, count in cluster_counts.items():
        pct = (count / len(labels)) * 100
        print(f"  Cluster {cl_id:2d}: {count:5d} units ({pct:5.2f}%)")

    # Generate figures
    plot_clustering_diagnostics(
        X_2d=X_2d,
        labels=labels,
        meta_df=meta_df,
        eval_metrics=eval_metrics,
        output_dir=output_dir,
        prefix=f"{method}",
    )

    # Export results
    # 1. Augmented records pickle
    clustered_records = []
    for i, rec in enumerate(raw_records):
        updated = dict(rec)
        updated["cluster_id"] = int(labels[i])
        updated["proj_dim1"] = float(X_2d[i, 0])
        updated["proj_dim2"] = float(X_2d[i, 1])
        clustered_records.append(updated)

    out_pkl = output_dir / f"{target_path.stem}_{method}_clustered.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump(clustered_records, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Export] Saved clustered dataset with assignments to: {out_pkl}")

    # 2. Metadata CSV for easy inspection in Excel / Pandas
    out_csv = output_dir / f"{target_path.stem}_{method}_summary.csv"
    meta_df.to_csv(out_csv, index=False)
    print(f"[Export] Saved assignments metadata CSV to: {out_csv}")

    # 3. Model artifacts & centroids
    centroids = None
    if hasattr(model, "cluster_centers_"):
        centroids = model.cluster_centers_
    elif method == "gmm" and hasattr(model, "means_"):
        centroids = model.means_

    artifacts = {
        "method": method,
        "n_clusters": len(set(labels) - {-1}),
        "labels": labels,
        "centroids": centroids,
        "pca_model": pca_model,
        "eval_metrics": eval_metrics,
    }
    out_model = output_dir / f"{target_path.stem}_{method}_model.pkl"
    with open(out_model, "wb") as f:
        pickle.dump(artifacts, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Export] Saved model artifacts to: {out_model}")

    return {
        "labels": labels,
        "meta_df": meta_df,
        "clustered_records": clustered_records,
        "model": model,
        "X_2d": X_2d,
        "eval_metrics": eval_metrics,
        "output_dir": output_dir,
    }


# ==============================================================================
# 6. Command-Line Interface
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Unsupervised clustering of 2P neural spike embeddings.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data",
        "-d",
        type=str,
        default=str(DEFAULT_EMBEDDINGS_FILE),
        help="Path to embeddings .pkl or directory containing embeddings.",
    )
    parser.add_argument(
        "--method",
        "-m",
        type=str,
        default="kmeans",
        choices=["kmeans", "hdbscan", "gmm", "agglomerative"],
        help="Clustering algorithm to use.",
    )
    parser.add_argument(
        "--n-clusters",
        "-k",
        type=int,
        default=None,
        help="Number of clusters (if None, automatically selected for kmeans/gmm).",
    )
    parser.add_argument(
        "--k-min",
        type=int,
        default=2,
        help="Minimum number of clusters to scan during automatic evaluation.",
    )
    parser.add_argument(
        "--k-max",
        type=int,
        default=12,
        help="Maximum number of clusters to scan during automatic evaluation.",
    )
    parser.add_argument(
        "--pca-dim",
        type=int,
        default=50,
        help="Number of PCA components to retain before clustering (set 0 or high value to disable).",
    )
    parser.add_argument(
        "--no-l2-norm",
        action="store_true",
        help="Disable L2 normalization of embedding vectors.",
    )
    parser.add_argument(
        "--dim-red-2d",
        type=str,
        default="umap",
        choices=["umap", "tsne", "pca"],
        help="Method for 2D visual projection.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=str(DEFAULT_RESULTS_DIR),
        help="Directory to save clustering results, metrics, and plots (default: 2p_classifier/results).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )

    args = parser.parse_args()

    pca_dim = None if args.pca_dim <= 0 else args.pca_dim

    run_unsupervised_clustering(
        embeddings_path=args.data,
        method=args.method,
        n_clusters=args.n_clusters,
        k_min=args.k_min,
        k_max=args.k_max,
        pca_dim=pca_dim,
        normalize_l2=not args.no_l2_norm,
        dim_red_2d=args.dim_red_2d,
        output_dir=args.output_dir,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
