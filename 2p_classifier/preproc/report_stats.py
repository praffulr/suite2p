"""Utilities for inspecting Suite2p F.npy fluorescence arrays and MATLAB .mat metadata files."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import scipy.io as sio


DEFAULT_BASE_DIR = Path("/home/pravuri/Desktop/Data_2P_F_data")
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "dataStatistics"
DEFAULT_CSV_PATH = DEFAULT_RESULTS_DIR / "mouse_statistics.csv"
DEFAULT_SESSION_CSV_NAME = "session_statistics.csv"
OPS_REPORT_KEYS = [
    "fs", "tau", "neucoeff", "baseline", "win_baseline", "sig_baseline", "prctile_baseline",
    "nplanes", "nchannels", "functional_chan", "diameter", "anatomical_only",
]
DEFAULT_F_FOLDER = DEFAULT_BASE_DIR / "5882_ST_30"
DEFAULT_MAT_PATH = (
    "smb://invivo.local/shared2/2-PhotonData/JDP/2pData_TSM/Ent3Dq_5882/ST/"
    "ShortTerm_30-runs-per-session/25_01_29-30-31/250129_5882_001.mat"
)


def resolve_path(path_input: Union[str, Path]) -> Path:
    """Resolve local paths or smb:// network share URIs to accessible filesystem paths."""
    path_str = str(path_input).strip()
    if path_str.startswith("smb://"):
        no_smb = path_str[len("smb://") :]
        parts = no_smb.split("/", 2)
        server = parts[0]
        share = parts[1] if len(parts) > 1 else ""
        rest = parts[2] if len(parts) > 2 else ""
        uid = os.getuid()
        gvfs_path = Path(f"/run/user/{uid}/gvfs/smb-share:server={server},share={share}") / rest
        return gvfs_path
    return Path(path_str).expanduser().resolve()


def _mat_to_dict(obj: Any) -> Any:
    """Recursively convert MATLAB structs and ndarrays to Python dicts / lists / scalars."""
    if hasattr(obj, "_fieldnames"):
        return {field: _mat_to_dict(getattr(obj, field)) for field in obj._fieldnames}
    elif isinstance(obj, np.ndarray):
        if obj.dtype.names is not None:
            return {name: _mat_to_dict(obj[name]) for name in obj.dtype.names}
        elif obj.size == 0:
            return []
        elif obj.dtype.kind in ["i", "u", "f", "b", "U", "S"]:
            if obj.size == 1:
                val = obj.item()
                if isinstance(val, (np.integer, np.floating, np.bool_)):
                    return val.item()
                return val
            elif obj.ndim == 1 and obj.size < 20:
                return obj.tolist()
            else:
                return {
                    "type": "ndarray",
                    "shape": tuple(obj.shape),
                    "dtype": str(obj.dtype),
                    "min": float(np.min(obj)) if obj.size > 0 else None,
                    "max": float(np.max(obj)) if obj.size > 0 else None,
                    "mean": float(np.mean(obj)) if obj.size > 0 else None,
                    "std": float(np.std(obj)) if obj.size > 0 else None,
                }
        elif obj.dtype == object:
            return [_mat_to_dict(x) for x in obj.flat]
    elif isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    return obj


def report_mat_stats(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a MATLAB .mat file and report its structure and statistics.

    Parameters
    ----------
    file_path:
        Path or smb:// URI pointing to the .mat file.

    Returns
    -------
    dict
        Dictionary containing extracted metadata and array summary statistics.
    """
    resolved_path = resolve_path(file_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"MAT file not found at {resolved_path} (original: {file_path})")

    mat_raw = sio.loadmat(resolved_path, squeeze_me=True, struct_as_record=False)
    parsed_contents: Dict[str, Any] = {}
    for key, value in mat_raw.items():
        if not key.startswith("__"):
            parsed_contents[key] = _mat_to_dict(value)

    stats = {
        "file_path": str(file_path),
        "resolved_path": str(resolved_path),
        "contents": parsed_contents,
    }

    print(f"Loaded MAT File: {resolved_path}")
    print(f"Top-level keys: {list(parsed_contents.keys())}")
    print("\n--- Parsed Contents ---")
    print(json.dumps(parsed_contents, indent=2))

    return stats


def report_ops_stats(path_input: Union[str, Path]) -> Dict[str, Any]:
    """Load Suite2p ops.npy and report pipeline configuration, session files, and frame distributions.

    Parameters
    ----------
    path_input:
        Path to ops.npy or directory containing ops.npy.

    Returns
    -------
    dict
        Dictionary of parsed ops.npy configuration and session metadata.
    """
    path = resolve_path(path_input)
    ops_path = path if (path.is_file() and path.name == "ops.npy") else path / "ops.npy"

    if not ops_path.exists():
        raise FileNotFoundError(f"ops.npy not found at {ops_path}")

    ops = np.load(ops_path, allow_pickle=True).item()

    filelist_raw = ops.get("filelist", [])
    filelist = [str(f).replace("\\", "/") for f in filelist_raw]
    stems = [Path(f).stem for f in filelist]

    nframes_per_folder = ops.get("nframes_per_folder", np.array([]))

    # Parse dates and run IDs from session filenames
    parsed_sessions = []
    for s in stems:
        parts = s.split("_")
        if len(parts) >= 3:
            parsed_sessions.append({"date": parts[0], "mouse": parts[1], "run_id": int(parts[2])})

    dates = sorted(list(set(p["date"] for p in parsed_sessions))) if parsed_sessions else []

    pipeline_cfg = {
        "Lx": ops.get("Lx"),
        "Ly": ops.get("Ly"),
        "nplanes": ops.get("nplanes"),
        "nchannels": ops.get("nchannels"),
        "tau": ops.get("tau"),
        "fs": ops.get("fs"),
        "do_registration": ops.get("do_registration"),
        "nonrigid": ops.get("nonrigid"),
        "functional_chan": ops.get("functional_chan"),
    }

    stats = {
        "ops_path": str(ops_path),
        "data_path": ops.get("data_path"),
        "total_nframes": int(ops.get("nframes", 0)),
        "num_files": len(filelist),
        "dates": dates,
        "nframes_per_folder": {
            "data": nframes_per_folder,
            "count": len(nframes_per_folder),
            "min": int(np.min(nframes_per_folder)) if len(nframes_per_folder) > 0 else 0,
            "max": int(np.max(nframes_per_folder)) if len(nframes_per_folder) > 0 else 0,
            "mean": float(np.mean(nframes_per_folder)) if len(nframes_per_folder) > 0 else 0.0,
            "sum": int(np.sum(nframes_per_folder)) if len(nframes_per_folder) > 0 else 0,
        },
        "pipeline_config": pipeline_cfg,
    }

    print(f"Loaded ops.npy from: {ops_path}")
    print(f"  Data Path: {stats['data_path']}")
    print(f"  Total Frames: {stats['total_nframes']}")
    print(f"  Total Sessions/Files: {stats['num_files']}")
    print(f"  Dates ({len(dates)}): {dates}")
    print(
        "  Frames per session: "
        f"count={stats['nframes_per_folder']['count']}, "
        f"min={stats['nframes_per_folder']['min']}, "
        f"max={stats['nframes_per_folder']['max']}, "
        f"mean={stats['nframes_per_folder']['mean']:.1f}, "
        f"sum={stats['nframes_per_folder']['sum']}"
    )
    print("  Pipeline Config:", json.dumps(pipeline_cfg, indent=4))
    print ("nframes_per_folder:", stats['nframes_per_folder'])

    return stats


def report_f_stats(path_input: Union[str, Path] = DEFAULT_F_FOLDER) -> Dict[str, Any]:
    """Load F.npy, ops.npy, or a .mat file and report basic statistics.

    Parameters
    ----------
    path_input:
        Path or smb:// URI to a folder containing F.npy/ops.npy, direct file, or a .mat file.

    Returns
    -------
    dict
        Dictionary with shape and summary statistics or parsed MAT/ops contents.
    """
    path_str = str(path_input)
    if path_str.endswith(".mat") or (isinstance(path_input, Path) and path_input.suffix == ".mat"):
        return report_mat_stats(path_input)

    path = resolve_path(path_input)
    if path.is_file():
        if path.name == "ops.npy":
            return report_ops_stats(path)
        elif path.suffix == ".mat":
            return report_mat_stats(path)

    # Check if ops.npy exists in directory
    ops_file = path / "ops.npy" if path.is_dir() else None
    if ops_file and ops_file.exists():
        print("--- Suite2p ops.npy Details ---")
        report_ops_stats(ops_file)
        print("\n--- Suite2p F.npy Details ---")

    f_path = path if path.is_file() else path / "F.npy"

    if not f_path.exists():
        raise FileNotFoundError(f"F.npy not found at {f_path}")

    f = np.load(f_path, allow_pickle=False)

    stats = {
        "path": str(f_path),
        "shape": tuple(f.shape),
        "dtype": str(f.dtype),
        "size": int(f.size),
        "min": float(np.min(f)),
        "max": float(np.max(f)),
        "mean": float(np.mean(f)),
        "std": float(np.std(f)),
        "median": float(np.median(f)),
    }

    print(f"Loaded: {f_path}")
    print(f"Shape: {stats['shape']}")
    print(f"Dtype: {stats['dtype']}")
    print(f"Size: {stats['size']}")
    print(
        "Stats: "
        f"min={stats['min']:.6g}, max={stats['max']:.6g}, "
        f"mean={stats['mean']:.6g}, std={stats['std']:.6g}, median={stats['median']:.6g}"
    )

    return stats


report_stats = report_f_stats


# ==============================================================================
# Mouse Dataset Statistics & CSV Summary Table
# ==============================================================================

def find_iscell_path(folder: Path, cell_type: str) -> Optional[Path]:
    """Locate iscell.npy for a given cell type (e.g., 'PV', 'SST', or 'all') in a mouse folder."""
    cell_type_upper = cell_type.upper()
    cell_type_lower = cell_type.lower()

    candidates = [
        folder / "backup" / f"iscell_{cell_type_upper}" / "iscell.npy",
        folder / "backup" / f"iscell_{cell_type_lower}" / "iscell.npy",
        folder / f"iscell_{cell_type_upper}" / "iscell.npy",
        folder / f"iscell_{cell_type_lower}" / "iscell.npy",
    ]

    for p in candidates:
        if p.is_file():
            return p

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


def count_iscell_flags(iscell_path: Optional[Path]) -> int:
    """Load iscell.npy and return count of positive units (col 0 == 1 or > 0.5)."""
    if iscell_path is None or not iscell_path.is_file():
        return 0
    try:
        arr = np.load(iscell_path, allow_pickle=True)
        if arr.ndim == 2:
            return int(((arr[:, 0] == 1) | (arr[:, 0] > 0.5)).sum())
        elif arr.ndim == 1:
            return int(((arr == 1) | (arr > 0.5)).sum())
    except Exception as err:
        print(f"Warning: Failed to read {iscell_path}: {err}")
    return 0


def _iscell_mask(iscell_path: Optional[Path]) -> Optional[np.ndarray]:
    """Boolean mask of positive units in an iscell.npy, or None if unavailable."""
    if iscell_path is None or not iscell_path.is_file():
        return None
    arr = np.load(iscell_path, allow_pickle=True)
    col = arr[:, 0] if arr.ndim == 2 else arr
    return col > 0.5


def _count_outside(labels: Optional[np.ndarray], curated: Optional[np.ndarray]) -> int:
    """Number of labeled units that are not marked as cells in the curated set."""
    if labels is None or curated is None or labels.shape != curated.shape:
        return 0
    return int((labels & ~curated).sum())


def count_total_units(folder: Path) -> int:
    """Determine the total number of physical units/ROIs in the folder."""
    for cand in [folder / "iscell.npy", folder / "stat.npy", folder / "spks.npy", folder / "F.npy"]:
        if cand.is_file():
            try:
                arr = np.load(cand, mmap_mode="r" if cand.name in ("spks.npy", "F.npy") else None, allow_pickle=True)
                return int(arr.shape[0])
            except Exception:
                continue
    return 0


def count_baseline_sessions(folder: Path, max_baseline_run_id: int = 30) -> int:
    """Determine the total number of baseline sessions in the folder."""
    proc_path = folder / "processed.npy"
    if proc_path.is_file():
        try:
            proc = np.load(proc_path, allow_pickle=True)
            if "is_baseline" in proc.dtype.names:
                return int(proc["is_baseline"].sum())
            elif "run_id" in proc.dtype.names:
                return int(((proc["run_id"] >= 1) & (proc["run_id"] <= max_baseline_run_id)).sum())
            return len(proc)
        except Exception:
            pass

    ops_path = folder / "ops.npy"
    if ops_path.is_file():
        try:
            ops = np.load(ops_path, allow_pickle=True).item()
            filelist = ops.get("filelist", [])
            count = 0
            for f in filelist:
                stem = Path(str(f).replace("\\", "/")).stem
                parts = stem.split("_")
                if len(parts) >= 3 and parts[2].isdigit():
                    if int(parts[2]) <= max_baseline_run_id:
                        count += 1
                else:
                    count += 1
            return count if count > 0 else len(filelist)
        except Exception:
            pass

    return 0


def load_ops_params(folder: Path) -> Dict[str, Any]:
    """Return the deconvolution / neuropil / acquisition parameters from ops.npy."""
    ops_path = folder / "ops.npy"
    if not ops_path.is_file():
        return {k: None for k in OPS_REPORT_KEYS}
    ops = np.load(ops_path, allow_pickle=True).item()
    params = {}
    for k in OPS_REPORT_KEYS:
        v = ops.get(k)
        params[k] = v.item() if isinstance(v, np.generic) else v
    return params


def load_session_table(folder: Path) -> Optional[pd.DataFrame]:
    """Load processed.npy (one row per recording run) as a DataFrame."""
    proc_path = folder / "processed.npy"
    if not proc_path.is_file():
        return None
    try:
        return pd.DataFrame(np.load(proc_path, allow_pickle=True))
    except Exception as err:
        print(f"Warning: Failed to read {proc_path}: {err}")
        return None


def generate_session_stats_table(
    base_dir: Union[str, Path] = DEFAULT_BASE_DIR,
    output_csv: Optional[Union[str, Path]] = DEFAULT_RESULTS_DIR / DEFAULT_SESSION_CSV_NAME,
) -> pd.DataFrame:
    """Per-session table: frames, duration, treatment and labeled-cell counts for every run.

    ROIs are detected once on the concatenated recording, so every session of a mouse
    shares the same ROI set and PV / SST labels.
    """
    base_path = Path(base_dir).expanduser().resolve()
    frames = []
    for folder in sorted(base_path.iterdir()):
        if not folder.is_dir() or folder.name.startswith(".") or folder.name == "clustering_results":
            continue
        sessions = load_session_table(folder)
        if sessions is None:
            continue
        fs = load_ops_params(folder)["fs"]
        sessions.insert(0, "mouse_id", folder.name.split("_")[0])
        sessions.insert(1, "folder", folder.name)
        sessions["duration_s"] = sessions["n_frames"] / fs if fs else np.nan
        sessions["n_pv"] = count_iscell_flags(find_iscell_path(folder, "PV"))
        sessions["n_sst"] = count_iscell_flags(find_iscell_path(folder, "SST"))
        sessions["n_units"] = count_total_units(folder)
        frames.append(sessions)

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    if output_csv is not None and not df.empty:
        csv_path = Path(output_csv).expanduser().resolve()
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f"\n[Stats] Saved per-session table ({len(df)} runs) to CSV:\n  -> {csv_path}")

    if not df.empty:
        summary = (
            df.groupby(["mouse_id", "day", "treatment"])
            .agg(runs=("run_id", "size"), frames=("n_frames", "sum"), minutes=("duration_s", lambda x: x.sum() / 60))
            .round(1)
        )
        print("\nSessions per mouse / day / treatment:")
        print(summary.to_string())

    return df


def generate_mouse_stats_table(
    base_dir: Union[str, Path] = DEFAULT_BASE_DIR,
    output_csv: Optional[Union[str, Path]] = DEFAULT_CSV_PATH,
    include_totals: bool = True,
) -> pd.DataFrame:
    """Generate a summary table and CSV file of mouse statistics across Data_2P_F_data.

    Statistics reported per mouse:
    1. Number of PV
    2. Number of SST labeled
    3. Total number of units
    4. Total number of units labeled as cells
    5. Total number of baseline sessions

    Parameters
    ----------
    base_dir : Union[str, Path]
        Directory containing mouse subdirectories.
    output_csv : Optional[Union[str, Path]]
        File path where the resulting CSV table will be saved.
    include_totals : bool
        Whether to append a 'Total' summary row at the bottom of the table.

    Returns
    -------
    pd.DataFrame
        Summary dataframe containing statistics for each mouse.
    """
    base_path = Path(base_dir).expanduser().resolve()
    if not base_path.exists():
        raise FileNotFoundError(f"Base data directory not found at: {base_path}")

    mouse_folders = [
        f for f in sorted(base_path.iterdir())
        if f.is_dir() and not f.name.startswith(".") and f.name != "clustering_results"
    ]

    records = []
    for folder in mouse_folders:
        mouse_id = folder.name.split("_")[0]

        # 1. Number of PV
        pv_path = find_iscell_path(folder, "PV")
        n_pv = count_iscell_flags(pv_path)

        # 2. Number of SST labeled
        sst_path = find_iscell_path(folder, "SST")
        n_sst = count_iscell_flags(sst_path)

        # 3. Total number of units
        total_units = count_total_units(folder)

        # 4. Total number of units labeled as cells
        all_path = find_iscell_path(folder, "all")
        n_cells_all = count_iscell_flags(all_path)
        root_iscell_path = folder / "iscell.npy"
        n_cells_root = count_iscell_flags(root_iscell_path) if root_iscell_path.is_file() else 0

        # Best curated cell count (iscell_all if present and populated, else root iscell)
        n_cells = n_cells_all if n_cells_all > 0 else n_cells_root

        # 5. Total number of baseline sessions
        n_baseline = count_baseline_sessions(folder)

        # Sessions per treatment (PBS / clozapine) and labels missing from the curated cell set
        sessions = load_session_table(folder)
        treatment_counts = sessions["treatment"].value_counts().to_dict() if sessions is not None else {}
        all_mask = _iscell_mask(all_path)
        n_pv_not_in_all = _count_outside(_iscell_mask(pv_path), all_mask)
        n_sst_not_in_all = _count_outside(_iscell_mask(sst_path), all_mask)

        records.append({
            "mouse_id": mouse_id,
            "folder": folder.name,
            "number_of_pv": n_pv,
            "number_of_sst_labeled": n_sst,
            "total_number_of_units": total_units,
            "total_units_labeled_as_cells": n_cells,
            "total_baseline_sessions": n_baseline,
            "cells_iscell_all": n_cells_all,
            "cells_iscell_root": n_cells_root,
            "pbs_sessions": int(treatment_counts.get("PBS", 0)),
            "clozapine_sessions": int(treatment_counts.get("clozapine", 0)),
            "pv_not_in_iscell_all": n_pv_not_in_all,
            "sst_not_in_iscell_all": n_sst_not_in_all,
            **load_ops_params(folder),
        })

    df = pd.DataFrame(records)

    export_df = df.copy()

    if include_totals and not df.empty:
        total_row = {
            "mouse_id": "Total",
            "folder": f"{len(df)} mice",
            "number_of_pv": int(df["number_of_pv"].sum()),
            "number_of_sst_labeled": int(df["number_of_sst_labeled"].sum()),
            "total_number_of_units": int(df["total_number_of_units"].sum()),
            "total_units_labeled_as_cells": int(df["total_units_labeled_as_cells"].sum()),
            "total_baseline_sessions": int(df["total_baseline_sessions"].sum()),
            "pbs_sessions": int(df["pbs_sessions"].sum()),
            "clozapine_sessions": int(df["clozapine_sessions"].sum()),
            "pv_not_in_iscell_all": int(df["pv_not_in_iscell_all"].sum()),
            "sst_not_in_iscell_all": int(df["sst_not_in_iscell_all"].sum()),
            "cells_iscell_all": int(df["cells_iscell_all"].sum()),
            "cells_iscell_root": int(df["cells_iscell_root"].sum()),
        }
        export_df = pd.concat([export_df, pd.DataFrame([total_row])], ignore_index=True)

    if output_csv is not None:
        csv_path = Path(output_csv).expanduser().resolve()
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        export_df.to_csv(csv_path, index=False)
        print(f"\n[Stats] Successfully saved mouse summary table to CSV:\n  -> {csv_path}")

    print("\n" + "=" * 90)
    print("                     2P MOUSE DATASET SUMMARY TABLE")
    print("=" * 90)
    display_cols = [
        "mouse_id",
        "folder",
        "number_of_pv",
        "number_of_sst_labeled",
        "total_number_of_units",
        "total_units_labeled_as_cells",
        "total_baseline_sessions",
    ]
    print(export_df[display_cols].to_string(index=False))
    print("-" * 90)
    print(export_df[["mouse_id", "pbs_sessions", "clozapine_sessions",
                     "pv_not_in_iscell_all", "sst_not_in_iscell_all"]].to_string(index=False))
    print("-" * 90)
    print(df[["mouse_id"] + OPS_REPORT_KEYS].to_string(index=False))
    print("=" * 90)
    print("Columns:")
    print(" 1. 'number_of_pv': Units positive in backup/iscell_PV/iscell.npy")
    print(" 2. 'number_of_sst_labeled': Units positive in backup/iscell_SST/iscell.npy")
    print(" 3. 'total_number_of_units': Total physical ROIs detected in Suite2p")
    print(" 4. 'total_units_labeled_as_cells': Total curated cells from iscell_all (or iscell.npy)")
    print(" 5. 'total_baseline_sessions': Baseline runs across all recorded days (run_id <= 30)")
    print("=" * 90 + "\n")

    return export_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect Suite2p / MATLAB data or generate mouse statistics CSV summary table.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Optional path or URI to an ops.npy, F.npy, or .mat file to inspect individually.",
    )
    parser.add_argument(
        "--base-dir",
        "-b",
        type=str,
        default=str(DEFAULT_BASE_DIR),
        help="Base folder containing mouse subdirectories.",
    )
    parser.add_argument(
        "--output-csv",
        "-o",
        type=str,
        default=str(DEFAULT_CSV_PATH),
        help="Path where the mouse statistics CSV table will be saved.",
    )
    parser.add_argument(
        "--no-totals",
        action="store_true",
        help="Do not include the 'Total' summary row in the CSV table.",
    )
    parser.add_argument(
        "--inspect-ops",
        action="store_true",
        help="Inspect ops.npy for the target directory instead of generating mouse summary CSV.",
    )

    args = parser.parse_args()

    if args.target is not None:
        target_path = resolve_path(args.target)
        if target_path.suffix == ".mat":
            report_mat_stats(target_path)
        elif target_path.name == "ops.npy" or args.inspect_ops:
            report_ops_stats(target_path)
        elif target_path.is_file() and target_path.name == "F.npy":
            report_f_stats(target_path)
        elif target_path.is_dir() and (target_path / "ops.npy").exists():
            report_ops_stats(target_path)
        else:
            # If target is a directory containing mouse folders, generate stats for it
            generate_mouse_stats_table(
                base_dir=target_path,
                output_csv=args.output_csv,
                include_totals=not args.no_totals,
            )
    else:
        # Default behavior: generate mouse statistics and per-session summary CSVs
        generate_mouse_stats_table(
            base_dir=args.base_dir,
            output_csv=args.output_csv,
            include_totals=not args.no_totals,
        )
        generate_session_stats_table(
            base_dir=args.base_dir,
            output_csv=Path(args.output_csv).with_name(DEFAULT_SESSION_CSV_NAME),
        )


if __name__ == "__main__":
    main()