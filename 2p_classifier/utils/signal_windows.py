"""Shared data for experiments 2 and 3: normalized multi-channel traces of the labeled cells, cut into windows.

Channels (per labeled cell, baseline runs of the 5 training mice):
  spks   deconvolved trace in units of the cell's Fc noise, log1p-compressed
  dff    Fc - its 10th percentile, in units of the cell's Fc noise   (Fc = F - neucoeff * Fneu)
  pop    population activity: mean z-scored spks of the field of view's non-cell ROIs, z-scored per run
  neu    the cell's neuropil Fneu - its 10th percentile, in units of the neuropil noise

Normalization (exp2_Siamese/README.md section 2):
  (a) per ROI and run: noise units (robust SD of the frame-to-frame difference / sqrt 2), so brightness drops out
  (b) per mouse: spks, dff and neu are divided by the median per-run SD over all of the mouse's curated cells,
      then clipped at +-20; the population channel is z-scored per run
The frame rate is 15.49 Hz for all mice except 5954 (15.62 Hz, 1% faster); it is not resampled.

Cache layout (results/signal_windows/labeled_cells.npz):
  X          (4, N) float32: all runs of all labeled cells, concatenated
  run_cell   (R,)  index of the cell each run belongs to
  run_start  (R,)  offset of the run in X;   run_len (R,) its length in frames
  cells.csv  one row per labeled cell: mouse_id, unit_id, cell_type, y (1 = SST)

Usage
-----
    python utils/signal_windows.py          # build the cache
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path += [str(ROOT / "classifier"), str(ROOT / "preproc")]
from compare_signals import load_labels  # noqa: E402
from open_set_classifier import load_cell_rois  # noqa: E402

CACHE_DIR = ROOT / "results" / "signal_windows"
CHANNELS = ("spks", "dff", "pop", "neu")
WINDOW = 256
CLIP = 20.0


def robust_noise(x: np.ndarray) -> np.ndarray:
    return np.median(np.abs(np.diff(x, axis=1)), axis=1) / 0.6745 / np.sqrt(2) + 1e-6


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-9)


def run_channels(f: np.ndarray, fneu: np.ndarray, s_cells: np.ndarray, s_noncells: np.ndarray, neucoeff: float):
    """One run, before the per-mouse scale: spks, dff, neu of the cells (n_cells, T) in noise units, and the
    population trace of the non-cell ROIs (T,)."""
    fc = f - neucoeff * fneu
    sig = robust_noise(fc)[:, None]
    ch_spks = np.log1p(np.maximum(s_cells, 0) / sig)
    ch_dff = (fc - np.percentile(fc, 10, axis=1, keepdims=True)) / sig
    ch_neu = (fneu - np.percentile(fneu, 10, axis=1, keepdims=True)) / robust_noise(fneu)[:, None]
    pop = zscore(zscore(s_noncells).mean(0))
    return ch_spks, ch_dff, ch_neu, pop


def mouse_scale(run_sds: list) -> np.ndarray:
    """Per-mouse scale of spks, dff, neu: the median per-run SD over all curated cells and runs of the mouse."""
    return np.median(np.concatenate(run_sds, axis=1), axis=1)


def training_scales(base_dir: Path = ROOT / "data") -> pd.DataFrame:
    """The per-mouse scale (spks, dff, neu) of each training mouse, exactly as used in build()."""
    cell_rois = load_cell_rois(base_dir)
    rows = []
    for folder in sorted(p for p in base_dir.iterdir() if (p / "processed.npy").is_file()):
        mouse = folder.name.split("_")[0]
        neucoeff = float(np.load(folder / "ops.npy", allow_pickle=True).item().get("neucoeff", 0.7))
        n_rois = np.load(folder / "iscell.npy").shape[0]
        cells = np.sort(cell_rois.loc[cell_rois["mouse_id"] == mouse, "unit_id"].values)
        noncells = np.setdiff1d(np.arange(n_rois), cells)
        proc = np.load(folder / "processed.npy")
        F, Fneu = np.load(folder / "F.npy", mmap_mode="r"), np.load(folder / "Fneu.npy", mmap_mode="r")
        spks = np.load(folder / "spks.npy", mmap_mode="r")
        sds = []
        for s in proc[proc["is_baseline"]]:
            sl = slice(int(s["frame_start"]), int(s["frame_end"]))
            S = np.asarray(spks[:, sl], np.float64)
            ch = run_channels(np.asarray(F[cells, sl], np.float64), np.asarray(Fneu[cells, sl], np.float64),
                              S[cells], S[noncells], neucoeff)
            sds.append(np.stack([ch[0].std(1), ch[1].std(1), ch[2].std(1)]))
        rows.append({"mouse_id": mouse, **dict(zip(("spks", "dff", "neu"), mouse_scale(sds)))})
    return pd.DataFrame(rows)


def build(base_dir: Path = ROOT / "data") -> None:
    cell_rois = load_cell_rois(base_dir)
    X_parts, run_cell, run_len, cell_rows = [], [], [], []
    for folder in sorted(p for p in base_dir.iterdir() if (p / "processed.npy").is_file()):
        mouse = folder.name.split("_")[0]
        ops = np.load(folder / "ops.npy", allow_pickle=True).item()
        neucoeff = float(ops.get("neucoeff", 0.7))
        labels = load_labels(folder)
        n_rois = np.load(folder / "iscell.npy").shape[0]
        cells = np.sort(cell_rois.loc[cell_rois["mouse_id"] == mouse, "unit_id"].values)
        noncells = np.setdiff1d(np.arange(n_rois), cells)
        lab = np.array(sorted(labels))
        lab_rows = np.searchsorted(cells, lab)
        proc = np.load(folder / "processed.npy")
        F = np.load(folder / "F.npy", mmap_mode="r")
        Fneu = np.load(folder / "Fneu.npy", mmap_mode="r")
        spks = np.load(folder / "spks.npy", mmap_mode="r")

        runs, sds = [], []
        for s in proc[proc["is_baseline"]]:
            sl = slice(int(s["frame_start"]), int(s["frame_end"]))
            S = np.asarray(spks[:, sl], np.float64)
            f, n = np.asarray(F[cells, sl], np.float64), np.asarray(Fneu[cells, sl], np.float64)
            ch_spks, ch_dff, ch_neu, pop = run_channels(f, n, S[cells], S[noncells], neucoeff)
            sds.append(np.stack([ch_spks.std(1), ch_dff.std(1), ch_neu.std(1)]))     # (3, n_cells)
            runs.append((ch_spks[lab_rows], ch_dff[lab_rows], pop, ch_neu[lab_rows]))
        scale = mouse_scale(sds)                                                     # per mouse: spks, dff, neu
        print(f"[{folder.name}] {len(lab)} labeled cells, {len(runs)} runs, mouse scale "
              f"spks {scale[0]:.3f} dff {scale[1]:.3f} neu {scale[2]:.3f}", flush=True)

        base_cell = len(cell_rows)
        for j, u in enumerate(lab):
            cell_rows.append({"mouse_id": mouse, "unit_id": int(u), "cell_type": labels[int(u)],
                              "y": int(labels[int(u)] == "SST")})
            for sp, dff, pop, neu in runs:
                x = np.stack([sp[j] / scale[0], dff[j] / scale[1], pop, neu[j] / scale[2]])
                X_parts.append(np.clip(x, -CLIP, CLIP).astype(np.float32))
                run_cell.append(base_cell + j)
                run_len.append(x.shape[1])

    run_len = np.array(run_len)
    run_start = np.concatenate([[0], np.cumsum(run_len)[:-1]])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE_DIR / "labeled_cells.npz", X=np.concatenate(X_parts, axis=1), run_cell=np.array(run_cell),
             run_start=run_start, run_len=run_len)
    pd.DataFrame(cell_rows).to_csv(CACHE_DIR / "cells.csv", index=False)
    print(f"Saved {len(cell_rows)} cells, {len(run_len)} runs, {run_len.sum():,} frames x {len(CHANNELS)} channels "
          f"to {CACHE_DIR}")


def load() -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """(X, cells, run_cell, run_start, run_len) from the cache."""
    z = np.load(CACHE_DIR / "labeled_cells.npz")
    cells = pd.read_csv(CACHE_DIR / "cells.csv", dtype={"mouse_id": str})
    return z["X"], cells, z["run_cell"], z["run_start"], z["run_len"]


def run_days(base_dir: Path = ROOT / "data") -> np.ndarray:
    """Recording day (1-3) of every run in the cache, in cache order (checked against the cached run lengths)."""
    cells = pd.read_csv(CACHE_DIR / "cells.csv", dtype={"mouse_id": str})
    run_len = np.load(CACHE_DIR / "labeled_cells.npz")["run_len"]
    days, lens = [], []
    for folder in sorted(p for p in base_dir.iterdir() if (p / "processed.npy").is_file()):
        proc = np.load(folder / "processed.npy")
        b = proc[proc["is_baseline"]]
        for _ in range((cells["mouse_id"] == folder.name.split("_")[0]).sum()):
            days += list(b["day"])
            lens += list(b["frame_end"] - b["frame_start"])
    assert len(lens) == len(run_len) and (np.array(lens) == run_len).all(), "cache does not match processed.npy"
    return np.array(days)


def eval_windows(run_cell: np.ndarray, run_start: np.ndarray, run_len: np.ndarray, cell_ids: np.ndarray,
                 max_per_cell: int | None = None, seed: int = 0, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Non-overlapping windows inside each run of the given cells: (window start offsets in X, cell index)."""
    rng = np.random.default_rng(seed)
    starts, owners = [], []
    for c in cell_ids:
        s = np.concatenate([run_start[r] + np.arange(0, run_len[r] - window + 1, window)
                            for r in np.where(run_cell == c)[0]])
        if max_per_cell is not None and len(s) > max_per_cell:
            s = np.sort(rng.choice(s, max_per_cell, replace=False))
        starts.append(s)
        owners.append(np.full(len(s), c))
    return np.concatenate(starts), np.concatenate(owners)


if __name__ == "__main__":
    build()
