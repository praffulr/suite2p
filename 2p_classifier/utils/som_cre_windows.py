"""SOM-Cre recordings as signal windows for the exp2 / exp3 networks (external test).

Same channels and normalization as utils/signal_windows.py (run_channels, mouse_scale), on the familiar-environment
baseline runs used by classifier/test_som_cre.py. Spikes are re-deconvolved (the SOM recordings have none).
2311 is recorded at 7.74 Hz (2 planes): F and Fneu are linearly upsampled x2 to 15.49 Hz before deconvolution, so a
256-frame window spans the same 16.5 s as in training.

Cache: results/signal_windows/som_cre_tau<tau>.npz (X before the per-mouse scale), som_cre_cells_tau<tau>.csv,
som_cre_scales_tau<tau>.csv (each SOM mouse's own scale and the 5 training mice's scales).
load_som(tau, scaling): within_mouse = the SOM mouse's own scale; training_reference = mean of the training mice.

Usage (base env):  python utils/som_cre_windows.py --tau 0.7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path += [str(ROOT / "utils"), str(ROOT / "classifier")]
from signal_windows import CACHE_DIR, CLIP, mouse_scale, run_channels, training_scales  # noqa: E402

SOM_DIR = Path("/media/pravuri/HDD Classifier DG1/SOM/SOM_longterm/First20dPeriod")
FS_TARGET = 15.49


def upsample2(x: np.ndarray) -> np.ndarray:
    out = np.empty((x.shape[0], 2 * x.shape[1]), x.dtype)
    out[:, ::2] = x
    out[:, 1:-1:2] = 0.5 * (x[:, :-1] + x[:, 1:])
    out[:, -1] = x[:, -1]
    return out


def recording(rec_dir: Path, tau: float):
    from test_som_cre import baseline_dates, deconvolve
    mouse = "SOM" + rec_dir.name.split("_")[-3]
    dates = baseline_dates(next(rec_dir.glob("*Protocoll.xlsx")))
    planes = sorted(rec_dir.glob("suite2p/plane*"))
    ops = np.load(planes[0] / "ops.npy", allow_pickle=True).item()
    neucoeff, fs = float(ops.get("neucoeff", 0.7)), float(ops["fs"])
    up = int(round(FS_TARGET / fs))
    assert up in (1, 2), fs
    stems = [Path(str(f).replace("\\", "/")).stem for f in ops["filelist"]]
    bounds = np.concatenate([[0], np.cumsum(ops["nframes_per_folder"])])
    runs = [i for i, s in enumerate(stems) if s.split("_")[0] in dates]
    slices = [slice(int(bounds[i]), int(bounds[i + 1])) for i in runs]
    offsets = np.concatenate([[0], np.cumsum([(sl.stop - sl.start) * up for sl in slices])])
    rs = (lambda x: upsample2(x)) if up == 2 else (lambda x: x)

    F, Fneu, spks, iscell, plane, uip = [], [], [], [], [], []
    for k, p in enumerate(planes):
        f = np.concatenate([rs(np.asarray(np.load(p / "F.npy", mmap_mode="r")[:, sl], np.float32)) for sl in slices], 1)
        fn = np.concatenate([rs(np.asarray(np.load(p / "Fneu.npy", mmap_mode="r")[:, sl], np.float32)) for sl in slices], 1)
        F.append(f)
        Fneu.append(fn)
        spks.append(deconvolve(f, fn, dict(ops, fs=fs * up), tau))
        isc = np.load(p / "iscell.npy")
        iscell.append(isc)
        plane.append(np.full(len(isc), k))
        uip.append(np.arange(len(isc)))
    F, Fneu, spks = (np.concatenate(x).astype(np.float64) for x in (F, Fneu, spks))
    iscell, plane, uip = (np.concatenate(x) for x in (iscell, plane, uip))
    cells = np.where(iscell[:, 0] > 0.5)[0]
    noncells = np.where(iscell[:, 0] <= 0.5)[0]

    run_data, sds = [], []
    for a, b in zip(offsets[:-1], offsets[1:]):
        sp, dff, neu, pop = run_channels(F[cells, a:b], Fneu[cells, a:b], spks[cells, a:b], spks[noncells, a:b], neucoeff)
        sds.append(np.stack([sp.std(1), dff.std(1), neu.std(1)]))
        run_data.append((sp, dff, pop, neu))
    scale = mouse_scale(sds)
    print(f"[{mouse}] fs {fs:.2f} -> x{up}, {len(cells)} cells, {len(noncells)} non-cells, {len(runs)} runs, "
          f"scale spks {scale[0]:.3f} dff {scale[1]:.3f} neu {scale[2]:.3f}", flush=True)
    cell_rows = [{"mouse_id": mouse, "unit_id": int(u), "plane": int(plane[u]), "unit_in_plane": int(uip[u]),
                  "cell_type": "SST", "y": 1} for u in cells]
    return mouse, cell_rows, run_data, scale


def build(tau: float) -> None:
    X_parts, run_cell, run_len, cell_rows, scales = [], [], [], [], []
    for rec in sorted(SOM_DIR.glob("*_DG_data")):
        mouse, rows, run_data, scale = recording(rec, tau)
        base = len(cell_rows)
        cell_rows += rows
        scales.append({"set": "SOM-Cre", "mouse_id": mouse, **dict(zip(("spks", "dff", "neu"), scale))})
        for j in range(len(rows)):
            for sp, dff, pop, neu in run_data:
                X_parts.append(np.stack([sp[j], dff[j], pop, neu[j]]).astype(np.float32))
                run_cell.append(base + j)
                run_len.append(sp.shape[1])
    tr = training_scales().assign(set="training")
    print(tr.round(3).to_string(index=False))
    run_len = np.array(run_len)
    np.savez(CACHE_DIR / f"som_cre_tau{tau:g}.npz", X=np.concatenate(X_parts, 1), run_cell=np.array(run_cell),
             run_start=np.concatenate([[0], np.cumsum(run_len)[:-1]]), run_len=run_len)
    pd.DataFrame(cell_rows).to_csv(CACHE_DIR / f"som_cre_cells_tau{tau:g}.csv", index=False)
    pd.concat([pd.DataFrame(scales), tr], ignore_index=True).to_csv(CACHE_DIR / f"som_cre_scales_tau{tau:g}.csv", index=False)
    print(f"Saved {len(cell_rows)} SOM-Cre cells, {len(run_len)} runs, {run_len.sum():,} frames")


# 2311 is excluded from all validations (decision 2026-11-24): it is the only SOM-Cre mouse recorded at 7.74 Hz
# (2 planes; upsampled x2 here), and its per-plane iscell.npy is uncurated (the curated list is suite2p/combined/).
# The cache still contains it; pass exclude=() to load it.
EXCLUDE_MICE = ("SOM2311",)


def load_som(tau: float, scaling: str, exclude=EXCLUDE_MICE):
    z = np.load(CACHE_DIR / f"som_cre_tau{tau:g}.npz")
    cells = pd.read_csv(CACHE_DIR / f"som_cre_cells_tau{tau:g}.csv", dtype={"mouse_id": str})
    sc = pd.read_csv(CACHE_DIR / f"som_cre_scales_tau{tau:g}.csv", dtype={"mouse_id": str})
    X, run_cell, run_start, run_len = z["X"], z["run_cell"], z["run_start"], z["run_len"]
    keep_cell = ~cells["mouse_id"].isin(exclude).values
    if keep_cell.all():
        X = X.copy()
    else:
        new_id = np.cumsum(keep_cell) - 1
        runs = np.where(keep_cell[run_cell])[0]
        X = np.concatenate([X[:, run_start[r]:run_start[r] + run_len[r]] for r in runs], 1)
        run_cell, run_len = new_id[run_cell[runs]], run_len[runs]
        run_start = np.concatenate([[0], np.cumsum(run_len)[:-1]])
        cells = cells[keep_cell].reset_index(drop=True)
    som = sc[sc["set"] == "SOM-Cre"].set_index("mouse_id")[["spks", "dff", "neu"]]
    ref = sc[sc["set"] == "training"][["spks", "dff", "neu"]].mean().values
    for m in cells["mouse_id"].unique():
        s = som.loc[m].values if scaling == "within_mouse" else ref
        for r in np.where(cells["mouse_id"].values[run_cell] == m)[0]:
            X[[0, 1, 3], run_start[r]:run_start[r] + run_len[r]] /= s[:, None]
    return np.clip(X, -CLIP, CLIP), cells, run_cell, run_start, run_len


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tau", type=float, default=0.7)
    build(p.parse_args().tau)
