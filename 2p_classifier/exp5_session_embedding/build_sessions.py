"""Experiment 5, phase 0: one input per labeled cell and recording day (session), the whole day, no windows.

Data: the 5 training mice in 2p_classifier/data/, the 179 labeled cells only (70 PV, 109 SST), baseline days only
(3 days x 30 runs per mouse). A session is the 30 baseline runs of one day, which are one contiguous block of suite2p's
concatenated trace. Nothing is mixed across days, and no information from other cells is used (no population channel,
no per-mouse statistics in the stored traces).

Channels, computed per cell from its own trace:
  spks  log1p(deconvolved spks / sigma), sigma = robust noise of Fc over the whole session   (Fc = F - neucoeff * Fneu)
  dff   (Fc - its 10th percentile) / sigma, the percentile taken per run (runs are separate acquisitions that drift)
  neu   (Fneu - its 10th percentile) / robust noise of Fneu over the session, percentile per run
Run starts are stored, so a loader can add a 0/1 run-start marker channel.

Scales (scales.csv), label-free, applied by the loader, not stored in X:
  global      per channel: the median per-session SD over all 537 sessions (one constant for every cell and mouse)
  <mouse id>  per channel: the median per-session SD over that mouse's sessions (optional variant)

Outputs (results/session_inputs/):
  sessions.npz   X (3, N) float32 [spks, dff, neu], all sessions concatenated;
                 run_session (R,), run_offset (R,): session index and offset of every run start inside its session
  sessions.csv   one row per session: session, cell, mouse_id, unit_id, cell_type, y (1 = SST), day, date,
                 start (offset in X), length (frames), n_runs, fs
  scales.csv     scope (global or mouse id), spks, dff, neu

Usage (from 2p_classifier/, any environment with numpy and pandas)
-----
    python exp5_session_embedding/build_sessions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path += [str(ROOT / "preproc"), str(ROOT / "utils")]
from compare_signals import load_labels  # noqa: E402
from signal_windows import robust_noise  # noqa: E402

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results" / "session_inputs"
CHANNELS = ("spks", "dff", "neu")


def session_channels(f: np.ndarray, fneu: np.ndarray, s: np.ndarray, bounds: np.ndarray, neucoeff: float):
    """One session of n cells, (n, T) each; bounds = run start offsets plus T. Returns spks, dff, neu (n, T)."""
    fc = f - neucoeff * fneu
    sig = robust_noise(fc)[:, None]
    sig_neu = robust_noise(fneu)[:, None]
    spks = np.log1p(np.maximum(s, 0) / sig)
    dff, neu = np.empty_like(fc), np.empty_like(fneu)
    for a, b in zip(bounds[:-1], bounds[1:]):
        dff[:, a:b] = (fc[:, a:b] - np.percentile(fc[:, a:b], 10, axis=1, keepdims=True)) / sig
        neu[:, a:b] = (fneu[:, a:b] - np.percentile(fneu[:, a:b], 10, axis=1, keepdims=True)) / sig_neu
    return spks, dff, neu


def build(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR) -> None:
    X_parts, rows, run_session, run_offset, sds = [], [], [], [], []
    offset, n_cells = 0, 0
    for folder in sorted(p for p in data_dir.iterdir() if (p / "processed.npy").is_file()):
        mouse = folder.name.split("_")[0]
        ops = np.load(folder / "ops.npy", allow_pickle=True).item()
        neucoeff, fs = float(ops.get("neucoeff", 0.7)), float(ops["fs"])
        labels = load_labels(folder)
        lab = np.array(sorted(labels))
        proc = np.load(folder / "processed.npy")
        base = proc[proc["is_baseline"]]
        F = np.load(folder / "F.npy", mmap_mode="r")
        Fneu = np.load(folder / "Fneu.npy", mmap_mode="r")
        spks = np.load(folder / "spks.npy", mmap_mode="r")
        for day in np.unique(base["day"]):
            r = np.sort(base[base["day"] == day], order="frame_start")
            assert (r["frame_start"][1:] == r["frame_end"][:-1]).all(), f"{mouse} day {day}: runs not contiguous"
            a, b = int(r["frame_start"][0]), int(r["frame_end"][-1])
            bounds = np.append(r["frame_start"] - a, b - a).astype(int)
            ch = session_channels(np.asarray(F[lab, a:b], np.float64), np.asarray(Fneu[lab, a:b], np.float64),
                                  np.asarray(spks[lab, a:b], np.float64), bounds, neucoeff)
            for j, u in enumerate(lab):
                x = np.stack([c[j] for c in ch]).astype(np.float32)
                sess = len(rows)
                rows.append({"session": sess, "cell": n_cells + j, "mouse_id": mouse, "unit_id": int(u),
                             "cell_type": labels[int(u)], "y": int(labels[int(u)] == "SST"), "day": int(day),
                             "date": str(r["date"][0]), "start": offset, "length": b - a, "n_runs": len(r), "fs": fs})
                X_parts.append(x)
                run_session += [sess] * len(r)
                run_offset += list(bounds[:-1])
                sds.append((mouse, *x.std(1)))
                offset += b - a
            print(f"[{folder.name}] day {day}: {len(lab)} cells x {b - a:,} frames ({len(r)} runs, "
                  f"{(b - a) / fs / 60:.1f} min)", flush=True)
        n_cells += len(lab)

    sd = pd.DataFrame(sds, columns=["mouse_id", *CHANNELS])
    scales = pd.concat([pd.DataFrame([{"scope": "global", **sd[list(CHANNELS)].median().to_dict()}]),
                        sd.groupby("mouse_id")[list(CHANNELS)].median().reset_index().rename(columns={"mouse_id": "scope"})],
                       ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "sessions.npz", X=np.concatenate(X_parts, axis=1), run_session=np.array(run_session),
             run_offset=np.array(run_offset))
    pd.DataFrame(rows).to_csv(out_dir / "sessions.csv", index=False)
    scales.to_csv(out_dir / "scales.csv", index=False)
    print(f"\nSaved {len(rows)} sessions ({n_cells} cells), {offset:,} frames x {len(CHANNELS)} channels, "
          f"{len(run_offset)} runs to {out_dir}")
    print(scales.round(3).to_string(index=False))


if __name__ == "__main__":
    build()
