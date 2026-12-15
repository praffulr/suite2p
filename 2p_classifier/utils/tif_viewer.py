"""Simple TIF browser: page through TIF files (and frames of multi-page stacks) with contrast control.

Usage
-----
    python utils/tif_viewer.py [PATH]

PATH can be a .tif file or a folder (searched recursively). Defaults to the `data` folder.

Keys
----
    right / left    next / previous file
    up / down       next / previous frame (multi-page stacks)
    c               cycle channel for RGB images (all -> R -> G -> B)
    r               reset contrast
    q               quit

Sliders set the display range as low / high percentiles of the current frame. Hovering shows the
pixel value in the toolbar.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider
from PIL import Image

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data"
CHANNELS = ("all", "R", "G", "B")


def find_tifs(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in (".tif", ".tiff"))


class TifViewer:
    def __init__(self, files: List[Path], root: Path):
        self.files = files
        self.root = root
        self.file_idx = 0
        self.frame_idx = 0
        self.channel = 0

        self.fig, self.ax = plt.subplots(figsize=(11, 7.5))
        self.fig.subplots_adjust(bottom=0.16)
        ax_lo = self.fig.add_axes([0.15, 0.06, 0.7, 0.025])
        ax_hi = self.fig.add_axes([0.15, 0.025, 0.7, 0.025])
        self.s_lo = Slider(ax_lo, "low %", 0.0, 50.0, valinit=0.5)
        self.s_hi = Slider(ax_hi, "high %", 50.0, 100.0, valinit=99.5)
        self.s_lo.on_changed(lambda _: self.draw())
        self.s_hi.on_changed(lambda _: self.draw())
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        self.im = None
        self.load_file()

    # ------------------------------------------------------------------ io
    def load_file(self) -> None:
        self.image = Image.open(self.files[self.file_idx])
        self.n_frames = getattr(self.image, "n_frames", 1)
        self.frame_idx = min(self.frame_idx, self.n_frames - 1)
        self.load_frame()

    def load_frame(self) -> None:
        self.image.seek(self.frame_idx)
        self.raw = np.array(self.image)
        self.draw(new_image=True)

    # ------------------------------------------------------------- display
    def _display_array(self) -> np.ndarray:
        a = self.raw.astype(np.float32)
        is_rgb = a.ndim == 3 and a.shape[-1] in (3, 4)
        if is_rgb:
            a = a[..., :3]
            if self.channel > 0:
                a = a[..., self.channel - 1]
        lo, hi = np.percentile(a, [self.s_lo.val, self.s_hi.val])
        return np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)

    def draw(self, new_image: bool = False) -> None:
        disp = self._display_array()
        if self.im is None or new_image:
            self.ax.clear()
            self.im = self.ax.imshow(disp, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            self.ax.format_coord = self._format_coord
        else:
            self.im.set_data(disp)

        path = self.files[self.file_idx]
        try:
            rel = path.relative_to(self.root)
        except ValueError:
            rel = path
        is_rgb = self.raw.ndim == 3 and self.raw.shape[-1] in (3, 4)
        info = [f"[{self.file_idx + 1}/{len(self.files)}] {rel}",
                f"shape {self.raw.shape}  {self.raw.dtype}  range {self.raw.min()}–{self.raw.max()}"]
        if self.n_frames > 1:
            info[1] += f"  frame {self.frame_idx + 1}/{self.n_frames}"
        if is_rgb:
            info[1] += f"  channel {CHANNELS[self.channel]}"
        self.ax.set_title("\n".join(info), fontsize=9)
        self.ax.set_axis_off()
        self.fig.canvas.draw_idle()

    def _format_coord(self, x: float, y: float) -> str:
        col, row = int(round(x)), int(round(y))
        if 0 <= row < self.raw.shape[0] and 0 <= col < self.raw.shape[1]:
            return f"x={col}, y={row}, value={self.raw[row, col]}"
        return f"x={col}, y={row}"

    # -------------------------------------------------------------- events
    def on_key(self, event) -> None:
        if event.key == "right":
            self.file_idx = (self.file_idx + 1) % len(self.files)
            self.load_file()
        elif event.key == "left":
            self.file_idx = (self.file_idx - 1) % len(self.files)
            self.load_file()
        elif event.key == "up" and self.n_frames > 1:
            self.frame_idx = (self.frame_idx + 1) % self.n_frames
            self.load_frame()
        elif event.key == "down" and self.n_frames > 1:
            self.frame_idx = (self.frame_idx - 1) % self.n_frames
            self.load_frame()
        elif event.key == "c":
            self.channel = (self.channel + 1) % len(CHANNELS)
            self.draw(new_image=True)
        elif event.key == "r":
            self.s_lo.reset()
            self.s_hi.reset()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default=str(DEFAULT_PATH), help="TIF file or folder")
    args = parser.parse_args()

    path = Path(args.path).expanduser().resolve()
    files = find_tifs(path)
    if not files:
        raise SystemExit(f"No .tif files found under {path}")
    print(f"{len(files)} TIF files under {path}")
    TifViewer(files, path if path.is_dir() else path.parent)
    plt.show()


if __name__ == "__main__":
    main()
