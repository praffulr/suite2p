"""Small SVG toolkit for the architecture diagrams in plots/ (drawio-like palette, as in the exp3 InceptionTime
diagram). Used by exp1_architecture_diagram.py and proposal_diagram.py.

    d = Diagram(1700, 800)
    d.box(x, y, w, h, "inc", ["Title", "line", ("muted line", "m")])
    d.arrow((x1, y1), (x2, y2));  d.save(path, png=True)
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

FONT = "Helvetica, Arial, sans-serif"
PALETTE = dict(inp=("#dae8fc", "#6c8ebf"), inc=("#ffe6cc", "#d79b00"), add=("#d5e8d4", "#82b366"),
               down=("#fff2cc", "#d6b656"), tok=("#f5f5f5", "#666666"), tr=("#b1ddf0", "#10739e"),
               pool=("#e1d5e7", "#9673a6"), out=("#f8cecc", "#b85450"), panel=("#fafafa", "#bbbbbb"),
               frozen=("#eeeeee", "#888888"))
DASH = ' stroke-dasharray="6 4"'


class Diagram:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.items = [f'<rect width="{w}" height="{h}" fill="#ffffff"/>']

    def text(self, x, y, s, size=12, anchor="start", color="#222", weight="normal", italic=False):
        it = ' font-style="italic"' if italic else ""
        self.items.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" text-anchor="{anchor}" '
                          f'fill="{color}" font-weight="{weight}"{it}>{escape(s)}</text>')

    def title(self, bold: str, rest: str = ""):
        self.items.append(f'<text x="20" y="32" font-family="{FONT}" font-size="16" fill="#222"><tspan '
                          f'font-weight="bold">{escape(bold)}</tspan><tspan font-size="14.5">{escape(rest)}</tspan></text>')

    def box(self, x, y, w, h, kind, lines, size=12, dashed=False):
        fill, stroke = PALETTE[kind]
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" '
                          f'stroke-width="1.2"{DASH if dashed else ""}/>')
        lh = size * 1.3
        y0 = y + h / 2 - (len(lines) - 1) * lh / 2 + size * 0.35
        for i, ln in enumerate(lines):
            s, st = (ln, "b" if i == 0 else "n") if isinstance(ln, str) else ln
            self.text(x + w / 2, y0 + i * lh, s, size - (0.5 if st == "m" else 0), "middle",
                      "#777" if st == "m" else "#222", "bold" if st == "b" else "normal")

    def group(self, x, y, w, h, label):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="none" stroke="#999"{DASH}/>')
        self.text(x + 8, y + 16, label, 11, color="#666")

    def panel(self, x, y, w, h, title):
        f, s = PALETTE["panel"]
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{f}" stroke="{s}"/>')
        self.text(x + 14, y + 24, title, 12.5, weight="bold")

    def line(self, *pts, color="#333", dashed=False):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        self.items.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.3"{DASH if dashed else ""}/>')

    def arrow(self, *pts, color="#333", dashed=False):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        mk = "ah" if color == "#333" else "ahg"
        self.items.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.3"{DASH if dashed else ""} '
                          f'marker-end="url(#{mk})"/>')

    def chain(self, boxes, y):
        """Arrows between consecutive (x, w) boxes at height y."""
        for (x1, w1), (x2, _) in zip(boxes, boxes[1:]):
            self.arrow((x1 + w1, y), (x2, y))

    def lines(self, x, y, rows, size=11, color="#333", step=17):
        for i, s in enumerate(rows):
            self.text(x, y + i * step, s, size, color=color)

    def svg(self) -> str:
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}"><defs>'
                '<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker>'
                '<marker id="ahg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#82b366"/></marker></defs>')
        return head + "\n".join(self.items) + "</svg>"

    def save(self, path: Path, png: bool = False) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.svg())
        if png:
            render_png(path, path.with_suffix(".png"), self.w, self.h)


def render_png(svg_path: Path, png_path: Path, w: int, h: int) -> bool:
    exe = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
    if exe is None:
        return False
    with tempfile.TemporaryDirectory(dir=Path.home()) as tmp:          # snap chromium can't read /tmp
        page, shot = Path(tmp) / "d.html", Path(tmp) / "d.png"
        page.write_text(f'<html><body style="margin:0">{svg_path.read_text()}</body></html>')
        subprocess.run([exe, "--headless", "--disable-gpu", "--no-sandbox", f"--window-size={w},{h}",
                        "--hide-scrollbars", f"--screenshot={shot}", page.as_uri()], capture_output=True, timeout=120)
        if shot.exists():
            shutil.copy(shot, png_path)
            return True
    return False
