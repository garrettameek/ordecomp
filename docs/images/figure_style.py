"""Shared look for the explainer figures under docs/images/.

The colors, fonts and the light and dark themes are the ones make_method_figure.py
uses, collected here so the later figures match it. Every figure is drawn twice, for
light and for dark page backgrounds, on a transparent canvas 1600 px wide that the docs
show at 800 px.
"""
from __future__ import annotations

import os
from typing import Callable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

W_PX, DPI = 1600, 200

# Okabe-Ito colors, as in ordecomp.plots, make_logo.py and make_method_figure.py.
BLUE, SKY, ORANGE, VERMILION = "#0072B2", "#56B4E9", "#E69F00", "#D55E00"
# The additive-to-nonadditive gradient of the logo's bar.
CMAP = LinearSegmentedColormap.from_list(
    "ordecomp", [(0.00, BLUE), (0.40, SKY), (0.58, ORANGE), (1.00, VERMILION)])

THEMES = {
    "": dict(ink="#14213D", soft="#55617A", fill="#F5F7FA", halo="#FFFFFF", rule="#C5CCD8"),
    "dark_": dict(ink="#F5F7FA", soft="#AAB4C5", fill="#1B2436", halo="#0D1117", rule="#3A465C"),
}

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "dejavusans"

F_TITLE, F_BODY, F_NOTE, F_SYM = 10.0, 8.2, 7.8, 10.5


def draw_both(stem: str, height_px: int, draw: Callable, outdir: str) -> List[str]:
    """Call ``draw(ax, theme, width, height)`` once per theme and save ``<stem>.png`` and
    ``dark_<stem>.png``. The axes span x in [0, 100] and y in [0, height], in equal units."""
    width, height = 100.0, 100.0 * height_px / W_PX
    written = []
    for prefix, theme in THEMES.items():
        fig = plt.figure(figsize=(W_PX / DPI, height_px / DPI), dpi=DPI)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis("off")
        draw(ax, theme, width, height)
        path = os.path.join(outdir, f"{prefix}{stem}.png")
        fig.savefig(path, dpi=DPI, transparent=True)
        plt.close(fig)
        written.append(path)
    return written


def box(ax, x, y, w, h, edge, theme, title, body=None):
    """A rounded box with a bold first line and, optionally, a lighter second one."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=theme["fill"], ec=edge, lw=1.3, zorder=2))
    if body is None:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=F_TITLE,
                fontweight="bold", color=theme["ink"], zorder=3)
        return
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=F_TITLE,
            fontweight="bold", color=theme["ink"], zorder=3)
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=F_BODY,
            color=theme["soft"], zorder=3, linespacing=1.25)


def arrow(ax, start, end, color, rad=0.0, lw=1.4):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, lw=lw,
                                 color=color, connectionstyle=f"arc3,rad={rad}", zorder=4,
                                 shrinkA=0, shrinkB=0))


def default_outdir() -> str:
    return os.path.dirname(os.path.abspath(__file__))
