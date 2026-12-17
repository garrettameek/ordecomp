#!/usr/bin/env python3
"""Draw the ordecomp logo (light and dark variants) and the docs favicon with matplotlib.

The mark is the bracket [N_lo, N_up] on the nonadditive fraction N*: a 0-to-1 bar
colored from additive (blue) to nonadditive (vermilion), with the two bounds drawn as
bracket glyphs and N* floating over the span they enclose. No point marker is drawn,
because the bracket is two one-sided bounds, not an interval around an estimate. The
bound positions are illustrative, not data. Colors follow the Okabe-Ito palette used
in ordecomp.plots.

    python docs/images/make_logo.py            # writes next to this script and to docs/_static
    python docs/images/make_logo.py --out DIR  # writes everything to DIR

Outputs next to this script: logo_transparent.{png,svg} (light backgrounds) and
dark_logo_transparent.{png,svg} (dark backgrounds), 1254 x 1254 px, transparent.
Outputs in docs/_static: logo_light.png and logo_dark.png (480 px copies for the furo
sidebar), favicon.png (256 px) and favicon.ico (16 to 256 px), the mark alone on a
navy tile so it reads on light and dark browser chrome alike.
The wordmark uses Poppins when installed and falls back to DejaVu Sans; the SVGs
store text as outlines, so they render the same everywhere.
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path
from PIL import Image

SIZE = 1254                     # px, square canvas
DPI = 200
POINTS_PER_PIXEL = 72 / DPI                   # points per pixel at this DPI

# Illustrative bracket, as fractions of the 0-to-1 bar.
N_LO, N_UP = 0.30, 0.65

# Okabe-Ito blue -> sky blue -> orange -> vermilion: additive at 0, nonadditive at 1.
# Blue and orange are near-complementary, so any interpolation passes through a neutral;
# the close inner stops keep that band short.
GRADIENT = [(0.00, "#0072B2"), (0.40, "#56B4E9"), (0.58, "#E69F00"), (1.00, "#D55E00")]
CMAP = LinearSegmentedColormap.from_list("ordecomp", GRADIENT)

# halo: a thin outline behind each bracket glyph, clipped to the bar, so the glyph stays
# crisp where it crosses the gradient. The color is the background each variant is for.
THEMES = {
    "logo_transparent": dict(ink="#14213D", tagline="#0072B2", halo="#FFFFFF"),
    "dark_logo_transparent": dict(ink="#F5F7FA", tagline="#56B4E9", halo="#0D1117"),
}
STATIC_COPIES = {"logo_transparent": "logo_light.png", "dark_logo_transparent": "logo_dark.png"}
STATIC_PX = 480                 # furo sidebar copies
TILE = "#14213D"                # favicon tile; the light-theme ink
TILE_INK = "#F5F7FA"            # favicon glyphs; the dark-theme ink
ICON_LO, ICON_UP = 0.22, 0.78   # favicon bracket positions: wider apart than the logo's, so the
                                # glyphs stay two glyphs rather than one box at 16 and 32 px

# Mark geometry in pixels. x positions are absolute; y positions are relative to the
# bar's vertical center, which the stacking step chooses.
BAR_X0, BAR_X1 = 235, 1019
BAR_H = 64
BRACKET_H = 190                 # glyph height, centered on the bar
BRACKET_ARM = 44                # horizontal arms of the glyph
BRACKET_LW = 17                 # stroke, px
HALO_LW = 7                     # extra px of halo on each side
END_LABEL_PT = 30               # the 0 and 1 beside the bar ends
END_LABEL_GAP = 62              # px from the bar end to the digit's center
BOUND_LABEL_PT = 32             # N_lo and N_up under the glyphs
BOUND_LABEL_GAP = 34            # px between the glyph bottom and the label top
STAR_LABEL_PT = 40              # N* over the span
STAR_LABEL_GAP = 30             # px between the label bottom and the glyph top
WORDMARK_PT = 56
TAGLINE_PT = 24
STACK_GAP = 110                 # px between the mark block, the wordmark and the tagline
MATH_STROKE_PT = 0.8            # outline in the text color: heavier Computer Modern math


def wordmark_font(weight: str) -> dict:
    names = {font.name for font in font_manager.fontManager.ttflist}
    family = "Poppins" if "Poppins" in names else "DejaVu Sans"
    return dict(family=family, weight=weight)


def new_canvas(size: int = SIZE):
    fig = plt.figure(figsize=(size / DPI, size / DPI), dpi=DPI)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, size)
    ax.set_ylim(size, 0)                        # 1 data unit = 1 px, origin top left
    ax.axis("off")
    return fig, ax


def ink_rows(paint) -> tuple[int, int]:
    """Top and bottom pixel rows actually inked by paint(ax), on an empty canvas."""
    fig, ax = new_canvas()
    paint(ax)
    fig.canvas.draw()
    alpha = np.asarray(fig.canvas.buffer_rgba())[..., 3]
    plt.close(fig)
    rows = np.where(alpha.max(axis=1) > 0)[0]
    return int(rows.min()), int(rows.max())


def math_weight(ink):
    """Computer Modern math has no bold variant in mathtext; a thin same-color outline thickens it."""
    return [patheffects.withStroke(linewidth=MATH_STROKE_PT, foreground=ink)]


def bar_x(fraction: float, x0: float = BAR_X0, x1: float = BAR_X1) -> float:
    return x0 + fraction * (x1 - x0)


def paint_bar(ax, x0, x1, yc, h, n=256, zorder=1):
    """The 0-to-1 gradient as thin vector slices clipped to a rounded bar (no raster in the SVG).

    Returns the clip patch so other marks can be confined to the bar.
    """
    r = h / 2
    clip = FancyBboxPatch((x0, yc - r), x1 - x0, h, boxstyle=f"round,pad=0,rounding_size={r}",
                          facecolor="none", edgecolor="none")
    ax.add_patch(clip)
    w = (x1 - x0) / n
    for i in range(n):
        slice_ = Rectangle((x0 + i * w, yc - r), w * 1.03, h, facecolor=CMAP((i + 0.5) / n),
                           edgecolor="none", antialiased=False, zorder=zorder)
        slice_.set_clip_path(clip)
        ax.add_patch(slice_)
    return clip


def paint_glyph(ax, x, yc, h, arm, lw_px, color, side, zorder, clip=None):
    """One bracket glyph as a stroked path: '[' for side=+1, ']' for side=-1."""
    verts = [
        (x + side * arm, yc - h / 2),
        (x, yc - h / 2),
        (x, yc + h / 2),
        (x + side * arm, yc + h / 2),
    ]
    path = Path(verts, [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO])
    patch = PathPatch(path, facecolor="none", edgecolor=color, lw=lw_px * POINTS_PER_PIXEL,
                      capstyle="round", joinstyle="round", zorder=zorder)
    if clip is not None:
        patch.set_clip_path(clip)
    ax.add_patch(patch)


def paint_brackets(ax, yc, ink, halo, bar_clip, positions=(N_LO, N_UP), x0=BAR_X0, x1=BAR_X1,
                   h=BRACKET_H, arm=BRACKET_ARM, lw=BRACKET_LW, halo_lw=HALO_LW):
    for frac, side in zip(positions, (+1, -1)):
        x = bar_x(frac, x0, x1)
        if halo is not None:
            paint_glyph(ax, x, yc, h, arm, lw + 2 * halo_lw, halo, side, zorder=2, clip=bar_clip)
        paint_glyph(ax, x, yc, h, arm, lw, ink, side, zorder=3)


def paint_mark(ax, theme, yc):
    """Bar, bracket glyphs and the four labels, with the bar centered on row yc."""
    ink = theme["ink"]
    bar = paint_bar(ax, BAR_X0, BAR_X1, yc, BAR_H)
    paint_brackets(ax, yc, ink, theme["halo"], bar)
    for x, digit in ((BAR_X0 - END_LABEL_GAP, "$0$"), (BAR_X1 + END_LABEL_GAP, "$1$")):
        ax.text(x, yc, digit, ha="center", va="center", fontsize=END_LABEL_PT, color=ink,
                path_effects=math_weight(ink))
    y_bound = yc + BRACKET_H / 2 + BOUND_LABEL_GAP
    for frac, label in ((N_LO, r"$N_{\mathrm{lo}}$"), (N_UP, r"$N_{\mathrm{up}}$")):
        ax.text(bar_x(frac), y_bound, label, ha="center", va="top", fontsize=BOUND_LABEL_PT,
                color=ink, path_effects=math_weight(ink))
    ax.text(
        bar_x((N_LO + N_UP) / 2),
        yc - BRACKET_H / 2 - STAR_LABEL_GAP,
        r"$N^{*}$",
        ha="center",
        va="bottom",
        fontsize=STAR_LABEL_PT,
        color=ink,
        path_effects=math_weight(ink),
    )


def paint_wordmark(ax, ink, y):
    ax.text(SIZE / 2, y, "ordecomp", ha="center", va="center", fontsize=WORDMARK_PT,
            color=ink, **wordmark_font("bold"))


def paint_tagline(ax, color, y):
    ax.text(SIZE / 2, y, "bounds on nonadditivity", ha="center", va="center",
            fontsize=TAGLINE_PT, color=color, **wordmark_font("medium"))


def stack_positions(theme) -> list[float]:
    """Anchor rows for the mark, wordmark and tagline that center the stack with equal gaps.

    Each block is painted at a probe row, its inked extent measured, and the anchor
    shifted so the inked tops land where the stack wants them. Measuring instead of
    trusting font metrics keeps the gaps equal whichever font the wordmark falls back to.
    """
    blocks = [lambda ax, y: paint_mark(ax, theme, y),
              lambda ax, y: paint_wordmark(ax, theme["ink"], y),
              lambda ax, y: paint_tagline(ax, theme["tagline"], y)]
    probe = SIZE / 2
    extents = [ink_rows(lambda ax, b=b: b(ax, probe)) for b in blocks]
    heights = [bottom - top for top, bottom in extents]
    y = (SIZE - (sum(heights) + STACK_GAP * (len(blocks) - 1))) / 2
    anchors = []
    for (top, _), h in zip(extents, heights):
        anchors.append(probe + (y - top))
        y += h + STACK_GAP
    return anchors


def draw_logo(name: str, theme: dict, outdir: str) -> str:
    plt.rcParams.update({"mathtext.fontset": "cm", "svg.fonttype": "path"})
    y_mark, y_word, y_tag = stack_positions(theme)
    fig, ax = new_canvas()
    paint_mark(ax, theme, y_mark)
    paint_wordmark(ax, theme["ink"], y_word)
    paint_tagline(ax, theme["tagline"], y_tag)
    for extension in ("png", "svg"):
        fig.savefig(os.path.join(outdir, f"{name}.{extension}"), dpi=DPI, transparent=True)
    plt.close(fig)
    return os.path.join(outdir, f"{name}.png")


def write_static_copy(logo_png: str, dest: str) -> None:
    with Image.open(logo_png) as image:
        image.convert("RGBA").resize((STATIC_PX, STATIC_PX), Image.LANCZOS).save(dest)


def draw_favicon(static_dir: str) -> None:
    """The mark alone, on a rounded navy tile, rendered at 512 px and downsampled."""
    size = 512
    fig, ax = new_canvas(size)
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            size,
            size,
            boxstyle=f"round,pad=0,rounding_size={0.22 * size}",
            facecolor=TILE,
            edgecolor="none",
            zorder=0,
        )
    )
    x0, x1, yc = 0.10 * size, 0.90 * size, 0.5 * size
    bar = paint_bar(ax, x0, x1, yc, 0.20 * size)
    paint_brackets(ax, yc, TILE_INK, None, bar, positions=(ICON_LO, ICON_UP), x0=x0, x1=x1,
                   h=0.60 * size, arm=0.075 * size, lw=0.08 * size)
    master = os.path.join(static_dir, "favicon.png")
    fig.savefig(master, dpi=DPI, transparent=True)
    plt.close(fig)
    with Image.open(master) as image:
        image = image.convert("RGBA")
        image.resize((256, 256), Image.LANCZOS).save(master)
        image.save(os.path.join(static_dir, "favicon.ico"), format="ICO",
                sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        default=None,
        help="write every output here instead of docs/images and docs/_static",
    )
    options = parser.parse_args()
    images_dir = options.out or here
    static_dir = options.out or os.path.normpath(os.path.join(here, "..", "_static"))
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(static_dir, exist_ok=True)
    for name, theme in THEMES.items():
        png_path = draw_logo(name, theme, images_dir)
        print(f"wrote {os.path.join(images_dir, name)}.png/.svg")
        copy = os.path.join(static_dir, STATIC_COPIES[name])
        write_static_copy(png_path, copy)
        print(f"wrote {copy} ({STATIC_PX} px)")
    draw_favicon(static_dir)
    print(f"wrote {os.path.join(static_dir, 'favicon.png')} and favicon.ico")


if __name__ == "__main__":
    main()
