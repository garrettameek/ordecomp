#!/usr/bin/env python3
"""Draw the explainer for docs/method.md, "The two arms": two fitted models to one bracket.

The figure shows the mechanism and nothing else. Two gradient-boosted models are fit on
the same folds, the full model and the additive depth-1 arm, and the full model is
projected onto an additive learner. The full model's held-out gain over its own
projection gives the lower end N_lo. The better of the two additive fits gives the upper
end N_up. The bracket positions on the bar are illustrative, not data, and the figure
prints no number, so docs/check_numbers.py has nothing to read here. Colors follow the
Okabe-Ito palette used in ordecomp.plots and in make_logo.py.

    python docs/images/make_method_figure.py            # writes next to this script
    python docs/images/make_method_figure.py --out DIR  # writes to DIR

Outputs: method_bracket.png (light backgrounds) and dark_method_bracket.png (dark
backgrounds), 1600 x 840 px with a transparent background, shown at 800 px in the docs.
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path

W_PX, H_PX, DPI = 1600, 840, 200
W, H = 100.0, 100.0 * H_PX / W_PX           # drawing units: x in [0, 100], y in [0, H]

BLUE, SKY, ORANGE, VERMILION = "#0072B2", "#56B4E9", "#E69F00", "#D55E00"
# The same additive-to-nonadditive gradient as the logo's bar.
CMAP = LinearSegmentedColormap.from_list(
    "ordecomp", [(0.00, BLUE), (0.40, SKY), (0.58, ORANGE), (1.00, VERMILION)])
N_LO, N_UP = 0.30, 0.65                      # illustrative, as in make_logo.py

THEMES = {
    "method_bracket": dict(ink="#14213D", soft="#55617A", fill="#F5F7FA", halo="#FFFFFF"),
    "dark_method_bracket": dict(ink="#F5F7FA", soft="#AAB4C5", fill="#1B2436", halo="#0D1117"),
}
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "dejavusans"

F_TITLE, F_BODY, F_NOTE, F_SYM = 10.0, 8.2, 7.8, 10.5


def box(ax, x, y, w, h, edge, theme, title, body):
    """A rounded box with a bold first line and a lighter second one, centered."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=theme["fill"], ec=edge, lw=1.3, zorder=2))
    ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=F_TITLE,
            fontweight="bold", color=theme["ink"], zorder=3)
    ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center", fontsize=F_BODY,
            color=theme["soft"], zorder=3, linespacing=1.25)


def arrow(ax, p, q, color, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=1.3, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0,
                                 zorder=1))


def glyph(ax, x, yc, h, arm, side, color, lw):
    """One bracket glyph: '[' for side=+1, ']' for side=-1."""
    verts = [
        (x + side * arm, yc + h / 2),
        (x, yc + h / 2),
        (x, yc - h / 2),
        (x + side * arm, yc - h / 2),
    ]
    ax.add_patch(PathPatch(Path(verts, [Path.MOVETO] + [Path.LINETO] * 3), fc="none", ec=color,
                           lw=lw, capstyle="round", joinstyle="round", zorder=5))


def draw(name: str, theme: dict, outdir: str) -> str:
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ink, soft = theme["ink"], theme["soft"]

    # ---- column heads: the three steps, in reading order ---------------------------------
    for x, label in ((15.0, "1.  fit on the same folds"), (49.0, "2.  score on held-out rows"),
                     (83.5, "3.  read the bracket")):
        ax.text(x, H - 3.0, label, ha="center", va="center", fontsize=F_BODY, color=soft,
                style="italic")

    # ---- left: the two arms, and the full model's additive projection ------------------
    box_x, box_width, box_height = 2.0, 26.0, 11.0
    y_full, y_proj, y_d1 = 33.0, 18.0, 3.0
    box(ax, box_x, y_full, box_width, box_height, VERMILION, theme, r"full model  $\hat{f}$",
        "trees of depth 8,\nfree to use interactions")
    box(ax, box_x, y_proj, box_width, box_height, SKY, theme,
        r"additive projection  $\tilde{f}$", "an additive fit to the\nfull model's predictions")
    box(ax, box_x, y_d1, box_width, box_height, BLUE, theme, "depth-1 arm",
        "single-split trees,\nadditive by construction")
    arrow(ax, (box_x + box_width / 2, y_full), (box_x + box_width / 2, y_proj + box_height), soft)

    # ---- middle: what is read off the held-out predictions -----------------------------
    model_x, model_width, model_height = 34.0, 26.0, 12.0
    y_gain, y_add = 25.5, 5.5
    box(ax, model_x, y_gain, model_width, model_height, VERMILION, theme,
        r"gain of $\hat{f}$ over $\tilde{f}$",
        "what the full model predicts\nbeyond its additive part")
    box(ax, model_x, y_add, model_width, model_height, BLUE, theme, r"best additive $R^2$",
        "the better of the depth-1 arm\nand the projection")
    right_edge = box_x + box_width
    arrow(ax, (right_edge, y_full + box_height / 2), (model_x, y_gain + model_height * 0.68),
          VERMILION)
    arrow(ax, (right_edge, y_proj + box_height * 0.70), (model_x, y_gain + model_height * 0.25),
          SKY)
    arrow(ax, (right_edge, y_proj + box_height * 0.30), (model_x, y_add + model_height * 0.75),
          SKY)
    arrow(ax, (right_edge, y_d1 + box_height / 2), (model_x, y_add + model_height * 0.32), BLUE)

    # ---- right: the bar from additive to nonadditive, with the two ends ----------------
    x0, x1, yc, h = 70.0, 97.0, 26.5, 3.8
    grad = np.linspace(0, 1, 256)[None, :]
    image = ax.imshow(grad, extent=(x0, x1, yc - h / 2, yc + h / 2), cmap=CMAP, aspect="auto",
                   zorder=3, interpolation="bicubic")
    image.set_clip_path(FancyBboxPatch((x0, yc - h / 2), x1 - x0, h,
                                    boxstyle="round,pad=0,rounding_size=1.0",
                                    transform=ax.transData))
    x_lower, x_upper = x0 + N_LO * (x1 - x0), x0 + N_UP * (x1 - x0)
    glyph_h = h * 2.3
    for x, side in ((x_lower, +1), (x_upper, -1)):
        glyph(ax, x, yc, glyph_h, 1.5, side, theme["halo"], 4.6)
        glyph(ax, x, yc, glyph_h, 1.5, side, ink, 2.3)
    y_names = yc + h * 1.55
    ax.text(x0, y_names, "additive", ha="left", va="center", fontsize=F_NOTE, color=soft)
    ax.text(x1, y_names, "nonadditive", ha="right", va="center", fontsize=F_NOTE, color=soft)
    ax.text((x_lower + x_upper) / 2, y_names, r"$N^*$", ha="center", va="center",
            fontsize=F_SYM, color=ink)

    # Each end is named where its arrow lands, the lower end above the bar and the upper end
    # below it, and a thin rule ties the name to its side of the bracket.
    column = (x0 + x1) / 2
    y_lo_title, y_lo_note, y_up_title, y_up_note = 44.5, 40.0, 13.0, 8.5
    ax.text(column, y_lo_title, r"lower end  $N_{\mathrm{lo}}$", ha="center", va="center",
            fontsize=F_TITLE, fontweight="bold", color=ink)
    ax.text(column, y_lo_note, "the gain, less a slack term\nand a confidence margin",
            ha="center", va="center", fontsize=F_NOTE, color=soft, linespacing=1.25)
    ax.text(column, y_up_title, r"upper end  $N_{\mathrm{up}}$", ha="center", va="center",
            fontsize=F_TITLE, fontweight="bold", color=ink)
    ax.text(column, y_up_note, "one minus the best additive $R^2$,\nitself less a confidence margin",
            ha="center", va="center", fontsize=F_NOTE, color=soft, linespacing=1.25)
    ax.plot([x_lower, x_lower], [yc + glyph_h / 2 + 0.6, y_lo_note - 2.6], color=soft, lw=0.9,
            zorder=1)
    ax.plot([x_upper, x_upper], [yc - glyph_h / 2 - 0.6, y_up_title + 1.8], color=soft, lw=0.9,
            zorder=1)
    arrow(ax, (model_x + model_width, y_gain + model_height / 2), (column - 11.0, y_lo_note),
          VERMILION, rad=-0.12)
    arrow(ax, (model_x + model_width, y_add + model_height / 2), (column - 12.0, y_up_note + 1.5),
          BLUE, rad=0.0)

    out = os.path.join(outdir, name + ".png")
    fig.savefig(out, dpi=DPI, transparent=True)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    options = parser.parse_args()
    os.makedirs(options.out, exist_ok=True)
    for name, theme in THEMES.items():
        print("wrote", draw(name, theme, options.out))


if __name__ == "__main__":
    main()
