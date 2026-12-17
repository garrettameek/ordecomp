#!/usr/bin/env python3
"""Draw the three figures of docs/background.md.

constraint_trees     which trees an interaction constraint allows
distillation_flow    the additive projection as a model fitted to another model's predictions
corrected_interval   the naive and the Nadeau-Bengio corrected margin under a mean of fold scores

The first two are diagrams. The third draws ten made-up fold scores, so its positions are
illustrative, but the ratio of its two margins is computed from the default
cross-validation (N_SPLITS folds, N_REPEATS repeats) and the bracket's confidence level,
which docs/check_numbers.py checks against the package for the same numbers in the text.

    python docs/images/make_background_figures.py            # writes next to this script
    python docs/images/make_background_figures.py --out DIR  # writes to DIR

Outputs, each with a dark_ twin, transparent and 1600 px wide: constraint_trees.png,
distillation_flow.png, corrected_interval.png.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy.stats import t as student_t

import figure_style as fs

N_SPLITS, N_REPEATS, LEVEL = 5, 2, 0.95  # the defaults of nonadditivity_bracket
# ten made-up held-out scores, one per fold
FOLD_SCORES = [0.612, 0.655, 0.580, 0.690, 0.634, 0.601, 0.668, 0.572, 0.648, 0.640]


def draw_trees(ax, theme, width, height):
    ink, soft = theme["ink"], theme["soft"]

    def tree(x_center, labels, edge, title, note):
        nodes = {0: (x_center, 27.0), 1: (x_center - 9.0, 17.0), 2: (x_center + 9.0, 17.0)}
        for parent, child in ((0, 1), (0, 2)):
            ax.plot([nodes[parent][0], nodes[child][0]], [nodes[parent][1], nodes[child][1]],
                    color=soft, lw=1.1, zorder=1)
        for key in (1, 2):
            for dx in (-3.6, 3.6):
                ax.plot([nodes[key][0], nodes[key][0] + dx], [nodes[key][1], nodes[key][1] - 7.0],
                        color=soft, lw=1.1, zorder=1)
        for key, (x, y) in nodes.items():
            ax.add_patch(FancyBboxPatch((x - 5.5, y - 2.4), 11.0, 4.8, zorder=2, lw=1.3,
                                        boxstyle="round,pad=0,rounding_size=1.0",
                                        fc=theme["fill"], ec=edge))
            ax.text(x, y, labels[key], ha="center", va="center", fontsize=fs.F_BODY, color=ink,
                    zorder=3)
        ax.text(x_center, 34.0, title, ha="center", va="center", fontsize=fs.F_TITLE,
                fontweight="bold", color=ink)
        ax.text(x_center, 5.0, note, ha="center", va="center", fontsize=fs.F_NOTE, color=soft,
                linespacing=1.25)

    tree(26.0, ["split on $x_0$", "split on $x_0$", "split on $x_0$"], fs.BLUE,
         "allowed under [[0], [1]]", "every split on a path reads the same feature,\nso the tree is a function of $x_0$ alone")
    tree(74.0, ["split on $x_0$", "split on $x_1$", "split on $x_0$"], fs.VERMILION,
         "blocked under [[0], [1]]", "one path reads $x_0$ and then $x_1$: an interaction.\nIt needs the group [[0, 1]]")


def draw_flow(ax, theme, width, height):
    soft = theme["soft"]
    y, box_w, box_h = 4.5, 27.0, 11.5
    xs = (2.0, 36.5, 71.0)
    fs.box(ax, xs[0], y, box_w, box_h, fs.VERMILION, theme, r"full model  $\hat{f}$",
           "fit to the response,\non the training rows")
    fs.box(ax, xs[1], y, box_w, box_h, soft, theme, "its predictions",
           "on every row: read from the\nfeatures, never the response")
    fs.box(ax, xs[2], y, box_w, box_h, fs.SKY, theme, r"additive projection  $\tilde{f}$",
           "an additive learner fit\nto those predictions")
    for left in xs[:2]:
        fs.arrow(ax, (left + box_w + 0.8, y + box_h / 2), (left + box_w + 6.7, y + box_h / 2), soft)


def draw_interval(ax, theme, width, height):
    ink, soft = theme["ink"], theme["soft"]
    scores = np.asarray(FOLD_SCORES)
    n_folds = N_SPLITS * N_REPEATS
    ratio = 1.0 / (N_SPLITS - 1)                       # test rows over training rows in a fold
    quantile = student_t.ppf(LEVEL, n_folds - 1)
    spread = scores.std(ddof=1)
    naive = quantile * math.sqrt(1.0 / n_folds) * spread
    corrected = quantile * math.sqrt(1.0 / n_folds + ratio) * spread
    mean = scores.mean()

    lo = min(scores.min(), mean - corrected) - 0.012
    hi = scores.max() + 0.012
    x0, x1 = 30.0, 96.0

    def at(value):
        return x0 + (x1 - x0) * (value - lo) / (hi - lo)

    y_dots, y_naive, y_corr = 26.0, 16.5, 8.0
    ax.plot([at(lo), at(hi)], [y_dots, y_dots], color=theme["rule"], lw=1.0, zorder=1)
    ax.plot([at(s) for s in scores], [y_dots] * len(scores), ls="", marker="o", ms=6.5,
            mfc=fs.SKY, mec=theme["halo"], mew=1.0, zorder=3)
    ax.plot([at(mean)] * 2, [y_corr - 3.0, y_dots + 3.0], color=ink, lw=1.2, ls=(0, (4, 3)),
            zorder=2)
    ax.text(at(mean), y_dots + 4.6, "mean of the fold scores", ha="center", va="center",
            fontsize=fs.F_NOTE, color=soft)
    ax.text(2.0, y_dots, "ten fold scores", ha="left", va="center", fontsize=fs.F_TITLE,
            fontweight="bold", color=ink)

    for y, margin, color, title, note in (
            (y_naive, naive, fs.ORANGE, "naive margin", "treats the folds as independent"),
            (y_corr, corrected, fs.BLUE, "corrected margin", "allows for shared training rows")):
        ax.plot([at(mean - margin), at(mean)], [y, y], color=color, lw=5.0,
                solid_capstyle="butt", zorder=3)
        ax.plot([at(mean - margin)] * 2, [y - 1.6, y + 1.6], color=color, lw=2.2, zorder=3)
        ax.text(2.0, y + 1.1, title, ha="left", va="center", fontsize=fs.F_TITLE,
                fontweight="bold", color=ink)
        ax.text(2.0, y - 1.9, note, ha="left", va="center", fontsize=fs.F_NOTE, color=soft)
    ax.text(at(mean - corrected), y_corr - 3.6, "lower confidence bound", ha="center",
            va="center", fontsize=fs.F_NOTE, color=soft)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=fs.default_outdir())
    args = parser.parse_args()
    for stem, height_px, draw in (("constraint_trees", 620, draw_trees),
                                  ("distillation_flow", 330, draw_flow),
                                  ("corrected_interval", 560, draw_interval)):
        for path in fs.draw_both(stem, height_px, draw, args.out):
            print("wrote", path)


if __name__ == "__main__":
    main()
