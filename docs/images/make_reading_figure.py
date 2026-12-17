#!/usr/bin/env python3
"""Draw the figure for docs/usage.md, "Reading a result": one run's four numbers on one axis.

The run is the shipped example, examples/data/crop_yield.csv. Every value drawn is read
from examples/expected/crop_yield_summary.json, the file docs/check_numbers.py reads for
the same numbers in the text, so the figure and the page cannot drift apart without a
check failing. Rerun this script whenever that summary is regenerated.

    python docs/images/make_reading_figure.py            # writes next to this script
    python docs/images/make_reading_figure.py --out DIR  # writes to DIR

Outputs: reading_bracket.png and dark_reading_bracket.png, 1600 x 600 px, transparent.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import figure_style as fs

SUMMARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples",
                       "expected", "crop_yield_summary.json")
AXIS_MAX = 50.0  # percent; the axis is cut here so the four marks are legible


def draw(ax, theme, width, height, summary):
    ink, soft = theme["ink"], theme["soft"]
    bracket = summary["bracket"]
    n_lo, n_up = bracket["N_lo_pct"], bracket["N_up_pct"]
    n_lo_mean, n_1 = bracket["N_lo_mean_pct"], summary["N_1_pct"]

    x0, x1, yc, bar_h = 6.0, 94.0, 13.5, 3.2

    def at(percent):
        return x0 + (x1 - x0) * percent / AXIS_MAX

    # the axis as a pale track, and the bracket on it
    ax.add_patch(FancyBboxPatch((x0, yc - bar_h / 2), x1 - x0, bar_h, zorder=2, lw=0,
                                boxstyle="round,pad=0,rounding_size=1.0", fc=theme["rule"],
                                alpha=0.45))
    ax.add_patch(plt.Rectangle((at(n_lo), yc - bar_h / 2), at(n_up) - at(n_lo), bar_h,
                               fc=fs.BLUE, lw=0, zorder=3))
    for x, side in ((at(n_lo), +1), (at(n_up), -1)):
        for color, lw in ((theme["halo"], 4.6), (ink, 2.3)):
            ax.plot([x + side * 1.5, x, x, x + side * 1.5],
                    [yc + bar_h * 1.15, yc + bar_h * 1.15, yc - bar_h * 1.15, yc - bar_h * 1.15],
                    color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round",
                    zorder=5)

    # axis ticks
    for percent in range(0, int(AXIS_MAX) + 1, 10):
        ax.plot([at(percent)] * 2, [yc - bar_h * 1.75, yc - bar_h * 1.45], color=soft, lw=0.8)
        ax.text(at(percent), yc - bar_h * 2.3, f"{percent}%", ha="center", va="center",
                fontsize=fs.F_NOTE, color=soft)
    ax.text((x0 + x1) / 2, yc - bar_h * 3.4,
            "nonadditive share of the predictable variance (axis cut at 50%)",
            ha="center", va="center", fontsize=fs.F_NOTE, color=soft, style="italic")

    # the two ends, labeled above
    for x, name, value, note, ha, dx in (
            (at(n_lo), r"$N_{\mathrm{lo}}$", n_lo, "lower end: above zero,\nso nonadditivity is detected",
             "right", -1.0),
            (at(n_up), r"$N_{\mathrm{up}}$", n_up, "upper end: what the data\ncannot rule out", "left", 1.0)):
        ax.text(x + dx, yc + bar_h * 2.55, f"{name}  {value:.1f}%", ha=ha, va="center",
                fontsize=fs.F_TITLE, fontweight="bold", color=ink)
        ax.text(x + dx, yc + bar_h * 1.75, note, ha=ha, va="center", fontsize=fs.F_NOTE,
                color=soft, linespacing=1.2)

    # the two readings reported beside the bracket: marked on the bar, labeled in a row above
    y_text = yc + bar_h * 5.3
    for x, name, value, note, marker, x_text in (
            (at(n_lo_mean), r"$N_{\mathrm{lo,mean}}$", n_lo_mean,
             "the lower bound\nwithout its margin", "v", at(11.0)),
            (at(n_1), r"$N_1$", n_1, "depth-1 reading: reported beside\nthe bracket, not a point inside it",
             "D", at(22.0))):
        ax.plot([x], [yc], marker=marker, ms=7, mfc=theme["halo"], mec=ink, mew=1.2, zorder=6)
        ax.plot([x, x_text + 2.0], [yc + bar_h * 0.7, y_text - bar_h * 1.75], color=soft, lw=0.8,
                zorder=4)
        ax.text(x_text, y_text, f"{name}  {value:.1f}%", ha="left", va="center",
                fontsize=fs.F_TITLE, fontweight="bold", color=ink)
        ax.text(x_text, y_text - bar_h * 0.9, note, ha="left", va="center", fontsize=fs.F_NOTE,
                color=soft, linespacing=1.2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=fs.default_outdir())
    args = parser.parse_args()
    with open(SUMMARY) as handle:
        summary = json.load(handle)
    for path in fs.draw_both("reading_bracket", 600,
                             lambda ax, theme, w, h: draw(ax, theme, w, h, summary), args.out):
        print("wrote", path)


if __name__ == "__main__":
    main()
