#!/usr/bin/env python3
"""Draw the figure for docs/method.md, "The noise ceiling": what a ceiling below 1 removes.

The response variance is one bar. The best additive fit explains part of it. At the
default ceiling of 1 all the rest may be nonadditive signal. A defended ceiling marks the
part no model can explain, and the upper end is then read against the bar up to the
ceiling. The positions are illustrative, not data, and the figure prints no number, so
docs/check_numbers.py has nothing to read here.

    python docs/images/make_ceiling_figure.py            # writes next to this script
    python docs/images/make_ceiling_figure.py --out DIR  # writes to DIR

Outputs: noise_ceiling.png and dark_noise_ceiling.png, 1600 x 640 px, transparent.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

import figure_style as fs

A_LO, CEILING = 0.46, 0.74  # illustrative shares of Var(y)


def draw(ax, theme, width, height):
    ink, soft = theme["ink"], theme["soft"]
    x0, x1, bar_h = 23.0, 97.0, 6.4

    def at(share):
        return x0 + (x1 - x0) * share

    def segment(y, start, stop, color, label, text_color, alpha=1.0, hatch=None):
        ax.add_patch(plt.Rectangle((at(start), y - bar_h / 2), at(stop) - at(start), bar_h,
                                   fc=color, ec=theme["halo"], lw=1.5, alpha=alpha, hatch=hatch,
                                   zorder=2))
        ax.text((at(start) + at(stop)) / 2, y, label, ha="center", va="center",
                fontsize=fs.F_BODY, color=text_color, zorder=3, linespacing=1.2)

    rows = ((28.0, 1.0, "ceiling of 1", "the default,\nalways valid"),
            (12.0, CEILING, "a defended ceiling", "an upper bound on the\nexplainable share"))
    for y, ceiling, title, note in rows:
        ax.text(2.0, y + 1.3, title, ha="left", va="center", fontsize=fs.F_TITLE,
                fontweight="bold", color=ink)
        ax.text(2.0, y - 2.0, note, ha="left", va="center", fontsize=fs.F_NOTE, color=soft,
                linespacing=1.2)
        segment(y, 0.0, A_LO, fs.BLUE, "explained by the\nbest additive fit", "#FFFFFF")
        segment(y, A_LO, ceiling, fs.ORANGE, "may be\nnonadditive", "#14213D")
        if ceiling < 1.0:
            segment(y, ceiling, 1.0, theme["rule"], "noise: beyond\nany model", ink, alpha=0.55)
            ax.plot([at(ceiling)] * 2, [y - bar_h * 0.8, y + bar_h * 0.8], color=ink, lw=2.0,
                    zorder=4)
            ax.text(at(ceiling), y + bar_h * 1.05, r"$R^2_{\mathrm{ceiling}}$", ha="center",
                    va="center", fontsize=fs.F_SYM, color=ink)
        # the upper end: the orange part as a share of the bar up to the ceiling
        y_brace = y - bar_h * 0.78
        ax.annotate("", xy=(at(0.0), y_brace), xytext=(at(ceiling), y_brace),
                    arrowprops=dict(arrowstyle="|-|", color=soft, lw=0.9, mutation_scale=3))
        ax.text(at(ceiling / 2), y_brace - 1.5,
                r"$N_{\mathrm{up}}$ is the orange part as a share of this span",
                ha="center", va="center", fontsize=fs.F_NOTE, color=soft)

    ax.text((x0 + x1) / 2, height - 2.6, r"the response variance $\mathrm{Var}(y)$, as one bar",
            ha="center", va="center", fontsize=fs.F_BODY, color=soft, style="italic")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=fs.default_outdir())
    args = parser.parse_args()
    for path in fs.draw_both("noise_ceiling", 640, draw, args.out):
        print("wrote", path)


if __name__ == "__main__":
    main()
