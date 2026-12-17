"""Figures for the analysis, drawn with matplotlib and meant for print.

Terms:
    - The *bracket* is the interval ``[N_lo, N_up]`` that bounds the nonadditive fraction.
    - The *ladder* is the same model fitted at increasing maximum tree depths. Each depth
      is a *rung*, and a *rung difference* is the gain in held-out R2 from one rung to the
      next.

The figures:
    - :func:`plot_bracket` is the main one.
    - :func:`plot_rung_differences` and :func:`plot_ladder` show the ladder. They are drawn
      only when it was fitted (``max_ladder_depth >= 2``). Their bars describe one model
      family and are not shares of variance per interaction order.

Conventions:
    - Colors come from the Okabe-Ito palette, which stays distinguishable under color
      blindness. The order is fixed, from shallow rungs to deep ones.
    - Signed correlations use a two-color map with a neutral middle.
    - No figure has two y-axes.
"""
from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito, fixed order shallow -> deep rung
RUNG_COLORS = {
    "D1": "#0072B2",        # blue     - the depth-1 rung
    "D2": "#56B4E9",        # sky      - depth 2 over depth 1
    "D3": "#E69F00",        # orange   - depth 3 over depth 2
    "D_higher": "#D55E00",  # vermilion - the full model's gain over the deepest rung
}
RUNG_LABELS = {
    "D1": "D₁ depth 1",
    "D2": "D₂ depth 2 − 1",
    "D3": "D₃ depth 3 − 2",
    "D_higher": "D₊ full − deepest",
}

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
})


def _keys(result) -> List[str]:
    return [f"D{depth}" for depth in result.depths] + ["D_higher"]


def plot_bracket(analysis, ax=None):
    """Draw the bracket for the full feature set and, when it was run, for the reduced set
    that keeps one feature from each group of correlated features.

    What it draws:
        - the bracket ``[N_lo, N_up]`` as a bar, each end at the one-sided confidence level
        - the fold-mean lower bound ``N_lo_mean`` as a tick
        - the depth-1 reading ``N_1`` as a point

    ``N_1`` is not part of the bracket and can fall outside it.
    """
    rows = [("all features", analysis.result)]
    if analysis.result_declustered is not None:
        rows.append(("de-correlated", analysis.result_declustered))
    rows = [(label, result) for label, result in rows if result.r2_projection is not None]
    if not rows:
        raise ValueError("no bracket to draw: the run used --no-bracket")
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(6.4, 1.8 + 0.7 * len(rows)))
    for i, (label, result) in enumerate(rows):
        lower, upper, lower_mean = 100 * result.N_lo, 100 * result.N_up, 100 * result.N_lo_mean
        left = lower if np.isfinite(lower) else lower_mean     # too few folds for a margin
        ax.barh(i, upper - left, left=left, height=0.42, color="#56B4E9", edgecolor="#0072B2",
                label="bracket [N_lo, N_up]" if i == 0 else None)
        ax.plot([lower_mean, lower_mean], [i - 0.3, i + 0.3], color="#0072B2", lw=2,
                label="N_lo_mean (fold mean)" if i == 0 else None)
        if np.isfinite(result.N_1):
            ax.plot(100 * result.N_1, i, "o", color="#D55E00", ms=7,
                    label="N_1 (depth-1 reading)" if i == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _ in rows])
    depth1_readings = [100 * result.N_1 for _, result in rows if np.isfinite(result.N_1)]
    ax.set_xlim(min([0.0] + depth1_readings) - 2, 102)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("nonadditive share of the predictable variance, %")
    ax.set_title(f"{analysis.name}: held-out bracket  (R²_full = {analysis.result.R2_full:.2f})",
                 pad=24)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", alpha=0)
    if created:
        plt.tight_layout()
        return fig, ax
    return ax


def plot_rung_differences(analysis, ax=None):
    """Bar chart of the ladder's rung differences, the gains in held-out R2 from each depth to
    the next, with fold error bars. When the reduced feature set was run, its values are drawn
    on top. The bars describe one model family and are not shares of variance per interaction
    order.
    """
    result = analysis.ladder
    keys = _keys(result)
    vals = [result.D[k] for k in keys]
    errs = [result.D_std[k] for k in keys]
    positions = np.arange(len(keys))
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bar_width = 0.6 if analysis.ladder_declustered is None else 0.38
    ax.bar(
        positions if analysis.ladder_declustered is None else positions - bar_width / 2,
        vals,
        bar_width,
        yerr=errs,
        capsize=3,
        color=[RUNG_COLORS[k] for k in keys],
        edgecolor="white",
        linewidth=1.2,
        label="all features",
    )
    if analysis.ladder_declustered is not None:
        declustered = analysis.ladder_declustered
        dvals = [declustered.D[k] for k in keys]
        ax.bar(positions + bar_width/2, dvals, bar_width, color=[RUNG_COLORS[k] for k in keys],
               edgecolor="white", linewidth=1.2, alpha=0.45, hatch="//",
               label="de-correlated")
    for position, value, error in zip(positions, vals, errs):
        ax.text(
            position if analysis.ladder_declustered is None else position - bar_width / 2,
            value + (max(vals) * 0.02 + error),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels([RUNG_LABELS[k] for k in keys], rotation=12, ha="right")
    ax.set_ylabel("cross-validated ΔR²")
    ax.set_title(f"{analysis.name}: ladder rung differences  "
                 f"(R²_full = {result.bracket.R2_full:.2f})")
    if analysis.ladder_declustered is not None:
        ax.legend(frameon=False, fontsize=9)
    ax.set_ylim(bottom=min(0, min(vals) * 1.1))
    if created:
        plt.tight_layout()
        return fig, ax
    return ax


def plot_ladder(analysis, ax=None):
    """Held-out R2 against the maximum tree depth, one point per rung."""
    result = analysis.ladder
    depths = result.depths
    cumulative_r2 = [result.scores_by_depth[depth].r2_mean for depth in depths]
    cum_err = [result.scores_by_depth[depth].r2_std for depth in depths]
    x_values = list(depths) + [depths[-1] + 1]
    y_values = cumulative_r2 + [result.bracket.R2_full]
    yerr = cum_err + [result.bracket.full_scores.r2_std]
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.errorbar(x_values, y_values, yerr=yerr, marker="o", color="#0072B2", lw=2, capsize=3, ms=7)
    ax.axhline(result.bracket.R2_full, ls="--", color="#888", lw=1)
    ax.text(
        x_values[0], result.bracket.R2_full + 0.01, "unrestricted model", fontsize=8, color="#555"
    )
    ax.set_xticks(x_values)
    ax.set_xticklabels([str(depth) for depth in depths] + [f"≥{depths[-1]+1} (full)"])
    ax.set_xlabel("maximum tree depth of the rung")
    ax.set_ylabel("cumulative CV R²")
    ax.set_title(f"{analysis.name}: held-out R² along the ladder")
    if created:
        plt.tight_layout()
        return fig, ax
    return ax


def plot_correlation(analysis, ax=None):
    """Heat map of the correlations between features, with their sign."""
    coll = analysis.collinearity
    desc = analysis.features.descriptor_names or analysis.features.feature_names
    correlation = coll.corr.loc[desc, desc]
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(7.2, 6.2))
    image = ax.imshow(correlation.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(desc)))
    ax.set_yticks(range(len(desc)))
    ax.set_xticklabels(desc, rotation=90, fontsize=7)
    ax.set_yticklabels(desc, fontsize=7)
    ax.set_title(f"{analysis.name}: descriptor correlation "
                 f"(max|r|={coll.max_offdiag_abs_corr:.2f}, cond={coll.condition_number:.0e})")
    colorbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Spearman ρ")
    ax.grid(False)
    if created:
        plt.tight_layout()
        return fig, ax
    return ax


def plot_top_interactions(analysis, ax=None, top=10):
    """Bar chart of the pairs and triples of features with the largest H-statistic."""
    if analysis.interactions is None:
        return None
    pairwise = analysis.interactions.pairwise.head(top)
    threeway = analysis.interactions.threeway.head(top)
    created = ax is None
    if created:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    else:
        axes = ax
    labels_pw = [
        f"{pair_row.feature_i} × {pair_row.feature_j}" for _, pair_row in pairwise.iterrows()
    ]
    axes[0].barh(
        range(len(pairwise))[::-1], pairwise["H2"], color=RUNG_COLORS["D2"], edgecolor="white"
    )
    axes[0].set_yticks(range(len(pairwise))[::-1]); axes[0].set_yticklabels(labels_pw, fontsize=8)
    axes[0].set_xlabel("H² (pairwise)"); axes[0].set_title(f"{analysis.name}: top pairwise")
    if len(threeway):
        labels_tw = [
            f"{pair_row.feature_i} × {pair_row.feature_j} × {pair_row.feature_k}"
            for _, pair_row in threeway.iterrows()
        ]
        axes[1].barh(
            range(len(threeway))[::-1], threeway["H2"], color=RUNG_COLORS["D3"], edgecolor="white"
        )
        axes[1].set_yticks(range(len(threeway))[::-1])
        axes[1].set_yticklabels(labels_tw, fontsize=8)
    axes[1].set_xlabel("H² (three-way)"); axes[1].set_title(f"{analysis.name}: top three-way")
    if created:
        plt.tight_layout()
        return fig, axes
    return axes


def plot_perf_importance(analysis, ax=None, top=10):
    """Bar chart of the pairs and triples of features ranked by held-out gain in R2 (see
    :mod:`ordecomp.perf_importance`), with error bars from the fold-by-fold differences.
    """
    if analysis.perf is None:
        return None
    pairwise = analysis.perf.pairwise.head(top)
    threeway = analysis.perf.threeway.head(top)
    created = ax is None
    if created:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    else:
        axes = ax
    lbl_pw = [f"{pair_row.feature_i} × {pair_row.feature_j}" for _, pair_row in pairwise.iterrows()]
    axes[0].barh(range(len(pairwise))[::-1], pairwise["delta_R2"], xerr=pairwise["delta_R2_std"],
                 color=RUNG_COLORS["D2"], edgecolor="white", capsize=2)
    axes[0].set_yticks(range(len(pairwise))[::-1]); axes[0].set_yticklabels(lbl_pw, fontsize=8)
    axes[0].axvline(0, color="#999", lw=0.8)
    axes[0].set_xlabel("held-out ΔR²  (pair vs. additive)")
    axes[0].set_title(f"{analysis.name}: pairwise by performance")
    if len(threeway):
        lbl_tw = [
            f"{pair_row.feature_i} × {pair_row.feature_j} × {pair_row.feature_k}"
            for _, pair_row in threeway.iterrows()
        ]
        axes[1].barh(
            range(len(threeway))[::-1],
            threeway["delta_R2"],
            xerr=threeway["delta_R2_std"],
            color=RUNG_COLORS["D3"],
            edgecolor="white",
            capsize=2,
        )
        axes[1].set_yticks(range(len(threeway))[::-1]); axes[1].set_yticklabels(lbl_tw, fontsize=8)
        axes[1].axvline(0, color="#999", lw=0.8)
    axes[1].set_xlabel("held-out ΔR²  (pure 3-way)")
    axes[1].set_title(f"{analysis.name}: three-way by performance")
    if created:
        plt.tight_layout()
        return fig, axes
    return axes


def plot_panel(panel_df: pd.DataFrame, out_path: Optional[str] = None):
    """Draw the ladder for many datasets at once.

    ``panel_df`` has one row per dataset, with the columns ``target``, ``D1``, ``D2``, ``D3``
    and ``D_higher``.

    What it draws:
        - left: one stacked bar per dataset, with a segment for each rung difference. The
          datasets are sorted by the combined share of ``D3`` and ``D_higher``.
        - right: a histogram of that combined share, with its median marked.

    The segments describe one model family. They are not shares of variance per interaction
    order.

    The bars are for display only. A stacked bar cannot show a negative segment, so each rung
    difference is clipped at zero and divided by the sum of the clipped values. That is not
    ``D_k / R2_full``. The result keeps negative rung differences, because clipping them
    inflates the deeper rungs. Quote numbers from the result, not from these bars.
    """
    df = panel_df.copy()
    keys = ["D1", "D2", "D3", "D_higher"]
    # clipped and rescaled for display only; see the docstring
    total = df[keys].clip(lower=0).sum(axis=1).replace(0, np.nan)
    for k in keys:
        df[f"s_{k}"] = df[k].clip(lower=0) / total
    df["hi_share"] = df["s_D3"] + df["s_D_higher"]
    df = df.sort_values("hi_share").reset_index(drop=True)

    fig, (left_axis, right_axis) = plt.subplots(
        1, 2, figsize=(13.5, 8.5), gridspec_kw={"width_ratios": [2.3, 1]})

    y = np.arange(len(df))
    left = np.zeros(len(df))
    for k in keys:
        left_axis.barh(y, df[f"s_{k}"], left=left, color=RUNG_COLORS[k],
                 edgecolor="white", linewidth=0.8, label=RUNG_LABELS[k])
        left += df[f"s_{k}"].values
    left_axis.set_yticks(y); left_axis.set_yticklabels(df["target"], fontsize=7.5)
    left_axis.set_xlabel("rung difference over their sum (display only)")
    left_axis.set_xlim(0, 1)
    left_axis.set_title("Ladder readings across datasets (one model family)")
    left_axis.legend(
        frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.03), fontsize=9
    )
    left_axis.grid(axis="y", alpha=0)

    # histogram of the combined D3 and D_higher share
    higher_share = df["hi_share"].values * 100
    right_axis.hist(higher_share, bins=12, color=RUNG_COLORS["D3"], edgecolor="white", alpha=0.9)
    right_axis.axvline(np.median(higher_share), color="#333", ls="--", lw=1.5)
    right_axis.text(np.median(higher_share), right_axis.get_ylim()[1]*0.92,
             f" median {np.median(higher_share):.0f}%", fontsize=9, color="#333")
    # This is not `beyond_pairwise`, which divides by the nonadditive gain and not by the
    # sum of all rung differences.
    right_axis.set_xlabel("D₃+D₊ over the sum of rung differences, %")
    right_axis.set_ylabel("number of targets")
    right_axis.set_title("Distribution across targets")

    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def save_all(analysis, out_dir: str, name: str):
    """Save every figure that applies to ``analysis`` as ``<out_dir>/<name>_<figure>.png``. A
    figure that fails is reported and skipped.
    """
    os.makedirs(out_dir, exist_ok=True)
    figs = []
    if analysis.result.r2_projection is not None:
        figs.append((plot_bracket, "bracket"))
    ladder = getattr(analysis, "ladder", None)
    if ladder is not None and ladder.max_ladder_depth >= 2:   # these need the ladder
        figs += [(plot_rung_differences, "rung_differences"), (plot_ladder, "ladder")]
    figs.append((plot_correlation, "correlation"))
    for plot_function, base in figs:
        try:
            fig, _ = plot_function(analysis)
            fig.savefig(os.path.join(out_dir, f"{name}_{base}.png"), bbox_inches="tight")
            plt.close(fig)
        except Exception as e:
            print(f"  (figure {base} failed: {e})")
    if analysis.interactions is not None:
        try:
            fig, _ = plot_top_interactions(analysis)
            fig.savefig(os.path.join(out_dir, f"{name}_interactions.png"), bbox_inches="tight")
            plt.close(fig)
        except Exception as e:
            print(f"  (figure interactions failed: {e})")
    if getattr(analysis, "perf", None) is not None:
        try:
            fig, _ = plot_perf_importance(analysis)
            fig.savefig(os.path.join(out_dir, f"{name}_perf_interactions.png"),
                        bbox_inches="tight")
            plt.close(fig)
        except Exception as e:
            print(f"  (figure perf_interactions failed: {e})")
