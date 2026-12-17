"""FAST: a quick screen that ranks pairs of features by how strongly they interact.

From Lou, Caruana, Gehrke and Hooker, "Accurate intelligible models with pairwise
interactions" (KDD 2013), Section 4.

The steps:
    1) Fit an additive model, a sum of one-feature functions, and take its residuals
       ``R``: the response minus the prediction.
    2) For each pair of features ``(x_i, x_j)``, cut each of the two features once, at
       ``a`` and ``b``. The two cuts split the rows into four cells. Predict ``R`` by its
       mean in each cell::

                        x_i <= a     x_i > a
                      +------------+------------+
            x_j >  b  |  mean(R)   |  mean(R)   |
                      +------------+------------+
            x_j <= b  |  mean(R)   |  mean(R)   |
                      +------------+------------+

    3) Keep the pair of cuts that leaves the smallest residual sum of squares (RSS). The
       score of the feature pair is ``sum(R^2) - smallest RSS``.
    4) Rank the feature pairs by that score.

Why the score measures interaction: the additive model has already removed what one
feature at a time can explain. What a four-cell table still removes from the residuals
comes from the two features acting together.

Why it is fast: each feature is first grouped into ``n_bins`` holding equal numbers of
rows. Running totals over the grid of bins then score every pair of cuts. One feature
pair costs O(n + n_bins^2) and all of them O(p^2 (n + n_bins^2)), for ``n`` rows and ``p`` features.
:func:`ordecomp.performance_interaction_importance` uses the screen to shortlist pairs
before its slower held-out scan.

The limits:
    - The score is computed on the rows the additive model was fitted to, not on held-out
      rows.
    - It ranks pairs. It does not measure how much held-out signal a pair carries.
      ``perf_importance`` measures that.
    - It covers pairs only.
    - The bracket (``bracket.py``) does not use it.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


@dataclass
class FASTRanking:
    """Pairs of features ranked by the FAST score.

    ``pairwise`` has one row per pair, best first:
        - ``feature_i``, ``feature_j``
        - ``rss_reduction``: the score, in squared units of the response
        - ``rss_reduction_frac``: the score divided by ``residual_ss``. It is the fraction of
          the additive model's residual variance that the pair's best four-cell table explains.
        - ``cut_i``, ``cut_j``: the two cut values, in the units of each feature. Rows with
          ``x_i <= cut_i`` are below the cut.

    The other fields:
        - ``residual_ss``: the sum of squared residuals of the additive model
        - ``n_bins``: the number of bins asked for per feature
        - ``n``: the number of rows
        - ``additive_model_r2_insample``: R2 of the additive model on the scanned rows
    """
    pairwise: pd.DataFrame
    residual_ss: float
    n_bins: int
    n: int
    additive_model_r2_insample: float

    def top_pairs(self, n_top: int = 10) -> List[Tuple[str, str]]:
        head = self.pairwise.head(n_top)
        return [
            (pair_row.feature_i, pair_row.feature_j) for pair_row in head.itertuples(index=False)
        ]


def _bin_feature(values: np.ndarray, n_bins: int) -> Tuple[np.ndarray, np.ndarray]:
    """Group a feature's values into bins holding about equal numbers of rows.

    Returns (bin index per row, upper edge per bin). A value equal to an edge falls in the
    bin below it. Repeated edges are merged, so a feature with few distinct values gets fewer
    than ``n_bins``.
    """
    quantiles = np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)[1:-1])
    edges = np.unique(quantiles)
    bin_index = np.searchsorted(edges, values, side="left")       # x <= edge -> that bin
    uppers = np.concatenate([edges, [np.inf]])
    return bin_index.astype(np.intp), uppers


def _best_cuts(counts: np.ndarray, sums: np.ndarray,
               sums_of_squares: np.ndarray) -> Tuple[float, int, int]:
    """Find the pair of cuts with the smallest RSS for one pair of features.

    ``counts``, ``sums`` and ``sums_of_squares`` hold, for each cell of the grid of bins, the
    number of rows, the sum of their residuals and the sum of their squared residuals.

    Returns ``(min_rss, a, b)``. Rows with a bin index below ``a`` on feature i and below
    ``b`` on feature j form the lower-left cell.
    """
    # running totals with a leading row and column of zeros: P[a, b] sums the cells whose
    # bin indices are below a and below b
    def prefix(cell_values):
        padded = np.zeros((cell_values.shape[0] + 1, cell_values.shape[1] + 1))
        padded[1:, 1:] = cell_values.cumsum(axis=0).cumsum(axis=1)
        return padded
    prefix_count, prefix_sum, prefix_sumsq = prefix(counts), prefix(sums), prefix(sums_of_squares)
    n_bins_i, n_bins_j = counts.shape
    tot_c, tot_s, tot_q = (
        prefix_count[n_bins_i, n_bins_j],
        prefix_sum[n_bins_i, n_bins_j],
        prefix_sumsq[n_bins_i, n_bins_j],
    )
    cut_i = np.arange(1, n_bins_i)[:, None]                     # cut after bin a-1 on feature i
    cut_j = np.arange(1, n_bins_j)[None, :]
    # the four cells for every (a, b) at once
    c_ll, s_ll, q_ll = (
        prefix_count[cut_i, cut_j],
        prefix_sum[cut_i, cut_j],
        prefix_sumsq[cut_i, cut_j],
    )
    count_below_i, sum_below_i, sumsq_below_i = (
        prefix_count[cut_i, n_bins_j],
        prefix_sum[cut_i, n_bins_j],
        prefix_sumsq[cut_i, n_bins_j],
    )  # x_i below the cut, all j
    count_below_j, sum_below_j, sumsq_below_j = (
        prefix_count[n_bins_i, cut_j],
        prefix_sum[n_bins_i, cut_j],
        prefix_sumsq[n_bins_i, cut_j],
    )  # x_j below the cut, all i
    cells = (
        (c_ll, s_ll, q_ll),
        (count_below_i - c_ll, sum_below_i - s_ll, sumsq_below_i - q_ll),
        (count_below_j - c_ll, sum_below_j - s_ll, sumsq_below_j - q_ll),
        (
            tot_c - count_below_i - count_below_j + c_ll,
            tot_s - sum_below_i - sum_below_j + s_ll,
            tot_q - sumsq_below_i - sumsq_below_j + q_ll,
        ),
    )
    rss = np.zeros((n_bins_i - 1, n_bins_j - 1))
    for cell_count, cell_sum, cell_sumsq in cells:
        with np.errstate(divide="ignore", invalid="ignore"):
            cell_rss = np.where(
                cell_count > 0,
                cell_sumsq - cell_sum * cell_sum / np.where(cell_count > 0, cell_count, 1.0),
                0.0,
            )
        rss += cell_rss
    if rss.size == 0:
        return float(tot_q - tot_s * tot_s / max(tot_c, 1.0)), 0, 0
    k = int(np.argmin(rss))
    best_i, best_j = np.unravel_index(k, rss.shape)
    return float(rss[best_i, best_j]), int(best_i + 1), int(best_j + 1)


def _scan_pair(bin_i, bin_j, n_bins_i, n_bins_j, residuals, squared_residuals):
    counts = np.zeros((n_bins_i, n_bins_j))
    sums = np.zeros((n_bins_i, n_bins_j))
    sums_of_squares = np.zeros((n_bins_i, n_bins_j))
    np.add.at(counts, (bin_i, bin_j), 1.0)
    np.add.at(sums, (bin_i, bin_j), residuals)
    np.add.at(sums_of_squares, (bin_i, bin_j), squared_residuals)
    return _best_cuts(counts, sums, sums_of_squares)


def fast_interaction_ranking(
    X: pd.DataFrame,
    y: Sequence[float],
    additive_model=None,
    feature_names: Optional[Sequence[str]] = None,
    n_bins: int = 32,
    random_state: int = 0,
    n_jobs: int = 1,
) -> FASTRanking:
    """Rank every pair of features by the FAST screen of Lou et al. (2013).

    The module docstring describes the screen.

    Parameters
    ----------
    X
        Feature matrix.
    y
        Response, one value per row of ``X``.
    additive_model
        A fitted additive model with a ``predict`` method. By default a boosted
        model of depth-1 trees is fitted to all of ``(X, y)``. There are no folds, because
        the screen works on the fitted rows.
    feature_names
        Columns to scan. The default is all of them.
    n_bins
        Bins per feature. Every pair of bin edges is tried as a pair of cuts.
    random_state
        Seed of the default additive fit.
    n_jobs
        Pairs are scanned in parallel when this is not 1.

    Returns
    -------
    FASTRanking
    """
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(list(y), dtype=float)
    if len(X) != y.size:
        raise ValueError("X must be aligned row-for-row with y")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    if feature_names is None:
        feature_names = list(X.columns)
    feature_names = [feature for feature in feature_names if feature in X.columns]
    if len(feature_names) < 2:
        raise ValueError("need at least two features to scan pairs")

    if additive_model is None:
        from .boosting import _make_gbm
        additive_model = _make_gbm(1, random_state)
        additive_model.fit(X, y)
    pred = np.asarray(additive_model.predict(X), dtype=float)
    residual = y - pred
    residual = residual - residual.mean()
    squared_residual = residual * residual
    residual_ss = float(squared_residual.sum())
    ss_y = float(((y - y.mean()) ** 2).sum())
    r2_add = 1.0 - residual_ss / ss_y if ss_y > 0 else float("nan")

    bins = {}
    for feature in feature_names:
        bin_index, uppers = _bin_feature(X[feature].to_numpy(dtype=float), n_bins)
        bins[feature] = (bin_index, uppers)

    pairs = list(combinations(feature_names, 2))
    out = Parallel(n_jobs=n_jobs)(
        delayed(_scan_pair)(
            bins[feature_i][0],
            bins[feature_j][0],
            len(bins[feature_i][1]),
            len(bins[feature_j][1]),
            residual,
            squared_residual,
        )
        for feature_i, feature_j in pairs
    )
    rows = []
    for (feature_i, feature_j), (rss, cut_bin_i, cut_bin_j) in zip(pairs, out):
        reduction = residual_ss - rss
        cut_i = bins[feature_i][1][cut_bin_i - 1] if cut_bin_i > 0 else float("nan")
        cut_j = bins[feature_j][1][cut_bin_j - 1] if cut_bin_j > 0 else float("nan")
        rows.append(
            (
                feature_i,
                feature_j,
                reduction,
                reduction / residual_ss if residual_ss > 0 else float("nan"),
                cut_i,
                cut_j,
            )
        )
    pairwise = (pd.DataFrame(rows, columns=["feature_i", "feature_j", "rss_reduction",
                                            "rss_reduction_frac", "cut_i", "cut_j"])
                .sort_values("rss_reduction", ascending=False).reset_index(drop=True))
    return FASTRanking(pairwise=pairwise, residual_ss=residual_ss, n_bins=n_bins,
                       n=int(y.size), additive_model_r2_insample=float(r2_add))
