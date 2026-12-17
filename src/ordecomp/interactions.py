"""Which features interact, by Friedman's H-statistic.

The tables also report Omega: the same interaction as a share of the response variance.

The bracket (``bracket.py``) says how much nonadditive signal a dataset holds. This module
says which features carry it. Neither statistic here feeds the bracket, and neither splits
the variance into parts.

Partial dependence. The partial dependence (PD) of a fitted model on a set of features is
its average prediction when those features are set to chosen values and all other
features keep their observed values. ``PD_j`` is a curve over feature ``j`` and ``PD_jk``
a surface over the pair. Every PD here is shifted to have mean zero.

The interaction part of a pair is what the surface holds beyond the two curves::

    R_jk = PD_jk - PD_j - PD_k

For three features it is ``R_jkl = PD_jkl - PD_jk - PD_jl - PD_kl + PD_j + PD_k + PD_l``.

Two statistics share that numerator and differ in what they divide by:
    - ``H2_jk = sum(R_jk^2) / sum(PD_jk^2)``, the square of Friedman's H-statistic. It is
      the fraction of the pair's own joint effect that is not additive.
    - ``V_jk = mean(R_jk^2)``, in squared units of the response, and
      ``Omega_jk = V_jk / Var(y)``. Omega is the share of the response variance that the
      model assigns to the pair's interaction.

How to read H2:
    - It says nothing about how large the pair's effect is.
    - It can exceed 1. That happens when the joint surface is nearly flat, which is common
      for a weakly interacting pair.
    - Use it only to rank pairs. Do not compare its size with anything measured against
      the response.

How to read Omega:
    - It is on the same scale as the held-out ``delta_R2`` of ``perf_importance``. Omega is
      read off the fitted model, and ``delta_R2`` is checked on held-out rows.
    - Omega minus ``delta_R2`` for a pair estimates how much Omega overstates, through
      overfitting and through predictions where there is no data.
    - It needs ``y``. Without ``y``, Omega is NaN and only H2 and V are reported.

A limit of both. A PD sets the chosen features to values that the other features may
never occur with. When features are strongly correlated, part of the surface lies where
there is no data, and whatever the model predicts there is counted as interaction (Hooker;
Apley & Zhu). A different denominator does not fix that. A conditional method such as
accumulated local effects (ALE) does.

A PD is estimated from two samples of rows:
    - the *anchors*: the points where the curve or surface is evaluated
    - the *background*: the rows that are averaged over

One PD costs ``n_anchor * n_background`` predictions. More anchors make the ranking more
stable, and ``background_size`` lets the anchor count grow without the background growing
with it. Set ``n_anchor_draws > 1`` to repeat the estimate on fresh samples, and check
``H2_rank_sd`` before calling any one pair the strongest.

Three-feature statistics are computed only for triples of the features with the largest
H2 totals over pairs. That keeps the cost down, and a three-way interaction usually
involves features that also interact in pairs.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


def _subsample(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    if n <= size:
        return np.arange(n)
    return rng.choice(n, size=size, replace=False)


class _PDCache:
    """Partial dependence of ``model`` at a set of anchor rows, averaged over a set of
    background rows and shifted to mean zero. With no ``background_rows`` the anchors serve as
    the background. Each result is stored by its set of features, so it is computed once.
    """

    def __init__(self, model, X: pd.DataFrame, anchor_rows: np.ndarray,
                 background_rows: Optional[np.ndarray] = None):
        self.model = model
        self.cols = list(X.columns)
        values = X.to_numpy(dtype=float)
        self.Xa = values[anchor_rows]                      # (ma, p) anchors
        # (mb, p) background
        self.Xb = values[background_rows] if background_rows is not None else self.Xa
        self.ma = self.Xa.shape[0]
        self.mb = self.Xb.shape[0]
        self._cache: Dict[Tuple[int, ...], np.ndarray] = {}

    def _predict(self, arr: np.ndarray) -> np.ndarray:
        # wrap in a DataFrame so models fit on named columns don't warn
        return self.model.predict(pd.DataFrame(arr, columns=self.cols))

    def pd(self, feature_indices: Tuple[int, ...]) -> np.ndarray:
        key = tuple(sorted(feature_indices))
        if key in self._cache:
            return self._cache[key]
        n_anchor, n_background = self.ma, self.mb
        # Vectorized partial dependence: build one (ma*mb, p) matrix whose row
        # i*mb + j is background row j with the `feature_indices` columns overwritten by
        # anchor i's values. Predict once, reshape to (anchors, background) and
        # average over the background. One predict call per PD instead of ma.
        tiled = np.tile(self.Xb, (n_anchor, 1))
        for column in key:
            tiled[:, column] = np.repeat(self.Xa[:, column], n_background)
        preds = self._predict(tiled).reshape(n_anchor, n_background)
        out = preds.mean(axis=1)
        out = out - out.mean()          # center
        self._cache[key] = out
        return out


@dataclass
class InteractionRanking:
    """Pairs and triples of features ranked by H2. Returned by :func:`h_statistic_ranking`.

    The fields:
        - ``pairwise``: one row per pair, with ``feature_i``, ``feature_j``, ``H2``, ``V``,
          ``Omega``, their ``*_sd`` columns, ``H2_rank_mean`` and ``H2_rank_sd``
        - ``threeway``: the same for triples, with ``feature_k`` and without the rank columns
        - ``anchor_size``, ``background_size``: the rows in the anchor and background samples
        - ``n_anchor_draws``: the number of draws averaged
        - ``n_features_scanned``: the number of features scanned
        - ``var_y``: variance of the response, NaN when ``y`` was not passed
    """
    pairwise: pd.DataFrame
    threeway: pd.DataFrame
    anchor_size: int
    n_features_scanned: int
    background_size: int = 0
    n_anchor_draws: int = 1
    var_y: float = float("nan")


def _one_draw(model, X, feature_columns, anchor_rows, background_rows, var_y,
              top_features_for_triples, max_triples,
              fixed_top_cols: Optional[List[int]] = None):
    """H2, V and Omega for every pair and for the chosen triples, from one sample of anchors."""
    cache = _PDCache(model, X, anchor_rows, background_rows)

    def stats(num_terms: List[np.ndarray], joint: np.ndarray):
        num = np.sum(num_terms, axis=0)
        sum_squares = float(np.sum(num ** 2))
        denom = float(np.sum(joint ** 2))
        h2 = 0.0 if denom <= 1e-12 else sum_squares / denom
        variance = sum_squares / num.size                       # num is centered -> this is Var(R)
        omega = variance / var_y if np.isfinite(var_y) and var_y > 0 else float("nan")
        return h2, variance, omega

    pd_single = {column: cache.pd((column,)) for column in feature_columns}

    pw_rows = []
    for column_a, column_b in combinations(feature_columns, 2):
        pd_ab = cache.pd((column_a, column_b))
        h2, variance, omega_share = stats(
            [pd_ab, -pd_single[column_a], -pd_single[column_b]], pd_ab
        )
        pw_rows.append((X.columns[column_a], X.columns[column_b], h2, variance, omega_share))
    pairwise = pd.DataFrame(pw_rows,
                            columns=["feature_i", "feature_j", "H2", "V", "Omega"])

    # triples are formed from the features with the largest H2 totals over pairs
    if fixed_top_cols is not None:
        top_cols = list(fixed_top_cols)
    else:
        name_to_col = {column: i for i, column in enumerate(X.columns)}
        part: Dict[str, float] = {}
        for _, pair_row in pairwise.iterrows():
            part[pair_row.feature_i] = part.get(pair_row.feature_i, 0.0) + pair_row.H2
            part[pair_row.feature_j] = part.get(pair_row.feature_j, 0.0) + pair_row.H2
        top_feats = [feature for feature, _ in sorted(part.items(), key=lambda item: item[1],
                                          reverse=True)][:top_features_for_triples]
        top_cols = [name_to_col[feature] for feature in top_feats]

    tw_rows = []
    for column_a, column_b, column_c in list(combinations(top_cols, 3))[:max_triples]:
        pd_abc = cache.pd((column_a, column_b, column_c))
        pd_ab, pd_ac, pd_bc = (
            cache.pd((column_a, column_b)),
            cache.pd((column_a, column_c)),
            cache.pd((column_b, column_c)),
        )
        h2, variance, omega_share = stats(
            [
                pd_abc,
                -pd_ab,
                -pd_ac,
                -pd_bc,
                pd_single[column_a],
                pd_single[column_b],
                pd_single[column_c],
            ],
            pd_abc,
        )
        tw_rows.append(
            (
                X.columns[column_a],
                X.columns[column_b],
                X.columns[column_c],
                h2,
                variance,
                omega_share,
            )
        )
    threeway = pd.DataFrame(
        tw_rows, columns=["feature_i", "feature_j", "feature_k", "H2", "V", "Omega"])

    return pairwise, threeway, top_cols


def _aggregate(draws: List[pd.DataFrame], keys: List[str],
               with_rank: bool = False) -> pd.DataFrame:
    """Mean and standard deviation of H2, V and Omega over the anchor draws. With
    ``with_rank``, also the mean and standard deviation of each pair's H2 rank.
    """
    if len(draws) == 1:
        out = draws[0].copy()
        for statistic in ("H2", "V", "Omega"):
            out[statistic + "_sd"] = np.nan
        if with_rank:
            out["H2_rank_mean"] = out["H2"].rank(ascending=False)
            out["H2_rank_sd"] = np.nan
        return out
    long = pd.concat(
        [draw.assign(_draw=i, _rank=draw["H2"].rank(ascending=False))
         for i, draw in enumerate(draws)],
        ignore_index=True)
    grouped = long.groupby(keys, sort=False)
    out = grouped.agg(H2=("H2", "mean"), H2_sd=("H2", "std"),
                V=("V", "mean"), V_sd=("V", "std"),
                Omega=("Omega", "mean"), Omega_sd=("Omega", "std"),
                H2_rank_mean=("_rank", "mean"),
                H2_rank_sd=("_rank", "std")).reset_index()
    if not with_rank:
        out = out.drop(columns=["H2_rank_mean", "H2_rank_sd"])
    return out


def h_statistic_ranking(
    model,
    X: pd.DataFrame,
    feature_names: Optional[Sequence[str]] = None,
    anchor_size: int = 200,
    background_size: Optional[int] = None,
    y: Optional[np.ndarray] = None,
    n_anchor_draws: int = 1,
    n_jobs: int = 1,
    top_features_for_triples: int = 8,
    max_triples: int = 60,
    random_state: int = 0,
) -> InteractionRanking:
    """Rank pairs and triples of features by H2 and by Omega, read off a fitted ``model``.

    The module docstring defines both statistics. Only ``feature_names`` are scanned, and the
    default is every column. On a matrix with many features, pass the subset worth
    interpreting.

    Parameters
    ----------
    anchor_size
        Number of points at which each partial dependence is evaluated. More points make the
        ranking more stable. At the default of 200 the top pair can change from one draw to
        the next, so raise it and set ``n_anchor_draws`` before calling one pair the strongest.
    background_size
        Number of rows averaged over in each partial dependence. By default the anchors are
        reused. A smaller value lets ``anchor_size`` grow at a cost of ``anchor * background``
        predictions instead of ``anchor ** 2``.
    y
        The response. Needed for Omega, which is NaN without it.
    n_anchor_draws
        Number of independent draws of anchors and background. With more than one, ``H2``,
        ``V`` and ``Omega`` are means over the draws and the ``*_sd`` columns hold their
        standard deviations. The pairwise table also gains ``H2_rank_mean`` and
        ``H2_rank_sd``.
    n_jobs
        Draws after the first run in parallel on this many processes (-1 uses every core).
        Results do not change. Memory use rises, because each draw stores its own partial
        dependences.
    top_features_for_triples, max_triples
        Triples are formed from this many of the features with the largest H2 totals over
        pairs, up to ``max_triples`` triples.
    """
    rng = np.random.default_rng(random_state)
    if feature_names is None:
        feature_names = list(X.columns)
    feature_names = [feature for feature in feature_names if feature in X.columns]
    name_to_col = {column: i for i, column in enumerate(X.columns)}
    feature_columns = [name_to_col[feature] for feature in feature_names]
    n = len(X)

    var_y = float(np.var(np.asarray(y, dtype=float))) if y is not None else float("nan")
    n_draws = max(1, int(n_anchor_draws))

    # draw the index sets up front so the parallel path is reproducible and
    # consumes the same rng stream as the sequential one
    draw_idx = []
    for _ in range(n_draws):
        anchor_rows = _subsample(n, anchor_size, rng)
        background_rows = None if background_size is None else _subsample(n, background_size, rng)
        draw_idx.append((anchor_rows, background_rows))

    # draw 0 first: it fixes which triples every later draw evaluates, so the
    # per-draw frames align and can be averaged row-wise
    first_pairwise, first_threeway, top_cols = _one_draw(
        model, X, feature_columns, draw_idx[0][0], draw_idx[0][1], var_y,
        top_features_for_triples, max_triples)
    pw_draws, tw_draws = [first_pairwise], [first_threeway]
    if n_draws > 1:
        rest = Parallel(n_jobs=n_jobs)(
            delayed(_one_draw)(model, X, feature_columns, anchor_rows, background_rows, var_y,
                               top_features_for_triples, max_triples, top_cols)
            for anchor_rows, background_rows in draw_idx[1:])
        pw_draws += [draw_result[0] for draw_result in rest]
        tw_draws += [draw_result[1] for draw_result in rest]

    a_size = len(draw_idx[0][0])
    b_size = a_size if draw_idx[0][1] is None else len(draw_idx[0][1])

    pairwise = (_aggregate(pw_draws, ["feature_i", "feature_j"], with_rank=True)
                .sort_values("H2", ascending=False).reset_index(drop=True))
    threeway = (_aggregate(tw_draws, ["feature_i", "feature_j", "feature_k"])
                .sort_values("H2", ascending=False).reset_index(drop=True))

    return InteractionRanking(
        pairwise=pairwise,
        threeway=threeway,
        anchor_size=a_size,
        n_features_scanned=len(feature_names),
        background_size=b_size,
        n_anchor_draws=n_draws,
        var_y=var_y,
    )
