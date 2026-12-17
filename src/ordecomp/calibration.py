"""Sample-size checks for the depth-1 reading and the ladder.

Terms used below:
    - ``n`` is the number of rows and ``p`` the number of features.
    - ``N_1`` is the depth-1 reading, ``1 - R2_1 / R2_full``: the share of the full model's
      held-out R2 that a model of one-feature trees does not reach.
    - ``D_k`` is the gain in held-out R2 from raising the tree depth from ``k - 1`` to
      ``k``. A tree of depth ``k`` can combine at most ``k`` features.
    - ``N_true`` is the true nonadditive share of a simulated response.

``N_1`` and the ``D_k`` read low when ``n`` is small or ``p`` is large, because the full
model has not yet learned the interactions. :mod:`ordecomp.bases` covers the effect of
``p``. The bracket's lower bound ``N_lo`` stays valid at any ``n``, but it also falls toward
zero at small ``n``.

What follows from that:
    1) A reported ``N_1`` is too low unless it has stopped rising with ``n``.
    2) Datasets of different size cannot be ranked by ``N_1`` directly, because the larger
       ones read higher if the effect of ``n`` is not removed first.
    3) On a small dataset ``N_1`` changes more with which rows were collected than it does
       between cross-validation folds. Fold error bars are then too narrow.

The tools:
    - :func:`sample_size_curve`: ``N_1`` and the ``D_k`` against ``n``, from random
      subsamples of one dataset
    - :func:`plateau_report`: whether that curve has flattened, and how fast it still rises
    - :func:`subsample_interval`: the spread of ``N_1`` over repeated subsamples
    - :func:`detection_floor`: the smallest ``N_true`` that ``N_1`` tells apart from zero
    - :func:`attenuation_surface`: how much of a known ``N_true`` is recovered, over a grid
      of settings
    - :func:`partial_spearman`: a rank correlation with the effect of a third variable
      removed
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .ladder import depth_ladders, depth_ladder
from .result import result_summary
from .synthetic import planted_with_target

DEFAULT_SUBSAMPLE_SIZES = (300, 600, 1200, 2400)


def _summary_row(X, y, random_state, **kw) -> Dict[str, float]:
    result = depth_ladder(X, y, random_state=random_state, **kw)
    return result_summary(result)


def sample_size_curve(
    X: pd.DataFrame,
    y: Sequence[float],
    sizes: Optional[Sequence[int]] = None,
    n_draws: int = 5,
    include_full: bool = True,
    max_ladder_depth: int = 3,
    full_depth: int = 8,
    n_splits: int = 5,
    n_repeats: int = 2,
    random_state: int = 0,
    constrained_additive: bool = False,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """``N_1`` at several subsample sizes of one dataset.

    Each size is drawn ``n_draws`` times at random, without replacement, and the analysis is
    rerun on each draw. With the default ``max_ladder_depth=3`` the ladder's ``D_k`` are
    reported too.

    Returns a table with one row per (size, draw): the columns ``size``, ``draw`` and
    ``is_full``, then every value of :func:`result_summary`. A requested size that is not
    smaller than the dataset is dropped without a warning. With ``include_full`` the last
    row is one run on the full dataset (``is_full`` True, ``size = len(X)``).
    """
    X = X.reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    n_full = len(X)
    candidate_sizes = sizes if sizes is not None else DEFAULT_SUBSAMPLE_SIZES
    sizes = [size for size in candidate_sizes if size < n_full]
    fit_kwargs = dict(max_ladder_depth=max_ladder_depth, full_depth=full_depth, n_splits=n_splits,
              n_repeats=n_repeats, constrained_additive=constrained_additive, n_jobs=n_jobs)
    rows = []
    for size in sizes:
        for draw in range(n_draws):
            rng = np.random.default_rng(random_state + 1000 * draw + size)
            sampled_rows = rng.choice(n_full, size=size, replace=False)
            rows.append(dict(size=size, draw=draw, is_full=False,
                             **_summary_row(X.iloc[sampled_rows], y[sampled_rows],
                                            random_state + draw, **fit_kwargs)))
    if include_full:
        rows.append(dict(size=n_full, draw=0, is_full=True,
                         **_summary_row(X, y, random_state, **fit_kwargs)))
    return pd.DataFrame(rows)


def plateau_report(curve: pd.DataFrame, col: str = "N_1") -> Dict[str, float]:
    """Report whether a curve from :func:`sample_size_curve` has flattened.

    The curve is the mean of ``col`` at each sample size. If it is still rising at the largest
    size, more data would raise ``col`` further, so the full-data value is an underestimate.
    If it has flattened, the sample size is not what limits the full-data value.

    A curve that is still falling is also reported as not flattened. There the full-data
    value is an overestimate.

    The returned values:
        - ``slope_all``: slope of the mean of ``col`` against ``log10(size)``, over all sizes
        - ``slope_top``: the same slope between the two largest sizes
        - ``delta_last_doubling``: the change in ``col`` per doubling of the size, at
          ``slope_top``
        - ``plateaued``: True when that change is under 2. This assumes ``col`` is in percent,
          as ``N_1`` is.
        - ``value_full``, ``value_prev``: the mean of ``col`` at the largest size and at the
          one below it

    With fewer than two sizes the slopes are NaN and ``plateaued`` is False.
    """
    mean_by_size = curve.groupby("size")[col].mean().sort_index()
    if len(mean_by_size) < 2:
        return dict(slope_all=np.nan, slope_top=np.nan, plateaued=False,
                    value_full=float(mean_by_size.iloc[-1]) if len(mean_by_size) else np.nan)
    log_size = np.log10(mean_by_size.index.to_numpy(dtype=float))
    values = mean_by_size.to_numpy(dtype=float)
    slope_all = float(np.polyfit(log_size, values, 1)[0])
    slope_top = float((values[-1] - values[-2]) / (log_size[-1] - log_size[-2]))
    # plateaued: at the top slope, doubling n moves the reading by under 2 percentage points
    return dict(slope_all=slope_all, slope_top=slope_top,
                delta_last_doubling=float(slope_top * np.log10(2.0)),
                plateaued=bool(abs(slope_top * np.log10(2.0)) < 2.0),
                value_full=float(values[-1]), value_prev=float(values[-2]))


def subsample_interval(
    X: pd.DataFrame,
    y: Sequence[float],
    frac: float = 0.9,
    n_draws: int = 20,
    quantiles: Sequence[float] = (0.05, 0.95),
    col: str = "N_1",
    random_state: int = 0,
    **kw,
) -> Dict[str, float]:
    """Spread of ``col`` over repeated random subsamples of the data.

    Each of ``n_draws`` draws keeps a fraction ``frac`` of the rows and reruns the analysis.
    The spread shows how much ``col`` depends on which rows were collected. Cross-validation
    folds do not show that, so report both.

    The returned values:
        - ``point``: ``col`` on the full data
        - ``mean``, ``sd``: mean and standard deviation of ``col`` over the draws
        - ``lo``, ``hi``: the ``quantiles`` of ``col`` over the draws, 5% and 95% by default
        - ``shift``: ``mean - point``

    This is not a confidence interval for ``point``. Every draw has fewer rows than the full
    data, and ``col`` changes with the number of rows. The draws are therefore not centered on
    ``point``, and the interval can exclude it.

    How to read it:
        - ``hi - lo`` is the spread.
        - ``shift`` is how far ``col`` moves when a fraction ``1 - frac`` of the rows is removed.
        - Do not add the two.

    The interval is not moved back onto ``point``. That would need the slope of ``col``
    against the number of rows for this dataset, and the slope is too noisy to help.

    Further keywords go to :func:`depth_ladder`.
    """
    X = X.reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    n = len(X)
    k = int(round(frac * n))
    vals = []
    for draw in range(n_draws):
        rng = np.random.default_rng(random_state + draw)
        sampled_rows = rng.choice(n, size=k, replace=False)
        vals.append(
            _summary_row(X.iloc[sampled_rows], y[sampled_rows], random_state + draw, **kw)[col]
        )
    values = np.asarray(vals, dtype=float)
    point = _summary_row(X, y, random_state, **kw)[col]
    return dict(point=float(point), mean=float(values.mean()), sd=float(values.std(ddof=1)),
                lo=float(np.quantile(values, quantiles[0])),
                hi=float(np.quantile(values, quantiles[1])),
                # mean - point: how far the draws sit from the full-data value.
                # Nonzero because every draw is fitted at frac * n. Not part of
                # the interval; see the docstring.
                shift=float(values.mean() - point),
                n_draws=n_draws, frac=frac)


def detection_floor(
    n_samples: int,
    n_features: int,
    r2_ceiling: float,
    # The grid is coarser above 20% because the floor is usually well below that.
    N_true_grid: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40),
    n_draws: int = 3,
    order: int = 2,
    random_state: int = 0,
    **kw,
) -> pd.DataFrame:
    """Find, by simulation, the smallest true nonadditive share that ``N_1`` tells apart from zero.

    Responses are simulated with a known nonadditive share ``N_true``, from one planted
    interaction of ``order`` features. They have ``n_samples`` rows, ``n_features`` features
    and a best achievable R2 of ``r2_ceiling``. Each value in ``N_true_grid`` is simulated
    ``n_draws`` times.

    Returns one row per ``N_true``:
        - ``N_true``: the planted share in percent (``N_true_grid`` holds fractions)
        - ``N_hat_mean``, ``N_hat_sd``: mean and standard deviation of ``N_1`` over the draws,
          in percent
        - ``R2_mean``: mean held-out R2 of the full model
        - ``detected``: True when ``N_hat_mean`` is above the threshold

    The threshold is the mean of the ``N_true = 0`` row plus two of its standard deviations.
    It is stored in ``.attrs["threshold"]``, and it needs 0 in the grid. The detection floor is
    the smallest ``N_true`` with ``detected`` True. A true share smaller than the floor gives
    an ``N_1`` that looks like the additive case. So a low ``N_1`` on real data of this size
    shows only that the nonadditive share is below the floor, not that it is zero.

    Further keywords go to :func:`depth_ladder`. Only the depth-1 and full models are fitted
    unless ``max_ladder_depth`` is passed.
    """
    kw.setdefault("max_ladder_depth", 1)
    # All simulated runs share one worker pool, which keeps every worker busy. Run one
    # at a time, each run could use only as many workers as it has folds. Each run
    # keeps its own seed, so the rows are the same either way.
    n_jobs = kw.pop("n_jobs", 1)
    cells, ladders = [], []
    for planted_share in N_true_grid:
        for draw in range(n_draws):
            X, y, truth = planted_with_target(N_true=planted_share, r2_ceiling=r2_ceiling,
                                           n_samples=n_samples, n_features=n_features,
                                           order=order, seed=random_state + 100 * draw)
            cells.append((planted_share, draw))
            ladders.append(dict(X=X, y=y, random_state=random_state + draw, **kw))
    rows = []
    for (planted_share, draw), result in zip(cells, depth_ladders(ladders, n_jobs=n_jobs)):
        summary_row = result_summary(result)
        rows.append(
            dict(
                N_true=100.0 * planted_share,
                draw=draw,
                N_hat=summary_row["N_1"],
                R2=summary_row["R2_full"],
            )
        )
    df = pd.DataFrame(rows)
    by_share = df.groupby("N_true").agg(N_hat_mean=("N_hat", "mean"),
                                   N_hat_sd=("N_hat", "std"),
                                   R2_mean=("R2", "mean")).reset_index()
    null = by_share.loc[by_share.N_true == 0.0]
    if len(null):
        null_sd = float(null.N_hat_sd.iloc[0])
        null_sd = null_sd if np.isfinite(null_sd) else 0.0      # one draw has no spread
        threshold = float(null.N_hat_mean.iloc[0] + 2.0 * null_sd)
        by_share["detected"] = by_share.N_hat_mean > threshold
        by_share.attrs["threshold"] = threshold
    return by_share


def attenuation_surface(
    N_true_grid: Sequence[float] = (0.10, 0.30, 0.50),
    r2_grid: Sequence[float] = (0.35, 0.60, 0.80),
    n_samples_grid: Sequence[int] = (600, 1200, 2400, 3600),
    p_grid: Sequence[int] = (20, 200),
    order: int = 2,
    n_draws: int = 2,
    random_state: int = 0,
    **kw,
) -> pd.DataFrame:
    """``N_1`` on simulated responses with a known nonadditive share, over a grid of settings.

    The grid crosses the true share (``N_true_grid``), the best achievable R2 (``r2_grid``),
    the number of rows (``n_samples_grid``) and the number of features (``p_grid``). Each cell
    is simulated ``n_draws`` times.

    Returns one row per cell and draw:
        - ``N_true``, ``N_hat``: the planted share and the measured ``N_1``, in percent
        - ``recovery``: ``N_hat / N_true``, the fraction of the truth that was recovered
        - ``R2``: held-out R2 of the full model
        - ``share_D2``, ``share_D3``: the ladder's shares, when the ladder was fitted

    Two uses:
        - Estimate how far below the truth a reported ``N_1`` is likely to be, at a given
          number of rows, number of features and R2.
        - Check that a difference in ``N_1`` between two feature sets is larger than their
          feature counts alone would produce.

    Further keywords go to :func:`depth_ladder`.
    """
    rows = []
    for planted_share in N_true_grid:
        for ceiling in r2_grid:
            for n in n_samples_grid:
                for p in p_grid:
                    for draw in range(n_draws):
                        X, y, truth = planted_with_target(
                            N_true=planted_share, r2_ceiling=ceiling, n_samples=n, n_features=p,
                            order=order, seed=random_state + 977 * draw)
                        summary_row = _summary_row(X, y, random_state + draw, **kw)
                        rows.append(dict(N_true=100.0 * planted_share, r2_ceiling=ceiling, n=n, p=p,
                                         draw=draw, N_hat=summary_row["N_1"],
                                         R2=summary_row["R2_full"],
                                         share_D2=summary_row.get("share_D2", np.nan),
                                         share_D3=summary_row.get("share_D3", np.nan)))
    df = pd.DataFrame(rows)
    df["recovery"] = df.N_hat / df.N_true.replace(0.0, np.nan)
    return df


def partial_spearman(a: Sequence[float], b: Sequence[float],
                     control: Sequence[float]) -> Dict[str, float]:
    """Spearman rank correlation of ``a`` and ``b`` with the effect of ``control`` removed.

    The three inputs are ranked. The ranks of ``a`` and of ``b`` are each regressed on the
    ranks of ``control``, and the two sets of residuals are correlated.

    Use it to compare ``N_1`` or a lower bound across datasets, with the number of rows as
    ``control``. Both readings rise with the number of rows, so a plain correlation partly
    measures dataset size.

    The returned values:
        - ``rho_raw``, ``p_raw``: the plain Spearman correlation and its p-value
        - ``rho_partial``, ``p_partial``: the correlation with ``control`` removed and its
          p-value, from a t test with ``n - 3`` degrees of freedom
        - ``n``: the number of points
    """
    from scipy import stats
    rank_a, rank_b, rank_control = (stats.rankdata(values) for values in (a, b, control))
    def _resid(ranks):
        design = np.vstack([np.ones_like(rank_control), rank_control]).T
        coef, *_ = np.linalg.lstsq(design, ranks, rcond=None)
        return ranks - design @ coef
    # One control variable is partialed out, so the residual correlation has
    # n - 3 degrees of freedom, not the n - 2 that stats.pearsonr assumes.
    residual_a, residual_b = _resid(rank_a), _resid(rank_b)
    partial_r = float(stats.pearsonr(residual_a, residual_b)[0])
    degrees_of_freedom = len(rank_a) - 3
    if degrees_of_freedom > 0 and abs(partial_r) < 1.0:
        t_statistic = partial_r * np.sqrt(degrees_of_freedom / (1.0 - partial_r ** 2))
        p = float(2.0 * stats.t.sf(abs(t_statistic), degrees_of_freedom))
    else:
        p = float("nan")
    raw_r, raw_p = stats.spearmanr(a, b)
    return dict(rho_raw=float(raw_r), p_raw=float(raw_p),
                rho_partial=float(partial_r), p_partial=float(p), n=len(rank_a))
