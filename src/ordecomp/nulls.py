"""Null calibration for the within-family ladder: are its rung differences above
what main effects plus collinearity produce?

Opt-in (``--null``, ``run_null=True``). These nulls give Monte Carlo
p-values for the ladder's rung differences, which are readings of one model family,
not per-order shares. Whether any nonadditivity is detected is answered per dataset
by the bracket, ``N_lo > 0``, and does not need them.

Collinear features and finite samples can make a purely additive response *look*
as if it has pairwise or third-order structure in the ladder. We calibrate against
that with a semi-parametric additive null that preserves the real feature matrix
(hence its full collinearity structure) but removes all interactions -- the mean
function is fitted, the noise is permuted residuals rather than drawn from a
parametric family:

1. Fit the additive (depth-1) model f_add on the real data.
2. Simulate y_null = f_add(X) + permuted residuals. By construction y_null has
   only main effects plus noise, on the *same* collinear X.
3. Re-run the full interaction-order ladder on (X, y_null).

Repeating gives the null distribution of D2, D3, ... -- the amount of apparent
higher-order signal the estimator invents from main effects + collinearity alone
at this sample size. An observed D_k is credible only if it exceeds this null.

The same construction runs one rung higher. Fitting the null's mean function at
depth 2 rather than depth 1 gives a response whose signal is representable at
order <= 2 on the same collinear X, so the resulting null distribution of
D3, D_higher (and of the beyond-pairwise share) is the amount of apparent
*beyond-pairwise* structure the estimator invents from a purely pairwise response
at this sample size. That is the null a claim about the order-3+ tail needs; the
additive null does not speak to it. See :func:`pairwise_null_calibration`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .boosting import _make_gbm
from .ladder import depth_ladders


@dataclass
class NullCalibration:
    observed: Dict[str, float]
    null_mean: Dict[str, float]
    null_q95: Dict[str, float]
    p_value: Dict[str, float]
    n_null: int
    null_depth: int = 1
    null_draws: Optional[Dict[str, List[float]]] = None
    null_r2_full: Optional[List[float]] = None
    null_D1: Optional[List[float]] = None


def ladder_null_calibration(
    X: pd.DataFrame,
    y: Sequence[float],
    observed_D: Dict[str, float],
    keys: Sequence[str] = ("D2", "D3", "D_higher"),
    null_depth: int = 1,
    n_null: int = 25,
    max_ladder_depth: int = 3,
    full_depth: int = 8,
    n_splits: int = 5,
    n_repeats: int = 1,
    random_state: int = 0,
    n_jobs: int = 1,
) -> NullCalibration:
    """Null calibration with the mean function fitted at ``null_depth``.

    ``null_depth=1`` gives the additive null: the null response carries
    only main effects, so the null distribution of D2/D3 measures interaction
    manufactured from main effects plus collinearity.

    ``null_depth=2`` gives the *pairwise* null: the null response is
    representable at order <= 2, so the null distribution of D3/D_higher measures
    beyond-pairwise structure manufactured from a purely pairwise response.

    Use the pairwise null to gate a beyond-pairwise reading of the ladder. The additive
    null is silent on it, since a real pairwise term clears the additive null trivially.

    Both are within-family statements: a rung difference that clears its null is above
    fold noise and collinearity, not an estimate of the variance at that order.

    Note the null response is drawn from the same hypothesis class the matching
    rung fits (a depth-``null_depth`` ensemble), exactly as in the additive case.
    """
    if null_depth < 1:
        raise ValueError("null_depth must be >= 1")
    X = X.reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(random_state)

    # fit the null's mean function on all data; residuals define the noise pool
    additive_model = _make_gbm(null_depth, random_state=random_state)
    additive_model.fit(X, y)
    f_add = additive_model.predict(X)
    resid = y - f_add

    # Draw the null responses SERIALLY so the permutations are identical to the
    # serial code (the shared rng is advanced in the same order); only the
    # expensive ladder fits are then parallelized. Each replicate is deterministic
    # in its own random_state, so results do not depend on n_jobs.
    y_nulls = [f_add + rng.permutation(resid) for _ in range(n_null)]
    # One pool for every fit of every fold of every draw: the draws share X, the
    # workers stay busy to the end, and the schedule is resolved in this process
    # rather than in whichever environment a reused worker was started with.
    results = depth_ladders(
        [dict(X=X, y=y_nulls[replicate], max_ladder_depth=max_ladder_depth, full_depth=full_depth,
              n_splits=n_splits, n_repeats=n_repeats, random_state=random_state + 1 + replicate)
         for replicate in range(n_null)],
        n_jobs=n_jobs)
    null_D: Dict[str, List[float]] = {k: [] for k in keys}
    # per-replicate R2_full and D1 so a caller can form derived ratios (e.g. the
    # beyond-pairwise share) on the null draws as well as on the observed value
    null_R2: List[float] = []
    null_D1: List[float] = []
    for result in results:
        for k in keys:
            null_D[k].append(result.D.get(k, 0.0))
        null_R2.append(float(result.bracket.R2_full))
        null_D1.append(float(result.D.get("D1", 0.0)))

    null_mean, null_q95, pval = {}, {}, {}
    for k in keys:
        null_values = np.asarray(null_D[k])
        null_mean[k] = float(null_values.mean())
        null_q95[k] = float(np.quantile(null_values, 0.95))
        observed = observed_D.get(k, 0.0)
        pval[k] = float((np.sum(null_values >= observed) + 1) / (len(null_values) + 1))
    return NullCalibration(
        observed={k: float(observed_D.get(k, 0.0)) for k in keys},
        null_mean=null_mean,
        null_q95=null_q95,
        p_value=pval,
        n_null=n_null,
        null_depth=null_depth,
        null_draws={k: [float(value) for value in null_D[k]] for k in keys},
        null_r2_full=null_R2,
        null_D1=null_D1,
    )


def additive_null_calibration(*args, **kw) -> NullCalibration:
    """The additive null: :func:`ladder_null_calibration` at depth 1."""
    kw.pop("null_depth", None)
    return ladder_null_calibration(*args, null_depth=1, **kw)


def pairwise_null_calibration(*args, **kw) -> NullCalibration:
    """The pairwise null: :func:`ladder_null_calibration` at depth 2.

    Gates a beyond-pairwise reading of the ladder. Compare the observed
    ``D3``/``D_higher``, or the observed beyond-pairwise share, against what a
    purely pairwise response produces on the same collinear matrix at the same
    sample size. A within-family statement; it does not bound the order-3 variance.
    """
    kw.pop("null_depth", None)
    return ladder_null_calibration(*args, null_depth=2, **kw)
