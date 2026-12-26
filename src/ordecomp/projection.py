"""The additive projection behind the bracket [N_lo, N_up].

The bracket and its two ends are defined in :mod:`ordecomp.bracket` and in
docs/method.md (The bracket). This module supplies the pieces: the projection, the
leak check, the slack and the confidence bound.

Notation. The names are those of docs/method.md, spelled in plain text.
``f_hat`` is the fitted full model and ``f_tilde`` its fitted additive projection.
``q = f_hat - f_tilde`` is what the full model predicts beyond the projection, and
``q_tilde`` is the leak fit, one more additive fit to ``q``.

The projection. f_tilde is fitted to reproduce f_hat's predictions, not y. The fit uses
the features X only and never sees y. Those predictions are a noise-free target.

Each fold fits it twice, on different rows, because the two ends of the bracket need
different things from it:

  - For the lower bound it is fitted on every row, test fold included. The gain of f_hat
    over f_tilde is read on the test rows, and f_tilde has to capture the additive part of
    f_hat there. A fit that follows f_hat more closely on those rows can only make the
    gain smaller.
  - For the upper bound it is fitted on the rows outside the test fold only. The upper
    bound argument needs an additive function chosen without the rows it is scored on. A
    fit that has seen the test rows' features scores higher on them than it would on new
    rows, which would put N_up too low.

Either way it is built in additive passes:

  1. A spline GAM on quantile-mapped features, fitted to f_hat's predictions.
  2. Single-feature depth-3 boosted trees, fitted to what pass 1 missed.
  3. One more spline GAM, fitted to what passes 1 and 2 missed. Its in-sample R2 on
     that residual is the leak.

The procedure branches in step 3 based on the leak check.  Some additional notes:
    -If the leak is at or below LEAK_STOP_THRESHOLD:
        the pass-3 fit stays out of f_tilde and becomes the leak fit ``q_tilde``.
    -else:
        it joins f_tilde and pass 3 is repeated on the new residual.
    -The leak fit can be added to f_tilde at most PROJECTION_MAX_EXTRA_PASSES times
    -The fit after the last pass is the leak fit, ``q_tilde``
        -even when its leak is still above LEAK_STOP_THRESHOLD, and the projection is then
        incomplete.
    -The slack below allows for what ``q_tilde`` found, and :mod:`ordecomp.bracket`
    warns when the leak exceeds LEAK_WARNING_THRESHOLD.
    -``q_tilde`` is never part of f_tilde (the leak fit is never part of the additive projection)
    -The leak check misses any additive content its own family cannot represent,
    which is why f_tilde uses two families before the check.

The slack. A fitted f_tilde leaves some additive content in ``q``, so the held-out gain
of f_hat over f_tilde can exceed the nonadditive variance. The lower bound subtracts,
per fold,

  slack = 2 sqrt(Var(q_tilde) / Var(y)) sqrt(max(0, R2_ceiling - R2_heldout(f_tilde)))

a share of Var(y): Delta of docs/method.md divided by Var(y). The reason that is
enough, and the slack's measured size, are discussed in docs/method.md (Lower bound).

The knot count and the tree pass's schedule are fixed here so a result is
reproducible from its arguments.
"""
from __future__ import annotations

import warnings
from itertools import combinations
from typing import Callable, Dict, Tuple, TypedDict

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer

from .boosting import _make_gbm

PROJECTION_SPLINE_KNOTS = 8
# Warn that projection is incomplete when R2 of an additive fit to q is above this
LEAK_WARNING_THRESHOLD = 0.01
LEAK_STOP_THRESHOLD = 1e-3         # extra spline passes stop once the leak is at or below this
PROJECTION_MAX_EXTRA_PASSES = 3      # at most this many extra passes after the spline + tree passes
BRACKET_CONFIDENCE = 0.95  # nominal one-sided level of both per-dataset bounds, N_lo and N_up

class FoldProjectionScores(TypedDict):
    """Held-out numbers the bracket reads from one fold, as returned by
    :func:`fold_projection_scores`.

    The keys:
        - ``r2_proj``: the R2, on the fold's test rows, of the projection fitted on every
          row. The lower bound reads it.
        - ``gain``: the held-out gain of f_hat over f_tilde, MSE(f_tilde) - MSE(f_hat), as
          a share of Var(y_test)
        - ``leak``: the R2 of the leak fit on ``q``, on the rows the projection is fitted to
        - ``residual_share``: the projection's ``residual_share``, as returned by
          :func:`additive_projection`
        - ``leak_share``: Var(q_tilde) / Var(y_test), from which the slack is built once
          the noise ceiling is known
        - ``r2_proj_train_rows``: the R2, on the fold's test rows, of a second projection
          fitted on the rows outside the test fold. The upper bound reads it.
        - ``leak_train_rows``: that second projection's own ``leak``"""
    r2_proj: float
    gain: float
    leak: float
    residual_share: float
    leak_share: float
    r2_proj_train_rows: float
    leak_train_rows: float


class FoldOrderProjectionScores(FoldProjectionScores):
    """The order-k analog, as :func:`fold_order_projection_scores` returns it: the keys
    of :class:`FoldProjectionScores` for f_tilde_k, plus the out-of-fold leak numbers.

    ``leak_oof`` is the R2 of the leak fit when it is fitted on other rows, and
    ``leak_share_oof`` is that fit's covariance with the residual, floored at zero, as a
    share of Var(y_test)."""
    leak_oof: float
    leak_share_oof: float


def cv_mean_lcb(folds, test_train_ratio, level: float = BRACKET_CONFIDENCE) -> Tuple[float, float]:
    """One-sided lower confidence bound on the expected held-out quantity behind a mean over
    cross-validation folds, and the standard error it used.

    Without a margin both ends of the bracket are fold means, so each holds on average over
    datasets and can fail on any one of them. The fold-mean upper bound,
    1 - A_lo_mean / R2_ceiling, can fall below the truth when the additive fold mean overshoots
    (on planted truth at the exact ceiling, 8 of 120 draws at n = 3000), and the fold-mean
    N_lo_mean can sit above zero on fold noise alone. N_up replaces the fold-mean A_lo by this
    bound on each additive fit, and N_lo applies it to the per-fold gain less the per-fold
    slack. Each then holds per dataset at the stated level, and together they are the reported
    bracket.

    The fold scores are not independent (k-fold training sets overlap), so the Nadeau-Bengio
    correction is applied to the variance of their mean: (1/J + n_test/n_train) s^2 over the J
    fold scores, where the quantile is that of a Student t distribution with J - 1 degrees of
    freedom. The same correction is used for the corrected, resampled t elsewhere in ordecomp.

    The confidence level is nominal. The correction was derived for independent random splits
    and is a heuristic under repeated cross-validation. A_lo is the larger of two such bounds,
    so by the union bound the nominal error of N_up is at most twice ``1 - level``. The
    evidence for coverage is empirical (docs/method.md, The levels are nominal).

    Returns (lcb, se); both NaN when fewer than two folds or no test/train
    ratio are available."""
    if not 0.5 <= level < 1.0:
        raise ValueError(f"level must be in [0.5, 1), got {level}")
    fold_scores = np.asarray(folds, dtype=float)
    n_folds = fold_scores.size
    if n_folds < 2 or test_train_ratio is None or not np.isfinite(test_train_ratio):
        return float("nan"), float("nan")
    from scipy.stats import t as _t
    standard_error = float(
        np.sqrt((1.0 / n_folds + float(test_train_ratio)) * np.var(fold_scores, ddof=1))
    )
    return float(fold_scores.mean() - _t.ppf(level, n_folds - 1) * standard_error), standard_error


def _gam(n_train: int, seed: int, n_knots: int = PROJECTION_SPLINE_KNOTS):
    """An additive model from a different family than boosted trees.
    The model is made in three steps:
        1) features are mapped to their empirical quantiles (monotone, so additivity is untouched)
        2) features are expanded in cubic B-splines
        3) the spline terms are summed by a ridge fit."""
    return make_pipeline(
        QuantileTransformer(n_quantiles=min(200, n_train), output_distribution="uniform",
                            random_state=seed),
        SplineTransformer(n_knots=n_knots, degree=3, knots="uniform", extrapolation="constant"),
        RidgeCV(alphas=np.logspace(-3, 3, 13)))


def additive_projection(predict: Callable, X: pd.DataFrame, seed: int, schedule: Dict
                        ) -> Tuple[Callable, float, float, float]:
    """Returns ``(f_tilde.predict, leak, residual_share, leak_variance)`` for a fitted
    model's ``predict``, which gives ``f_hat``.

    The returned values:
        - ``leak``: the in-sample R2 of one more additive fit ``q_tilde`` to
          ``q = f_hat - f_tilde`` after the last pass (near zero when the projection is
          complete)
        - ``residual_share``: Var(q) / Var(f_hat), the part of f_hat no additive function
          reaches
        - ``leak_variance``: Var(q_tilde), the estimated additive content still in the
          residual, in the units of the predictions, which the bracket turns into the
          slack term"""
    target = np.asarray(predict(X), dtype=float)
    fitted_parts = []
    spline_fit = _gam(len(X), seed).fit(X, target)
    fitted_parts.append(spline_fit)
    fast_schedule = dict(schedule, learning_rate=0.1, n_iter_no_change=100, max_iter=20000)
    tree_fit = _make_gbm(3, random_state=seed, interaction_cst=[[j] for j in range(X.shape[1])],
                   schedule=fast_schedule).fit(X, target - spline_fit.predict(X))
    fitted_parts.append(tree_fit)
    residual = target - spline_fit.predict(X) - tree_fit.predict(X)
    target_variance = float(target.var())
    leak, leak_variance = 0.0, 0.0
    for k in range(PROJECTION_MAX_EXTRA_PASSES + 1):
        if residual.var() <= 0 or target_variance <= 0:
            leak, leak_variance = 0.0, 0.0
            break
        leak_fit = _gam(len(X), seed + 1 + k).fit(X, residual)
        leak_prediction = leak_fit.predict(X)
        leak = float(r2_score(residual, leak_prediction))
        leak_variance = float(leak_prediction.var())
        if leak <= LEAK_STOP_THRESHOLD or k == PROJECTION_MAX_EXTRA_PASSES:
            break                             # the leak fit is never a part of f_tilde
        fitted_parts.append(leak_fit)
        residual = residual - leak_prediction
    residual_share = float(residual.var() / target_variance) if target_variance > 0 else 0.0

    def proj(Z):
        return sum(part.predict(Z) for part in fitted_parts)

    return proj, leak, residual_share, leak_variance


def fold_projection_scores(model, X: pd.DataFrame, y: np.ndarray, test_rows: np.ndarray, seed: int,
                           schedule: Dict) -> FoldProjectionScores:
    """Returns the held-out numbers the bracket needs from ONE fold's full model.

    The returned values:
        - ``r2_proj``: the projection's R2 on the test part
        - ``gain``: the gain of f_hat over f_tilde, as a share of Var(y_test)
        - ``leak`` and ``residual_share``: the projection's own, as returned by
          :func:`additive_projection`
        - ``leak_share``: Var(q_tilde) / Var(y_test), the estimated additive content of the
          residual as a share of Var(y). The slack is built from it once the noise ceiling
          is known.
        - ``r2_proj_train_rows`` and ``leak_train_rows``: the R2 on the test part, and the
          leak, of a second projection fitted on the rows outside ``test_rows``

    The first five come from the projection fitted on every row of ``X``, and the lower
    bound reads them. The upper bound reads ``r2_proj_train_rows``, because its argument
    needs an additive function chosen without the rows it is scored on (module docstring)."""
    projection, leak, residual_share, leak_variance = additive_projection(
        model.predict, X, seed, schedule)
    train_rows = np.setdiff1d(np.arange(len(X)), test_rows)
    projection_train_rows, leak_train_rows, _, _ = additive_projection(
        model.predict, X.iloc[train_rows], seed, schedule)
    y_test = y[test_rows]
    projection_test, model_test = projection(X.iloc[test_rows]), model.predict(X.iloc[test_rows])
    test_variance = float(np.var(y_test))
    gain = (
        (
            float(np.mean((y_test - projection_test) ** 2))
            - float(np.mean((y_test - model_test) ** 2))
        )
        / test_variance
        if test_variance > 0
        else 0.0
    )
    leak_share = leak_variance / test_variance if test_variance > 0 else 0.0
    return dict(
        r2_proj=float(r2_score(y_test, projection_test)),
        gain=gain,
        leak=leak,
        residual_share=residual_share,
        leak_share=leak_share,
        r2_proj_train_rows=float(r2_score(y_test, projection_train_rows(X.iloc[test_rows]))),
        leak_train_rows=float(leak_train_rows),
    )


def slack(leak_share: float, r2_projection: float, noise_ceiling: float) -> float:
    """The completeness slack for one fold, as a share of Var(y).

    It is Delta of docs/method.md over Var(y):
        ``2 sqrt(leak_share) sqrt(noise_ceiling - r2_projection)``

    with:
        - ``leak_share``: ``Var(q_tilde) / Var(y)``
        - ``r2_projection``: the projection's held-out R2
        - ``noise_ceiling``: the R2_ceiling of docs/method.md

    Both factors are clipped at zero."""
    return float(
        2.0 * np.sqrt(max(0.0, leak_share)) * np.sqrt(max(0.0, noise_ceiling - r2_projection))
    )


# --------------------------------------------------------------------------- #
# The log-loss objective (EXPERIMENTAL): the bracket for a binary response.
#
# STATUS: NOT VALIDATED. The upper bound carries over to log-loss. Whether the lower
# bound does has not been established (docs/stability.md). Nothing in this block
# touches the regression path.
#
# - Scores are deviance explained: D = 1 - L(model) / L(base rate), with L the held-out mean
#   log-loss (an analog of R2)
# - The projection of the fitted full model is fitted on the logit scale by iteratively
#   reweighted least squares
#   - Each Newton step fits the additive increment to the working residual
#     (p_hat - sigma(g)) / w
#   - with:
#       weights (w) = sigma(g) (1 - sigma(g)),
#       using the same spline-ridge and single-feature tree passes as the regression
#       projection, both of which accept sample weights.
# - The objective the steps lower is E KL(p_hat || sigma(g)):
#   - E is the mean over rows
#   - KL is the Kullback-Leibler divergence between two Bernoulli distributions,
#     KL(a || b) = a log(a / b) + (1 - a) log((1 - a) / (1 - b))
#   - p_hat is the full model's probability and sigma(g) is the projection's
# - The first-order condition of the projection:
#   - E[(p_hat - sigma(g)) h] = 0 for additive h, is the leak check (one more additive fit to
#     the probability-scale residual)
# --------------------------------------------------------------------------- #
_PROBABILITY_CLIP = 1e-12             # clipping for logs and logits of fitted probabilities
_LOGIT_MAX_NEWTON_STEPS = 8           # at most this many Newton steps of the logit-scale projection
_LOGIT_MIN_WEIGHT = 1e-3              # floor on sigma (1 - sigma) in the working response
_LOGIT_MIN_STEP_LENGTH = 1.0 / 64     # smallest step length the backtracking search tries
# a step that lowers the objective by less than this share of the model's deviance about its
# mean counts as converged
_LOGIT_CONVERGENCE_TOLERANCE = 1e-3


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def _logit(probability):
    probability = np.clip(np.asarray(probability, dtype=float), _PROBABILITY_CLIP,
                          1.0 - _PROBABILITY_CLIP)
    return np.log(probability) - np.log1p(-probability)


def mean_log_loss(y_true, probability) -> float:
    """Mean binary log-loss (natural log) of forecast probabilities ``probability`` for 0/1
    labels."""
    y = np.asarray(y_true, dtype=float)
    probability = np.clip(np.asarray(probability, dtype=float), _PROBABILITY_CLIP,
                          1.0 - _PROBABILITY_CLIP)
    return float(-np.mean(y * np.log(probability) + (1.0 - y) * np.log1p(-probability)))


def deviance_explained(y_true, probability) -> float:
    """Held-out deviance explained for 0/1 labels.

    It is:
        ``1 - L(p) / L(base rate)``

    with:
        - ``L``: the mean log-loss
        - the base rate: that of ``y_true`` itself, the convention ``r2_score`` uses for the
          variance in its denominator

    It is the twin of R2 for a binary response:
        - 1 for a perfect forecast
        - 0 for the constant forecast
        - negative for a forecast worse than the base rate
        - NaN when ``y_true`` has one class, where the null loss is zero and no share is
          defined"""
    y = np.asarray(y_true, dtype=float)
    ybar = float(np.mean(y))
    if ybar <= 0.0 or ybar >= 1.0:
        return float("nan")
    null = mean_log_loss(y, np.full_like(y, ybar))
    return float(1.0 - mean_log_loss(y, probability) / null)


def _binary_labels(y) -> np.ndarray:
    """``y`` as an int array, refusing anything that is not 0/1."""
    y = np.asarray(y)
    vals = np.unique(y)
    if not np.all(np.isin(vals, [0, 1])):
        raise ValueError("loss='log_loss' needs a binary 0/1 response; got values "
                         f"{vals[:6].tolist()}{'...' if vals.size > 6 else ''}")
    return y.astype(int)


def additive_logit_projection(predict_logit: Callable, X: pd.DataFrame, seed: int, schedule: Dict
                              ) -> Tuple[Callable, float, float, float]:
    """Returns ``(G.predict_logit, leak, residual_share, leak_variance)``: the additive-logit
    projection of a fitted binary model from its ``predict_logit`` (``decision_function``).

    The returned values:
        - ``G.predict_logit``: a callable that gives the projection's LOGIT. ``_sigmoid`` of
          this value is the projected probability.
        - ``leak``: the in-sample R2 of one more additive fit ``q_tilde`` to the
          probability-scale residual ``p_hat - sigma(G)`` after the last step (near zero
          when the first-order condition holds)
        - ``residual_share``: the share of the fitted model's own deviance about its mean
          that no additive logit reaches,
          ``E KL(p_hat || sigma(G)) / E KL(p_hat || mean p_hat)``
        - ``leak_variance``: ``Var(q_tilde)``, the estimated additive content still in the
          residual, in probability units

    Each Newton step has two parts:
        1) The additive increment is fitted to the working residual with the regression
           projection's two families (spline ridge, then single-feature depth-3 trees),
           both weighted by ``w = sigma(G) (1 - sigma(G))`` floored at
           ``_LOGIT_MIN_WEIGHT``.
        2) The increment is scaled by a step length found by backtracking: halved from 1
           until the objective ``E KL(p_hat || sigma(G))`` falls.

    A full Newton step from the base rate overshoots when the base rate is far from 0.5,
    because the working residual ``(p_hat - s) / w`` reaches ``1 / s`` there, and the
    undamped iteration then diverges (seen on a planted check at a base rate of 0.05). On
    a balanced response the full step is accepted and the search changes nothing.

    Steps stop at the first of these:
        - the leak is at or below ``LEAK_STOP_THRESHOLD`` and the last step lowered the objective
          by less than ``_LOGIT_CONVERGENCE_TOLERANCE`` of the model's deviance about its mean
        - no step length lowers the objective
        - ``_LOGIT_MAX_NEWTON_STEPS`` steps have been taken

    The leak fit is never part of ``G``."""
    model_logit = np.asarray(predict_logit(X), dtype=float)
    model_probability = _sigmoid(model_logit)
    base_logit = float(_logit(np.mean(model_probability)))
    fitted_parts = []                                    # (step length, fitted additive increment)

    def logit_of(Z):
        out = np.full(len(Z), base_logit, dtype=float)
        for step_length, part in fitted_parts:
            out = out + step_length * part.predict(Z)
        return out

    def objective(candidate_logit):
        return float(_bernoulli_kl(model_probability, _sigmoid(candidate_logit)).mean())

    fast_schedule = dict(schedule, learning_rate=0.1, n_iter_no_change=100, max_iter=20000)
    logit = logit_of(X)
    null_divergence = objective(logit)  # the constant logit of the mean model probability
    divergence = null_divergence
    leak, leak_variance = 0.0, 0.0
    for k in range(_LOGIT_MAX_NEWTON_STEPS):
        if null_divergence <= 0:
            break                                 # a constant model is its own projection
        probability = _sigmoid(logit)
        weights = np.maximum(probability * (1.0 - probability), _LOGIT_MIN_WEIGHT)
        working_residual = (
            model_probability - probability
        ) / weights  # working residual on the logit scale
        spline_fit = _gam(len(X), seed + 10 * k).fit(
            X, working_residual, ridgecv__sample_weight=weights
        )
        spline_step = spline_fit.predict(X)
        tree_fit = _make_gbm(
            3,
            random_state=seed + 10 * k,
            interaction_cst=[[j] for j in range(X.shape[1])],
            schedule=fast_schedule,
        ).fit(X, working_residual - spline_step, sample_weight=weights)
        step = spline_step + tree_fit.predict(X)
        step_length, trial_divergence = 1.0, objective(logit + step)
        while trial_divergence > divergence and step_length > _LOGIT_MIN_STEP_LENGTH:
            step_length *= 0.5
            trial_divergence = objective(logit + step_length * step)
        if trial_divergence > divergence:
            break                                     # no step length lowers the objective
        fitted_parts.extend([(step_length, spline_fit), (step_length, tree_fit)])
        logit = logit + step_length * step
        divergence_drop, divergence = divergence - trial_divergence, trial_divergence
        residual = model_probability - _sigmoid(logit)  # the first-order condition's residual
        if residual.var() <= 0:
            leak, leak_variance = 0.0, 0.0
            break
        leak_fit = _gam(len(X), seed + 1 + 10 * k).fit(X, residual)
        leak_prediction = leak_fit.predict(X)
        leak = float(r2_score(residual, leak_prediction))
        leak_variance = float(leak_prediction.var())
        if (leak <= LEAK_STOP_THRESHOLD
                and divergence_drop <= _LOGIT_CONVERGENCE_TOLERANCE * null_divergence):
            break                                     # the leak fit is never a part of G
    residual_share = float(divergence / null_divergence) if null_divergence > 0 else 0.0
    return logit_of, leak, residual_share, leak_variance


def _bernoulli_kl(a, b):
    a = np.clip(np.asarray(a, dtype=float), _PROBABILITY_CLIP, 1.0 - _PROBABILITY_CLIP)
    b = np.clip(np.asarray(b, dtype=float), _PROBABILITY_CLIP, 1.0 - _PROBABILITY_CLIP)
    return a * (np.log(a) - np.log(b)) + (1.0 - a) * (np.log1p(-a) - np.log1p(-b))


def fold_projection_scores_log_loss(model, X: pd.DataFrame, y: np.ndarray, test_rows: np.ndarray,
                                    seed: int, schedule: Dict) -> FoldProjectionScores:
    """The log-loss twin of :func:`fold_projection_scores`: held-out numbers the
    bracket needs from ONE fold's full model, a fitted binary classifier with
    ``decision_function`` and ``predict_proba``.

    Returns the same keys, so :func:`~ordecomp.bracket._bracket_fields` reads either:
        - ``r2_proj``: the projection's held-out deviance explained
        - ``gain``: the held-out log-loss of the projection minus that of the model, as a
          share of the test fold's null log-loss (the twin of a share of Var(y))
        - ``leak`` and ``residual_share``: as in :func:`additive_logit_projection`
        - ``leak_share``: ``Var(q_tilde) / Var(y_test)`` with
          ``Var(y_test) = ybar (1 - ybar)``, which the regression-form slack then uses
        - ``r2_proj_train_rows`` and ``leak_train_rows``: the held-out deviance explained,
          and the leak, of a second projection fitted on the rows outside ``test_rows``,
          which the upper bound reads

    Whether that slack is the right one under log-loss is open (see the block comment
    above)."""
    projection_logit, leak, residual_share, leak_variance = additive_logit_projection(
        model.decision_function, X, seed, schedule)
    train_rows = np.setdiff1d(np.arange(len(X)), test_rows)
    projection_logit_train_rows, leak_train_rows, _, _ = additive_logit_projection(
        model.decision_function, X.iloc[train_rows], seed, schedule)
    y_test = np.asarray(y[test_rows], dtype=float)
    projection_test = _sigmoid(projection_logit(X.iloc[test_rows]))
    projection_train_rows_test = _sigmoid(projection_logit_train_rows(X.iloc[test_rows]))
    model_test = model.predict_proba(X.iloc[test_rows])[:, 1]
    test_base_rate = float(np.mean(y_test))
    if test_base_rate <= 0.0 or test_base_rate >= 1.0:
        nan = float("nan")
        return dict(r2_proj=nan, gain=nan, leak=leak, residual_share=residual_share, leak_share=nan,
                    r2_proj_train_rows=nan, leak_train_rows=float(leak_train_rows))
    null_loss = mean_log_loss(y_test, np.full_like(y_test, test_base_rate))
    gain = (mean_log_loss(y_test, projection_test) - mean_log_loss(y_test, model_test)) / null_loss
    leak_share = leak_variance / (test_base_rate * (1.0 - test_base_rate))
    return dict(r2_proj=deviance_explained(y_test, projection_test), gain=float(gain), leak=leak,
                residual_share=residual_share, leak_share=float(leak_share),
                r2_proj_train_rows=deviance_explained(y_test, projection_train_rows_test),
                leak_train_rows=float(leak_train_rows))


# --------------------------------------------------------------------------- #
# The order-k projection.
#
# STATUS: NOT VALIDATED. order_projection and
# fold_order_projection_scores are exported in ordecomp.__all__, so their signatures
# will not change (docs/stability.md). That is a promise about their arguments, not
# that the method is sound.
#
# f_tilde_k is the fitted projection of the full model f_hat onto functions of interaction
# order at most k. Nothing in the k = 1 path above is changed by this block. What the
# one check run so far found is in docs/ladder.md (The order-k projection).
#
# Completeness at k = 2 is gated on the out-of-fold leak (leak_oof <= LEAK_WARNING_THRESHOLD).
# The in-sample leak has a capacity floor and cannot be used as a gate.
#
# Two families at order 2, as at order 1: pairwise B-splines on
# quantile-mapped features (ridge), then trees whose branches are confined to one
# feature pair (interaction_cst = all pairs). The leak is measured on the final residual
# by a spline fit that is NOT part of f_tilde_k. The spline family has p B + C(p, 2) B^2 columns
# (B basis functions per feature); when even B = 4 exceeds ORDER_SPLINE_MAX_COLUMNS the
# spline passes are skipped and a second tree pass, seeded differently, takes their
# place, with a warning, because a tree check from the same family estimates the leak
# from further below.
# --------------------------------------------------------------------------- #
ORDER_SPLINE_MAX_COLUMNS = 20000
ORDER_TREE_DEPTH = 8
ORDER_TREE_FOLDS = 5


class _PairwiseSplines:
    """Order-<=2 function approximator: each feature to its empirical quantile, cubic
    B-splines per feature, the products of the spline columns of every feature pair, and
    a ridge fit over all of it. Univariate and pairwise terms only, by construction."""

    def __init__(self, n_train: int, seed: int, n_knots: int):
        self.qt = QuantileTransformer(n_quantiles=min(200, n_train), output_distribution="uniform",
                                      random_state=seed)
        self.st = SplineTransformer(n_knots=n_knots, degree=3, knots="uniform",
                                    extrapolation="constant", include_bias=False)
        self.ridge = RidgeCV(alphas=np.logspace(-3, 3, 13))

    def _basis(self, X, fit: bool) -> np.ndarray:
        quantiles = self.qt.fit_transform(X) if fit else self.qt.transform(X)
        spline_basis = self.st.fit_transform(quantiles) if fit else self.st.transform(quantiles)
        n_features = quantiles.shape[1]
        n_basis = spline_basis.shape[1] // n_features
        feature_blocks = [spline_basis[:, j * n_basis:(j + 1) * n_basis] for j in range(n_features)]
        columns = [spline_basis]
        for i, j in combinations(range(n_features), 2):
            columns.append(
                (feature_blocks[i][:, :, None] * feature_blocks[j][:, None, :]).reshape(
                    len(spline_basis), n_basis * n_basis
                )
            )
        return np.hstack(columns)

    def fit(self, X, y):
        self.ridge.fit(self._basis(X, True), np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        return self.ridge.predict(self._basis(X, False))


class _CrossFitTrees:
    """Order-<=k tree pass fitted out of fold.

    Why out of fold:
        - A depth-8 ensemble confined to feature pairs can memorize a fair part of any
          smooth target in sample (0.18 of a pure order-3 product on 1500 rows).
        - The projection is scored on rows it was fitted on, so an in-sample pass would
          understate MSE(f_tilde_k) on the test rows and the gain with it.

    Each row's value therefore comes from a model that never saw it. When any requested
    row is outside the fitted index, every row gets the average of the fold models.

    The k = 1 path does not cross-fit. Its lower bound reads the gain against a projection
    fitted on every row, where a closer fit only lowers the gain, and its upper bound reads
    a second projection fitted without the test rows (module docstring). The order-k
    spline passes and leak fits here are still fitted on every row, so an upper bound
    read from ``r2_proj`` of this path is too low by an amount that has not been measured."""

    def __init__(self, make_model: Callable, n_splits: int, seed: int):
        self.make_model, self.n_splits, self.seed = make_model, n_splits, seed

    def fit(self, X: pd.DataFrame, y):
        from sklearn.model_selection import KFold
        y = np.asarray(y, dtype=float)
        self.models, out_of_fold = [], np.zeros(len(X))
        for k, (train_rows, test_rows) in enumerate(KFold(self.n_splits, shuffle=True,
                                           random_state=self.seed).split(X)):
            model = self.make_model(self.seed + k).fit(X.iloc[train_rows], y[train_rows])
            self.models.append(model)
            out_of_fold[test_rows] = model.predict(X.iloc[test_rows])
        self.oof = pd.Series(out_of_fold, index=X.index)
        return self

    def predict(self, Z: pd.DataFrame):
        if Z.index.isin(self.oof.index).all():
            return self.oof.loc[Z.index].to_numpy()
        return np.mean([model.predict(Z) for model in self.models], axis=0)


def _pairwise_spline_knots(n_features: int, max_columns: int = ORDER_SPLINE_MAX_COLUMNS):
    """The largest knot count whose pairwise basis fits in ``max_columns``, or None."""
    for n_knots in range(PROJECTION_SPLINE_KNOTS, 2, -1):
        n_basis = n_knots + 1                      # cubic, include_bias=False
        n_columns = n_features * n_basis + (n_features * (n_features - 1) // 2) * n_basis * n_basis
        if n_columns <= max_columns:
            return n_knots
    return None


def order_projection(predict: Callable, X: pd.DataFrame, seed: int, schedule: Dict, order: int = 2,
                     tree_depth: int = ORDER_TREE_DEPTH
                     ) -> Tuple[Callable, float, float, float]:
    """Returns ``(f_tilde_k.predict, leak, residual_share, leak_variance)`` for a fitted
    model's ``predict``: the order-``order`` analog of :func:`additive_projection`.

    The returned values:
        - ``leak``: the in-sample R2 of one more order-<=k fit ``q_tilde`` to
          ``f_hat - f_tilde_k`` (near zero when the projection is complete)
        - ``residual_share``: Var(f_hat - f_tilde_k) / Var(f_hat)
        - ``leak_variance``: Var(q_tilde) for that leak fit, in the units of the
          predictions, from which the slack is built"""
    if order < 2:
        raise ValueError("order_projection is for order >= 2; use additive_projection for order 1")
    target = np.asarray(predict(X), dtype=float)
    n_features = X.shape[1]
    allowed_interactions = [
        list(feature_group) for feature_group in combinations(range(n_features), order)
    ]
    knots = _pairwise_spline_knots(n_features) if order == 2 else None
    fast_schedule = dict(schedule, learning_rate=0.1, n_iter_no_change=100, max_iter=20000)
    fitted_parts = []

    def trees(s):
        return _CrossFitTrees(
            lambda model_seed: _make_gbm(
                tree_depth,
                random_state=model_seed,
                interaction_cst=allowed_interactions,
                schedule=fast_schedule,
            ),
            ORDER_TREE_FOLDS,
            s,
        )

    if knots is not None:
        first_fit = _PairwiseSplines(len(X), seed, knots).fit(X, target)
    else:
        warnings.warn(f"order_projection: no pairwise spline family for p = {n_features} within "
                      f"{ORDER_SPLINE_MAX_COLUMNS} columns; two tree passes and a tree check "
                      "instead, so the leak is estimated from further below", RuntimeWarning)
        first_fit = trees(seed + 7).fit(X, target)
    fitted_parts.append(first_fit)
    residual = target - first_fit.predict(X)
    tree_fit = trees(seed).fit(X, residual)
    fitted_parts.append(tree_fit)
    residual = residual - tree_fit.predict(X)
    target_variance = float(target.var())
    leak, leak_variance = 0.0, 0.0
    for k in range(PROJECTION_MAX_EXTRA_PASSES + 1):
        if residual.var() <= 0 or target_variance <= 0:
            leak, leak_variance = 0.0, 0.0
            break
        if knots is not None:
            leak_fit = _PairwiseSplines(len(X), seed + 1 + k, knots).fit(X, residual)
        else:
            leak_fit = trees(seed + 101 + k).fit(X, residual)
        leak_prediction = leak_fit.predict(X)
        leak = float(r2_score(residual, leak_prediction))
        leak_variance = float(leak_prediction.var())
        if leak <= LEAK_STOP_THRESHOLD or k == PROJECTION_MAX_EXTRA_PASSES:
            break                           # the leak fit is never a part of f_tilde_k
        fitted_parts.append(leak_fit)
        residual = residual - leak_prediction
    residual_share = float(residual.var() / target_variance) if target_variance > 0 else 0.0
    # The in-sample leak has a capacity floor: a check with C(p, 2) B^2 columns fits about
    # 0.012 of ANY residual on 3000 rows (the k = 2 check above, identical on the
    # additive cell where there is nothing to leak). The out-of-fold leak, the R2 of the
    # same model fitted on other rows, has no such floor and is the honest completeness
    # number at k >= 2. Both are returned; the slack keeps the in-sample Var(q_tilde), which is
    # the conservative choice.
    leak_oof, leak_variance_oof = 0.0, 0.0
    if residual.var() > 0 and target_variance > 0:
        if knots is not None:
            out_of_fold_check = _CrossFitTrees(
                lambda model_seed: _PairwiseSplines(len(X), model_seed, knots),
                ORDER_TREE_FOLDS,
                seed + 500,
            ).fit(X, residual)
        else:
            out_of_fold_check = trees(seed + 500).fit(X, residual)
        out_of_fold_prediction = out_of_fold_check.predict(X)
        leak_oof = float(r2_score(residual, out_of_fold_prediction))
        leak_variance_oof = float(max(0.0, np.cov(residual, out_of_fold_prediction)[0, 1]))

    def proj(Z):
        return sum(part.predict(Z) for part in fitted_parts)

    proj.leak_oof, proj.leak_variance_oof = leak_oof, leak_variance_oof
    return proj, leak, residual_share, leak_variance


def fold_order_projection_scores(model, X: pd.DataFrame, y: np.ndarray, test_rows: np.ndarray,
                                 seed: int, schedule: Dict,
                                 order: int = 2) -> FoldOrderProjectionScores:
    """The order-``order`` analog of :func:`fold_projection_scores`: held-out R2 of
    f_tilde_k, the gain of f_hat over f_tilde_k as a share of Var(y_test), the ``leak``,
    ``residual_share`` and ``leak_share``, and the out-of-fold ``leak_oof`` and
    ``leak_share_oof``."""
    projection, leak, residual_share, leak_variance = order_projection(
        model.predict, X, seed, schedule, order=order)
    y_test = y[test_rows]
    projection_test, model_test = projection(X.iloc[test_rows]), model.predict(X.iloc[test_rows])
    test_variance = float(np.var(y_test))
    gain = (
        (
            float(np.mean((y_test - projection_test) ** 2))
            - float(np.mean((y_test - model_test) ** 2))
        )
        / test_variance
        if test_variance > 0
        else 0.0
    )
    leak_share = leak_variance / test_variance if test_variance > 0 else 0.0
    leak_share_oof = (
        getattr(projection, "leak_variance_oof", 0.0) / test_variance
        if test_variance > 0
        else 0.0
    )
    return dict(
        r2_proj=float(r2_score(y_test, projection_test)),
        gain=gain,
        leak=leak,
        residual_share=residual_share,
        leak_share=leak_share,
        leak_oof=float(getattr(projection, "leak_oof", np.nan)),
        leak_share_oof=leak_share_oof,
    )
