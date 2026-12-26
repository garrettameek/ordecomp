"""The held-out scores of one model, and the one-row summary of a result.

:class:`FoldScores` records one model's held-out scores: the mean, the fold-to-fold SD
and the per-fold values. :func:`result_summary` flattens a
:class:`~ordecomp.bracket.BracketResult` or a :class:`~ordecomp.ladder.LadderResult` into
one row for a table.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Union

import numpy as np

from .boosting import estimator_config
from .projection import BRACKET_CONFIDENCE

if TYPE_CHECKING:
    from .bracket import BracketResult
    from .ladder import LadderResult


@dataclass
class FoldScores:
    depth: int                # the tree depth of the model
    r2_mean: float
    r2_std: float
    r2_folds: List[float]


def _bracket_level() -> float:
    return float(BRACKET_CONFIDENCE)


def result_summary(result: Union[BracketResult, LadderResult], **extra) -> Dict[str, float]:
    """One flat row per result. The one-row record used by :mod:`ordecomp.bases`
    and :mod:`ordecomp.calibration`.

    For a :class:`~ordecomp.bracket.BracketResult` the row holds R2_full, n, p, the
    depth-1 reading ``N_1``, the bracket (when the run fitted the projection), the full
    model's gain over the depth-1 arm, and the schedule that produced them.

    For a :class:`~ordecomp.ladder.LadderResult` the row holds the same columns for its
    ``.bracket``, then the ladder's: the constrained-model readings, ``beyond_pairwise``
    and the within-family ``D*`` and ``share_D*``.

    Units:
        - ``N_1``, ``N_lo``, ``N_lo_mean``, ``N_up``, ``N_up_mean`` and ``beyond_pairwise``
          are in percent.
        - ``A_lo``, ``A_lo_mean`` and the raw ``D*`` gains are R2 values, unrounded
          so downstream code can propagate error bars.

    ``resolved`` is the resolution gate (``R2_full`` above twice ``R2_full_std``).

    The names follow docs/method.md: ``N_lo``, ``N_up`` and ``A_lo`` carry the one-sided
    margin, and the fold-mean versions are ``N_lo_mean``, ``N_up_mean`` and ``A_lo_mean``.

    ``beyond_pairwise`` and ``share_D*`` are ladder readings of one model family, not
    per-order shares (see :mod:`ordecomp.ladder`).

    The three gain columns:
        - ``nonadditive_gain``: the full model's held-out gain over the depth-1 arm
        - ``nonadditive_gain_sd``: its fold-to-fold spread, which is what the
          ``beyond_pairwise_resolved`` gate uses
        - ``nonadditive_gain_se_nb``: a standard error for the same quantity, corrected for
          the dependence between folds

    There is deliberately no ``sd / sqrt(n_folds)`` column: that form is not a valid
    standard error here."""
    ladder = result if hasattr(result, "bracket") else None
    bracket = result.bracket if ladder is not None else result
    row = _bracket_row(bracket)
    if ladder is not None:
        row.update(_ladder_columns(ladder, row["nonadditive_gain_sd"]))
    row.update(extra)
    return row


def _bracket_row(result: BracketResult) -> Dict[str, float]:
    """The columns of a :class:`~ordecomp.bracket.BracketResult`."""
    r2_full = result.R2_full
    # The full model's gain over the depth-1 arm is measured fold by fold, so its
    # spread is the spread of the per-fold differences, not a quadrature sum of the
    # two arms' spreads (the arms share their folds and are strongly correlated).
    nonadditive_gain_folds = (np.asarray(result.full_scores.r2_folds, dtype=float)
                    - np.asarray(result.depth1_scores.r2_folds, dtype=float))
    nonadditive_gain = float(np.mean(nonadditive_gain_folds))
    nonadditive_gain_sd = float(np.std(nonadditive_gain_folds))
    # two k-fold training sets share (k-2)/(k-1) of their rows, so the fold scores are positively
    # correlated and can understate the spread by about a factor of two
    # at 5 folds. Nadeau & Bengio (2003), "Inference for the Generalization
    # Error", inflate the variance by (1/J + n_test/n_train); with 5 folds by 2
    # repeats that is sqrt(1/10 + 1/4) / sqrt(1/10) = 1.87 on the standard error.
    n_folds = int(nonadditive_gain_folds.size)
    test_train_ratio = result.test_train_ratio
    nonadditive_gain_se = (
        float(np.sqrt((1.0 / n_folds + test_train_ratio) * np.var(nonadditive_gain_folds, ddof=1)))
        if (n_folds > 1 and test_train_ratio is not None)
        else np.nan
    )
    config = estimator_config()
    additive_r2_bound, upper_bound, lower_bound = (
        result.A_lo_lcb(),
        result.N_up_conf(),
        result.N_lo_conf(),
    )
    upper_bound_mean, additive_r2_mean = result.N_up_mean, result.A_lo_mean
    return dict(
        n=result.n_samples,
        p=result.n_features,
        R2_full=r2_full,
        R2_full_std=result.full_scores.r2_std,
        R2_1=result.R2_1,
        resolved=result.resolved,
        N_1=100.0 * result.N_1,
        # the bracket (bracket=True), in percent. N_lo, N_up and A_lo carry the
        # one-sided margin at bracket_level, as in docs/method.md; the fold-mean
        # versions are N_lo_mean, N_up_mean and A_lo_mean.
        N_lo=100.0 * lower_bound if lower_bound is not None else np.nan,
        N_lo_mean=100.0 * result.N_lo_mean if result.N_lo_mean is not None else np.nan,
        N_up=100.0 * upper_bound if upper_bound is not None else np.nan,
        N_up_mean=100.0 * upper_bound_mean if upper_bound_mean is not None else np.nan,
        A_lo=additive_r2_bound if additive_r2_bound is not None else np.nan,
        A_lo_mean=additive_r2_mean if additive_r2_mean is not None else np.nan,
        bracket_level=_bracket_level() if result.r2_projection is not None else np.nan,
        r2_projection=result.r2_projection if result.r2_projection is not None else np.nan,
        r2_projection_train_rows=(result.r2_projection_train_rows
                                  if result.r2_projection_train_rows is not None else np.nan),
        projection_leak=result.projection_leak if result.projection_leak is not None else np.nan,
        bracket_gain=result.bracket_gain if result.bracket_gain is not None else np.nan,
        bracket_slack=result.bracket_slack if result.bracket_slack is not None else np.nan,
        noise_ceiling=result.noise_ceiling if result.r2_projection is not None else np.nan,
        nonadditive_gain=nonadditive_gain,
        nonadditive_gain_sd=nonadditive_gain_sd,  # fold-to-fold spread; gate is 2 x this
        nonadditive_gain_se_nb=nonadditive_gain_se,  # Nadeau-Bengio SE, for a test
        # which optimization schedule produced this row
        est_learning_rate=config["learning_rate"],
        est_max_iter=config["max_iter"],
        est_n_iter_no_change=config["n_iter_no_change"],
        est_l2_regularization=config["l2_regularization"],
        est_validation_fraction=config["validation_fraction"],
        est_rollback=bool(config["rollback"]),
        est_learning_rate_by_depth=",".join(
            f"{depth}:{rate}"
            for depth, rate in sorted(config.get("learning_rate_by_depth", {}).items())
        ),
        est_standardize_y=bool(config.get("standardize_y", False)),
        est_residual_floor=float(config.get("residual_floor", 0.0) or 0.0),
        # what the fits did, not only what was requested: the longest loop any fit
        # ran, the most trees any fit kept (the two differ under rollback), and how
        # many fits ended because the cap ran out rather than early stopping
        est_max_n_iter=max(
            (max(iterations) for iterations in result.n_iter.values() if iterations), default=np.nan
        ),
        est_max_n_kept=max(
            (max(iterations) for iterations in result.n_kept.values() if iterations), default=np.nan
        ),
        est_capped_folds=sum(result.n_capped.values()) if result.n_capped else np.nan,
        # which score the R2 columns hold: "R2", or "D" (deviance explained) under
        # loss="log_loss".
        score_name=result.score_name,
    )


def _ladder_columns(result: LadderResult, nonadditive_gain_sd: float) -> Dict[str, float]:
    """The columns a :class:`~ordecomp.ladder.LadderResult` adds to its bracket's row."""
    r2_full = result.bracket.R2_full
    gain_keys = [f"D{k}" for k in range(1, result.max_ladder_depth + 1)] + ["D_higher"]
    # Summed from the rung differences, so with clamp_negative=True this is the
    # clamped total; without it, it equals the bracket row's value.
    nonadditive_gain = sum(result.D[k] for k in gain_keys[1:])
    beyond_pairwise_gain = sum(result.D[k] for k in gain_keys[2:])
    # The beyond-pairwise share is a ratio of two small, noisy quantities, so it is
    # reported only when its denominator clears twice its own fold-to-fold spread.
    # The rung differences are successive differences of one per-fold curve
    # (D2 = c2 - c1, ...), so the total gain is c_full - c1 fold by fold and its
    # spread is measured directly. A series can sit close to the threshold, so read
    # the flag as a soft one.
    gain_resolved = nonadditive_gain > max(1e-9, 2.0 * nonadditive_gain_sd)
    columns: Dict[str, float] = dict(
        N_constrained=(
            100.0 * result.N_constrained if result.N_constrained is not None else np.nan
        ),
        # the best additive model in hand, selected per fold (constrained_depths)
        N_best=100.0 * result.N_best if result.N_best is not None else np.nan,
        r2_additive_best=(
            result.r2_constrained_selected
            if result.r2_constrained_selected is not None
            else np.nan
        ),
        additive_best_depth=(
            result.additive_best_depth if result.additive_best_depth is not None else np.nan
        ),
        beyond_pairwise=(
            100.0 * beyond_pairwise_gain / nonadditive_gain if gain_resolved else np.nan
        ),
        beyond_pairwise_resolved=bool(gain_resolved),
        nonadditive_gain=nonadditive_gain,
        beyond_gain=beyond_pairwise_gain,
    )
    for k in gain_keys:
        columns[f"{k}"] = result.D[k]
        columns[f"{k}_std"] = result.D_std.get(k, np.nan)
        columns[f"share_{k}"] = result.D_share.get(k, np.nan)
    # held-out R2 of the constrained additive model at each depth fitted, and the
    # N each would give, so the depth dependence is on record beside N_best
    for depth, scores in sorted(result.constrained_by_depth.items()):
        columns[f"r2_constrained_d{depth}"] = scores.r2_mean
        columns[f"N_constrained_d{depth}"] = (
            100.0 * (1.0 - scores.r2_mean / r2_full) if r2_full > 1e-9 else np.nan
        )
    return columns
