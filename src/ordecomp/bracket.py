"""The nonadditivity bracket: the estimator, its result, and the run behind it.

The estimand
------------
N* is the nonadditive fraction: the share of the predictable signal that no additive
model can reach. It depends on the feature basis and the distribution of x as well as
on the response. The definition is in docs/method.md (The estimand).

What is reported: the bracket
-----------------------------
Two gradient-boosted arms are fit under one cross-validation:

- the depth-1 arm (single-split trees, additive by construction)
- the full model (depth 8)

With ``bracket=True`` the full model on every fold is also projected onto the
additive functions (see :mod:`ordecomp.projection`): once on every row, for the lower
bound, and once on the rows outside the test fold, for the upper bound. From those fits:

    N_lo_mean = (held-out gain of the full model over its projection - slack) / R2_ceiling
    N_up  = 1 - A_lo / R2_ceiling

The terms:

- R2_ceiling is a noise ceiling at or above the explainable fraction (the
  ``noise_ceiling`` argument, 1 by default).
- A_lo is the best additive held-out R2 in hand: the depth-1 arm or the projection
  fitted without the test rows, whichever scores higher.
- ``N_up`` and ``A_lo`` carry a one-sided confidence margin (``BRACKET_CONFIDENCE``),
  and ``N_lo`` is the lower bound at the same level.

The reported bracket is ``[N_lo, N_up]``, which holds per dataset at that level. The
level is nominal (see :func:`ordecomp.projection.cv_mean_lcb`).

Two readings are reported beside the bracket. The fold-mean ``N_lo_mean`` holds in
expectation. The depth-1 reading is

    N_1 = 1 - R2_1 / R2_full,

signed. N_1 is not calibrated to N* and is not a point inside the bracket.
:func:`nonadditivity_bracket` runs exactly these fits.

Structure
---------
This module plans a run, hands its fits to a worker pool and assembles the result.

- :mod:`ordecomp.boosting`    the models and the schedule they share
- :mod:`ordecomp.folds`       the fits of one cross-validation fold
- :mod:`ordecomp.projection`  the additive projection and the confidence bound
- :mod:`ordecomp.result`      the scores of one model, and the one-row summary
- :mod:`ordecomp.ladder`      fits at intermediate depths (optional), built on this run
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedKFold

from .boosting import _check_loss, estimator_config
from .folds import _collect_fold, _fit_keys, _fit_on_fold
from .projection import BRACKET_CONFIDENCE, LEAK_WARNING_THRESHOLD, _binary_labels, cv_mean_lcb
from .projection import slack as _slack
from .result import FoldScores




@dataclass
class BracketResult:
    """Held-out fits of one cross-validated run's two arms, the depth-1 arm and the full
    model, with the bracket fields when the run fitted the projection (``bracket=True``).

    The symbols of docs/method.md map to attributes as follows:
        - ``N_lo``, ``N_lo_mean``, ``N_up``, ``A_lo`` and ``N_1`` are the same as
          there.
        - ``N_up_mean`` and ``A_lo_mean`` are the fold-mean versions without the margin.

    A ladder run returns a :class:`~ordecomp.ladder.LadderResult`, which carries this
    object as ``.bracket``."""
    depth1_scores: FoldScores               # the depth-1 arm
    full_scores: FoldScores                 # unrestricted model
    R2_full: float
    unexplained: float
    n_features: int
    n_samples: int
    full_depth: int
    notes: List[str] = field(default_factory=list)
    # iterations each fit's loop ran on each fold, how many trees it kept (fewer
    # under rollback), and how many folds reached the cap. Keyed by fit: the depth
    # of each arm, and of every further rung when the run was a ladder
    n_iter: Dict = field(default_factory=dict)
    n_kept: Dict = field(default_factory=dict)
    n_capped: Dict = field(default_factory=dict)
    # mean n_test / n_train over the folds actually used. Needed because the
    # fold scores are NOT independent (two k-fold training sets share
    # (k-2)/(k-1) of their rows), so any standard error over them needs the Nadeau-Bengio
    # variance inflation rather than a 1/sqrt(n_folds). Measured from the
    # splits rather than assumed, so it stays right for grouped or scaffold
    # folds supplied through ``splits``.
    test_train_ratio: Optional[float] = None
    # The bracket (``bracket=True``): the full model's held-out gain over its own
    # additive projection as a share of Var(y) (fold mean and per-fold values), the
    # projection's held-out R2, the worst projection leak over folds, and the noise
    # ceiling the bounds were scaled by (1 unless the caller supplied one).
    bracket_gain: Optional[float] = None
    bracket_gain_folds: List[float] = field(default_factory=list)
    # The completeness slack: what an incomplete projection can add to the gain,
    # bounded from the leak fit and the ceiling (projection.slack). The lower bound
    # subtracts it. Fold mean and per-fold values, shares of Var(y).
    bracket_slack: Optional[float] = None
    bracket_slack_folds: List[float] = field(default_factory=list)
    # The per-fold additive content left in the projection's residual: Var(q_tilde) as a
    # share of Var(y), with q_tilde the leak fit. The slack is
    # 2 sqrt(leak_share) sqrt(R2_ceiling - R2(f_tilde)), so it depends on the
    # ceiling; keeping the leak share lets a caller recompute the slack, and the lower bound,
    # at another ceiling (projection.slack(leak_share, r2_projection, noise_ceiling)) instead of
    # reusing this result's.
    leak_share_folds: List[float] = field(default_factory=list)
    r2_projection: Optional[float] = None
    r2_projection_folds: List[float] = field(default_factory=list)
    # The held-out R2 of the second projection, fitted on the rows outside each test fold
    # (fold mean and per-fold values), and its worst leak over folds. A_lo and N_up read
    # these. The gain, the slack and N_lo read the projection fitted on every row, above.
    r2_projection_train_rows: Optional[float] = None
    r2_projection_train_rows_folds: List[float] = field(default_factory=list)
    projection_leak_train_rows: Optional[float] = None
    projection_leak: Optional[float] = None
    residual_share: Optional[float] = None
    noise_ceiling: float = 1.0
    # Which held-out score fills every ``r2`` slot: ``"R2"`` for the squared-error
    # default, ``"D"`` (deviance explained, the twin of R2 for a 0/1 response) under
    # ``loss="log_loss"``. The attribute names stay ``r2_*`` either way so code
    # written for the squared-error path keeps working; this field says
    # what they hold.
    score_name: str = "R2"

    @property
    def A_lo_mean(self) -> Optional[float]:
        """Fold-mean held-out R2 of the best additive model in hand: the depth-1 arm or
        the full model's additive projection fitted without the test rows, whichever
        scores higher.
        ``None`` without ``bracket=True``."""
        if self.r2_projection_train_rows is None:
            return None
        return float(max(self.depth1_scores.r2_mean, self.r2_projection_train_rows))

    @property
    def A_lo(self) -> Optional[float]:
        """A_lo of docs/method.md.

        It is the larger of the two additive fits' one-sided lower confidence bounds on expected
        held-out R2, at ``BRACKET_CONFIDENCE``.

        How it relates to the other readings:
            - Equal to ``A_lo_lcb()``.
            - The fold mean is ``A_lo_mean``.

        Special cases:
            - ``None`` without ``bracket=True``.
            - NaN when the folds cannot give a standard error."""
        return self.A_lo_lcb()

    @property
    def lower_end_withheld(self) -> bool:
        """True when the lower end is reported as 0 because the additive-logit projection did
        not converge on some fold (``loss="log_loss"`` only): the leak exceeds
        ``LEAK_WARNING_THRESHOLD``.

        The gain over an unconverged projection overstates the nonadditive part, so it is not a
        bound; 0 always is.

        The squared-error path only warns, as before, and this is always False there."""
        return bool(self.score_name == "D" and self.projection_leak is not None
                    and self.projection_leak > LEAK_WARNING_THRESHOLD)

    @property
    def N_lo_mean(self) -> Optional[float]:
        """Lower bound on the nonadditive fraction from fold means: the full model's
        held-out gain over its additive projection, less the completeness slack, scaled
        by the noise ceiling; floored at 0. It holds in expectation, not per dataset."""
        if self.bracket_gain is None:
            return None
        if self.lower_end_withheld:
            return 0.0
        slack = self.bracket_slack or 0.0
        return float(max(0.0, (self.bracket_gain - slack) / self.noise_ceiling))

    @property
    def N_lo(self) -> Optional[float]:
        """The lower bound of docs/method.md.

        It is the one-sided ``BRACKET_CONFIDENCE`` lower confidence bound on the per-fold gain
        less slack, over the noise ceiling, floored at 0, so the bound holds per dataset.

        How it relates to the other readings:
            - Equal to ``N_lo_conf()``.
            - The fold-mean bound is ``N_lo_mean``.

        Special cases:
            - ``None`` without ``bracket=True``."""
        return self.N_lo_conf()

    @property
    def N_up_mean(self) -> Optional[float]:
        """Upper bound on the nonadditive fraction from fold means: one minus
        ``A_lo_mean`` over the noise ceiling, capped at 1. It holds in expectation, not
        per dataset."""
        additive_r2 = self.A_lo_mean
        if additive_r2 is None:
            return None
        return float(min(1.0, 1.0 - additive_r2 / self.noise_ceiling))

    @property
    def N_up(self) -> Optional[float]:
        """The upper bound of docs/method.md.

        It is:
            ``1 - A_lo / R2_ceiling``, capped at 1

        with:
            - ``A_lo``: at the one-sided ``BRACKET_CONFIDENCE`` level, so the bound holds per
              dataset

        How it relates to the other readings:
            - Equal to ``N_up_conf()``.
            - The fold-mean bound is ``N_up_mean``.

        Special cases:
            - ``None`` without ``bracket=True``."""
        return self.N_up_conf()

    def A_lo_lcb(self, level: Optional[float] = None) -> Optional[float]:
        """One-sided lower confidence bound on the best additive held-out R2 in hand.

        How it is built:
            1) Each additive fit's fold mean is reduced by its Nadeau-Bengio corrected margin
               at ``level`` (default ``BRACKET_CONFIDENCE``, 0.95).
            2) The larger of the two results is returned.

        Each fit is bounded at ``level`` separately, so by the union bound the nominal error of
        the larger of the two is at most twice ``1 - level``. The two fits are strongly
        correlated, and the evidence for coverage is empirical (docs/method.md, The levels are
        nominal).

        Special cases:
            - At ``level=0.5`` the margin is zero and this equals ``A_lo_mean``.
            - ``None`` without ``bracket=True``.
            - NaN when the folds cannot give a standard error."""
        if self.r2_projection_train_rows is None:
            return None
        confidence_level = BRACKET_CONFIDENCE if level is None else level
        additive_arms = (self.depth1_scores.r2_folds, self.r2_projection_train_rows_folds)
        arm_bounds = [
            cv_mean_lcb(arm_folds, self.test_train_ratio, confidence_level)[0]
            for arm_folds in additive_arms
        ]
        if not all(np.isfinite(arm_bounds)):
            return float("nan")
        return float(max(arm_bounds))

    def N_up_conf(self, level: Optional[float] = None) -> Optional[float]:
        """Upper bound on the nonadditive fraction that holds per dataset at ``level``.

        It is:
            ``1 - A_lo_lcb(level) / R2_ceiling``, capped at 1

        How it relates to the other readings:
            - Never below ``N_up_mean``.
            - At the default level it equals ``N_up``.

        Special cases:
            - ``None`` without ``bracket=True``."""
        additive_bound = self.A_lo_lcb(level)
        if additive_bound is None:
            return None
        if not np.isfinite(additive_bound):
            return float("nan")
        return float(min(1.0, 1.0 - additive_bound / self.noise_ceiling))

    def N_lo_conf(self, level: Optional[float] = None) -> Optional[float]:
        """Lower bound on the nonadditive fraction that holds per dataset at ``level`` rather
        than only in expectation.

        It is the Nadeau-Bengio one-sided lower confidence bound on the per-fold held-out gain
        less the per-fold completeness slack, over R2_ceiling, floored at 0.

        How it relates to the other readings:
            - ``N_lo_conf > 0`` is the corrected one-sided t test of the gain less the
              slack passing at ``level``.
            - It is never above ``N_lo_mean``, and ``N_lo_conf(0.5)`` equals it.
            - At the default level it equals ``N_lo``.

        Special cases:
            - ``None`` without ``bracket=True``.
            - NaN when the folds cannot give a standard error."""
        if self.bracket_gain is None:
            return None
        if self.lower_end_withheld:
            return 0.0
        confidence_level = BRACKET_CONFIDENCE if level is None else level
        gain_folds = np.asarray(self.bracket_gain_folds, dtype=float)
        slack_folds = (np.asarray(self.bracket_slack_folds, dtype=float) if self.bracket_slack_folds
             else np.zeros_like(gain_folds))
        if slack_folds.shape != gain_folds.shape:
            return float("nan")
        lower_bound = cv_mean_lcb(
            gain_folds - slack_folds, self.test_train_ratio, confidence_level
        )[0]
        if not np.isfinite(lower_bound):
            return float("nan")
        return float(max(0.0, lower_bound / self.noise_ceiling))

    @property
    def N_1(self) -> float:
        """The depth-1 reading, ``1 - R2_1 / R2_full``: the fraction of the full model's
        held-out R2 the depth-1 arm does not reach.

        How to read it:
            - It is signed and never clipped. It is negative when the full model scores below
              the depth-1 arm, which reads as nonadditivity below detection.
            - It is not calibrated to N* and is not a point inside the bracket: it divides by
              R2_full where the bracket divides by the ceiling, and it rests on one additive
              learner.
            - It is NaN when R2_full is not positive."""
        r2_full = self.R2_full
        return float(1.0 - self.R2_1 / r2_full) if r2_full > 1e-9 else float("nan")

    @property
    def R2_1(self) -> float:
        """Held-out R2 of the depth-1 arm (fold mean), R2_1 in docs/method.md."""
        return float(self.depth1_scores.r2_mean)

    @property
    def resolved(self) -> bool:
        """The resolution gate: ``R2_full`` exceeds twice its fold-to-fold standard
        deviation. ``N_1`` divides by ``R2_full`` and is not quoted for an unresolved
        dataset. The bracket is scaled by the noise ceiling, not by ``R2_full``, so it
        stays valid there and is simply wide."""
        r2_full = self.R2_full
        return bool(np.isfinite(r2_full) and r2_full > 2.0 * self.full_scores.r2_std)


def _plan_run(X, y, max_ladder_depth=3, full_depth=8, n_splits=5, n_repeats=2, random_state=0,
              clamp_negative=False, splits=None, constrained_additive=False,
              constrained_depths=None, _reset_index=True, bracket=False,
              noise_ceiling=None, loss="squared_error") -> Dict:
    """Everything one run needs before its fits run: the data, the CV splits, and
    the list of (fold, fit) tasks. See :func:`ordecomp.ladder.depth_ladder` for the
    arguments."""
    _check_loss(loss)
    if _reset_index:
        X = X.reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    if loss == "log_loss":
        y = _binary_labels(y).astype(float)       # refuses a non-0/1 response up front
    depths = list(range(1, max_ladder_depth + 1))
    all_depths = depths + [full_depth]

    if splits is None:
        cross_validator = RepeatedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
        )
        splits = list(cross_validator.split(X))
    else:
        splits = [
            (np.asarray(train_rows), np.asarray(test_rows)) for train_rows, test_rows in splits
        ]
    test_train_ratio = float(
        np.mean([len(test_rows) / max(len(train_rows), 1) for train_rows, test_rows in splits])
    )
    # per-fold cumulative R2 curves, to derive per-fold deltas (honest error bars).
    # The unit of parallel work is one fit of one fold. Folds and fits are
    # independent, and the seed of every fit is fixed by its fold alone
    # (random_state + fold_i), so results are identical regardless of n_jobs and of
    # the order the tasks run in. The slowest fits go first (depth 1, then upward),
    # so no worker is left holding a long fit at the end.
    if constrained_depths:
        constrained_additive = True
        constrained_depths = tuple(int(depth) for depth in constrained_depths)
    rung_keys = _fit_keys(all_depths, constrained_additive, constrained_depths)
    tasks = [(fold_i, key) for key in rung_keys for fold_i in range(len(splits))]
    return dict(X=X, y=y, max_ladder_depth=max_ladder_depth, full_depth=full_depth, depths=depths,
                all_depths=all_depths, splits=splits, tasks=tasks, random_state=random_state,
                clamp_negative=clamp_negative, constrained_additive=constrained_additive,
                constrained_depths=constrained_depths, test_train_ratio=test_train_ratio,
                bracket=bool(bracket), noise_ceiling=noise_ceiling, loss=loss)


def _scores(depth: int, fold_scores: List[float]) -> FoldScores:
    return FoldScores(depth, float(np.mean(fold_scores)), float(np.std(fold_scores)), fold_scores)


def _fitted_constrained_depths(plan: Dict) -> List[int]:
    """The depths at which the run fitted an interaction-constrained model beyond the
    full-depth one: the requested depths and the full depth, or none."""
    constrained_depths = plan["constrained_depths"]
    if not constrained_depths:
        return []
    return sorted(set(list(constrained_depths) + [plan["full_depth"]]))


def _fold_curves(plan: Dict, fits: Sequence[Dict]) -> List[Dict]:
    """One curve per fold from a plan's fits (in the order of ``plan["tasks"]``)."""
    splits, tasks = plan["splits"], plan["tasks"]
    by_fold: Dict[int, List[Dict]] = {i: [] for i in range(len(splits))}
    for (fold_i, _), fit in zip(tasks, fits):
        by_fold[fold_i].append(fit)
    return [
        _collect_fold(by_fold[i], plan["all_depths"], plan["constrained_additive"],
                      plan["constrained_depths"])
        for i in range(len(splits))
    ]


def _build_bracket_result(plan: Dict, fold_curves: Sequence[Dict],
                          stacklevel: int = 3) -> BracketResult:
    """The bracket's result from a plan and its fold curves: the two arms, the
    iteration records of every fit of the run, and the projection fields."""
    X, full_depth, all_depths = plan["X"], plan["full_depth"], plan["all_depths"]
    depth1_scores = _scores(1, [fold_curve[1] for fold_curve in fold_curves])
    full_scores = _scores(full_depth, [fold_curve[full_depth] for fold_curve in fold_curves])
    R2_full = full_scores.r2_mean

    notes = []
    fit_keys = (all_depths + (["constrained"] if plan["constrained_additive"] else [])
             + [f"constrained_d{depth}" for depth in _fitted_constrained_depths(plan)])
    n_iter = {key: [fold_curve["n_iter"][key] for fold_curve in fold_curves] for key in fit_keys}
    n_kept = {key: [fold_curve["n_kept"][key] for fold_curve in fold_curves] for key in fit_keys}
    n_capped = {
        key: sum(
            fold_curve["n_iter"][key] >= fold_curve["max_iter"][key] for fold_curve in fold_curves
        )
        for key in fit_keys
    }
    if any(n_capped.values()):
        where = ", ".join(
            f"depth {key}: {k}/{len(fold_curves)}" for key, k in n_capped.items() if k
        )
        message = (f"early stopping did not trigger before max_iter on some folds ({where}); "
               "those fits are not converged, raise ORDECOMP_MAX_ITER")
        notes.append(message)
        warnings.warn(message, RuntimeWarning, stacklevel=stacklevel)

    return BracketResult(
        depth1_scores=depth1_scores,
        full_scores=full_scores,
        R2_full=R2_full,
        unexplained=float(1.0 - R2_full),
        n_features=X.shape[1],
        n_samples=X.shape[0],
        full_depth=full_depth,
        notes=notes,
        n_iter=n_iter,
        n_kept=n_kept,
        n_capped=n_capped,
        test_train_ratio=plan["test_train_ratio"],
        score_name="D" if plan.get("loss", "squared_error") == "log_loss" else "R2",
        **_bracket_fields(fold_curves, R2_full, plan.get("noise_ceiling")),
    )


def _bracket_fields(fold_curves, R2_full, noise_ceiling) -> Dict:
    """The result's bracket fields from the per-fold projection numbers, or nothing
    when the run did not fit the projection (no ``bracket=True``)."""
    fold_brackets = [fold_curve["bracket"] for fold_curve in fold_curves if "bracket" in fold_curve]
    if not fold_brackets:
        return {}
    gains = [fold_bracket["gain"] for fold_bracket in fold_brackets]
    projection_r2 = [fold_bracket["r2_proj"] for fold_bracket in fold_brackets]
    projection_r2_train_rows = [fold_bracket["r2_proj_train_rows"] for fold_bracket in fold_brackets]
    leak = max(fold_bracket["leak"] for fold_bracket in fold_brackets)
    if leak > LEAK_WARNING_THRESHOLD:
        warnings.warn(f"additive projection incomplete on some fold (leak R2 {leak:.3f} > "
                      f"{LEAK_WARNING_THRESHOLD}); the slack term on those folds is large",
                      RuntimeWarning)
    # R2_ceiling = 1 is always valid. A supplied ceiling below the R2 the full model already
    # attains cannot be right (the noise estimate is overstated) and is discarded.
    ceiling = 1.0
    if noise_ceiling is not None and np.isfinite(noise_ceiling) and noise_ceiling > R2_full:
        ceiling = float(min(1.0, noise_ceiling))
    slacks = [
        _slack(fold_bracket.get("leak_share", 0.0), fold_bracket["r2_proj"], ceiling)
        for fold_bracket in fold_brackets
    ]
    return dict(
        bracket_gain=float(np.mean(gains)),
        bracket_gain_folds=[float(gain) for gain in gains],
        bracket_slack=float(np.mean(slacks)),
        bracket_slack_folds=[float(value) for value in slacks],
        leak_share_folds=[
            float(fold_bracket.get("leak_share", 0.0)) for fold_bracket in fold_brackets
        ],
        r2_projection=float(np.mean(projection_r2)),
        r2_projection_folds=[float(value) for value in projection_r2],
        r2_projection_train_rows=float(np.mean(projection_r2_train_rows)),
        r2_projection_train_rows_folds=[float(value) for value in projection_r2_train_rows],
        projection_leak_train_rows=float(
            max(fold_bracket["leak_train_rows"] for fold_bracket in fold_brackets)),
        projection_leak=float(leak),
        residual_share=float(
            np.mean([fold_bracket["residual_share"] for fold_bracket in fold_brackets])
        ),
        noise_ceiling=ceiling,
    )


def _run_fits(plans: Sequence[Dict], n_jobs: int = 1) -> List[List[Dict]]:
    """Run the fits of one or more planned ladders in ONE worker pool.

    Several ladders that would each leave workers idle share the pool,
    and the slowest fits of every ladder go first.

    Each fit's seed is fixed by its own ladder and fold, so every result is identical to
    the one a separate call would give.

    Returns each plan's fold curves, in the order of ``plans``."""
    queue = [
        (ladder_index, task_index)
        for ladder_index, plan in enumerate(plans)
        for task_index in range(len(plan["tasks"]))
    ]
    # fit rank first (tasks are listed fit by fit), so depth 1 of every ladder leads
    task_rank = {
        (ladder_index, task_index): task_index // max(1, len(plans[ladder_index]["splits"]))
        for ladder_index, task_index in queue
    }
    queue.sort(key=lambda item: (task_rank[item], item[0], item[1]))
    schedule = estimator_config()             # resolved here, not in the workers
    fit_results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_on_fold)(
            plans[ladder_index]["X"],
            plans[ladder_index]["y"],
            plans[ladder_index]["splits"][plans[ladder_index]["tasks"][task_index][0]][0],
            plans[ladder_index]["splits"][plans[ladder_index]["tasks"][task_index][0]][1],
            plans[ladder_index]["tasks"][task_index][1],
            plans[ladder_index]["full_depth"],
            plans[ladder_index]["random_state"] + plans[ladder_index]["tasks"][task_index][0],
            schedule,
            plans[ladder_index].get("bracket", False),
            plans[ladder_index].get("loss", "squared_error"),
        )
        for ladder_index, task_index in queue
    )
    fits: List[List] = [[None] * len(plan["tasks"]) for plan in plans]
    for (ladder_index, task_index), fit in zip(queue, fit_results):
        fits[ladder_index][task_index] = fit
    return [_fold_curves(plan, plan_fits) for plan, plan_fits in zip(plans, fits)]


def nonadditivity_bracket(
    X: pd.DataFrame,
    y: Sequence[float],
    noise_ceiling: Optional[float] = None,
    n_splits: int = 5,
    n_repeats: int = 2,
    random_state: int = 0,
    splits: Optional[Sequence] = None,
    n_jobs: int = 1,
    full_depth: int = 8,
    loss: str = "squared_error",
) -> BracketResult:
    """The held-out bracket on the nonadditive fraction.

    Three models per fold under ``n_splits`` x ``n_repeats`` cross-validation: the
    depth-1 arm (additive by construction), the full model (depth ``full_depth``),
    and the full model's additive projection, fitted once on every row for the lower
    bound and once without the test rows for the upper bound. Equal, number for number, to
    ``depth_ladder(X, y, max_ladder_depth=1, bracket=True, ...).bracket``. Read the result as:

    - ``N_lo`` and ``N_up``: the reported bracket, ``[N_lo, N_up]``,
      each end at the nominal one-sided ``BRACKET_CONFIDENCE`` level.
      ``N_lo > 0`` is the corrected one-sided t test of the gain less the slack, and
      the lower bound is significant when it holds.
    - ``N_lo_mean``: the fold-mean lower bound. It holds in expectation, is the more
      powerful reading, and is reported beside the bracket. ``N_up_mean`` is the
      fold-mean upper bound.
    - ``N_1``: the depth-1 reading, signed, reported beside the bracket and not a
      point inside it.
    - ``resolved``: whether ``R2_full`` clears twice its fold-to-fold SD. The bracket
      is valid either way and is wide when it does not. ``N_1`` is not quoted for an
      unresolved dataset.

    ``noise_ceiling`` is R2_ceiling of docs/method.md, an upper bound on the
    explainable fraction of the response variance:

    - ``None`` means 1, which is always valid but charges all unexplained variance to
      possible nonadditive signal, so the bracket is wide when ``R2_full`` is low.
    - Supply a ceiling only when it is an upper bound, for example from replicate
      measurements.
    - A ceiling at or below ``R2_full`` is discarded.

    ``loss="log_loss"`` (experimental) is the bracket for a 0/1 response, with
    deviance explained in place of R2 and ``noise_ceiling`` a bound on the explainable
    deviance share; see :func:`ordecomp.ladder.depth_ladder`.

    ``result_summary`` flattens the result into one row."""
    plan = _plan_run(
        X, y, max_ladder_depth=1, full_depth=full_depth, n_splits=n_splits,
        n_repeats=n_repeats, random_state=random_state, splits=splits, bracket=True,
        noise_ceiling=noise_ceiling, loss=loss)
    return _build_bracket_result(plan, _run_fits([plan], n_jobs=n_jobs)[0])
