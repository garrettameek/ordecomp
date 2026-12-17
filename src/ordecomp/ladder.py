"""The within-family ladder (optional): fits at intermediate tree depths.

A gradient-boosted tree ensemble whose trees have maximum depth K can represent
interactions of order at most K, since a leaf of a depth-K tree is a product of
at most K split indicators, each a 0/1 function of a single feature (Friedman,
2001; Friedman & Popescu, 2008). With ``max_ladder_depth >= 2`` the ladder adds rungs
at depth 2, 3, ... and reports cumulative held-out R2 differences

    D_1        = R2(depth 1)
    D_k        = R2(depth k) - R2(depth k-1)
    D_higher   = R2(full)   - R2(depth K)

and ``D_share`` = D_k / R2(full).

These are readings of ONE model family. A rung difference is not an estimate of the
variance at interaction order k:

- A shallow rung that under-fits leaves signal for the next rung to pick up.

No per-order share is claimed from them. Order-resolved bounds belong to the order-k
bracket (:func:`ordecomp.projection.order_projection`), which is not validated for
publication.

An independent cross-check for orders 1 and 2 is provided by Explainable Boosting
Machines (additive EBM vs. GA2M with pairwise terms), a different model family
(:mod:`ordecomp.ebm`).

The run itself (the plan and the worker pool) is in :mod:`ordecomp.bracket`. A ladder
run returns a :class:`LadderResult`, which carries the run's
:class:`~ordecomp.bracket.BracketResult` as ``.bracket``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .bracket import (BracketResult, _build_bracket_result, _fitted_constrained_depths,
                      _plan_run, _run_fits, _scores)
from .result import FoldScores


@dataclass
class LadderResult:
    """Held-out fits of a run with rungs at depths 1 to ``max_ladder_depth`` under the full
    model.

    The attributes:
        - ``bracket``: the same run's :class:`~ordecomp.bracket.BracketResult`, with the two
          arms, ``N_1`` and, with ``bracket=True``, the bounds
        - ``D`` and ``D_share``: within-family readings, not per-order shares"""
    bracket: BracketResult
    depths: List[int]                       # [1, 2, ..., max_ladder_depth]
    scores_by_depth: Dict[int, FoldScores]  # cumulative R2(depth<=K)
    max_ladder_depth: int
    D: Dict[str, float]                     # {"D1":.., "D2":.., "D3":.., "D_higher":..}
    D_std: Dict[str, float]
    D_share: Dict[str, float]               # each D_k / R2_full; a within-family reading
    notes: List[str] = field(default_factory=list)
    # --- constrained additive model (populated when constrained_additive=True) ---------
    # r2_constrained: held-out R2 of an interaction-CONSTRAINED additive model
    # at the full depth. The depth-1 arm is additive only incidentally (a stump
    # is a one-feature function); the constrained model is additive by
    # construction but far more flexible per feature. The pair is a
    # specification range, not the held-out bracket.
    r2_constrained: Optional[float] = None
    r2_constrained_std: Optional[float] = None
    # --- the best additive model in hand, selected per fold ----------------------
    # Populated when depth_ladder(..., constrained_depths=...) was used:
    # held-out R2 of the interaction-constrained model at each requested depth,
    # and the held-out R2 of the model each fold SELECTED on its own internal
    # validation split ("r2_constrained_selected"; the chosen depths per fold are in
    # "selected_depths"). Deep single-feature trees overfit smooth main
    # effects, so the full-depth constrained additive model is often the WORST additive
    # model available and reads high; the depth-1 arm reads low where
    # a main effect is sharp. Selecting the depth per fold on the internal split
    # gives a best additive fit that is neither, and stays out-of-sample.
    constrained_by_depth: Dict[int, "FoldScores"] = field(default_factory=dict)
    r2_constrained_selected: Optional[float] = None
    r2_constrained_selected_std: Optional[float] = None
    selected_depths: List[int] = field(default_factory=list)

    @property
    def N_constrained(self) -> Optional[float]:
        """Nonadditive fraction from the interaction-constrained additive rung.
        ``None`` unless the result was computed with ``constrained_additive=True``."""
        if self.r2_constrained is None:
            return None
        r2_full = self.bracket.R2_full
        return float(1.0 - self.r2_constrained / r2_full) if r2_full > 1e-9 else float("nan")

    @property
    def N_best(self) -> Optional[float]:
        """Nonadditive fraction against the best additive model in hand: the
        interaction-constrained rung at the depth each fold selected on its
        internal validation split (``constrained_depths``). ``None`` unless the
        result was computed with ``constrained_depths``."""
        if self.r2_constrained_selected is None:
            return None
        r2_full = self.bracket.R2_full
        return (
            float(1.0 - self.r2_constrained_selected / r2_full)
            if r2_full > 1e-9
            else float("nan")
        )

    @property
    def additive_best_depth(self) -> Optional[int]:
        """The constrained-model depth the folds selected most often (ties: the
        shallower), or ``None``."""
        if not self.selected_depths:
            return None
        counts: Dict[int, int] = {}
        for depth in self.selected_depths:
            counts[depth] = counts.get(depth, 0) + 1
        return int(sorted(counts, key=lambda depth: (-counts[depth], depth))[0])

    @property
    def N_additive_range(self) -> Optional[Tuple[float, float]]:
        """``(min, max)`` of the two additive-model readings, ``N_1`` and ``N_constrained``.

        It is a specification range from ``constrained_additive=True``. It is not the held-out
        bracket: for that, use ``bracket.N_lo`` and ``bracket.N_up`` with ``bracket=True``."""
        if self.r2_constrained is None:
            return None
        depth1_reading, constrained_reading = self.bracket.N_1, self.N_constrained
        return (min(depth1_reading, constrained_reading), max(depth1_reading, constrained_reading))

    def as_frame(self) -> pd.DataFrame:
        rows = []
        for key in list(self.D.keys()):
            rows.append(
                {
                    "component": key,
                    "delta_R2": self.D[key],
                    "delta_R2_std": self.D_std.get(key, np.nan),
                    "share_of_explained": self.D_share.get(key, np.nan),
                }
            )
        rows.append({"component": "R2_full", "delta_R2": self.bracket.R2_full,
                     "delta_R2_std": self.bracket.full_scores.r2_std,
                     "share_of_explained": 1.0})
        rows.append({"component": "unexplained", "delta_R2": self.bracket.unexplained,
                     "delta_R2_std": np.nan, "share_of_explained": np.nan})
        if self.r2_constrained is not None:
            rows.append({"component": "R2_constrained",
                         "delta_R2": self.r2_constrained,
                         "delta_R2_std": self.r2_constrained_std,
                         "share_of_explained": np.nan})
        return pd.DataFrame(rows)


def _build_ladder_result(plan: Dict, fold_curves: Sequence[Dict]) -> LadderResult:
    """The ladder's result from a plan and its fold curves: the run's bracket result,
    the rung differences and the constrained additive models."""
    bracket = _build_bracket_result(plan, fold_curves, stacklevel=4)
    depths, full_depth = plan["depths"], plan["full_depth"]
    clamp_negative = plan["clamp_negative"]
    R2_full = bracket.R2_full
    scores_by_depth: Dict[int, FoldScores] = {
        depth: _scores(depth, [fold_curve[depth] for fold_curve in fold_curves])
        for depth in depths
    }

    # per-fold deltas -> mean & std
    def _delta_series(hi: int, lo: Optional[int]) -> np.ndarray:
        out = []
        for fold_curve in fold_curves:
            baseline = fold_curve[lo] if lo is not None else 0.0
            out.append(fold_curve[hi] - baseline)
        return np.asarray(out)

    D: Dict[str, float] = {}
    D_std: Dict[str, float] = {}
    previous_depth = None
    for depth in depths:
        gain_folds = _delta_series(depth, previous_depth)
        D[f"D{depth}"] = float(np.mean(gain_folds))
        D_std[f"D{depth}"] = float(np.std(gain_folds))
        previous_depth = depth
    # the full model's gain over the deepest rung
    higher_gain_folds = _delta_series(full_depth, depths[-1])
    D["D_higher"] = float(np.mean(higher_gain_folds))
    D_std["D_higher"] = float(np.std(higher_gain_folds))

    # By default negative rung gains are RETAINED (clamp_negative=False): a deeper
    # rung occasionally scores below a shallower one by chance, most often at the
    # noise-dominated tail of small series, and clipping those to zero would bias
    # the deeper rung differences (and the beyond-pairwise reading) upward.
    # The bracket and N_1 read the depth-1 arm's own scores, not D1, so clamping
    # never reaches them. Set clamp_negative=True only for display convenience; it
    # moves the beyond-pairwise reading only slightly.
    if clamp_negative:
        for k in D:
            if D[k] < 0:
                D[k] = 0.0

    denominator = R2_full if R2_full > 1e-9 else np.nan
    D_share = {
        k: (gain / denominator if denominator == denominator else np.nan) for k, gain in D.items()
    }

    notes = []
    # noise flags
    cumulative_r2 = [scores_by_depth[depth].r2_mean for depth in depths] + [R2_full]
    if any(cumulative_r2[i + 1] + 1e-6 < cumulative_r2[i] for i in range(len(cumulative_r2) - 1)):
        notes.append(
            "Cumulative R2 is not perfectly monotone across the ladder; small "
            "non-monotonicities are CV noise and are retained in the reported "
            "D_k. Set clamp_negative=True to clip them."
        )

    r2_add_cst = r2_add_cst_std = None
    if plan["constrained_additive"]:
        fold_scores = [fold_curve["constrained"] for fold_curve in fold_curves]
        r2_add_cst = float(np.mean(fold_scores))
        r2_add_cst_std = float(np.std(fold_scores))
    constrained_by_depth: Dict[int, FoldScores] = {}
    r2_add_sel = r2_add_sel_std = None
    selected_depths: List[int] = []
    fitted_constrained_depths = _fitted_constrained_depths(plan)
    if fitted_constrained_depths:
        for depth in fitted_constrained_depths:
            fold_scores = [fold_curve[f"constrained_d{depth}"] for fold_curve in fold_curves]
            constrained_by_depth[depth] = _scores(depth, fold_scores)
        fold_scores = [fold_curve["add_sel"] for fold_curve in fold_curves]
        r2_add_sel, r2_add_sel_std = float(np.mean(fold_scores)), float(np.std(fold_scores))
        selected_depths = [int(fold_curve["add_sel_depth"]) for fold_curve in fold_curves]

    return LadderResult(
        bracket=bracket,
        depths=depths,
        scores_by_depth=scores_by_depth,
        max_ladder_depth=plan["max_ladder_depth"],
        D=D,
        D_std=D_std,
        D_share=D_share,
        notes=notes,
        r2_constrained=r2_add_cst,
        r2_constrained_std=r2_add_cst_std,
        constrained_by_depth=constrained_by_depth,
        r2_constrained_selected=r2_add_sel,
        r2_constrained_selected_std=r2_add_sel_std,
        selected_depths=selected_depths,
    )


def depth_ladders(runs: Sequence[Dict], n_jobs: int = 1) -> List[LadderResult]:
    """Several ladders fitted in one worker pool.

    ``runs`` is a sequence of keyword dictionaries, each the arguments of one
    :func:`depth_ladder` call (``X`` and ``y`` required, ``n_jobs`` not accepted: the pool
    is shared).

    Returns the results in the same order, each identical to what its own call would
    return.

    Use it when many ladders run back to back (synthetic draws, subsamples, feature sets),
    because one ladder alone cannot keep more than a few tens of workers busy."""
    ready: Dict[int, pd.DataFrame] = {}  # ladders that share one X share one copy of it
    plans = []
    for run_kwargs in runs:
        run_kwargs = dict(run_kwargs)
        X = run_kwargs.pop("X")
        if id(X) not in ready:
            ready[id(X)] = X.reset_index(drop=True)
        plans.append(_plan_run(ready[id(X)], _reset_index=False, **run_kwargs))
    return [
        _build_ladder_result(plan, fold_curves)
        for plan, fold_curves in zip(plans, _run_fits(plans, n_jobs=n_jobs))
    ]


def depth_ladder(
    X: pd.DataFrame,
    y: Sequence[float],
    max_ladder_depth: int = 3,
    full_depth: int = 8,
    n_splits: int = 5,
    n_repeats: int = 2,
    random_state: int = 0,
    clamp_negative: bool = False,
    splits: Optional[Sequence] = None,
    n_jobs: int = 1,
    constrained_additive: bool = False,
    constrained_depths: Optional[Sequence[int]] = None,
    bracket: bool = False,
    noise_ceiling: Optional[float] = None,
    loss: str = "squared_error",
) -> LadderResult:
    """Fit the depth-1 rung, the rungs up to ``max_ladder_depth`` and the full model
    under one cross-validation, and return their held-out scores.

    This is the general entry point:
        - For the bracket alone, from three fits per fold, use
          :func:`~ordecomp.bracket.nonadditivity_bracket`, which runs the same fits as
          ``max_ladder_depth=1`` with ``bracket=True``.
        - With ``max_ladder_depth >= 2`` the extra rungs give the within-family ladder
          ``D_k`` (see the module docstring for why those are not per-order shares).
        - Its defaults (``max_ladder_depth=3``, ``bracket=False``) are kept as they are
          because other code calls them (docs/stability.md).

    Returns a :class:`LadderResult`: cumulative cross-validated R^2 per rung with
    fold-wise error bars, and the run's two arms and bounds as ``result.bracket``.

    ``splits`` optionally supplies a precomputed iterable of ``(train_idx,
    test_idx)`` index arrays (e.g. scaffold-grouped folds); when given it
    overrides the default random ``RepeatedKFold`` so validation can be made
    analog-aware.

    ``constrained_additive`` additionally fits an *interaction-constrained* additive model
    at ``full_depth`` (``interaction_cst=[[0], [1], ...]``, scikit-learn >= 1.2), giving a
    second additive score and hence a second depth-1-style reading. It costs one extra fit
    per fold.

    How the two additive models differ:
        - The depth-1 arm is additive only because of its single split, which also caps
          per-feature flexibility.
        - The constrained model keeps the model additive while letting each main effect use
          the full depth budget.

    The pair is a specification range, not the held-out bracket (``result.bracket.N_1``,
    ``result.N_constrained``, ``result.N_additive_range``).

    ``constrained_depths`` (implies ``constrained_additive``) fits the constrained model at
    each listed depth as well, e.g. ``(1, 2, 3, 4)``, and lets every fold pick the depth
    that scored best on its own internal validation split. It costs one extra fit per fold
    per listed depth.

    What it adds to the result:
        - ``result.r2_constrained_selected``: the held-out R2 of that selected model
        - ``result.N_best``: the reading against it, the best additive model in hand

    The two fixed specifications fail in opposite directions (docs/usage.md, Constrained
    additive readings), and ``N_best`` is the reading to pay attention to when they
    disagree. None of the three is a bound; the bracket is the result to report.

    Sample-size caveat
    ------------------
    Every held-out reading here is *detectability*-limited: at fixed truth it is
    attenuated when n is small or p is large. ``N_lo`` stays a valid lower bound but
    gives up most at small n, so ``N_lo = 0`` means nonadditivity was not
    detected, not that the response is additive. See :mod:`ordecomp.calibration`
    for the learning-curve and subsample-interval tools, and never compare readings
    across feature sets of different dimension without a matched-dimension control
    (:mod:`ordecomp.bases`).

    ``bracket=True`` also fits, on every fold, the full model's additive projection (see
    :mod:`ordecomp.projection`) and reports the bounds on the nonadditive fraction, which
    hold at any level of training. It costs two to five spline GAMs plus one short
    single-feature tree fit per fold.

    The bounds:
        - ``N_lo`` and ``N_lo_mean``: from the full model's held-out gain over its own
          projection less the completeness slack
        - ``N_up``: from ``A_lo``, the best additive R2 in hand at a one-sided confidence
          level (the fold-mean bound is ``N_up_mean``)

    The reported bracket is ``[N_lo, N_up]``.

    ``noise_ceiling`` is docs/method.md's R2_ceiling, an upper bound on the explainable
    fraction of variance. ``None`` means 1 (always valid). A ceiling at or below the full
    model's R2 is discarded.

    ``loss`` (EXPERIMENTAL) selects the objective of both arms:
        - ``"squared_error"`` (the default) is the regression estimator above, unchanged.
        - ``"log_loss"`` fits a 0/1 response with a binomial objective and scores every fit
          by held-out deviance explained, ``1 - L(model) / L(base rate)``, in place of R2.

    Under ``"log_loss"``:
        - The bracket's projection is fitted on the logit scale
          (:func:`~ordecomp.projection.additive_logit_projection`).
        - ``noise_ceiling`` is an upper bound on the explainable deviance share (1 is
          always valid).
        - The result keeps the ``r2_*`` attribute names and reports ``score_name="D"``.
        - The upper bound carries over from regression exactly. Whether the lower bound
          does is open (see the block comment in :mod:`ordecomp.projection`).
        - It is binary only, and experimental.
    """
    plan = _plan_run(
        X, y, max_ladder_depth=max_ladder_depth, full_depth=full_depth, n_splits=n_splits,
        n_repeats=n_repeats, random_state=random_state, clamp_negative=clamp_negative,
        splits=splits, constrained_additive=constrained_additive,
        constrained_depths=constrained_depths, bracket=bracket,
        noise_ceiling=noise_ceiling, loss=loss)
    return _build_ladder_result(plan, _run_fits([plan], n_jobs=n_jobs)[0])
