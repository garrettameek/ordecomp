"""Estimates of how long a run will take.

Two separate things live here.

The timing test (``--timing-test``, and the lines a normal run
prints before each slow step) is a measurement. It times a few units of the real work, on
the real data and this machine, and multiplies by the number of units the step runs. Each
unit is timed with the number of threads one worker process will get.

A *fold* is one train/test split of cross-validation. A run has ``n_splits * n_repeats``
folds.

What one unit is, step by step:
    - Core fits (the depth-1 and full models, plus any ladder depths asked for): one fold,
      in which every model is fitted and, with the bracket on, the full model's additive
      projection. The rerun on the reduced set of de-correlated features is counted the
      same way.
    - Null (optional): one fold fitted to a simulated additive response. There are
      ``n_null`` reruns of all the folds. The deep models stop early on an additive
      response, so a null fold can be several times cheaper than a real one and is timed
      on its own.
    - Detection floor (optional): the same fits on simulated data of the same shape,
      ``7 * n_draws`` runs that share one worker pool.
    - H-statistic ranking: one evaluation of a partial dependence. The step fits the full
      model once on all the data, then makes one evaluation per feature, per pair and per
      scanned triple. It runs in the main process, so the worker count does not matter.
    - Performance importance: one cross-validated fit. There are
      ``1 + n_pairs + 2 * n_triples`` of them.
    - EBM cross-check: one fold, in which an additive EBM and one with pairwise terms
      (GA2M) are fitted.

Because every unit is timed on the spot, the estimate follows the hardware, the data, the
settings and the worker count, with no stored constants. It costs between a fraction of a
percent and a few percent of the run. ``benchmark/time_slow_steps.py`` checks the
estimates against measured times.

The advice (:func:`timing_advice`) is not a measurement. It is a rough projection from
timings on one reference machine. It is used only to decide whether a run looks long
enough to suggest the timing test first, and to name the number of rows at which that
starts.
"""
from __future__ import annotations

from contextlib import contextmanager
from math import comb
from time import perf_counter
from typing import Optional, Tuple, TypedDict

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# workers, threads and wall time
# ---------------------------------------------------------------------------
def effective_workers(n_jobs: Optional[int]) -> int:
    """The number of worker processes that ``Parallel(n_jobs=n_jobs)`` can keep busy.

    It is joblib's own count, capped at the CPUs this process is allowed to use. That cap
    respects the limits set by a container or a job scheduler, which
    ``os.cpu_count()`` ignores. In a SLURM job given 8 of a node's 28 cores the effective
    number of workers is 8.
    """
    if n_jobs is None or n_jobs == 1:
        return 1
    from joblib import cpu_count, effective_n_jobs
    cores = max(1, cpu_count())
    if n_jobs == 0:                      # read as all cores
        return cores
    return max(1, min(effective_n_jobs(n_jobs), cores))


@contextmanager
def _worker_conditions(workers: int):
    """Limit the threads to what one joblib worker will get, while a unit is timed.

    A fit that runs alone uses every core through OpenMP. A worker process gets
    ``cores // workers`` threads. Timing a unit with every thread and then dividing by the
    worker count would count the same cores twice.
    """
    if workers <= 1:
        yield
        return
    from joblib import cpu_count
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=max(1, cpu_count() // workers)):
        yield


def _wall(n_tasks: int, task_seconds: float, workers: int) -> float:
    """Wall time of ``n_tasks`` spread over ``workers`` processes. Workers beyond
    the number of tasks do not help.
    """
    if n_tasks <= 0:
        return 0.0
    return n_tasks * task_seconds / max(1, min(workers, n_tasks))


def human_time(seconds: float) -> str:
    """A short readable duration: '~8 s', '~2.4 min', '~1.3 h'."""
    if seconds < 1:
        return "<1 s"
    if seconds < 90:
        return f"~{round(seconds)} s"
    if seconds < 5400:
        return f"~{seconds / 60:.1f} min"
    return f"~{seconds / 3600:.1f} h"


# A run is split into one task per fold and model, and the slowest tasks start first. No
# number of workers can make the run shorter than its longest task. The constant below is
# the length of that task in fold times, where one fold time is the mean time to fit every
# model on one fold.
#
# The value 1.4 was measured on runs with four tree depths. There the longest task was the
# depth-1 fit on a slow fold (docs/timing.md, The timing test). The default run fits two
# models, and its longest task is nearer 1.0 fold times. So with many workers the estimate
# comes out slightly long.
LONGEST_TASK_IN_FOLD_TIMES = 1.4


def _fits_wall(n_runs: int, folds: int, fold_seconds: float, workers: int,
               pooled: bool = False) -> float:
    """Wall time of ``n_runs`` runs, each a set of cross-validated fits over ``folds`` folds.
    With ``pooled`` the runs share one worker pool (``depth_ladders``). Otherwise they run one
    after another.
    """
    if n_runs <= 0 or folds <= 0:
        return 0.0
    work = folds * fold_seconds
    if workers <= 1:
        return n_runs * work
    longest = LONGEST_TASK_IN_FOLD_TIMES * fold_seconds
    if pooled:
        return max(n_runs * work / workers, longest)
    return n_runs * max(work / workers, min(longest, work))


def _workers_note(workers: int, n_tasks: int) -> str:
    used = max(1, min(workers, n_tasks))
    return f", ÷{used} workers" if used > 1 else ""


# ---------------------------------------------------------------------------
# cross-validated runs of the fits: core, de-correlated, null, detection floor
# (the record keys "ladder" and "ladder_declustered" keep the name these fits had before
# two models became the default)
# ---------------------------------------------------------------------------
CALIBRATION_FOLDS = 2        # folds timed per unit; fold times vary, one is too few


def _timed_fold(X, y, train_rows, test_rows, keys, full_depth, seed, schedule,
                bracket=False) -> float:
    """Seconds to fit and score every model of one fold and, with ``bracket``, the full
    model's additive projection. ``schedule`` holds the caller's estimator settings. Defined
    at module level so that worker processes can run it.
    """
    from .folds import _fit_on_fold
    start_time = perf_counter()
    for key in keys:
        _fit_on_fold(X, y, train_rows, test_rows, key, full_depth, seed, schedule, bracket)
    return perf_counter() - start_time


def _load_factor(task, alone_seconds: float, workers: int) -> float:
    """How much slower one unit runs when every worker is busy than when it runs alone.

    ``task`` is a joblib ``delayed`` call that returns its own elapsed seconds. ``workers``
    copies of it are run at once. Their median time is divided by ``alone_seconds``, the time
    of the same unit run alone with the same number of threads.

    A unit timed on an idle machine is too optimistic for a parallel run. Busy workers compete
    for memory and cache, and for hardware threads where a core carries two. In our checks the
    factor was about 1.2 with four workers on four cores. It is never below 1.
    """
    if workers <= 1 or alone_seconds <= 0:
        return 1.0
    from joblib import Parallel
    elapsed = Parallel(n_jobs=workers)(task for _ in range(workers))
    return max(1.0, float(np.median(elapsed)) / alone_seconds)


def time_fold(X: pd.DataFrame, y, *, max_ladder_depth: int = 3, full_depth: int = 8,
              n_splits: int = 5, random_state: int = 0, workers: int = 1,
              calib_folds: int = CALIBRATION_FOLDS, bracket: bool = False) -> float:
    """Seconds one cross-validation fold takes on ``(X, y)``: every model fitted and scored,
    plus the additive projection when ``bracket`` is on.

    How it is measured:
        1) The first ``calib_folds`` folds of the run's own split are timed, with a worker's
           number of threads, and averaged.
        2) With more than one worker, the first fold is then run on every worker at once, and
           the average is scaled by how much that slowed it (:func:`_load_factor`).

    The result is a fold's time with the machine as busy as the run will make it.
    """
    from joblib import delayed
    from sklearn.model_selection import RepeatedKFold
    from .boosting import estimator_config
    from .folds import _fit_keys
    X = X.reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    splits = list(RepeatedKFold(n_splits=n_splits, n_repeats=1,
                                random_state=random_state).split(X))
    splits = splits[:max(1, min(calib_folds, len(splits)))]
    keys = _fit_keys(list(range(1, max_ladder_depth + 1)) + [full_depth])
    schedule = estimator_config()
    with _worker_conditions(workers):
        times = [
            _timed_fold(
                X, y, train_rows, test_rows, keys, full_depth, random_state + i, schedule, bracket
            )
            for i, (train_rows, test_rows) in enumerate(splits)
        ]
    train_rows, test_rows = splits[0]
    load = _load_factor(
        delayed(_timed_fold)(
            X, y, train_rows, test_rows, keys, full_depth, random_state, schedule, bracket
        ),
        times[0],
        workers,
    )
    return float(np.mean(times)) * load


def estimate_fits(X: pd.DataFrame, y, *, max_ladder_depth: int = 3, full_depth: int = 8,
                  n_splits: int = 5, n_repeats: int = 2, n_jobs: int = 1,
                  random_state: int = 0, n_runs: int = 1, pooled: bool = False,
                  fold_seconds: Optional[float] = None,
                  bracket: bool = False) -> Tuple[float, str]:
    """Estimate the wall time of ``n_runs`` runs, each a set of cross-validated fits that is
    parallel over its folds and models. Returns ``(seconds, description)``.

    The core fits and the rerun on the de-correlated features are one run each. The detection
    floor is many runs on simulated data, which share one worker pool (``pooled``).
    """
    workers = effective_workers(n_jobs)
    if fold_seconds is None:
        fold_seconds = time_fold(X, y, max_ladder_depth=max_ladder_depth, full_depth=full_depth,
                                 n_splits=n_splits, random_state=random_state,
                                 workers=workers, bracket=bracket)
    folds = n_splits * n_repeats
    estimate_seconds = _fits_wall(n_runs, folds, fold_seconds, workers, pooled=pooled)
    shape = f"{folds} folds ({n_splits} folds ×{n_repeats} repeats)"
    detail = ((f"{n_runs} runs of {shape}" + (" in one pool" if pooled else "")
               if n_runs != 1 else shape)
              + f", {fold_seconds:.1f} s per fold here"
              + (f", {workers} workers" if workers > 1 else ""))
    return estimate_seconds, detail


def estimate_null(X: pd.DataFrame, y, *, n_null: int = 25, max_ladder_depth: int = 3,
                  full_depth: int = 8, n_splits: int = 5, n_repeats: int = 1,
                  n_jobs: int = 1, random_state: int = 0, null_depth: int = 1,
                  fold_seconds: Optional[float] = None) -> Tuple[float, str]:
    """Estimate the wall time of the null step. Returns ``(seconds, description)``.

    The step fits one additive model to all the data, then runs ``n_null`` sets of
    ``n_splits * n_repeats`` folds on simulated responses, all in one worker pool.

    ``n_repeats`` here is the null's own number of repeats. The pipeline uses the analysis's
    ``n_repeats`` unless told otherwise, so pass that. The fold is timed on one simulated
    response, built the way ``ladder_null_calibration`` builds them.
    """
    from .boosting import _make_gbm
    workers = effective_workers(n_jobs)
    X_indexed = X.reset_index(drop=True)
    y_values = np.asarray(y, dtype=float)
    start_time = perf_counter()
    additive_model = _make_gbm(null_depth, random_state=random_state).fit(X_indexed, y_values)
    mean_fit_seconds = perf_counter() - start_time          # the step runs this once, serially
    if fold_seconds is None:
        f_add = additive_model.predict(X_indexed)
        y_null = f_add + np.random.default_rng(random_state).permutation(y_values - f_add)
        fold_seconds = time_fold(X_indexed, y_null, max_ladder_depth=max_ladder_depth,
                                 full_depth=full_depth, n_splits=n_splits,
                                 random_state=random_state + 1, workers=workers)
    estimate_seconds = mean_fit_seconds + _fits_wall(n_null, n_splits * n_repeats, fold_seconds,
                                          workers, pooled=True)
    detail = (f"{n_null} null runs of {n_splits * n_repeats} folds in one pool "
              f"({n_splits} folds ×{n_repeats} repeats), {fold_seconds:.1f} s per null fold here"
              + (f", {workers} workers" if workers > 1 else ""))
    return estimate_seconds, detail


# ---------------------------------------------------------------------------
# H-statistic ranking
# ---------------------------------------------------------------------------
def estimate_interactions(X: pd.DataFrame, y, *, full_depth: int = 8, random_state: int = 0,
                          anchor_size: int = 200, top_features_for_triples: int = 8,
                          max_triples: int = 60) -> Tuple[float, str]:
    """Estimate the wall time of the H-statistic step. Returns ``(seconds, description)``.

    The step:
        1) fits the full model once on all the data
        2) evaluates a partial dependence for every feature, every pair and each scanned triple

    Every evaluation predicts on the same grid of anchor and background rows, so they all
    cost the same. Two are timed. The cost grows with the number of trees in the fitted model.
    """
    from .boosting import _make_gbm
    from .interactions import _PDCache, _subsample
    X_indexed = X.reset_index(drop=True)
    y_values = np.asarray(y, dtype=float)
    p = X_indexed.shape[1]
    start_time = perf_counter()
    model = _make_gbm(full_depth, random_state=random_state).fit(X_indexed, y_values)
    fit_seconds = perf_counter() - start_time
    pool = min(p, top_features_for_triples)
    n_pd = p + (comb(p, 2) if p >= 2 else 0) + min(comb(pool, 3) if pool >= 3 else 0, max_triples)
    anchor_rows = _subsample(len(X_indexed), anchor_size, np.random.default_rng(random_state))
    cache = _PDCache(model, X_indexed, anchor_rows)
    keys = [(0,), (0, 1)] if p >= 2 else [(0,)]
    start_time = perf_counter()
    for k in keys:
        cache.pd(k)
    pd_seconds = (perf_counter() - start_time) / len(keys)
    return fit_seconds + n_pd * pd_seconds, (
        f"1 full-depth fit ({fit_seconds:.1f} s here) + {n_pd} partial-dependence "
        f"evaluations, {pd_seconds:.2f} s each here")


# ---------------------------------------------------------------------------
# performance: held-out ΔR² interaction importance
# ---------------------------------------------------------------------------
class PerfUnitCounts(TypedDict):
    """What :func:`perf_unit_counts` returns.

    The keys:
        - ``n_pairs`` and ``n_triples``: the pairs and triples scored
        - ``n_cv_evals``: ``1 + n_pairs + 2 * n_triples``
        - ``shortlisted``: True when there are more pairs than ``max_pairs_exhaustive``, so
          only ``n_pairs_shortlist`` of them are scored
        - ``triples_are_upper_bound``: True unless ``exhaustive_triples`` was set"""
    n_pairs: int
    n_triples: int
    n_cv_evals: int
    shortlisted: bool
    triples_are_upper_bound: bool


def perf_unit_counts(
    n_features: int,
    exhaustive_triples: bool = False,
    max_pairs_exhaustive: int = 210,
    n_pairs_shortlist: int = 25,
    top_features_for_triples: int = 9,
    max_triples: int = 40,
) -> PerfUnitCounts:
    """Count the cross-validated fits that ``performance_interaction_importance`` will run.

    The pair count is exact. Without ``exhaustive_triples`` the triple count is an upper
    bound. Triples are formed from a pool of features: those with the largest main effects
    together with those in the strongest pairs. The pool holds between 5 and
    ``top_features_for_triples`` features, depending on how much the two lists overlap, and
    that is not known until the pairs have been scanned.
    """
    n_pairs_total = comb(n_features, 2) if n_features >= 2 else 0
    shortlisted = n_pairs_total > max_pairs_exhaustive
    n_pairs = n_pairs_shortlist if shortlisted else n_pairs_total
    if exhaustive_triples:
        n_triples = comb(n_features, 3) if n_features >= 3 else 0
    else:
        pool = min(n_features, top_features_for_triples)
        n_triples = min(comb(pool, 3) if pool >= 3 else 0, max_triples)
    # 1 additive baseline + pairs + (full-triple + its-three-pairs) per triple
    n_cv_evals = 1 + n_pairs + 2 * n_triples
    return dict(n_pairs=n_pairs, n_triples=n_triples, n_cv_evals=n_cv_evals,
                shortlisted=shortlisted, triples_are_upper_bound=not exhaustive_triples)


def _singletons_except(groups, n_features):
    grouped_columns = set().union(*[set(group) for group in groups]) if groups else set()
    return [list(group) for group in groups] + [
        [column] for column in range(n_features) if column not in grouped_columns
    ]


def _timed_cv(X, y, interaction_groups, splits, depth, random_state, schedule) -> float:
    """Seconds for one cross-validated fit of a model whose interactions are limited to
    ``interaction_groups``. Defined at module level so that worker processes can run it.
    """
    from .perf_importance import _cv_folds_pred
    start_time = perf_counter()
    _cv_folds_pred(X, y, interaction_groups, splits, depth, random_state, schedule)
    return perf_counter() - start_time


def _time_units(X, y, depth, n_splits, random_state, group_size, workers: int = 1) -> float:
    """Mean seconds of one ``n_splits``-fold cross-validated fit in which a single group of
    ``group_size`` features may interact. That is the unit of the perf step: a pair when
    ``group_size`` is 2 and a triple when it is 3.

    How it is measured:
        - Up to three groups are timed, from the start, the middle and the end of the feature
          list.
        - The mean is used instead of the median. The step's cost is a sum, and a group that truly
          interacts takes longer to fit than one that does not. A median would drop the
          expensive ones.
        - One fit is run first and thrown away, so that start-up cost is not counted.
        - With more than one worker the result is scaled by :func:`_load_factor`.
    """
    from sklearn.model_selection import RepeatedKFold
    p = X.shape[1]
    if p < group_size:
        return 0.0
    splits = list(RepeatedKFold(n_splits=n_splits, n_repeats=1,
                                random_state=random_state).split(X))
    # distinct groups at the start / middle / end of the feature list
    starts = sorted({0, max(0, p // 2 - 1), p - group_size})
    groups = [tuple(range(start, start + group_size)) for start in starts]
    constraints = [_singletons_except([group], p) for group in groups]
    from joblib import delayed
    from .perf_importance import perf_estimator_config
    schedule = perf_estimator_config()
    with _worker_conditions(workers):
        # warmup, discarded
        _timed_cv(X, y, constraints[0], splits, depth, random_state, schedule)
        times = [
            _timed_cv(X, y, constraint, splits, depth, random_state, schedule)
            for constraint in constraints
        ]
    warm_task = delayed(_timed_cv)(X, y, constraints[0], splits, depth, random_state, schedule)
    load = _load_factor(warm_task, times[0], workers)
    return float(np.mean(times)) * load


def estimate_perf(
    X: pd.DataFrame, y, *, n_splits: int = 5, n_repeats: int = 1,
    exhaustive_triples: bool = False, n_jobs: int = 1, random_state: int = 0,
) -> Tuple[float, str]:
    """Estimate the wall time of the perf importance step. Returns ``(seconds, description)``."""
    from .perf_importance import INTERACTION_DEPTH
    unit_counts = perf_unit_counts(X.shape[1], exhaustive_triples=exhaustive_triples)
    workers = effective_workers(n_jobs)
    y_values = np.asarray(y, dtype=float)
    # _time_units times a single n_splits-fold pass; a repeated schedule costs
    # n_repeats times that.
    t_pair = n_repeats * _time_units(X, y_values, INTERACTION_DEPTH, n_splits, random_state,
                                     group_size=2, workers=workers)
    # the additive baseline runs serially, then the pairs in one parallel scan
    estimate_seconds = t_pair + _wall(unit_counts["n_pairs"], t_pair, workers)
    if unit_counts["n_triples"]:
        t_triple = n_repeats * _time_units(X, y_values, INTERACTION_DEPTH, n_splits,
                                           random_state + 100, group_size=3, workers=workers)
        # two parallel scans over the triples: the full triple, then its three pairs
        estimate_seconds += 2 * _wall(unit_counts["n_triples"], t_triple, workers)
    bound = "up to " if unit_counts["triples_are_upper_bound"] and unit_counts["n_triples"] else ""
    detail = (f"{bound}{unit_counts['n_cv_evals']} CV fits ({unit_counts['n_pairs']} pairs "
              f"+ {bound}{unit_counts['n_triples']} triples, ×{n_splits} folds"
              + (f" ×{n_repeats} repeats" if n_repeats != 1 else "") + ")"
              + _workers_note(workers, unit_counts["n_pairs"])
              + (" [pairs shortlisted; the H-statistic screen is not included]"
                 if unit_counts["shortlisted"] else "")
              + (" [exhaustive triples]" if exhaustive_triples else ""))
    return estimate_seconds, detail


# ---------------------------------------------------------------------------
# ebm / GA2M cross-check (needs the 'ebm' extra)
# ---------------------------------------------------------------------------
def estimate_ebm(
    X: pd.DataFrame, y, *, n_splits: int = 5, n_repeats: int = 1, random_state: int = 0,
) -> Tuple[Optional[float], str]:
    """Estimate the wall time of the EBM cross-check by timing two real folds.

    Returns ``(seconds, description)``. The seconds are ``None`` when the ``ebm`` extra is
    not installed. In each fold an additive EBM and one with pairwise terms (GA2M) are fitted.

    Two notes:
        - The cross-check runs its folds one after another, so ``n_jobs`` does not matter.
        - EBM's early stopping makes fold times differ severalfold on the same data. The
          estimate is good only to a factor of two or three.
    """
    try:
        from interpret.glassbox import ExplainableBoostingRegressor
    except Exception:
        return None, "install the 'ebm' extra to run/estimate (pip install 'ordecomp[ebm]')"
    from sklearn.model_selection import RepeatedKFold
    from .ebm import _ebm_fold
    X_indexed = X.reset_index(drop=True)
    y_values = np.asarray(y, dtype=float)
    splits = list(RepeatedKFold(n_splits=n_splits, n_repeats=1,
                                random_state=random_state).split(X_indexed))[:CALIBRATION_FOLDS]
    start_time = perf_counter()
    for i, (train_rows, test_rows) in enumerate(splits):
        _ebm_fold(X_indexed, y_values, train_rows, test_rows, seed=random_state + i)
    fold_seconds = (perf_counter() - start_time) / len(splits)
    folds = n_splits * n_repeats
    return folds * fold_seconds, (f"additive EBM + GA2M on {folds} folds "
                                  f"({n_splits} folds ×{n_repeats} repeats), "
                                  f"{fold_seconds:.1f} s per fold here; fold times vary "
                                  f"severalfold, so within 2-3x")


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
DETECTION_FLOOR_GRID_POINTS = 7        # len(calibration.detection_floor's default N_true_grid)


def report_estimates(
    X, y, *, run_perf, run_null, run_ebm, n_splits, max_ladder_depth, full_depth,
    n_null, exhaustive_triples, n_jobs, random_state, log, n_repeats: int = 1,
    null_n_repeats: Optional[int] = None, run_core: bool = False,
    run_declustered: bool = False, floor_draws: int = 0, run_interactions: bool = False,
    record: Optional[dict] = None, bracket: bool = False,
) -> float:
    """Print one estimate line per enabled step and return the total in seconds.

    A normal run calls this after its core fits, with ``run_core=False``, so only the remaining
    steps are listed. The timing test describes the whole run. It sets ``run_core``,
    ``run_declustered`` when the features form correlated groups, and ``floor_draws`` when the
    detection floor was asked for.

    ``record``, when given, is filled with ``{step: {"estimate_seconds", "detail"}}``. The
    step names match the run's ``timing`` block, so a run can store each estimate beside the
    time the step then took.

    With ``bracket``, the core folds are timed with the additive projection included, as the
    run fits them. The detection floor fits no projection but reuses that fold time, so its estimate is
    somewhat high when ``bracket`` is on.
    """
    total = 0.0

    def note(step, sec, detail):
        if record is not None:
            record[step] = dict(estimate_seconds=round(float(sec), 2), detail=detail)
    fit_kw = dict(max_ladder_depth=max_ladder_depth, full_depth=full_depth, n_splits=n_splits,
                     n_repeats=n_repeats, n_jobs=n_jobs, random_state=random_state)
    if run_core or run_declustered or floor_draws:
        fold_s = time_fold(X, y, max_ladder_depth=max_ladder_depth, full_depth=full_depth,
                           n_splits=n_splits, random_state=random_state,
                           workers=effective_workers(n_jobs), bracket=bracket)
        if run_core:
            seconds, detail = estimate_fits(X, y, fold_seconds=fold_s, **fit_kw)
            total += seconds
            note("ladder", seconds, detail)
            log(f"estimated core fits:           {human_time(seconds)}  ({detail})")
        if run_declustered:
            seconds, detail = estimate_fits(X, y, fold_seconds=fold_s, **fit_kw)
            total += seconds
            note("ladder_declustered", seconds, detail)
            log(f"estimated de-correlated fits:  up to {human_time(seconds)}  "
                "(same folds on the cluster representatives; fewer features, so no slower)")
        if floor_draws:
            seconds, detail = estimate_fits(
                X, y, fold_seconds=fold_s, pooled=True,
                n_runs=DETECTION_FLOOR_GRID_POINTS * floor_draws, **fit_kw)
            total += seconds
            note("detection_floor", seconds, detail)
            log(f"estimated detection floor:     {human_time(seconds)}  ({detail}; "
                "synthetic data of this shape, timed on the real data, so rough)")
    if run_interactions:
        seconds, detail = estimate_interactions(
            X, y, full_depth=full_depth, random_state=random_state
        )
        total += seconds
        note("interactions", seconds, detail)
        log(f"estimated H-statistic ranking: {human_time(seconds)}  ({detail})")
    if run_perf:
        seconds, detail = estimate_perf(X, y, n_splits=n_splits, n_repeats=n_repeats,
                                    exhaustive_triples=exhaustive_triples,
                                    n_jobs=n_jobs, random_state=random_state)
        total += seconds
        note("perf", seconds, detail)
        log(f"estimated perf importance:     {human_time(seconds)}  ({detail})")
    if run_null:
        seconds, detail = estimate_null(X, y, n_null=n_null, max_ladder_depth=max_ladder_depth,
                                    full_depth=full_depth, n_splits=n_splits,
                                    n_repeats=(n_repeats if null_n_repeats is None
                                               else null_n_repeats),
                                    n_jobs=n_jobs, random_state=random_state)
        total += seconds
        note("null", seconds, detail)
        log(f"estimated null calibration:    {human_time(seconds)}  ({detail})")
    if run_ebm:
        seconds, detail = estimate_ebm(X, y, n_splits=n_splits, n_repeats=n_repeats,
                                   random_state=random_state)
        if seconds is None:
            log(f"estimated EBM cross-check:     n/a  ({detail})")
        else:
            total += seconds
            note("ebm", seconds, detail)
            log(f"estimated EBM cross-check:     {human_time(seconds)}  ({detail})")
    return total


# ---------------------------------------------------------------------------
# advice: is this run long enough that the timing test should come first?
# ---------------------------------------------------------------------------
# Seconds for one cross-validation fold on one otherwise idle worker, for n rows:
#
#   a fold on the observed response   0.00097 * n^1.28
#   a fold on a null response         0.0053  * n^0.99
#
# Where these come from. Both were fitted to folds that trained four models (depths 1,
# 2, 3 and 8, all at learning rate 0.02, with no projection). They have deliberately not
# been refitted to the default run, which trains two. docs/timing.md gives the measurement
# and the reason. Refit when timings at larger n are in hand.
#
# They rest on one machine, one feature count and eight datasets, so treat them as good
# to a factor of two or three. They decide only whether the advice is printed. The
# timing test is the measurement.
_REFERENCE_OBSERVED_FOLD_TIMING = (0.00097, 1.28)
_REFERENCE_NULL_FOLD_TIMING = (0.0053, 0.99)
TIMING_ADVICE_THRESHOLD_SECONDS = 1800.0


def run_fold_equivalents(*, n_splits: int, n_repeats: int, n_jobs: int = 1,
                         run_declustered: bool = True, run_null: bool = False,
                         n_null: int = 25, null_n_repeats: Optional[int] = None,
                         floor_draws: int = 0, run_perf: bool = False, n_features: int = 0,
                         exhaustive_triples: bool = False) -> Tuple[float, float]:
    """Express a run's wall time as ``(observed folds, null folds)``, for the advice only. The
    unit of each is one fold of that kind fitted alone.

    How the steps are counted:
        - The detection floor's simulated runs count as observed folds.
        - A perf fit trains one model per fold. The reference fold trained four (see the
          comment above), so a perf fold counts as a quarter of an observed fold.
    """
    n_workers = effective_workers(n_jobs)
    folds = n_splits * n_repeats
    observed = _fits_wall(1 + bool(run_declustered), folds, 1.0, n_workers)
    if floor_draws:
        observed += _fits_wall(
            DETECTION_FLOOR_GRID_POINTS * floor_draws, folds, 1.0, n_workers, pooled=True
        )
    if run_perf and n_features >= 2:
        unit_counts = perf_unit_counts(n_features, exhaustive_triples=exhaustive_triples)
        observed += 0.25 * folds * (1 + _wall(unit_counts["n_pairs"], 1.0, n_workers)
                                    + 2 * _wall(unit_counts["n_triples"], 1.0, n_workers))
    null = 0.0
    if run_null:
        null_repeats = n_repeats if null_n_repeats is None else null_n_repeats
        null = _fits_wall(n_null, n_splits * null_repeats, 1.0, n_workers, pooled=True)
    return observed, null


def projected_seconds(n: int, observed_folds: float, null_folds: float) -> float:
    """Projected seconds of fitting for a run of this size on ``n`` rows, from the reference
    timings.
    """
    (observed_scale, observed_exponent), (null_scale, null_exponent) = (
        _REFERENCE_OBSERVED_FOLD_TIMING,
        _REFERENCE_NULL_FOLD_TIMING,
    )
    return (
        observed_folds * observed_scale * n**observed_exponent
        + null_folds * null_scale * n**null_exponent
    )


def advisory_n(observed_folds: float, null_folds: float = 0.0,
               limit_seconds: float = TIMING_ADVICE_THRESHOLD_SECONDS) -> int:
    """The number of rows above which a run of this size is projected to pass ``limit_seconds``."""
    if observed_folds <= 0 and null_folds <= 0:
        return 10 ** 9
    lower, upper = 1, 10 ** 9
    if projected_seconds(upper, observed_folds, null_folds) <= limit_seconds:
        return upper
    while upper - lower > 1:                   # the projection is increasing in n
        midpoint = (lower + upper) // 2
        if projected_seconds(midpoint, observed_folds, null_folds) > limit_seconds:
            upper = midpoint
        else:
            lower = midpoint
    return lower


def timing_advice(n: int, observed_folds: float, null_folds: float = 0.0,
                  limit_seconds: float = TIMING_ADVICE_THRESHOLD_SECONDS) -> Optional[str]:
    """A message suggesting the timing test, or None when the run is projected to be short."""
    projected = projected_seconds(n, observed_folds, null_folds)
    if projected <= limit_seconds:
        return None
    return (f"n={n} with these settings is projected at about {human_time(projected)[1:]} of "
            f"fitting (a rough projection from a reference machine at the default schedule, "
            f"good to a factor of two or three, not a measurement). At these settings runs "
            f"above about n={advisory_n(observed_folds, null_folds, limit_seconds)} are projected "
            f"past {human_time(limit_seconds)[1:]}. Consider running the same command with "
            f"--timing-test first: it times a small sample of the fits on this machine and "
            f"prints an estimate for every step without running the analysis.")
