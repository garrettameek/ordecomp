"""Which interactions improve predictions on held-out data.

The H-statistic (``interactions.py``) measures how strongly features interact inside one
fitted model. This module asks a different question: which pairs and triples of features
improve predictions on rows the model has not seen?

The method uses boosted trees with an *interaction constraint*: a list of groups of
features. Only features in the same group may appear together in one tree.

The models compared:
    - The baseline puts every feature in a group of its own. No features can interact, so
      the model is additive.
    - For a pair ``(i, j)``, the one group ``{i, j}`` is allowed. The pair's score is the
      cross-validated gain in R2 over the baseline, written ``delta_R2``.
    - For a triple ``(i, j, k)``, two models are compared. One allows the group
      ``{i, j, k}``. The other allows only the three pairs inside it, ``{i, j}``,
      ``{i, k}`` and ``{j, k}``, so it can fit every pairwise term but no three-way term.
      The score is the first model's R2 minus the second's: the gain from the three-way
      term alone.

Every model uses the same cross-validation folds. Each ``delta_R2`` is therefore a
difference between paired scores, and its error bar is tight.

Every model also uses the same maximum tree depth, ``INTERACTION_DEPTH``. The baseline is
additive because of this constraint, not because its trees are shallow. A pair's
``delta_R2`` is therefore the gain from allowing that pair, and not from giving each
feature a more flexible curve.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold

from .boosting import _env, flag, _RollbackGBM, _TrackedGBM


# ---------------------------------------------------------------------------
# The constrained models start from the estimator's shared settings: learning rate,
# iteration cap, early-stopping patience, validation fraction, regularization and
# rollback. They read their own ORDECOMP_PERF_* environment variables. ORDECOMP_LEARNING_RATE
# and the other general variables do not affect them. The two sets are separate because
# these models all use INTERACTION_DEPTH, so their iterations can be tuned on their own:
#
#   ORDECOMP_PERF_LEARNING_RATE    (0.02)   ORDECOMP_PERF_MAX_ITER        (1000000)
#   ORDECOMP_PERF_N_ITER_NO_CHANGE (2000)   ORDECOMP_PERF_L2_REGULARIZATION (1.0)
#   ORDECOMP_PERF_ROLLBACK         (1)
#   ORDECOMP_PERF_VALIDATION_FRACTION (0.15)
# ---------------------------------------------------------------------------
def perf_estimator_config() -> Dict[str, float]:
    """The estimator settings shared by the constrained models, after environment overrides.

    They are read anew on each call and written into the perf outputs, so the settings are on
    record. They are kept apart from ``boosting.estimator_config()`` because these models all
    use ``INTERACTION_DEPTH``, and the number of iterations that suits that depth differs.
    """
    return dict(
        learning_rate=_env("ORDECOMP_PERF_LEARNING_RATE", float, 0.02),
        max_iter=_env("ORDECOMP_PERF_MAX_ITER", int, 1000000),
        n_iter_no_change=_env("ORDECOMP_PERF_N_ITER_NO_CHANGE", int, 2000),
        l2_regularization=_env("ORDECOMP_PERF_L2_REGULARIZATION", float, 1.0),
        validation_fraction=_env("ORDECOMP_PERF_VALIDATION_FRACTION", float, 0.15),
        rollback=_env("ORDECOMP_PERF_ROLLBACK", flag, True),
    )


def _make_constrained_gbm(interaction_cst, max_depth, random_state, schedule=None):
    # These are the estimator's own model classes, so a fit that reaches its iteration cap
    # is reported, and rollback applies when it is on. `schedule` was read by the calling
    # process. A joblib worker keeps the environment it was started with, so a worker
    # must not read ORDECOMP_PERF_* itself.
    """A boosted model in which only the groups of features in ``interaction_cst`` may
    interact.
    """
    schedule = dict(schedule) if schedule is not None else perf_estimator_config()
    model_class = _RollbackGBM if schedule.pop("rollback") else _TrackedGBM
    return model_class(
        max_depth=max_depth,
        max_leaf_nodes=None,
        early_stopping=True,
        random_state=random_state,
        interaction_cst=interaction_cst,
        **schedule,
    )


@dataclass
class PerfImportance:
    """Pairs and triples of features ranked by held-out gain in R2.

    The fields:
        - ``additive_r2``, ``additive_r2_std``: held-out R2 of the additive baseline and its
          standard deviation over folds
        - ``pairwise``: one row per scanned pair, with ``feature_i``, ``feature_j``,
          ``delta_R2``, ``delta_R2_std``, ``delta_spearman`` and ``delta_spearman_std``
        - ``threeway``: the same for triples, with ``feature_k``
        - ``n_features_scanned``: the number of features scanned
        - ``exhaustive_pairs``: True when every pair was scanned
        - ``notes``: what was shortlisted or limited
    """
    additive_r2: float
    additive_r2_std: float
    pairwise: pd.DataFrame
    threeway: pd.DataFrame
    n_features_scanned: int
    exhaustive_pairs: bool
    notes: List[str]

    def top_interaction_pairs(self, n_top: Optional[int] = None, min_delta: float = 0.0,
                              positive_only: bool = True) -> List[Tuple[str, str]]:
        """Return the strongest pairs as a list of ``(feature_i, feature_j)`` tuples, ranked by
        ``delta_R2``.

        A model that takes explicit interaction terms can use the list as it is, for example as
        product features or as the ``interactions`` argument of an EBM. Run the ranking on the
        same feature matrix and column names that model uses, so that the names are valid there.

        With ``positive_only`` (the default) only pairs with ``delta_R2`` above
        ``max(min_delta, 0)`` are returned. Without it, pairs at or above ``min_delta`` are.
        ``n_top`` limits the list.
        """
        df = self.pairwise
        threshold = max(min_delta, 0.0) if positive_only else min_delta
        df = df[df["delta_R2"] > threshold] if positive_only else df[df["delta_R2"] >= threshold]
        if n_top is not None:
            df = df.head(n_top)
        return [(pair_row.feature_i, pair_row.feature_j) for _, pair_row in df.iterrows()]

    def top_interaction_triples(self, n_top: Optional[int] = None, min_delta: float = 0.0,
                                positive_only: bool = True) -> List[Tuple[str, str, str]]:
        """Return the strongest triples as a list of ``(feature_i, feature_j, feature_k)`` tuples,
        ranked by ``delta_R2``.

        A triple's ``delta_R2`` is its gain over its own three pairs: held-out R2 with the whole
        triple allowed to interact, minus R2 with only the three pairs allowed. A returned triple
        therefore improves predictions beyond its pairs. Give a model the three pairs as well
        (``itertools.combinations(triple, 2)``), because the triple term alone is not what was
        scored. The arguments work as in :meth:`top_interaction_pairs`.

        Only triples that were scanned can be returned. By default the scan covers a limited pool,
        built from the features with the largest main effects and pair gains
        (``top_features_for_triples``, ``max_triples``). A triple whose features show neither is
        found only with ``exhaustive_triples=True`` or a ``triple_features`` pool. A scan with
        ``max_triples=0`` returns an empty list.
        """
        df = self.threeway
        threshold = max(min_delta, 0.0) if positive_only else min_delta
        df = df[df["delta_R2"] > threshold] if positive_only else df[df["delta_R2"] >= threshold]
        if n_top is not None:
            df = df.head(n_top)
        return [
            (triple_row.feature_i, triple_row.feature_j, triple_row.feature_k)
            for _, triple_row in df.iterrows()
        ]


def _main_effect_importance(X, y, feature_columns, splits, random_state) -> np.ndarray:
    """How much each feature matters on its own, from an additive model: the drop in R2 on one
    held-out split when the feature's values are shuffled. It is used only to widen the pool
    of features that triples are formed from, so one split is enough.
    """
    train_rows, test_rows = splits[0]
    model = _make_constrained_gbm("no_interactions", 1, random_state)
    model.fit(X.iloc[train_rows], y[train_rows])
    X_test = X.iloc[test_rows].to_numpy(dtype=float, copy=True)
    cols = list(X.columns)
    base = r2_score(y[test_rows], model.predict(pd.DataFrame(X_test, columns=cols)))
    rng = np.random.default_rng(random_state)
    importance = np.zeros(X.shape[1])
    for column in feature_columns:
        saved = X_test[:, column].copy()
        X_test[:, column] = rng.permutation(saved)
        importance[column] = base - r2_score(
            y[test_rows], model.predict(pd.DataFrame(X_test, columns=cols))
        )
        X_test[:, column] = saved
    return importance


# The baseline, the pair models and the triple models all use this tree depth. A gain
# in R2 then comes from the interaction that was allowed, and not from giving each
# feature a more flexible curve.
INTERACTION_DEPTH = 3


def fold_seed(random_state: int, fold_index: int) -> int:
    """The estimator seed for fold ``fold_index`` of a scan: ``random_state + fold_index``.

    It is public so that every scan of held-out gains seeds its folds the same way, here and
    in any script that repeats the comparison. A scan that keeps one seed for all folds
    reports error bars about half as wide as one that varies the seed, so the two cannot be
    compared. ``_cv_folds_pred`` explains why the varying seed is the one used.
    """
    return random_state + fold_index


def _cv_folds_pred(X, y, interaction_groups, splits, depth, random_state, schedule=None):
    """Fit each cross-validation fold. Returns ``(R2 per fold, out-of-fold prediction per row)``.

    The out-of-fold prediction of a row is the average of its predictions over the repeats in
    which it was held out. It is used for the Spearman comparison.

    Fold ``k`` is fitted with seed ``random_state + k``, on purpose:
        - Both models of a comparison see the same ``splits`` and the same seed per fold, so
          the seed does not shift the expected difference. It only adds to its spread.
        - The spread therefore holds variation between folds and variation from the estimator.
          The seed picks the rows used for early stopping, so a rerun with another seed really
          does move ``delta_R2``.
        - Keeping one seed for all folds would roughly halve the reported standard deviation.
          More pairs would then pass a 2-standard-deviation test, with no less uncertainty on a
          rerun.

    The standard deviation decides whether a pair is resolved at all, so the wider one is the
    safe one to report. Describe it as the spread over folds and estimator seeds, not as the
    spread over folds alone.
    """
    n = len(y)
    fold_r2 = []
    pred_sum = np.zeros(n)
    pred_cnt = np.zeros(n)
    for k, (train_rows, test_rows) in enumerate(splits):
        model = _make_constrained_gbm(interaction_groups, depth, fold_seed(random_state, k),
                                      schedule=schedule)
        model.fit(X.iloc[train_rows], y[train_rows])
        p = model.predict(X.iloc[test_rows])
        fold_r2.append(r2_score(y[test_rows], p))
        pred_sum[test_rows] += p
        pred_cnt[test_rows] += 1
    out_of_fold = pred_sum / np.maximum(pred_cnt, 1)
    return np.asarray(fold_r2), out_of_fold


def _spearman_rows(rows_a, rows_b):
    """Spearman correlation between matching rows of ``rows_a`` and ``rows_b``, both of shape
    ``(B, n)``. All rows are ranked at once, which is fast for a stack of bootstrap samples.
    Tied values get distinct ranks instead of a shared average. That is an approximation, and
    it does not matter for estimating a spread.
    """
    rank_u = rows_a.argsort(axis=1).argsort(axis=1).astype(float)
    rank_v = rows_b.argsort(axis=1).argsort(axis=1).astype(float)
    rank_u -= rank_u.mean(axis=1, keepdims=True)
    rank_v -= rank_v.mean(axis=1, keepdims=True)
    numerator = (rank_u * rank_v).sum(axis=1)
    denominator = np.sqrt((rank_u * rank_u).sum(axis=1) * (rank_v * rank_v).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return numerator / denominator


def _delta_spearman(y, oof_a, oof_b, bootstrap_rows):
    """The difference between two Spearman correlations, with a bootstrap standard deviation.

    It is:
        ``delta_rho = Spearman(y, oof_a) - Spearman(y, oof_b)``

    How it is computed:
        - The value uses SciPy's Spearman correlation, which averages tied ranks.
        - The standard deviation is the spread of ``delta_rho`` over the resampled sets of
          rows in ``bootstrap_rows``. It is 0 when there are none.
    """
    point = float(spearmanr(y, oof_a).correlation - spearmanr(y, oof_b).correlation)
    if bootstrap_rows is None or len(bootstrap_rows) == 0:
        return point, 0.0
    y_boot = y[bootstrap_rows]
    diffs = (_spearman_rows(y_boot, oof_a[bootstrap_rows])
             - _spearman_rows(y_boot, oof_b[bootstrap_rows]))
    return point, float(np.nanstd(diffs))


_RANKING_COLUMNS = ["delta_R2", "delta_R2_std", "delta_spearman", "delta_spearman_std"]


def _interaction_constraint(groups, n_columns: int) -> List[List[int]]:
    """An interaction constraint in which only the columns inside each of ``groups`` may
    interact. Every other column is a group of its own.
    """
    grouped = set().union(*[set(group) for group in groups]) if groups else set()
    constraint = [list(group) for group in groups]
    constraint += [[column] for column in range(n_columns) if column not in grouped]
    return constraint


def _shortlist_columns(ranking, name_to_col, n_pairs_shortlist):
    shortlist = ranking.pairwise.head(n_pairs_shortlist)
    return [(name_to_col[pair_row.feature_i], name_to_col[pair_row.feature_j])
            for _, pair_row in shortlist.iterrows()]


def _candidate_pairs(X, y, feature_names, feature_columns, name_to_col, max_pairs_exhaustive,
                     n_pairs_shortlist, pair_screen, random_state, n_jobs):
    """The pairs of columns to scan: every pair when there are few enough, otherwise a
    shortlist from the FAST screen or the H-statistic. Returns ``(pairs, exhaustive, note)``.
    ``note`` is ``None`` when every pair is scanned.
    """
    n_pairs = len(feature_columns) * (len(feature_columns) - 1) // 2
    if n_pairs <= max_pairs_exhaustive:
        return list(combinations(feature_columns, 2)), True, None
    if pair_screen == "fast":
        # the additive model's residuals, best four-cell table per pair, every pair scanned
        from .fast import fast_interaction_ranking
        ranking = fast_interaction_ranking(X, y, feature_names=feature_names,
                                           random_state=random_state, n_jobs=n_jobs)
        pairs = _shortlist_columns(ranking, name_to_col, n_pairs_shortlist)
        note = (f"pairs shortlisted to top {len(pairs)} by the FAST screen "
                f"(Lou et al. 2013; {n_pairs} total pairs exceeds "
                f"max_pairs_exhaustive={max_pairs_exhaustive}).")
        return pairs, False, note
    if pair_screen == "h":
        from .interactions import h_statistic_ranking
        from .boosting import _make_gbm
        full_model = _make_gbm(6, random_state)
        full_model.fit(X, y)
        ranking = h_statistic_ranking(full_model, X, feature_names=feature_names,
                                      random_state=random_state)
        pairs = _shortlist_columns(ranking, name_to_col, n_pairs_shortlist)
        note = (f"pairs shortlisted to top {len(pairs)} by H-statistic "
                f"({n_pairs} total pairs exceeds max_pairs_exhaustive="
                f"{max_pairs_exhaustive}).")
        return pairs, False, note
    raise ValueError(f"pair_screen must be 'fast' or 'h', got {pair_screen!r}")


def _scan_pairs(X, y, pairs, baseline, cv, bootstrap_rows, n_jobs, verbose) -> pd.DataFrame:
    """Held-out gain in R2 of each pair over the additive baseline.

    ``baseline`` is the additive model's ``(R2 per fold, out-of-fold predictions)``. ``cv`` is
    the ``(splits, random_state, schedule)`` that every model shares.
    """
    splits, random_state, schedule = cv
    base_folds, base_oof = baseline
    # Each pair is a separate cross-validated fit. Its constraint is built here as a plain
    # list, so only data that can be pickled is sent to the workers.
    pair_out = Parallel(n_jobs=n_jobs)(
        delayed(_cv_folds_pred)(
            X, y, _interaction_constraint([[column_a, column_b]], X.shape[1]),
            splits, INTERACTION_DEPTH, random_state, schedule,
        )
        for column_a, column_b in pairs
    )
    rows = []
    for (column_a, column_b), (folds, out_of_fold) in zip(pairs, pair_out):
        delta_folds = folds - base_folds
        drho, drho_std = _delta_spearman(y, out_of_fold, base_oof, bootstrap_rows)
        rows.append((X.columns[column_a], X.columns[column_b],
                     float(delta_folds.mean()), float(delta_folds.std()), drho, drho_std))
        if verbose:
            print(f"  pair {X.columns[column_a]}x{X.columns[column_b]}: "
                  f"dR2={delta_folds.mean():+.4f} drho={drho:+.4f}", flush=True)
    return (pd.DataFrame(rows, columns=["feature_i", "feature_j"] + _RANKING_COLUMNS)
            .sort_values("delta_R2", ascending=False).reset_index(drop=True))


def _triple_pool(X, y, feature_columns, name_to_col, pairwise, splits, random_state,
                 triple_features, exhaustive_triples, top_features_for_triples) -> List[int]:
    """The columns that triples are formed from, strongest first.

    It is one of:
        - the caller's ``triple_features``
        - every feature, with ``exhaustive_triples``
        - by default, the features with the largest main effects together with those with the
          largest pair gains

    The default cannot find a three-way interaction among features that show no main effect
    and no pair gain. That needs ``exhaustive_triples=True``.
    """
    if triple_features is not None:
        return [name_to_col[feature] for feature in triple_features if feature in name_to_col]
    if exhaustive_triples:
        return feature_columns
    main_effects = _main_effect_importance(X, y, feature_columns, splits, random_state)
    pairwise_gain: Dict[str, float] = {}
    for _, pair_row in pairwise.iterrows():
        gain = max(pair_row.delta_R2, 0.0)
        pairwise_gain[pair_row.feature_i] = pairwise_gain.get(pair_row.feature_i, 0.0) + gain
        pairwise_gain[pair_row.feature_j] = pairwise_gain.get(pair_row.feature_j, 0.0) + gain
    half = max(3, top_features_for_triples // 2 + 1)
    top_main = [X.columns[column] for column in np.argsort(main_effects)[::-1][:half]]
    top_pairwise = [feature for feature, _ in
                    sorted(pairwise_gain.items(), key=lambda item: item[1], reverse=True)[:half]]
    pool = list(dict.fromkeys(top_main + top_pairwise))[:top_features_for_triples]
    return [name_to_col[feature] for feature in pool]


def _candidate_triples(pool_columns, max_triples, exhaustive_triples):
    """Triples of the pool, strongest first. Returns ``(triples, note)``.

    The pool is ordered by importance, and each triple is ranked by the pool positions of its
    members, so the ``max_triples`` limit keeps the strongest candidates. Sorting the pool by
    column number first would make that limit depend on the order of the DataFrame's
    columns. Inside a triple the column numbers are sorted.
    """
    pool_rank = {column: i for i, column in enumerate(dict.fromkeys(pool_columns))}
    triples = sorted((tuple(sorted(triple)) for triple in combinations(pool_rank, 3)),
                     key=lambda triple: (sum(pool_rank[column] for column in triple), triple))
    if len(triples) > max_triples and not exhaustive_triples:
        return triples[:max_triples], (f"triples capped at {max_triples}; raise max_triples or set "
                                       f"exhaustive_triples for a wider search.")
    return triples, None


def _scan_triples(X, y, triples, cv, bootstrap_rows, n_jobs, verbose) -> pd.DataFrame:
    """Held-out gain in R2 of each triple over its own pairs: R2 with the whole triple allowed
    to interact, minus R2 with only its three pairs allowed.
    """
    splits, random_state, schedule = cv
    n_columns = X.shape[1]
    # each triple needs two CV fits; run all of them in parallel, then pair them back up
    with_triple = Parallel(n_jobs=n_jobs)(
        delayed(_cv_folds_pred)(
            X, y, _interaction_constraint([[column_a, column_b, column_c]], n_columns),
            splits, INTERACTION_DEPTH, random_state, schedule,
        )
        for column_a, column_b, column_c in triples
    )
    pairs_only = Parallel(n_jobs=n_jobs)(
        delayed(_cv_folds_pred)(
            X, y,
            _interaction_constraint(
                [[column_a, column_b], [column_a, column_c], [column_b, column_c]], n_columns
            ),
            splits, INTERACTION_DEPTH, random_state, schedule,
        )
        for column_a, column_b, column_c in triples
    )
    rows = []
    for (column_a, column_b, column_c), (full, full_oof), (pairs, pairs_oof) in zip(
            triples, with_triple, pairs_only):
        delta_folds = full - pairs                    # pure three-way contribution
        drho, drho_std = _delta_spearman(y, full_oof, pairs_oof, bootstrap_rows)
        rows.append((X.columns[column_a], X.columns[column_b], X.columns[column_c],
                     float(delta_folds.mean()), float(delta_folds.std()), drho, drho_std))
        if verbose:
            print(f"  triple {X.columns[column_a]}x{X.columns[column_b]}x{X.columns[column_c]}: "
                  f"pure3 dR2={delta_folds.mean():+.4f} drho={drho:+.4f}", flush=True)
    return (pd.DataFrame(rows, columns=["feature_i", "feature_j", "feature_k"] + _RANKING_COLUMNS)
            .sort_values("delta_R2", ascending=False).reset_index(drop=True))


def performance_interaction_importance(
    X: pd.DataFrame,
    y: Sequence[float],
    feature_names: Optional[Sequence[str]] = None,
    n_splits: int = 5,
    n_repeats: int = 1,
    max_pairs_exhaustive: int = 210,
    n_pairs_shortlist: int = 25,
    top_features_for_triples: int = 9,
    max_triples: int = 40,
    exhaustive_triples: bool = False,
    triple_features: Optional[Sequence[str]] = None,
    random_state: int = 0,
    verbose: bool = False,
    n_jobs: int = 1,
    n_boot: int = 200,
    pair_screen: str = "fast",
) -> PerfImportance:
    """Rank pairs and triples of features by their held-out gain in R2.

    The module docstring defines the gain, ``delta_R2``.

    Which pairs are scanned:
        - every pair, when there are at most ``max_pairs_exhaustive`` of them
        - otherwise the ``n_pairs_shortlist`` strongest by a cheaper screen. ``notes`` records
          that.

    ``pair_screen`` chooses that screen:
        - ``"fast"`` (default): the FAST screen of Lou et al. 2013
          (:func:`ordecomp.fast_interaction_ranking`), which scores every pair quickly
        - ``"h"``: the H-statistic of a fitted full model

    Which triples are scanned:
        - by default, triples of the features with the largest main effects and pair gains
        - every triple, with ``exhaustive_triples=True``. That is feasible only for a modest
          number of features.
        - triples of ``triple_features``, when that is passed

    A three-way interaction among features that show no main effect and no pair gain is found
    only by the exhaustive scan.
    """
    X = X.reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    if feature_names is None:
        feature_names = list(X.columns)
    feature_names = [feature for feature in feature_names if feature in X.columns]
    name_to_col = {column: i for i, column in enumerate(X.columns)}
    feature_columns = [name_to_col[feature] for feature in feature_names]
    notes: List[str] = []

    splits = list(RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                random_state=random_state).split(X))

    # One set of bootstrap samples of rows serves every Spearman standard deviation, so
    # the spreads can be compared across pairs and triples.
    bootstrap_rows = (np.random.default_rng(random_state).integers(0, len(y), size=(n_boot, len(y)))
                if n_boot and len(y) > 2 else np.empty((0, len(y)), dtype=int))

    # The additive baseline: every feature is a group of its own, so no features can
    # interact. It uses INTERACTION_DEPTH, like the pair and triple models below.
    schedule = perf_estimator_config()        # resolved once here, handed to every worker
    cv = (splits, random_state, schedule)
    baseline = _cv_folds_pred(X, y, "no_interactions", splits, INTERACTION_DEPTH, random_state,
                              schedule)
    base_folds = baseline[0]

    pairs, exhaustive, note = _candidate_pairs(
        X, y, feature_names, feature_columns, name_to_col, max_pairs_exhaustive,
        n_pairs_shortlist, pair_screen, random_state, n_jobs)
    if note:
        notes.append(note)
    pairwise = _scan_pairs(X, y, pairs, baseline, cv, bootstrap_rows, n_jobs, verbose)

    pool_columns = _triple_pool(
        X, y, feature_columns, name_to_col, pairwise, splits, random_state,
        triple_features, exhaustive_triples, top_features_for_triples)
    triples, note = _candidate_triples(pool_columns, max_triples, exhaustive_triples)
    if note:
        notes.append(note)
    threeway = _scan_triples(X, y, triples, cv, bootstrap_rows, n_jobs, verbose)

    return PerfImportance(
        additive_r2=float(base_folds.mean()),
        additive_r2_std=float(base_folds.std()),
        pairwise=pairwise,
        threeway=threeway,
        n_features_scanned=len(feature_names),
        exhaustive_pairs=exhaustive,
        notes=notes,
    )


def select_interaction_pairs(
    X: pd.DataFrame,
    y: Sequence[float],
    feature_names: Optional[Sequence[str]] = None,
    n_top: Optional[int] = None,
    min_delta: float = 0.0,
    **kwargs,
) -> List[Tuple[str, str]]:
    """Rank the pairs of features in ``X`` by held-out gain in R2 and return the best ones.

    The result is a list ``[(feature_i, feature_j), ...]``. A model that takes explicit
    interaction terms can use it directly: as product features in scikit-learn, or as the
    ``interactions`` list of an EBM.

    By default only pairs that improve held-out predictions are returned (``min_delta=0.0``).
    Raise ``min_delta`` to keep only the clearly useful ones. Other keyword arguments go to
    :func:`performance_interaction_importance`.
    """
    importance = performance_interaction_importance(X, y, feature_names=feature_names, **kwargs)
    return importance.top_interaction_pairs(n_top=n_top, min_delta=min_delta)


def select_interaction_triples(
    X: pd.DataFrame,
    y: Sequence[float],
    feature_names: Optional[Sequence[str]] = None,
    n_top: Optional[int] = None,
    min_delta: float = 0.0,
    **kwargs,
) -> List[Tuple[str, str, str]]:
    """Rank the triples of features in ``X`` by held-out gain in R2 and return the best ones.

    The result is a list ``[(feature_i, feature_j, feature_k), ...]``. A triple's gain is
    measured over its own three pairs, so by default (``min_delta=0.0``) only triples that
    improve predictions beyond those pairs are returned. Give a model the three pairs along
    with the triple. See :meth:`PerfImportance.top_interaction_triples`.

    Other keyword arguments go to :func:`performance_interaction_importance`. Those that
    decide which triples are scanned are ``top_features_for_triples``, ``max_triples``,
    ``exhaustive_triples`` and ``triple_features``. The pairs are always scanned first,
    because the default pool of features is built from them. To get pairs and triples from one
    scan, call :func:`performance_interaction_importance` once and use
    ``top_interaction_pairs`` and ``top_interaction_triples`` on its result.
    """
    importance = performance_interaction_importance(X, y, feature_names=feature_names, **kwargs)
    return importance.top_interaction_triples(n_top=n_top, min_delta=min_delta)
