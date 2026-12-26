"""The fits of one cross-validation fold.

:func:`_fit_on_fold` fits one model on one fold and scores it on that fold's test part. It is
the unit of parallel work. :func:`_collect_fold` collects a fold's fits into one curve of
held-out R2 by depth. :func:`ordecomp.ladder.depth_ladder` schedules these
calls and :mod:`ordecomp.result` holds what they return.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import r2_score

from .boosting import _iterations, _make_gbm, estimator_config
from .projection import (_binary_labels, deviance_explained, fold_projection_scores,
                      fold_projection_scores_log_loss)


def _validation_best(model) -> float:
    """The best score the fit reached on its own internal validation split
    (scikit-learn stores the negative loss, so larger is better). This is the
    only model-selection signal that is independent of the outer test fold."""
    scores = getattr(model, "validation_score_", None)
    if scores is None or len(scores) == 0:
        return float("-inf")
    return float(np.max(np.asarray(scores)))


def _fit_keys(all_depths, constrained_additive=False, constrained_depths=None) -> List:
    """The fits one CV fold needs, by key: each ladder depth, then ``"constrained"``
    (the interaction-constrained model at the full depth), then ``"constrained_d<k>"``
    for every other constrained depth asked for."""
    keys: List = list(all_depths)
    if constrained_additive or constrained_depths:
        keys.append("constrained")
        full_depth = all_depths[-1]
        for depth in (constrained_depths or ()):
            if int(depth) == 1 and 1 in all_depths:
                continue          # a stump uses one feature whatever the constraint says:
                                  # the constrained depth-1 model IS rung 1
            if int(depth) != full_depth and f"constrained_d{int(depth)}" not in keys:
                keys.append(f"constrained_d{int(depth)}")
    return keys


def _fit_on_fold(X, y, train_rows, test_rows, key, full_depth, seed,
                 schedule: Optional[Dict] = None,
                 bracket: bool = False, loss: str = "squared_error") -> Dict:
    """Fit ONE model on ONE CV fold and score it on that fold's test part.

    This is the unit of parallel work:
        - Folds and fits are independent, and a fold's fits can differ severalfold in cost,
          so a task per fold leaves workers idle behind the slow fit.
        - It is top-level so joblib can pickle it.
        - The full X and y come in with the fold's index arrays, not pre-sliced copies, so
          joblib memory-maps the data once for all tasks.

    Every fit of a fold uses the fold's seed, exactly as the serial loop did, so the result
    does not depend on how the tasks are scheduled. ``schedule`` is the caller's resolved
    schedule (see :func:`_make_gbm`).

    ``loss="log_loss"`` (experimental) fits the same model as a binomial classifier on a 0/1
    response and scores it by held-out deviance explained
    (:func:`~ordecomp.projection.deviance_explained`) in the ``r2`` slot. The bracket's
    projection is then the logit-scale one. The squared-error path below is untouched."""
    X_train, y_train = X.iloc[train_rows], y[train_rows]
    X_test, y_test = X.iloc[test_rows], y[test_rows]
    if isinstance(key, str):                      # an interaction-constrained additive model
        depth = full_depth if key == "constrained" else int(key.rsplit("_d", 1)[1])
        additive_constraint = [[k] for k in range(X.shape[1])]
        model = _make_gbm(
            depth, random_state=seed, interaction_cst=additive_constraint, schedule=schedule,
            loss=loss
        )
    else:
        model = _make_gbm(key, random_state=seed, schedule=schedule, loss=loss)
    if loss == "log_loss":
        return _fit_on_fold_log_loss(model, X, y, train_rows, test_rows, key, full_depth, seed,
                                     schedule, bracket)
    # Early stopping compares successive validation losses against an ABSOLUTE
    # tolerance (scikit-learn tol = 1e-7) in the loss's own units. On a response with
    # Var(y) = 1e10 that tolerance is about 1e-17 of the loss and the rule never fires; on
    # Var(y) = 1e-3 it is 1000x looser than on a unit-variance response. Fitting is done
    # with (y - mean) / sd on every dataset. R2, the fit
    # gains and every comparison between fits are invariant to this map, and
    # the squared loss and its L2 term scale together. So tree structure is unchanged.
    # On by default (ORDECOMP_STANDARDIZE_Y=0 turns it off).
    resolved_config = schedule if schedule is not None else estimator_config()
    if resolved_config.get("standardize_y"):
        y_mean, y_sd = float(np.mean(y_train)), float(np.std(y_train))
        y_sd = y_sd if y_sd > 0 else 1.0
    else:
        y_mean, y_sd = 0.0, 1.0
    model.fit(X_train, (y_train - y_mean) / y_sd)
    n_iter, iteration_cap, trees_kept = _iterations(model)
    fit_record = dict(
        key=key,
        r2=r2_score(y_test, model.predict(X_test) * y_sd + y_mean),
        n_iter=n_iter,
        cap=iteration_cap,
        kept=trees_kept,
        val_best=_validation_best(model),
    )
    if bracket and key == full_depth:
        # the full model against its own additive projection (see projection.py). The
        # whole matrix goes in: the projection for the lower bound is fitted on every row,
        # and the one for the upper bound on the rows outside test_rows

        class _Scaled:                      # undo the y standardization for the projection
            def predict(self_, Z):
                return model.predict(Z) * y_sd + y_mean
        fit_record["bracket"] = fold_projection_scores(
            _Scaled(), X, y, test_rows, seed, schedule or estimator_config()
        )
    return fit_record


def _fit_on_fold_log_loss(model, X, y, train_rows, test_rows, key, full_depth, seed, schedule,
                          bracket) -> Dict:
    """The log-loss branch of :func:`_fit_on_fold`: no standardization (the
    response is 0/1), deviance explained in the ``r2`` slot, and the logit-scale
    projection for the bracket."""
    labels = _binary_labels(y)
    model.fit(X.iloc[train_rows], labels[train_rows])
    n_iter, iteration_cap, trees_kept = _iterations(model)
    fit_record = dict(
        key=key,
        r2=deviance_explained(labels[test_rows], model.predict_proba(X.iloc[test_rows])[:, 1]),
        n_iter=n_iter,
        cap=iteration_cap,
        kept=trees_kept,
        val_best=_validation_best(model),
    )
    if bracket and key == full_depth:
        fit_record["bracket"] = fold_projection_scores_log_loss(model, X, labels, test_rows, seed,
                                                         schedule or estimator_config())
    return fit_record


def _collect_fold(fits: Sequence[Dict], all_depths, constrained_additive=False,
                  constrained_depths=None) -> Dict:
    """One fold's curve from its fits: ``{depth: held-out R2}`` plus the constrained additive
    models.

    The extra keys:
        - ``"constrained"`` (with ``constrained_additive``): the *interaction-constrained*
          additive model at the full depth. See :func:`depth_ladder` for why both additive
          models are reported.
        - ``"constrained_d<k>"`` (with ``constrained_depths``): the constrained model at each
          listed depth.
        - ``"add_sel_depth"`` (also with ``constrained_depths``): the depth whose fit scored
          best on its INTERNAL validation split, with held-out R2 ``"add_sel"``.

    Selecting on the internal split, not on the test fold, keeps ``"add_sel"`` an honest
    out-of-sample number."""
    by_key = {fit["key"]: fit for fit in fits}
    fold_curve, n_iter, iteration_caps, trees_kept = {}, {}, {}, {}

    def take(key, src):
        fit = by_key[src]
        fold_curve[key], n_iter[key], iteration_caps[key], trees_kept[key] = (
            fit["r2"],
            fit["n_iter"],
            fit["cap"],
            fit["kept"],
        )

    for depth in all_depths:
        take(depth, depth)
    if constrained_additive or constrained_depths:
        full_depth = all_depths[-1]
        take("constrained", "constrained")
        if constrained_depths:
            take(f"constrained_d{full_depth}", "constrained")
            best_depth, best_score = full_depth, by_key["constrained"]["val_best"]
            # listed order, strict '>': ties keep the earlier
            for depth in constrained_depths:
                depth = int(depth)
                if depth == full_depth:
                    continue
                source_key = (
                    f"constrained_d{depth}" if f"constrained_d{depth}" in by_key else depth
                )  # d == 1: rung 1
                take(f"constrained_d{depth}", source_key)
                score = by_key[source_key]["val_best"]
                if score > best_score:
                    best_depth, best_score = depth, score
            fold_curve["add_sel_depth"] = best_depth
            fold_curve["add_sel"] = fold_curve[f"constrained_d{best_depth}"]
    # iterations each fit's loop ran, the cap it had, and how many trees it kept
    # (fewer when the model is rolled back to its best validation iteration). A fit
    # whose loop used every iteration it was allowed stopped because the budget ran
    # out, not because early stopping triggered
    fold_curve["n_iter"], fold_curve["max_iter"], fold_curve["n_kept"] = (
        n_iter,
        iteration_caps,
        trees_kept,
    )
    full_fit = by_key[all_depths[-1]]
    if "bracket" in full_fit:
        fold_curve["bracket"] = full_fit["bracket"]
    return fold_curve

