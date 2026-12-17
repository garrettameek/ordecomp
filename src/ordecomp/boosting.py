"""The gradient-boosted models behind every fit, and the schedule they share.

Everything here serves one function, :func:`_make_gbm`, which builds a scikit-learn
histogram gradient-boosting model at a given tree depth.

- :func:`estimator_config` reads the schedule (learning rate, iteration cap, patience
  and the rest) from the ``ORDECOMP_*`` environment variables.
- ``_TrackedGBM`` and ``_TrackedGBC`` report a fit that reaches its iteration cap and
  apply the residual floor.
- ``_RollbackGBM`` and ``_RollbackGBC`` also keep only the trees up to the best
  validation iteration.
- :func:`_make_gbm` picks the class and applies the schedule.

This module imports nothing else from the package, so every other module can use it.
"""
from __future__ import annotations

import json
import os
import time
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

LOSSES = ("squared_error", "log_loss")


def _check_loss(loss: str) -> str:
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")
    return loss


# ---------------------------------------------------------------------------
# model factory: only max_depth varies between the two arms (and any further rungs).
# The optimization schedule below is shared, apart from the per-depth learning rate.
#
# Sharing hyperparameters matches capacity PER BOOSTING ITERATION, not convergence:
# with max_leaf_nodes=None a tree's capacity grows as 2^depth, so a shallow model
# stopped early leaves signal it could have fitted. The bracket is safe against
# that, because an under-trained arm can only widen it. N_1 is not safe: an under-trained
# depth-1 arm scores too low, and N_1 then comes out too high. The optional ladder's rung
# differences move too, since signal a shallow rung left unfitted is credited to the
# rungs above it. The defaults are therefore a converged schedule, the one the runs of
# record of the tabular-regression paper used.
#
# The schedule is configurable, and every environment variable below is recorded in
# result_summary() output so a results file says which one produced it.
#
#   ORDECOMP_LEARNING_RATE       (0.02)   ORDECOMP_MAX_ITER            (1000000)
#   ORDECOMP_N_ITER_NO_CHANGE    (2000)   ORDECOMP_L2_REGULARIZATION   (1.0)
#   ORDECOMP_VALIDATION_FRACTION (0.15)   ORDECOMP_ROLLBACK            (1)
#   ORDECOMP_LEARNING_RATE_BY_DEPTH ("1:0.1")  per-depth rate; "none" disables it
#   ORDECOMP_RESIDUAL_FLOOR      (1e-3)   stop a fit once its validation loss is below
#                                         floor/2 on the standardized response (needs
#                                         ORDECOMP_STANDARDIZE_Y=1); see _TrackedGBM
#   ORDECOMP_STANDARDIZE_Y       (1)      fit on (y - mean) / sd so early stopping's
#                                         absolute tolerance means the same thing on
#                                         every response scale (see _fit_on_fold)
#
# Per-depth learning rate. ORDECOMP_LEARNING_RATE_BY_DEPTH maps a tree depth to the
# rate that depth uses instead of ORDECOMP_LEARNING_RATE, as "depth:rate" pairs
# separated by commas ("1:0.1" or "1:0.1,2:0.05"). Rungs not listed keep the shared
# rate. The default is "1:0.1": the depth-1 arm at 0.1, the full model and any other
# depth at ORDECOMP_LEARNING_RATE. Set it to "none" for one rate everywhere.
# One rate for both arms is either slow or wrong; the scan behind the default is in
# docs/method.md (Estimator settings). The mapping keys on depth only: an
# interaction-constrained model at that depth gets the same rate.
#
# max_iter is a ceiling, not a target. A depth-1 arm on a few thousand samples can
# need tens of thousands of iterations before early stopping triggers, so the cap
# sits far above what a converged fit uses. Every model the library builds reports a
# fit that reaches its cap (ConvergenceCapWarning, and a line in ORDECOMP_FIT_LOG when
# that is set), and result_summary() records the most iterations any fit used.
#
# Patience and rollback. Early stopping ends a fit when the validation score has gone
# n_iter_no_change iterations without improving. A slow fit's validation curve can
# flatten for a while and then resume improving, so a short patience stops it on a
# plateau exactly as a binding cap would. A long patience has the opposite failure
# on the full model, because scikit-learn keeps every tree built after the best
# validation iteration and a depth-8 model overfits that tail. ORDECOMP_ROLLBACK, on
# by default, drops that tail: the model is the one at its best validation
# iteration, as LightGBM and XGBoost report. The default patience is 2000.
# ---------------------------------------------------------------------------
def _env(name: str, cast, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return cast(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name}={raw!r} is not a valid {cast.__name__}")


def flag(raw) -> bool:
    """Environment flag: 1/true/yes/on or 0/false/no/off, either case."""
    text = str(raw).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{raw!r} is not a flag")


def _parse_rates(raw: str) -> Dict[int, float]:
    """``"1:0.1,2:0.05"`` -> ``{1: 0.1, 2: 0.05}``; ``"none"``, ``"off"``, ``"0"`` or
    empty -> ``{}``."""
    out: Dict[int, float] = {}
    if str(raw).strip().lower() in ("", "none", "off", "0"):
        return out
    for item in str(raw).split(","):
        item = item.strip()
        if not item:
            continue
        try:
            depth, rate = item.split(":")
            out[int(depth)] = float(rate)
        except ValueError:
            raise ValueError(f"ORDECOMP_LEARNING_RATE_BY_DEPTH={raw!r}: expected "
                             "comma-separated depth:rate pairs such as '1:0.1'")
    return out


def estimator_config() -> Dict[str, float]:
    """The optimization schedule every fit shares, after environment overrides.

    It is read fresh on each call, so a caller can change it mid-process.

    Every ``result_summary`` row records the settings that produced it, as these columns:
        - ``est_learning_rate``
        - ``est_max_iter``
        - ``est_n_iter_no_change``
        - ``est_rollback``
        - ``est_learning_rate_by_depth``

    The keys:
        - Every key but ``rollback`` and ``learning_rate_by_depth`` is a scikit-learn
          estimator parameter.
        - ``rollback`` selects the estimator class.
        - ``learning_rate_by_depth`` (a ``{depth: rate}`` mapping, ``{1: 0.1}`` by default)
          replaces ``learning_rate`` for the depths it names (see ``_make_gbm``)."""
    return dict(
        learning_rate=_env("ORDECOMP_LEARNING_RATE", float, 0.02),
        max_iter=_env("ORDECOMP_MAX_ITER", int, 1000000),
        n_iter_no_change=_env("ORDECOMP_N_ITER_NO_CHANGE", int, 2000),
        l2_regularization=_env("ORDECOMP_L2_REGULARIZATION", float, 1.0),
        validation_fraction=_env("ORDECOMP_VALIDATION_FRACTION", float, 0.15),
        rollback=_env("ORDECOMP_ROLLBACK", flag, True),
        learning_rate_by_depth=_env("ORDECOMP_LEARNING_RATE_BY_DEPTH", _parse_rates, {1: 0.1}),
        standardize_y=_env("ORDECOMP_STANDARDIZE_Y", flag, True),
        residual_floor=_env("ORDECOMP_RESIDUAL_FLOOR", float, 1e-3),
    )


class ConvergenceCapWarning(RuntimeWarning):
    """A boosting fit used every iteration it was allowed, so early stopping never
    triggered and the model is not converged."""


def _report_fit(model, shape) -> None:
    """Warn about a fit that reached its iteration cap and, when ORDECOMP_FIT_LOG names a
    file, append one JSON line for it.

    The file is opened in append mode for each line, so fits running in separate joblib
    worker processes can share it.

    Set the variables below before the first parallel run of the process. A joblib worker
    keeps the environment it was started with, so a worker pool that is already running
    does not see a later change and writes no line.

    Two more environment variables:
        - ORDECOMP_FIT_LOG_MIN_ITER (default: the cap) also logs fits that came close.
        - ORDECOMP_FIT_LOG_TAG labels the lines (a runner sets it to the script name)."""
    n_iter, iteration_cap = int(getattr(model, "n_iter_", 0)), int(model.max_iter)
    capped = n_iter >= iteration_cap
    if capped:
        warnings.warn(
            f"boosting fit stopped at max_iter={iteration_cap} before early stopping triggered "
            f"(max_depth={model.max_depth}, {shape[0]} samples x {shape[1]} features); "
            "the model is not converged, raise ORDECOMP_MAX_ITER",
            ConvergenceCapWarning, stacklevel=3)
    path = os.environ.get("ORDECOMP_FIT_LOG")
    if not path or not (capped or n_iter >= _env("ORDECOMP_FIT_LOG_MIN_ITER", int, iteration_cap)):
        return
    record = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), pid=os.getpid(),
                  tag=os.environ.get("ORDECOMP_FIT_LOG_TAG", ""), capped=capped,
                  n_iter=n_iter, max_iter=iteration_cap, max_depth=model.max_depth,
                  interaction_cst=model.interaction_cst is not None,
                  learning_rate=model.learning_rate,
                  n_samples=int(shape[0]), n_features=int(shape[1]))
    file_descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(file_descriptor, (json.dumps(record) + "\n").encode())
    finally:
        os.close(file_descriptor)


class _Tracked:
    """Mixin behind every boosting model the library builds. It reports a fit which reaches
    max_iter, and applies the residual floor.

    How it is paired:
        - with the regressor, as :class:`_TrackedGBM`
        - with the classifier, for ``loss="log_loss"``, as :class:`_TrackedGBC`
        - the rollback subclasses add the truncation to the best validation iteration

    Two iteration counts:
        - ``n_iter_stopped_``: how many iterations the boosting loop ran, which is what a
          capped fit is judged on
        - ``n_iter_``: how many trees the model kept. The two differ only after a rollback."""

    # Residual floor: a second stopping criterion for near-deterministic
    # responses, where the validation loss keeps improving by more than tol for a
    # million stumps and the patience rule never fires. The fit is treated as
    # converged once the validation loss is below floor / 2 in the units of a
    # unit-variance response (half squared error): every further iteration can
    # change held-out R2 by less than `floor`, which for 1e-3 is below the precision
    # the bounds and N_1 are reported at. Meaningful only with y standardized
    # (ORDECOMP_STANDARDIZE_Y), which is why _make_gbm drops it otherwise. The class
    # attribute is off; estimator_config() turns it on at 1e-3 by default
    # (ORDECOMP_RESIDUAL_FLOOR), and _make_gbm sets it on every model it builds.
    residual_floor: float = 0.0

    def _should_stop(self, scores):
        if self.residual_floor > 0 and len(scores) and -scores[-1] < 0.5 * self.residual_floor:
            return True
        return super()._should_stop(scores)

    def fit(self, X, y, *args, **kwargs):
        super().fit(X, y, *args, **kwargs)
        self.n_iter_stopped_ = int(self.n_iter_)
        _report_fit(self, np.shape(X))
        return self


class _Rollback(_Tracked):
    """Keeps only the trees up to the best validation iteration.

    Early stopping ends a fit once the validation score has gone ``n_iter_no_change``
    iterations (the patience) without improving. scikit-learn keeps every tree the loop
    built, so the fitted model carries a tail: the trees added after its best validation
    score, about ``n_iter_no_change`` of them.

    The tail is harmless at a short patience and costly at a long one: the full model
    overfits it, which lowers R^2_full and with it every reading that rests on the full
    model.

    Since the depth-1 arm needs a long patience to converge (see the schedule comment
    above), the tail is dropped instead: the fitted model is the one at its best validation
    iteration, which is what LightGBM's and XGBoost's early stopping report.

    Truncating the tree list is a refit at that iteration, because boosting is
    sequential and the trees do not depend on when the loop ends."""

    def fit(self, X, y, *args, **kwargs):
        super().fit(X, y, *args, **kwargs)     # reports a capped loop before truncation
        scores = getattr(self, "validation_score_", None)
        if (getattr(self, "do_early_stopping_", False)
                and getattr(self, "_use_validation_data", False)
                and scores is not None and len(scores) > 1):
            # scores[0] is the score before the first tree, so argmax is a tree count
            best_iteration = max(1, int(np.argmax(np.asarray(scores))))
            del self._predictors[best_iteration:]        # n_iter_ is len(self._predictors)
        return self


class _TrackedGBM(_Tracked, HistGradientBoostingRegressor):
    """HistGradientBoostingRegressor with the tracking of :class:`_Tracked`. Every
    squared-error model the library builds (the two arms, any ladder rungs, nulls,
    per-pair arms, pipeline) comes from this class or :class:`_RollbackGBM`."""


class _RollbackGBM(_Rollback, HistGradientBoostingRegressor):
    """_TrackedGBM that keeps only the trees up to its best validation iteration."""


class _TrackedGBC(_Tracked, HistGradientBoostingClassifier):
    """HistGradientBoostingClassifier twin of :class:`_TrackedGBM` (``loss="log_loss"``).
    Binary only: the rollback truncation and the bracket's projection read one
    logit per row."""


class _RollbackGBC(_Rollback, HistGradientBoostingClassifier):
    """_TrackedGBC that keeps only the trees up to its best validation iteration."""


def _make_gbm(max_depth: Optional[int], random_state: int,
              interaction_cst=None, schedule: Optional[Dict] = None,
              loss: str = "squared_error") -> HistGradientBoostingRegressor:
    """``schedule`` is a schedule already resolved by ``estimator_config()``.

    Parallel code resolves it once in the calling process and hands it to every task,
    because a joblib worker keeps the environment it was started with: a pool that outlives
    a change to an ORDECOMP_* variable would otherwise fit on the old schedule.

    ``loss="log_loss"`` returns the classifier twin with the same schedule. Two notes:
        - The residual floor is in units of a unit-variance response and does not apply to
          log-loss, so it is dropped there without a warning (documented in
          docs/stability.md).
        - The scikit-learn default losses are left implicit, so the regression kwargs are
          exactly what they were."""
    _check_loss(loss)
    schedule = dict(schedule) if schedule is not None else estimator_config()
    rollback = schedule.pop("rollback")             # a class choice, not an estimator parameter
    by_depth = dict(schedule.pop("learning_rate_by_depth", None) or {})
    standardize = schedule.pop("standardize_y", False)   # applied in _fit_on_fold
    floor = float(schedule.pop("residual_floor", 0.0) or 0.0)
    if loss == "log_loss":
        floor = 0.0
    elif floor > 0 and not standardize:
        # the floor is in units of a unit-variance response, so without standardization it
        # is meaningless; drop it (with a warning) rather than refuse, so that
        # ORDECOMP_STANDARDIZE_Y=0 alone turns both off
        warnings.warn("ORDECOMP_RESIDUAL_FLOOR ignored because ORDECOMP_STANDARDIZE_Y=0: the floor "
                      "is in units of a unit-variance response", RuntimeWarning)
        floor = 0.0
    if max_depth is not None and int(max_depth) in by_depth:
        schedule["learning_rate"] = float(by_depth[int(max_depth)])
    model_kwargs = dict(
        max_depth=max_depth,
        max_leaf_nodes=None,          # let depth alone bound interaction order
        early_stopping=True,
        random_state=random_state,
        **schedule,
    )
    if interaction_cst is not None:
        model_kwargs["interaction_cst"] = interaction_cst
    if loss == "log_loss":
        model = (_RollbackGBC if rollback else _TrackedGBC)(**model_kwargs)
    else:
        model = (_RollbackGBM if rollback else _TrackedGBM)(**model_kwargs)
    model.residual_floor = floor
    return model


def _iterations(model) -> Tuple[int, int, int]:
    """(iterations the boosting loop ran, its cap, trees the model kept). The first and
    the third differ only for a rolled-back model, whose loop ran past the trees it keeps."""
    trees_kept = int(model.n_iter_)
    return int(getattr(model, "n_iter_stopped_", trees_kept)), int(model.max_iter), trees_kept
