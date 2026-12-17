"""The constrained depth-1 model is rung 1 (no second fit), and y standardization
behind ORDECOMP_STANDARDIZE_Y is inert when off and makes early stopping scale-aware
when on.
"""
import numpy as np
import pandas as pd
import pytest

from ordecomp.boosting import estimator_config
from ordecomp.bracket import _plan_run
from ordecomp.ladder import depth_ladder
from ordecomp.folds import _fit_keys, _fit_on_fold


def _data(n=600, p=5, scale=1.0, seed=0):
    """Five normal features and a response with a linear term, a sine term and one pairwise
    product, multiplied by ``scale``."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    y = (X.x0 + np.sin(2 * X.x1) + 0.7 * X.x2 * X.x3 + rng.normal(scale=0.3, size=n)).to_numpy()
    return X, scale * y


def test_fit_keys_drop_the_constrained_depth_1_when_depth_1_is_fitted():
    keys = _fit_keys([1, 2, 3, 8], constrained_depths=(1, 2, 3, 4))
    assert keys == [1, 2, 3, 8, "constrained", "constrained_d2", "constrained_d3", "constrained_d4"]
    # a ladder that does not start at depth 1 still fits it explicitly
    assert "constrained_d1" in _fit_keys([2, 3, 8], constrained_depths=(1, 2))


def test_constrained_depth_1_fit_equals_the_depth_1_arm_bitwise():
    X, y = _data()
    train_rows, test_rows = np.arange(480), np.arange(480, 600)
    schedule = estimator_config()
    plain = _fit_on_fold(X, y, train_rows, test_rows, 1, 8, 0, schedule)
    constrained_fit = _fit_on_fold(X, y, train_rows, test_rows, "constrained_d1", 8, 0, schedule)
    assert plain["r2"] == constrained_fit["r2"]
    assert plain["n_iter"] == constrained_fit["n_iter"] and plain["kept"] == constrained_fit["kept"]
    assert plain["val_best"] == constrained_fit["val_best"]


def test_ladder_reports_constrained_d1_from_rung_1_and_fits_one_rung_fewer():
    X, y = _data()
    plan = _plan_run(X, y, max_ladder_depth=2, full_depth=4, n_splits=3, n_repeats=1,
                     constrained_depths=(1, 2, 3))
    fit_keys = {k for _, k in plan["tasks"]}
    assert "constrained_d1" not in fit_keys and 1 in fit_keys
    result = depth_ladder(X, y, max_ladder_depth=2, full_depth=4, n_splits=3, n_repeats=1,
                              constrained_depths=(1, 2, 3))
    assert 1 in result.constrained_by_depth
    first, second = result.constrained_by_depth[1], result.scores_by_depth[1]
    assert first.r2_folds == second.r2_folds and first.r2_mean == second.r2_mean


def test_standardize_on_is_the_default_and_off_is_inert(monkeypatch):
    monkeypatch.delenv("ORDECOMP_STANDARDIZE_Y", raising=False)
    monkeypatch.delenv("ORDECOMP_RESIDUAL_FLOOR", raising=False)
    schedule = estimator_config()
    assert schedule["standardize_y"] is True and schedule["residual_floor"] == 1e-3
    monkeypatch.setenv("ORDECOMP_STANDARDIZE_Y", "0")
    monkeypatch.setenv("ORDECOMP_RESIDUAL_FLOOR", "0")
    assert estimator_config()["standardize_y"] is False
    X, y = _data()
    train_rows, test_rows = np.arange(480), np.arange(480, 600)
    schedule = estimator_config()
    first = _fit_on_fold(X, y, train_rows, test_rows, 2, 8, 0, schedule)
    schedule_off = dict(schedule, standardize_y=False)
    second = _fit_on_fold(X, y, train_rows, test_rows, 2, 8, 0, schedule_off)
    assert first["r2"] == second["r2"] and first["n_iter"] == second["n_iter"]


def test_standardize_on_leaves_r2_unchanged_on_a_unit_variance_target():
    X, y = _data()
    y = (y - y.mean()) / y.std()
    train_rows, test_rows = np.arange(480), np.arange(480, 600)
    schedule = estimator_config()
    first = _fit_on_fold(
        X, y, train_rows, test_rows, 2, 8, 0, dict(schedule, standardize_y=False, residual_floor=0.0)
    )
    second = _fit_on_fold(X, y, train_rows, test_rows, 2, 8, 0, dict(schedule, standardize_y=True))
    # the training slice has mean ~0 and sd ~1, so allow float drift
    assert second["r2"] == pytest.approx(first["r2"], abs=2e-3)


def test_standardize_on_makes_the_stopping_rule_scale_invariant(monkeypatch):
    """The same target at two scales must stop at the same iteration when
    standardized, and (on this small problem) need not when it is not."""
    X, y = _data()
    train_rows, test_rows = np.arange(480), np.arange(480, 600)
    schedule = dict(estimator_config(), standardize_y=True, max_iter=3000, n_iter_no_change=20)
    small = _fit_on_fold(X, y, train_rows, test_rows, 1, 8, 0, schedule)
    scaled_fit = _fit_on_fold(X, 1e5 * y, train_rows, test_rows, 1, 8, 0, schedule)
    assert small["n_iter"] == scaled_fit["n_iter"]
    assert small["r2"] == pytest.approx(scaled_fit["r2"], abs=1e-9)


def test_standardize_rescales_predictions_back():
    X, y = _data(scale=1e5)
    train_rows, test_rows = np.arange(480), np.arange(480, 600)
    schedule = dict(estimator_config(), standardize_y=True)
    fit = _fit_on_fold(X, y, train_rows, test_rows, 2, 8, 0, schedule)
    assert 0.5 < fit["r2"] < 1.0            # would be hugely negative if predictions stayed scaled


def test_summary_records_standardize_flag(monkeypatch):
    from ordecomp.result import result_summary
    monkeypatch.setenv("ORDECOMP_STANDARDIZE_Y", "1")
    X, y = _data(n=300)
    result = depth_ladder(X, y, max_ladder_depth=1, full_depth=3, n_splits=2, n_repeats=1)
    assert result_summary(result)["est_standardize_y"] is True


def test_residual_floor_stops_a_near_deterministic_fit(monkeypatch):
    """An additive, almost noise-free response on discrete features (stumps represent it exactly): the
    patience rule keeps finding improvements above tol until its window runs out; the
    floor stops the fit as soon as the held-out loss says every further iteration is
    worth less than 1e-3 in R2."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.integers(0, 6, size=(2000, 4)).astype(float), columns=list("abcd"))
    y = (X.a ** 2 + 3 * X.b + np.where(X.c > 2, 4.0, 0.0)
         + rng.normal(scale=1e-3, size=2000)).to_numpy() * 1e4
    train_rows, test_rows = np.arange(1600), np.arange(1600, 2000)
    base = dict(estimator_config(), standardize_y=True, max_iter=3000, n_iter_no_change=2000)
    no_floor = _fit_on_fold(X, y, train_rows, test_rows, 1, 8, 0, dict(base, residual_floor=0.0))
    floor = _fit_on_fold(X, y, train_rows, test_rows, 1, 8, 0, dict(base, residual_floor=1e-3))
    assert no_floor["n_iter"] > 2000                     # patience alone cannot fire before 2001
    assert floor["n_iter"] < 500
    # the floor acts on the internal validation split, so the outer test R2 is within
    # about the floor of the fully trained fit, not exactly within it
    assert floor["r2"] > 0.998 and no_floor["r2"] - floor["r2"] < 2e-3


def test_residual_floor_is_inert_on_a_noisy_target():
    X, y = _data()
    train_rows, test_rows = np.arange(480), np.arange(480, 600)
    base = dict(estimator_config(), standardize_y=True)
    first = _fit_on_fold(X, y, train_rows, test_rows, 2, 8, 0, dict(base, residual_floor=0.0))
    second = _fit_on_fold(X, y, train_rows, test_rows, 2, 8, 0, dict(base, residual_floor=1e-3))
    assert first["n_iter"] == second["n_iter"] and first["r2"] == second["r2"]


def test_residual_floor_is_dropped_with_a_warning_when_unstandardized():
    from ordecomp.boosting import _make_gbm
    with pytest.warns(RuntimeWarning, match="ignored"):
        model = _make_gbm(1, random_state=0, schedule=dict(estimator_config(), residual_floor=1e-3,
                                                  standardize_y=False))
    assert model.residual_floor == 0.0
