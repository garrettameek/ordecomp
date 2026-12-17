"""A fit that reaches its iteration cap is reported, wherever it runs.

These run on a deliberately tiny cap so that capping is guaranteed, and on a
generous one so that it is not.
"""
import json
import warnings

import numpy as np
import pandas as pd
import pytest
from joblib.externals.loky import get_reusable_executor

from ordecomp.boosting import ConvergenceCapWarning, _make_gbm
from ordecomp.ladder import depth_ladder
from ordecomp.result import result_summary


def _data(n=240, seed=0):
    """Three normal features and a response with one main effect and one pairwise product."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    y = X.a + 0.5 * X.b * X.c + 0.1 * rng.normal(size=n)
    return X, y.to_numpy()


def test_capped_fits_are_counted_and_warned(monkeypatch):
    monkeypatch.setenv("ORDECOMP_MAX_ITER", "5")
    X, y = _data()
    with pytest.warns(RuntimeWarning, match="did not trigger"):
        result = depth_ladder(X, y, max_ladder_depth=1, full_depth=3, n_splits=2, n_repeats=1)
    assert result.bracket.n_capped[1] == 2 and result.bracket.n_capped[3] == 2
    row = result_summary(result)
    assert row["est_capped_folds"] == 4
    assert row["est_max_n_iter"] == 5


def test_uncapped_fits_are_silent(monkeypatch):
    monkeypatch.setenv("ORDECOMP_MAX_ITER", "20000")
    monkeypatch.setenv("ORDECOMP_LEARNING_RATE", "0.2")
    monkeypatch.setenv("ORDECOMP_N_ITER_NO_CHANGE", "5")
    X, y = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceCapWarning)
        warnings.filterwarnings("error", message="early stopping did not trigger")
        result = depth_ladder(X, y, max_ladder_depth=1, full_depth=3, n_splits=2, n_repeats=1)
    assert sum(result.bracket.n_capped.values()) == 0
    assert result_summary(result)["est_capped_folds"] == 0


def test_fit_log_collects_capped_fits_from_worker_processes(monkeypatch, tmp_path):
    log = tmp_path / "fits.jsonl"
    monkeypatch.setenv("ORDECOMP_MAX_ITER", "5")
    monkeypatch.setenv("ORDECOMP_FIT_LOG", str(log))
    monkeypatch.setenv("ORDECOMP_FIT_LOG_TAG", "unit-test")
    # A worker started by an earlier test would not see the variables set above.
    get_reusable_executor().shutdown(wait=True)
    X, y = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        depth_ladder(X, y, max_ladder_depth=1, full_depth=3, n_splits=2, n_repeats=1,
                     n_jobs=2)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 4                       # 2 folds x (depth 1, depth 3)
    assert all(
        record["capped"] and record["max_iter"] == 5 and record["tag"] == "unit-test"
        for record in lines
    )
    assert {record["max_depth"] for record in lines} == {1, 3}


def test_fit_log_is_quiet_for_converged_fits(monkeypatch, tmp_path):
    log = tmp_path / "fits.jsonl"
    monkeypatch.setenv("ORDECOMP_FIT_LOG", str(log))
    monkeypatch.setenv("ORDECOMP_MAX_ITER", "20000")
    monkeypatch.setenv("ORDECOMP_LEARNING_RATE", "0.2")
    monkeypatch.setenv("ORDECOMP_N_ITER_NO_CHANGE", "5")
    X, y = _data()
    _make_gbm(2, random_state=0).fit(X, y)
    assert not log.exists()
    monkeypatch.setenv("ORDECOMP_FIT_LOG_MIN_ITER", "1")   # log every fit
    _make_gbm(2, random_state=0).fit(X, y)
    record = json.loads(log.read_text())
    assert record["capped"] is False and record["n_iter"] >= 1


def test_tracked_model_behaves_like_the_sklearn_estimator():
    from sklearn.base import clone
    from sklearn.ensemble import HistGradientBoostingRegressor
    model = _make_gbm(2, random_state=0)
    assert isinstance(model, HistGradientBoostingRegressor)
    cloned = clone(model)
    assert type(cloned) is type(model) and cloned.get_params() == model.get_params()


# --------------------------------------------------------------------- rollback
def test_rollback_keeps_the_best_validation_iteration(monkeypatch):
    """The fitted model is the prefix of trees up to the best validation score, and
    predicts exactly what that prefix predicts."""
    import numpy as np
    from ordecomp.boosting import _RollbackGBM, _TrackedGBM
    monkeypatch.setenv("ORDECOMP_MAX_ITER", "3000")
    monkeypatch.setenv("ORDECOMP_N_ITER_NO_CHANGE", "60")
    X, y = _data(n=400)
    monkeypatch.setenv("ORDECOMP_ROLLBACK", "0")
    plain = _make_gbm(2, random_state=0).fit(X, y)
    assert type(plain) is _TrackedGBM
    monkeypatch.setenv("ORDECOMP_ROLLBACK", "1")
    rolled = _make_gbm(2, random_state=0).fit(X, y)
    assert type(rolled) is _RollbackGBM

    best = int(np.argmax(plain.validation_score_))      # index 0 is "before any tree"
    assert 0 < best < plain.n_iter_                     # the tail exists to drop
    assert rolled.n_iter_ == best                       # and was dropped
    assert rolled.n_iter_stopped_ == plain.n_iter_      # the loop itself is unchanged
    staged = list(plain.staged_predict(X))
    np.testing.assert_array_equal(rolled.predict(X), staged[best - 1])


def test_rollback_still_reports_a_capped_fit(monkeypatch):
    """Truncation must not hide a fit whose loop used every iteration it had."""
    monkeypatch.setenv("ORDECOMP_MAX_ITER", "5")
    monkeypatch.setenv("ORDECOMP_ROLLBACK", "1")
    X, y = _data()
    with pytest.warns(RuntimeWarning, match="did not trigger"):
        result = depth_ladder(X, y, max_ladder_depth=1, full_depth=3, n_splits=2, n_repeats=1)
    assert result.bracket.n_capped[1] == 2 and result.bracket.n_capped[3] == 2
    row = result_summary(result)
    assert row["est_capped_folds"] == 4 and row["est_max_n_iter"] == 5
    assert row["est_rollback"] is True
    assert row["est_max_n_kept"] <= row["est_max_n_iter"]


def test_rollback_is_off_when_the_environment_says_so(monkeypatch):
    monkeypatch.setenv("ORDECOMP_ROLLBACK", "off")
    X, y = _data()
    row = result_summary(depth_ladder(X, y, max_ladder_depth=1, full_depth=3,
                                                n_splits=2, n_repeats=1))
    assert row["est_rollback"] is False
    assert row["est_max_n_kept"] == row["est_max_n_iter"]


def test_a_bad_flag_is_an_error(monkeypatch):
    from ordecomp.boosting import estimator_config
    monkeypatch.setenv("ORDECOMP_ROLLBACK", "maybe")
    with pytest.raises(ValueError, match="ORDECOMP_ROLLBACK"):
        estimator_config()
