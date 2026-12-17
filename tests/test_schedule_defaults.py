"""The shipped schedule is the converged one.

conftest.py runs the rest of the suite on a faster schedule, so this is the one
place that asserts what a user actually gets by default. It clears the
environment overrides first, including the ones conftest sets.
"""
import pytest

from ordecomp.boosting import estimator_config

OVERRIDES = ("ORDECOMP_LEARNING_RATE", "ORDECOMP_MAX_ITER",
             "ORDECOMP_N_ITER_NO_CHANGE", "ORDECOMP_L2_REGULARIZATION",
             "ORDECOMP_VALIDATION_FRACTION", "ORDECOMP_ROLLBACK",
             "ORDECOMP_LEARNING_RATE_BY_DEPTH", "ORDECOMP_STANDARDIZE_Y",
             "ORDECOMP_RESIDUAL_FLOOR")


@pytest.fixture
def _no_overrides(monkeypatch):
    """Clear every schedule environment variable, so the test sees the shipped defaults."""
    for name in OVERRIDES:
        monkeypatch.delenv(name, raising=False)


def test_default_schedule_is_the_converged_one(_no_overrides):
    schedule = estimator_config()
    assert schedule["learning_rate"] == 0.02
    assert schedule["max_iter"] == 1000000
    assert schedule["n_iter_no_change"] == 2000
    assert schedule["l2_regularization"] == 1.0
    assert schedule["validation_fraction"] == 0.15
    assert schedule["rollback"] is True
    assert schedule["learning_rate_by_depth"] == {1: 0.1}


def test_environment_overrides_are_read_fresh(monkeypatch):
    monkeypatch.setenv("ORDECOMP_MAX_ITER", "123")
    assert estimator_config()["max_iter"] == 123
    monkeypatch.setenv("ORDECOMP_MAX_ITER", "456")
    assert estimator_config()["max_iter"] == 456


PERF_OVERRIDES = ("ORDECOMP_PERF_LEARNING_RATE", "ORDECOMP_PERF_MAX_ITER",
                  "ORDECOMP_PERF_N_ITER_NO_CHANGE", "ORDECOMP_PERF_L2_REGULARIZATION",
                  "ORDECOMP_PERF_VALIDATION_FRACTION", "ORDECOMP_PERF_ROLLBACK")


def test_perf_arms_share_the_default_schedule(monkeypatch):
    from ordecomp.perf_importance import perf_estimator_config
    for name in PERF_OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    schedule = perf_estimator_config()
    assert (schedule["learning_rate"], schedule["max_iter"], schedule["n_iter_no_change"]) == (0.02, 1000000, 2000)
    assert schedule["rollback"] is True


def test_default_per_depth_rate_is_depth_1_at_0_1(_no_overrides):
    """The shipped schedule: the depth-1 arm at 0.1, every other depth at the
    shared 0.02, and the mapping never reaches the estimator as a parameter."""
    from ordecomp.boosting import _make_gbm
    for depth, rate in ((1, 0.1), (2, 0.02), (8, 0.02)):
        params = _make_gbm(depth, random_state=0).get_params()
        assert params["learning_rate"] == rate
        assert "learning_rate_by_depth" not in params


def test_per_depth_rate_can_be_switched_off(monkeypatch):
    """ORDECOMP_LEARNING_RATE_BY_DEPTH=none gives one rate for every fit."""
    from ordecomp.boosting import _make_gbm
    monkeypatch.setenv("ORDECOMP_LEARNING_RATE", "0.02")
    monkeypatch.setenv("ORDECOMP_LEARNING_RATE_BY_DEPTH", "none")
    assert estimator_config()["learning_rate_by_depth"] == {}
    for depth in (1, 2, 8):
        assert _make_gbm(depth, random_state=0).get_params()["learning_rate"] == 0.02


def test_per_depth_rate_applies_only_to_the_named_depth(monkeypatch):
    from ordecomp.boosting import _make_gbm, _parse_rates
    monkeypatch.setenv("ORDECOMP_LEARNING_RATE", "0.02")
    monkeypatch.setenv("ORDECOMP_LEARNING_RATE_BY_DEPTH", "1:0.1")
    assert estimator_config()["learning_rate_by_depth"] == {1: 0.1}
    assert _make_gbm(1, random_state=0).get_params()["learning_rate"] == 0.1
    constraint = [[0], [1]]
    assert (
        _make_gbm(1, random_state=0, interaction_cst=constraint).get_params()["learning_rate"]
        == 0.1
    )
    assert _make_gbm(2, random_state=0).get_params()["learning_rate"] == 0.02
    assert _make_gbm(8, random_state=0).get_params()["learning_rate"] == 0.02
    assert _parse_rates("1:0.1, 2:0.05") == {1: 0.1, 2: 0.05}
    assert _parse_rates("") == {}
    with pytest.raises(ValueError):
        _parse_rates("1=0.1")


def test_per_depth_rate_travels_with_a_resolved_schedule(monkeypatch):
    """Parallel code resolves the schedule once and hands it to every task."""
    from ordecomp.boosting import _make_gbm
    monkeypatch.setenv("ORDECOMP_LEARNING_RATE_BY_DEPTH", "1:0.3")
    schedule = estimator_config()
    monkeypatch.setenv("ORDECOMP_LEARNING_RATE_BY_DEPTH", "none")
    assert _make_gbm(1, random_state=0, schedule=schedule).get_params()["learning_rate"] == 0.3
    assert (
        _make_gbm(1, random_state=0).get_params()["learning_rate"]
        == estimator_config()["learning_rate"]
    )
