"""The log-loss objective (experimental): the bracket for a 0/1 response.

Two things are tested here. First, that the regression path is untouched: ``loss`` left at
its default dispatches to exactly the code that ran before the keyword existed, and the
model factory builds the same estimator with the same parameters. Second, that the
log-loss path:
    1) runs end to end on planted logistic truth, 
    2) scores by deviance explained,
    3) reads a positive gain where an interaction was planted and none where it was not, and
    4) refuses a response that is not 0/1.

Nothing here is a calibration claim. Whether the lower end is a bound under log-loss
is not tested here.
"""
import numpy as np
import pandas as pd
import pytest

from ordecomp import (nonadditivity_bracket, depth_ladder, result_summary,
                      deviance_explained)
from ordecomp.boosting import _make_gbm, _TrackedGBM, _RollbackGBM, _TrackedGBC, _RollbackGBC


def _logistic_truth(n=1500, p=6, c=1.5, seed=0):
    """Additive logit with coefficients of scale 0.6 plus ``c * x0 * x1``; 0/1 labels."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    beta = rng.normal(size=p) * 0.6
    logit = X.values @ beta + c * X["x0"].values * X["x1"].values
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    return X, y


# ------------------------------------------------------------- regression path
def test_default_loss_is_squared_error_and_builds_the_regressor(monkeypatch):
    for rollback, model_class in (("0", _TrackedGBM), ("1", _RollbackGBM)):
        monkeypatch.setenv("ORDECOMP_ROLLBACK", rollback)
        model = _make_gbm(2, random_state=0)
        assert type(model) is model_class
        assert model.get_params() == _make_gbm(2, random_state=0, loss="squared_error").get_params()
        assert model.residual_floor > 0            # the floor applies to the regression path


def test_log_loss_builds_the_classifier_twin_with_the_same_schedule(monkeypatch):
    for rollback, model_class in (("0", _TrackedGBC), ("1", _RollbackGBC)):
        monkeypatch.setenv("ORDECOMP_ROLLBACK", rollback)
        model = _make_gbm(2, random_state=0, loss="log_loss")
        regressor = _make_gbm(2, random_state=0)
        assert type(model) is model_class
        shared = ("max_depth", "learning_rate", "max_iter", "n_iter_no_change",
                  "l2_regularization", "validation_fraction", "early_stopping", "random_state")
        assert {k: model.get_params()[k] for k in shared} == {
            k: regressor.get_params()[k] for k in shared
        }
        assert model.residual_floor == 0.0         # not defined in log-loss units


def test_unknown_loss_is_refused():
    X, y = _logistic_truth(n=200)
    with pytest.raises(ValueError, match="loss must be one of"):
        nonadditivity_bracket(X, y, n_splits=2, n_repeats=1, loss="poisson")


def test_squared_error_on_binary_labels_still_runs():
    """The Brier route: the regression estimator on 0/1 labels is a valid, unchanged use."""
    X, y = _logistic_truth(n=600)
    result = nonadditivity_bracket(X, y, n_splits=2, n_repeats=1, random_state=0)
    assert result.score_name == "R2"
    assert np.isfinite(result.R2_full)


# --------------------------------------------------------------- log-loss path
def test_deviance_explained_conventions():
    y = np.array([0, 0, 1, 1])
    assert deviance_explained(y, np.full(4, 0.5)) == pytest.approx(0.0)     # the base rate
    assert deviance_explained(y, np.array([0.0, 0.0, 1.0, 1.0])) == pytest.approx(1.0)
    assert deviance_explained(y, np.array([0.9, 0.9, 0.1, 0.1])) < 0.0        # worse than the null
    assert np.isnan(deviance_explained(np.zeros(4), np.full(4, 0.5)))          # one class


def test_log_loss_refuses_a_non_binary_response():
    X, y = _logistic_truth(n=200)
    with pytest.raises(ValueError, match="binary 0/1"):
        nonadditivity_bracket(X, y.astype(float) + 0.5, n_splits=2, n_repeats=1, loss="log_loss")
    with pytest.raises(ValueError, match="binary 0/1"):
        nonadditivity_bracket(X, y * 2, n_splits=2, n_repeats=1, loss="log_loss")


@pytest.mark.slow
def test_log_loss_bracket_on_planted_interaction():
    X, y = _logistic_truth(n=1500, c=1.5)
    result = nonadditivity_bracket(X, y, n_splits=3, n_repeats=1, random_state=0, loss="log_loss")
    assert result.score_name == "D"
    assert 0.0 < result.R2_full < 1.0                     # deviance explained, not R2
    assert result.R2_full > result.R2_1                       # the interaction is found
    assert result.bracket_gain is not None and result.bracket_gain > 0.0
    assert result.projection_leak is not None and result.projection_leak < 0.05
    assert (
        result.N_lo_mean >= 0.0 and result.N_up_mean <= 1.0 and result.N_lo_mean <= result.N_up_mean
    )
    row = result_summary(result)
    assert row["score_name"] == "D"
    for k in ("N_lo", "N_lo_mean", "N_up", "A_lo", "r2_projection", "bracket_gain", "bracket_slack"):
        assert np.isfinite(row[k]), k
    assert "R2_full" in row and row["R2_full"] == pytest.approx(
        result.R2_full
    )  # column names unchanged


@pytest.mark.slow
def test_log_loss_bracket_on_additive_logit_truth_reads_no_gain():
    X, y = _logistic_truth(n=1500, c=0.0)
    result = nonadditivity_bracket(X, y, n_splits=3, n_repeats=1, random_state=0, loss="log_loss")
    assert result.score_name == "D"
    assert result.N_lo_mean <= 0.03                             # floored at 0; fold noise at most
    assert result.projection_leak < 0.05


@pytest.mark.slow
def test_log_loss_ladder_runs_with_extra_rungs():
    """``depth_ladder`` with ``max_ladder_depth=2`` fits a depth-2 rung as a classifier too."""
    X, y = _logistic_truth(n=800)
    result = depth_ladder(X, y, max_ladder_depth=2, n_splits=2, n_repeats=1, random_state=0,
                              bracket=True, loss="log_loss")
    assert set(result.D) == {"D1", "D2", "D_higher"}
    assert result.bracket.score_name == "D"
    assert all(np.isfinite(gain) for gain in result.D.values())


# ------------------------------------------------------- imbalance (planted check)
def _imbalanced_logit(n=4000, p=6, seed=0, base=0.05):
    """Fitted-model logits at a low base rate: additive part plus ``x0 * x1``, intercept
    solved for the base rate. Stands in for a full model's ``decision_function``."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    eta0 = X.values @ (rng.normal(size=p) * 0.6) + X["x0"].values * X["x1"].values
    lower, upper = -30.0, 30.0
    for _ in range(80):
        midpoint = 0.5 * (lower + upper)
        lower, upper = (
            (midpoint, upper)
            if (1.0 / (1.0 + np.exp(-(eta0 + midpoint)))).mean() < base
            else (lower, midpoint)
        )
    return X, eta0 + 0.5 * (lower + upper)


def test_logit_projection_converges_at_a_low_base_rate():
    """The undamped Newton iteration diverged here (residual_share above 1, leak above 0.1)."""
    from ordecomp.projection import additive_logit_projection, LEAK_WARNING_THRESHOLD
    from ordecomp.boosting import estimator_config
    X, logit = _imbalanced_logit()
    proj, leak, residual_share, _ = additive_logit_projection(lambda Z: logit, X, 0, estimator_config())
    assert leak <= LEAK_WARNING_THRESHOLD
    assert 0.0 < residual_share < 1.0                  # the projection beats the constant forecast
    assert np.isfinite(proj(X)).all() and np.abs(proj(X)).max() < 30.0


def test_lower_end_is_withheld_when_the_logit_projection_is_incomplete():
    X, y = _logistic_truth(n=600)
    analysis = nonadditivity_bracket(X, y, n_splits=2, n_repeats=1, loss="log_loss")
    assert not analysis.lower_end_withheld
    analysis.projection_leak = 0.2                  # as an unconverged fold would report
    assert analysis.lower_end_withheld and analysis.N_lo == 0.0 and analysis.N_lo_mean == 0.0
    regression = nonadditivity_bracket(X, y.astype(float), n_splits=2, n_repeats=1)
    regression.projection_leak = 0.2
    assert not regression.lower_end_withheld          # the squared-error path only warns
