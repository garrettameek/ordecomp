"""The optional within-family ladder: ``max_ladder_depth >= 2`` adds rungs at intermediate
depths (``--ladder-depth`` on the command line).

These rungs are off by default. The tests here check that the option still works as
documented on the ladder page: the extra rungs leave the
bracket untouched, planted structure shows on the expected rung of synthetic data, and
the reading built on rung differences is gated.

The command line's ``--ladder-depth`` and ``--null`` are tested in test_cli.py, the
runtime estimates of the null in test_estimate.py, and the order-k projection in
test_order_projection.py.
"""
import numpy as np
import pandas as pd
import pytest

from ordecomp import (depth_ladder, planted_interaction, planted_with_target,
                      rotate_basis, result_summary)


def _synth(kind, n=1200, seed=0):
    """Five normal features and a response of the named kind: additive, one pairwise product, or
    one three-way product."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"x{i}" for i in range(5)])
    if kind == "additive":
        y = 1.5 * X.x0 + X.x1 - 0.8 * X.x2
    elif kind == "pairwise":
        y = X.x0 + X.x1 + 2.0 * X.x0 * X.x1
    elif kind == "threeway":
        y = X.x0 + X.x1 + X.x2 + 2.5 * X.x0 * X.x1 * X.x2
    else:
        raise ValueError(kind)
    y = y + rng.normal(scale=0.3, size=n)
    return X, y.values


def test_extra_rungs_do_not_change_the_bracket():
    """The bracket rests on the depth-1 arm, the full model and the projection. Rungs
    at depth 2 and 3 are separate fits, so every bracket number is the same with them."""
    X, y = _synth("pairwise", n=600)
    fit_kwargs = dict(full_depth=4, n_splits=3, n_repeats=2, bracket=True, random_state=0)
    two_arm = depth_ladder(X, y, max_ladder_depth=1, **fit_kwargs)
    ladder = depth_ladder(X, y, max_ladder_depth=3, **fit_kwargs)
    assert set(two_arm.D) == {"D1", "D_higher"}
    assert set(ladder.D) == {"D1", "D2", "D3", "D_higher"}
    for name in ("N_lo", "N_lo_mean", "N_up", "N_up_mean", "A_lo", "N_1", "R2_full",
                 "bracket_gain_folds", "bracket_slack_folds", "r2_projection_folds"):
        assert getattr(two_arm.bracket, name) == getattr(ladder.bracket, name), name
    assert two_arm.bracket.N_lo_conf() == ladder.bracket.N_lo_conf()


def test_an_additive_response_has_no_rung_differences():
    X, y = _synth("additive")
    result = depth_ladder(X, y, max_ladder_depth=3, full_depth=6, n_splits=4, n_repeats=1)
    assert result.bracket.R2_full > 0.85
    # essentially all of the full model's R2 is reached by the depth-1 arm
    assert result.D_share["D1"] > 0.9
    assert result.D["D2"] < 0.05
    assert result.D["D3"] < 0.05


def test_a_planted_pair_shows_at_depth_2():
    X, y = _synth("pairwise")
    result = depth_ladder(X, y, max_ladder_depth=3, full_depth=6, n_splits=4, n_repeats=1)
    # the gain from depth 1 to depth 2 is the largest rung difference
    assert result.D["D2"] > 0.2
    assert result.D["D2"] > result.D["D3"]


def test_a_planted_triple_shows_at_depth_3():
    X, y = _synth("threeway")
    result = depth_ladder(X, y, max_ladder_depth=3, full_depth=6, n_splits=4, n_repeats=1)
    # a pure trilinear term gives the depth-2 rung little and the deeper models a gain
    assert (result.D["D3"] + result.D["D_higher"]) > 0.1
    assert result.D["D3"] >= result.D["D2"]


def test_a_pure_planted_triple_gains_more_at_depth_3_than_at_depth_2():
    X, y, truth = planted_interaction(n_samples=900, n_features=6, order=3,
                                   interaction_coef=3.0, noise=0.3, seed=1)
    result = depth_ladder(X, y, max_ladder_depth=3, n_splits=5, n_repeats=1)
    assert truth["order"] == 3
    assert result.D_share["D3"] > result.D_share["D2"]


@pytest.mark.slow
def test_a_rotation_lowers_the_depth_2_rung_difference():
    X, y, _ = planted_interaction(n_samples=800, n_features=6, order=2,
                                  interaction_coef=2.5, noise=0.3, seed=0)
    d2_native = depth_ladder(X, y, max_ladder_depth=3, n_splits=5, n_repeats=1).D_share["D2"]
    X_rotated = rotate_basis(X, strength=1.0, seed=2)
    d2_rot = depth_ladder(X_rotated, y, max_ladder_depth=3, n_splits=5, n_repeats=1).D_share["D2"]
    # the reading is relative to the basis: the native product basis shows more at depth 2
    assert d2_native > d2_rot


def test_beyond_pairwise_is_nan_when_unresolved():
    """A denominator smaller than twice its own fold spread must not be turned
    into a quotable percentage."""
    X, y, _ = planted_with_target(N_true=0.0, r2_ceiling=0.5, n_samples=300,
                                  n_features=10, seed=0)
    result = depth_ladder(X, y, max_ladder_depth=3, n_splits=3, n_repeats=1)
    row = result_summary(result)
    assert not row["beyond_pairwise_resolved"]
    assert np.isnan(row["beyond_pairwise"])
