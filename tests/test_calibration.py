"""Tests for the estimator-validation and calibration additions.

Covers three behaviors the validation workflow relies on:
  * ``rotate_basis`` is a genuine rotation at every strength;
  * the Givens ground truth matches the closed form, the depth-1 reading
    recovers it and the bracket holds it;
  * the matched-dimension and sample-size controls run and return the
    documented columns.
"""
import numpy as np
import pandas as pd
import pytest

from ordecomp import (
    analytic_order_shares, givens_basis, givens_matrix, givens_truth,
    greedy_decorrelated_subset, depth_ladder, nonadditivity_bracket,
    pad_with_noise, partial_spearman, planted_interaction, planted_with_target,
    plateau_report, rotate_basis, sample_size_curve, result_summary,
)


# --------------------------------------------------------------------------
# rotations
# --------------------------------------------------------------------------
@pytest.mark.parametrize("strength", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_rotate_basis_is_orthogonal(strength):
    X, _, _ = planted_interaction(n_samples=200, n_features=6, seed=0)
    X_rotated = rotate_basis(X, strength=strength, seed=1)
    rotation = np.linalg.lstsq(X.to_numpy(), X_rotated.to_numpy(), rcond=None)[0]
    singular_values = np.linalg.svd(rotation, compute_uv=False)
    assert np.allclose(singular_values, 1.0, atol=1e-8)          # orthogonal at every strength
    # an orthogonal map preserves the total sum of squares of the design
    assert abs(np.linalg.norm(X_rotated.to_numpy()) - np.linalg.norm(X.to_numpy())) < 1e-8


# --------------------------------------------------------------------------
# analytic order transfer
# --------------------------------------------------------------------------
@pytest.mark.parametrize("theta,d1", [(0.0, 0.0), (15.0, 0.25), (22.5, 0.5),
                                      (45.0, 1.0), (90.0, 0.0)])
def test_givens_shares_match_closed_form(theta, d1):
    rotation = givens_matrix(6, 0, 1, np.radians(theta))
    shares = analytic_order_shares(rotation, 0, 1)
    assert abs(shares["D1_share"] - d1) < 1e-10
    assert abs(shares["total"] - 1.0) < 1e-10           # D1 + D2 = 1 exactly


def test_haar_order1_share_has_mean_two_over_p_plus_two():
    """A *random* rotation converts ~2/(p+2) of a planted pairwise term into main
    effects, so the apparent order transfer shrinks with dimension."""
    for p in (10, 100):
        rng = np.random.default_rng(0)
        vals = []
        for k in range(40):
            orthogonal, _ = np.linalg.qr(rng.normal(size=(p, p)))
            vals.append(analytic_order_shares(orthogonal, 0, 1)["D1_share"])
        assert abs(np.mean(vals) - 2.0 / (p + 2)) < 0.3 / p


@pytest.mark.slow
def test_the_depth_1_reading_and_the_bracket_follow_the_givens_curve():
    """The tabular-regression paper's Givens check, in miniature. At 0 degrees a planted product is all
    nonadditive, and at 45 degrees it is exactly additive with the target unchanged.
    The depth-1 reading tracks the closed form and the bracket holds it."""
    X, y, gt = planted_interaction(n_samples=900, n_features=6, order=2,
                                   interaction_coef=2.5, noise=0.3, seed=0)
    spectra = {}
    for theta in (0.0, 45.0):
        result = spectra[theta] = nonadditivity_bracket(givens_basis(X, theta, 0, 1), y,
                                                    n_splits=5, n_repeats=1)
        truth = givens_truth(theta, gt)["N_true"]
        assert abs(result.N_1 - truth) < 0.12, (theta, result.N_1, truth)
        # one draw on the suite's short schedule: allow a few points either side
        assert result.N_lo_conf() <= truth + 0.03 and result.N_up >= truth - 0.03, (
            theta, result.N_lo_conf(), result.N_up, truth)
    assert spectra[0.0].N_lo_conf() > 0.1          # the product is detected
    assert spectra[45.0].N_lo_conf() == 0.0        # and is not, once it is additive
    # R2_full is unchanged by the rotation (information is preserved)
    assert abs(spectra[0.0].R2_full - spectra[45.0].R2_full) < 0.08


# --------------------------------------------------------------------------
# constrained additive readings (N_constrained, N_best) and their specification range
# (N_additive_range, which is not the held-out bracket)
# --------------------------------------------------------------------------
@pytest.mark.slow
def test_the_two_additive_readings_span_the_truth():
    X, y, truth = planted_interaction(n_samples=900, n_features=6, order=2,
                                   interaction_coef=2.5, noise=0.3, seed=0)
    result = depth_ladder(X, y, max_ladder_depth=1, n_splits=5, n_repeats=1,
                              constrained_additive=True)
    lower, upper = result.N_additive_range
    assert lower <= truth["N_true"] <= upper + 0.05
    assert result.r2_constrained is not None


@pytest.mark.slow
def test_additive_cst_depths_selects_on_internal_split():
    """constrained_depths fits the constrained additive model at several depths, records the
    held-out R2 of each, and picks a depth per fold on the INTERNAL validation split.
    The deep single-feature model overfits smooth main effects, so on planted data its
    held-out R2 should not beat the shallow constrained additive models, and N_best should land
    between (or at) the two fixed-specification readings."""
    X, y, truth = planted_interaction(n_samples=900, n_features=6, order=2,
                                   interaction_coef=2.5, noise=0.3, seed=0)
    result = depth_ladder(X, y, max_ladder_depth=1, n_splits=5, n_repeats=1,
                              constrained_depths=(1, 2, 3))
    assert result.N_constrained is not None and result.N_best is not None
    assert set(result.constrained_by_depth) == {1, 2, 3, result.bracket.full_depth}
    assert len(result.selected_depths) == 5
    assert all(depth in (1, 2, 3, result.bracket.full_depth) for depth in result.selected_depths)
    assert result.additive_best_depth in (1, 2, 3, result.bracket.full_depth)
    # the constrained depth-1 model is the depth-1 arm fitted through the same factory
    assert abs(result.constrained_by_depth[1].r2_mean - result.scores_by_depth[1].r2_mean) < 0.03
    # the selected model is never worse than the worst fixed specification
    lower = min(result.scores_by_depth[1].r2_mean, result.r2_constrained)
    assert result.r2_constrained_selected >= lower - 0.02
    assert abs(result.N_best - truth["N_true"]) < 0.10
    row = result_summary(result)
    assert abs(row["N_best"] - 100 * result.N_best) < 1e-9
    assert row["additive_best_depth"] == result.additive_best_depth
    assert all(f"r2_constrained_d{depth}" in row for depth in (1, 2, 3, result.bracket.full_depth))


# --------------------------------------------------------------------------
# planted_with_target
# --------------------------------------------------------------------------
@pytest.mark.parametrize("N_true,r2", [(0.0, 0.5), (0.1, 0.35), (0.3, 0.6), (0.5, 0.8)])
def test_planted_with_target_hits_requested_truth(N_true, r2):
    _, _, truth = planted_with_target(N_true=N_true, r2_ceiling=r2,
                                   n_samples=400, n_features=20, seed=2)
    assert abs(truth["N_true"] - N_true) < 1e-9
    assert abs(truth["r2_ceiling"] - r2) < 1e-9


# --------------------------------------------------------------------------
# matched-dimension helpers
# --------------------------------------------------------------------------
def test_greedy_decorrelated_subset_reduces_redundancy():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(300, 5))
    X = pd.DataFrame(np.hstack([base, base + 0.01 * rng.normal(size=(300, 5))]),
                     columns=[f"c{i}" for i in range(10)])
    keep = greedy_decorrelated_subset(X, 5, seed=0)
    assert len(keep) == 5
    abs_corr = np.abs(np.corrcoef(X[keep].to_numpy(), rowvar=False))
    np.fill_diagonal(abs_corr, 0.0)
    assert abs_corr.max() < 0.9          # the near-duplicate partners were not both kept


def test_pad_with_noise_preserves_original_columns():
    X = pd.DataFrame(np.zeros((10, 3)), columns=list("abc"))
    X_padded = pad_with_noise(X, 7, seed=0)
    assert X_padded.shape == (10, 10)
    assert list(X_padded.columns[:3]) == list("abc")


# --------------------------------------------------------------------------
# sample-size calibration
# --------------------------------------------------------------------------
def test_sample_size_curve_and_plateau_report():
    X, y, _ = planted_with_target(N_true=0.4, r2_ceiling=0.7, n_samples=700,
                                  n_features=10, seed=0)
    curve = sample_size_curve(X, y, sizes=(250, 500), n_draws=2, n_splits=3, n_repeats=1)
    assert {"size", "draw", "N_1", "R2_full"}.issubset(curve.columns)
    assert set(curve["size"]) == {250, 500, 700}
    report = plateau_report(curve)
    assert {"slope_top", "plateaued", "value_full"}.issubset(report)


def test_partial_spearman_removes_a_pure_confound():
    """a and b share only a common driver x; the raw correlation is high and the
    partial correlation must collapse -- the situation for N vs any cross-target
    quantity when both are driven by series size."""
    n = 60
    trend = np.arange(1, n + 1, dtype=float)
    series_a = trend + np.random.default_rng(0).normal(scale=12.0, size=n)
    series_b = trend + np.random.default_rng(1).normal(scale=12.0, size=n)
    out = partial_spearman(series_a, series_b, trend)
    assert out["rho_raw"] > 0.5
    assert abs(out["rho_partial"]) < 0.4      # the shared driver is removed
    assert out["p_partial"] > out["p_raw"]


def test_planted_interaction_refuses_a_term_that_is_not_an_interaction():
    """One feature is a main effect and a repeated index is a univariate power: for either,
    the recorded ``N_true`` would be false."""
    with pytest.raises(ValueError):
        planted_interaction(order=1)
    with pytest.raises(ValueError):
        planted_interaction(order=2, interacting=[0, 0])


def test_detection_floor_with_one_draw_has_a_finite_threshold():
    from ordecomp.calibration import detection_floor
    floor = detection_floor(n_samples=120, n_features=4, r2_ceiling=0.6, N_true_grid=(0.0, 0.4),
                            n_draws=1, n_splits=2, n_repeats=1, full_depth=3)
    assert np.isfinite(floor.attrs["threshold"])
