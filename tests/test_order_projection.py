"""The order-2 projection (public, part of the optional ladder): complete on a pairwise
target, incomplete by the right amount on a pure order-3 target, and inert for the k = 1
path."""
import numpy as np
import pandas as pd
import pytest

from ordecomp.projection import (_pairwise_spline_knots, additive_projection,
                              fold_order_projection_scores, order_projection)
from ordecomp.boosting import estimator_config


def _X(n=1500, p=4, seed=0):
    """A table of independent standard normal features."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])


def test_knot_budget():
    assert _pairwise_spline_knots(12) == 8            # 12 * 10 + 66 * 100 = 6720
    assert _pairwise_spline_knots(30) is not None      # smaller basis, still feasible
    assert _pairwise_spline_knots(200) is None         # 19900 pairs: no spline family


def test_pairwise_target_is_reproduced():
    X = _X()
    target = X.x0 * X.x1 + np.sin(1.5 * X.x2) + 0.5 * X.x3 ** 2
    proj, leak, residual_share, leak_variance = order_projection(lambda Z: (Z.x0 * Z.x1 + np.sin(1.5 * Z.x2)
                                                             + 0.5 * Z.x3 ** 2).to_numpy(),
                                                  X, 0, estimator_config(), order=2)
    assert leak < 0.01
    assert residual_share < 0.02                                # the order-<=2 space contains f
    assert np.corrcoef(proj(X), target)[0, 1] > 0.99


def test_order3_target_leaves_its_variance_in_the_residual():
    X = _X()
    target = X.x0 * X.x1 * X.x2
    proj, leak, residual_share, leak_variance = order_projection(lambda Z: (Z.x0 * Z.x1 * Z.x2).to_numpy(),
                                                  X, 0, estimator_config(), order=2)
    # x0 x1 x2 on independent standard normals is orthogonal to every order-<=2
    # function, so the projection should be near zero and the residual near all of f
    assert leak < 0.01
    assert proj.leak_oof < 0.005
    assert residual_share > 0.85
    assert np.var(proj(X)) < 0.15 * np.var(target)


def test_order_one_is_refused_and_additive_path_untouched():
    X = _X(n=400)
    with pytest.raises(ValueError):
        order_projection(lambda Z: Z.x0.to_numpy(), X, 0, estimator_config(), order=1)
    proj, leak, residual_share, leak_variance = additive_projection(lambda Z: (Z.x0 + Z.x1 ** 2).to_numpy(),
                                                     X, 0, estimator_config())
    assert leak < 0.02 and residual_share < 0.05


def test_fold_scores_shape():
    X = _X(n=600)
    y = (X.x0 * X.x1 + X.x2).to_numpy()

    class _ExactModel:
        """A stand-in model that returns the exact response, a pairwise product plus a main
        effect."""

        def predict(self, Z):
            return (Z.x0 * Z.x1 + Z.x2).to_numpy()

    test_rows = np.arange(0, 600, 5)
    out = fold_order_projection_scores(_ExactModel(), X, y, test_rows, 0,
                                       estimator_config(), order=2)
    assert set(out) == {"r2_proj", "gain", "leak", "residual_share", "leak_share", "leak_oof", "leak_share_oof"}
    assert out["leak_oof"] <= out["leak"] + 1e-9
    assert out["r2_proj"] > 0.95 and abs(out["gain"]) < 0.05
