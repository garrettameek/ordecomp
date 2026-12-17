"""Checks that ordecomp's public names and their arguments have not changed.

WHY THIS FILE EXISTS
--------------------
ordecomp is a stand-alone library, but other packages used by the author
(compound-triage packages) depends on a *specific, narrow* slice of ordecomp's
public API to select the interaction terms its GA2M should include. That
package imports ordecomp lazily as an optional extra, so **neither project's CI
runs the two together** by default -- which means a rename or a return-shape
change made during an ordecomp revision would break that package without an error
here, to be found much later.

This test checks that interaction term selection slice of ordecomp, using its own
own CI, at the moment the change is made. It imports **no** downstream package --
it only asserts what ordecomp does. If you intend to change one of the
signatures or return fields below, that is a breaking change to the public
names.  Instead, we recommend bumping the minor version and update the other 
package's version pin (see ``docs/stability.md``).

What must not change:
  * ``depth_ladder(X, y, ..., constrained_additive=<bool>)`` accepts constrained_additive
  * ``result_summary(result)`` -> dict with keys N_1, N_constrained, beyond_pairwise,
    beyond_pairwise_resolved  (N_1 and beyond_pairwise are PERCENTAGES)
  * ``performance_interaction_importance(X, y, feature_names=..., ...)`` ->
    PerfImportance with ``.pairwise`` cols {feature_i, feature_j, delta_R2,
    delta_R2_std} and ``.threeway`` cols {feature_i, feature_j, feature_k,
    delta_R2, delta_R2_std}

  * the bracket's projection arms: ``additive_projection``,
    ``order_projection``, ``fold_projection_scores``,
    ``fold_order_projection_scores``, ``bracket_slack``, ``LEAK_WARNING_THRESHOLD``

What is deliberately NOT public is checked too: see
``test_bracket_internals_stay_private`` at the end of this file.
"""
import inspect

import numpy as np
import pandas as pd
import pytest

import ordecomp
from ordecomp import (
    depth_ladder,
    result_summary,
    performance_interaction_importance,
    BracketResult,
    LadderResult,
    PerfImportance,
)

# --- the exact symbols the other package imports from ordecomp ---------------
CONSUMED_SYMBOLS = [
    "depth_ladder",
    "result_summary",
    "performance_interaction_importance",
]

# --- the returned keys/columns the other package reads ------------------------
RESULT_SUMMARY_KEYS = {
    "N_1", "N_constrained", "N_best", "beyond_pairwise", "beyond_pairwise_resolved"
}
PAIRWISE_COLS = {"feature_i", "feature_j", "delta_R2", "delta_R2_std"}
THREEWAY_COLS = {"feature_i", "feature_j", "feature_k", "delta_R2", "delta_R2_std"}


def _synth(n=400, seed=0):
    """Small pairwise + third-order dataset: exercises both pairwise and triple
    branches of the ranking without being slow."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"x{i}" for i in range(5)])
    y = (X.x0 + X.x1 + X.x2
         + 2.0 * X.x0 * X.x1           # pairwise signal
         + 1.5 * X.x2 * X.x3 * X.x4    # third-order signal
         + 0.1 * rng.normal(size=n))
    return X, y.to_numpy()


def test_consumed_symbols_are_public():
    for name in CONSUMED_SYMBOLS:
        assert name in ordecomp.__all__, f"{name} missing from ordecomp.__all__"
        assert hasattr(ordecomp, name), f"ordecomp.{name} not importable"


def test_depth_ladder_accepts_constrained_additive():
    signature = inspect.signature(depth_ladder)
    assert "constrained_additive" in signature.parameters, (
        "depth_ladder lost its `constrained_additive` kwarg -- downstream relies on it")


def test_perf_importance_accepts_feature_names():
    signature = inspect.signature(performance_interaction_importance)
    for keyword in ("feature_names", "n_splits", "n_repeats", "random_state", "n_jobs"):
        assert (
            keyword in signature.parameters
        ), f"performance_interaction_importance lost `{keyword}`"


def test_result_summary_schema():
    X, y = _synth()
    result = depth_ladder(
        X, y, max_ladder_depth=3, n_splits=3, n_repeats=2, random_state=0,
        constrained_additive=True)
    assert isinstance(result, LadderResult)
    assert isinstance(result.bracket, BracketResult)
    summ = result_summary(result)
    assert isinstance(summ, dict)
    missing = RESULT_SUMMARY_KEYS - set(summ)
    assert not missing, f"result_summary missing keys: {missing}"
    # beyond_pairwise_resolved is a bool the other package branches on
    assert isinstance(bool(summ["beyond_pairwise_resolved"]), bool)
    # N_1 is reported as a percentage (0..100-ish), not a 0..1 fraction
    if summ["N_1"] == summ["N_1"]:  # not NaN
        assert summ["N_1"] > 1.5, ("result_summary['N_1'] looks like a fraction, not a "
                                   "percentage -- downstream prints it as `%`")


def test_superseded_names_are_absent():
    """The result class and summary function have one name each, and the summary row
    carries no duplicate keys."""
    for name in ("InteractionSpectrum", "spectrum_summary"):
        assert name not in ordecomp.__all__ and not hasattr(ordecomp, name)
    X, y = _synth()
    summ = result_summary(ordecomp.nonadditivity_bracket(X, y, n_splits=3, n_repeats=1))
    assert not {"N", "N_lo_conf", "N_up_conf", "A_lo_lcb", "nonadditive_gain_se"} & set(summ)


def test_a_bracket_row_carries_no_ladder_columns():
    """The rung differences and the constrained-model readings are in a ladder's row
    only. The two rows agree on every column they share."""
    X, y = _synth()
    fit_kwargs = dict(n_splits=3, n_repeats=1, random_state=0)
    bracket_row = result_summary(ordecomp.nonadditivity_bracket(X, y, **fit_kwargs))
    ladder_row = result_summary(
        depth_ladder(X, y, max_ladder_depth=1, bracket=True, **fit_kwargs)
    )
    ladder_only = set(ladder_row) - set(bracket_row)
    assert ladder_only == {
        "N_constrained", "N_best", "r2_additive_best", "additive_best_depth",
        "beyond_pairwise", "beyond_pairwise_resolved", "beyond_gain",
        "D1", "D1_std", "share_D1", "D_higher", "D_higher_std", "share_D_higher",
    }
    assert not set(bracket_row) - set(ladder_row)
    for key, value in bracket_row.items():
        assert value == ladder_row[key] or (value != value and ladder_row[key] != ladder_row[key]), key


# --- the names of docs/method.md ---------------------------------------------
BRACKET_SUMMARY_KEYS = {"N_1", "R2_1", "resolved", "N_lo", "N_lo_mean", "N_up",
                        "N_up_mean", "A_lo", "A_lo_mean", "bracket_level", "noise_ceiling"}


def test_bracket_front_door_and_summary_names():
    assert "nonadditivity_bracket" in ordecomp.__all__
    X, y = _synth()
    result = ordecomp.nonadditivity_bracket(X, y, n_splits=3, n_repeats=2)
    summ = result_summary(result)
    missing = BRACKET_SUMMARY_KEYS - set(summ)
    assert not missing, f"result_summary missing bracket keys: {missing}"
    # the upper bound carries the margin; its fold-mean version never exceeds it
    assert summ["N_up_mean"] <= summ["N_up"] + 1e-12


@pytest.mark.slow
def test_perf_importance_schema():
    X, y = _synth()
    perf = performance_interaction_importance(
        X, y, feature_names=list(X.columns),
        n_splits=3, n_repeats=1, random_state=0)
    assert isinstance(perf, PerfImportance)
    assert PAIRWISE_COLS.issubset(
        set(perf.pairwise.columns)
    ), f"pairwise cols {set(perf.pairwise.columns)} missing {PAIRWISE_COLS - set(perf.pairwise.columns)}"
    assert THREEWAY_COLS.issubset(
        set(perf.threeway.columns)
    ), f"threeway cols {set(perf.threeway.columns)} missing {THREEWAY_COLS - set(perf.threeway.columns)}"


# --------------------------------------------------------------------------- #
# The bracket's projection arms: what is public, and what must stay private.
# --------------------------------------------------------------------------- #
PUBLIC_BRACKET_NAMES = (
    "additive_projection",
    "fold_projection_scores",
    "FoldProjectionScores",
    "order_projection",
    "fold_order_projection_scores",
    "FoldOrderProjectionScores",
    "bracket_slack",
    "LEAK_WARNING_THRESHOLD",
    "BRACKET_CONFIDENCE",
    "cv_mean_lcb",
)

PRIVATE_BRACKET_NAMES = (
    "_PairwiseSplines",
    "_CrossFitTrees",
    "_pairwise_spline_knots",
)


def test_bracket_projection_arms_are_public():
    """Exported in ``__all__``, so their names will not change without a version bump.

    `depth_ladder(bracket=True)` covers k = 1, but the order-k bracket has no
    wrapper, so anyone computing an order-2 bound calls order_projection /
    fold_order_projection_scores directly. Renaming one is a breaking change: bump the
    minor version and update docs/stability.md.
    """
    import ordecomp

    missing = [n for n in PUBLIC_BRACKET_NAMES if n not in ordecomp.__all__]
    assert not missing, f"{missing} missing from ordecomp.__all__"
    for n in PUBLIC_BRACKET_NAMES:
        assert hasattr(ordecomp, n), f"ordecomp.{n} is exported in __all__ but not importable"


def test_bracket_projection_signatures():
    """Check the parameter names, since callers pass them by keyword."""
    import ordecomp

    expected = {
        "additive_projection": ["predict", "X", "seed", "schedule"],
        "order_projection": ["predict", "X", "seed", "schedule", "order", "tree_depth"],
        "fold_projection_scores": ["model", "X", "y", "test_rows", "seed", "schedule"],
        "fold_order_projection_scores": ["model", "X", "y", "test_rows", "seed", "schedule", "order"],
        "bracket_slack": ["leak_share", "r2_projection", "noise_ceiling"],
        "cv_mean_lcb": ["folds", "test_train_ratio", "level"],
    }
    for name, params in expected.items():
        parameters = list(inspect.signature(getattr(ordecomp, name)).parameters)
        assert (
            parameters == params
        ), f"ordecomp.{name}{tuple(parameters)} changed; expected {tuple(params)}"
    assert ordecomp.order_projection.__defaults__[0] == 2, "order_projection default order is not 2"
    assert ordecomp.LEAK_WARNING_THRESHOLD == 0.01, (
        "LEAK_WARNING_THRESHOLD is a documented numeric convention; changing it is a minor bump")
    assert ordecomp.BRACKET_CONFIDENCE == 0.95, (
        "BRACKET_CONFIDENCE is a documented numeric convention; changing it is a minor bump")


def test_order_projection_refuses_order_below_two():
    """A documented behavior: order 1 belongs to additive_projection."""
    import numpy as np
    import pandas as pd
    import pytest as _pytest
    import ordecomp

    X = pd.DataFrame(np.zeros((4, 3)), columns=list("abc"))
    with _pytest.raises(ValueError):
        ordecomp.order_projection(
            lambda Z: np.zeros(len(Z)), X, 0, ordecomp.estimator_config(), order=1
        )


def test_bracket_internals_stay_private():
    """Private does not mean absent: the helpers must not leak into the top level."""
    import ordecomp

    leaked = [n for n in PRIVATE_BRACKET_NAMES if n in ordecomp.__all__]
    assert not leaked, (
        f"{leaked} leaked into ordecomp.__all__. These are implementation details of the "
        "projection; exporting them would promise that the spline and tree code stays as it is.")
