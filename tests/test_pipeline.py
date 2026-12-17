"""Unit tests for the pieces the pipeline is built from.

Fast, deterministic checks that the collinearity diagnostics and the interaction
rankings behave, and that featurization behaves on a tiny molecule set.

The bracket has its own file (``test_bracket.py``), and so has the optional ladder
(``test_ladder.py``). The end-to-end ``analyze()`` path is exercised through the CLI
(``test_cli.py``) and in ``test_rdkit_free.py``.
"""
import numpy as np
import pandas as pd
import pytest

from ordecomp.collinearity import analyze_collinearity
from ordecomp.chem.molecules import featurize


def test_collinearity_detects_duplicate():
    rng = np.random.default_rng(1)
    base_column = rng.normal(size=500)
    X = pd.DataFrame({"a": base_column, "a_copy": base_column + 1e-6 * rng.normal(size=500),
                      "b": rng.normal(size=500)})
    report = analyze_collinearity(X, threshold=0.9)
    assert report.max_offdiag_abs_corr > 0.99
    assert report.n_clusters < report.n_features   # a and a_copy merged


def test_h_statistic_ranks_the_planted_pair_and_omega_is_its_share_of_variance():
    """Friedman's H2 on a fitted model puts the planted pair first. Omega divides the
    same pure-interaction variance by Var(y), so it needs the response, and passing the
    response changes neither H2 nor V."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from ordecomp import h_statistic_ranking
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = (X.a + X.b + 1.5 * X.a * X.b + rng.normal(scale=0.3, size=n)).to_numpy()
    model = HistGradientBoostingRegressor(max_depth=3, max_iter=150, random_state=0).fit(X, y)
    with_y = h_statistic_ranking(model, X, y=y, anchor_size=120, random_state=0)
    without = h_statistic_ranking(model, X, anchor_size=120, random_state=0)

    top_row = with_y.pairwise.iloc[0]
    assert {top_row.feature_i, top_row.feature_j} == {"a", "b"}
    np.testing.assert_allclose(with_y.pairwise.Omega, with_y.pairwise.V / np.var(y), rtol=1e-12)
    assert 0.05 < top_row.Omega < 1.0                     # the product is a visible share of Var(y)
    assert without.pairwise.Omega.isna().all()        # no response, no Omega
    spread = ["Omega", "Omega_sd"]
    pd.testing.assert_frame_equal(with_y.pairwise.drop(columns=spread),
                                  without.pairwise.drop(columns=spread))
    pd.testing.assert_frame_equal(with_y.threeway.drop(columns=spread),
                                  without.threeway.drop(columns=spread))


@pytest.mark.slow
def test_performance_importance_ranks_planted_pair():
    from ordecomp.perf_importance import performance_interaction_importance
    rng = np.random.default_rng(0)
    n = 1500
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"x{i}" for i in range(5)])
    y = (X.x0 + X.x1 + 2.0 * X.x0 * X.x1 + rng.normal(scale=0.3, size=n)).values
    importance = performance_interaction_importance(X, y, n_splits=4, n_repeats=1)
    top_row = importance.pairwise.iloc[0]
    assert {top_row.feature_i, top_row.feature_j} == {"x0", "x1"}   # planted pair wins
    assert top_row.delta_R2 > 0.1
    # an inert pair should be near zero
    assert importance.pairwise["delta_R2"].iloc[1:].max() < top_row.delta_R2 / 2


@pytest.mark.slow
def test_performance_importance_isolates_pure_threeway():
    from ordecomp.perf_importance import performance_interaction_importance
    rng = np.random.default_rng(1)
    n = 1600
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"x{i}" for i in range(5)])
    y = (X.x0 + X.x1 + X.x2 + 2.5 * X.x2 * X.x3 * X.x4 + rng.normal(scale=0.3, size=n)).values
    importance = performance_interaction_importance(X, y, exhaustive_triples=True,
                                           n_splits=4, n_repeats=1)
    top_row = importance.threeway.iloc[0]
    assert {top_row.feature_i, top_row.feature_j, top_row.feature_k} == {"x2", "x3", "x4"}


@pytest.mark.slow
def test_select_interaction_pairs_format():
    """The adapter returns [(name_i, name_j), ...] ready for a downstream model."""
    from ordecomp import select_interaction_pairs
    rng = np.random.default_rng(3)
    n = 1400
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f{i}" for i in range(5)])
    y = (X.f0 + X.f1 + 2.0 * X.f0 * X.f1 + rng.normal(scale=0.3, size=n)).values
    pairs = select_interaction_pairs(X, y, n_top=3, min_delta=0.0, n_splits=4)
    assert isinstance(pairs, list) and all(
        isinstance(p, tuple) and len(p) == 2 for p in pairs)
    assert all(isinstance(base_column, str) and isinstance(b, str) for base_column, b in pairs)
    assert set(pairs[0]) == {"f0", "f1"}          # planted pair selected first
    # names are valid feature names (consumable downstream)
    assert all(base_column in X.columns and b in X.columns for base_column, b in pairs)


def _perf_with_triples():
    """A PerfImportance built by hand, sorted as the scan sorts it: no fitting."""
    from ordecomp import PerfImportance
    cols3 = ["feature_i", "feature_j", "feature_k", "delta_R2", "delta_R2_std",
             "delta_spearman", "delta_spearman_std"]
    cols2 = [column for column in cols3 if column != "feature_k"]
    threeway = pd.DataFrame([("a", "b", "c", 0.040, 0.01, 0.02, 0.01),
                             ("a", "b", "d", 0.010, 0.01, 0.01, 0.01),
                             ("b", "c", "d", 0.000, 0.01, 0.00, 0.01),
                             ("a", "c", "d", -0.020, 0.01, -0.01, 0.01)], columns=cols3)
    pairwise = pd.DataFrame([("a", "b", 0.10, 0.01, 0.05, 0.01)], columns=cols2)
    return PerfImportance(additive_r2=0.5, additive_r2_std=0.02, pairwise=pairwise,
                          threeway=threeway, n_features_scanned=4, exhaustive_pairs=True, notes=[])


def test_top_interaction_triples_filters_and_orders_like_the_pair_method():
    importance = _perf_with_triples()
    # default: strictly positive gains only, strongest first
    assert importance.top_interaction_triples() == [("a", "b", "c"), ("a", "b", "d")]
    assert importance.top_interaction_triples(n_top=1) == [("a", "b", "c")]
    # a threshold keeps only the triples clearly above it
    assert importance.top_interaction_triples(min_delta=0.02) == [("a", "b", "c")]
    # positive_only=False admits zero and negative gains at or above min_delta
    assert importance.top_interaction_triples(positive_only=False, min_delta=0.0) == [
        ("a", "b", "c"), ("a", "b", "d"), ("b", "c", "d")]
    assert len(importance.top_interaction_triples(positive_only=False, min_delta=-1.0)) == 4
    # plain tuples of three feature names, the form a downstream model consumes
    assert all(
        isinstance(triple, tuple)
        and len(triple) == 3
        and all(isinstance(feature, str) for feature in triple)
        for triple in importance.top_interaction_triples(positive_only=False, min_delta=-1.0)
    )


def test_top_interaction_triples_is_empty_when_no_triple_was_scanned():
    importance = _perf_with_triples()
    importance.threeway = importance.threeway.iloc[0:0]
    assert importance.top_interaction_triples() == []


@pytest.mark.slow
def test_select_interaction_triples_format():
    """The adapter returns [(name_i, name_j, name_k), ...] with the planted triple first."""
    from ordecomp import select_interaction_triples
    rng = np.random.default_rng(1)
    n = 1500
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"x{i}" for i in range(5)])
    y = (X.x0 + X.x1 + X.x2 + 2.5 * X.x2 * X.x3 * X.x4 + rng.normal(scale=0.3, size=n)).values
    triples = select_interaction_triples(X, y, n_top=3, min_delta=0.0, exhaustive_triples=True,
                                         n_splits=4, n_repeats=1)
    assert isinstance(triples, list) and len(triples) >= 1
    assert all(isinstance(triple, tuple) and len(triple) == 3 for triple in triples)
    assert set(triples[0]) == {"x2", "x3", "x4"}          # planted triple selected first
    assert all(feature in X.columns for triple in triples for feature in triple)


def test_a_feature_table_column_with_no_numeric_value_is_dropped_with_a_warning():
    from ordecomp.features import features_from_matrix
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=8), "color": list("rgbrgbrg"),
                      "b": rng.normal(size=8)})
    with pytest.warns(RuntimeWarning, match="color"):
        features = features_from_matrix(X, rng.normal(size=8))
    assert features.feature_names == ["a", "b"]
    # a numeric table raises nothing
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert features_from_matrix(X[["a", "b"]], rng.normal(size=8)).feature_names == ["a", "b"]


def test_featurize_small_molecules():
    pytest.importorskip("rdkit", reason="SMILES path needs the [chem] extra")
    smiles = ["CCO", "c1ccccc1", "CC(=O)O", "CCN(CC)CC", "invalid_smiles"]
    y = [1.0, 2.0, 1.5, 2.2, 9.9]
    features = featurize(smiles, y, descriptor_set="common")
    assert features.n_valid == 4                    # invalid dropped
    assert len(features.feature_names) > 5
    assert features.X.shape[0] == 4
