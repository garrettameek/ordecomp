"""Tests for the FAST pairwise screen (Lou et al. 2013)."""
import numpy as np
import pandas as pd
import pytest

from ordecomp import fast_interaction_ranking, FASTRanking, planted_interaction
from ordecomp.fast import _best_cuts


def _brute_force_min_rss(counts, sums, sums_of_squares):
    """The smallest residual sum of squares over every pair of cuts, computed cell by cell from
    the per-bin counts, sums and sums of squares."""
    n_bins_i, n_bins_j = counts.shape
    best = np.inf
    for cut_i in range(1, n_bins_i):
        for cut_j in range(1, n_bins_j):
            rss = 0.0
            for rows, cols in ((slice(0, cut_i), slice(0, cut_j)), (slice(cut_i, n_bins_i), slice(0, cut_j)),
                               (slice(0, cut_i), slice(cut_j, n_bins_j)), (slice(cut_i, n_bins_i), slice(cut_j, n_bins_j))):
                cell_count = counts[rows, cols].sum()
                cell_sum = sums[rows, cols].sum()
                cell_sumsq = sums_of_squares[rows, cols].sum()
                if cell_count > 0:
                    rss += cell_sumsq - cell_sum * cell_sum / cell_count
            best = min(best, rss)
    return best


def test_prefix_sum_rss_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(5):
        counts = rng.integers(0, 4, size=(6, 5)).astype(float)
        residual = rng.normal(size=counts.shape)
        sums = counts * residual
        sums_of_squares = counts * (residual ** 2 + rng.uniform(0, 0.5, size=counts.shape))
        fast, cut_i, cut_j = _best_cuts(counts, sums, sums_of_squares)
        assert abs(fast - _brute_force_min_rss(counts, sums, sums_of_squares)) < 1e-9
        assert 1 <= cut_i < counts.shape[0] and 1 <= cut_j < counts.shape[1]


def test_planted_pair_ranks_first():
    X, y, truth = planted_interaction(n_samples=2000, n_features=8, order=2, seed=3)
    ranking = fast_interaction_ranking(X, y, random_state=3)
    assert isinstance(ranking, FASTRanking)
    top_row = ranking.pairwise.iloc[0]
    planted = set(truth["interacting"])
    assert {top_row.feature_i, top_row.feature_j} == set(planted)
    assert top_row.rss_reduction_frac > 3 * ranking.pairwise.rss_reduction_frac.iloc[1]
    assert len(ranking.pairwise) == 28
    assert 0 < ranking.additive_model_r2_insample < 1


def test_additive_truth_gives_small_reductions():
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.normal(size=(2000, 6)), columns=list("abcdef"))
    y = np.sin(X.a) + X.b ** 2 - X.c + rng.normal(scale=0.3, size=2000)
    ranking = fast_interaction_ranking(X, y, random_state=5)
    assert ranking.pairwise.rss_reduction_frac.max() < 0.05


def test_product_cuts_land_near_the_axes():
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(3000, 3)), columns=["u", "v", "w"])
    y = X.u * X.v + 0.2 * X.w + rng.normal(scale=0.1, size=3000)
    ranking = fast_interaction_ranking(X, y, random_state=7, n_bins=16)
    top_row = ranking.pairwise.iloc[0]
    assert {top_row.feature_i, top_row.feature_j} == {"u", "v"}
    assert abs(top_row.cut_i) < 0.5 and abs(top_row.cut_j) < 0.5


def test_top_pairs_and_input_checks():
    X, y, _ = planted_interaction(n_samples=300, n_features=4, order=2, seed=1)
    ranking = fast_interaction_ranking(X, y)
    assert len(ranking.top_pairs(2)) == 2
    with pytest.raises(ValueError):
        fast_interaction_ranking(X, y[:-1])
    with pytest.raises(ValueError):
        fast_interaction_ranking(X, y, n_bins=1)
    with pytest.raises(ValueError):
        fast_interaction_ranking(X[[X.columns[0]]], y)


def test_perf_importance_shortlists_by_fast(monkeypatch):
    from ordecomp import performance_interaction_importance
    X, y, truth = planted_interaction(n_samples=400, n_features=6, order=2, seed=9)
    importance = performance_interaction_importance(X, y, n_splits=2, n_repeats=1, n_boot=0,
                                            max_pairs_exhaustive=5, n_pairs_shortlist=4,
                                            max_triples=0, random_state=9)
    assert any("FAST" in n for n in importance.notes)
    assert len(importance.pairwise) == 4
    assert set(truth["interacting"]) in [
        set(p) for p in zip(importance.pairwise.feature_i, importance.pairwise.feature_j)
    ]
    with pytest.raises(ValueError):
        performance_interaction_importance(X, y, n_splits=2, n_boot=0, max_pairs_exhaustive=5,
                                           max_triples=0, pair_screen="nope")


def test_analyze_carries_fast_in_the_summary():
    from ordecomp import analyze
    X, y, truth = planted_interaction(n_samples=400, n_features=5, order=2, seed=2)
    analysis = analyze(smiles=None, y=y, features=X, name="t", n_splits=2, n_repeats=1,
                  run_interactions=True, run_perf=False, run_null=False, run_ebm=False,
                  max_ladder_depth=1, full_depth=3)
    assert analysis.fast is not None
    top_row = analysis.summary()["top_pairwise_FAST"][0]
    assert {top_row["feature_i"], top_row["feature_j"]} == set(truth["interacting"])
    assert "fast_seconds" in analysis.timing["steps"]["interactions"]


def test_a_sparse_binary_feature_can_be_cut():
    """A 0/1 feature set on 2% of the rows has one distinct quantile. It must still get two
    bins, so a product planted on it outranks a pair of unrelated features."""
    rng = np.random.default_rng(0)
    n = 3000
    X = pd.DataFrame(dict(a=(rng.random(n) < 0.02).astype(float),
                          b=rng.normal(size=n), c=rng.normal(size=n)))
    y = 3.0 * X.a * X.b + 0.1 * rng.normal(size=n)

    class _Zero:
        """An additive model that predicts zero, so the screen works on the response itself."""

        def predict(self, Z):
            return np.zeros(len(Z))

    ranking = fast_interaction_ranking(X, y, additive_model=_Zero())
    assert set(ranking.top_pairs(1)[0]) == {"a", "b"}
    top = ranking.pairwise.iloc[0]
    assert top.rss_reduction_frac > 0.5
    cut_a = top.cut_i if top.feature_i == "a" else top.cut_j
    assert cut_a == 0.0                      # rows with a <= 0 fall below the cut
