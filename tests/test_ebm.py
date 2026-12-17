"""The EBM cross-check, which needs the optional ``interpret`` package (the ``ebm`` extra).

With the package installed, the check must tell an additive response from one with a
planted pair. Without it, the check must step aside and say why.
"""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from ordecomp import ebm_cross_check
from ordecomp.cli import main

INTERPRET_INSTALLED = importlib.util.find_spec("interpret") is not None
needs_no_interpret = pytest.mark.skipif(
    INTERPRET_INSTALLED, reason="the missing-interpret path is only exercised without interpret")


def _planted_pair(n=400, seed=0):
    """Four normal features and a response with two main effects and their product."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = X.a + X.b + 2.0 * X.a * X.b + rng.normal(scale=0.3, size=n)
    return X, y.to_numpy()


def test_ebm_cross_check_finds_a_planted_pair():
    pytest.importorskip("interpret", reason="the EBM cross-check needs the [ebm] extra")
    X, y = _planted_pair()
    check = ebm_cross_check(X, y, n_splits=3, n_repeats=1, random_state=0)
    assert set(check) == {"ebm_additive_R2", "ebm_additive_R2_std", "ebm_ga2m_R2",
                          "ebm_ga2m_R2_std", "ebm_pairwise_gain"}
    assert check["ebm_pairwise_gain"] == pytest.approx(
        check["ebm_ga2m_R2"] - check["ebm_additive_R2"])
    # the product is two thirds of the signal's variance, so the pairwise model gains a lot
    assert check["ebm_pairwise_gain"] > 0.2


@needs_no_interpret
def test_ebm_cross_check_without_interpret_returns_none():
    X, y = _planted_pair(n=60)
    assert ebm_cross_check(X, y, n_splits=3) is None


@needs_no_interpret
def test_the_ebm_flag_without_interpret_says_what_to_install(tmp_path, capsys):
    X, y = _planted_pair(n=200)
    X["y"] = y
    csv_path = tmp_path / "pair.csv"
    X.to_csv(csv_path, index=False)
    exit_code = main([str(csv_path), "--features", "--y-col", "y", "--out", str(tmp_path / "o"),
                      "--ebm", "--no-figures", "--no-interactions", "--no-ceiling",
                      "--full-depth", "3", "--n-splits", "3", "--n-repeats", "1"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert 'ordecomp[ebm]' in captured.out + captured.err
