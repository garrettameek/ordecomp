"""Checks the private helpers that the paper repositories call.

The scripts behind the papers call a few of ordecomp's private helpers directly, to fit
one model on one fold exactly as the estimator does. A private name can change without a
version bump, so a change here would break those scripts with no error in this
repository. That has happened: renaming the keyword ``cfg`` to ``schedule`` broke the
ceiling-lift script of the tabular-regression paper.

This file pins, for each helper:
    - the module it lives in
    - its parameter names, in order, because the scripts pass some of them by keyword

A helper may still change. Update the scripts that call it in the same change, and then
the table below.
"""
import importlib
import inspect

import pytest

PAPER_REPO_HELPERS = {
    ("ordecomp.boosting", "_make_gbm"): ["max_depth", "random_state", "interaction_cst",
                                         "schedule", "loss"],
    ("ordecomp.boosting", "_iterations"): ["model"],
    ("ordecomp.folds", "_fit_on_fold"): ["X", "y", "train_rows", "test_rows", "key",
                                         "full_depth", "seed", "schedule", "bracket", "loss"],
    ("ordecomp.folds", "_fit_keys"): ["all_depths", "constrained_additive",
                                      "constrained_depths"],
    ("ordecomp.folds", "_validation_best"): ["model"],
    ("ordecomp.perf_importance", "_make_constrained_gbm"): ["interaction_cst", "max_depth",
                                                            "random_state", "schedule"],
    ("ordecomp.projection", "_gam"): ["n_train", "seed", "n_knots"],
}


@pytest.mark.parametrize(("module_name", "helper_name"), sorted(PAPER_REPO_HELPERS))
def test_a_helper_the_paper_repos_call_keeps_its_module_and_parameters(module_name, helper_name):
    module = importlib.import_module(module_name)
    assert hasattr(module, helper_name), (
        f"{module_name}.{helper_name} is gone, and the paper repositories call it")
    parameters = list(inspect.signature(getattr(module, helper_name)).parameters)
    expected = PAPER_REPO_HELPERS[(module_name, helper_name)]
    assert parameters == expected, (
        f"{module_name}.{helper_name}{tuple(parameters)} changed; the paper repositories "
        f"call it as {tuple(expected)}")
