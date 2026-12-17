"""ordecomp must work with no RDKit installed.

RDKit is an optional (``chem``) extra, so the numeric-feature-matrix path has
to import, run and fail with a clear error without any chemistry
dependency. These tests check that those conditions are met:

* ``import ordecomp`` exposes every matrix function with no RDKit present;
* ``analyze(features=...)`` runs end to end through the Python API (the CLI
  path is covered in ``test_cli.py``, which also runs ``--features``);
* the SMILES entry points raise a clear, actionable error when RDKit is absent.

The control-dataset assertions run with the interaction ranking and the
de-correlated re-estimate disabled, which add time and no coverage of what is
checked here.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ordecomp
from ordecomp import analyze

RDKIT_INSTALLED = importlib.util.find_spec("rdkit") is not None
# synth_additive_linear: a synthetic, purely additive control (no interactions)
GENERAL_DATA = Path(__file__).resolve().parent / "data"


def _load_control(name):
    """Load a control dataset's features and response, or skip the test when its files are
    absent."""
    X_path = GENERAL_DATA / f"{name}_X.csv"
    y_path = GENERAL_DATA / f"{name}_y.npy"
    if not (X_path.exists() and y_path.exists()):
        pytest.skip(f"control dataset {name} not present in {GENERAL_DATA}")
    return pd.read_csv(X_path), np.load(y_path)


def test_public_matrix_api_imports_without_rdkit():
    # Every numeric-matrix function must be importable with no chemistry dep.
    for symbol in ("analyze", "depth_ladder", "analyze_collinearity",
                "performance_interaction_importance", "result_summary",
                "select_interaction_pairs", "select_interaction_triples"):
        assert symbol in ordecomp.__all__ and hasattr(ordecomp, symbol)


def test_analyze_matrix_path_runs_without_rdkit():
    # synth_additive_linear is a purely additive, no-interaction function, run at the
    # defaults of analyze(): the two arms and the projection, no ladder, no null.
    X, y = _load_control("synth_additive_linear")
    analysis = analyze(
        features=X, y=y, name="synth_additive_linear",
        full_depth=6, n_splits=3, n_repeats=1,
        run_interactions=False, run_declustered=False, verbose=False)
    summary = analysis.summary()
    assert summary["n_features"] == X.shape[1]
    assert summary["R2_full"] > 0.8
    # the depth-1 arm reaches nearly all of the full model's held-out R2
    assert summary["D_share_of_explained"]["D1"] > 0.85 and summary["N_1_pct"] < 15
    # additive truth gives a lower bound near zero
    assert summary["resolved"] is True and summary["bracket"]["N_lo_pct"] < 5
    assert set(summary["D"]) == {"D1", "D_higher"} and "null_p_values" not in summary


@pytest.mark.skipif(RDKIT_INSTALLED,
                    reason="the missing-RDKit error path is only exercised without RDKit")
def test_featurize_without_rdkit_raises_clear_error():
    with pytest.raises(ImportError, match=r"ordecomp\[chem\]"):
        ordecomp.featurize(["CCO", "c1ccccc1"], [1.0, 2.0])


@pytest.mark.skipif(RDKIT_INSTALLED,
                    reason="the missing-RDKit error path is only exercised without RDKit")
def test_mmp_nonadditivity_without_rdkit_raises_clear_error():
    with pytest.raises(ImportError, match=r"ordecomp\[chem\]"):
        ordecomp.mmp_nonadditivity(["CCO", "CCN"], [1.0, 2.0], orders=(2,))


def test_the_molecule_functions_are_still_importable_from_features():
    """They moved to ordecomp.chem.molecules. The old path serves the same objects, and
    importing them needs no RDKit."""
    import ordecomp.features
    from ordecomp.chem import molecules
    from ordecomp.features import featurize, compute_morgan, COMMON_DESCRIPTOR_NAMES
    assert featurize is molecules.featurize is ordecomp.featurize
    assert compute_morgan is molecules.compute_morgan
    assert COMMON_DESCRIPTOR_NAMES is molecules.COMMON_DESCRIPTOR_NAMES
    with pytest.raises(AttributeError):
        ordecomp.features.no_such_name
