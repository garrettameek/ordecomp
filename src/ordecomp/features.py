"""The feature matrix an analysis runs on.

:class:`FeaturizationResult` holds a cleaned feature matrix and a record of what was dropped
to make it. Two functions build one:
    - :func:`features_from_matrix`, defined here, from features that are already computed.
      It needs no chemistry package.
    - :func:`ordecomp.featurize`, from SMILES strings. It needs RDKit and lives in
      :mod:`ordecomp.chem.molecules`.

The molecule functions used to live in this module. They can still be imported from here
(``from ordecomp.features import featurize``), and are looked up in
:mod:`ordecomp.chem.molecules` when asked for.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

# Names that moved to ordecomp.chem.molecules and are still served from here.
_MOVED_TO_MOLECULES = (
    "featurize", "compute_common_descriptors", "compute_full_descriptors", "compute_morgan",
    "COMMON_DESCRIPTOR_NAMES", "COMMON_DESCRIPTORS", "_require_rdkit",
)


def __getattr__(name):
    # Python calls this for a module attribute it cannot find (PEP 562). The lookup is done
    # on request because ordecomp.chem.molecules imports this module.
    if name in _MOVED_TO_MOLECULES:
        from .chem import molecules
        return getattr(molecules, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass
class FeaturizationResult:
    """A cleaned feature matrix, with a record of what was dropped to make it.

    The fields:
        - ``X``: the feature matrix, one row per kept sample
        - ``y``: the responses for those rows
        - ``smiles``: SMILES of the kept molecules, or an empty list
        - ``feature_names``: every column of ``X``
        - ``descriptor_names``, ``fingerprint_names``: the columns of each kind
        - ``n_input``, ``n_valid``: the rows given and the rows kept
        - ``dropped``: positions of the rows that were dropped
    """
    X: pd.DataFrame
    y: np.ndarray
    smiles: List[str]
    feature_names: List[str]
    descriptor_names: List[str]
    fingerprint_names: List[str]
    n_input: int
    n_valid: int
    dropped: List[int] = field(default_factory=list)


def features_from_matrix(
    X,
    y: Sequence[float],
    smiles: Optional[Sequence[str]] = None,
    drop_zero_variance: bool = True,
) -> FeaturizationResult:
    """Build a :class:`FeaturizationResult` from features that are already computed.

    Use it for features computed elsewhere or saved to a file. Nothing is read from SMILES, so
    RDKit is not needed and the result does not depend on the RDKit version.

    The matrix gets the same cleaning as in :func:`featurize`:
        - values are converted to numbers
        - a column that is all NaN is dropped
        - the remaining NaNs are replaced by the column median
        - with ``drop_zero_variance``, a column with a single value is dropped

    A saved matrix therefore gives the same columns as the SMILES path. Rows with a NaN
    response are dropped.

    A column with no numeric value, such as text labels, is dropped with a warning that names
    it. Encode such columns as numbers first, for example one-hot. The encoding changes the
    feature set, and the bracket depends on the feature set.

    Parameters
    ----------
    X
        DataFrame or 2-D array of feature values, one row per sample.
    y
        Responses, one per row of ``X``.
    smiles
        Optional SMILES strings, kept for reference only.
    """
    raw = pd.DataFrame(X).reset_index(drop=True)
    X = raw.apply(pd.to_numeric, errors="coerce")
    y = np.asarray(y, dtype=float)
    keep = ~np.isnan(y)
    dropped = [i for i, k in enumerate(keep) if not k]
    X = X.loc[keep].reset_index(drop=True)
    y = y[keep]

    X = X.replace([np.inf, -np.inf], np.nan)
    all_nan = X.columns[X.isna().all()].tolist()
    if all_nan:
        text = [column for column in all_nan if raw[column].notna().any()]
        if text:
            shown = ", ".join(str(column) for column in text[:5]) + (
                ", ..." if len(text) > 5 else ""
            )
            warnings.warn(f"dropped {len(text)} feature column(s) with no numeric value "
                          f"({shown}); encode categorical columns (for example one-hot) "
                          "before the run", RuntimeWarning, stacklevel=2)
        X = X.drop(columns=all_nan)
    X = X.fillna(X.median(numeric_only=True))
    if drop_zero_variance:
        nunique = X.nunique()
        const_cols = nunique[nunique <= 1].index.tolist()
        if const_cols:
            X = X.drop(columns=const_cols)

    names = list(X.columns)
    kept_smiles = (
        [smiles_string for smiles_string, k in zip(list(smiles), keep) if k]
        if smiles is not None
        else []
    )
    return FeaturizationResult(
        X=X,
        y=y,
        smiles=kept_smiles,
        feature_names=names,
        descriptor_names=names,   # treat every column as a named descriptor
        fingerprint_names=[],
        n_input=len(keep),
        n_valid=len(X),
        dropped=dropped,
    )
