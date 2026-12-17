"""Turn molecules into a feature matrix.

A SMILES string is a line of text that describes a molecule's structure. A QSAR model
predicts a measured property of a molecule from features computed from that structure.

Two kinds of features are available:
    - Descriptors: numeric properties of the molecule computed by RDKit, such as molecular
      weight (``MolWt``), lipophilicity (``MolLogP``) and polar surface area (``TPSA``).
      Each has a meaning, so an interaction between two of them can be named.
    - A Morgan fingerprint: a vector of 0/1 bits, each marking whether some small piece of
      structure is present. It is long and mostly zeros. The bracket accepts it like any
      feature matrix, but a bit has no meaning to name an interaction by.

The default descriptor set is a hand-picked list, ``COMMON_DESCRIPTOR_NAMES``. It is short
for two reasons:
    - At a fixed number of rows, features that add no new information make every model
      harder to fit. Held-out R2 falls, ``N_1`` and the lower bound tend to read low, and
      the bracket widens.
    - The bracket depends on the feature set it is measured in, so features with meanings
      make the result easier to interpret.

The ``full`` set holds every RDKit 2D descriptor. Compare readings between feature sets of
different size only with the controls in :mod:`ordecomp.bases`.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd

from ..features import FeaturizationResult

# RDKit is imported inside the functions that read SMILES, so this module imports without
# it. The rest of the package, including features_from_matrix, runs without it.

# ---------------------------------------------------------------------------
# The default descriptors: widely used ones with a clear meaning. The names are listed
# here, which needs no RDKit. The RDKit functions that compute them are looked up by
# _common_descriptor_callables() when COMMON_DESCRIPTORS is asked for.
# ---------------------------------------------------------------------------
COMMON_DESCRIPTOR_NAMES = [
    "MolWt", "MolLogP", "MolMR", "TPSA", "LabuteASA", "NumHDonors",
    "NumHAcceptors", "NumRotatableBonds", "NumAromaticRings", "NumAliphaticRings",
    "RingCount", "FractionCSP3", "NumHeteroatoms", "HeavyAtomCount",
    "NumAromaticHeterocycles", "NumSaturatedRings", "BertzCT", "BalabanJ",
    "QED", "NumStereoCenters",
]


def _require_rdkit():
    """Raise a clear error when a step that needs RDKit is reached and RDKit is missing or
    broken. Reading molecules from SMILES needs it. The path for features that are already
    computed (:func:`features_from_matrix`, ``ordecomp --features``) never calls this.
    """
    try:
        import rdkit  # noqa: F401
    except Exception as e:  # missing, or a broken install
        raise ImportError(
            "ordecomp needs RDKit for this step (SMILES featurization). Install "
            "it with `pip install 'ordecomp[chem]'` or `conda install -c "
            "conda-forge rdkit`. If your data is already featurized, skip RDKit "
            "entirely with the precomputed-feature path: analyze(features=...) "
            "or `ordecomp <csv> --features`."
        ) from e


def _silence_rdkit():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def _common_descriptor_callables():
    """Return ``{name: function}`` for the default descriptors, in order. Each function takes
    an RDKit molecule. Imports RDKit.
    """
    _require_rdkit()
    from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors, QED
    return {
        "MolWt": Descriptors.MolWt,
        "MolLogP": Crippen.MolLogP,
        "MolMR": Crippen.MolMR,               # molar refractivity
        "TPSA": rdMolDescriptors.CalcTPSA,
        "LabuteASA": rdMolDescriptors.CalcLabuteASA,
        "NumHDonors": Lipinski.NumHDonors,
        "NumHAcceptors": Lipinski.NumHAcceptors,
        "NumRotatableBonds": Descriptors.NumRotatableBonds,
        "NumAromaticRings": rdMolDescriptors.CalcNumAromaticRings,
        "NumAliphaticRings": rdMolDescriptors.CalcNumAliphaticRings,
        "RingCount": rdMolDescriptors.CalcNumRings,
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3,
        "NumHeteroatoms": rdMolDescriptors.CalcNumHeteroatoms,
        "HeavyAtomCount": lambda mol: mol.GetNumHeavyAtoms(),
        "NumAromaticHeterocycles": rdMolDescriptors.CalcNumAromaticHeterocycles,
        "NumSaturatedRings": rdMolDescriptors.CalcNumSaturatedRings,
        "BertzCT": Descriptors.BertzCT,       # topological complexity
        "BalabanJ": Descriptors.BalabanJ,
        "QED": QED.qed,
        "NumStereoCenters": lambda mol: rdMolDescriptors.CalcNumAtomStereoCenters(mol),
    }


def __getattr__(name):
    # Python calls this for a module attribute it cannot find (PEP 562). It builds
    # COMMON_DESCRIPTORS, {name: RDKit function}, on request, so importing this module
    # does not import RDKit.
    if name == "COMMON_DESCRIPTORS":
        return _common_descriptor_callables()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _mol_from_smiles(smiles: str):
    from rdkit import Chem
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def compute_common_descriptors(mols) -> pd.DataFrame:
    """Compute the default descriptors for a list of RDKit molecules. A descriptor that fails
    on a molecule is NaN there.
    """
    _silence_rdkit()
    callables = _common_descriptor_callables()
    data = {name: [] for name in callables}
    for mol in mols:
        for name, descriptor_function in callables.items():
            try:
                data[name].append(float(descriptor_function(mol)))
            except Exception:
                data[name].append(np.nan)
    return pd.DataFrame(data)


def compute_full_descriptors(mols) -> pd.DataFrame:
    """Compute every RDKit 2D descriptor for a list of RDKit molecules. A molecule on which the
    calculation fails gets a row of NaN.
    """
    _require_rdkit()
    from rdkit.Chem import Descriptors
    from rdkit.ML.Descriptors import MoleculeDescriptors
    names = [n for n, _ in Descriptors._descList]

    calc = MoleculeDescriptors.MolecularDescriptorCalculator(names)
    rows = []
    for mol in mols:
        try:
            rows.append(list(calc.CalcDescriptors(mol)))
        except Exception:
            rows.append([np.nan] * len(names))
    return pd.DataFrame(rows, columns=names)


def compute_morgan(mols, radius: int = 2, n_bits: int = 1024) -> pd.DataFrame:
    """Compute Morgan fingerprints for a list of RDKit molecules: ``n_bits`` columns of 0 or 1,
    named ``FP_0, FP_1, ...``.
    """
    _require_rdkit()
    from rdkit.Chem import AllChem
    bits = np.zeros((len(mols), n_bits), dtype=np.int8)
    for i, mol in enumerate(mols):
        fingerprint = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        onbits = list(fingerprint.GetOnBits())
        bits[i, onbits] = 1
    cols = [f"FP_{i}" for i in range(n_bits)]
    return pd.DataFrame(bits, columns=cols)


def featurize(
    smiles: Sequence[str],
    y: Sequence[float],
    descriptor_set: str = "common",
    include_fingerprint: bool = False,
    fingerprint_radius: int = 2,
    fingerprint_bits: int = 1024,
    drop_zero_variance: bool = True,
) -> FeaturizationResult:
    """Build a feature matrix from SMILES strings and their responses.

    A row is dropped when its SMILES cannot be read or its response is NaN. The positions of
    dropped rows are listed in ``dropped``.

    The matrix is then cleaned:
        - infinite values become NaN
        - a column that is all NaN is dropped
        - the remaining NaNs are replaced by the column median
        - with ``drop_zero_variance``, a column with a single value is dropped

    Parameters
    ----------
    descriptor_set
        ``"common"`` (the default list), ``"full"`` (every RDKit 2D descriptor)
        or ``"none"``.
    include_fingerprint
        Add the Morgan fingerprint bits as columns ``FP_0, FP_1, ...``.
    fingerprint_radius, fingerprint_bits
        The fingerprint's radius in bonds and its length.
    """
    _require_rdkit()
    from rdkit import Chem
    smiles = list(smiles)
    y = np.asarray(y, dtype=float)
    mols, keep_idx = [], []
    for i, smiles_string in enumerate(smiles):
        mol = _mol_from_smiles(smiles_string)
        if mol is not None and not np.isnan(y[i]):
            mols.append(mol)
            keep_idx.append(i)
    dropped = [i for i in range(len(smiles)) if i not in set(keep_idx)]

    blocks = []
    descriptor_names: List[str] = []
    fingerprint_names: List[str] = []

    if descriptor_set == "common":
        descriptors = compute_common_descriptors(mols)
        descriptor_names = list(descriptors.columns)
        blocks.append(descriptors)
    elif descriptor_set == "full":
        descriptors = compute_full_descriptors(mols)
        descriptor_names = list(descriptors.columns)
        blocks.append(descriptors)
    elif descriptor_set == "none":
        pass
    else:
        raise ValueError(f"unknown descriptor_set {descriptor_set!r}")

    if include_fingerprint:
        fingerprints = compute_morgan(mols, radius=fingerprint_radius, n_bits=fingerprint_bits)
        fingerprint_names = list(fingerprints.columns)
        blocks.append(fingerprints)

    if not blocks:
        raise ValueError("no feature blocks selected")

    X = pd.concat(blocks, axis=1).reset_index(drop=True)

    # Clean up: drop columns that are all NaN, fill the remaining NaNs with the column
    # median, then drop single-valued columns if asked.
    X = X.replace([np.inf, -np.inf], np.nan)
    all_nan = X.columns[X.isna().all()].tolist()
    if all_nan:
        X = X.drop(columns=all_nan)
    X = X.fillna(X.median(numeric_only=True))

    if drop_zero_variance:
        nunique = X.nunique()
        const_cols = nunique[nunique <= 1].index.tolist()
        if const_cols:
            X = X.drop(columns=const_cols)

    descriptor_names = [column for column in descriptor_names if column in X.columns]
    fingerprint_names = [column for column in fingerprint_names if column in X.columns]

    return FeaturizationResult(
        X=X,
        y=y[keep_idx],
        smiles=[Chem.MolToSmiles(mol) for mol in mols],
        feature_names=list(X.columns),
        descriptor_names=descriptor_names,
        fingerprint_names=fingerprint_names,
        n_input=len(smiles),
        n_valid=len(mols),
        dropped=dropped,
    )
