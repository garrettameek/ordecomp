"""The parts of ordecomp that take molecules as input. All of them need RDKit.

Install it with ``pip install 'ordecomp[chem]'``. The rest of the package runs without it.

The modules:
    - ``molecules``: turn SMILES strings into a feature matrix (descriptors, fingerprints)
    - ``mmp``: nonadditivity read from matched molecular pairs, with no model
    - ``crosswalk``: compare readings across feature sets, and against ``mmp``

Importing this subpackage does not import RDKit. A function raises a clear error if RDKit
is missing when it is called.
"""
from .molecules import (
    COMMON_DESCRIPTOR_NAMES,
    compute_common_descriptors,
    compute_full_descriptors,
    compute_morgan,
    featurize,
)
from .mmp import mmp_nonadditivity, MMPNonadditivityResult
from .crosswalk import basis_ladder_sweep, structure_vs_descriptor_order

__all__ = [
    "COMMON_DESCRIPTOR_NAMES",
    "compute_common_descriptors",
    "compute_full_descriptors",
    "compute_morgan",
    "featurize",
    "mmp_nonadditivity",
    "MMPNonadditivityResult",
    "basis_ladder_sweep",
    "structure_vs_descriptor_order",
]
