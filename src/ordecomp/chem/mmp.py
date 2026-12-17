"""Nonadditivity measured directly on molecules, without a model or computed features.

Terms:
    - A *core* is what is left of a molecule after its substituents are cut off at fixed
      sites.
    - An *R-group* is the substituent attached at one site.
    - Compounds are *matched* when they share a core and differ only in their R-groups.

Two measurements, both on the measured activity ``y``:
    - A **cycle** (order 2, Kramer 2019) uses two sites and four compounds: every
      combination of R-groups ``a`` or ``A`` at site 1 with ``b`` or ``B`` at site 2. Its
      nonadditivity is ``NA2 = y(A,B) - y(A,b) - y(a,B) + y(a,b)``: how far the effect of
      changing both sites is from the sum of changing each alone.
    - A **cube** (order 3) uses three sites and eight compounds. Its nonadditivity is
      ``NA3 = y(ABC) - y(aBC) - y(AbC) - y(ABc) + y(Abc) + y(aBc) + y(abC) - y(abc)``.

``NA3`` is zero when the activity is a sum of one-site and two-site effects. A nonzero
``NA3`` larger than the measurement noise is therefore evidence of a three-site effect.

If each measurement carries independent noise of standard deviation ``noise``, the
nonadditivity of ``n`` compounds has standard deviation ``sqrt(n) * noise``. A cycle or
cube is called significant when ``|NA| > z_threshold * sqrt(n) * noise``.

The bracket (``bracket.py``) works on computed features and makes no statement per
interaction order. A correlation between the two (:mod:`ordecomp.chem.crosswalk`) is exploratory.

Requires RDKit (the ``chem`` extra). RDKit is imported inside the functions that need it,
so the rest of the package imports without it.
"""
from __future__ import annotations

import itertools
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, TypedDict

import numpy as np
import pandas as pd

# RDKit is imported inside the functions that need it, so the package imports without it.

_ATTACHMENT_LABEL_PATTERN = re.compile(r"\[\*:(\d+)\]")


def _fragment(mol, n_cuts: int, max_cut_bonds: int = 100):
    """Yield ``(core_smiles, {label: rgroup_smiles})`` for each way of cutting ``mol`` at
    ``n_cuts`` bonds that leaves a one-piece core holding all ``n_cuts`` attachment points.

    rdMMPA labels the attachment points ``[*:k]`` the same way in every molecule, so two
    molecules share a core when their core SMILES strings are equal.
    """
    from rdkit.Chem import rdMMPA
    fragments = rdMMPA.FragmentMol(mol, minCuts=n_cuts, maxCuts=n_cuts,
                             maxCutBonds=max_cut_bonds, resultsAsMols=False)
    for core, chains in fragments:
        if not core or "." in core:          # core must be one connected piece
            continue
        if len(set(_ATTACHMENT_LABEL_PATTERN.findall(core))) != n_cuts:
            continue
        rmap: Dict[int, str] = {}
        ok = True
        for part in chains.split("."):
            match = _ATTACHMENT_LABEL_PATTERN.search(part)
            if not match:
                ok = False
                break
            rmap[int(match.group(1))] = part
        if ok and len(rmap) == n_cuts:
            yield core, rmap


def _core_heavy(core_smiles: str) -> int:
    from rdkit import Chem
    mol = Chem.MolFromSmiles(core_smiles)
    if mol is None:
        return 0
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)  # attachment points count 0


def _index(smiles: Sequence[str], y: Sequence[float], ids: Sequence,
           n_cuts: int, min_core_heavy: int) -> Dict[str, Dict[tuple, tuple]]:
    """Map each core to ``{(r_1, ..., r_n): (mean_activity, compound_id)}`` over the dataset.

    Compounds with the same core and R-groups are repeat measurements. Their activities are
    averaged and the first compound's id is kept, so every corner of a cycle or cube can be
    traced to a molecule.
    """
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    by_core: Dict[str, Dict[tuple, tuple]] = defaultdict(lambda: defaultdict(lambda: ([], [])))
    y = np.asarray(y, dtype=float)
    for smiles_string, activity, compound_id in zip(smiles, y, ids):
        if activity != activity:                       # skip NaN activities
            continue
        mol = Chem.MolFromSmiles(smiles_string)
        if mol is None:
            continue
        for core, rmap in _fragment(mol, n_cuts):
            if _core_heavy(core) < min_core_heavy:
                continue
            key = tuple(rmap[i] for i in range(1, n_cuts + 1))
            by_core[core][key][0].append(float(activity))
            by_core[core][key][1].append(compound_id)
    return {core: {k: (float(np.mean(entry[0])), entry[1][0]) for k, entry in by_combo.items()}
            for core, by_combo in by_core.items()}


def _cycles(combos: Dict[tuple, float], max_per_core: int):
    """List the cycles in one core's table of R-group combinations: every choice of two
    R-groups at each of the two sites for which all four compounds exist. Stops at
    ``max_per_core``.
    """
    r1_groups = sorted({k[0] for k in combos})
    r2_groups = sorted({k[1] for k in combos})
    out = []
    for r1_pair in itertools.combinations(r1_groups, 2):
        for r2_pair in itertools.combinations(r2_groups, 2):
            corner, corner_ids = {}, {}
            ok = True
            for i, r1 in enumerate(r1_pair):
                for j, r2 in enumerate(r2_pair):
                    if (r1, r2) in combos:
                        corner[(i, j)], corner_ids[(i, j)] = combos[(r1, r2)]
                    else:
                        ok = False
            if ok:
                na2 = corner[(1, 1)] - corner[(1, 0)] - corner[(0, 1)] + corner[(0, 0)]
                ids4 = [
                    corner_ids[(0, 0)],
                    corner_ids[(1, 0)],
                    corner_ids[(0, 1)],
                    corner_ids[(1, 1)],
                ]
                out.append((r1_pair, r2_pair, na2, ids4))
                if len(out) >= max_per_core:
                    return out
    return out


def _cubes(combos: Dict[tuple, float], max_per_core: int):
    """List the cubes in one core's table of R-group combinations: every choice of two
    R-groups at each of the three sites for which all eight compounds exist. Stops at
    ``max_per_core``.
    """
    r1_groups = sorted({k[0] for k in combos})
    r2_groups = sorted({k[1] for k in combos})
    r3_groups = sorted({k[2] for k in combos})
    out = []
    for r1_pair in itertools.combinations(r1_groups, 2):
        for r2_pair in itertools.combinations(r2_groups, 2):
            for r3_pair in itertools.combinations(r3_groups, 2):
                corner, corner_ids = {}, {}
                ok = True
                for i, r1 in enumerate(r1_pair):
                    for j, r2 in enumerate(r2_pair):
                        for k, r3 in enumerate(r3_pair):
                            if (r1, r2, r3) in combos:
                                corner[(i, j, k)], corner_ids[(i, j, k)] = combos[(r1, r2, r3)]
                            else:
                                ok = False
                if ok:
                    na3 = (corner[(1, 1, 1)] - corner[(0, 1, 1)] - corner[(1, 0, 1)]
                           - corner[(1, 1, 0)] + corner[(0, 0, 1)] + corner[(0, 1, 0)]
                           + corner[(1, 0, 0)] - corner[(0, 0, 0)])
                    ids8 = [
                        corner_ids[(0, 0, 0)],
                        corner_ids[(1, 0, 0)],
                        corner_ids[(0, 1, 0)],
                        corner_ids[(0, 0, 1)],
                        corner_ids[(1, 1, 0)],
                        corner_ids[(1, 0, 1)],
                        corner_ids[(0, 1, 1)],
                        corner_ids[(1, 1, 1)],
                    ]
                    out.append((r1_pair, r2_pair, r3_pair, na3, ids8))
                    if len(out) >= max_per_core:
                        return out
    return out


class MMPSummary(TypedDict):
    """What :meth:`MMPNonadditivityResult.summary` returns: the result's counts, rates and
    median sizes. ``n_cycles`` and ``n_cubes`` are the lengths of its two tables.
    """
    n_compounds: int
    n_cycles: int
    n_cubes: int
    na2_rate: float
    na3_rate: float
    median_abs_na2: float
    median_abs_na3: float


@dataclass
class MMPNonadditivityResult:
    """Cycle and cube nonadditivity for one dataset.

    The fields:
        - ``cycles``, ``cubes``: one row per cycle or cube, with its core, R-groups, compound
          ids, ``NA``, ``abs_NA`` and ``significant``
        - ``na2_rate``, ``na3_rate``: the fraction of cycles or cubes that are significant.
          NaN when ``noise <= 0``, because no test is possible. Each cycle or cube is
          tested alone, so noise by itself makes about 5% of them significant at the
          default ``z_threshold``. Compare a rate with that 5%.
        - ``median_abs_na2``, ``median_abs_na3``: the median of ``abs_NA``. Use these when the
          rates are NaN.
        - ``n_compounds``: compounds with a finite activity
        - ``n_cores2``, ``n_cores3``: distinct cores found with two and three sites
        - ``noise``, ``z``: the noise and multiplier the test used
    """
    n_compounds: int
    n_cores2: int
    n_cores3: int
    cycles: pd.DataFrame
    cubes: pd.DataFrame
    na2_rate: float
    na3_rate: float
    median_abs_na2: float
    median_abs_na3: float
    noise: float
    z: float

    def summary(self) -> MMPSummary:
        return dict(n_compounds=self.n_compounds,
                    n_cycles=int(len(self.cycles)), n_cubes=int(len(self.cubes)),
                    na2_rate=self.na2_rate, na3_rate=self.na3_rate,
                    median_abs_na2=self.median_abs_na2,
                    median_abs_na3=self.median_abs_na3)


def mmp_nonadditivity(
    smiles: Sequence[str],
    y: Sequence[float],
    ids: Optional[Sequence] = None,
    orders: Sequence[int] = (2, 3),
    min_core_heavy: int = 6,
    noise: float = 0.0,
    z_threshold: float = 1.96,
    max_combos_per_core: int = 5000,
) -> MMPNonadditivityResult:
    """Find the cycles and cubes among matched compounds and measure the nonadditivity of each.

    The module docstring defines cycles, cubes and ``NA``.

    Parameters
    ----------
    smiles, y
        Parallel sequences of SMILES strings and activities (pIC50 or pKi, say).
    ids
        Optional identifier for each compound. The default is its position. The ids are
        recorded in columns ``cpd1..cpd4`` for cycles and ``cpd1..cpd8`` for cubes, so each
        one can be traced to its molecules and matched to another tool's output.
    orders
        ``(2, 3)`` computes cycles and cubes, ``(2,)`` cycles only, ``(3,)`` cubes only.
    min_core_heavy
        Smallest number of non-hydrogen atoms a core may have. Very small cores
        match unrelated molecules.
    noise
        Standard deviation of one activity measurement, in the units of ``y``. When it is
        above 0, a cycle or cube is significant if
        ``|NA| > z_threshold * sqrt(n_corners) * noise``, with ``n_corners`` 4 or 8.
    z_threshold
        The multiplier in that test. 1.96 is a two-sided 95% test of one cycle or cube,
        for normal noise. Every cycle and cube gets this same test, however many there
        are, so some pass by chance: about 1 in 20 at 1.96. Raise ``z_threshold`` to
        flag fewer by chance.
    max_combos_per_core
        The most cycles or cubes listed for one core.

    Notes
    -----
    For a highly symmetric core the numbering of the attachment sites may be ambiguous. Most
    cores in drug-discovery series are not symmetric. For a table that will be published,
    check the result against mmpdb or Kramer's NonadditivityAnalysis.
    """
    from .molecules import _require_rdkit
    _require_rdkit()
    smiles = list(smiles)
    y = np.asarray(y, dtype=float)
    ids = list(range(len(smiles))) if ids is None else list(ids)
    n = int(np.isfinite(y).sum())

    def _score(rows, ncorner, cols):
        df = pd.DataFrame(rows, columns=cols)
        if len(df):
            df["abs_NA"] = df["NA"].abs()
            if noise and noise > 0:
                df["significant"] = df["abs_NA"] > z_threshold * np.sqrt(ncorner) * noise
            else:
                df["significant"] = np.nan
        else:
            for column in ("abs_NA", "significant"):
                df[column] = pd.Series(dtype=float)
        return df

    cyc_rows, cube_rows = [], []
    n_cores2 = n_cores3 = 0

    if 2 in orders:
        idx2 = _index(smiles, y, ids, 2, min_core_heavy)
        n_cores2 = len(idx2)
        for core, combos in idx2.items():
            for r1_pair, r2_pair, na2, ids4 in _cycles(combos, max_combos_per_core):
                cyc_rows.append((core, r1_pair[0], r1_pair[1], r2_pair[0], r2_pair[1], na2, *ids4))
    if 3 in orders:
        idx3 = _index(smiles, y, ids, 3, min_core_heavy)
        n_cores3 = len(idx3)
        for core, combos in idx3.items():
            for r1_pair, r2_pair, r3_pair, na3, ids8 in _cubes(combos, max_combos_per_core):
                cube_rows.append(
                    (
                        core,
                        r1_pair[0],
                        r1_pair[1],
                        r2_pair[0],
                        r2_pair[1],
                        r3_pair[0],
                        r3_pair[1],
                        na3,
                        *ids8,
                    )
                )

    cycles = _score(cyc_rows, 4,
                    ["core", "site1_a", "site1_A", "site2_b", "site2_B", "NA",
                     "cpd1", "cpd2", "cpd3", "cpd4"])
    cubes = _score(cube_rows, 8,
                   ["core", "site1_a", "site1_A", "site2_b", "site2_B",
                    "site3_c", "site3_C", "NA"] + [f"cpd{i}" for i in range(1, 9)])

    def _rate(df):
        if not len(df) or df["significant"].isna().all():
            return float("nan")
        return float(df["significant"].mean())

    return MMPNonadditivityResult(
        n_compounds=n, n_cores2=n_cores2, n_cores3=n_cores3,
        cycles=cycles, cubes=cubes,
        na2_rate=_rate(cycles), na3_rate=_rate(cubes),
        median_abs_na2=float(cycles["abs_NA"].median()) if len(cycles) else float("nan"),
        median_abs_na3=float(cubes["abs_NA"].median()) if len(cubes) else float("nan"),
        noise=noise, z=z_threshold,
    )
