"""Compare the readings across feature sets, and against nonadditivity measured on molecules.

A *basis* here is one set of features computed for the same molecules.

Two functions:
    - :func:`basis_ladder_sweep` reruns the analysis on the same molecules under several
      bases and returns one row per basis. It does not control for the number of features.
      :mod:`ordecomp.bases` does.
    - :func:`structure_vs_descriptor_order` puts the cycle and cube rates of
      :mod:`ordecomp.chem.mmp` beside the feature-based readings, one row per dataset, so the
      two can be correlated across datasets.

Both fit the ladder: the same model at increasing tree depths. Its ``D_k`` columns are
differences between those depths and not shares of variance per interaction order, so
treat correlations with them as exploratory.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..ladder import depth_ladder
from .mmp import mmp_nonadditivity
from .molecules import featurize

DEFAULT_BASES: List[Dict] = [
    dict(name="common2D", descriptor_set="common", include_fingerprint=False),
    dict(name="fullRDKit", descriptor_set="full", include_fingerprint=False),
    dict(name="morgan", descriptor_set="none", include_fingerprint=True),
]


def _summary_row(result, name: str, n_features: int, max_ladder_depth: int) -> Dict:
    r2_full = result.bracket.R2_full
    depth1_reading = round(100.0 * (1 - result.D["D1"] / r2_full), 4) if r2_full > 1e-9 else np.nan
    row = dict(basis=name, n_features=n_features, R2=round(r2_full, 4), N_1=depth1_reading)
    keys = [f"D{k}" for k in range(1, max_ladder_depth + 1)] + ["D_higher"]
    nonadd = sum(result.D[k] for k in keys[1:])
    beyond = sum(result.D[k] for k in keys[2:])
    nonadd_se = float(np.sqrt(sum(result.D_std.get(k, 0.0) ** 2 for k in keys[1:])))
    resolved = nonadd > max(1e-9, 2.0 * nonadd_se)
    row["beyond_pairwise"] = round(100.0 * beyond / nonadd, 4) if resolved else np.nan
    row["beyond_pairwise_resolved"] = bool(resolved)
    for k, share in result.D_share.items():
        row[f"share_{k}"] = round(share, 4) if share == share else np.nan
    return row


def basis_ladder_sweep(
    smiles: Sequence[str],
    y: Sequence[float],
    bases: Optional[Sequence[Dict]] = None,
    max_ladder_depth: int = 3,
    full_depth: int = 8,
    n_splits: int = 5,
    n_repeats: int = 2,
    random_state: int = 0,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Rerun the analysis on the same molecules under several feature sets.

    Each entry of ``bases`` is a dict with a ``name`` and any of the :func:`ordecomp.featurize`
    arguments ``descriptor_set``, ``include_fingerprint`` and ``fingerprint_bits``.

    Returns one row per basis:
        - ``basis``, ``n_features``
        - ``R2``: held-out R2 of the full model
        - ``N_1``: the depth-1 reading, in percent
        - ``beyond_pairwise``: the percent of the nonadditive gain that comes from beyond
          depth 2. NaN unless that gain is more than twice the root sum of squares of its
          parts' fold standard deviations, which ``beyond_pairwise_resolved`` reports.
        - ``share_D*``: the gain at each depth as a share of ``R2``
    """
    bases = list(bases) if bases is not None else DEFAULT_BASES
    rows = []
    for basis in bases:
        featurization = featurize(
            smiles, y,
            descriptor_set=basis.get("descriptor_set", "common"),
            include_fingerprint=basis.get("include_fingerprint", False),
            fingerprint_bits=basis.get("fingerprint_bits", 1024),
        )
        result = depth_ladder(
            featurization.X, featurization.y, max_ladder_depth=max_ladder_depth,
            full_depth=full_depth,
            n_splits=n_splits, n_repeats=n_repeats, random_state=random_state,
            n_jobs=n_jobs,
        )
        rows.append(_summary_row(result, basis["name"], len(featurization.feature_names),
                                 max_ladder_depth))
    return pd.DataFrame(rows)


def structure_vs_descriptor_order(
    datasets: Dict[str, "pd.DataFrame"],
    smiles_col: str = "smiles",
    y_col: str = "y",
    descriptor_set: str = "common",
    include_fingerprint: bool = False,
    min_core_heavy: int = 6,
    noise: float = 0.3,
    max_ladder_depth: int = 3,
    n_splits: int = 5,
    n_repeats: int = 2,
    random_state: int = 0,
    n_jobs: int = 1,
    orders: Sequence[int] = (2, 3),
) -> pd.DataFrame:
    """Put the cycle and cube nonadditivity of each dataset beside its feature-based readings.

    ``datasets`` maps a dataset name to a DataFrame with the columns ``smiles_col`` and
    ``y_col``.

    Returns one row per dataset:
        - ``target``: the dataset name
        - ``n``, ``n_cycles``, ``n_cubes``: the compounds, cycles and cubes found
        - ``na2_rate``, ``na3_rate``, ``median_abs_na2``, ``median_abs_na3``: from
          :func:`ordecomp.chem.mmp.mmp_nonadditivity`
        - ``R2``, ``N_1``: held-out R2 of the full model and the depth-1 reading in percent.
          ``N`` repeats ``N_1``.
        - ``D2_share``, ``D3_share``: the ladder's gains at depths 2 and 3, as shares of ``R2``
        - ``beyond_pairwise``: the percent of the nonadditive gain that comes from beyond
          depth 2

    The ladder columns are differences between depths of one model family and not shares per
    interaction order. A correlation between them and the cycle and cube rates is exploratory.

    ``beyond_pairwise`` is returned here whenever the nonadditive gain is above zero.
    :func:`~ordecomp.result.result_summary` returns it only when that gain exceeds twice its
    fold standard deviation. Use that function for the stricter version.
    """
    rows = []
    for name, df in datasets.items():
        smiles = df[smiles_col].tolist()
        y_values = np.asarray(df[y_col].values, dtype=float)
        structure_result = mmp_nonadditivity(
            smiles, y_values, orders=orders, min_core_heavy=min_core_heavy, noise=noise
        )
        featurization = featurize(smiles, y_values, descriptor_set=descriptor_set,
                          include_fingerprint=include_fingerprint)
        result = depth_ladder(featurization.X, featurization.y, max_ladder_depth=max_ladder_depth,
                                  n_splits=n_splits, n_repeats=n_repeats,
                                  random_state=random_state, n_jobs=n_jobs)
        r2_full = result.bracket.R2_full
        keys = [f"D{k}" for k in range(1, max_ladder_depth + 1)] + ["D_higher"]
        nonadd = sum(result.D[k] for k in keys[1:])
        beyond = sum(result.D[k] for k in keys[2:])
        rows.append(
            dict(
                target=name,
                n=structure_result.n_compounds,
                n_cycles=int(len(structure_result.cycles)),
                n_cubes=int(len(structure_result.cubes)),
                na2_rate=structure_result.na2_rate,
                na3_rate=structure_result.na3_rate,
                median_abs_na2=structure_result.median_abs_na2,
                median_abs_na3=structure_result.median_abs_na3,
                R2=round(r2_full, 4),
                N_1=round(100.0 * (1 - result.D["D1"] / r2_full), 4) if r2_full > 1e-9 else np.nan,
                N=round(100.0 * (1 - result.D["D1"] / r2_full), 4) if r2_full > 1e-9 else np.nan,
                D2_share=round(result.D_share.get("D2", np.nan), 4),
                D3_share=round(result.D_share.get("D3", np.nan), 4),
                beyond_pairwise=round(100.0 * beyond / nonadd, 4) if nonadd > 1e-9 else np.nan,
            )
        )
    return pd.DataFrame(rows)
