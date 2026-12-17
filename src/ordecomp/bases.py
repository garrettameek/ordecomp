"""Matched-dimension basis comparison.

Every held-out reading measures *detectable* nonadditivity: the bracket keeps its
guarantees as the number of features grows at fixed n but loses power, and the
depth-1 reading N_1 (and the ladder's rung differences) are attenuated, because the
same interaction signal has to be found among more candidate splits. So a comparison
of N_1, or of brackets, between a 20-descriptor basis and a 200-descriptor or
1024-bit basis is **confounded with dimension**, and the confound runs in the same
direction as the usual "richer features carry interaction as main effects" reading.

The controls here separate *which features* from *how many*:

``common``          the curated interpretable descriptor set (p ~ 20)
``full``            all RDKit 2D descriptors (p ~ 200)
``rand{k}_full``    random p_common-column subsets **of the full set** --
                    dimension-matched to ``common``, drawn from the rich pool.
                    If the rich pool really re-expressed interaction as main
                    effects, these should look like ``full``; if they look like
                    ``common`` (or higher), the drop at p ~ 200 is dimensional.
``decorr_full``     a greedily de-correlated p_common-column subset of the full
                    set (unsupervised, |r| pruning) -- the "curated 20 you would
                    have picked from the rich pool", again dimension-matched.
``common_pad``      the curated set padded to p_full with pure-noise columns --
                    information content held exactly fixed, dimension raised.
                    Any drop here is *purely* dimensional.
``morgan``          folded Morgan bits (optional)
``rand{k}_morgan``  random p_common-bit subsets of the fingerprint (optional)

"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from .chem.molecules import featurize
from .ladder import depth_ladder
from .result import result_summary


# ---------------------------------------------------------------------------
# subset selectors
# ---------------------------------------------------------------------------
def greedy_decorrelated_subset(X: pd.DataFrame, n_columns: int, seed: int = 0) -> List[str]:
    """Pick ``n_columns`` mutually least-correlated columns, greedily.

    It is unsupervised (never looks at y), so there is no selection leakage into the CV
    estimate.

    How the columns are picked:
        1) Columns are standardized first (so variance carries no information here).
        2) The seed column is the *least redundant* one: the smallest maximum ``|corr|``
           against any other column.
        3) Each subsequent column is the one whose maximum absolute correlation against the
           already-selected set is smallest.
    """
    standardized = X.copy()
    standardized = (standardized - standardized.mean()) / standardized.std(ddof=0).replace(
        0.0, np.nan
    )
    standardized = standardized.dropna(axis=1, how="all").fillna(0.0)
    cols = list(standardized.columns)
    if n_columns >= len(cols):
        return cols
    abs_corr = np.abs(np.corrcoef(standardized.to_numpy(), rowvar=False))
    np.fill_diagonal(abs_corr, 0.0)
    rng = np.random.default_rng(seed)
    start = int(np.argmin(abs_corr.max(axis=1)))          # least redundant column
    chosen = [start]
    while len(chosen) < n_columns:
        worst = abs_corr[:, chosen].max(axis=1)
        worst[chosen] = np.inf
        best = float(worst.min())
        ties = np.flatnonzero(worst <= best + 1e-12)
        chosen.append(int(rng.choice(ties)))
    return [cols[i] for i in chosen]


def pad_with_noise(X: pd.DataFrame, n_extra: int, seed: int = 0,
                   scale: float = 1.0) -> pd.DataFrame:
    """Append ``n_extra`` standard-normal noise columns. Raises dimension while
    holding information content exactly fixed."""
    rng = np.random.default_rng(seed)
    noise = pd.DataFrame(rng.normal(scale=scale, size=(len(X), n_extra)),
                         columns=[f"noise{i}" for i in range(n_extra)],
                         index=X.index)
    return pd.concat([X.reset_index(drop=True), noise.reset_index(drop=True)], axis=1)


# ---------------------------------------------------------------------------
# condition construction
# ---------------------------------------------------------------------------
def build_basis_conditions(
    smiles: Sequence[str],
    y: Sequence[float],
    n_random_subsets: int = 5,
    include_morgan: bool = False,
    fingerprint_bits: int = 1024,
    seed: int = 0,
) -> Dict[str, pd.DataFrame]:
    """Build every matched-dimension condition for one dataset.

    Returns ``{condition_name: X}``. All conditions share the same rows and the
    same ``y`` (returned separately by :func:`matched_dimension_sweep`).
    """
    common = featurize(smiles, y, descriptor_set="common", include_fingerprint=False)
    full = featurize(smiles, y, descriptor_set="full", include_fingerprint=False)
    if len(common.y) != len(full.y):
        raise RuntimeError("common/full featurization dropped different rows; "
                           "cannot form matched conditions")
    X_common, X_full = common.X, full.X
    n_common, n_full = X_common.shape[1], X_full.shape[1]

    cond: Dict[str, pd.DataFrame] = {"common": X_common, "full": X_full}
    rng = np.random.default_rng(seed)
    for k in range(n_random_subsets):
        sampled = rng.choice(n_full, size=min(n_common, n_full), replace=False)
        cond[f"rand{k}_full"] = X_full.iloc[:, np.sort(sampled)]
    cond["decorr_full"] = X_full[greedy_decorrelated_subset(X_full, n_common, seed=seed)]
    if n_full > n_common:
        cond["common_pad"] = pad_with_noise(X_common, n_full - n_common, seed=seed)

    if include_morgan:
        morgan = featurize(smiles, y, descriptor_set="none", include_fingerprint=True,
                       fingerprint_bits=fingerprint_bits)
        X_morgan = morgan.X
        cond["morgan"] = X_morgan
        for k in range(n_random_subsets):
            sampled = rng.choice(
                X_morgan.shape[1], size=min(n_common, X_morgan.shape[1]), replace=False
            )
            cond[f"rand{k}_morgan"] = X_morgan.iloc[:, np.sort(sampled)]
    return cond


def matched_dimension_sweep(
    smiles: Sequence[str],
    y: Sequence[float],
    n_random_subsets: int = 5,
    include_morgan: bool = False,
    fingerprint_bits: int = 1024,
    max_ladder_depth: int = 3,
    full_depth: int = 8,
    n_splits: int = 5,
    n_repeats: int = 2,
    random_state: int = 0,
    constrained_additive: bool = False,
    n_jobs: int = 1,
    seed: int = 0,
) -> pd.DataFrame:
    """Run the held-out fits (:func:`depth_ladder`, the within-family
    ladder to ``max_ladder_depth``) under every matched-dimension condition on the same
    molecules. One row per condition, a :func:`result_summary` row, read through
    its ``N_1`` column.

    Interpretation guide for the result:

    * ``N_1(rand*_full) ~ N_1(common) >> N_1(full)`` -> the ``common`` vs ``full``
      difference is **dimensional**; do not describe it as the rich basis
      re-expressing interaction as main effects.
    * ``N_1(rand*_full) ~ N_1(full)`` -> the difference is about *which* features.
    * ``N_1(common_pad)`` is the pure-dimension reference: information is identical
      to ``common`` by construction, so ``N_1(common) - N_1(common_pad)`` is the
      attenuation attributable to feature count alone at this n.
    """
    common = featurize(smiles, y, descriptor_set="common", include_fingerprint=False)
    y_values = common.y
    conds = build_basis_conditions(smiles, y, n_random_subsets=n_random_subsets,
                                   include_morgan=include_morgan, fingerprint_bits=fingerprint_bits,
                                   seed=seed)
    rows = []
    for name, X in conds.items():
        result = depth_ladder(
            X, y_values, max_ladder_depth=max_ladder_depth, full_depth=full_depth,
            n_splits=n_splits, n_repeats=n_repeats, random_state=random_state,
            constrained_additive=constrained_additive, n_jobs=n_jobs,
        )
        rows.append(result_summary(result, condition=name,
                                     family=name.split("_")[-1] if "_" in name else name))
    df = pd.DataFrame(rows)
    front = ["condition", "family", "n", "p", "R2_full", "N_1", "N_constrained", "beyond_pairwise"]
    return df[[column for column in front if column in df.columns] +
              [column for column in df.columns if column not in front]]


def summarize_matched_dimension(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse a (possibly multi-target) matched-dimension table into four numbers per
    target.

    The four numbers are N under:
        - ``common``
        - ``full``
        - the mean over dimension-matched random subsets of ``full``
        - ``common_pad``

    Two columns are added:
        - ``dim_effect`` = N(common) - N(common_pad), the attenuation from feature count
          alone
        - ``basis_effect_matched`` = N(rand_full_mean) - N(common), the residual difference
          attributable to the feature pool at matched dimension

    If ``|dim_effect|`` exceeds ``|N(common) - N(full)|`` the raw basis comparison is
    dominated by dimension.
    """
    has_target = "target" in df.columns
    groups = (list(df.groupby("target")) if has_target else [(None, df)])
    out = []
    for group_name, group in groups:
        row: Dict[str, object] = {"target": group_name} if has_target else {}

        col = "N_1"

        def _get(condition, group_rows=group, col=col):
            selected = group_rows.loc[group_rows.condition == condition, col]
            return float(selected.iloc[0]) if len(selected) else np.nan
        rand = group.loc[group.condition.str.match(r"rand\d+_full"), col]
        row.update(
            N_common=_get("common"), N_full=_get("full"),
            N_rand_full_mean=float(rand.mean()) if len(rand) else np.nan,
            N_rand_full_sd=float(rand.std(ddof=1)) if len(rand) > 1 else np.nan,
            N_decorr_full=_get("decorr_full"), N_common_pad=_get("common_pad"),
            R2_common=float(group.loc[group.condition == "common", "R2_full"].iloc[0])
            if (group.condition == "common").any() else np.nan,
            R2_full=float(group.loc[group.condition == "full", "R2_full"].iloc[0])
            if (group.condition == "full").any() else np.nan,
        )
        row["raw_basis_effect"] = row["N_common"] - row["N_full"]
        row["dim_effect"] = row["N_common"] - row["N_common_pad"]
        row["basis_effect_matched"] = row["N_rand_full_mean"] - row["N_common"]
        row["dim_dominates"] = bool(abs(row["dim_effect"]) >= abs(row["raw_basis_effect"]))
        out.append(row)
    return pd.DataFrame(out)
