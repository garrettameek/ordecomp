"""Collinearity diagnostics and correlation-aware feature grouping.

Molecular descriptors are strongly collinear (e.g. MolWt, HeavyAtomCount,
MolMR, LabuteASA all track molecular size).

What collinearity does and does not do to the bracket:

- The bracket's bounds are defined under the features' joint distribution and hold
  under any dependence between them, so collinearity cannot manufacture nonadditivity
  in the bracket as it can in an in-sample decomposition.
- It can cost power.
- It changes the estimand N* itself, since part of a product of two dependent features
  is representable by univariate functions of each.

The de-correlated re-estimate shows how much the answer depends on the redundant
features.

This module reports collinearity as a result of its own and provides the
functions for that re-estimate:

* ``correlation_matrix`` -- Spearman (default) or Pearson.
* ``variance_inflation_factors`` -- VIF per feature.
* ``condition_number`` -- of the standardized design matrix.
* ``cluster_features`` -- hierarchical clustering on 1 - |corr|; groups of
  mutually redundant features at a chosen threshold.
* ``select_cluster_representatives`` -- one feature per cluster, yielding a
  reduced, decorrelated feature set. Running the bracket on both the full and
  reduced sets shows how much of the reading survives de-correlation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


@dataclass
class CollinearityReport:
    corr: pd.DataFrame                 # signed correlation matrix
    vif: pd.Series                     # variance inflation factor per feature
    condition_number: float            # of standardized design matrix
    clusters: Dict[str, int]           # feature -> cluster id
    representatives: List[str]         # one feature per cluster
    cluster_members: Dict[int, List[str]]
    method: str
    threshold: float
    max_offdiag_abs_corr: float
    n_clusters: int
    n_features: int


def correlation_matrix(X: pd.DataFrame, method: str = "spearman") -> pd.DataFrame:
    return X.corr(method=method)


def variance_inflation_factors(X: pd.DataFrame) -> pd.Series:
    """The variance inflation factor of each feature.

    It is:
        ``VIF_j = 1 / (1 - R_j^2)``

    with:
        - ``R_j^2``: from regressing feature j on the rest

    Computed from the inverse correlation matrix (diagonal entries are VIFs), with a
    pseudo-inverse fallback for singular matrices.
    """
    standardized = (X - X.mean()) / X.std(ddof=0).replace(0, np.nan)
    standardized = standardized.dropna(axis=1, how="all")
    corr = np.corrcoef(standardized.values, rowvar=False)
    corr = np.atleast_2d(corr)
    # VIF = 1/(1 - R_j^2) >= 1 by construction. Under an EXACT linear dependency
    # np.linalg.inv raises and the pseudo-inverse returns small diagonal entries
    # for precisely the dependent columns -- so a perfectly collinear matrix would
    # otherwise report VIF ~ 0.25 and a max_VIF of ~1, i.e. "no collinearity". Any
    # sub-unit entry is that artifact, and the honest value there is infinite.
    try:
        Cinv = np.linalg.inv(corr)
        singular = False
    except np.linalg.LinAlgError:
        Cinv = np.linalg.pinv(corr)
        singular = True
    vif = np.asarray(np.diag(Cinv), dtype=float)
    if singular:
        vif = np.where(vif < 1.0, np.inf, vif)
    vif = np.clip(vif, 1.0, None)
    return pd.Series(vif, index=standardized.columns, name="VIF")


def condition_number(X: pd.DataFrame) -> float:
    standardized = (X - X.mean()) / X.std(ddof=0).replace(0, np.nan)
    standardized = standardized.dropna(axis=1, how="all").fillna(0.0)
    singular_values = np.linalg.svd(standardized.values, compute_uv=False)
    singular_values = singular_values[singular_values > 0]
    if singular_values.size == 0:
        return float("inf")
    return float(singular_values.max() / singular_values.min())


def cluster_features(
    X: pd.DataFrame, method: str = "spearman", threshold: float = 0.9
) -> Dict[str, int]:
    """Group features by redundancy at the given |correlation| threshold.

    Average-linkage hierarchical clustering on distance 1 - |corr|, cut at height
    1 - threshold. Average linkage bounds the *mean* distance between merged clusters,
    not every pair, so an individual within-cluster |corr| can fall below ``threshold``.
    """
    corr = X.corr(method=method).fillna(0.0).values
    dist = 1.0 - np.abs(corr)
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0            # enforce symmetry for squareform
    if X.shape[1] == 1:
        return {X.columns[0]: 1}
    condensed = squareform(dist, checks=False)
    tree = linkage(condensed, method="average")
    labels = fcluster(tree, t=1.0 - threshold, criterion="distance")
    return {column: int(label) for column, label in zip(X.columns, labels)}


def select_cluster_representatives(
    X: pd.DataFrame, clusters: Dict[str, int]
) -> List[str]:
    """Pick one representative per cluster: the member with the largest variance.

    Note the variance rule is scale-dependent on unstandardized descriptors: it
    systematically selects the largest-magnitude member of a cluster. But it is
    deterministic and never looks at y, so it introduces no selection leakage
    into the CV estimate.
    """
    reps = []
    variances = X.var(ddof=0)
    by_cluster: Dict[int, List[str]] = {}
    for feat, cluster_id in clusters.items():
        by_cluster.setdefault(cluster_id, []).append(feat)
    for cluster_id, members in sorted(by_cluster.items()):
        representative = max(members, key=lambda feature: variances.get(feature, 0.0))
        reps.append(representative)
    return reps


def analyze_collinearity(
    X: pd.DataFrame, method: str = "spearman", threshold: float = 0.9
) -> CollinearityReport:
    corr = correlation_matrix(X, method=method)
    vif = variance_inflation_factors(X)
    cond = condition_number(X)
    clusters = cluster_features(X, method=method, threshold=threshold)
    reps = select_cluster_representatives(X, clusters)
    members: Dict[int, List[str]] = {}
    for feat, cluster_id in clusters.items():
        members.setdefault(cluster_id, []).append(feat)

    # largest off-diagonal absolute correlation
    abs_corr = corr.abs().values.copy()
    np.fill_diagonal(abs_corr, 0.0)
    max_off = float(np.nanmax(abs_corr)) if abs_corr.size else 0.0

    return CollinearityReport(
        corr=corr,
        vif=vif.sort_values(ascending=False),
        condition_number=cond,
        clusters=clusters,
        representatives=reps,
        cluster_members=members,
        method=method,
        threshold=threshold,
        max_offdiag_abs_corr=max_off,
        n_clusters=len(members),
        n_features=X.shape[1],
    )
