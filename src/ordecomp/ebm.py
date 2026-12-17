"""An independent cross-check for orders 1 and 2 with Explainable Boosting Machines.

An additive EBM against a GA2M with pairwise terms: a different model family from the
gradient-boosted arms of the bracket. Needs the optional ``interpret`` package.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple, TypedDict

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold

# EBM's default (8 outer bags) is ~100x slower, in this case, for no
# material change in the cross-check estimate. max_rounds is a ceiling for
# EBM's own early stopping.
_EBM_SETTINGS = dict(outer_bags=2, max_rounds=200000)


def _ebm_fold(X, y, train_rows, test_rows, seed: int, n_pairs: int = 10) -> Tuple[float, float]:
    """One fold of the cross-check: held-out R^2 of an additive EBM and of a GA2M.

    Both are ``ExplainableBoostingRegressor``. The additive EBM has no interaction terms
    (``interactions=0``). The GA2M is the same model with its ``n_pairs`` strongest
    pairwise terms added.

    Shared with estimate.estimate_ebm."""
    from interpret.glassbox import ExplainableBoostingRegressor
    additive_ebm = ExplainableBoostingRegressor(interactions=0, random_state=seed, **_EBM_SETTINGS)
    pairwise_ebm = ExplainableBoostingRegressor(interactions=n_pairs, random_state=seed,
                                                **_EBM_SETTINGS)
    additive_ebm.fit(X.iloc[train_rows], y[train_rows])
    pairwise_ebm.fit(X.iloc[train_rows], y[train_rows])
    return (r2_score(y[test_rows], additive_ebm.predict(X.iloc[test_rows])),
            r2_score(y[test_rows], pairwise_ebm.predict(X.iloc[test_rows])))

class EBMCrossCheck(TypedDict):
    """What :func:`ebm_cross_check` returns: the cross-validated R2 of the additive EBM
    and of the GA2M (mean and standard deviation over folds), and ``ebm_pairwise_gain``,
    the GA2M mean minus the additive mean."""
    ebm_additive_R2: float
    ebm_additive_R2_std: float
    ebm_ga2m_R2: float
    ebm_ga2m_R2_std: float
    ebm_pairwise_gain: float


def ebm_cross_check(
    X: pd.DataFrame,
    y: Sequence[float],
    n_splits: int = 5,
    n_repeats: int = 1,
    n_pairs: int = 10,
    random_state: int = 0,
) -> Optional[EBMCrossCheck]:
    """Additive EBM (order 1) vs GA2M (order <=2). Returns cross-validated
    R^2 for each and the pairwise gain. Returns None if interpret is missing."""
    try:
        from interpret.glassbox import ExplainableBoostingRegressor  # noqa: F401
    except ImportError:
        return None

    X = X.reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    cross_validator = RepeatedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    r2_add, r2_ga2m = [], []
    for fold_i, (train_rows, test_rows) in enumerate(cross_validator.split(X)):
        additive_r2, pairwise_r2 = _ebm_fold(
            X, y, train_rows, test_rows, seed=random_state + fold_i, n_pairs=n_pairs
        )
        r2_add.append(additive_r2)
        r2_ga2m.append(pairwise_r2)
    return {
        "ebm_additive_R2": float(np.mean(r2_add)),
        "ebm_additive_R2_std": float(np.std(r2_add)),
        "ebm_ga2m_R2": float(np.mean(r2_ga2m)),
        "ebm_ga2m_R2_std": float(np.std(r2_ga2m)),
        "ebm_pairwise_gain": float(np.mean(r2_ga2m) - np.mean(r2_add)),
    }
