"""Export ordecomp's performance-ranked interactions into downstream QSAR models.

`select_interaction_pairs` ranks the pairwise interactions that most improve
held-out prediction on YOUR named feature matrix and returns them as
[(feature_a, feature_b), ...]. This script shows three ways to consume that list:
a scikit-learn model with explicit product features, an interpretable EBM/GA2M
(if `interpret` is installed), and a statsmodels formula (if `statsmodels` is
installed). Run the ranking on the same feature matrix / names your model uses.

    python examples/export_interactions.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

from ordecomp import select_interaction_pairs


def demo_data(n=1500, seed=0):
    """Synthetic QSAR-like matrix with a planted x0*x1 interaction."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 6)),
                     columns=["MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
                              "NumAromaticRings", "FractionCSP3"])
    y = (X["MolLogP"] + X["TPSA"]
         + 2.0 * X["MolLogP"] * X["TPSA"]              # the interaction to recover
         + rng.normal(scale=0.3, size=n))
    return X, y.values


def main():
    X, y = demo_data()

    # 1) rank interactions by held-out improvement, on your named matrix.
    # This is the slow step: one cross-validated fit per candidate pair at the default
    # schedule. max_triples=0 skips the third-order scan, which the pair list does not
    # use, and n_jobs=-1 fits the pairs in parallel.
    n_pairs = X.shape[1] * (X.shape[1] - 1) // 2
    print(f"ranking {n_pairs} candidate pairs by held-out improvement "
          "(this can take a few minutes) ...", flush=True)
    pairs = select_interaction_pairs(X, y, n_top=5, min_delta=0.0, max_triples=0, n_jobs=-1)
    print("ordecomp-selected interaction pairs:", pairs)

    # 2a) scikit-learn: add explicit product features to any estimator
    X_augmented = X.copy()
    for feature_a, feature_b in pairs:
        X_augmented[f"{feature_a}*{feature_b}"] = X[feature_a] * X[feature_b]
    r2_base = cross_val_score(RandomForestRegressor(random_state=0), X, y,
                              cv=5, scoring="r2").mean()
    r2_int = cross_val_score(RandomForestRegressor(random_state=0), X_augmented, y,
                             cv=5, scoring="r2").mean()
    print(f"RandomForest CV R2: base={r2_base:.3f}  +interactions={r2_int:.3f}")

    # 2b) EBM / GA2M (interpretable), seeded with exactly these pairs
    try:
        from interpret.glassbox import ExplainableBoostingRegressor
        column_index = {column: i for i, column in enumerate(X.columns)}
        ebm = ExplainableBoostingRegressor(
            interactions=[
                (column_index[feature_a], column_index[feature_b]) for feature_a, feature_b in pairs
            ]
        ).fit(X, y)
        print("EBM/GA2M fitted with ordecomp-selected pairwise terms.")
    except ImportError:
        print("(install `interpret` to seed an EBM/GA2M with these pairs)")

    # 2c) statsmodels formula (interpretable linear / Free-Wilson-style)
    try:
        import statsmodels.formula.api as smf
        df = X.copy(); df["y"] = y
        terms = (
            " + ".join(X.columns)
            + " + "
            + " + ".join(f"{feature_a}:{feature_b}" for feature_a, feature_b in pairs)
        )
        smf.ols(f"y ~ {terms}", data=df).fit()
        print("statsmodels OLS fitted with explicit interaction terms.")
    except ImportError:
        print("(install `statsmodels` for the formula-based interpretable model)")

    # 3) or just serialize for any external tabular tool
    X_augmented.to_csv("features_with_interactions.csv", index=False)
    print("wrote features_with_interactions.csv")


if __name__ == "__main__":
    main()
