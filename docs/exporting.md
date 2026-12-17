# Exporting selected interactions to your model

Once the bracket's lower bound says a dataset carries nonadditive signal, the next step
is usually to fold the specific interactions that matter back into an interpretable
model.

Two functions rank interactions *by performance*, meaning by how much each one improves
held-out prediction:

- `select_interaction_pairs` (and `performance_interaction_importance`) ranks the
  pairwise interactions and returns them as `[(feature_a, feature_b), …]`.
- `select_interaction_triples` does the same for third-order interactions
  ([below](#third-order-interactions)).

By default, only interactions that actually improve held-out performance are returned.
Run the ranking on the same feature matrix and column names your downstream model uses,
so the returned names are valid there.

```python
from ordecomp import select_interaction_pairs

pairs = select_interaction_pairs(X, y, n_top=5, min_delta=0.0)
# -> [('MolLogP', 'TPSA'), ('NumAromaticRings', 'FractionCSP3'), ...]   (illustrative)
```

The ranking is by ΔR², the gain in held-out $R^2$ from allowing the interaction. It can
differ from the ranking by Friedman's $H$-statistic in the interaction tables, which
describes the shape of the fitted surface and not held-out prediction
([Method](method.md#naming-interactions-by-structure-and-by-performance)). For handing
interactions to a downstream model, use the ΔR² ranking.

```{important}
Check whether the leading pairs are resolved from one another before treating
the order as meaningful. If the top ΔR² values overlap within their
`delta_R2_std`, or the leader changes when you re-run at another `random_state`,
treat the returned pairs as a *family* rather than a ranking. Pass the leading
group to your model rather than only the top pair, and read the names as
interacting axes in *your* descriptor set only.
```

## scikit-learn: explicit product features

```python
from sklearn.ensemble import RandomForestRegressor

Xi = X.copy()
for a, b in pairs:
    Xi[f"{a}*{b}"] = X[a] * X[b]
model = RandomForestRegressor().fit(Xi, y)
```

## Explainable Boosting Machine / GA²M (`interpret`)

```python
from interpret.glassbox import ExplainableBoostingRegressor

idx = {c: i for i, c in enumerate(X.columns)}
ebm = ExplainableBoostingRegressor(
    interactions=[(idx[a], idx[b]) for a, b in pairs]).fit(X, y)
```

## statsmodels / patsy: interpretable linear model

```python
import statsmodels.formula.api as smf

df = X.copy(); df["y"] = y
terms = " + ".join(X.columns) + " + " + " + ".join(f"{a}:{b}" for a, b in pairs)
fit = smf.ols(f"y ~ {terms}", data=df).fit()
```

## XGBoost: native interaction constraints

XGBoost restricts the booster to *only* the interactions you allow via
`interaction_constraints`. Pass each selected pair as an allowed group and every
other feature as a main-effect-only singleton, turning the out-of-sample ranking
into a hard structural prior. With a DataFrame the groups are lists of column names.

```python
import xgboost as xgb

groups = [[a, b] for a, b in pairs]                        # allowed pairwise interactions
covered = {c for g in groups for c in g}
groups += [[c] for c in X.columns if c not in covered]     # all other features: main effects only
model = xgb.XGBRegressor(interaction_constraints=groups).fit(X, y)
```

## Third-order interactions

`select_interaction_triples` is the third-order twin: it returns the top triples as
`[(feature_a, feature_b, feature_c), …]`, ranked by held-out ΔR².

```python
from ordecomp import select_interaction_triples

triples = select_interaction_triples(X, y, n_top=3, min_delta=0.0)
# -> [('MolLogP', 'TPSA', 'NumHDonors'), ...]   (illustrative)
```

Three things differ from pairs.

**The score is a pure third-order gain.** A triple's ΔR² is the held-out $R^2$ with the
whole triple allowed to interact, less the $R^2$ with only its three pairs allowed
([Method](method.md#naming-interactions-by-structure-and-by-performance)). A returned
triple helps *beyond* its own pairs, so give the downstream model those pairs as well.
The triple term alone is not what was scored.

```python
from itertools import combinations

pairs_of_triples = sorted({p for t in triples for p in combinations(t, 2)})
```

**Only scanned triples can be returned.** By default the candidates come from a capped
pool of the features with the strongest main effects and pairwise gains. A triple whose
features show no main effect or pairwise effect is outside that pool. Pass
`exhaustive_triples=True` to scan every triple, which is feasible only for a modest
feature count, or `triple_features=[...]` to name the pool yourself.

**Expect fewer of them, and weaker ones.** A pure third-order gain is a difference of
two noisy fits, so read `delta_R2` against `delta_R2_std` before using a triple, and
expect an empty list on many datasets.

To take pairs and triples from one scan, run the ranking once:

```python
from ordecomp import performance_interaction_importance

perf = performance_interaction_importance(X, y)
pairs = perf.top_interaction_pairs(n_top=5)
triples = perf.top_interaction_triples(n_top=3)
```

The recipes above extend directly. Each one adds the triple together with its pairs.

```python
# scikit-learn: explicit product features
for a, b, c in triples:
    Xi[f"{a}*{b}*{c}"] = X[a] * X[b] * X[c]
for a, b in pairs_of_triples:
    Xi[f"{a}*{b}"] = X[a] * X[b]

# EBM: `interactions` accepts tuples of three feature indices as well as pairs.
# Fewer interaction bins keep a three-feature term fast (see below).
terms = sorted(set(pairs) | set(pairs_of_triples)) + triples
ebm = ExplainableBoostingRegressor(
    interactions=[tuple(idx[f] for f in t) for t in terms],
    max_interaction_bins=16).fit(X, y)

# statsmodels / patsy: `a*b*c` expands to the triple, its three pairs and the main effects
formula_terms = " + ".join(X.columns) + " + " + " + ".join(f"{a}*{b}*{c}" for a, b, c in triples)

# XGBoost: a group of three allows the triple and every pair inside it
groups = [[a, b, c] for a, b, c in triples]
```

An EBM term on three features is a three-dimensional grid with `max_interaction_bins`
cells on each side, 64 by default, so at the default a single triple fits for many minutes
even on a few hundred rows. The recipe lowers it, which brings a triple and its three pairs on
`example_features.csv` down to seconds. The setting applies to the pair terms too and
coarsens them. `interpret` does not draw terms of three or more features in its global explanation
plots; local explanations still include them. In XGBoost a feature may appear in more
than one group, so a pair group and a triple group can share features.

## Hand off to any other tool

The pairs are plain Python tuples of column names, so you can serialize them
(`json.dump(pairs, ...)`) or materialize the augmented feature matrix
(`Xi.to_csv("features_with_interactions.csv")`) for use in software that consumes
a tabular feature file.

A runnable version of the scikit-learn, EBM, and statsmodels examples is in
`examples/export_interactions.py`.
