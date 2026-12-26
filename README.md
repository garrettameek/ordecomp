<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/garrettameek/ordecomp/main/docs/images/dark_logo_transparent.png">
    <img src="https://raw.githubusercontent.com/garrettameek/ordecomp/main/docs/images/logo_transparent.png" alt="ordecomp" width="360">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/garrettameek/ordecomp/actions/workflows/ci.yml"><img src="https://github.com/garrettameek/ordecomp/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://ordecomp.readthedocs.io/en/latest/?badge=latest"><img src="https://readthedocs.org/projects/ordecomp/badge/?version=latest" alt="Docs"></a>
  <a href="https://github.com/garrettameek/ordecomp/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
</p>

**How much of the predictable signal in a regression dataset is nonadditive (can no additive model
represent)?**

`ordecomp` (order decomposition) bounds that share from held-out predictions, on any
tabular dataset of features and a response, or on SMILES with an activity value. A
gradient-boosted ensemble of single-split trees is additive by construction, and an
unrestricted ensemble is not. The unrestricted model's cross-validated gain over its
own additive projection bounds the nonadditive share from below, and the best additive
fit in hand bounds it from above. Each end of the reported bracket carries a nominal
one-sided 95% confidence margin per dataset, and both bounds hold at any level of
training.

Reference implementation for *Bounding nonadditivity in tabular regression* (G. A.
Meek, in preparation).

📖 **[Full documentation](https://ordecomp.readthedocs.io)** ·
⚡ [Quickstart](#quickstart)

## What `ordecomp` reports

| Output | What it reports |
|---|---|
| **The bracket** `[N_lo, N_up]` | Bounds on the nonadditive share of the predictable variance. Each end carries a nominal one-sided 95% margin per dataset, and both hold at any level of training. `N_lo > 0` is the Nadeau-Bengio corrected one-sided t test of the held-out gain passing: nonadditivity is detected. |
| **Fold-mean lower bound** `N_lo_mean` | The same lower bound without the confidence margin. It is the more powerful reading, and is reported beside the bracket. |
| **Depth-1 reading** `N_1` | `1 − R²_1 / R²_full`, signed. Reported beside the bracket, not as a point inside it: it is not calibrated, and a negative value reads as nonadditivity below detection. |
| **Resolution gate** | Whether `R²_full` clears twice its fold-to-fold SD. The bracket is valid either way and is wide when it does not. `N_1` divides by `R²_full` and is not quoted for a dataset that does not. |
| **Noise ceiling** | `--noise-ceiling` scales both bounds by an upper bound on the explainable fraction, `R²_ceiling` (default 1, always valid). The assay-noise R² ceiling is reported separately, as a point estimate, from replicates (`--replicate-col`), a noise SD (`--sigma`) or a literature value for the endpoint (`--endpoint`). |
| **Collinearity diagnostics** | Per-feature VIFs, design-matrix condition number, redundancy clustering (\|ρ\| ≥ 0.9), and a de-correlated re-estimate. |
| **Named interactions** | Candidate pairs and triples ranked by structure (Friedman's H²) and, with `--perf`, by held-out ΔR². |
| **Pairs and triples for your model** | `select_interaction_pairs` and `select_interaction_triples` return the top held-out pairs and third-order interactions as feature-name tuples, which drop into EBM/GA²M `interactions=`, XGBoost `interaction_constraints=`, statsmodels `a:b` terms, or scikit-learn product features. |

Opt-in: the detection floor of `N_1`, the EBM/GA²M cross-check, and fits at
intermediate depths with their additive-null p-values (`--ladder-depth`, `--null`). The
differences between those fits are readings of one model family, **not** per-order
shares of the nonadditive variance. See
[The within-family ladder](https://ordecomp.readthedocs.io/en/latest/ladder.html).

## Install

```bash
pip install ordecomp            # core: precomputed-feature path, no RDKit
pip install "ordecomp[chem]"    # RDKit included: run on SMILES
pip install "ordecomp[full]"    # RDKit + EBM/GA2M, xgboost
```

RDKit is an *extra* (`[chem]`), because the estimator needs only a feature matrix. The
SMILES path fails with a clear message telling you to `pip install 'ordecomp[chem]'`
if RDKit is missing.

From source:

```bash
git clone https://github.com/garrettameek/ordecomp
cd ordecomp
pip install -e ".[chem]"
```

## Quickstart

Example datasets ship with the repo, so these run immediately after a clone (see
[`examples/data/`](https://github.com/garrettameek/ordecomp/blob/main/examples/data/) for where the data came from):

```bash
ordecomp examples/data/crop_yield.csv --features --y-col yield_t_ha --out results/
ordecomp examples/data/example_features.csv --features --y-col pIC50 --out results/
ordecomp examples/data/example_series.csv --y-col pIC50 --out results/
python examples/quickstart.py
```

The first is a synthetic non-chemistry table with a planted rainfall × fertilizer
interaction. The second and third are the same 600 molecules with a planted
MolLogP × MolMR pair, as a frozen descriptor matrix (no RDKit needed, identical numbers
across RDKit versions) and as SMILES.

On your own data:

```bash
ordecomp table.csv --features --y-col y --out results/
ordecomp data.csv --smiles-col smiles --y-col pIC50 --out results/
```

A run writes these files to `--out`:

| File | Contents |
|---|---|
| `<name>_summary.json` | `R2_full` and its fold SD, the resolution gate, `N_1`, the bracket block (`N_lo`, `N_up`, the fold-mean `N_lo_mean` and the ceiling), the collinearity summary and a `timing` block |
| `<name>_pairwise_Hstat.csv` | candidate interacting pairs, ranked by H-statistic |
| `<name>_threeway_Hstat.csv` | the same for triples |
| `<name>_correlation.csv` | the feature correlation matrix |
| `<name>_bracket.png`, `<name>_correlation.png`, `<name>_interactions.png` | the figures, unless `--no-figures` |

Two options add files:

- `--perf` adds `<name>_pairwise_performance.csv` and `<name>_threeway_performance.csv`.
- `--detection-floor` adds `<name>_detection_floor.csv`.

The summaries of the two `--features` examples above are saved in
[`examples/expected/`](https://github.com/garrettameek/ordecomp/blob/main/examples/expected/).

Python:

```python
from ordecomp import nonadditivity_bracket, result_summary

result = nonadditivity_bracket(X, y)   # X: pandas DataFrame
result.N_lo, result.N_up               # the bracket, as fractions
result.N_lo > 0                        # is nonadditivity detected?
result.N_lo_mean                       # the fold-mean lower bound, reported beside it
result.N_1                             # the depth-1 reading, signed
result.resolved                        # R2_full above twice its fold SD? (if not, do not quote N_1)
result_summary(result)                 # one flat row, fractions in percent
```

The end-to-end pipeline adds featurization, collinearity diagnostics and named
interactions:

```python
from ordecomp import analyze

res = analyze(features=X, y=y, name="my_table")                     # a feature table
res = analyze(df["smiles"].tolist(), df["pIC50"].values, name="my_target")  # SMILES
res.summary()["bracket"]          # N_lo_pct, N_up_pct, N_lo_mean_pct, significant, ...
res.collinearity.vif              # per-feature VIF
res.interactions.pairwise.head()  # candidate pairs by H-statistic
```

See the [usage guide](https://ordecomp.readthedocs.io/en/latest/usage.html) for
parallelism (`n_jobs`), scaffold-aware folds and feature-set options.

## Speed and the optional steps

The default run does three things:

1. **The bracket.** On every cross-validation fold it fits the depth-1 arm, the full
   model and the full model's additive projection (5 folds × 2 repeats).
2. **A second bracket on fewer features**, when some features are strongly correlated. It
   groups the correlated features, keeps one from each group and repeats step 1.
3. **A ranking of candidate interacting pairs** by H-statistic.

At the converged default schedule the two `--features` examples above took 45 and 102
seconds on one worker of a two-core machine. Cost depends on the data as well as on its
size, so measure before a large run.

| flag | analysis |
|------|----------|
| `--perf` | held-out ΔR² per interaction |
| `--ebm` | EBM/GA2M cross-check (needs `pip install "ordecomp[ebm]"`) |
| `--detection-floor` | detection floor of `N_1` (about 20 extra runs of the two arms, on synthetic data) |
| `--ladder-depth K`, `--null` | fits at intermediate depths (the within-family ladder) and their additive-null p-values |
| `--full` | `--perf`, `--ebm` and `--null` |
| `--no-interactions`, `--no-bracket` | turn off the H-statistic ranking or the projection |

Before a large run, add `--timing-test`. It fits a small sample of every enabled step
on your data and your machine, under the thread budget a worker will get with your
`--jobs`, prints an estimate per step and a total, and exits without running the
analysis. A normal run prints the same estimates before it starts, and writes a
`timing` block into the summary JSON: what each step took beside what was estimated
for it. Use `--jobs -1` to parallelize. Results do not depend on it. The
documentation's *Runtime and the timing test* page has the measured fold times and what
does and does not make a run faster.

## How it works

Write `f(x) = E[y | x]` and `f_add` for its additive part, the closest sum of
one-feature functions under the distribution of the features. The method page and the
paper write this part as f with a subscript ∥. The nonadditive fraction
is `N* = Var(f − f_add) / Var(f)`. No additive model predicts more than `Var(f_add)`, so
one minus the best additive held-out R² (over a noise ceiling) bounds `N*` from above.
The full model's held-out gain over its own additive projection, less a completeness
term bounded from the projection's residual, bounds it from below. Both bounds use only
held-out predictions, so they hold under feature dependence and at any level of
training. See [Method](https://ordecomp.readthedocs.io/en/latest/method.html) for the
derivation, the settings and the symbols.

## Caveats worth reading

- **Basis and response scale are part of the answer.** A rotation that mixes features
  can move signal between the additive and nonadditive parts. A strictly monotone
  *re-encoding* of a single feature cannot. A monotone *transform* of the response can.
  Report the bracket as a property of the basis and scale you measured in, and never
  compare readings across feature sets of different size without a matched-dimension
  control.
- **A small lower bound is not evidence of additivity.** The lower bound is conservative and
  loses power at small `n`. Read `N_lo = 0` as "not detected at this sample size".
  `N_up` says how much nonadditive signal the data cannot rule out.
- **The bracket can be wide.** At a ceiling of 1, a dataset with a weak full model gets
  a wide bracket. A measured noise ceiling (`--noise-ceiling`) narrows it from above.
- **The bracket does not separate interaction orders.** It bounds everything beyond
  main effects together.

## Exporting interactions to your model

`select_interaction_pairs` ranks the pairwise interactions that most improve held-out
prediction and returns them as plain `(feature_a, feature_b)` tuples on your named
feature matrix. That list drops into scikit-learn (explicit product features),
EBM/GA²M (`interactions=`), statsmodels (`a:b` terms), or XGBoost
(`interaction_constraints=`).

```python
from ordecomp import select_interaction_pairs

pairs = select_interaction_pairs(X, y, n_top=5, min_delta=0.0)
# -> [('NumAromaticRings', 'FractionCSP3'), ('BertzCT', 'BalabanJ'), ...]   (illustrative)
```

`select_interaction_triples` returns third-order interactions the same way, as
`(feature_a, feature_b, feature_c)` tuples ranked by their held-out gain over their own
three pairs.

Full, runnable examples for each downstream model are in the
[exporting guide](https://ordecomp.readthedocs.io/en/latest/exporting.html) and
`examples/export_interactions.py`.

## License

MIT. See `LICENSE`.
