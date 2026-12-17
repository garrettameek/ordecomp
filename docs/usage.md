# Usage

## Command line

```bash
ordecomp data.csv --smiles-col smiles --y-col pIC50 --out results/
ordecomp table.csv --features --y-col y --out results/
```

The default run fits, under 5-fold cross-validation repeated twice, three models on each
fold:

- the depth-1 arm
- the full model
- the full model's additive projection

It reports the bracket $[N_{\text{lo}}, N_{\text{up}}]$, with the fold-mean lower bound
$N_{\text{lo,mean}}$ and the depth-1 reading $N_1$ beside it.

The output directory receives:

- a JSON summary
- the $H$-statistic interaction tables
- the correlation matrix
- figures: the bracket, the correlation matrix and the top interactions

The summary leads with `R2_full`, `resolved`, `N_1_pct` and a `bracket` block. The block
holds:

- `N_lo_pct` and `N_up_pct`: the bracket's ends
- `significant`: whether the lower end is above zero
- `N_lo_mean_pct` and `N_up_mean_pct`: the fold-mean bounds
- `noise_ceiling` and `confidence_level`

The collinearity diagnostics and the de-correlated re-estimate follow. So does the
assay-noise $R^2$ ceiling, when a noise level is available.

Common flags:

```{list-table}
:header-rows: 1

* - Flag
  - What it does
* - `--features`
  - treat the CSV as a precomputed feature matrix: no RDKit, and results do not
    depend on the RDKit version
* - `--noise-ceiling F`
  - the bracket's noise ceiling $R^2_{\text{ceiling}}$, an upper bound on the
    explainable fraction of variance (default 1, always valid). The assay-noise ceiling
    in the summary is a point estimate and is not applied to the bracket
* - `--nn-sigma` (opt-in)
  - with no replicates, estimate the noise σ from the feature matrix by
    nearest-neighbor response differences. A point estimate of the ceiling, biased
    low; reported beside the bracket, never applied to it
* - `--no-bracket`
  - skip the additive projection (no bounds, only $N_1$)
* - `--descriptor-set {common,full}`
  - curated ~20 descriptors (default) or all RDKit 2D descriptors
* - `--fingerprint` / `--fp-bits N`
  - append a folded Morgan block, `N` bits
* - `--jobs -1`
  - parallel workers for the CV fits and the interaction scan. Results do not
    depend on it
* - `--timing-test`
  - estimate every enabled step's runtime on this data and machine, and exit
    without running the analysis ([Runtime and the timing test](timing.md))
* - `--no-interactions`
  - skip the $H$-statistic ranking
* - `--perf`, `--ebm` (opt-in)
  - the interaction ranking by ΔR², the gain in held-out $R^2$ from allowing an
    interaction, and the EBM/GA²M cross-check
* - `--exhaustive-triples`
  - with `--perf`, scan every triple, not just a weak-heredity pool
* - `--detection-floor` (opt-in)
  - simulate the detection floor of $N_1$: the smallest planted fraction it
    distinguishes from zero at this dataset's `n`, `p` and R² (planted order-2
    signal). About 20 extra runs of the two arms, on synthetic data
* - `--ladder-depth K`, `--null` (opt-in)
  - fits at intermediate depths and their additive-null $p$-values; see
    [The within-family ladder](ladder.md)
* - `--full`
  - `--perf`, `--ebm` and `--null` together
```

The run prints a caution when the lower bound is not significant
($N_{\text{lo}} = 0$): nonadditivity was not detected at this sample size, which is
not evidence that the response is additive. It prints another when the dataset is not
resolved: the bracket is still valid there but wide, and $N_1$ should not be quoted.

## Reading a result

The shipped example `examples/data/crop_yield.csv` is a small synthetic table. Its
generator builds in one interaction, a product term in rainfall and fertilizer, which is
21% of the signal's variance. That is the value the bracket should hold.

```bash
ordecomp examples/data/crop_yield.csv --features --y-col yield_t_ha --out results/
```

```{image} images/reading_bracket.png
:alt: The bracket of the crop_yield example on a percent axis. The lower end and the upper end are marked as brackets, and the fold-mean lower bound and the depth-1 reading are marked between them.
:class: only-light
:width: 800px
:align: center
```

```{image} images/dark_reading_bracket.png
:alt: The bracket of the crop_yield example on a percent axis. The lower end and the upper end are marked as brackets, and the fold-mean lower bound and the depth-1 reading are marked between them.
:class: only-dark
:width: 800px
:align: center
```

The four numbers of the default run on `crop_yield.csv`, from
`examples/expected/crop_yield_summary.json`.

The full model's held-out $R^2$ is 0.83 and the dataset is resolved. The bracket holds
the true share. Each number licenses a different statement:

```{list-table}
:header-rows: 1

* - In the summary
  - What it tells you
* - `N_lo_pct` above zero
  - Nonadditivity is detected. The lower end is a corrected one-sided test of the
    held-out gain, and `significant` is true. The lower end of the example is 9.9%.
* - `N_lo_pct` of zero
  - Nonadditivity was not detected at this sample size. That is not evidence that the
    response is additive.
* - `N_up_pct`
  - How much nonadditive signal the data cannot rule out. The upper end of the example
    is 33.6%. A noise ceiling you can defend lowers it
    ([Method](method.md#the-noise-ceiling)).
* - `N_lo_mean_pct`
  - The lower bound without its confidence margin. It is the more powerful reading, but
    it holds only in expectation. The fold-mean lower bound of the example is 13.0%.
* - `N_1_pct`
  - The depth-1 reading, from the two arms' held-out scores. It is signed and not
    calibrated, and it is not a point estimate inside the bracket. Quote it only when
    `resolved` is true. The depth-1 reading of the example is 20.9%.
```

## Python

```python
import pandas as pd
from ordecomp import nonadditivity_bracket, result_summary

df = pd.read_csv("table.csv")
X, y = df.drop(columns="y"), df["y"].values

result = nonadditivity_bracket(X, y)   # three fits per fold, 5 folds x 2 repeats
result.N_lo, result.N_up               # the bracket (fractions)
result.N_lo > 0                        # the lower bound is significant
result.N_lo_mean                       # the fold-mean lower bound, reported beside it
result.N_1                             # the depth-1 reading, signed
result.resolved                        # R2_full above twice its fold SD? if not, do not quote N_1
result_summary(result)                    # one flat row, fractions in percent
```

`nonadditivity_bracket(X, y, noise_ceiling=F)` scales both bounds by a ceiling you can
defend as an upper bound on the explainable fraction. It equals
`depth_ladder(X, y, max_ladder_depth=1, bracket=True).bracket`, number for number.
`depth_ladder` is the general entry point. It returns a `LadderResult`, and its other arguments add the
optional fits described under [The within-family ladder](ladder.md) and
[Constrained additive readings](#constrained-additive-readings).

The end-to-end pipeline adds featurization, collinearity and interaction naming:

```python
from ordecomp import analyze

res = analyze(df["smiles"].tolist(), df["pIC50"].values, name="my_target")
res.summary()["bracket"]         # N_lo_pct, N_up_pct, N_lo_mean_pct, significant, ...
res.summary()["N_1_pct"]         # the depth-1 reading, in percent
res.collinearity.vif             # per-feature variance-inflation factors
res.interactions.pairwise.head() # candidate pairs by H-statistic
res.fast.pairwise.head()         # candidate pairs by the FAST residual screen (Lou et al. 2013)
# with analyze(..., run_perf=True), also (res.perf is None otherwise):
# res.perf.pairwise.head()       # candidate pairs by held-out ΔR²
```

`analyze(features=X, y=y)` runs the same pipeline on any named feature matrix.

```{note}
Two things to do to a feature table before a run, as the tabular-regression paper does for
its corpus. Encode categorical columns, for example one-hot: a column with no numeric
value is dropped with a warning, and the bracket is a property of the basis it is
measured in. Drop copied records, meaning rows whose features and response are both
identical: copies that fall in different folds put test rows in the training set. Rows
that repeat the features with different responses are replicates and should stay.
```

## Scaffold-aware validation

By default the folds are repeated random K-fold. To guard against near-duplicate
analogs leaking between train and test folds, pass your own splits, for example
Bemis–Murcko scaffold-grouped folds. The shipped `examples/data/example_scaffolds.csv`
has six scaffolds, enough for five scaffold-grouped folds, so the recipe runs as written
(`example_series.csv` and `example_features.csv` have one scaffold each, so they cannot be
split this way):

```python
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupKFold
from ordecomp import nonadditivity_bracket

df = pd.read_csv("examples/data/example_scaffolds.csv")
X, y = df.drop(columns=["smiles", "pIC50"]), df["pIC50"].values
smiles = df["smiles"].tolist()   # with your own data: the SMILES you featurized, in the row order of X

scaffolds = [
    MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s), includeChirality=False)
    for s in smiles
]
my_scaffold_folds = list(GroupKFold(n_splits=5).split(X, y, groups=scaffolds))

result = nonadditivity_bracket(X, y, splits=my_scaffold_folds)
```

```{note}
Scaffold splitting lowers the full model's held-out $R^2$, $R^2_{\text{full}}$. Check `result.resolved` before reading
$N_1$ from a scaffold split: when $R^2_{\text{full}}$ does not clear twice its
fold-to-fold standard deviation, $N_1$ is a ratio of fold noise and should not be
quoted. The bracket stays valid there and is wide.
```

## Constrained additive readings

A depth-1 tree is additive only because of its single split. Setting
`constrained_additive=True` also fits a full-depth ensemble restricted to one feature per tree,
which keeps the model additive while letting each main effect use the full depth
budget:

```python
from ordecomp import depth_ladder

result = depth_ladder(X, y, max_ladder_depth=1, constrained_additive=True)
result.bracket.N_1         # from the depth-1 arm
result.N_constrained       # from the interaction-constrained full-depth model
result.N_additive_range   # (min, max) of the two: a specification range, NOT the held-out bracket
```

The two fixed specifications fail in opposite directions. Single-feature trees at the
full depth are 256-leaf step functions per feature, and boosting them overfits smooth
main effects, so `N_constrained` reads high. The depth-1 arm reads low wherever a main effect is
sharp. `constrained_depths` fits the constrained additive model at several depths and lets each
fold pick the depth that scored best on its own internal validation split:

```python
result = depth_ladder(X, y, max_ladder_depth=1, constrained_depths=(1, 2, 3, 4))
result.N_best                     # against the selected additive model
result.additive_best_depth        # the depth the folds chose most often
result.constrained_by_depth   # held-out R2 of the constrained additive model at every depth
```

These are readings of the best additive fit in hand, not bounds. For bounds, use the bracket,
whose upper end already rests on the better of two additive fits.

## Parallelism

The CV fits and the exhaustive interaction scan run independently across units of
work. Pass `n_jobs` (`-1` = all cores) to spread them
across CPUs: `analyze(..., n_jobs=-1)`, `nonadditivity_bracket(X, y, n_jobs=-1)`, or
`ordecomp data.csv ... --jobs -1`.

Results are identical to the serial run for any `n_jobs`. Every fit's seed is fixed by
its own run and fold, so neither the worker count nor the order the tasks run in can
change a number.

The unit of parallel work is one fit of one CV fold: the depth-1 arm, or the full
model with its additive projection. The two can differ severalfold in cost, so the
slowest are started first. A run's wall time cannot fall below its single longest
task. When many runs go back to back (synthetic draws,
subsamples, feature sets), put them in one pool:

```python
from ordecomp import depth_ladders

results = depth_ladders(
    [dict(X=X_a, y=y_a, max_ladder_depth=1, bracket=True, random_state=0),
     dict(X=X_b, y=y_b, max_ladder_depth=1, bracket=True, random_state=1)],
    n_jobs=-1)          # each entry takes depth_ladder's arguments
```

Each result is identical to the one its own `depth_ladder` call returns, so the
bounds of each are on its `.bracket`.

```{note}
At the default schedule one fit takes seconds to minutes, so starting the worker
processes (a few seconds, once) is negligible and `n_jobs=-1` pays on anything
larger than a toy problem. Threads inside a single fit do not substitute for it:
on a few thousand rows a fit gains little from extra threads, so a serial run
leaves most of a multi-core machine idle. The H-statistic ranking is the
exception. Its cost is prediction over anchor and background grids, which
scikit-learn threads across every core, and it runs in the main process. There is
no GPU path: the estimator is a CPU gradient booster, and at these sizes a
boosting iteration takes on the order of a millisecond
([Runtime and the timing test](timing.md#what-makes-a-run-faster)).
```

## Runtime

At the default schedule a run takes from under a minute to hours. Before a large run,
add `--timing-test`: it fits a small sample of every enabled step on your data and
machine, prints an estimate per step and a total, and exits.
[Runtime and the timing test](timing.md) has the measured costs, what the test times,
how close it gets, and what does and does not make a run faster.

## Feature sets

```{list-table}
:header-rows: 1

* - Option
  - What it does
* - `descriptor_set="common"`
  - ~20 interpretable 2D descriptors (default; used for naming interactions)
* - `descriptor_set="full"`
  - all RDKit 2D descriptors
* - `descriptor_set="none"`
  - no descriptors (use with `include_fingerprint=True` for a fingerprint-only run)
* - `include_fingerprint=True`
  - append a folded Morgan/ECFP block
```

```{warning}
Every held-out reading depends on how many features are in the matrix, not just which
ones (see [Method](method.md#feature-count)). Do **not** compare brackets or $N_1$
between a 20-descriptor run and a 200-descriptor or fingerprint run directly. Use the
matched-dimension controls in [Validation](validation.md#comparing-descriptor-bases-fairly)
instead.
```
