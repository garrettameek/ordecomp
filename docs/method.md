# Method

`ordecomp` bounds the share of the predictable signal that no additive model can
represent. It reports that share as a held-out bracket,
$[N_{\text{lo}}, N_{\text{up}}]$, and states two further readings beside it: the
fold-mean lower bound $N_{\text{lo,mean}}$ and the depth-1 reading $N_1$.

This page defines each quantity as the code computes it and says what it can and cannot
resolve. The derivations and the validation are in *Bounding nonadditivity in tabular regression* and its SI.

The code is in `ordecomp.bracket`, which runs the analysis and holds the returned
object, and the modules it draws on: `ordecomp.boosting` (the models), `ordecomp.folds`
(the fits of one fold), `ordecomp.projection` (the projection and the confidence bound)
and `ordecomp.result` (the scores of one model and the summary row). The optional
ladder is in `ordecomp.ladder`.

Throughout, $y$ is the response, $\mathbf{x}$ the feature vector, $n$ the number of rows
and $p$ the number of features. $R^2$ is always held out. On each test fold it is

$$
R^2 = 1 - \frac{\text{mean squared error on the fold}}{\text{variance of } y \text{ on the fold}},
$$

and the value reported is the mean over the folds.

## Symbols and where they live in the code

```{list-table}
:header-rows: 1

* - Symbol
  - Meaning
  - In code
* - $N^*$
  - the estimand: the nonadditive share of the predictable variance
  - not computed; bounded
* - $R^2_{\text{full}}$
  - held-out $R^2$ of the full model (depth 8)
  - `result.R2_full`; summary `R2_full`
* - $R^2_1$
  - held-out $R^2$ of the depth-1 arm, the additive arm of single-split trees
  - `result.R2_1`; summary `R2_1`
* - $R^2_{\text{ceiling}}$
  - noise ceiling, an upper bound on the explainable fraction of variance
  - `noise_ceiling` argument and field; `--noise-ceiling` on the command line
* - $A_{\text{lo}}$
  - best additive held-out $R^2$ in hand, at a nominal one-sided confidence level
  - `result.A_lo`; fold-mean version `A_lo_mean`
* - $N_{\text{up}}$
  - the bracket's upper end: the upper bound, holding per dataset at that level
  - `result.N_up`; fold-mean version `N_up_mean`
* - $N_{\text{lo}}$
  - the bracket's lower end: the lower bound at the same one-sided level; $> 0$ is
    the significance test
  - `result.N_lo`; fold-mean version `N_lo_mean`
* - $N_{\text{lo,mean}}$
  - the fold-mean lower bound, which holds in expectation; reported beside the bracket
  - `result.N_lo_mean`
* - $\Delta$
  - completeness slack subtracted from the lower bound
  - `result.bracket_slack`, as a share of $\operatorname{Var}(y)$
* - $N_1$
  - the depth-1 reading, $1 - R^2_1 / R^2_{\text{full}}$, signed
  - `result.N_1`; summary `N_1`
```

`result` is the object `nonadditivity_bracket` returns. `result_summary` reports the
fractions in percent and the $R^2$ values as they are.

## The estimand

Write $f(\mathbf{x}) = \mathbb{E}[y \mid \mathbf{x}]$ for the part of the response the
features can predict. Its additive part $f_{\parallel}$ is the closest function to $f$
that is a sum of one-feature functions, in mean square under the distribution of the
features. The remainder $f_{\perp} = f - f_{\parallel}$ is what no additive model can
represent, and

$$
N^* = \operatorname{Var}(f_{\perp}) / \operatorname{Var}(f)
$$ (eq-nstar)

is the share of the predictable signal an additive model must miss.

$N^*$ is fixed by three things together: the regression function $f$, the dependence
among the features, and the feature basis. See
[What the bracket can and cannot resolve](#what-the-bracket-can-and-cannot-resolve).

## The two arms

```{image} images/method_bracket.png
:alt: Two fitted models to one bracket. The full model and the depth-1 arm are fit on the same folds, and the full model is projected onto an additive learner. The full model's held-out gain over its projection gives the lower end. The better of the two additive fits gives the upper end.
:class: only-light
:width: 800px
:align: center
```

```{image} images/dark_method_bracket.png
:alt: Two fitted models to one bracket. The full model and the depth-1 arm are fit on the same folds, and the full model is projected onto an additive learner. The full model's held-out gain over its projection gives the lower end. The better of the two additive fits gives the upper end.
:class: only-dark
:width: 800px
:align: center
```

How two fitted models give the bracket. The positions on the bar are illustrative.

Both bounds come from two gradient-boosted ensembles fit under the same
cross-validation (5 folds, repeated 2 times, by default).

- The **depth-1 arm** uses trees with a single split, so it is additive by
  construction.
- The **full model** uses trees of depth 8 (`full_depth=8`) and can represent
  interactions up to that order.

Both are scikit-learn `HistGradientBoostingRegressor` models with shared settings and
early stopping. The one per-arm setting is the learning rate: 0.1 for the depth-1 arm
and 0.02 for the full model, because stumps need many more boosting iterations and
reach the same held-out $R^2$ at the faster rate
([Estimator settings](#estimator-settings)).

**The resolution gate.** A dataset is *resolved* when $R^2_{\text{full}}$ exceeds twice
its fold-to-fold standard deviation (`result.resolved`, summary `resolved`). Below
that the full model's score is not distinguishable from zero at the precision of the
folds. The bracket is still reported there: both of its ends are scaled by
$R^2_{\text{ceiling}}$ and not by $R^2_{\text{full}}$, so they stay valid whatever the
full model achieves, and the bracket is simply wide. $N_1$ divides by
$R^2_{\text{full}}$ and is not quoted for a dataset that is not resolved.

## The bracket

`nonadditivity_bracket(X, y)` fits the two arms and, on every fold, the full model's
additive projection. It is `depth_ladder(X, y, max_ladder_depth=1, bracket=True).bracket`,
number for number. The reported bracket is $[N_{\text{lo}}, N_{\text{up}}]$. Both
ends are scaled by a noise ceiling $R^2_{\text{ceiling}} \ge R^2_{\max}$, where
$R^2_{\max} = \operatorname{Var}(f) / \operatorname{Var}(y)$ is the explainable fraction
of the response variance. The default ceiling is 1, which is always valid.

### Upper bound

No additive function predicts more than $\operatorname{Var}(f_{\parallel})$, so the
expected held-out $R^2$ of any fitted additive model is at most
$R^2_{\max}(1 - N^*)$. The argument needs the additive model to be chosen without the
rows it is scored on. Two such fits are in hand: the depth-1 arm, and the full model's
additive projection fitted on the rows outside the test fold (below). For each,
`ordecomp` takes a one-sided nominal lower confidence bound on its expected held-out
$R^2$. With $J$ fold scores of mean
$\bar{s}$ and sample variance $s^2$, and $n_{\text{test}}/n_{\text{train}}$ the ratio of
held-out to training rows in a fold, the bound is

$$
\mathrm{LCB} = \bar{s} - t_{0.95,\,J-1}\,\sqrt{(1/J + n_{\text{test}}/n_{\text{train}})\,s^2},
$$ (eq-lcb)

where $t_{0.95,\,J-1}$ is the Student $t$ quantile with $J - 1$ degrees of freedom and
the square root is the Nadeau–Bengio corrected standard error (`cv_mean_lcb`).
$A_{\text{lo}}$ is the larger of the two bounds, and

$$
N_{\text{up}} = 1 - A_{\text{lo}} / R^2_{\text{ceiling}} \ge N^*
$$ (eq-nup)

holds for each dataset at that nominal level (`BRACKET_CONFIDENCE`, 0.95). A negative
$A_{\text{lo}}$ would put the bound above one, and it is then set to one. A better
additive learner can only lower $N_{\text{up}}$. Without the margin the bound holds only
on average: a fold mean can exceed its expectation on a given dataset. That fold-mean
version is `N_up_mean`. `N_up_conf(level)` gives the bound at another level, and at
level 0.5 it equals `N_up_mean`.

The projection is fitted twice in every fold. The one behind $N_{\text{up}}$ sees only
the rows outside the test fold, and its held-out $R^2$ is `r2_projection_train_rows`. The
one behind $N_{\text{lo}}$ is fitted on every row ([Lower bound](#lower-bound)). A
projection that has seen the test rows' features follows the full model more closely on
those rows than it would on new rows, so its score there is not that of an additive
function chosen in advance, and it would put $N_{\text{up}}$ too low. Through 0.16.0 one
projection, fitted on every row, served both ends
([Behavior changed after 0.16.0](stability.md#behavior-changed-after-0160)).

### Lower bound

Write $\hat{f}$ for the fitted full model and $\tilde{f}$ for its additive projection.
The projection regresses the full model's predictions on a flexible additive learner of
the features alone: a spline additive model on quantile-mapped features plus
single-feature trees on its residual. It reads the features only, never $y$.

The held-out gain of $\hat{f}$ over $\tilde{f}$ is the drop in held-out mean squared
error, $\mathrm{MSE}(\tilde{f}) - \mathrm{MSE}(\hat{f})$. It can exceed the nonadditive
variance only through additive structure the fitted projection missed, so `ordecomp`
subtracts a computed allowance for that, the completeness slack

$$
\Delta = 2\,\sqrt{\operatorname{Var}(\tilde{q})}\,
\sqrt{\operatorname{Var}(y)\,\max\bigl(R^2_{\text{ceiling}} - R^2(\tilde{f}),\, 0\bigr)} .
$$ (eq-slack)

Here $\tilde{q}$ is the leak fit, one more additive fit to the residual
$\hat{f} - \tilde{f}$, and $R^2(\tilde{f})$ is the projection's held-out $R^2$. The
lower end of the bracket is

$$
N_{\text{lo}} = \frac{\mathrm{LCB}\bigl[\mathrm{MSE}(\tilde{f}) - \mathrm{MSE}(\hat{f}) - \Delta\bigr]}
{\operatorname{Var}(y)\,R^2_{\text{ceiling}}} \le N^*,
$$ (eq-nlo)

floored at zero, where $\mathrm{LCB}$ is the bound of {eq}`eq-lcb` applied to the
per-fold values of the gain less the slack. The derivation can be found in the companion publication *Bounding nonadditivity in tabular regression* and its SI.
Under-training or a weak full model only lowers $N_{\text{lo}}$, so the bound holds at
any level of training, and longer training tightens the bracket rather than moving it.

The projection folds up to three further spline passes into itself while the leak
exceeds $10^{-3}$, and a fold whose leak exceeds `LEAK_WARNING_THRESHOLD` (0.01) raises a warning,
since the slack on that fold is large.

For the lower bound the projection is fitted on every row, test fold included. The gain
is read on the test rows, so the projection has to capture the additive part of the full
model there, and a fit that follows the full model more closely on those rows can only
make the gain smaller.

The passes are fitted by `ordecomp.additive_projection`. In outline, with `X` the rows
the projection is fitted on (every row of the dataset for the lower bound, the rows
outside the test fold for the upper bound) and the constants of `ordecomp.projection`
under their own names:

```text
target = full_model.predict(X)             # the full model's own predictions
spline = spline_gam(X, target)             # first pass
trees  = one_feature_trees(X, target - spline(X))    # second pass
parts  = [spline, trees]
resid  = target - spline(X) - trees(X)     # what the projection has not reached
for k in range(PROJECTION_MAX_EXTRA_PASSES + 1):
    q_tilde = spline_gam(X, resid)         # the leak fit
    leak    = R2(resid, q_tilde(X))        # share of resid that is still additive
    if leak <= LEAK_STOP_THRESHOLD or k == PROJECTION_MAX_EXTRA_PASSES:
        break                              # q_tilde stays a check, outside the projection
    parts.append(q_tilde)                  # otherwise q_tilde becomes a further pass
    resid = resid - q_tilde(X)
projection(x) = sum(part(x) for part in parts)
```

Here `spline_gam` maps each feature to its empirical quantiles, expands it in cubic
B-splines and sums the columns by a ridge fit, and `one_feature_trees` is a boosted
ensemble of shallow trees that each split on one feature. The last `q_tilde` is the leak fit
$\tilde{q}$ of {eq}`eq-slack`, and it is never part of $\tilde{f}$.

The target and the pass limit only decide when the fitting stops. A fold can stop above
the target once the limit is reached. The additive content its leak fit finds then
enters $\Delta$ through $\operatorname{Var}(\tilde{q})$.

$N_{\text{lo}}$ is the lower end of the reported bracket. $N_{\text{lo}} > 0$ is the corrected one-sided
$t$ test of the gain, and a lower bound is *significant* when it holds.

Without the
margin, the fold mean $N_{\text{lo,mean}}$ can exceed $N^*$ on a given dataset by the
sampling error of the held-out gain. It is the more powerful reading and is reported
beside the bracket.

The
result keeps `leak_share_folds`, the per-fold additive content left in the residual,
so the slack and $N_{\text{lo}}$ can be recomputed at another ceiling
(`bracket_slack(leak_share, r2_projection, noise_ceiling)`).

### The levels are nominal

The Nadeau–Bengio correction was derived for independent random splits, and applied to
repeated cross-validation it is a heuristic. $A_{\text{lo}}$ is the larger of two bounds, so by the union
bound the nominal level of $N_{\text{up}}$ is at least 90%, and that of the two ends
together at least 85%. The evidence for coverage is empirical: the planted benchmark
and the Givens check of the companion paper SI ("Calibration on planted
ground truth" and "A rotated product: the Givens curve").

### The noise ceiling

`noise_ceiling` supplies $R^2_{\text{ceiling}}$. It must be an upper bound on the
explainable fraction, or the bracket is no longer a bracket. A ceiling at or below
$R^2_{\text{full}}$ is discarded (the full model already predicts more than it allows).

```{image} images/noise_ceiling.png
:alt: The response variance as one bar, drawn twice. At a ceiling of 1 the bar splits into the part the best additive fit explains and a remainder that may be nonadditive. With a defended ceiling, the part of the remainder beyond the ceiling is noise, and the upper end is read against the bar up to the ceiling.
:class: only-light
:width: 800px
:align: center
```

```{image} images/dark_noise_ceiling.png
:alt: The response variance as one bar, drawn twice. At a ceiling of 1 the bar splits into the part the best additive fit explains and a remainder that may be nonadditive. With a defended ceiling, the part of the remainder beyond the ceiling is noise, and the upper end is read against the bar up to the ceiling.
:class: only-dark
:width: 800px
:align: center
```

What a ceiling below 1 removes. The positions are illustrative. The blue part is
$A_{\text{lo}}$, and a lower ceiling lowers $N_{\text{up}}$ ({eq}`eq-nup`).

The assay-noise ceiling that `ordecomp.noise_ceiling` and the command line report is a
point estimate, not an upper bound, so the command line does not apply it to the
bracket. Pass `--noise-ceiling` (or `noise_ceiling=`) with a ceiling you can defend as an upper
bound, for example the conservative end of a replicate-based estimate.

The companion
paper builds a noise ceiling where a dataset has exact repeated feature rows with different
responses (SI, "The noise ceiling"). That rule is in the paper's
benchmark code (insert link here), not in the ordecomp package.

## The depth-1 reading

Beside the bracket `ordecomp` reports one number per dataset,

$$
N_1 = 1 - R^2_1 / R^2_{\text{full}},
$$ (eq-n1)

the fraction of the full model's held-out $R^2$ that the depth-1 arm does not reach.
$N_1$ is not calibrated to $N^*$ and is not a point inside the bracket. It divides by
$R^2_{\text{full}}$ where the bracket divides by the ceiling, and it rests on one
additive learner. Its attenuation depends on the form of the interaction and on
$n$. No single correction factor exists, and `ordecomp` does not correct it.

$N_1$ is reported signed. It is negative when the full model scores below the depth-1
arm, which is what planted additive truth produces at finite $n$. A negative $N_1$
reads as nonadditivity below detection, and clipping it would bias additive datasets
upward. For both reasons $N_1$ can lie outside the bracket.

## Estimator settings

Each arm is a `HistGradientBoostingRegressor` with `max_depth` fixed, and
`max_leaf_nodes` left unset so that depth alone bounds the interaction order.

The
shared schedule is learning rate 0.02 (0.1 for the depth-1 arm), early stopping with
patience 2000 on a 15% validation split, the model kept at its best validation
iteration, and L2 regularization 1.0.

The iteration cap (1000000) is a ceiling that
early stopping is meant to reach first: a depth-1 arm can need hundreds of thousands
of iterations. A fit that does reach the cap raises `ordecomp.ConvergenceCapWarning`.
`result_summary` records three counts:

- `est_max_n_iter`: the most iterations any fit's loop ran
- `est_max_n_kept`: the most trees any fit kept
- `est_capped_folds`: how many folds reached the cap

Each schedule setting can be overridden with an environment variable
(`ORDECOMP_LEARNING_RATE`, `ORDECOMP_MAX_ITER`, `ORDECOMP_N_ITER_NO_CHANGE`,
`ORDECOMP_VALIDATION_FRACTION`, `ORDECOMP_L2_REGULARIZATION`, `ORDECOMP_ROLLBACK`, and
the three described below), and the schedule in use is recorded in every
`result_summary` row. The variables are read
once, in the calling process, when a run starts, and the resolved schedule travels with
every parallel task, so set them before the call that should use them.

**Per-depth learning rate.** `ORDECOMP_LEARNING_RATE_BY_DEPTH` gives individual depths
their own rate as comma-separated `depth:rate` pairs. Depths it does not name keep
`ORDECOMP_LEARNING_RATE`, and the mapping is recorded as `est_learning_rate_by_depth`.
The default is `1:0.1`: the depth-1 arm learns at rate 0.1 and every other fit at 0.02.
Set the variable to `none` for one rate on every fit.

**Standardized response.** With `ORDECOMP_STANDARDIZE_Y` (on by default), each model is
trained on `(y - mean) / sd`, where the mean and standard deviation are those of its
training fold. Its predictions are then converted back to the units of `y` with
`prediction * sd + mean` before they are scored. Early stopping
compares successive validation losses against scikit-learn's absolute `tol` = 1e-7 in
the loss's own units. $R^2$ and every comparison between arms are invariant to the map, and tree
structure is unchanged up to floating point. Recorded as `est_standardize_y`.

**Residual floor.** `ORDECOMP_RESIDUAL_FLOOR` (on by default at 0.001; needs the
standardized response) stops a fit once its validation $R^2$ is within the floor of 1,
that is, above 0.999 at the default. From there no further iteration can move held-out
$R^2$ by more than the floor. The rule matters on a nearly noise-free response (a
simulator output, say), where the loss would otherwise keep shrinking by tiny amounts
until the iteration cap. Set it to 0 to turn it off. Recorded as `est_residual_floor`.

### When a fit stops too early

The arms share one schedule but do not converge at the same speed. A depth-1 tree makes
a single split, so the depth-1 arm can need tens of thousands of iterations on a few
thousand samples, while the full model stops after a few hundred to a few thousand.

A depth-1 fit ended before it converged reads $R^2_1$ too low and $N_1$ too high. The
bracket is protected from this. $N_{\text{lo}}$ does not use the depth-1 arm. $A_{\text{lo}}$ is
the larger of $R^2_1$ and the projection's $R^2$, so a weak depth-1 arm can lower it
only as far as the projection. An under-trained full model also leaves both bounds
valid. It makes the bracket wider, not wrong.

Two settings end a fit, and both can end it early.

**The iteration cap** (`max_iter`, `ORDECOMP_MAX_ITER`) is announced:
a fit that uses every iteration it was allowed raises `ConvergenceCapWarning`,
`est_capped_folds` is above zero, and `est_max_n_iter` sits at the cap. Raise the cap and
rerun.

**Patience** (`n_iter_no_change`, `ORDECOMP_N_ITER_NO_CHANGE`) is the early stopping setting that goes unannounced. It ends a fit once the validation score has gone that many iterations
without improving. Notably, a slow fit's validation curve can flatten for a while and then
resume improving. Nothing warns about this, and the check is used to refit with a longer patience and compare:

```python
import os
from ordecomp import nonadditivity_bracket, result_summary

for patience in (100, 1000, 2000, 5000):
    os.environ["ORDECOMP_N_ITER_NO_CHANGE"] = str(patience)
    row = result_summary(nonadditivity_bracket(X, y))
    print(patience, round(row["N_1"], 1), round(row["N_lo_mean"], 1), round(row["N_up"], 1),
          row["est_max_n_iter"], row["est_capped_folds"])
```

If the readings keep moving as the patience grows, the schedule has not converged on your data yet.

A long patience has a cost at the other end. scikit-learn keeps every tree the loop
built, including the `n_iter_no_change` trees added after the best validation score,
and a deep model overfits that tail. `ordecomp` therefore keeps the model at its best
validation iteration (`ORDECOMP_ROLLBACK`, on by default, recorded as `est_rollback`),
which is what LightGBM's and XGBoost's early stopping report. `est_max_n_iter` is how
far the loop ran, `est_max_n_kept` how many trees the model kept, and the two differ
only when a rollback happened.

## What the bracket can and cannot resolve

### Basis dependence

$N^*$ is defined relative to the feature basis. A rotation of the features can turn an
interaction into main effects: after a 45° rotation a planted product is exactly additive,
with its variance unchanged
([Validation](validation.md#ground-truth-planted-interactions-and-exact-basis-rotation)
has the tools to reproduce this).

On the tabular-regression paper's corpus (SI, "Basis sensitivity") a
rotation of the numeric features moved the typical bracket end by a few points and the
brackets of a few datasets by tens of points, in either direction.

Re-encoding acts differently on a feature and on the response. A strictly monotone
re-encoding of a single feature leaves $N^*$ unchanged. A monotone transform of the
*response* does not: the log of a product is a sum.

Dependence among the features enters the same way. Where two interacting features are
themselves dependent, part of their product is representable by one-feature functions,
so $N^*$ falls with no change to the response. Report the bracket as a property of the
basis and the response scale you measured in.

### Interaction order

The bracket bounds everything beyond main effects together. It does not separate
pairwise from higher-order signal. Its upper end therefore also caps what a pairwise
model can leave unused, and its lower end says nothing about that. The optional
ladder's rung differences do not separate the orders either
([The within-family ladder](ladder.md)).

### The ceiling

$N_{\text{up}}$ charges every unexplained share of the variance to possible nonadditive
signal unless a ceiling says otherwise. At a ceiling of 1, a dataset with a weak full
model gets a wide bracket that says little. A measured noise ceiling or a better
additive model narrows a bracket from above.

### Statistical power

$N_{\text{lo,mean}}$ never overstates the nonadditive share in expectation, because it
counts only the nonadditive signal the full model predicts on held-out rows. It falls
furthest below the true share at small $n$ and where the full model fits the
nonadditive terms poorly. A small $N_{\text{lo,mean}}$, or an $N_{\text{lo}}$ of zero,
therefore means that nonadditivity was not detected at this sample size. It does not
mean the response is additive. $N_{\text{up}}$ says how much nonadditive signal the
data cannot rule out.

### Feature count

Every held-out reading loses power as the feature count grows at fixed $n$. Compare
readings across feature sets of different size only at a matched feature count
([Validation](validation.md#comparing-descriptor-bases-fairly)).

## Collinearity

Feature collinearity is reported in four ways:

- a signed correlation matrix
- per-feature variance-inflation factors
- a design-matrix condition number
- a hierarchical clustering of redundant features (absolute pairwise correlation
  $|\rho| \ge 0.9$ by default)

The analysis is then
re-run on one representative feature per correlation cluster (the de-correlated
re-estimate, on by default in `analyze`).

The bounds are defined under the features'
joint distribution and hold under any dependence between them. So collinearity cannot
manufacture nonadditivity in the bracket, as it can in an in-sample decomposition. It can cost
power, and it changes $N^*$ itself (see [Basis dependence](#basis-dependence)). The
de-correlated re-estimate shows how much the answer depends on the redundant features.

## Intermediate depths

`depth_ladder(..., max_ladder_depth=K)` with $K \ge 2$ also fits rungs at depth
$2, \ldots, K$. They are optional, they do not enter the bracket, and their differences
are readings of one model family, not per-order shares of $N^*$. They are described on
[The within-family ladder](ladder.md), with their null calibration and the order-$k$
projection.

## Naming interactions: by structure and by performance

The specific interactions behind a nonadditive signal can be named two complementary
ways. Neither is a variance decomposition, and neither is an input to the bracket.

- **By structure**, pairs and triples are ranked with Friedman's $H$-statistic,
  computed from centered partial-dependence functions of the unrestricted model
  (`h_statistic_ranking`); the tables report its square, $H^2$. The table also carries `Omega`, the variance of the pair's
  pure interaction part over $\operatorname{Var}(y)$. It is read off the fitted
  surface, in sample, so it describes the model and is not a held-out share.
- **By performance**, interactions are ranked by how much they change
  out-of-sample accuracy under interaction-constrained boosting
  (`performance_interaction_importance`). From an additive baseline, one pair
  of features $(i, j)$ is allowed to interact and the gain in held-out $R^2$,
  $\Delta R^2$, is recorded. For a triple
  $\{i, j, k\}$ the score is the pure three-way gain,
  $R^2(\text{allow } \{i,j,k\}) - R^2(\text{allow only its three pairs})$.

The two rankings need not agree, and the disagreement is informative. Partial
dependence averages over the marginal product distribution, so for collinear
features much of the surface lies where no data exist. That inflates collinear
near-duplicates and dilutes couplings on the data manifold. Read $\Delta R^2$ as the
statement about signal that improves held-out prediction and $H^2$ only as a description of the fitted surface's
shape.

Individual pairs are often not resolved from one another. Before naming a single
leading interaction, compare its $\Delta R^2$ with `delta_R2_std` and with the
runner-up, and consider re-running the scan at another `random_state`. When the
leaders overlap within their spread, report the family of leading interactions rather
than one ranked pair, and read named pairs as the interacting axes in *your* feature
set only, not as universal drivers.

## Limitations

- **The bracket can be wide.** Width comes from the ceiling (a weak full model at a
  ceiling of 1) and from power (a conservative lower bound at small $n$). A wide
  bracket is an honest statement that the data neither detect nonadditivity nor rule
  out a moderate share.
- **Basis and response scale are part of the answer.** Report the feature basis and
  the response scale with every bracket.
- **Regression.** The estimand is defined through $R^2$. The option for a 0/1 response
  is experimental ([Public API & stability](stability.md#experimental-a-01-response)).
- **The SMILES featurizations are ligand-only** (2D descriptors and fingerprints).
  Within a single-target series the receptor is fixed, so any interaction it induces
  among ligand features already appears in the activity data.
