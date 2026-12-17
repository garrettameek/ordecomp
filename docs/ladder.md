# The within-family ladder (optional)

The default run fits two arms, a depth-1 arm and a full model, and reports the
bracket. `max_ladder_depth=K` with `K >= 2` adds rungs at depth 2 to `K`. The extra rungs are
optional. The tabular-regression paper does not use them, and they do not change the
bracket, which rests
on the depth-1 arm, the full model and the projection alone.

## What the ladder reports

Write $R^2(\text{depth } k)$ for the held-out $R^2$ of the rung of depth $k$ and
$R^2_{\text{full}}$ for that of the full model. With rungs at depth $1, \ldots, K$, the
result carries the differences between successive rungs,

$$
\hat{D}_k = R^2(\text{depth } k) - R^2(\text{depth } k{-}1), \qquad
\hat{D}_{>K} = R^2_{\text{full}} - R^2(\text{depth } K),
$$ (eq-dhat)

with $\hat{D}_1 = R^2(\text{depth } 1)$, and `D_share` $= \hat{D}_k / R^2_{\text{full}}$. A gradient-boosted
ensemble of depth-$k$ trees represents interactions of order at most $k$ (Friedman,
2001; Friedman & Popescu, 2008), so each rung is a model restricted to that order.

**These are readings of one model family, not per-order shares of the nonadditive
share $N^*$ ([Method](method.md#the-estimand)).** A rung
difference mixes the order a rung adds with how well each rung fits. A shallow rung
that under-fits leaves signal for the next rung to pick up, so rung differences are
biased estimates of the variance at order $k$. Part of a depth-2 rung's gain can be
within reach of an additive model, so that gain is not by itself evidence of pairwise
structure. The tabular-regression paper makes no per-order claim from the ladder, and
neither should a report built on this package.

## Running it

```bash
ordecomp table.csv --features --y-col y --ladder-depth 3
```

`--ladder-depth K` adds the rungs up to depth `K` (default 1: no ladder). The summary's
`D`, `D_std` and `D_share_of_explained` blocks then carry one entry per rung. With the
default they hold only `D1`, the depth-1 rung's $R^2$, and `D_higher`, the full model's
gain over it. The run also writes two more figures, `<name>_rung_differences.png` and
`<name>_ladder.png`.

```python
from ordecomp import depth_ladder

result = depth_ladder(X, y, max_ladder_depth=3, bracket=True)
result.as_frame()   # D1, D2, D3, D_higher with fold error bars
result.D_share      # each over R2_full
result.bracket      # the same run's BracketResult: N_lo, N_up, N_1
```

`depth_ladder` returns a `LadderResult`. Its `.bracket` is the `BracketResult` that
`nonadditivity_bracket` returns for the same two arms. Its own defaults (`max_ladder_depth=3`, `bracket=False`) are kept as they are because other code calls them
([Public API & stability](stability.md)), so pass `bracket=True` to get the bounds with
the ladder. For a `LadderResult`, `result_summary` adds `D*`, `share_D*`, `beyond_pairwise` (the gain above
depth 2 as a share of the gain above depth 1, in percent) and
`beyond_pairwise_resolved`, its resolution gate.

## Null calibration of the rung differences

`--null` gives a Monte Carlo $p$-value for each fitted rung difference. It refits the rungs
on simulated responses: the depth-1 fit plus permuted residuals, on the same feature
matrix.

It is needed because collinear features and finite samples can make a purely additive
response look as if it had pairwise or higher structure in the ladder. The null measures
how much.

`--n-null N` sets the number of replicates (default 25; the
$p$-value floor is 1/(N+1)). With `--ladder-depth 1` the only fitted difference is the
full model's gain over the depth-1 rung, and `--null` tests that one.

From Python the calls are `additive_null_calibration`, `pairwise_null_calibration`
(the null's mean function fitted at depth 2, for a reading beyond pairwise) and
`ladder_null_calibration`.

A rung difference that clears its null is above fold noise and collinearity. It is
still a within-family reading. For the per-dataset question of whether any
nonadditivity is detected, use the bracket's lower end, $N_{\text{lo}} > 0$, which needs
no null.

## Runtime

Each rung is one more boosting fit per fold, and the null refits every fit on every
replicate. The table is from the measurement described under
[Measured fold times](timing.md#measured-fold-times): one fold, one process, mean of
two folds per dataset.

```{include} _generated/ladder_fold_times.md
```

A fold at `--ladder-depth 3` cost 1.7 to 2.2 times the default fold. A null fold cost
0.42 to 1.15 of an observed fold of the same four rungs: a null response is additive by
construction, so its deeper rungs stop early. At the default of 25 replicates the null
is still the larger part of a ladder run. `--timing-test` times an observed fold and a
null fold on your data, so run it first.

## The order-k projection

`order_projection` and `fold_order_projection_scores` are the order-$k$ analog of the
bracket's additive projection. They project the full model onto functions of
interaction order at most $k$, and the bracket's algebra then gives a lower bound on
the variance beyond order $k$. The two names are public and their signatures will
not change ([Public API & stability](stability.md)), but they are **not validated for
publication**.

The order-$k$ lower bound is correct but weak at the sample sizes tested. The one check
run so far (order 2, 2026-09-25) found `N_lo(2)` recovering about a quarter of planted
truth (0.041 against 0.208) at n = 3000, the full model being the cause. A small
`N_lo(2)` is not evidence that order-3 structure is absent. A completeness gate at
order 2 should use the out-of-fold leak that the returned callable carries
(`leak_oof`): the in-sample `leak` carries a capacity floor of about 0.012 on 3,000 rows.

Differences of brackets at successive orders are not per-order shares. The order-2
projection retains more of the full model's fitted noise than the order-1 projection
does, so its gain is larger for that reason alone.

## Tools that read the ladder

- `basis_ladder_sweep` and `structure_vs_descriptor_order`
  ([API reference](api.md#the-within-family-ladder-optional)) return `D2` and `D3`
  shares and `beyond_pairwise` beside `N_1`. Treat a correlation with those columns as
  exploratory.
- `sample_size_curve`, `attenuation_surface` and `matched_dimension_sweep` take
  `max_ladder_depth` and default to 3, so their rows also carry the ladder columns. They are
  read through `N_1`. Pass `max_ladder_depth=1` to fit only the two arms.
- `ordecomp.plots.plot_rung_differences`, `plot_ladder` and `plot_panel` draw the rung
  differences. `save_all` writes the first two only when the ladder was run.
