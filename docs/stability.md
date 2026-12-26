# Public API & stability

`ordecomp` is a stand-alone library. Its **supported public names** are exactly
those exported in `ordecomp.__all__` (equivalently, everything importable as
`from ordecomp import ...`). Anything reached through a submodule path
(`ordecomp.bracket._foo`) or prefixed with `_` is private and may change
without notice.

## Versioning policy

`ordecomp` is pre-1.0 (`0.x`). We treat the version as:

- **patch** (`0.4.0 -> 0.4.1`): bug fixes, docs, internal refactors that do not
  change the public functions or what they return.
- **minor** (`0.4.x -> 0.5.0`): any change to a public signature, a return-object
  field, or a documented numeric convention, i.e. **any breaking change**, since
  under `0.x` there is no major slot to use.

Downstream packages should therefore pin with a compatible-minor cap
(`ordecomp>=0.4,<0.5`) rather than an open `>=`.

## The bracket's names

`nonadditivity_bracket(X, y, noise_ceiling=None, ...)` is the function to start with. It returns a
`BracketResult`, equal number for number to
`depth_ladder(X, y, max_ladder_depth=1, bracket=True, ...).bracket`. The names below are the ones the tabular-regression paper uses. A name
without a suffix carries the one-sided confidence margin, and the `_mean` name is the
fold mean without it.

```{list-table}
:header-rows: 1

* - Attribute of `BracketResult`
  - What it carries
  - Key in a `result_summary` row
* - `N_lo`
  - the bracket's lower end, at the one-sided `BRACKET_CONFIDENCE` level
  - `N_lo` (percent)
* - `N_lo_mean`
  - the fold-mean lower bound
  - `N_lo_mean` (percent)
* - `N_up`
  - the bracket's upper end, at the same level
  - `N_up` (percent)
* - `N_up_mean`
  - the fold-mean upper bound
  - `N_up_mean` (percent)
* - `A_lo`, `A_lo_mean`
  - the best additive held-out $R^2$ in hand, with the margin and as a fold mean
  - `A_lo`, `A_lo_mean`
* - `N_1`
  - the depth-1 reading, signed
  - `N_1` (percent)
* - `R2_1`, `R2_full`
  - held-out $R^2$ of the depth-1 arm and of the full model
  - `R2_1`, `R2_full`
* - `resolved`
  - the resolution gate: the full model's $R^2$ is above twice its fold-to-fold
    standard deviation
  - `resolved`
```

`N_lo_conf(level)`, `N_up_conf(level)` and `A_lo_lcb(level)` give the same bounds at
another level. At the default level they equal `N_lo`, `N_up` and `A_lo`.

Defaults. `analyze()` and the command line run `max_ladder_depth=1` with `bracket=True` and no
null (`--ladder-depth` defaults to 1, `--null` turns the null on, `--no-bracket` skips
the projection). The defaults of `depth_ladder` itself are `max_ladder_depth=3` and
`bracket=False`. They are kept as they are because other code calls them (see below), so pass `bracket=True` to get
the bounds from it, on `result.bracket`.

## What will not change: the projection functions

`depth_ladder(..., bracket=True).bracket` reports `N_lo` and `N_up` at order 1 and needs
nothing below. The **order-k** bracket has no such wrapper, so code that computes one
calls these directly. They are therefore public and checked by
`tests/test_public_api.py`. The order-k projections belong to the optional ladder
([The within-family ladder](ladder.md#the-order-k-projection)).

`additive_projection(predict, X, seed, schedule) -> (projection_predict, leak, residual_share, leak_variance)`
: The projection of a fitted model's `predict` onto additive functions, returned as the
  callable `projection_predict`. With $\hat{f}$ the model's predictions, $\tilde{f}$ the
  projection's and $q = \hat{f} - \tilde{f}$, as in [Method](method.md#lower-bound):

  - `leak` is the in-sample $R^2$ of one more additive fit to $q$, the leak fit
    $\tilde{q}$. It is near zero when the projection is complete.
  - `residual_share` is $\operatorname{Var}(q) / \operatorname{Var}(\hat{f})$.
  - `leak_variance` is $\operatorname{Var}(\tilde{q})$, the additive content still in
    the residual, in the units of the predictions.

`order_projection(predict, X, seed, schedule, order=2, tree_depth=8) -> (projection_predict, leak, residual_share, leak_variance)`
: The order-k analog, for `order >= 2`; raises `ValueError` at `order < 2`. Same return
  tuple. The returned callable also carries `leak_oof` and `leak_variance_oof` attributes (the
  out-of-fold leak check), which is what a completeness gate should use: the in-sample
  `leak` carries a capacity floor.

`fold_projection_scores(model, X, y, test_rows, seed, schedule) -> dict`
: One fold's held-out numbers for the test rows `test_rows`, keys `r2_proj`, `gain`, `leak`,
  `residual_share`, `leak_share`, `r2_proj_train_rows`, `leak_train_rows`. Here `leak_share`
  is `leak_variance` as a share of the test rows' $\operatorname{Var}(y)$. The first five
  come from the projection fitted on every row of `X`. The last two come from a second
  projection fitted on the rows outside `test_rows`, which the upper bound reads.

`fold_order_projection_scores(model, X, y, test_rows, seed, schedule, order=2) -> dict`
: The order-k analog. Same keys plus `leak_oof` and `leak_share_oof`.

Through 0.15.0 these names were spelled differently: `residual_share` was `qshare`,
`leak_share` was `qa2`, `leak_share_oof` was `qa2_oof`, `leak_variance` was `var_qA` and
`leak_variance_oof` was `var_qA_oof`. The values are unchanged.

Some parameters and constants were renamed after 0.15.0 as well: `schedule` was `cfg`,
`test_rows` was `te`, and `LEAK_WARNING_THRESHOLD` was `LEAK_LIMIT`. Every such name is
listed under [Names changed after 0.15.0](#names-changed-after-0150).

`bracket_slack(leak_share, r2_projection, noise_ceiling) -> float`
: The completeness slack for one fold as a share of Var(y),
  `2 sqrt(leak_share) sqrt(max(0, noise_ceiling - r2_projection))`, with `leak_share` the
  fold's `leak_share` above, `r2_projection` the fold's `r2_proj` and `noise_ceiling` the noise ceiling
  ([Method](method.md#lower-bound)). Exported under this name to match the
  `bracket_slack` field on `BracketResult` and in `result_summary` rows; the
  module-level name inside `ordecomp.projection` remains `slack`.

`LEAK_WARNING_THRESHOLD`
: The documented completeness threshold, 0.01. A numeric convention, so changing it is a
  minor bump.

`BRACKET_CONFIDENCE`, `cv_mean_lcb(folds, test_train_ratio, level=BRACKET_CONFIDENCE) -> (lcb, se)`
: The one-sided level (0.95) and the helper behind `A_lo`, `N_up` and `N_lo`: the mean
  of the fold scores less the Student t quantile (one fewer degrees of freedom than
  fold scores) times the Nadeau-Bengio corrected standard error
  ([Method](method.md#upper-bound)). NaN when fewer than two fold scores or no
  test/train ratio. The level is a numeric convention, so changing it is a minor bump.

`schedule` in every signature above is the dict returned by the already-public
`estimator_config()`. Do not build it by hand.

**Still private**, and asserted so by the same test file: `_PairwiseSplines`,
`_CrossFitTrees`, `_pairwise_spline_knots`, and everything else prefixed with `_`.

**Not validated for publication.** The order-k lower bound is correct but weak at the
sample sizes tested ([The within-family ladder](ladder.md#the-order-k-projection)).
Exporting these names promises that their arguments will stay, not that the method is
sound.

## What will not change: choosing interactions for another model

A downstream model that uses `ordecomp` to *measure* the interaction-order budget
and *rank* interaction terms depends on the functions below. They are checked by
`tests/test_public_api.py`, which runs in ordecomp's own CI, so a change here
fails **this** repo's test suite at the point of change, rather than breaking a
caller's code without an error, to be found later.

A `*` in a signature below marks the arguments promised by name. Pass them as keywords.

`depth_ladder(X, y, *, max_ladder_depth, n_splits, n_repeats, random_state, n_jobs, constrained_additive, constrained_depths)`
: Returns a `LadderResult`: the rung differences and the constrained readings, with
  the two arms, `N_1` and the bounds on its `.bracket` (a `BracketResult`).
  `constrained_additive` and `constrained_depths` add the
  constrained additive readings ([Usage](usage.md#constrained-additive-readings)).
  `bracket=True` and `noise_ceiling` add the bounds and the projection fields, which
  are absent or NaN when off. The schedule the fits ran on is recorded in every
  `result_summary` row under the `est_*` keys
  ([Estimator settings](method.md#estimator-settings)).

`result_summary(result) -> dict`
: Takes a `BracketResult` or a `LadderResult`. Both rows carry `N_1` and the bracket's
  keys. A `LadderResult` row also carries at least `N_constrained`, `N_best`,
  `beyond_pairwise` and `beyond_pairwise_resolved` (`N_best` is `NaN` unless
  `constrained_depths` was given), and the `D*` and `share_D*` rung readings. **`N_1` and `beyond_pairwise` are percentages** (0–100), not 0–1 fractions;
  `beyond_pairwise_resolved` is a bool gate that is `False` (and `beyond_pairwise` is
  `NaN`) when the nonadditive gain is not resolved against fold-to-fold noise.
  `beyond_pairwise` is a within-family ladder reading, not a per-order share of the
  nonadditive variance ([The within-family ladder](ladder.md)).

`performance_interaction_importance(X, y, *, feature_names, n_splits, n_repeats, random_state, n_jobs, verbose) -> PerfImportance`
: `PerfImportance.pairwise` is a DataFrame with columns including
  `feature_i, feature_j, delta_R2, delta_R2_std`; `PerfImportance.threeway`
  with columns including `feature_i, feature_j, feature_k, delta_R2, delta_R2_std`.
  `delta_R2` is the gain in held-out $R^2$ from allowing that interaction. Both frames
  are sorted by `delta_R2` descending and carry the explicit columns even when empty.

`select_interaction_pairs(X, y, *, feature_names, n_top, min_delta, **kwargs) -> list[tuple[str, str]]`
and `select_interaction_triples(...) -> list[tuple[str, str, str]]`
: Feature-name tuples ranked by `delta_R2`, strictly above `min_delta`.
  `PerfImportance.top_interaction_pairs` and `PerfImportance.top_interaction_triples`
  return the same lists from a scan already run. A triple's `delta_R2` is its gain over
  its own three pairs ([Exporting](exporting.md#third-order-interactions)).

If you need to change any of the above, that is a **minor-version bump**: update
the version, this page, and the downstream pin together.

## Experimental: a 0/1 response

`nonadditivity_bracket`, `depth_ladder` and `depth_ladders` accept
`loss="log_loss"` for a binary response. The default, `loss="squared_error"`, is the
regression path described everywhere else on these pages, and the option does not
change any regression number. The log-loss path is **experimental**: the tabular-regression paper does not
use it, and its statistical adequacy has not been established.
The upper bound carries over, since every additive-logit model scores at or below the
best one. The lower bound's argument relies on a property of orthogonal projection that
the log-loss projection need not have, so the lower end is computed and reported but
has not been shown to be a bound.

- Both arms are `HistGradientBoostingClassifier` models on the regression schedule. They
  are scored by held-out **deviance explained**, one minus the model's mean log-loss
  over that of the test fold's base rate. `deviance_explained(y_true, p)` computes it.
  The response must be 0/1; anything else raises `ValueError` before any fit.
- The result keeps every attribute and summary key of the regression path and reports
  which score they hold in `BracketResult.score_name` (`"R2"` or `"D"`).
  `noise_ceiling` is then an upper bound on the explainable deviance share, and 1 is
  always valid.
- `additive_logit_projection(predict_logit, X, seed, schedule)` projects a fitted classifier
  onto additive-logit models, and `fold_projection_scores_log_loss(model, X, y, test_rows,
  seed, schedule)` returns one fold's numbers under the keys of `fold_projection_scores`.
- `BracketResult.lower_end_withheld` is `True` when the projection did not converge on
  some fold (its leak exceeds `LEAK_WARNING_THRESHOLD`). `N_lo` and `N_lo_mean` are then reported as
  0, which is always a valid lower bound.
- **What is not settled.** The upper bound carries over from regression. Whether the
  reported lower end is a bound on this path is an open question, so do not quote
  `N_lo` from it as one.
- Not wired: the command line, `analyze`, the ladder's nulls, the interaction tools and
  the EBM cross-check are regression-only.

## Behavior changed after 0.16.0

- **The upper bound.** `N_up`, `N_up_mean`, `A_lo` and `A_lo_mean` now read an additive
  projection fitted on the rows outside each test fold. Through 0.16.0 they read the
  projection fitted on every row, test fold included. That projection had seen the
  features of the rows it was scored on, which raised its held-out $R^2$ and put the
  upper bound too low. The upper bound is therefore higher than before on most datasets.
- **Unchanged.** `N_lo`, `N_lo_mean`, the gain, the slack, the leak, `r2_projection`,
  `N_1` and every model score are the same numbers as in 0.16.0. The lower bound still
  reads the projection fitted on every row ([Method](method.md#lower-bound)).
- **New fields.** `BracketResult` has `r2_projection_train_rows`,
  `r2_projection_train_rows_folds` and `projection_leak_train_rows`. `result_summary` rows
  have `r2_projection_train_rows`. `fold_projection_scores` and
  `fold_projection_scores_log_loss` return two more keys, `r2_proj_train_rows` and
  `leak_train_rows`.
- **Cost.** Every fold fits the projection twice.
- **The experimental 0/1 response** changes the same way. The order-k projections do not:
  their spline passes are still fitted on every row.

## Behavior changed after 0.15.0

The bracket from `nonadditivity_bracket` uses none of the four functions below.

- **FAST ranking.** A feature value equal to a bin edge now falls in the bin below the
  edge, as documented. It fell in the bin above. `fast_interaction_ranking` can order pairs
  differently when a feature has values on an edge, which discrete and sparse features do.
- **Order-2 projection.** `order_projection` with `order=2` counted one spline column too
  many per feature. A table of 21 or more features now gets one more knot than it did: 8
  where it got 7 at 21 and 22 features. `additive_projection` is unchanged.
- **`planted_interaction`** raises `ValueError` for `order < 2` and for repeated
  `interacting` indices.
- **`detection_floor`** with `n_draws=1` returns a finite threshold, the mean of the
  `N_true = 0` row. It returned NaN.

Removed: the `linear_mix` mode of `rotate_basis`, and the command-line flag
`--estimate-only` (use `--timing-test`). The ladder figure is saved as
`*_rung_differences.png`. Python 3.9 is no longer supported.

## Names changed after 0.15.0

These renames changed no value, default or return value. Positional calls are unaffected;
a call that passes one of these by keyword, or imports one of these constants, needs the new
name.

```{list-table}
:header-rows: 1

* - Was
  - Is now
  - Where
* - `cfg`
  - `schedule`
  - the projection functions, `fold_projection_scores` and its two relatives
* - `te`
  - `test_rows`
  - `fold_projection_scores` and its two relatives
* - `res`
  - `analysis`
  - the plot functions and `save_all`
* - `k`
  - `n_top`
  - `select_interaction_pairs`, `select_interaction_triples`, `top_interaction_pairs`,
    `top_interaction_triples`, `FASTRanking.top_pairs`
* - `k`
  - `n_neighbors`
  - `nn_noise_sigma`
* - `k`
  - `n_columns`
  - `greedy_decorrelated_subset`
* - `k`
  - `fold_index`
  - `fold_seed`
* - `nn_k`
  - `n_neighbors`
  - `noise_ceiling`
* - `p`
  - `probability`
  - `mean_log_loss`, `deviance_explained`
* - `p`
  - `n_features`
  - `givens_matrix`, `perf_unit_counts`, `run_fold_equivalents`
* - `q`
  - `quantiles`
  - `subsample_interval`
* - `z`
  - `z_threshold`
  - `mmp_nonadditivity`
* - `gt`
  - `ground_truth`
  - `givens_truth`
* - `N_grid`
  - `N_true_grid`
  - `detection_floor`
* - `n_grid`
  - `n_samples_grid`
  - `attenuation_surface`
* - `fp_bits`, `fp_radius`
  - `fingerprint_bits`, `fingerprint_radius`
  - `featurize`, `analyze`, the basis sweeps, and the `bases` entries of `basis_ladder_sweep`
* - `thresh_start`
  - removed
  - `greedy_decorrelated_subset`, which ignored it
* - `LEAK_LIMIT`, `LEAK_TARGET`
  - `LEAK_WARNING_THRESHOLD`, `LEAK_STOP_THRESHOLD`
  - `ordecomp.projection`
* - `PROJ_KNOTS`, `PROJ_EXTRA_PASSES`
  - `PROJECTION_SPLINE_KNOTS`, `PROJECTION_MAX_EXTRA_PASSES`
  - `ordecomp.projection`
* - `ORDER_COLORS`, `ORDER_LABELS`
  - `RUNG_COLORS`, `RUNG_LABELS`
  - `ordecomp.plots`
* - `LONGEST_FIT_IN_FOLDS`, `FLOOR_GRID_POINTS`, `ADVISE_ABOVE_SECONDS`
  - `LONGEST_TASK_IN_FOLD_TIMES`, `DETECTION_FLOOR_GRID_POINTS`, `TIMING_ADVICE_THRESHOLD_SECONDS`
  - `ordecomp.estimate`
* - `DEFAULT_SIZES`
  - `DEFAULT_SUBSAMPLE_SIZES`
  - `ordecomp.calibration`
```

The command-line flags are unchanged, `--fp-bits` included.
