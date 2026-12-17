# API reference

Everything below is importable directly from `ordecomp` (e.g.
`from ordecomp import analyze`).

## End-to-end

```{eval-rst}
.. autofunction:: ordecomp.analyze
.. autoclass:: ordecomp.AnalysisResult
   :members:
```

## Featurization

```{eval-rst}
.. autofunction:: ordecomp.featurize
.. autoclass:: ordecomp.FeaturizationResult
```

## The bracket and the held-out fits

`nonadditivity_bracket` is the estimator of the tabular-regression paper and
returns a `BracketResult`.
`depth_ladder` runs the same fits with optional further ones, and returns a
`LadderResult` that carries the bracket's result as `.bracket`
([The within-family ladder](ladder.md),
[Constrained additive readings](usage.md#constrained-additive-readings)).

```{eval-rst}
.. autofunction:: ordecomp.nonadditivity_bracket
.. autofunction:: ordecomp.depth_ladder
.. autofunction:: ordecomp.depth_ladders
.. autoclass:: ordecomp.BracketResult
   :members:
.. autoclass:: ordecomp.LadderResult
   :members:
.. autofunction:: ordecomp.result_summary
.. autofunction:: ordecomp.estimator_config
.. autoexception:: ordecomp.ConvergenceCapWarning
.. autofunction:: ordecomp.ebm_cross_check
```

## The bracket's additive projection and confidence margin

Kept unchanged so earlier results can be reproduced ([Public API & stability](stability.md)).

```{eval-rst}
.. autofunction:: ordecomp.additive_projection
.. autofunction:: ordecomp.fold_projection_scores
.. autofunction:: ordecomp.bracket_slack
.. autofunction:: ordecomp.cv_mean_lcb
.. autodata:: ordecomp.LEAK_WARNING_THRESHOLD
.. autodata:: ordecomp.BRACKET_CONFIDENCE
```

## Collinearity

```{eval-rst}
.. autofunction:: ordecomp.analyze_collinearity
.. autoclass:: ordecomp.CollinearityReport
```

## Noise ceiling and signal detectability

```{eval-rst}
.. automodule:: ordecomp.noise
   :no-members:

.. autofunction:: ordecomp.noise_ceiling
.. autoclass:: ordecomp.NoiseCeiling
   :members:
.. autofunction:: ordecomp.nn_noise_sigma
.. autoclass:: ordecomp.NNNoise
   :members:
```

## Ranking interactions

Candidate interacting pairs and triples. Neither ranking is a variance decomposition.

### By structure: the H-statistic

```{eval-rst}
.. automodule:: ordecomp.interactions
   :no-members:

.. autofunction:: ordecomp.h_statistic_ranking
.. autoclass:: ordecomp.InteractionRanking
```

### By residual: the FAST screen

```{eval-rst}
.. automodule:: ordecomp.fast
   :no-members:

.. autofunction:: ordecomp.fast_interaction_ranking
.. autoclass:: ordecomp.FASTRanking
   :members:
```

### By performance: held-out ΔR²

```{eval-rst}
.. automodule:: ordecomp.perf_importance
   :no-members:

.. autofunction:: ordecomp.performance_interaction_importance
.. autoclass:: ordecomp.PerfImportance
   :members:
.. autofunction:: ordecomp.select_interaction_pairs
.. autofunction:: ordecomp.select_interaction_triples
.. autofunction:: ordecomp.fold_seed
```

## Structure-space nonadditivity

See also [Structure-space nonadditivity](nonadditivity.md).

```{eval-rst}
.. automodule:: ordecomp.chem.mmp
   :no-members:

.. autofunction:: ordecomp.mmp_nonadditivity
.. autoclass:: ordecomp.MMPNonadditivityResult
   :members:
```

## Matched-dimension basis controls

Separate *which features* from *how many*; see [Validation](validation.md).

```{eval-rst}
.. autofunction:: ordecomp.matched_dimension_sweep
.. autofunction:: ordecomp.build_basis_conditions
.. autofunction:: ordecomp.summarize_matched_dimension
.. autofunction:: ordecomp.greedy_decorrelated_subset
.. autofunction:: ordecomp.pad_with_noise
```

## Sample-size calibration

```{eval-rst}
.. autofunction:: ordecomp.sample_size_curve
.. autofunction:: ordecomp.plateau_report
.. autofunction:: ordecomp.subsample_interval
.. autofunction:: ordecomp.detection_floor
.. autofunction:: ordecomp.attenuation_surface
.. autofunction:: ordecomp.partial_spearman
```

## Synthetic ground truth and basis rotation

Planted interactions of known order and the exact Givens-rotation ground truth;
see [Validation](validation.md).

```{eval-rst}
.. autofunction:: ordecomp.planted_interaction
.. autofunction:: ordecomp.planted_with_target
.. autofunction:: ordecomp.rotate_basis
.. autofunction:: ordecomp.givens_matrix
.. autofunction:: ordecomp.givens_basis
.. autofunction:: ordecomp.givens_truth
.. autofunction:: ordecomp.analytic_order_shares
```

## Runtime estimates

What `--timing-test` runs; see [Runtime and the timing test](timing.md). These
live in `ordecomp.estimate` and are not among the names guaranteed to stay
([Public API & stability](stability.md)), so import them from the submodule and
expect their signatures to move while the package is pre-1.0. Each `estimate_*`
function returns `(seconds, description)`.

```{eval-rst}
.. autofunction:: ordecomp.estimate.estimate_fits
.. autofunction:: ordecomp.estimate.estimate_interactions
.. autofunction:: ordecomp.estimate.estimate_perf
.. autofunction:: ordecomp.estimate.estimate_ebm
.. autofunction:: ordecomp.estimate.time_fold
.. autofunction:: ordecomp.estimate.effective_workers
.. autofunction:: ordecomp.estimate.timing_advice
```

## Experimental: a 0/1 response

The log-loss path behind `loss="log_loss"`. It is experimental
([Public API & stability](stability.md#experimental-a-01-response)).

```{eval-rst}
.. autofunction:: ordecomp.deviance_explained
.. autofunction:: ordecomp.additive_logit_projection
.. autofunction:: ordecomp.fold_projection_scores_log_loss
```

## The within-family ladder (optional)

Opt-in fits at intermediate depths and the tools that read them; see
[The within-family ladder](ladder.md). Rung differences
are readings of one model family, not per-order shares, and the order-k projections are not
validated for publication.

*Null calibration of the rung differences* (`--null`):

```{eval-rst}
.. autofunction:: ordecomp.additive_null_calibration
.. autofunction:: ordecomp.pairwise_null_calibration
.. autofunction:: ordecomp.ladder_null_calibration
.. autoclass:: ordecomp.NullCalibration
.. autofunction:: ordecomp.estimate.estimate_null
```

*The order-k projection*, kept unchanged so earlier results can be reproduced
([Public API & stability](stability.md)):

```{eval-rst}
.. autofunction:: ordecomp.order_projection
.. autofunction:: ordecomp.fold_order_projection_scores
```

*Cross-walks that report rung differences beside* `N_1`:

```{eval-rst}
.. autofunction:: ordecomp.basis_ladder_sweep
.. autofunction:: ordecomp.structure_vs_descriptor_order
```
