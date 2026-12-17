# Validation and robustness tools

Every held-out reading measures *detectable* nonadditivity, and two things cost it
power in known directions: the number of features and the sample size. The bracket
stays valid under both, but it widens. The depth-1 reading $N_1$
([Method](method.md#the-depth-1-reading)) is attenuated.
`ordecomp` ships tools to quantify both effects, to compare descriptor bases fairly,
and to check the estimator against cases whose answer is known exactly. The limits
these tools measure are described in
[What the bracket can and cannot resolve](method.md#what-the-bracket-can-and-cannot-resolve).

Most tools on this page read $N_1$ (column
`N_1`). The bracket's own calibration on planted responses
(coverage, width and the efficiency of each arm) is reported in the tabular-regression paper (SI, "Calibration on planted ground truth")
and reproduced by its benchmark repository, not by functions in this package.

## Comparing descriptor bases fairly

Sensitivity to a fixed interaction falls as the number of features grows at fixed
sample size. So a bare comparison of $N_1$ between a 20-descriptor
basis and a 200-descriptor or 1024-bit basis is **confounded with dimension**.
The tempting reading, that richer features capture main effects mis-labeled as
interactions in a limited basis, cannot be separated from lost sensitivity
without a control that holds the descriptor count fixed. The `bases` module
separates *which features* from *how many*:

```python
from ordecomp import matched_dimension_sweep, summarize_matched_dimension

sweep = matched_dimension_sweep(smiles, y, include_morgan=True)
summary = summarize_matched_dimension(sweep)
```

`matched_dimension_sweep` runs the held-out fits on the same molecules under several
conditions: the curated `common` set, the `full` RDKit set, several random
dimension-matched subsets *of the full set* (`rand*_full`), a greedily
de-correlated subset (`decorr_full`), and the curated set padded to the full
dimension with pure-noise columns (`common_pad`). Read them together:

- `N_1(rand*_full) ≈ N_1(common) ≫ N_1(full)`: the `common` vs `full` gap is
  **dimensional**, not the rich basis re-expressing interaction as main effects.
- `N_1(common_pad)` is the pure-dimension reference (information identical to
  `common`, dimension raised), so `N_1(common) − N_1(common_pad)` is the attenuation
  attributable to feature count alone at this sample size.

`summarize_matched_dimension` collapses the sweep to those numbers per target and
flags whether the raw basis comparison is dominated by dimension. If the full model's
held-out $R^2$, $R^2_{\text{full}}$, rises with the richer basis while $N_1$ falls, the change is
lost sensitivity, not lost signal.

`basis_ladder_sweep` is a lighter one-call version that reports `N_1` and `R²` under
each basis without the matched-dimension controls.

## Sample-size calibration

Recovered $N_1$ falls as a series shrinks or its descriptor set grows, so $N_1$ reads
low unless the sample-size curve has plateaued, and comparing $N_1$ across targets of
different size partly ranks them by sample size. The `calibration`
module quantifies this:

```python
from ordecomp import sample_size_curve, plateau_report, detection_floor

curve = sample_size_curve(X, y, max_ladder_depth=1)  # N_1 vs subsample size
plateau_report(curve)                        # has the curve flattened at the top?

floor = detection_floor(n_samples=615, n_features=20, r2_ceiling=0.35)
# smallest planted N that N_1 distinguishes from 0 at this (n, p, R2)
```

The *detection floor* plants a known nonadditive fraction at a series' own number of
rows $n$, feature count $p$ and $R^2$. It
reports the smallest true fraction that $N_1$ would have distinguished from zero. A
small observed $N_1$ therefore reads as "additive to within the floor at this sample
size," not as additive.

The same simulation runs from the command line with
`ordecomp --detection-floor`. With the bracket on, the per-dataset detection question
is answered directly by the bracket's lower end, $N_{\text{lo}} > 0$, and the floor is a property of $N_1$
only.

`subsample_interval` gives the spread of $N_1$ across repeated subsamples. This is the
uncertainty from *which compounds you happen to have*. On small series it is several
times wider than the cross-validation fold spread, and it is the spread
that belongs in a results table.

It is a dispersion at `frac * n`, not a
confidence interval for the full-`n` value. Every draw is fitted on less data, so
the draws are centered below the full-data estimate and the interval can exclude
it. Report `hi - lo` as the width and the returned `shift` as the offset.

`attenuation_surface` simulates recovery of a known `N_true` by $N_1$ over a grid of
`(N_true, R², n, p)`.

`partial_spearman` correlates two per-target quantities with
`log n` partialed out, which every cross-target comparison of $N_1$ needs.

## Ground truth: planted interactions and exact basis rotation

The `synthetic` module builds datasets whose nonadditive signal is a *single*
interaction term of a known order, so a bracket can be checked for coverage and
$N_1$ scored against the truth rather than a qualitative expectation:

```python
from ordecomp import planted_with_target, nonadditivity_bracket

X, y, gt = planted_with_target(N_true=0.30, r2_ceiling=0.60,
                               n_samples=1500, n_features=20, order=2)
result = nonadditivity_bracket(X, y, noise_ceiling=0.60)   # the generator's population ceiling
result.N_lo <= gt["N_true"] <= result.N_up                 # the bracket contains the truth on this draw
result.N_lo_mean <= gt["N_true"]                           # and so does the fold-mean lower bound
result.N_1, gt["N_true"]                                   # the depth-1 reading vs planted
```

It also provides the exact basis-rotation ground truth behind the
basis-dependence caveat. Take a planted product $c\,x_i x_j$ of two features, with
coefficient $c$, and observe it through a Givens rotation of their plane by an angle
$\theta$. Its variance then splits between order 1 and order 2
as exactly $\sin^2 2\theta$ and $\cos^2 2\theta$. At $\theta = 45°$ the planted
pairwise interaction is exactly additive, with the response and its total
variance unchanged. That gives a closed-form curve to validate against:

```python
from ordecomp import planted_interaction, givens_basis, givens_truth, nonadditivity_bracket

X, y, gt = planted_interaction(order=2)          # order-2 term on columns (0, 1)
Z = givens_basis(X, theta_deg=45)                # same response, rotated basis
nonadditivity_bracket(Z, y).N_lo                 # 0: now additive
givens_truth(45, gt)["N_true"]                   # the analytic target
```

`givens_matrix`, `analytic_order_shares`, and `rotate_basis` support more general
rotations. Under a random
rotation of $p$ independent standard normal features the additive share of a
planted product is $2/(p+2)$ in expectation. That is an average over rotations of one
planted term. On real data a rotation can move a single dataset's bracket by tens of
points ([Method](method.md#basis-dependence)).
