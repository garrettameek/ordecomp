# Background

Three ideas the bracket rests on, each with where `ordecomp` uses it. The estimator
itself is on the [Method](method.md) page.

## Interaction constraints

A boosted ensemble is a sum of trees. A tree whose splits all read one feature is a
function of that feature alone, so a sum of such trees is additive. scikit-learn's
`HistGradientBoostingRegressor` enforces this through `interaction_cst`
(`scikit-learn>=1.2`). The argument lists groups of features, and every split on a path
from the root to a leaf must come from one group.

```{image} images/constraint_trees.png
:alt: Two small trees. In the first every split reads feature 0, which one group per feature allows. In the second a path splits on feature 0 and then on feature 1, which needs the two features in one group.
:class: only-light
:width: 800px
:align: center
```

```{image} images/dark_constraint_trees.png
:alt: Two small trees. In the first every split reads feature 0, which one group per feature allows. In the second a path splits on feature 0 and then on feature 1, which needs the two features in one group.
:class: only-dark
:width: 800px
:align: center
```

```python
interaction_cst=[[0], [1], [2]]    # one group per feature: additive at any depth
interaction_cst=[[0, 1], [2]]      # features 0 and 1 may interact, feature 2 stays alone
```

Where `ordecomp` uses it:

- The depth-1 arm needs no constraint. A tree with a single split reads one feature.
- The additive projection's second pass is an ensemble of shallow trees with one group
  per feature ([Method](method.md#lower-bound)).
- The [constrained additive readings](usage.md#constrained-additive-readings) fit deep
  trees with one group per feature.
- The ranking by held-out gain allows one pair or one triple at a time and measures what
  that adds to the held-out $R^2$
  ([Method](method.md#naming-interactions-by-structure-and-by-performance)).

## Distillation

A model can be fitted to another model's predictions in place of the response. Tan et
al. (2018) use this to audit an opaque model with a transparent one. Predictions carry
no measurement noise, so the second model can follow them closely without fitting noise.
What it reproduces is the part of the first model that its own class can express.

```{image} images/distillation_flow.png
:alt: Three steps. The full model is fit to the response on the training rows. Its predictions are taken on every row, from the features alone. An additive learner is fit to those predictions and is the additive projection.
:class: only-light
:width: 800px
:align: center
```

```{image} images/dark_distillation_flow.png
:alt: Three steps. The full model is fit to the response on the training rows. Its predictions are taken on every row, from the features alone. An additive learner is fit to those predictions and is the additive projection.
:class: only-dark
:width: 800px
:align: center
```

The additive projection $\tilde{f}$ is a distillation of the full model $\hat{f}$ onto
additive functions. It is fitted to the full model's predictions on every row and never
reads the response. The lower end of the bracket is the full model's held-out gain over
it, less a slack for the additive content the projection missed
([Method](method.md#lower-bound)). The upper end reads a second projection, fitted
without the test rows ([Method](method.md#upper-bound)).

## The corrected confidence margin

Cross-validation folds share most of their training rows, so their scores are
correlated, and the usual standard error of their mean is too small. Nadeau and Bengio
(2003) correct the variance of the mean: with $J$ fold scores, the factor $1/J$ becomes
$1/J + n_{\text{test}}/n_{\text{train}}$, where $n_{\text{test}}/n_{\text{train}}$ is
the ratio of held-out to training rows in a fold.

```{image} images/corrected_interval.png
:alt: Ten fold scores on a line with their mean marked. Below, two margins run down from the mean. The corrected margin is longer than the naive one and ends at the lower confidence bound.
:class: only-light
:width: 800px
:align: center
```

```{image} images/dark_corrected_interval.png
:alt: Ten fold scores on a line with their mean marked. Below, two margins run down from the mean. The corrected margin is longer than the naive one and ends at the lower confidence bound.
:class: only-dark
:width: 800px
:align: center
```

The fold scores drawn are made up. The ratio of the two margins is the default run's.

The default run has 5 folds repeated 2 times. That gives 10 fold scores and a ratio of
1/4, so the factor grows from 0.10 to 0.35 and the standard error by a factor of 1.87.
The margin is that standard error times the Student $t$ quantile at the 0.95 level with
9 degrees of freedom, which is 1.83.

`cv_mean_lcb` applies the correction twice. For the upper end it bounds each additive
fit's held-out $R^2$ from below. For the lower end it bounds the gain less the slack
({eq}`eq-lcb`). The correction was derived for independent random splits. Bouckaert and
Frank (2004) apply it to repeated cross-validation, where it is a heuristic, so the
levels are nominal ([Method](method.md#the-levels-are-nominal)).

## References

- Bouckaert, R. R. and Frank, E. (2004). Evaluating the replicability of significance
  tests for comparing learning algorithms. *Advances in Knowledge Discovery and Data
  Mining (PAKDD 2004)*, Lecture Notes in Computer Science 3056, 3-12.
  [doi:10.1007/978-3-540-24775-3_3](https://doi.org/10.1007/978-3-540-24775-3_3)
- Nadeau, C. and Bengio, Y. (2003). Inference for the generalization error. *Machine
  Learning* 52(3), 239-281.
  [doi:10.1023/A:1024068626366](https://doi.org/10.1023/A:1024068626366)
- Tan, S., Caruana, R., Hooker, G. and Lou, Y. (2018). Distill-and-compare: auditing
  black-box models using transparent model distillation. *Proceedings of the 2018
  AAAI/ACM Conference on AI, Ethics, and Society (AIES)*.
  [doi:10.1145/3278721.3278725](https://doi.org/10.1145/3278721.3278725)
