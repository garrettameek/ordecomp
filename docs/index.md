# ordecomp

**How much of the predictable signal in a regression dataset is nonadditive (can no additive model represent)?**

`ordecomp` bounds that share from held-out predictions. It works on any tabular dataset
of features and a response, or on SMILES with an activity value.

The method fits two models to the data and derives a third from one of them:

- **The depth-1 arm**, a gradient-boosted ensemble of single-split trees. It is additive
  by construction.
- **The full model**, an unrestricted ensemble that is free to use interactions.
- **The additive projection**, an additive model fitted to the full model's predictions.
  It is the additive part of what the full model learned.

Two comparisons on held-out rows give the bracket:

- **Lower bound.** The full model's gain over its own additive projection bounds the
  nonadditive share from below.
- **Upper bound.** The better of the two additive fits, the depth-1 arm and the
  projection, bounds it from above.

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

Each end of the reported bracket carries a nominal one-sided 95% confidence margin per
dataset, and both bounds hold at any level of training.

```{toctree}
:maxdepth: 2
:caption: Contents

install
usage
timing
exporting
nonadditivity
validation
background
method
ladder
stability
api
```

## At a glance

Given a feature matrix (or SMILES) and a response, the default run returns:

- the **bracket** $[N_{\text{lo}}, N_{\text{up}}]$ on the nonadditive share of the
  predictable variance, each end at a nominal one-sided confidence level, with
  $N_{\text{lo}} > 0$ the per-dataset significance test;
- the **fold-mean lower bound** $N_{\text{lo,mean}}$, which holds in expectation and is the
  more powerful reading, reported beside the bracket;
- the **depth-1 reading** $N_1 = 1 - R^2_1 / R^2_{\text{full}}$, signed, with $R^2_1$
  and $R^2_{\text{full}}$ the held-out $R^2$ of the single-split ensemble and of the
  unrestricted one. It is reported beside the bracket and not as a point inside it;
- the **resolution gate**: whether $R^2_{\text{full}}$ clears twice its fold-to-fold
  standard deviation (where it does not, the bracket is still valid but wide, and
  $N_1$ is not quoted);
- the collinearity diagnostics and the de-correlated re-estimate;
- candidate interacting pairs ranked by Friedman's $H$-statistic, and on request by the
  gain in held-out $R^2$ from allowing each interaction, with `select_interaction_pairs` and `select_interaction_triples` returning
  the top pairs and triples as feature-name tuples for EBM/GA²M, XGBoost, statsmodels or
  scikit-learn ([Exporting](exporting.md));
- the assay-noise $R^2$ ceiling when a noise level is known.

Opt-in: the detection floor of $N_1$, the EBM/GA²M cross-check, and fits at
intermediate depths with their additive-null $p$-values
([The within-family ladder](ladder.md)), which are readings of one model family and
**not** per-order shares.

A converged run takes from under a minute to hours, depending on the dataset. The command
line therefore has a timing test. It measures a small sample of the work on your data
and machine, and estimates every step before you commit to it
([Runtime and the timing test](timing.md)).

Every number `ordecomp` reports is a property of the data, the feature basis and the
response scale you measured in. A small lower bound means nonadditivity was not
detected at this sample size, not that the response is additive. The practical
recommendation is to measure first: the bracket is a per-dataset readout of whether an
additive model leaves predictable signal unused. See [Method](method.md) for the
estimator and its limits.

## Citing

If you use `ordecomp`, please cite the software using the metadata in
`CITATION.cff` in the repository. The estimator and its validation are described in
*Bounding nonadditivity in tabular regression* (G. A. Meek, in preparation), called the
tabular-regression paper on these pages.
