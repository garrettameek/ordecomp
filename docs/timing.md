# Runtime and the timing test

At the default, converged schedule a run is not quick. This page says what a run does,
where the time goes, how to measure a run before committing to it, and what does and
does not make it faster.

## What a run does

Each step below is a count of boosting fits (or, for the H-statistic, of predictions).
The counts are what the [timing test](#the-timing-test) multiplies its measured units
by.

```{list-table}
:header-rows: 1

* - Step
  - Work at the defaults
  - On by default
  - Runs in parallel over
* - Core fits
  - `n_splits * n_repeats` folds, each fitting the depth-1 arm, the full model and
    the full model's additive projection: 10 folds, 20 boosting fits and 10
    projections
  - yes
  - fold and fit
* - De-correlated re-estimate
  - the same again on one representative per correlation cluster, when any
    features cluster at `--collinearity-threshold`
  - yes
  - fold and fit
* - H-statistic ranking
  - one full-depth fit on all the data, then one partial-dependence evaluation
    per feature, per pair and per scanned triple: `p + C(p, 2) +` up to 56
  - yes (`--no-interactions`)
  - threads, inside scikit-learn's predict
* - Detection floor
  - `7 * --floor-draws` runs of the two arms on synthetic data of the same shape:
    21 runs, 420 boosting fits
  - no (`--detection-floor`)
  - run, fold and fit, in one pool
* - Held-out ΔR² ranking
  - 1 baseline, every pair (or a shortlist of 25 above 210 pairs) and up to 40
    triples twice over, each an `n_splits * n_repeats`-fold CV evaluation
  - no (`--perf`)
  - pair, then triple
* - EBM / GA²M cross-check
  - `n_splits * n_repeats` folds of two models
  - no (`--ebm`)
  - folds run one after another
```

Rungs at intermediate depths and their null calibration are opt-in, and are costed on
[The within-family ladder](ladder.md#runtime). On a machine with several workers the
H-statistic ranking can be the largest piece of a default run, because it is the one
step that more workers do not shorten.

### Where the time goes

A fold is two boosting fits and a projection, and the two fits scale differently. A
depth-1 tree makes one split per boosting iteration, so the depth-1 arm needs more
iterations as the dataset grows. The full model usually needs fewer, but each of its
iterations builds a deeper tree, and its additive projection adds a spline fit and a
short tree fit. Early stopping waits 2000 iterations after the best one, so on a small
dataset most of a fit's iterations are that wait.

### Measured fold times

One CV fold of the default run at the default schedule, on 8 datasets of 615 to 3,657
rows with 20 features each. One process on an
otherwise idle two-core cloud machine, mean of two folds per dataset. The measurement
is `benchmark/fold_times_0.13.0.csv`, and `benchmark/time_folds.py` repeats it on any
set of feature tables. The file is named for the release it was taken at. The fitting
code of the two arms and the projection has not changed since.

```{include} _generated/fold_times.md
```

Three things in that table matter for planning.

1. The depth-1 arm was 19% to 26% of a
   fold on the three datasets under 1,000 rows and 32% to 52% on the five above, so its
   share is larger on the larger datasets.
2. Fold time at a given size varies between
   datasets, because it follows how long each fit takes to converge and not just the row
   count: the 3,657-row dataset's fold (10.8 s) was shorter than the 2,349-row one's
   (15.0 s).
3. The two timed folds of one dataset differed by up to a factor of 1.8, so
   an estimate built on two folds is good to tens of percent, not to percent.

## The timing test

`--timing-test` fits a small sample of every enabled step on your data and your
machine. It prints an estimate per step and a total, and exits without running the
analysis. Pass it the flags
you intend to run with, `--jobs` included:

```bash
ordecomp examples/data/example_features.csv --features --y-col pIC50 --timing-test
#   estimated core fits:           ~49 s  (10 folds (5 folds ×2 repeats), 4.9 s per fold here)
#   estimated de-correlated fits:  up to ~49 s  (same folds on the cluster representatives; fewer features, so no slower)
#   estimated H-statistic ranking: ~21 s  (1 full-depth fit (1.8 s here) + 161 partial-dependence evaluations, 0.12 s each here)
#   estimated total:               ~2.0 min  (the steps above, one after another; featurization and figures are not included)
```

That is the shipped 600-molecule example, one worker, on the two-core machine above.
The run it describes took 1.7 minutes, of which 12 seconds went on making the same
estimates before it started.

What it times, and what it multiplies by:

```{list-table}
:header-rows: 1

* - Step
  - Unit timed
  - Multiplied by
* - Core fits, de-correlated re-estimate, detection floor
  - one CV fold of the fits on the observed response, with the additive
    projection when the bracket is on (mean of two folds). The detection floor's
    runs fit no projection, so its estimate reads somewhat high with the bracket on
  - folds per run, runs, divided over the workers
* - H-statistic ranking
  - the full-depth fit, and two partial-dependence evaluations
  - `p + C(p, 2) +` scanned triples
* - Held-out ΔR² ranking
  - one CV evaluation with a pair allowed, and one with a triple (mean of three
    groups each)
  - the pair and triple counts, `n_repeats`, divided over the workers. The
    triple count is an upper bound until the pairs have been scanned, and the
    line says "up to"
* - EBM / GA²M cross-check
  - two real folds of both models
  - `n_splits * n_repeats`
```

Nothing about the machine is stored, so the estimate follows whatever you run it
on:

- **Workers.** The count comes from joblib, so it honors CPU affinity and
  container or scheduler limits. Inside a scheduler allocation of part of a node,
  `--jobs -1` is the cores you were given, not the node's.
- **Threads.** A unit is timed under the thread budget a worker process will
  have (`cores // workers`), not with every core, so the same cores are not
  counted twice.
- **Load.** With more than one worker, the first fold is then run on every
  worker at once and the unit is scaled by how much that slowed it. Workers share
  memory bandwidth and caches, so a fit is slower in a busy machine than alone.
  If the production run will share its node with other jobs, expect more.
- **Schedule and data.** The unit is a real fit at the schedule in force, on
  your rows and columns.

A run is scheduled as one task per fold and fit, so its wall time divides over the
workers until a single long fit is what is left. The estimate uses
`max(work / workers, 1.4 fold times)` for that floor. The factor was set on runs with
four rungs per fold. For the two-arm default the longest task is nearer one fold time,
so with many workers the estimate reads a little high.

A normal run makes the same estimates before it starts, whenever any step beyond the core
fits is enabled (the default H-statistic ranking counts as one). It prints them with
their total, and then records what each step actually took (see
[Every run checks the estimate](#every-run-checks-the-estimate)).

A run of the core
fits alone (`--no-interactions`, no opt-in step) skips the estimates, because timing
two of its ten folds first would be a fifth of the run.

From Python the pieces are in `ordecomp.estimate`, and each returns
`(seconds, description)`:

- `estimate_fits` (the core fits, whatever `max_ladder_depth` is)
- `estimate_interactions`
- `estimate_perf`
- `estimate_ebm`
- `estimate_null`

See the [API reference](api.md#runtime-estimates).

### How close it gets

Estimate divided by measured wall time for the two shipped examples at the default
schedule, one worker, on the two-core machine above. Each run stored both numbers in
its summary (`examples/expected/crop_yield_summary.json` and
`examples/expected/example_features_summary.json`).

```{include} _generated/estimate_accuracy.md
```

The ratios run from 0.96 to 1.51. The de-correlated estimate is stated as an upper
bound ("up to"), since it reuses the fold time of the full feature set. The estimates
of the opt-in steps have not been re-measured at this release:
`benchmark/time_slow_steps.py` checks them, and the core fits, on your machine.

### Every run checks the estimate

The run's summary JSON (`<name>_summary.json`, or `AnalysisResult.timing` from
Python) carries a `timing` block: the wall time of every step, the estimate the
run had printed for it, and what it ran on. From the shipped example:

```json
"timing": {
  "steps": {
    "ladder":             {"seconds": 34.99, "estimate_seconds": 49.03, "detail": "10 folds ..."},
    "ladder_declustered": {"seconds": 32.5, "estimate_seconds": 49.03, "detail": "10 folds ..."},
    "interactions":       {"seconds": 21.52, "estimate_seconds": 20.72, "trees_kept": 185, "fast_seconds": 0.74, "detail": "..."}
  },
  "total_seconds": 101.56,
  "estimate_overhead_seconds": 11.8,
  "n_jobs": 1, "workers": 1, "cpus_available": 2,
  "schedule": {"learning_rate": 0.02, "n_iter_no_change": 2000, "...": "..."},
  "machine": "x86_64", "platform": "...", "sklearn": "1.9.0", "ordecomp": "0.17.0"
}
```

Step names are `ladder`, `ladder_declustered`, `ebm`, `interactions`, `perf`, `null`
and `detection_floor`. The core fits keep the name `ladder` whatever `max_ladder_depth` is,
so timing records stay comparable across releases. `perf` also records how many pairs
and triples it scanned, which is what its estimate could only bound. Dividing
`estimate_seconds` by `seconds` across your own runs is the accuracy table above for
your data and your machine.

### When a run suggests it

A normal run prints a note at the start when it projects itself past 30 minutes.
The note names the sample count above which that happens at your settings, and
suggests `--jobs -1` when it is running on one worker. At the default settings on one
worker it appears above about 7,600 rows.

The projection is a stored law for one fold's time as a function of the row count,
times the run's fold counts.

The law was fitted to folds of a four-rung ladder, which costs
more than the default two-arm fold, and has not been refitted. On the 8 datasets above a
default fold took 0.31 to 0.79 of it, so the note errs toward appearing on runs that
turn out shorter than projected. A power law fitted to those default folds has a lower
exponent (0.97), set by the patience tail at these sizes, and would under-project the
large runs the note is meant to flag. Treat it as good to a factor of two or three.

It is
used for nothing but the decision to print the note, and the H-statistic ranking is
not part of it.

## What makes a run faster

In the order that costs you least:

1. `--jobs -1` (`n_jobs=-1`). Results are identical to the serial run for any
   worker count; see [Parallelism](usage.md#parallelism). Threads inside one fit
   are not a substitute: on a few thousand rows a fit gains little from extra
   threads, so a serial run leaves most of a multi-core machine idle.
2. `--no-interactions` when you do not need the H-statistic ranking. Its cost
   grows with the trees the full-depth fit keeps and with the square of the feature
   count, and workers do
   not shorten it.
3. `n_repeats=1` rather than 2. Halves the fits, widens the fold error bars and
   the bracket's confidence margins.
4. The schedule itself, last and carefully, because this is the one that changes
   the answer rather than its precision.

The default run is 20 tasks, one per fold and arm, and cannot finish before its single
slowest fit, so the gain from more workers flattens once one long fit is what is left.
Past that the gain comes from pooling runs: the detection floor puts all its runs in
one pool, and `depth_ladders` does the same for your own
([Parallelism](usage.md#parallelism)).

What does not help:

- **A GPU.** There is no GPU path. In the measurement above a boosting iteration
  took 0.3 to 0.4 ms on the depth-1 arm and 0.8 to 1.6 ms on the full model, which
  is below the size at which GPU histogram building pays for its launch overhead.
- **Another boosting library, at these sizes.** Per-iteration times of
  scikit-learn's histogram booster, LightGBM and XGBoost differ by small factors
  on a few thousand rows, and not always in the same direction. That does not
  repay changing the estimator every reported number rests on.
- **More processes for the H-statistic ranking.** It is prediction over anchor
  and background grids, and scikit-learn already threads that across every core.

### Turning the schedule down without fooling yourself

A shorter patience or a lower cap biases the depth-1 reading in the direction
described in [When a fit stops too early](method.md#when-a-fit-stops-too-early):
`N_1` too high. The bracket is protected on the additive side, since `A_lo` takes the
better of the depth-1 arm and the projection, but an under-trained full model lowers
`N_lo`. The check is cheap, though, because early
stopping never changes the trees a fit builds, only when the loop ends. Fit once
at a generous patience, then ask what a shorter one would have given:

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from ordecomp import estimator_config

keep = ("learning_rate", "max_iter", "n_iter_no_change", "l2_regularization",
        "validation_fraction")                    # the scikit-learn parameters of the schedule
cfg = {k: v for k, v in estimator_config().items() if k in keep}
cfg["learning_rate"] = 0.1                        # the depth-1 arm's rate
cfg["n_iter_no_change"] = 5000                    # generous, so the loop runs past the plateau
model = HistGradientBoostingRegressor(max_depth=1, max_leaf_nodes=None,
                                      early_stopping=True, random_state=0, **cfg)
model.fit(X_train, y_train)

scores = np.asarray(model.validation_score_)      # scores[0] is before the first tree
best = int(np.argmax(scores))
keep_at = {500, 2000, best, model.n_iter_}
for trees, pred in enumerate(model.staged_predict(X_test), start=1):
    if trees in keep_at:
        print(trees, round(r2_score(y_test, pred), 4))
```

If the held-out $R^2$ at a few hundred trees is already at the plateau, your data
converges fast and a shorter schedule is safe. If it is still climbing at the
stopping point, it is not.

Set the `ORDECOMP_*` variables before the call that should use them. The schedule is
read once, in the calling process, when a run starts, and travels with every task.

### Large datasets

On a large table the depth-1 arm becomes the binding constraint, because its
iteration count can grow faster than the data does. Run the timing test first. Then
two options, in increasing order of departure from the default:

- Lean on the projection for the additive side. `A_lo` takes the better of the
  depth-1 arm and the full model's additive projection, and the projection does not
  need the depth-1 arm to converge. The interaction-constrained full-depth model
  (`constrained_additive=True`, reported as `N_constrained`) is another additive reading that converges
  in a fraction of the iterations
  ([Constrained additive readings](usage.md#constrained-additive-readings)).
- Give the depth-1 arm its own schedule. Matched hyperparameters match
  capacity per iteration, not convergence, which is the whole reason the shared
  schedule has to be set by the slowest fit. Running each arm to its own
  plateau is defensible as long as you show each one converged, which the check
  above does for the price of one fit per arm.
