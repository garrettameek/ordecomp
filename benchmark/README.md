# Runtime benchmarks

Two scripts, both for the runtime side of the package. Neither produces a number the
tabular-regression paper reports.

## `time_slow_steps.py`: is the timing test right on this machine?

Times a step across the coordinates that drive its cost, sample count `n` and feature
count `p`, and compares each measured wall time with the estimate the timing test gives
(`ordecomp.estimate`). Each step is called as the pipeline calls it, at the analysis's
`--n-repeats` (default 2). The data are synthetic, so it needs only numpy, pandas and
scikit-learn.

```bash
python benchmark/time_slow_steps.py                        # core fits and --perf, small grid
python benchmark/time_slow_steps.py --ns 400 800 1600 --ps 10 20 40
python benchmark/time_slow_steps.py --steps perf --exhaustive-triples
python benchmark/time_slow_steps.py --steps ladder null --ladder-depth 3
```

The default steps are the default run's core fits (the depth-1 arm, the full model and
the full model's additive projection) and the held-out interaction ranking. The ladder
and its null are opt-in here as they are on the command line. Results are written to
`results/benchmark_estimator.csv`, which git ignores.

## `time_folds.py`: what does a fold cost, fit by fit?

Times the first two cross-validation folds of a run on each of a set of feature tables,
one fit at a time: the two arms, the additive projection, the optional rungs at depth 2
and 3, and the same fits on an additive-null response.

```bash
python benchmark/time_folds.py --fmat DIR --out benchmark/fold_times_0.13.0.csv
```

`fold_times_0.13.0.csv` is the saved measurement behind the documentation's timing
tables, with the versions, machine and schedule in `fold_times_0.13.0.json`. It was
taken at ordecomp 0.13.0 on eight feature tables of 20 descriptors and 615 to 3,657 rows,
in one process on an otherwise idle two-core machine. The file keeps the version it was
measured at. `docs/check_numbers.py` regenerates the tables from it and checks every number
the timing pages quote, so a new measurement is adopted by replacing the file and
running:

```bash
python docs/check_numbers.py --write-fragments
python docs/check_numbers.py
```
