"""Check the timing test's estimates (ordecomp.estimate) against measured wall time,
across the coordinates that drive a run's cost: sample count n and feature count p.

For each (n, p) it builds a synthetic dataset, asks the timing test for an estimate of a
step, runs the step, and compares. Use it to see how each step scales and to confirm the
estimates hold on your hardware.

Steps:

* ``core`` (default): the default run's fits, the depth-1 arm, the full model and the
  full model's additive projection on every fold.
* ``perf`` (default): the held-out interaction ranking (``--perf``).
* ``ladder`` (opt-in): the same fits with rungs up to ``--ladder-depth``.
* ``null`` (opt-in): the additive-null calibration of the ladder's rung differences.

Every step is called with the arguments pipeline.analyze() gives it, the repeat count
included.

    python benchmark/time_slow_steps.py                        # small default grid
    python benchmark/time_slow_steps.py --ns 400 800 1600 --ps 10 20 40
    python benchmark/time_slow_steps.py --steps perf --exhaustive-triples
    python benchmark/time_slow_steps.py --steps ladder null --ladder-depth 3

Only numpy/pandas/scikit-learn are needed (no RDKit).
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from ordecomp.ladder import depth_ladder
from ordecomp.perf_importance import performance_interaction_importance
from ordecomp.nulls import additive_null_calibration
from ordecomp import estimate as E


def synth(n, p, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    additive = X["x0"] + 0.7 * X["x1"] if p > 1 else X["x0"]
    inter = 1.2 * np.tanh(X["x0"]) * np.tanh(X["x1"] if p > 1 else X["x0"])
    y = (additive + inter + rng.normal(0, 0.4, n)).values
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", type=int, nargs="+", default=[400, 800])
    parser.add_argument("--ps", type=int, nargs="+", default=[8, 14, 20])
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=2,
                    help="the analysis's repeat count, which the null and perf steps inherit")
    parser.add_argument("--full-depth", type=int, default=8)
    parser.add_argument("--ladder-depth", dest="max_ladder_depth", type=int, default=3,
                    help="deepest rung of the ladder and null steps (default 3)")
    parser.add_argument("--n-null", type=int, default=8)
    parser.add_argument("--exhaustive-triples", action="store_true")
    parser.add_argument("--steps", nargs="+", default=["core", "perf"],
                    choices=["core", "ladder", "perf", "null"])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default="results/benchmark_estimator.csv")
    options = parser.parse_args()

    rows = []

    def add(step, n, p, est, act):
        rows.append(dict(step=step, n=n, p=p, est_s=round(est, 1), actual_s=round(act, 1),
                         ratio=round(est / act, 2)))
        print(rows[-1], flush=True)

    def fits(X, y, max_ladder_depth):
        """Estimate, then run, the cross-validated fits at ``max_ladder_depth`` with the bracket."""
        run_kwargs = dict(
            max_ladder_depth=max_ladder_depth,
            full_depth=options.full_depth,
            n_splits=options.n_splits,
            n_repeats=options.n_repeats,
            random_state=0,
        )
        estimate, _ = E.estimate_fits(X, y, n_jobs=options.jobs, bracket=True, **run_kwargs)
        start_time = time.perf_counter()
        result = depth_ladder(X, y, n_jobs=options.jobs, bracket=True, **run_kwargs)
        return estimate, time.perf_counter() - start_time, result

    for n in options.ns:
        for p in options.ps:
            X, y = synth(n, p)
            if "core" in options.steps:
                estimate, actual, _ = fits(X, y, 1)
                add("core", n, p, estimate, actual)
            if "ladder" in options.steps or "null" in options.steps:
                estimate, actual, result = fits(X, y, options.max_ladder_depth)
                if "ladder" in options.steps:
                    add("ladder", n, p, estimate, actual)
            if "perf" in options.steps:
                estimate, _ = E.estimate_perf(
                    X,
                    y,
                    n_splits=options.n_splits,
                    n_repeats=options.n_repeats,
                    exhaustive_triples=options.exhaustive_triples,
                    n_jobs=options.jobs,
                    random_state=0,
                )
                start_time = time.perf_counter()
                performance_interaction_importance(
                    X, y, n_splits=options.n_splits, n_repeats=options.n_repeats,
                    exhaustive_triples=options.exhaustive_triples,
                    n_jobs=options.jobs, random_state=0)
                add("perf", n, p, estimate, time.perf_counter() - start_time)
            if "null" in options.steps:
                run_kwargs = dict(
                    n_null=options.n_null,
                    max_ladder_depth=options.max_ladder_depth,
                    full_depth=options.full_depth,
                    n_splits=options.n_splits,
                    n_repeats=options.n_repeats,
                    n_jobs=options.jobs,
                    random_state=0,
                )
                estimate, _ = E.estimate_null(X, y, **run_kwargs)
                start_time = time.perf_counter()
                additive_null_calibration(X, y, observed_D=result.D,
                                          keys=[k for k in result.D if k != "D1"], **run_kwargs)
                add("null", n, p, estimate, time.perf_counter() - start_time)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(options.out) or ".", exist_ok=True)
    df.to_csv(options.out, index=False)
    print("\n" + df.to_string(index=False))
    print(f"\nestimator est/actual: median {df.ratio.median():.2f}, "
          f"range {df.ratio.min():.2f}–{df.ratio.max():.2f}  (1.0 = perfect)")
    print(f"wrote {options.out}")


if __name__ == "__main__":
    main()
