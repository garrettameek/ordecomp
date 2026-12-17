"""Time one CV fold of the default run, fit by fit, on a set of feature tables.

For each table it takes the first folds of the 5-fold split a run would use (seed 0),
exactly as ``ordecomp.estimate.time_fold`` picks them. Per fold it times, at the
default schedule and one at a time:

* the depth-1 arm and the full model, the two arms of the default run;
* the full model again with its additive projection (``8+projection``), so the
  projection's cost is the difference;
* the rungs at depth 2 and 3, which only the opt-in ladder fits.

It then builds one additive-null response as ``ordecomp.nulls.ladder_null_calibration``
builds them, and times the same fits on it (``null_response``): the unit of the opt-in
null calibration. ``null_mean_fit`` is the one depth-1 fit on all the data that the null
starts with.

    python benchmark/time_folds.py --fmat DIR --out benchmark/fold_times_0.13.0.csv

``DIR`` holds ``<NAME>_X.csv`` (a feature table) and ``<NAME>_y.npy`` (the response) for
every ``NAME`` given with ``--series``. The file in this directory,
``fold_times_0.13.0.csv``, is the measurement the documentation's timing tables are
generated from (``python docs/check_numbers.py --write-fragments``). It was taken on eight
feature tables of 20 descriptors and 615 to 3,657 rows, in one process on an otherwise
idle two-core machine. ``fold_times_0.13.0.json``
records the versions, the machine and the schedule.

Run it on a quiet machine: a second job on the same cores changes every number.
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import RepeatedKFold

import ordecomp
from ordecomp.boosting import _make_gbm, estimator_config
from ordecomp.folds import _fit_on_fold

REFERENCE_SERIES = ["CHEMBL2835_Ki", "CHEMBL1862_Ki", "CHEMBL262_Ki", "CHEMBL287_Ki",
                    "CHEMBL228_Ki", "CHEMBL235_EC50", "CHEMBL236_Ki", "CHEMBL234_Ki"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fmat", required=True, help="directory of <NAME>_X.csv and <NAME>_y.npy")
    parser.add_argument("--series", nargs="+", default=REFERENCE_SERIES)
    parser.add_argument("--out", default="benchmark/fold_times.csv")
    parser.add_argument("--full-depth", type=int, default=8)
    parser.add_argument("--folds", type=int, default=2, help="folds timed per table (default 2)")
    options = parser.parse_args()

    cfg = estimator_config()
    full = options.full_depth
    rows = []

    def timed(X, y, tr, te, key, seed, bracket=False):
        start_time = time.perf_counter()
        fit = _fit_on_fold(X, y, tr, te, key, full, seed, cfg, bracket)
        return time.perf_counter() - start_time, fit

    def record(series, X, kind, fold, rung, seconds, n_iter, kept):
        rows.append(dict(series=series, n=len(X), p=X.shape[1], kind=kind, fold=fold,
                         rung=str(rung), seconds=round(seconds, 3), n_iter=int(n_iter),
                         kept=int(kept)))

    for series_name in options.series:
        X = pd.read_csv(os.path.join(options.fmat, f"{series_name}_X.csv")).reset_index(drop=True)
        y = np.load(os.path.join(options.fmat, f"{series_name}_y.npy")).astype(float)
        splits = list(RepeatedKFold(n_splits=5, n_repeats=1, random_state=0).split(X))[
            : options.folds
        ]
        for i, (train_rows, test_rows) in enumerate(splits):
            for key in (1, 2, 3, full):
                fit_seconds, fit = timed(X, y, train_rows, test_rows, key, i)
                record(series_name, X, "observed", i, key, fit_seconds, fit["n_iter"], fit["kept"])
            fit_seconds, fit = timed(X, y, train_rows, test_rows, full, i, bracket=True)
            record(
                series_name,
                X,
                "observed",
                i,
                f"{full}+projection",
                fit_seconds,
                fit["n_iter"],
                fit["kept"],
            )

        # one additive-null response, as ladder_null_calibration builds it at null_depth = 1
        start_time = time.perf_counter()
        additive_model = _make_gbm(1, random_state=0).fit(X, y)
        record(
            series_name,
            X,
            "null_mean_fit",
            -1,
            1,
            time.perf_counter() - start_time,
            additive_model.n_iter_,
            additive_model.n_iter_,
        )
        f_add = additive_model.predict(X)
        y_null = f_add + np.random.default_rng(0).permutation(y - f_add)
        splits = list(RepeatedKFold(n_splits=5, n_repeats=1, random_state=1).split(X))[
            : options.folds
        ]
        for i, (train_rows, test_rows) in enumerate(splits):
            for key in (1, 2, 3, full):
                fit_seconds, fit = timed(X, y_null, train_rows, test_rows, key, 1 + i)
                record(
                    series_name, X, "null_response", i, key, fit_seconds, fit["n_iter"], fit["kept"]
                )

        os.makedirs(os.path.dirname(options.out) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(
            options.out, index=False
        )  # after every table: a crash keeps the rest
        print(f"{series_name}: n = {len(X)}, done", flush=True)

    meta = dict(ordecomp=ordecomp.__version__, sklearn=sklearn.__version__, numpy=np.__version__,
                pandas=pd.__version__, python=platform.python_version(), machine=platform.machine(),
                platform=platform.platform(), cpus=os.cpu_count(), schedule=cfg,
                date=time.strftime("%Y-%m-%d"))
    with open(os.path.splitext(options.out)[0] + ".json", "w") as handle:
        json.dump(meta, handle, indent=1, default=str)
    print(f"wrote {options.out}")


if __name__ == "__main__":
    main()
