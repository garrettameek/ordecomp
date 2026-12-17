"""Suite-wide estimator schedule.

The library default is the converged schedule (learning rate 0.02, and 0.1 for the
depth-1 arm, patience 2000, rollback to the best validation iteration, and an
iteration cap of 1000000 that early stopping should never reach). The unit suite
fits the estimator's arms hundreds of times, so on the default
schedule it would run for tens of minutes.

Nothing here measures a published number. These tests check that planted
structure is recovered, that shapes and schemas hold, and that the CLI reports
what it should, none of which needs a converged fit. So the whole suite, the
perf-importance arms included, runs on a short schedule, and
test_schedule_defaults.py checks the real defaults so a regression in them still fails.

Override locally with ORDECOMP_TEST_FULL_SCHEDULE=1 to run against the defaults.

The tests marked ``slow`` each fit several cross-validated runs and are most of the
suite's wall time. During development run ``pytest -m 'not slow'``. The suite is
compute-bound: every HistGradientBoosting fit already uses all cores through OpenMP,
so ``pytest -n auto`` (pytest-xdist, in the dev extra) trims it only a little and is
optional.
"""
import os

import pytest

FAST_SCHEDULE = {
    "ORDECOMP_LEARNING_RATE": "0.05",
    "ORDECOMP_MAX_ITER": "400",
    "ORDECOMP_N_ITER_NO_CHANGE": "15",
    "ORDECOMP_ROLLBACK": "0",
    # The perf-importance arms read their own ORDECOMP_PERF_* schedule
    # (perf_estimator_config); without these four lines they fit at the converged
    # default and dominate the suite's wall time. test_schedule_defaults.py clears
    # them before pinning the real perf defaults.
    "ORDECOMP_PERF_LEARNING_RATE": "0.05",
    "ORDECOMP_PERF_MAX_ITER": "400",
    "ORDECOMP_PERF_N_ITER_NO_CHANGE": "15",
    "ORDECOMP_PERF_ROLLBACK": "0",
}


@pytest.fixture(autouse=True)
def fast_schedule(monkeypatch):
    """Run every test on the fast schedule, unless ORDECOMP_TEST_FULL_SCHEDULE is set."""
    if os.environ.get("ORDECOMP_TEST_FULL_SCHEDULE"):
        return
    for name, value in FAST_SCHEDULE.items():
        monkeypatch.setenv(name, value)
