"""The runtime estimator counts what the pipeline runs, and the advice scales sensibly.

The live timings are replaced by constants wherever a count is what is being tested,
so these checks do not depend on the machine. One end-to-end test runs the real
timing test through the CLI on a tiny problem.
"""
import numpy as np
import pandas as pd
import pytest

from ordecomp import estimate as E
from ordecomp.cli import build_parser, main


def _xy(n=160, p=5, seed=0):
    """Normal features and a response with two main effects and their product."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    y = X.x0 + 0.7 * X.x1 + X.x0 * X.x1 + rng.normal(scale=0.3, size=n)
    return X, y.to_numpy()


def test_null_estimate_scales_with_repeats_draws_and_workers(monkeypatch):
    X, y = _xy()
    monkeypatch.setattr(E, "effective_workers", lambda n_jobs: 1 if n_jobs in (None, 1) else 4)
    fit_kwargs = dict(max_ladder_depth=2, full_depth=3, n_splits=5, fold_seconds=2.0)
    base, _ = E.estimate_null(X, y, n_null=8, n_repeats=1, **fit_kwargs)
    twice, _ = E.estimate_null(X, y, n_null=8, n_repeats=2, **fit_kwargs)
    more, _ = E.estimate_null(X, y, n_null=16, n_repeats=1, **fit_kwargs)
    parallel, _ = E.estimate_null(X, y, n_null=8, n_repeats=1, n_jobs=-1, **fit_kwargs)
    # 8 draws x 5 folds x 2 s = 80 s, plus the one mean-function fit (small here)
    assert 80 <= base < 85
    assert twice - base == pytest.approx(80, abs=2)     # the null runs at n_repeats
    assert more - base == pytest.approx(80, abs=2)
    assert base - parallel == pytest.approx(60, abs=2)       # 80 s over 4 workers is 20 s


def test_workers_beyond_the_task_count_do_not_help():
    assert E._wall(3, 10.0, 8) == pytest.approx(10.0)
    assert E._wall(25, 10.0, 4) == pytest.approx(62.5)
    assert E._wall(0, 10.0, 4) == 0.0


def test_effective_workers_follows_joblib_not_os_cpu_count(monkeypatch):
    import joblib
    monkeypatch.setattr(joblib, "cpu_count", lambda *a, **k: 3)
    monkeypatch.setattr(
        joblib, "effective_n_jobs", lambda n: 3 if n == -1 else (2 if n == -2 else n)
    )
    assert E.effective_workers(1) == 1 and E.effective_workers(None) == 1
    assert E.effective_workers(-1) == 3
    assert E.effective_workers(-2) == 2          # joblib: all but one
    assert E.effective_workers(64) == 3          # more processes than CPUs is not more speed


def test_fits_estimate_counts_folds_and_runs():
    X, y = _xy()
    one, detail = E.estimate_fits(X, y, n_splits=5, n_repeats=2, fold_seconds=3.0)
    floor, _ = E.estimate_fits(X, y, n_splits=5, n_repeats=2, fold_seconds=3.0, n_runs=21)
    assert one == pytest.approx(30.0) and floor == pytest.approx(630.0)
    assert "10 folds" in detail


def test_perf_counts_match_a_real_scan(monkeypatch):
    from ordecomp.perf_importance import performance_interaction_importance
    # conftest shortens the two arms' schedule only; the perf arms read their own
    for k, value in dict(LEARNING_RATE="0.05", MAX_ITER="200", N_ITER_NO_CHANGE="10", ROLLBACK="0").items():
        monkeypatch.setenv(f"ORDECOMP_PERF_{k}", value)
    X, y = _xy(n=150, p=5)
    unit_counts = E.perf_unit_counts(5)
    perf = performance_interaction_importance(X, y, n_splits=3, n_repeats=1, n_boot=0)
    assert len(perf.pairwise) == unit_counts["n_pairs"] == 10
    assert len(perf.threeway) <= unit_counts["n_triples"]          # an upper bound, by design
    assert unit_counts["triples_are_upper_bound"]
    exhaustive = E.perf_unit_counts(5, exhaustive_triples=True)
    assert exhaustive["n_triples"] == 10 and not exhaustive["triples_are_upper_bound"]


def test_advice_threshold_moves_the_right_way():
    no_null = E.run_fold_equivalents(n_splits=5, n_repeats=2)       # the default run
    with_null = E.run_fold_equivalents(n_splits=5, n_repeats=2, run_null=True)
    assert no_null == pytest.approx((20.0, 0.0))         # (observed folds, null folds)
    assert with_null == pytest.approx((20.0, 250.0))
    assert E.advisory_n(*with_null) < E.advisory_n(*no_null)
    assert E.timing_advice(50, *no_null) is None
    message = E.timing_advice(5000, *with_null)
    assert message and "--timing-test" in message and f"n={E.advisory_n(*with_null)}" in message
    # the threshold is where the projection crosses the limit
    threshold_n = E.advisory_n(*with_null)
    assert E.timing_advice(threshold_n, *with_null) is None and E.timing_advice(
        threshold_n + 1, *with_null
    )
    # a null fold is priced below an observed fold over the range the reference covers
    assert E.projected_seconds(2000, 0, 10) < E.projected_seconds(2000, 10, 0)


def test_the_reference_projection_matches_the_run_it_was_fitted_to():
    # The law's own configuration: a four-rung ladder with a
    # 25-draw null on 1,200 rows, one worker, measured at 24.3 min on a quiet machine.
    projected = E.projected_seconds(1200, 20.0, 250.0)
    assert 0.5 * 24.3 * 60 < projected < 2.0 * 24.3 * 60


def test_the_reference_projection_is_on_the_safe_side_for_the_default_fold():
    """benchmark/fold_times_0.13.0.csv holds default folds (depth-1 arm, full model
    and projection) measured on eight series. The law was fitted to four-rung
    folds, so it must sit at or above every one of them, and within about a factor of
    three."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "benchmark" / "fold_times_0.13.0.csv"
    if not path.exists():
        pytest.skip("benchmark/fold_times_0.13.0.csv is not in this checkout")
    fold_times = pd.read_csv(path, dtype={"rung": str})
    fold_times = fold_times[
        (fold_times.kind == "observed") & fold_times.rung.isin(["1", "8+projection"])
    ]
    fold = fold_times.groupby(["series", "n", "fold"]).seconds.sum().groupby(["series", "n"]).mean()
    assert len(fold) == 8
    for (series, n), seconds in fold.items():
        projected = E.projected_seconds(int(n), 1.0, 0.0)
        assert 0.3 * projected < seconds <= projected, (series, n, seconds, projected)


def test_ladder_wall_is_bounded_by_the_longest_fit():
    assert E._fits_wall(1, 10, 2.0, 1) == pytest.approx(20.0)             # serial: the work
    assert E._fits_wall(1, 10, 2.0, 4) == pytest.approx(5.0)              # work / workers
    assert E._fits_wall(1, 10, 2.0, 28) == pytest.approx(2.8)             # one long fit is left
    assert E._fits_wall(21, 10, 2.0, 28, pooled=True) == pytest.approx(15.0)
    assert E._fits_wall(21, 10, 2.0, 28) == pytest.approx(21 * 2.8)       # one after another


def _flat(result):
    """Every number of a ladder result as one string, so two runs can be compared exactly."""
    return repr(
        (
            result.D,
            result.D_std,
            result.bracket.full_scores.r2_folds,
            result.bracket.n_iter,
            result.bracket.n_kept,
            result.bracket.n_capped,
            result.selected_depths,
            result.r2_constrained,
            {depth: rung.r2_folds for depth, rung in result.scores_by_depth.items()},
        )
    )


@pytest.mark.slow
def test_parallel_fits_and_pooled_runs_change_no_number():
    from ordecomp import depth_ladders, depth_ladder
    X, y = _xy(n=220, p=5)
    X_second, y_second = _xy(n=180, p=4, seed=3)
    fit_kwargs = dict(max_ladder_depth=2, full_depth=4, n_splits=3)
    first = dict(X=X, y=y, n_repeats=2, random_state=1, constrained_depths=(1, 2), **fit_kwargs)
    second = dict(X=X_second, y=y_second, n_repeats=1, random_state=7, **fit_kwargs)
    serial = [_flat(depth_ladder(**first)), _flat(depth_ladder(**second))]
    assert _flat(depth_ladder(n_jobs=2, **first)) == serial[0]  # scheduling is not a result
    for jobs in (1, 2):
        assert [
            _flat(result) for result in depth_ladders([first, second], n_jobs=jobs)
        ] == serial


def test_pooled_detection_floor_equals_one_run_at_a_time():
    """detection_floor in a worker pool gives exactly the numbers of one run at a time, and
    fitting intermediate depths changes none of them."""
    from ordecomp import depth_ladder, result_summary
    from ordecomp.calibration import detection_floor
    from ordecomp.synthetic import planted_with_target
    fit_kwargs = dict(max_ladder_depth=1, full_depth=3, n_splits=3, n_repeats=1)
    got = detection_floor(n_samples=200, n_features=4, r2_ceiling=0.6, N_true_grid=(0.0, 0.3),
                          n_draws=2, random_state=0, n_jobs=2, **fit_kwargs)
    rows = []
    for planted_share in (0.0, 0.3):
        for draw in range(2):
            X, y, _ = planted_with_target(N_true=planted_share, r2_ceiling=0.6, n_samples=200,
                                          n_features=4, order=2, seed=100 * draw)
            rows.append(
                (
                    100.0 * planted_share,
                    result_summary(depth_ladder(X, y, random_state=draw, **fit_kwargs))[
                        "N_1"
                    ],
                )
            )
    want = pd.DataFrame(rows, columns=["N_true", "N_1"]).groupby("N_true").N_1.mean()
    assert np.allclose(got.set_index("N_true").N_hat_mean, want, rtol=0, atol=0)
    # the two arms are the default, and rungs at intermediate depths change no row
    grid = dict(n_samples=200, n_features=4, r2_ceiling=0.6, N_true_grid=(0.0, 0.3), n_draws=2,
                random_state=0, full_depth=3, n_splits=3, n_repeats=1)
    pd.testing.assert_frame_equal(detection_floor(**grid), got, check_exact=True)
    pd.testing.assert_frame_equal(
        detection_floor(max_ladder_depth=2, **grid), got, check_exact=True
    )


def test_interactions_estimate_counts_the_partial_dependence_evaluations():
    X, y = _xy(n=200, p=6)
    seconds, detail = E.estimate_interactions(X, y, full_depth=3)
    assert seconds > 0
    assert f"{6 + 15 + 20} partial-dependence" in detail      # 6 singles, 15 pairs, C(6,3) triples


def test_timing_test_flag():
    p = build_parser()
    assert p.parse_args(["d.csv", "--y-col", "y", "--timing-test"]).estimate_only
    assert not p.parse_args(["d.csv", "--y-col", "y"]).estimate_only


def _csv(tmp_path, n=200, p=4):
    """Write the ``_xy`` data to a CSV with the response in column y, and return its path."""
    X, y = _xy(n=n, p=p)
    X["y"] = y
    csv_path = tmp_path / "d.csv"
    X.to_csv(csv_path, index=False)
    return csv_path


def test_timing_test_runs_without_the_analysis(tmp_path, capsys):
    """The default run's steps: the core fits and the H-statistic ranking."""
    csv_path, out = _csv(tmp_path), tmp_path / "o"
    exit_code = main(
        [
            str(csv_path),
            "--features",
            "--y-col",
            "y",
            "--out",
            str(out),
            "--timing-test",
            "--full-depth",
            "3",
            "--n-splits",
            "3",
            "--n-repeats",
            "2",
            "--no-figures",
            "--no-ceiling",
        ]
    )
    assert exit_code == 0
    stderr_text = capsys.readouterr().err
    assert "estimated core fits:" in stderr_text and "6 folds" in stderr_text  # 3 folds x 2 repeats
    assert "estimated H-statistic ranking:" in stderr_text and "estimated total:" in stderr_text
    assert "null" not in stderr_text                             # the null is opt-in
    assert not out.exists()                              # nothing was analyzed or written


def test_timing_test_prices_the_opt_in_null(tmp_path, capsys):
    """With --null, the timing test prints an estimate for the null calibration at the run's own
    number of folds."""
    csv_path, out = _csv(tmp_path), tmp_path / "o"
    exit_code = main(
        [
            str(csv_path),
            "--features",
            "--y-col",
            "y",
            "--out",
            str(out),
            "--timing-test",
            "--ladder-depth",
            "2",
            "--full-depth",
            "3",
            "--n-splits",
            "3",
            "--n-repeats",
            "2",
            "--n-null",
            "4",
            "--null",
            "--no-figures",
            "--no-ceiling",
        ]
    )
    assert exit_code == 0
    stderr_text = capsys.readouterr().err
    assert "estimated core fits:" in stderr_text and "estimated null calibration:" in stderr_text
    assert "4 null runs of 6 folds" in stderr_text           # the null runs at the run's repeats


def test_workers_fit_on_the_callers_schedule_not_the_one_they_were_started_with(monkeypatch):
    """A joblib pool outlives a change to ORDECOMP_*: the schedule has to travel with the
    task. Before it did, a pool started under one schedule silently kept fitting on it."""
    import warnings
    from ordecomp import depth_ladder
    from ordecomp.nulls import additive_null_calibration
    X, y = _xy(n=200, p=4)
    fit_kwargs = dict(max_ladder_depth=2, full_depth=3, n_splits=3, n_repeats=1, random_state=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monkeypatch.setenv("ORDECOMP_MAX_ITER", "3")
        depth_ladder(X, y, n_jobs=2, **fit_kwargs)                 # the pool starts here
        monkeypatch.setenv("ORDECOMP_MAX_ITER", "400")
        serial = depth_ladder(X, y, n_jobs=1, **fit_kwargs)
        pooled = depth_ladder(X, y, n_jobs=2, **fit_kwargs)
        assert _flat(pooled) == _flat(serial)
        assert max(max(value) for value in pooled.bracket.n_iter.values()) > 3
        first = additive_null_calibration(
            X, y, observed_D=serial.D, n_null=3, n_jobs=1, **fit_kwargs
        )
        second = additive_null_calibration(
            X, y, observed_D=serial.D, n_null=3, n_jobs=2, **fit_kwargs
        )
        assert first.null_draws == second.null_draws and first.p_value == second.p_value


def test_a_fold_is_timed_as_loaded_as_the_run_will_be(monkeypatch):
    """With several workers the unit is scaled by how much it slows when every worker
    is busy; alone, or when the loaded copies are no slower, it is left as measured."""
    X, y = _xy(n=150, p=4)
    fit_kwargs = dict(max_ladder_depth=1, full_depth=2, n_splits=3)
    monkeypatch.setattr(E, "_timed_fold", lambda *a, **k: 2.0)
    assert E.time_fold(X, y, workers=1, **fit_kwargs) == pytest.approx(2.0)
    monkeypatch.setattr(E, "_load_factor", lambda task, alone, workers: 1.25)
    assert E.time_fold(X, y, workers=4, **fit_kwargs) == pytest.approx(2.5)
    monkeypatch.undo()
    assert E._load_factor(None, 3.0, 1) == 1.0            # one worker: nothing to load


@pytest.mark.slow
def test_a_run_stores_what_each_step_took_beside_its_estimate(tmp_path, capsys):
    """A full run writes, for each step, the seconds it took and the seconds estimated
    beforehand to the summary's timing record."""
    import json
    X, y = _xy(n=200, p=4)
    X["y"] = y
    csv_path = tmp_path / "d.csv"
    X.to_csv(csv_path, index=False)
    out = tmp_path / "o"
    exit_code = main(
        [
            str(csv_path),
            "--features",
            "--y-col",
            "y",
            "--out",
            str(out),
            "--ladder-depth",
            "2",
            "--full-depth",
            "3",
            "--n-splits",
            "3",
            "--n-repeats",
            "1",
            "--n-null",
            "2",
            "--no-figures",
            "--no-ceiling",
            "--detection-floor",
            "--floor-draws",
            "1",
            "--null",
        ]
    )
    assert exit_code == 0
    stderr_text = capsys.readouterr().err
    assert "estimated total:" in stderr_text                       # known before the steps run
    timing = json.load(open(out / "d_summary.json"))["timing"]
    steps = timing["steps"]
    for step in ("ladder", "interactions", "null", "detection_floor"):
        assert steps[step]["seconds"] > 0 and steps[step]["estimate_seconds"] > 0, step
    assert steps["interactions"]["trees_kept"] > 0
    assert timing["workers"] == 1 and timing["schedule"]["learning_rate"] > 0
    assert timing["total_seconds"] >= steps["ladder"]["seconds"]
    assert timing["estimate_overhead_seconds"] > 0 and timing["ordecomp"]


def test_the_default_run_stores_an_estimate_beside_what_each_step_took(tmp_path, capsys):
    import json
    csv_path, out = _csv(tmp_path), tmp_path / "o"
    assert main([str(csv_path), "--features", "--y-col", "y", "--out", str(out),
                 "--full-depth", "3", "--n-splits", "3", "--n-repeats", "1",
                 "--no-figures", "--no-ceiling"]) == 0
    assert "estimated total:" in capsys.readouterr().err   # known before the steps run
    timing = json.load(open(out / "d_summary.json"))["timing"]
    steps = timing["steps"]
    assert set(steps) == {"ladder", "interactions"}        # the core fits keep the name "ladder"
    for step in steps:
        assert steps[step]["seconds"] > 0 and steps[step]["estimate_seconds"] > 0, step
    assert timing["estimate_overhead_seconds"] > 0
    assert timing["total_seconds"] >= steps["ladder"]["seconds"] + steps["interactions"]["seconds"]


def test_a_run_of_the_core_fits_alone_is_timed_but_not_estimated(tmp_path):
    import json
    X, y = _xy(n=150, p=4)
    X["y"] = y
    csv_path = tmp_path / "d.csv"
    X.to_csv(csv_path, index=False)
    out = tmp_path / "o"
    assert main([str(csv_path), "--features", "--y-col", "y", "--out", str(out),
                 "--full-depth", "2", "--n-splits", "3", "--n-repeats", "1",
                 "--no-interactions", "--no-figures", "--no-ceiling"]) == 0
    timing = json.load(open(out / "d_summary.json"))["timing"]
    assert timing["steps"]["ladder"]["seconds"] > 0
    assert "estimate_seconds" not in timing["steps"]["ladder"]   # two of ten folds is too dear here
    assert timing["estimate_overhead_seconds"] == 0
