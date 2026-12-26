"""The bracket (bracket=True): off by default in depth_ladder and
inert, bounds a planted nonadditive fraction, with the projection leak kept small and a noise ceiling
estimate. The reported bracket is [N_lo, N_up], with the fold-mean N_lo_mean beside it.
N_lo, N_up and A_lo carry the one-sided margin (the names of docs/method.md); the
fold-mean versions are N_lo_mean, N_up_mean and A_lo_mean."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from ordecomp.bracket import nonadditivity_bracket
from ordecomp.ladder import depth_ladder
from ordecomp.projection import cv_mean_lcb
from ordecomp.result import result_summary


def _planted(n=1500, p=6, share=0.30, seed=0):
    """Additive part plus one pairwise product with a known share of Var(f); Gaussian
    noise at R2 ceiling 0.8. Returns X, y, the realized nonadditive share of Var(f)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    additive = X.x0 + np.sin(1.5 * X.x1) + 0.5 * X.x2 ** 2
    inter = X.x3 * X.x4
    additive, inter = additive - additive.mean(), inter - inter.mean()
    additive, inter = additive / additive.std(), inter / inter.std()
    signal = np.sqrt(1 - share) * additive + np.sqrt(share) * inter
    y = signal + rng.normal(scale=0.5, size=n)
    n_true = float(np.var(np.sqrt(share) * inter) / np.var(signal))
    return X, y.to_numpy(), n_true


def test_off_by_default_and_inert():
    X, y, _ = _planted(n=400)
    fit_kwargs = dict(max_ladder_depth=1, full_depth=4, n_splits=2, n_repeats=1)
    first = depth_ladder(X, y, **fit_kwargs)
    second = depth_ladder(X, y, **fit_kwargs, bracket=False)
    assert first.bracket.N_lo is None and first.bracket.N_up is None and first.bracket.A_lo is None
    assert first.bracket.N_up_mean is None and first.bracket.A_lo_mean is None
    assert first.D == second.D and first.bracket.R2_full == second.bracket.R2_full
    row = result_summary(first)
    assert np.isnan(row["N_lo"]) and np.isnan(row["N_up"]) and np.isnan(row["noise_ceiling"])
    assert np.isnan(row["N_up_mean"]) and np.isnan(row["A_lo_mean"])


def test_bracket_brackets_a_planted_share():
    """On a planted interaction the reported bracket holds the true share, and the summary row
    repeats the result's numbers."""
    X, y, n_true = _planted()
    result = depth_ladder(X, y, max_ladder_depth=1, full_depth=5, n_splits=3, n_repeats=1,
                              bracket=True)
    assert result.bracket.N_lo is not None and result.bracket.N_up is not None
    # N_lo carries the margin, as N_up does; N_lo_mean is the fold mean
    assert result.bracket.N_lo == result.bracket.N_lo_conf()
    assert 0.0 <= result.bracket.N_lo <= result.bracket.N_lo_mean <= result.bracket.N_up <= 1.0
    # the reported bracket [N_lo, N_up] holds the planted share
    assert result.bracket.N_lo <= n_true <= result.bracket.N_up
    # the fold-mean bounds hold in expectation; allow a few points on either side
    assert result.bracket.N_lo_mean <= n_true + 0.05
    assert result.bracket.N_up_mean >= n_true - 0.05
    assert result.bracket.projection_leak < 0.02
    assert result.bracket.noise_ceiling == 1.0
    # the slack is subtracted: N_lo_mean is gain minus slack over the ceiling, and it is
    # small on a clean planted problem
    assert result.bracket.bracket_slack is not None and 0.0 <= result.bracket.bracket_slack < result.bracket.bracket_gain
    assert result.bracket.N_lo_mean == pytest.approx(
        (result.bracket.bracket_gain - result.bracket.bracket_slack) / result.bracket.noise_ceiling
    )
    row = result_summary(result)
    assert row["N_lo"] == pytest.approx(100 * result.bracket.N_lo) and row["N_up"] == pytest.approx(
        100 * result.bracket.N_up
    )
    assert row["N_lo_mean"] == pytest.approx(100 * result.bracket.N_lo_mean)
    assert row["A_lo_mean"] == pytest.approx(
        max(result.D["D1"], result.bracket.r2_projection_train_rows))
    assert row["r2_projection_train_rows"] == pytest.approx(result.bracket.r2_projection_train_rows)
    assert row["A_lo"] == pytest.approx(result.bracket.A_lo_lcb())


def test_additive_truth_gives_a_bracket_at_zero():
    X, y, _ = _planted(share=0.0)
    # the generator's noise puts the explainable fraction at 0.8; at a ceiling of 1 the
    # upper bound is loose (about 1 - 0.77), with the true ceiling it closes on zero
    loose = depth_ladder(X, y, max_ladder_depth=1, full_depth=5, n_splits=3, n_repeats=1,
                         bracket=True).bracket
    result = depth_ladder(X, y, max_ladder_depth=1, full_depth=5, n_splits=3, n_repeats=1,
                              bracket=True, noise_ceiling=0.8).bracket
    assert loose.N_lo == 0.0 and result.N_lo == 0.0 and loose.N_lo_mean == 0.0
    # the fold-mean bound closes on zero; the per-dataset bound adds the margin on top
    assert loose.N_up_mean > 0.15 and result.N_up_mean < 0.10
    assert result.N_up >= result.N_up_mean


def test_noise_ceiling_tightens_n_up_and_a_bad_ceiling_is_discarded():
    X, y, _ = _planted(n=600)
    fit_kwargs = dict(max_ladder_depth=1, full_depth=4, n_splits=2, n_repeats=1, bracket=True)
    base = depth_ladder(X, y, **fit_kwargs).bracket
    tight = depth_ladder(X, y, **fit_kwargs, noise_ceiling=0.9).bracket
    assert tight.noise_ceiling == 0.9 and tight.N_up < base.N_up
    assert tight.N_up_mean < base.N_up_mean
    # the raw gain is ceiling-free; N_lo_mean subtracts a slack that shrinks with the
    # ceiling, so a tighter ceiling can only raise it above gain-over-ceiling scaling
    assert tight.bracket_gain == pytest.approx(base.bracket_gain)
    assert tight.N_lo_mean >= base.N_lo_mean / 0.9 - 1e-12
    assert tight.bracket_slack <= base.bracket_slack + 1e-12
    bad_ceiling = depth_ladder(X, y, **fit_kwargs, noise_ceiling=base.R2_full * 0.5).bracket
    assert (
        bad_ceiling.noise_ceiling == 1.0
        and bad_ceiling.N_up == base.N_up
        and bad_ceiling.N_up_mean == base.N_up_mean
    )


def test_bracket_is_pickle_safe_across_workers():
    X, y, _ = _planted(n=500)
    fit_kwargs = dict(max_ladder_depth=1, full_depth=4, n_splits=2, n_repeats=1, bracket=True)
    first = depth_ladder(X, y, **fit_kwargs, n_jobs=1)
    try:
        second = depth_ladder(X, y, **fit_kwargs, n_jobs=2)
    finally:
        # release the reusable worker pool: a later test that sets ORDECOMP_* in the
        # environment must not inherit workers started before
        from joblib.externals.loky import get_reusable_executor
        get_reusable_executor().shutdown(wait=True)
    # equal to rounding, not bitwise: the projection's ridge and spline steps go through
    # BLAS, and a worker process runs BLAS with a different thread count than the parent,
    # so summation order differs in the last bit. The two arms' own R2 values are
    # bitwise equal across n_jobs (histogram boosting does not use BLAS).
    assert first.bracket.bracket_gain_folds == pytest.approx(second.bracket.bracket_gain_folds, abs=1e-9)
    assert first.bracket.bracket_slack_folds == pytest.approx(second.bracket.bracket_slack_folds, abs=1e-9)
    assert first.bracket.r2_projection_folds == pytest.approx(second.bracket.r2_projection_folds, abs=1e-9)
    assert first.D == second.D and first.bracket.R2_full == second.bracket.R2_full


def test_slack_term_is_the_documented_product_and_clips():
    from ordecomp.projection import slack
    # 2 sqrt(Var(q~) / Var y) sqrt(R2_ceiling - R2(f~)), second factor clipped at zero
    assert slack(0.0004, 0.5, 1.0) == pytest.approx(2 * 0.02 * np.sqrt(0.5))
    assert slack(0.0004, 0.5, 0.8) < slack(0.0004, 0.5, 1.0)     # a tighter ceiling shrinks it
    assert slack(0.0004, 0.95, 0.9) == 0.0                        # projection above the ceiling
    assert slack(0.0, 0.5, 1.0) == 0.0                            # complete projection, no slack


def test_projection_passes_only_run_while_the_leak_is_above_target(monkeypatch):
    import ordecomp.projection as B
    from ordecomp.boosting import _make_gbm, estimator_config
    X, y, _ = _planted(n=800)
    model = _make_gbm(4, random_state=0, schedule=estimator_config()).fit(X, y)
    _, leak0, _, leak_variance_before = B.additive_projection(model.predict, X, 0, estimator_config())
    # force the passes: with an unreachable target every extra pass runs, and the leak
    # and the residual's additive content can only go down
    monkeypatch.setattr(B, "LEAK_STOP_THRESHOLD", -1.0)
    _, leak3, _, leak_variance_after = B.additive_projection(model.predict, X, 0, estimator_config())
    assert leak3 <= leak0 + 1e-12 and leak_variance_after <= leak_variance_before + 1e-12


# --- N_up at a stated confidence level --------------------------------------------------

def test_cv_mean_lcb_is_the_nadeau_bengio_t_bound():
    from scipy.stats import t
    from ordecomp.projection import cv_mean_lcb
    folds = [0.70, 0.72, 0.69, 0.71, 0.73, 0.70, 0.68, 0.72, 0.71, 0.74]
    lower_bound, standard_error = cv_mean_lcb(folds, test_train_ratio=0.25, level=0.95)
    signal = np.asarray(folds)
    se_ref = np.sqrt((1 / signal.size + 0.25) * signal.var(ddof=1))
    assert standard_error == pytest.approx(se_ref)
    assert lower_bound == pytest.approx(signal.mean() - t.ppf(0.95, signal.size - 1) * se_ref)
    # level 0.5 is the mean itself; a higher level is a lower bound
    assert cv_mean_lcb(folds, 0.25, 0.5)[0] == pytest.approx(signal.mean())
    assert cv_mean_lcb(folds, 0.25, 0.99)[0] < lower_bound
    # too little to estimate a spread: NaN, not a silent zero margin
    assert np.isnan(cv_mean_lcb([0.7], 0.25)[0])
    assert np.isnan(cv_mean_lcb(folds, None)[0])
    with pytest.raises(ValueError):
        cv_mean_lcb(folds, 0.25, level=1.0)


def test_n_up_is_the_margined_bound_and_n_up_mean_the_fold_mean_one():
    """N_up carries the confidence margin and N_up_mean does not. A level of 0.5 has zero
    margin, so the two agree there."""
    X, y, n_true = _planted(n=800)
    result = depth_ladder(X, y, max_ladder_depth=1, full_depth=4, n_splits=3, n_repeats=2,
                              bracket=True)
    # the depth-1 arm's fold values are the ones whose mean is D1
    assert np.mean(result.scores_by_depth[1].r2_folds) == pytest.approx(result.D["D1"])
    # N_up_mean is the bound without a margin; the margin only ever raises the bound
    assert result.bracket.N_up_mean == pytest.approx(
        min(1.0, 1.0 - max(result.D["D1"], result.bracket.r2_projection_train_rows))
    )
    assert result.bracket.A_lo == result.bracket.A_lo_lcb() and result.bracket.A_lo <= result.bracket.A_lo_mean
    assert result.bracket.N_up == result.bracket.N_up_conf()
    assert result.bracket.N_up_mean <= result.bracket.N_up <= 1.0
    # zero margin at level 0.5 reproduces the fold-mean bound; the bound grows with level
    assert result.bracket.N_up_conf(0.5) == pytest.approx(result.bracket.N_up_mean)
    assert result.bracket.N_up_conf(0.99) >= result.bracket.N_up_conf(0.95) >= result.bracket.N_up_conf(0.8)
    row = result_summary(result)
    assert row["N_up"] == pytest.approx(100 * result.bracket.N_up_conf())
    assert row["N_up_mean"] == pytest.approx(100 * result.bracket.N_up_mean)
    assert row["A_lo"] == pytest.approx(result.bracket.A_lo_lcb())
    assert row["A_lo_mean"] == pytest.approx(result.bracket.A_lo_mean)
    assert row["bracket_level"] == pytest.approx(0.95)


def test_n_up_conf_follows_the_noise_ceiling_and_is_off_without_the_bracket():
    X, y, _ = _planted(n=600)
    fit_kwargs = dict(max_ladder_depth=1, full_depth=4, n_splits=2, n_repeats=2)
    result = depth_ladder(X, y, **fit_kwargs, bracket=True, noise_ceiling=0.85).bracket
    assert result.N_up_conf() == pytest.approx(
        min(1.0, 1.0 - result.A_lo_lcb() / result.noise_ceiling)
    )
    without_bracket = depth_ladder(X, y, **fit_kwargs)
    assert without_bracket.bracket.A_lo_lcb() is None and without_bracket.bracket.N_up_conf() is None
    assert without_bracket.bracket.A_lo is None and without_bracket.bracket.N_up is None
    row = result_summary(without_bracket)
    assert np.isnan(row["N_up"]) and np.isnan(row["A_lo"]) and np.isnan(row["bracket_level"])
    assert without_bracket.bracket.N_lo_conf() is None and np.isnan(row["N_lo"])


def test_n_lo_conf_is_the_corrected_one_sided_bound_on_gain_less_slack():
    """N_lo_conf is the lower confidence bound on the per-fold gain minus slack, divided by the
    noise ceiling. The stored per-fold leak shares reproduce the stored slack."""
    from ordecomp.projection import cv_mean_lcb, slack
    X, y, _ = _planted(n=800)
    result = depth_ladder(X, y, max_ladder_depth=1, full_depth=4, n_splits=3, n_repeats=2,
                              bracket=True)
    gain_folds = np.asarray(result.bracket.bracket_gain_folds)
    slack_folds = np.asarray(result.bracket.bracket_slack_folds)
    lower_bound = cv_mean_lcb(gain_folds - slack_folds, result.bracket.test_train_ratio, 0.95)[0]
    assert result.bracket.N_lo_conf() == pytest.approx(max(0.0, lower_bound / result.bracket.noise_ceiling))
    # never above N_lo_mean; zero margin at level 0.5 reproduces it; falls with the level
    assert 0.0 <= result.bracket.N_lo_conf() <= result.bracket.N_lo_mean
    assert result.bracket.N_lo_conf(0.5) == pytest.approx(result.bracket.N_lo_mean)
    assert result.bracket.N_lo_conf(0.99) <= result.bracket.N_lo_conf(0.95) <= result.bracket.N_lo_conf(0.8)
    # the stored per-fold leak share reproduces the stored slack at this result's ceiling
    leak_share_folds = np.asarray(result.bracket.leak_share_folds)
    projection_r2_folds = np.asarray(result.bracket.r2_projection_folds)
    assert len(leak_share_folds) == len(gain_folds)
    assert [
        slack(first, second, result.bracket.noise_ceiling)
        for first, second in zip(leak_share_folds, projection_r2_folds)
    ] == pytest.approx(list(slack_folds))
    assert result_summary(result)["N_lo"] == pytest.approx(100 * result.bracket.N_lo_conf())


def test_n_lo_conf_is_zero_on_additive_truth():
    X, y, _ = _planted(share=0.0)
    bracket = depth_ladder(X, y, max_ladder_depth=1, full_depth=5, n_splits=3, n_repeats=1,
                           bracket=True).bracket
    assert bracket.N_lo == 0.0 and bracket.N_lo_conf() == 0.0 and bracket.N_lo_mean == 0.0


def test_nonadditivity_bracket_is_the_two_arm_run_with_the_bracket():
    X, y, _ = _planted(n=500)
    fit_kwargs = dict(full_depth=4, n_splits=2, n_repeats=2, random_state=3)
    first = nonadditivity_bracket(X, y, noise_ceiling=0.9, **fit_kwargs)
    second = depth_ladder(X, y, max_ladder_depth=1, bracket=True, noise_ceiling=0.9, **fit_kwargs)
    assert second.max_ladder_depth == 1 and second.depths == [1]
    assert first == second.bracket                      # every field, fold by fold
    first_row, second_row = result_summary(first), result_summary(second)
    assert set(first_row) < set(second_row)             # the ladder's row adds its columns
    for k in first_row:
        first_value, second_value = first_row[k], second_row[k]
        if isinstance(first_value, float) and np.isnan(first_value):
            assert np.isnan(second_value), k
        else:
            assert first_value == second_value, k


def test_n_1_is_the_depth_1_reading():
    X, y, _ = _planted(n=400)
    result = depth_ladder(X, y, max_ladder_depth=1, full_depth=4, n_splits=2, n_repeats=1)
    assert result.bracket.N_1 == pytest.approx(1.0 - result.bracket.R2_1 / result.bracket.R2_full)
    assert result.bracket.R2_1 == result.D["D1"]
    assert not hasattr(result, "N")
    row = result_summary(result)
    assert row["N_1"] == pytest.approx(100 * result.bracket.N_1) and "N" not in row
    assert row["R2_1"] == result.bracket.R2_1


def test_resolved_is_r2_full_above_twice_its_fold_sd():
    X, y, _ = _planted(n=400)
    result = depth_ladder(X, y, max_ladder_depth=1, full_depth=4, n_splits=2, n_repeats=2)
    assert result.bracket.resolved == (result.bracket.R2_full > 2.0 * result.bracket.full_scores.r2_std)
    assert result_summary(result)["resolved"] == result.bracket.resolved
    rng = np.random.default_rng(0)
    noise = rng.normal(size=len(y))                  # nothing to predict
    unresolved = depth_ladder(
        X, noise, max_ladder_depth=1, full_depth=4, n_splits=2, n_repeats=2
    ).bracket
    assert not unresolved.resolved


def test_plot_bracket_draws_the_margined_bar_and_the_fold_mean_tick():
    """The bar runs from N_lo to N_up and the tick sits at N_lo_mean."""
    from types import SimpleNamespace
    import matplotlib.pyplot as plt
    from ordecomp.plots import plot_bracket
    X, y, _ = _planted(n=400)
    result = depth_ladder(X, y, max_ladder_depth=1, full_depth=4, n_splits=3, n_repeats=1,
                              bracket=True).bracket
    # otherwise the two marks could not be told apart
    assert result.N_lo < result.N_lo_mean
    fig, ax = plot_bracket(
        SimpleNamespace(name="t", result=result, result_declustered=None)
    )
    bar = ax.patches[0]
    assert bar.get_x() == pytest.approx(100 * result.N_lo)
    assert bar.get_x() + bar.get_width() == pytest.approx(100 * result.N_up)
    tick = ax.lines[0]
    assert list(tick.get_xdata()) == pytest.approx([100 * result.N_lo_mean] * 2)
    labels = ax.get_legend_handles_labels()[1]
    assert "bracket [N_lo, N_up]" in labels and "N_lo_mean (fold mean)" in labels
    plt.close(fig)


def test_each_fold_fits_the_projection_on_every_row_and_again_without_the_test_rows(monkeypatch):
    """The lower bound reads a projection fitted on every row. The upper bound reads a
    second one, fitted on the rows outside the test fold, so the additive function it
    scores was chosen without the rows it is scored on."""
    from ordecomp import projection

    X, y, _ = _planted(n=600)
    rows_fitted = []
    fit_projection = projection.additive_projection

    def recording_projection(predict, X_fit, seed, schedule):
        rows_fitted.append(len(X_fit))
        return fit_projection(predict, X_fit, seed, schedule)

    monkeypatch.setattr(projection, "additive_projection", recording_projection)
    result = nonadditivity_bracket(X, y, n_splits=3, n_repeats=1, full_depth=4)
    assert sorted(rows_fitted) == [400, 400, 400, 600, 600, 600]
    assert len(result.r2_projection_train_rows_folds) == len(result.r2_projection_folds) == 3
    assert result.r2_projection_train_rows == pytest.approx(
        np.mean(result.r2_projection_train_rows_folds))
    assert result.projection_leak_train_rows >= 0.0


def test_the_upper_bound_uses_the_training_row_projection_and_the_lower_bound_does_not():
    X, y, _ = _planted(n=600)
    result = nonadditivity_bracket(X, y, n_splits=3, n_repeats=2, full_depth=4)
    depth1_bound = cv_mean_lcb(result.depth1_scores.r2_folds, result.test_train_ratio, 0.95)[0]
    train_rows_bound = cv_mean_lcb(result.r2_projection_train_rows_folds, result.test_train_ratio, 0.95)[0]
    assert result.A_lo == pytest.approx(max(depth1_bound, train_rows_bound))
    assert result.A_lo_mean == pytest.approx(
        max(result.depth1_scores.r2_mean, result.r2_projection_train_rows))
    # the gain is the full model's held-out R2 over that of the projection fitted on every row
    assert result.bracket_gain == pytest.approx(result.R2_full - result.r2_projection)
    # replacing the training-row scores moves the upper bound and leaves the lower bound alone
    lowered = dataclasses.replace(
        result, r2_projection_train_rows_folds=[score - 0.2 for score in result.r2_projection_train_rows_folds],
        r2_projection_train_rows=result.r2_projection_train_rows - 0.2)
    assert lowered.N_lo == result.N_lo and lowered.N_lo_mean == result.N_lo_mean
    assert lowered.N_up >= result.N_up and lowered.A_lo <= result.A_lo
