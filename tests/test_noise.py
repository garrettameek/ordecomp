"""Tests for the noise ceiling / signal-detectability method."""
import numpy as np
import pandas as pd
import pytest

from ordecomp import noise_ceiling, NoiseCeiling, planted_interaction


def _replicate_data(true_means, reps, sigma, seed=0):
    """Build (y, ids) with `reps` measurements per compound at noise `sigma`."""
    rng = np.random.default_rng(seed)
    y, replicate_ids = [], []
    for i, true_mean in enumerate(true_means):
        y.extend(true_mean + rng.normal(0.0, sigma, reps))
        replicate_ids.extend([f"c{i}"] * reps)
    return np.array(y), np.array(replicate_ids)


def test_workable_signal_with_replicates():
    rng = np.random.default_rng(1)
    true = rng.normal(0.0, 1.0, 60)          # real between-compound signal
    y, replicate_ids = _replicate_data(true, reps=4, sigma=0.2, seed=2)
    ceiling = noise_ceiling(y, ids=replicate_ids)
    assert isinstance(ceiling, NoiseCeiling)
    assert ceiling.sigma_source == "replicates"
    assert 0.15 < ceiling.sigma < 0.25             # recovers the measurement noise
    assert ceiling.n_replicated == 60 and ceiling.n_measurements == 240
    assert ceiling.r2_ceiling > 0.8
    assert ceiling.detectable is True
    assert ceiling.p_value < 0.05
    assert ceiling.icc > 0.8
    assert "workable" in ceiling.verdict


def test_noise_dominated_no_signal():
    # every compound has the SAME true value: all variation is measurement noise
    y, replicate_ids = _replicate_data(np.zeros(60), reps=4, sigma=1.0, seed=3)
    ceiling = noise_ceiling(y, ids=replicate_ids)
    assert ceiling.sigma_source == "replicates"
    assert ceiling.r2_ceiling <= 0.02              # noise exceeds response variance
    assert ceiling.detectable is False
    assert "noise-dominated" in ceiling.verdict


def test_no_replicates_supplied_sigma():
    rng = np.random.default_rng(4)
    y = rng.normal(0.0, 1.0, 200)            # one value per compound
    ceiling = noise_ceiling(y, sigma=0.3)
    assert ceiling.sigma_source == "supplied"
    assert ceiling.n_replicated == 0
    assert ceiling.detectable is None              # no data-driven test possible
    assert ceiling.p_value is None
    expected = 1.0 - 0.3 ** 2 / np.var(y, ddof=1)
    assert abs(ceiling.r2_ceiling - expected) < 1e-9
    assert "assumed sigma" in ceiling.verdict


def test_literature_endpoint_fallback():
    rng = np.random.default_rng(5)
    y = rng.normal(0.0, 1.2, 150)
    ceiling = noise_ceiling(y, endpoint="pKi")
    assert ceiling.sigma == pytest.approx(0.54)   # Kramer 2012 per-measurement SD
    assert ceiling.sigma_source == "literature:pKi"


def test_replicates_beat_supplied_sigma():
    y, replicate_ids = _replicate_data(np.random.default_rng(6).normal(0, 1, 40),
                             reps=3, sigma=0.25, seed=7)
    ceiling = noise_ceiling(y, ids=replicate_ids, sigma=0.99)   # supplied should be ignored
    assert ceiling.sigma_source == "replicates"
    assert ceiling.sigma < 0.4


@pytest.mark.slow
def test_achieved_vs_ceiling_with_X():
    X, y, _ = planted_interaction(n_samples=400, n_features=6, noise=0.4, seed=0)
    ceiling = noise_ceiling(y, sigma=0.4, X=X, n_jobs=1)
    assert ceiling.r2_full is not None
    assert ceiling.fraction_of_ceiling is not None
    assert -1.0 < ceiling.r2_full <= 1.0


def test_requires_a_noise_source():
    y = np.random.default_rng(8).normal(0, 1, 50)
    with pytest.raises(ValueError):
        noise_ceiling(y)                      # no ids, no sigma, no endpoint


def test_ids_length_mismatch():
    y = np.arange(10, dtype=float)
    with pytest.raises(ValueError):
        noise_ceiling(y, ids=["a", "b"])


def test_summary_is_json_friendly():
    y, replicate_ids = _replicate_data(np.random.default_rng(9).normal(0, 1, 30),
                             reps=3, sigma=0.2, seed=10)
    import json
    summary = noise_ceiling(y, ids=replicate_ids).summary()
    json.dumps(summary)                             # must not raise
    assert "verdict" in summary and "r2_ceiling" in summary


# ---- replicate-free nearest-neighbor estimate ----

def _smooth_data(n, sigma, seed=0, p=3):
    """Uniform features, a smooth signal and a response with normal noise of standard deviation
    ``sigma``. Returns X, y and the noise-free signal."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.uniform(-1.0, 1.0, size=(n, p)),
                     columns=[f"x{j}" for j in range(p)])
    signal = np.sin(2.0 * X.x0) + 0.5 * X.x1 ** 2 - 0.3 * X.x2
    y = signal.to_numpy() + rng.normal(0.0, sigma, n)
    return X, y, signal.to_numpy()


def test_nn_sigma_recovers_noise_and_overshoots():
    from ordecomp import nn_noise_sigma, NNNoise
    X, y, _ = _smooth_data(n=4000, sigma=0.3, seed=11)
    estimate = nn_noise_sigma(X, y)
    assert isinstance(estimate, NNNoise)
    assert estimate.n == 4000 and estimate.p == 3 and estimate.k == 1
    assert 0.27 < estimate.sigma < 0.36              # close to 0.3, from above
    assert estimate.sigma2 >= 0.3 ** 2 * 0.9         # not below the truth by more than noise
    assert estimate.mean_nn_distance > 0


def test_nn_sigma_bias_shrinks_with_n():
    from ordecomp import nn_noise_sigma
    X_small, y_small, _ = _smooth_data(n=300, sigma=0.3, seed=12)
    X_large, y_large, _ = _smooth_data(n=6000, sigma=0.3, seed=12)
    sigma2_small = nn_noise_sigma(X_small, y_small).sigma2
    sigma2_large = nn_noise_sigma(X_large, y_large).sigma2
    assert sigma2_small > sigma2_large  # more neighbors nearby, less function change
    assert sigma2_large - 0.09 < 0.02


def test_nn_sigma_constant_function_is_unbiased():
    from ordecomp import nn_noise_sigma
    rng = np.random.default_rng(13)
    X = pd.DataFrame(rng.normal(size=(3000, 4)), columns=list("abcd"))
    y = rng.normal(0.0, 0.5, 3000)          # no signal at all
    estimate = nn_noise_sigma(X, y)
    assert abs(estimate.sigma2 - 0.25) < 0.03


def test_nn_sigma_n_neighbors_and_duplicates():
    from ordecomp import nn_noise_sigma
    X, y, _ = _smooth_data(n=1500, sigma=0.3, seed=14)
    one_neighbor = nn_noise_sigma(X, y, n_neighbors=1)
    three_neighbors = nn_noise_sigma(X, y, n_neighbors=3)
    assert three_neighbors.k == 3 and three_neighbors.sigma2 >= one_neighbor.sigma2 * 0.8
    # exact duplicate rows: the self match must be excluded, not counted as a neighbor
    X_duplicated = pd.concat([X.iloc[:50], X.iloc[:50]], ignore_index=True)
    rng = np.random.default_rng(15)
    y_duplicated = rng.normal(0.0, 0.3, 100)
    duplicated = nn_noise_sigma(X_duplicated, y_duplicated)
    assert duplicated.mean_nn_distance == 0.0
    assert 0.03 < duplicated.sigma2 < 0.2


def test_nn_sigma_rejects_bad_input():
    from ordecomp import nn_noise_sigma
    X, y, _ = _smooth_data(n=50, sigma=0.3)
    with pytest.raises(ValueError):
        nn_noise_sigma(X, y[:-1])
    with pytest.raises(ValueError):
        nn_noise_sigma(X.assign(s="a"), y)
    with pytest.raises(ValueError):
        nn_noise_sigma(X, y, n_neighbors=0)
    with pytest.raises(ValueError):
        nn_noise_sigma(X.assign(c=1.0).drop(columns=["x0", "x1", "x2"]), y)


def test_noise_ceiling_from_X_without_replicates():
    X, y, _ = _smooth_data(n=3000, sigma=0.3, seed=16)
    ceiling = noise_ceiling(y, X=X, sigma_from_X=True, run_fits=False)
    assert ceiling.sigma_source == "nearest-neighbor"
    assert ceiling.nn is not None and ceiling.nn["k"] == 1
    assert ceiling.r2_full is None                  # run_fits=False skipped the fits
    expected = 1.0 - ceiling.sigma ** 2 / np.var(y, ddof=1)
    assert abs(ceiling.r2_ceiling - expected) < 1e-9
    assert "nearest-neighbor" in ceiling.verdict and "not a bound" in ceiling.verdict
    assert ceiling.summary()["nn"]["sigma"] == round(ceiling.sigma, 4)


def test_noise_ceiling_replicates_beat_nn_and_X_is_required():
    rng = np.random.default_rng(17)
    true = rng.normal(0.0, 1.0, 60)
    y, replicate_ids = _replicate_data(true, reps=4, sigma=0.2, seed=18)
    X = pd.DataFrame(rng.normal(size=(y.size, 2)), columns=["a", "b"])
    ceiling = noise_ceiling(y, ids=replicate_ids, X=X, sigma_from_X=True, run_fits=False)
    assert ceiling.sigma_source == "replicates"     # replicates win over the opt-in estimate
    with pytest.raises(ValueError):
        noise_ceiling(y, sigma_from_X=True)
