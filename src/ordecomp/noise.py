"""The best accuracy that measurement noise allows, and whether a dataset holds any signal.

We raise two questions about the responses ``y``:
    1) What is the noise ceiling? No model can predict measurement noise. If one
       measurement has noise of standard deviation ``sigma``, the best possible held-out
       R2 is ``R2_ceiling = 1 - sigma^2 / Var(y)``.
    2) Is there signal to find? This needs compounds that were measured more than once.
       A one-way analysis of variance (ANOVA) splits the variance into a part between
       compounds and a part within a compound, which is measurement noise. Its F test asks
       whether the between-compound part of the variance exceeds what noise alone would
       give. If it does not, the dataset is *noise-dominated*: no model can find signal in it.

The same ANOVA gives the intraclass correlation (ICC), the fraction of the variance that
lies between compounds.

Where ``sigma`` comes from, in order of preference:
    - repeated measurements of the same compound, when ``ids`` marks them
    - nearest-neighbor differences in ``(X, y)``, on request (:func:`nn_noise_sigma`)
    - a value passed as ``sigma``
    - a published value for the kind of measurement: 0.54 log units for pKi (Kramer et al.
      2012) and 0.68 for mixed IC50 or EC50 data (Kalliokoski et al. 2013)

Passing a feature matrix ``X`` also runs the held-out fits and compares the full model's
R2 with the ceiling. A low ceiling means the data are *noise-limited*. A high ceiling with
a low R2 means they are *model-limited*.

The ceiling is an estimate, not an upper bound. The pipeline reports it beside the bracket
and does not apply it. To apply a user-defined upper bound, pass ``noise_ceiling=``
(or ``--noise-ceiling``). Both ends of the bracket are then divided by it,
so they are shares of the predictable variance: ``N_up`` falls and ``N_lo`` rises. A value
that is too low makes the bracket tighter than it should be.

The nearest-neighbor estimate is half the mean squared difference between each response
and that of its nearest neighbor in feature space (Devroye, Gyorfi, Lugosi and Walk,
Electron. J. Stat. 12:1752, 2018). That difference holds the change in the true response
between the two neighbors as well as the noise. The estimate is therefore too large, and
the ceiling it gives is too low. It is reported with ``sigma_source="nearest-neighbor"``
and never applied to the bracket.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, TypedDict

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

# Published noise of one measurement, in log10 units, by kind of measurement. Used when
# there are no repeated measurements. Keys are matched without regard to case.
#
# Ki and Kd: Kramer et al. 2012 report a standard deviation of 0.54 for mixed public
# data. They also report a mean error of 0.44 and a median of 0.34. The ceiling is built
# on a variance, so the standard deviation is used.
LITERATURE_SIGMA = {
    "pki": 0.54, "ki": 0.54,
    "pic50": 0.68, "ic50": 0.68,
    "pec50": 0.68, "ec50": 0.68,
    "pkd": 0.54, "kd": 0.54,
}


class NNNoiseSummary(TypedDict):
    """What :meth:`NNNoise.summary` returns: the fields of :class:`NNNoise`, with the
    three floats rounded for reporting."""
    sigma: float
    sigma2: float
    n: int
    p: int
    k: int
    mean_nn_distance: float


class _NoiseCeilingSummaryRequired(TypedDict):
    n_compounds: int
    n_measurements: int
    n_replicated: int
    sigma: float
    sigma_source: str
    var_y: float
    signal_var: float
    r2_ceiling: float
    snr: float
    sigma_compound: Optional[float]
    n_replicates_effective: Optional[float]
    r2_ceiling_compound: Optional[float]
    icc: Optional[float]
    f_stat: Optional[float]
    df_between: Optional[int]
    df_within: Optional[int]
    p_value: Optional[float]
    detectable: Optional[bool]
    verdict: str


class NoiseCeilingSummary(_NoiseCeilingSummaryRequired, total=False):
    """What :meth:`NoiseCeiling.summary` returns: the fields of :class:`NoiseCeiling`,
    with the floats rounded for reporting.

    Three keys are written only in some cases. ``nn`` is there when the noise came from
    the nearest-neighbor estimate. ``r2_full`` and ``fraction_of_ceiling`` are there when
    the full model's R2 was supplied."""
    nn: NNNoiseSummary
    r2_full: float
    fraction_of_ceiling: Optional[float]


@dataclass
class NoiseCeiling:
    """The noise ceiling and the signal test for one dataset.

    The main fields:
        - ``sigma``: noise standard deviation of one measurement
        - ``sigma_source``: where it came from: ``"replicates"``, ``"nearest-neighbor"``,
          ``"supplied"`` or ``"literature:<endpoint>"``
        - ``var_y``: variance of the response, taken over compound means when ``ids`` was given
        - ``signal_var``: ``var_y - sigma^2``, floored at zero
        - ``r2_ceiling``: ``1 - sigma^2 / var_y``, the best held-out R2 the noise allows. It is
          zero or negative when the noise exceeds the response variance.
        - ``snr``: ``signal_var / sigma^2``
        - ``n_compounds``, ``n_measurements``, ``n_replicated``: the compounds, the rows, and
          the compounds measured more than once
        - ``sigma_compound``, ``n_replicates_effective``, ``r2_ceiling_compound``: the ceiling
          for a response that is a per-compound mean (see :func:`noise_ceiling`)
        - ``verdict``: a one-line reading of the above

    Filled only when there were repeated measurements:
        - ``icc``, ``f_stat``, ``df_between``, ``df_within``, ``p_value``: the ANOVA results
        - ``detectable``: True when the F test passes and the ceiling is above the
          noise-dominated threshold

    Filled only when ``X`` was passed and the fits were run:
        - ``r2_full``: held-out R2 of the full model
        - ``fraction_of_ceiling``: ``r2_full / r2_ceiling``

    ``nn`` holds the details of the nearest-neighbor estimate when that was the source.
    """
    n_compounds: int
    n_measurements: int
    n_replicated: int
    sigma: float
    sigma_source: str     # "replicates" | "nearest-neighbor" | "supplied" | "literature:<endpoint>"
    var_y: float
    signal_var: float
    r2_ceiling: float
    snr: float
    icc: Optional[float]
    f_stat: Optional[float]
    df_between: Optional[int]
    df_within: Optional[int]
    p_value: Optional[float]
    detectable: Optional[bool]
    verdict: str
    r2_full: Optional[float] = None
    fraction_of_ceiling: Optional[float] = None
    # per-compound-mean companions to sigma / r2_ceiling; see noise_ceiling()
    sigma_compound: Optional[float] = None
    n_replicates_effective: Optional[float] = None
    r2_ceiling_compound: Optional[float] = None
    # nearest-neighbor estimate details when sigma_source == "nearest-neighbor"
    nn: Optional[NNNoiseSummary] = None

    def summary(self) -> NoiseCeilingSummary:
        record: NoiseCeilingSummary = dict(
            n_compounds=self.n_compounds, n_measurements=self.n_measurements,
            n_replicated=self.n_replicated,
            sigma=round(self.sigma, 4), sigma_source=self.sigma_source,
            var_y=round(self.var_y, 4), signal_var=round(self.signal_var, 4),
            r2_ceiling=round(self.r2_ceiling, 4), snr=round(self.snr, 4),
            sigma_compound=(None if self.sigma_compound is None
                            else round(self.sigma_compound, 4)),
            n_replicates_effective=(None if self.n_replicates_effective is None
                                    else round(self.n_replicates_effective, 3)),
            r2_ceiling_compound=(None if self.r2_ceiling_compound is None
                                 else round(self.r2_ceiling_compound, 4)),
            icc=None if self.icc is None else round(self.icc, 4),
            f_stat=None if self.f_stat is None else round(self.f_stat, 4),
            df_between=self.df_between, df_within=self.df_within,
            p_value=None if self.p_value is None else float(f"{self.p_value:.3g}"),
            detectable=self.detectable, verdict=self.verdict,
        )
        if self.nn is not None:
            record["nn"] = NNNoiseSummary(**self.nn)
        if self.r2_full is not None:
            record["r2_full"] = round(self.r2_full, 4)
            record["fraction_of_ceiling"] = (None if self.fraction_of_ceiling is None
                                        else round(self.fraction_of_ceiling, 4))
        return record


def _oneway_anova(values: np.ndarray, groups: np.ndarray) -> Optional[Dict]:
    """One-way analysis of variance of ``values``, with one group per distinct entry of ``groups``.

    Returns a dict:
        - ``sigma``: noise standard deviation of one measurement, the square root of the
          within-group mean square
        - ``icc``: the intraclass correlation ICC(1), the fraction of the variance that lies
          between groups
        - ``f_stat``, ``p_value``: the F statistic and its p-value, for the hypothesis that
          the groups do not differ
        - ``df_between``, ``df_within``: the degrees of freedom

    Returns ``None`` when there are fewer than two groups, or when no group has more than one
    value.
    """
    values = np.asarray(values, dtype=float)
    _, group_index = np.unique(groups, return_inverse=True)
    k = int(group_index.max()) + 1
    n_total = values.size
    df_within = n_total - k
    if k < 2 or df_within < 1:
        return None
    group_sizes = np.bincount(group_index).astype(float)
    mean_i = np.bincount(group_index, weights=values) / group_sizes
    grand = values.mean()
    ss_within = float(((values - mean_i[group_index]) ** 2).sum())
    ss_between = float((group_sizes * (mean_i - grand) ** 2).sum())
    df_between = k - 1
    ms_within = ss_within / df_within
    ms_between = ss_between / df_between
    # the group size ICC(1) uses when the groups differ in size
    effective_group_size = (n_total - (group_sizes ** 2).sum() / n_total) / df_between
    from scipy.stats import f as f_dist
    if ms_within > 0:
        f_stat = ms_between / ms_within
        p_value = float(f_dist.sf(f_stat, df_between, df_within))
    else:  # no measurement noise at all, so every difference between groups is real
        f_stat = np.inf
        p_value = 0.0
    denom = ms_between + (effective_group_size - 1.0) * ms_within
    icc = (ms_between - ms_within) / denom if denom > 0 else 0.0
    return dict(sigma=float(np.sqrt(max(ms_within, 0.0))), icc=float(icc),
                f_stat=float(f_stat), df_between=int(df_between),
                df_within=int(df_within), p_value=p_value)


@dataclass
class NNNoise:
    """An estimate of the noise variance from ``(X, y)`` alone, by nearest neighbors.

    The fields:
        - ``sigma2``: half the mean squared difference between each row's response and those
          of its ``k`` nearest neighbors in feature space
        - ``sigma``: its square root
        - ``mean_nn_distance``: the mean distance to those neighbors. The farther apart
          neighbors are, the more the true response differs between them, and the more the
          estimate overshoots.
        - ``n``, ``p``, ``k``: the rows, the non-constant features and the neighbors used
    """
    sigma: float
    sigma2: float
    n: int
    p: int
    k: int
    mean_nn_distance: float

    def summary(self) -> NNNoiseSummary:
        return dict(sigma=round(self.sigma, 4), sigma2=round(self.sigma2, 6),
                    n=self.n, p=self.p, k=self.k,
                    mean_nn_distance=round(self.mean_nn_distance, 4))


def nn_noise_sigma(
    X: pd.DataFrame,
    y: Sequence[float],
    n_neighbors: int = 1,
    standardize: bool = True,
) -> NNNoise:
    """Estimate the noise standard deviation of ``y`` from nearest neighbors in feature space.

    Two rows with nearly the same features should have nearly the same true response, so the
    difference between their measured responses is mostly noise. The estimate is half the
    mean squared difference between each row's response and those of its nearest neighbors::

        sigma2 = (1 / (2 n k)) * sum_i sum_j (y_i - y_j)^2

    with:
        - ``n``: the number of rows
        - ``k``: the neighbors used per row (``n_neighbors``)
        - ``i``: a row
        - ``j``: one of the ``k`` rows nearest to row ``i`` in feature space
        - ``y_i``, ``y_j``: the responses of rows ``i`` and ``j``

    The half is there because a difference of two responses carries the noise of both, so
    its variance is ``2 sigma^2``.

    With ``k = 1`` this is the difference form of the estimator of Devroye et al. (2018). They
    prove that it converges to the noise variance as ``n`` grows, when ``X`` has a continuous
    distribution.

    The estimate is too large at any finite ``n``:
        - The expected squared difference is ``2 sigma^2 + (f(x_i) - f(x_j))^2``, where ``f``
          is the true response. The second term is positive unless ``f`` is constant.
        - The R2 ceiling built from the estimate is too low.
        - Rows with identical features are the exception. Their difference is noise alone.

    Parameters
    ----------
    X
        Feature matrix, one row per response. Non-numeric columns are rejected. One-hot
        columns are fine. Constant columns are dropped.
    y
        Responses, one per row of ``X``.
    n_neighbors
        Neighbors per row. More neighbors make the estimate less variable, because more
        differences are averaged, and more biased, because the added neighbors are farther
        away.
    standardize
        Scale each column to mean 0 and variance 1 before the neighbor search, so
        that no feature dominates the distance through its units.

    Returns
    -------
    NNNoise
    """
    from sklearn.neighbors import NearestNeighbors

    X_frame = pd.DataFrame(X)
    non_numeric = [column for column in X_frame.columns if not is_numeric_dtype(X_frame[column])]
    if non_numeric:
        raise ValueError(f"X has non-numeric columns: {non_numeric[:5]}")
    X_array = X_frame.to_numpy(dtype=float)
    y = np.asarray(list(y), dtype=float)
    n = int(y.size)
    if X_array.shape[0] != n:
        raise ValueError("X must be aligned row-for-row with y")
    if n < 3:
        raise ValueError("need at least three rows")
    if n_neighbors < 1 or n_neighbors > n - 1:
        raise ValueError("n_neighbors must be between 1 and n - 1")
    if not np.all(np.isfinite(X_array)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must be finite")
    feature_sd = X_array.std(axis=0, ddof=0)
    keep = feature_sd > 0
    if not keep.any():
        raise ValueError("every feature column is constant")
    X_array = X_array[:, keep]
    if standardize:
        X_array = (X_array - X_array.mean(axis=0)) / feature_sd[keep]
    neighbor_index = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(X_array)
    distances, neighbor_rows = neighbor_index.kneighbors(X_array)
    # Drop each row's match with itself. Among exact duplicates that match need not come
    # first, so find it by row number and keep the first k of the rest.
    rows = np.arange(n)[:, None]
    not_self = neighbor_rows != rows
    # If a row's own match was not returned, because all k + 1 neighbors are duplicates
    # of it, keep its first k neighbors.
    take_idx = np.empty((n, n_neighbors), dtype=int)
    take_dist = np.empty((n, n_neighbors), dtype=float)
    for i in range(n):
        cols = np.flatnonzero(not_self[i])[:n_neighbors]
        if cols.size < n_neighbors:
            cols = np.arange(n_neighbors)
        take_idx[i] = neighbor_rows[i, cols]
        take_dist[i] = distances[i, cols]
    diffs = y[:, None] - y[take_idx]
    sigma2 = float((diffs ** 2).sum() / (2.0 * n * n_neighbors))
    return NNNoise(sigma=float(np.sqrt(sigma2)), sigma2=sigma2, n=n,
                   p=int(keep.sum()), k=int(n_neighbors),
                   mean_nn_distance=float(take_dist.mean()))


def noise_ceiling(
    y: Sequence[float],
    ids: Optional[Sequence] = None,
    sigma: Optional[float] = None,
    endpoint: Optional[str] = None,
    X: Optional[pd.DataFrame] = None,
    alpha: float = 0.05,
    workable: float = 0.40,
    weak: float = 0.10,
    dominated: float = 0.02,
    random_state: int = 0,
    n_jobs: int = 1,
    fit_kwargs: Optional[Dict] = None,
    sigma_from_X: bool = False,
    n_neighbors: int = 1,
    run_fits: bool = True,
) -> NoiseCeiling:
    """Estimate the best R2 that measurement noise allows, and test whether there is signal.

    The module docstring explains both.

    Parameters
    ----------
    y
        The responses, one row per measurement.
    ids
        Optional compound identifier per row. Rows that share an id are repeated
        measurements of one compound. They give a noise estimate from the data and allow the
        F test. Without ``ids`` every row is its own compound.
    sigma
        Noise standard deviation of one measurement, in the units of ``y``. Used only
        when there are no repeated measurements.
    endpoint
        The kind of measurement, such as ``"pKi"`` or ``"pIC50"``. Used to look up a
        published ``sigma`` in :data:`LITERATURE_SIGMA` when there are no repeated
        measurements and no ``sigma``.
    X
        Optional feature matrix, one row per value of ``y``. When given, the held-out fits
        are run (:func:`depth_ladder` with ``fit_kwargs``) and the full model's R2 is compared
        with the ceiling. Pass one row per compound, or repeats of a compound can fall on both
        sides of a cross-validation split.
    alpha
        Significance level of the F test (one minus its confidence level). It does not
        change the bracket's confidence level.
    workable, weak, dominated
        The ceiling values that separate the verdicts.
    sigma_from_X
        With no repeated measurements, estimate ``sigma`` from ``(X, y)`` by
        :func:`nn_noise_sigma` instead of using ``sigma`` or ``endpoint``. Needs ``X``. That
        estimate is too large, so its ceiling is too low. It is not an upper bound, and the
        bracket does not use it.
    n_neighbors
        Neighbors per row for that estimate.
    run_fits
        Run the held-out fits on ``X``. Pass False to use ``X`` only for
        ``sigma_from_X``, for example when the full model's R2 is already known.

    Returns
    -------
    NoiseCeiling
        ``r2_ceiling`` is ``1 - sigma^2 / Var(y)``, with ``sigma`` the noise of one
        measurement. With ``ids``, ``Var(y)`` is the variance of the compound means. A mean of
        several measurements has less noise than one measurement, so three more fields cover
        that case: ``n_replicates_effective`` (the harmonic mean of the measurements per
        compound), ``sigma_compound`` (``sigma / sqrt(n_replicates_effective)``) and
        ``r2_ceiling_compound`` (``1 - sigma_compound^2 / Var(y)``). Use
        ``r2_ceiling_compound`` when the modeled response is a per-compound mean.
    """
    y = np.asarray(list(y), dtype=float)
    if y.size < 2:
        raise ValueError("need at least two measurements")

    anova = None
    if ids is not None:
        ids = np.asarray(list(ids))
        if ids.size != y.size:
            raise ValueError("ids and y must be the same length")
        counts = np.bincount(np.unique(ids, return_inverse=True)[1])
        n_compounds = int(counts.size)
        n_replicated = int((counts >= 2).sum())
        # the response per compound is the mean of its measurements
        y_comp = pd.Series(y).groupby(pd.Series(ids)).mean().to_numpy()
        if n_replicated >= 1:
            anova = _oneway_anova(y, ids)
    else:
        n_compounds = int(y.size)
        n_replicated = 0
        y_comp = y

    n_measurements = int(y.size)
    var_y = float(np.var(y_comp, ddof=1))
    if var_y <= 0:
        raise ValueError("response has zero variance; nothing to predict")

    # ---- choose sigma: replicates > nearest-neighbor (opt in) > explicit > literature ----
    nn_summary = None
    if anova is not None:
        sigma_val = anova["sigma"]
        sigma_source = "replicates"
    elif sigma_from_X:
        if X is None:
            raise ValueError("sigma_from_X=True needs the feature matrix X")
        if len(X) != y.size:
            raise ValueError("X must be aligned row-for-row with y")
        nn_est = nn_noise_sigma(X, y, n_neighbors=n_neighbors)
        sigma_val = nn_est.sigma
        sigma_source = "nearest-neighbor"
        nn_summary = nn_est.summary()
    elif sigma is not None:
        sigma_val = float(sigma)
        sigma_source = "supplied"
    elif endpoint is not None and endpoint.lower() in LITERATURE_SIGMA:
        sigma_val = LITERATURE_SIGMA[endpoint.lower()]
        sigma_source = f"literature:{endpoint}"
    else:
        raise ValueError(
            "cannot determine noise: pass replicate `ids`, an explicit `sigma`, "
            "or an `endpoint` in " + ", ".join(sorted({k for k in LITERATURE_SIGMA}))
        )

    signal_var = max(var_y - sigma_val ** 2, 0.0)
    r2_ceiling = 1.0 - sigma_val ** 2 / var_y
    signal_to_noise = float(signal_var / sigma_val ** 2) if sigma_val > 0 else float("inf")

    # `sigma_val` is the noise of ONE measurement. When repeated measurements are pooled,
    # the modeled response is a compound mean, whose noise variance is sigma^2 / n_repl.
    # Comparing the one-measurement noise with the variance of compound means sets the
    # ceiling too low, and a clean dataset can then appear to beat its own ceiling. The
    # harmonic mean of the measurements per compound is the right divisor when compounds
    # differ in how often they were measured. Both ceilings are reported, so published
    # numbers built on `r2_ceiling` do not change. Use `r2_ceiling_compound` whenever the
    # modeled response is a per-compound mean.
    if anova is not None and n_replicated > 0:
        n_eff = float(counts.size / np.sum(1.0 / counts))       # harmonic mean
    else:
        n_eff = 1.0
    sigma_compound = float(sigma_val / np.sqrt(n_eff))
    r2_ceiling_compound = 1.0 - sigma_compound ** 2 / var_y

    icc = f_stat = df_b = df_w = p_value = detectable = None
    if anova is not None:
        icc = anova["icc"]
        f_stat = anova["f_stat"]
        df_b = anova["df_between"]
        df_w = anova["df_within"]
        p_value = anova["p_value"]
        detectable = bool(p_value < alpha and r2_ceiling > dominated)

    # ---- optional achieved R^2 vs ceiling ----
    r2_full = fraction_of_ceiling = None
    if X is not None and run_fits:
        if len(X) != y.size:
            raise ValueError("X must be aligned row-for-row with y")
        from .ladder import depth_ladder
        ladder_kwargs = dict(random_state=random_state, n_jobs=n_jobs)
        ladder_kwargs.update(fit_kwargs or {})
        result = depth_ladder(X, y, **ladder_kwargs)
        r2_full = float(result.bracket.R2_full)
        fraction_of_ceiling = (float(r2_full / r2_ceiling)
                               if r2_ceiling > 0 else float("nan"))

    verdict = _verdict(r2_ceiling, detectable, sigma_source, r2_full,
                       fraction_of_ceiling, workable, weak, dominated)

    return NoiseCeiling(
        n_compounds=n_compounds, n_measurements=n_measurements,
        n_replicated=n_replicated, sigma=sigma_val, sigma_source=sigma_source,
        var_y=var_y, signal_var=signal_var, r2_ceiling=r2_ceiling, snr=signal_to_noise,
        sigma_compound=sigma_compound, n_replicates_effective=n_eff,
        r2_ceiling_compound=r2_ceiling_compound,
        icc=icc, f_stat=f_stat, df_between=df_b, df_within=df_w,
        p_value=p_value, detectable=detectable, verdict=verdict,
        r2_full=r2_full, fraction_of_ceiling=fraction_of_ceiling,
        nn=nn_summary,
    )


def _verdict(r2_ceiling, detectable, sigma_source, r2_full, frac,
             workable, weak, dominated) -> str:
    tested = detectable is not None
    # noise-dominated: no learnable signal
    if r2_ceiling <= dominated or (tested and not detectable):
        if tested:
            base = ("noise-dominated: between-compound variation is not "
                    "distinguishable from measurement noise (no learnable signal)")
        else:
            base = (f"noise-dominated at the assumed noise level "
                    f"(ceiling R2 = {r2_ceiling:.2f}); no learnable signal")
    elif r2_ceiling < weak:
        base = (f"severely noise-limited: ceiling R2 = {r2_ceiling:.2f}; "
                f"little learnable signal")
    elif r2_ceiling < workable:
        base = f"noise-limited: modest ceiling R2 = {r2_ceiling:.2f}"
    else:
        base = f"workable: substantial learnable signal (ceiling R2 = {r2_ceiling:.2f})"
    if not tested and sigma_source == "nearest-neighbor":
        base += (" [no replicates: sigma from nearest-neighbor differences, "
                 "biased toward a lower ceiling; not a bound]")
    elif not tested and sigma_source != "replicates":
        base += " [no replicates: from assumed sigma, not a data-driven test]"
    if r2_full is not None and r2_ceiling > dominated:
        if frac == frac and frac < 0.5:   # not NaN and well below ceiling
            base += (f"; model-limited: achieved R2 = {r2_full:.2f} is only "
                     f"{100*frac:.0f}% of the ceiling")
        elif frac == frac:
            base += (f"; near ceiling: achieved R2 = {r2_full:.2f} "
                     f"({100*frac:.0f}% of ceiling)")
    return base
