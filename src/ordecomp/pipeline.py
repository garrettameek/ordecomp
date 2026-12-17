"""The whole analysis in one call: from SMILES or a feature matrix, and a response, to a
report.

The default run (``max_ladder_depth=1``, ``bracket=True``) estimates the bracket
``[N_lo, N_up]``, the interval that bounds the nonadditive fraction. It uses three fits
per fold: a model of depth-1 trees, the full model, and the full model's additive
projection. It also reports the fold-mean lower bound ``N_lo_mean`` and the depth-1
reading ``N_1``.

Optional steps:
    - the depths between 1 and full (``max_ladder_depth >= 2``, the ladder)
    - p-values for the ladder against a simulated additive response (the null)
    - the held-out gain in R2 from each pair and triple of features (perf importance)
    - a cross-check with explainable boosting machines (EBM)
"""
from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .chem.molecules import featurize
from .features import features_from_matrix, FeaturizationResult
from .collinearity import analyze_collinearity, CollinearityReport
from .ladder import LadderResult, depth_ladder
from .ebm import ebm_cross_check
from .bracket import BracketResult
from .interactions import h_statistic_ranking, InteractionRanking
from .fast import fast_interaction_ranking, FASTRanking
from .perf_importance import performance_interaction_importance, PerfImportance
from .nulls import additive_null_calibration, NullCalibration
from .boosting import _make_gbm


@dataclass
class AnalysisResult:
    """Everything one call of :func:`analyze` produced.

    The fields:
        - ``name``, ``config``: the run's name and its settings
        - ``features``: the cleaned feature matrix
        - ``collinearity``: the report on correlated features
        - ``result``: the bracket on all the features. It is the same object as
          ``ladder.bracket``.
        - ``result_declustered``: the bracket on one feature from each group of correlated
          ones, or None
        - ``ladder``, ``ladder_declustered``: the fits behind those two brackets, with their
          differences between depths ``D``. At the default ``max_ladder_depth=1`` there is one
          depth.
        - ``interactions``, ``fast``: the H-statistic ranking and the FAST screen, or None when
          ``run_interactions`` was False
        - ``perf``, ``null``, ``ebm``: the optional steps, or None
        - ``timing``: how long each step took, beside the estimate the run printed for it and
          the machine it ran on
    """
    name: str
    features: FeaturizationResult
    collinearity: CollinearityReport
    result: BracketResult
    result_declustered: Optional[BracketResult]
    ebm: Optional[Dict[str, float]]
    interactions: Optional[InteractionRanking]
    perf: Optional[PerfImportance]
    null: Optional[NullCalibration]
    config: Dict
    fast: Optional[FASTRanking] = None
    ladder: Optional[LadderResult] = None
    ladder_declustered: Optional[LadderResult] = None
    # Filled by analyze() only. Every run is thereby a check of the timing test.
    timing: Optional[Dict] = None

    def summary(self) -> Dict:
        """The run as one dict that can be written as JSON.

        What it holds:
            - ``bracket``, when the bracket was fitted, and ``N_1_pct`` come first.
            - ``D``, ``D_std`` and ``D_share_of_explained`` are the ladder's readings, written
              when ``ladder`` is set. They describe one model family. With the default
              ``max_ladder_depth=1`` they hold only ``D1``, the R2 of the depth-1 model, and
              ``D_higher``, the full model's gain over it.
        """
        result = self.result
        out = {
            "name": self.name,
            "n_samples": result.n_samples,
            "n_features": result.n_features,
            "R2_full": round(result.R2_full, 4),
            "R2_full_sd": round(result.full_scores.r2_std, 4),
            "resolved": result.resolved,
            "N_1_pct": _pct(result.N_1),
        }
        if result.r2_projection is not None:
            out["bracket"] = _bracket_block(result)
        if self.ladder is not None:
            ladder = self.ladder
            out.update({
                "D": {k: round(value, 4) for k, value in ladder.D.items()},
                "D_share_of_explained": {k: (round(value, 4) if value == value else None)
                                         for k, value in ladder.D_share.items()},
                "D_std": {k: round(value, 4) for k, value in ladder.D_std.items()},
            })
        out.update({
            "collinearity": {
                "n_clusters": self.collinearity.n_clusters,
                "n_features": self.collinearity.n_features,
                "condition_number": round(self.collinearity.condition_number, 1),
                "max_offdiag_abs_corr": round(self.collinearity.max_offdiag_abs_corr, 3),
                "max_VIF": round(float(self.collinearity.vif.max()), 1),
            },
        })
        if self.result_declustered is not None:
            declustered = self.result_declustered
            if self.ladder_declustered is not None:
                out["D_declustered"] = {
                    k: round(value, 4) for k, value in self.ladder_declustered.D.items()
                }
            out["R2_full_declustered"] = round(declustered.R2_full, 4)
            out["N_1_pct_declustered"] = _pct(declustered.N_1)
            if declustered.r2_projection is not None:
                out["bracket_declustered"] = _bracket_block(declustered)
        if self.ebm is not None:
            out["ebm_cross_check"] = {k: round(value, 4) for k, value in self.ebm.items()}
        if self.null is not None:
            out["null_p_values"] = {k: round(value, 4) for k, value in self.null.p_value.items()}
            out["null_q95"] = {k: round(value, 4) for k, value in self.null.null_q95.items()}
        if self.interactions is not None:
            out["top_pairwise_Hstat"] = self.interactions.pairwise.head(5).to_dict("records")
            out["top_threeway_Hstat"] = self.interactions.threeway.head(5).to_dict("records")
        if self.fast is not None:
            out["top_pairwise_FAST"] = self.fast.pairwise.head(5).round(6).to_dict("records")
        if self.perf is not None:
            out["additive_baseline_R2"] = round(self.perf.additive_r2, 4)
            out["top_pairwise_by_performance"] = (
                self.perf.pairwise.head(5).round(4).to_dict("records"))
            out["top_threeway_by_performance"] = (
                self.perf.threeway.head(5).round(4).to_dict("records"))
        if self.timing is not None:
            out["timing"] = self.timing
        return out


def _pct(fraction) -> Optional[float]:
    """A fraction as a percentage rounded to 2 places, or None when missing."""
    if fraction is None or not np.isfinite(fraction):
        return None
    return round(100.0 * float(fraction), 2)


def _bracket_block(s: BracketResult) -> Dict:
    """The bracket part of the summary, in percent.

    What it holds:
        - ``[N_lo_pct, N_up_pct]``: the reported bracket, each end at the one-sided
          confidence level
        - ``significant``: whether the lower end is above zero
        - ``N_lo_mean_pct`` and ``N_up_mean_pct``: the bounds averaged over folds, with no
          confidence margin
        - the ceiling and the confidence level that were used
    """
    from .projection import BRACKET_CONFIDENCE
    nlo_conf = s.N_lo_conf()
    return {
        "N_lo_pct": _pct(nlo_conf),
        "N_lo_mean_pct": _pct(s.N_lo_mean),
        "N_up_pct": _pct(s.N_up),
        "N_up_mean_pct": _pct(s.N_up_mean),
        "significant": bool(nlo_conf is not None and np.isfinite(nlo_conf) and nlo_conf > 0),
        "A_lo": None if s.A_lo is None or not np.isfinite(s.A_lo) else round(s.A_lo, 4),
        "noise_ceiling": round(s.noise_ceiling, 4),
        "confidence_level": BRACKET_CONFIDENCE,
        "projection_leak": None if s.projection_leak is None else round(s.projection_leak, 4),
    }


def _timing_block(steps: Dict[str, Dict], total_seconds: float, estimate_overhead: float,
                  n_jobs) -> Dict:
    """The ``timing`` entry of a run's summary: how long each step took, what the run had
    estimated for it, and what machine it ran on.

    ``steps`` maps a step name to its ``seconds`` and, when the run printed estimates, its
    ``estimate_seconds`` and ``detail``. The step names are ``ladder``,
    ``ladder_declustered``, ``ebm``, ``interactions``, ``perf``, ``null`` and the CLI's
    ``detection_floor``.

    The core fits are always called ``ladder``, whatever ``max_ladder_depth`` is, so that
    timing records can be compared across releases.
    """
    import platform
    import sklearn
    from joblib import cpu_count
    from . import __version__
    from .boosting import estimator_config
    from .estimate import effective_workers
    from .perf_importance import perf_estimator_config
    return dict(
        steps=steps,
        total_seconds=round(total_seconds, 2),  # analyze() start to finish
        estimate_overhead_seconds=round(estimate_overhead, 2),  # spent estimating, inside the total
        n_jobs=n_jobs,
        workers=effective_workers(n_jobs),
        cpus_available=cpu_count(),
        schedule=estimator_config(),
        perf_schedule=perf_estimator_config(),
        machine=platform.machine(),
        platform=platform.platform(),
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        ordecomp=__version__,
    )


def _headline(ladder: LadderResult) -> str:
    """One log line with the main results in percent: ``R2_full``, whether it is resolved, the
    bracket ``[N_lo, N_up]``, ``N_lo_mean``, ``N_1`` and, when the ladder was fitted, its
    differences between depths.
    """
    s = ladder.bracket
    line = f"R2_full={s.R2_full:.3f}" + ("" if s.resolved else " (UNRESOLVED)")
    if s.r2_projection is not None:
        lower_mean, lower, upper = s.N_lo_mean, s.N_lo, s.N_up
        as_percent = lambda value: (
            "nan" if value is None or not np.isfinite(value) else f"{100 * value:.1f}%"
        )
        line += f"  bracket=[{as_percent(lower)}, {as_percent(upper)}]  N_lo_mean={as_percent(lower_mean)}"
    line += f"  N_1={100 * s.N_1:+.1f}%" if np.isfinite(s.N_1) else "  N_1=nan"
    if ladder.max_ladder_depth >= 2:
        line += f"  D={ {k: round(value, 3) for k, value in ladder.D.items()} }"
    return line


@contextmanager
def _timed(steps: Dict[str, Dict], step: str):
    """Store how long the enclosed block took under ``steps[step]["seconds"]``."""
    start_time = perf_counter()
    yield
    steps.setdefault(step, {})["seconds"] = round(perf_counter() - start_time, 2)


def _load_features(features, y, smiles, descriptor_set, include_fingerprint, fingerprint_bits, log):
    """The run's feature table: the caller's matrix, or descriptors computed from SMILES."""
    if features is not None:
        featurization = features_from_matrix(features, y, smiles=smiles)
        log(f"using precomputed features: n={featurization.n_valid}, "
            f"n_features={len(featurization.feature_names)}")
        return featurization
    if smiles is None:
        raise ValueError("analyze() needs either `smiles` or `features`")
    log("featurizing ...")
    featurization = featurize(
        smiles, y, descriptor_set=descriptor_set,
        include_fingerprint=include_fingerprint, fingerprint_bits=fingerprint_bits,
    )
    log(f"n_valid={featurization.n_valid}/{featurization.n_input}, "
        f"n_features={len(featurization.feature_names)}")
    return featurization


def _timing_test(featurization, collinearity_threshold, run_declustered, log,
                 estimate_kwargs) -> None:
    """The timing test. Times a small sample of the fits of every step, on this data and this
    machine, prints the estimates and runs nothing else.
    """
    from .estimate import report_estimates, human_time
    log("timing test: fitting a small sample of each step on this data ...")
    coll = analyze_collinearity(featurization.X, threshold=collinearity_threshold)
    total = report_estimates(
        featurization.X, featurization.y,
        run_declustered=bool(run_declustered and coll.n_clusters < coll.n_features),
        **estimate_kwargs,
    )
    log(f"estimated total:               {human_time(total)}  (the steps above, one after "
        "another; featurization and figures are not included)")


def _log_timing_advice(n_rows, n_jobs, log, **fold_kwargs) -> None:
    """Log a note when the run is projected to take longer than the advice threshold."""
    from .estimate import run_fold_equivalents, timing_advice
    advice = timing_advice(n_rows, *run_fold_equivalents(n_jobs=n_jobs, **fold_kwargs))
    if not advice:
        return
    from joblib import cpu_count
    if n_jobs in (None, 1) and cpu_count() > 1:
        # threads inside one fit gain little at these sizes; processes do
        advice += (f" This run uses one worker; --jobs -1 would spread the fits "
                   f"over the {cpu_count()} cores available here.")
    log("note: " + advice)


def _estimate_steps(featurization, will_decluster, log, estimate_kwargs):
    """Estimate every step before any of them runs. Returns the estimates by step and the
    seconds spent estimating.
    """
    from .estimate import report_estimates, human_time
    estimates: Dict[str, Dict] = {}
    start_time = perf_counter()
    total = report_estimates(
        featurization.X, featurization.y, run_declustered=will_decluster, record=estimates,
        **estimate_kwargs
    )
    estimate_overhead = perf_counter() - start_time
    log(f"estimated total:               {human_time(total)}  (took "
        f"{human_time(estimate_overhead)[1:]} to estimate)")
    return estimates, estimate_overhead


def _run_ebm_cross_check(featurization, n_splits, n_repeats, random_state, steps, log):
    """Run the EBM cross-check on the same folds and repeats as the rest of the analysis, so
    that its spread over folds can be compared with theirs.
    """
    log("EBM / GA2M cross-check ...")
    with _timed(steps, "ebm"):
        ebm = ebm_cross_check(featurization.X, featurization.y, n_splits=n_splits,
                              n_repeats=n_repeats, random_state=random_state)
    if ebm:
        log(f"EBM additive R2={ebm['ebm_additive_R2']:.3f}, "
            f"GA2M R2={ebm['ebm_ga2m_R2']:.3f}, "
            f"pairwise gain={ebm['ebm_pairwise_gain']:.3f}")
    else:
        log('EBM cross-check skipped: the interpret package is not installed '
            '(pip install "ordecomp[ebm]")')
    return ebm


def _rank_interactions(featurization, full_depth, random_state, n_jobs, steps, log):
    """Rank the interactions of a fitted full model by H-statistic, and run the FAST screen
    beside it. Returns ``(interactions, fast)``.
    """
    log("ranking interactions (H-statistic) ...")
    feature_names = featurization.descriptor_names or featurization.feature_names
    h_start = perf_counter()
    full_model = _make_gbm(full_depth, random_state=random_state)
    full_model.fit(featurization.X, featurization.y)
    # n_jobs spreads only EXTRA anchor draws over processes. This call makes one draw, so
    # n_jobs changes nothing here. The cost is in predictions, which scikit-learn already
    # runs on every core.
    # y is passed so that the tables include Omega, the variance of a pair's interaction
    # divided by Var(y). The model above was fitted to featurization.y, so Omega is on
    # that scale. Omega uses no random numbers, so H2 and V are the same with or without
    # it.
    interactions = h_statistic_ranking(
        full_model, featurization.X, feature_names=feature_names,
        y=featurization.y, random_state=random_state, n_jobs=n_jobs,
    )
    steps.setdefault("interactions", {})["seconds"] = round(perf_counter() - h_start, 2)
    steps["interactions"]["trees_kept"] = int(full_model.n_iter_)
    if len(interactions.pairwise):
        top_pair = interactions.pairwise.iloc[0]
        log(f"top pair: {top_pair.feature_i} x {top_pair.feature_j} "
            f"(H2={top_pair.H2:.3f}, Omega={top_pair.Omega:.3f})")
    # FAST (Lou et al. 2013) scores every pair by how much a four-cell table removes from
    # the additive model's residuals. It is cheap, so it runs beside the H-statistic
    # ranking and has no time estimate of its own.
    fast_start = perf_counter()
    fast = fast_interaction_ranking(
        featurization.X, featurization.y, feature_names=feature_names,
        random_state=random_state, n_jobs=n_jobs,
    )
    steps["interactions"]["fast_seconds"] = round(perf_counter() - fast_start, 2)
    if len(fast.pairwise):
        top_fast_pair = fast.pairwise.iloc[0]
        log(f"FAST top pair: {top_fast_pair.feature_i} x {top_fast_pair.feature_j} "
            f"(residual SS removed {100 * top_fast_pair.rss_reduction_frac:.1f}%)")
    return interactions, fast


def _run_perf_importance(featurization, n_splits, n_repeats, exhaustive_triples, random_state,
                         n_jobs, steps, log):
    """Run the perf importance step and log its strongest pair and triple."""
    log("performance-based interaction importance (held-out ΔR²) ...")
    with _timed(steps, "perf"):
        perf = performance_interaction_importance(
            featurization.X, featurization.y,
            feature_names=featurization.descriptor_names or featurization.feature_names,
            n_splits=n_splits, n_repeats=n_repeats, exhaustive_triples=exhaustive_triples,
            random_state=random_state, n_jobs=n_jobs,
        )
    steps["perf"].update(pairs_scanned=len(perf.pairwise), triples_scanned=len(perf.threeway))
    if len(perf.pairwise):
        top_pair = perf.pairwise.iloc[0]
        log(f"most performance-modulating pair: {top_pair.feature_i} x {top_pair.feature_j} "
            f"(ΔR²={top_pair.delta_R2:+.3f})")
    if len(perf.threeway):
        top_triple = perf.threeway.iloc[0]
        log(f"most performance-modulating triple: {top_triple.feature_i} x "
            f"{top_triple.feature_j} x {top_triple.feature_k} "
            f"(pure-3way ΔR²={top_triple.delta_R2:+.3f})")
    return perf


def _run_null_calibration(featurization, ladder, n_null, null_kwargs, steps, log):
    """P-values against the additive null, for the ladder differences this run fitted.

    Only fitted differences are passed. The null's own default list is ``D2``, ``D3`` and
    ``D_higher``, and a difference that was never fitted would read 0 against a null of 0 and
    report ``p = 1``.
    """
    log(f"null calibration ({n_null} additive-null replicates) ...")
    with _timed(steps, "null"):
        null = additive_null_calibration(
            featurization.X, featurization.y, observed_D=ladder.D, n_null=n_null,
            keys=[k for k in ladder.D if k != "D1"], **null_kwargs,
        )
    log(f"null p-values: { {k: round(p_value,3) for k,p_value in null.p_value.items()} }")
    return null


def analyze(
    smiles: Optional[Sequence[str]] = None,
    y: Optional[Sequence[float]] = None,
    name: str = "dataset",
    features: Optional["pd.DataFrame"] = None,
    descriptor_set: str = "common",
    include_fingerprint: bool = False,
    fingerprint_bits: int = 1024,
    max_ladder_depth: int = 1,
    full_depth: int = 8,
    n_splits: int = 5,
    n_repeats: int = 2,
    collinearity_threshold: float = 0.9,
    run_declustered: bool = True,
    run_ebm: bool = False,          # optional: EBM cross-check (needs the 'ebm' extra)
    run_interactions: bool = True,
    run_perf: bool = False,         # optional: held-out gain in R2 per pair and triple (slow)
    exhaustive_triples: bool = False,
    run_null: bool = False,         # optional: p-values for the ladder against an additive null
    n_null: int = 25,
    # Repeats of cross-validation for each null draw. The default is n_repeats. A null
    # draw must be as noisy over folds as the observed value it is compared with, or the
    # p-value (#{null >= observed} + 1) / (n_null + 1) is not valid. Lower it only to
    # trade validity for time.
    null_n_repeats: Optional[int] = None,
    random_state: int = 0,
    n_jobs: int = 1,
    verbose: bool = True,
    announce_estimates: bool = False,
    estimate_only: bool = False,
    # Simulated draws per planted share in a detection-floor run that the CALLER makes
    # after this returns (the CLI's --detection-floor). Used only by the timing test and
    # the timing advice, so that they describe the whole run.
    floor_draws: int = 0,
    # The bracket, on by default: the full model's additive projection is fitted on every
    # fold, which gives N_lo, N_lo_mean and N_up. noise_ceiling is the R2_ceiling of
    # docs/method.md, an UPPER bound on the fraction of the variance that can be
    # explained. None means 1, which is always valid.
    bracket: bool = True,
    noise_ceiling: Optional[float] = None,
) -> AnalysisResult:
    """Run the whole analysis on SMILES or on a feature matrix.

    Run by default:
        - checks for correlated features
        - the bracket and the depth-1 reading (``max_ladder_depth=1``, ``bracket=True``), on
          all the features and again on one feature from each group of correlated ones
        - the H-statistic ranking of interactions

    Optional:
        - ``max_ladder_depth >= 2`` adds the ladder, the fits at the depths in between
        - ``run_null`` adds p-values for the ladder against a simulated additive response
        - ``run_perf`` adds the held-out gain in R2 from each pair and triple of features
        - ``run_ebm`` adds the EBM cross-check

    ``noise_ceiling`` scales the bracket. It must be an upper bound on the fraction of the
    variance that can be explained. ``None`` means 1.

    Returns an :class:`AnalysisResult`, or ``None`` with ``estimate_only=True``.
    """
    def _log(message):
        if verbose:
            print(f"[{name}] {message}", flush=True, file=sys.stderr)

    featurization = _load_features(features, y, smiles, descriptor_set, include_fingerprint,
                                   fingerprint_bits, _log)

    # the EBM cross-check is skipped on wide or fingerprint feature sets
    ebm_will_run = run_ebm and len(featurization.descriptor_names) <= 60 and not include_fingerprint
    estimate_kwargs = dict(
        run_perf=run_perf, run_null=run_null, run_ebm=ebm_will_run,
        run_interactions=run_interactions, run_core=True, floor_draws=floor_draws,
        n_splits=n_splits, max_ladder_depth=max_ladder_depth, full_depth=full_depth, n_null=n_null,
        exhaustive_triples=exhaustive_triples, n_jobs=n_jobs, random_state=random_state,
        log=_log, n_repeats=n_repeats, null_n_repeats=null_n_repeats, bracket=bracket,
    )

    if estimate_only:
        _timing_test(featurization, collinearity_threshold, run_declustered, _log, estimate_kwargs)
        return None

    if announce_estimates:
        _log_timing_advice(
            featurization.n_valid, n_jobs, _log,
            n_splits=n_splits, n_repeats=n_repeats,
            run_declustered=run_declustered, run_null=run_null, n_null=n_null,
            null_n_repeats=null_n_repeats, floor_draws=floor_draws, run_perf=run_perf,
            n_features=len(featurization.feature_names),
            exhaustive_triples=exhaustive_triples,
        )

    t_run = perf_counter()
    steps: Dict[str, Dict] = {}

    _log("collinearity diagnostics ...")
    coll = analyze_collinearity(featurization.X, threshold=collinearity_threshold)
    will_decluster = bool(run_declustered and coll.n_clusters < coll.n_features)

    # Estimate every step before any of them runs. The total is then known at the start,
    # and each estimate can be stored beside the time the step took. This is done only
    # when a step beyond the core fits is on. The H-statistic ranking, on by default,
    # counts as one. A run of the core fits alone is short, and timing two of its ten
    # folds first would add a fifth to it.
    estimates: Dict[str, Dict] = {}
    estimate_overhead = 0.0
    if announce_estimates and (run_perf or run_null or run_ebm or run_interactions or floor_draws):
        estimates, estimate_overhead = _estimate_steps(featurization, will_decluster, _log,
                                                       estimate_kwargs)

    _log(f"clusters={coll.n_clusters}/{coll.n_features}, cond={coll.condition_number:.0f}, "
         f"maxVIF={coll.vif.max():.1f}, max|corr|={coll.max_offdiag_abs_corr:.2f}")

    fit_kwargs = dict(
        max_ladder_depth=max_ladder_depth, full_depth=full_depth, n_splits=n_splits,
        n_repeats=n_repeats, random_state=random_state, n_jobs=n_jobs, bracket=bracket,
        noise_ceiling=noise_ceiling,
    )
    what = "bracket" if bracket else "held-out fits"
    if max_ladder_depth >= 2:
        what += f" and within-family ladder to depth {max_ladder_depth}"
    _log(f"{what} (full feature set) ...")
    with _timed(steps, "ladder"):
        ladder = depth_ladder(featurization.X, featurization.y, **fit_kwargs)
    _log(_headline(ladder))

    ladder_declustered = None
    if will_decluster:
        _log(f"{what} (de-correlated representatives) ...")
        with _timed(steps, "ladder_declustered"):
            ladder_declustered = depth_ladder(
                featurization.X[coll.representatives], featurization.y, **fit_kwargs
            )
        _log("declustered: " + _headline(ladder_declustered))

    ebm = None
    if ebm_will_run:
        ebm = _run_ebm_cross_check(featurization, n_splits, n_repeats, random_state, steps, _log)

    interactions = fast = None
    if run_interactions:
        interactions, fast = _rank_interactions(featurization, full_depth, random_state, n_jobs,
                                                steps, _log)

    perf = None
    if run_perf:
        perf = _run_perf_importance(featurization, n_splits, n_repeats, exhaustive_triples,
                                    random_state, n_jobs, steps, _log)

    null = None
    if run_null:
        null_kwargs = dict(
            max_ladder_depth=max_ladder_depth, full_depth=full_depth, n_splits=n_splits,
            n_repeats=(n_repeats if null_n_repeats is None else null_n_repeats),
            random_state=random_state, n_jobs=n_jobs,
        )
        null = _run_null_calibration(featurization, ladder, n_null, null_kwargs, steps, _log)

    for step, estimate in estimates.items():          # a step estimated but not run (the
        steps.setdefault(step, {}).update(estimate)   # caller's detection floor) keeps its estimate
    return AnalysisResult(
        name=name, features=featurization, collinearity=coll, result=ladder.bracket,
        result_declustered=(
            ladder_declustered.bracket if ladder_declustered is not None else None
        ),
        ebm=ebm, interactions=interactions, perf=perf, null=null, fast=fast,
        ladder=ladder, ladder_declustered=ladder_declustered,
        timing=_timing_block(steps, perf_counter() - t_run, estimate_overhead, n_jobs),
        config=dict(
            descriptor_set=descriptor_set, include_fingerprint=include_fingerprint,
            max_ladder_depth=max_ladder_depth, full_depth=full_depth, n_splits=n_splits,
            n_repeats=n_repeats, bracket=bracket, noise_ceiling=noise_ceiling,
            collinearity_threshold=collinearity_threshold,
            n_null=n_null, random_state=random_state,
        ),
    )
