"""ordecomp: bounds on how much of a predictable response no additive model can represent.

An additive model is a sum of one-feature functions. The nonadditive fraction is the share
of the predictable variance that no such sum can represent. The package estimates it for
tabular regression.

:func:`nonadditivity_bracket` bounds that fraction from three cross-validated fits per fold:
    - a boosted model of depth-1 trees, which is additive
    - a boosted model of deep trees, the full model
    - the additive projection of the full model: the additive model closest to its
      predictions

:func:`depth_ladder` can also fit the depths in between (``max_ladder_depth >= 2``). Those
fits are optional. They describe one model family and are not shares of variance per
interaction order.
"""
from .features import FeaturizationResult
from .chem.molecules import featurize
from .collinearity import analyze_collinearity, CollinearityReport
from .boosting import estimator_config, ConvergenceCapWarning
from .bracket import nonadditivity_bracket, BracketResult
from .ladder import depth_ladder, depth_ladders, LadderResult
from .ebm import ebm_cross_check
from .result import result_summary
# The bracket's projection functions. They are public, so their names and arguments do not
# change without a version bump (docs/stability.md). The order-k projections belong to the
# optional ladder.
# `slack` is exported as `bracket_slack`, the name of the field on BracketResult and in
# result_summary rows.
from .projection import (
    additive_projection,
    fold_projection_scores,
    FoldProjectionScores,
    order_projection,
    fold_order_projection_scores,
    FoldOrderProjectionScores,
    slack as bracket_slack,
    LEAK_WARNING_THRESHOLD,
    BRACKET_CONFIDENCE,
    cv_mean_lcb,
    # the log-loss objective (experimental; binary 0/1 responses)
    deviance_explained,
    additive_logit_projection,
    fold_projection_scores_log_loss,
)
from .interactions import h_statistic_ranking, InteractionRanking
from .fast import fast_interaction_ranking, FASTRanking
from .perf_importance import (
    performance_interaction_importance,
    fold_seed,
    select_interaction_pairs,
    select_interaction_triples,
    PerfImportance,
)
from .nulls import (additive_null_calibration, pairwise_null_calibration,
                    ladder_null_calibration, NullCalibration)
from .pipeline import analyze, AnalysisResult
from .chem.mmp import mmp_nonadditivity, MMPNonadditivityResult
from .synthetic import (
    planted_interaction,
    planted_with_target,
    rotate_basis,
    givens_matrix,
    givens_basis,
    givens_truth,
    analytic_order_shares,
)
from .chem.crosswalk import basis_ladder_sweep, structure_vs_descriptor_order
from .bases import (
    matched_dimension_sweep,
    build_basis_conditions,
    summarize_matched_dimension,
    greedy_decorrelated_subset,
    pad_with_noise,
)
from .calibration import (
    sample_size_curve,
    plateau_report,
    subsample_interval,
    detection_floor,
    attenuation_surface,
    partial_spearman,
)
from .noise import noise_ceiling, NoiseCeiling, nn_noise_sigma, NNNoise

__version__ = "0.16.0"

__all__ = [
    "featurize",
    "FeaturizationResult",
    "analyze_collinearity",
    "CollinearityReport",
    # the reported bracket
    "nonadditivity_bracket",
    "depth_ladder",
    "depth_ladders",
    "ebm_cross_check",
    "result_summary",
    "estimator_config",
    "BracketResult",
    "LadderResult",
    "ConvergenceCapWarning",
    # bracket projection functions
    "additive_projection",
    "fold_projection_scores",
    "FoldProjectionScores",
    "order_projection",
    "fold_order_projection_scores",
    "FoldOrderProjectionScores",
    "bracket_slack",
    "LEAK_WARNING_THRESHOLD",
    # the bracket at a stated confidence level
    "BRACKET_CONFIDENCE",
    "cv_mean_lcb",
    # the log-loss objective (experimental)
    "deviance_explained",
    "additive_logit_projection",
    "fold_projection_scores_log_loss",
    # the best R2 that measurement noise allows
    "noise_ceiling",
    "NoiseCeiling",
    "nn_noise_sigma",
    "NNNoise",
    "h_statistic_ranking",
    "fast_interaction_ranking",
    "FASTRanking",
    "InteractionRanking",
    "performance_interaction_importance",
    "fold_seed",
    "select_interaction_pairs",
    "select_interaction_triples",
    "PerfImportance",
    "additive_null_calibration",
    "pairwise_null_calibration",
    "ladder_null_calibration",
    "NullCalibration",
    "analyze",
    "AnalysisResult",
    # nonadditivity measured on matched molecules (cycles and cubes)
    "mmp_nonadditivity",
    "MMPNonadditivityResult",
    # simulated data with a known answer, and feature rotations
    "planted_interaction",
    "planted_with_target",
    "rotate_basis",
    "givens_matrix",
    "givens_basis",
    "givens_truth",
    "analytic_order_shares",
    # comparisons across feature sets
    "basis_ladder_sweep",
    "structure_vs_descriptor_order",
    # feature-set comparisons at a matched number of features
    "matched_dimension_sweep",
    "build_basis_conditions",
    "summarize_matched_dimension",
    "greedy_decorrelated_subset",
    "pad_with_noise",
    # sample-size checks
    "sample_size_curve",
    "plateau_report",
    "subsample_interval",
    "detection_floor",
    "attenuation_surface",
    "partial_spearman",
]
