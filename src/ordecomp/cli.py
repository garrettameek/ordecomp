"""Command-line interface.

    ordecomp table.csv --features --y-col y --out results/
    ordecomp data.csv --smiles-col smiles --y-col pIC50 --out results/

Runs the nonadditivity analysis on a precomputed feature matrix (or a SMILES and
response CSV) and writes a JSON summary, ranked-interaction tables, and figures.
The default run reports the bracket [N_lo, N_up], with the fold-mean lower bound
N_lo_mean and the depth-1 reading N_1 beside it. Intermediate depths (--ladder-depth 2 or
more, the within-family ladder) and the ladder's additive null are opt-in.
"""
from __future__ import annotations

import argparse
import json
import math
import numbers
import os
import sys

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ordecomp",
        description="Bound the nonadditive share of the predictable signal in a tabular "
                    "(or SMILES) regression dataset from held-out predictions.",
    )
    p.add_argument("csv", help="input CSV with a SMILES column and an activity column")
    p.add_argument("--smiles-col", default="smiles")
    p.add_argument("--y-col", required=True, help="activity column (e.g. pIC50/pKi)")
    p.add_argument("--name", default=None)
    p.add_argument("--out", default="ordecomp_out")
    p.add_argument("--descriptor-set", default="common", choices=["common", "full"])
    p.add_argument("--features", action="store_true",
                   help="treat the input CSV as a precomputed feature matrix and skip "
                        "RDKit featurization (no RDKit needed, and results are identical "
                        "across RDKit versions); every column except --y-col (and "
                        "--smiles-col/--replicate-col if present) is used as a feature")
    p.add_argument("--fingerprint", action="store_true",
                   help="append a folded Morgan fingerprint block")
    p.add_argument("--fp-bits", type=int, default=1024)
    p.add_argument("--ladder-depth", dest="max_ladder_depth", type=int, default=1,
                   help="deepest restricted rung. 1 (default) fits only the bracket's two "
                        "arms; 2 or more adds the within-family ladder rungs, whose "
                        "differences are readings of one model family, not per-order shares")
    p.add_argument("--full-depth", type=int, default=8)  # must match depth_ladder()
    p.add_argument("--no-bracket", action="store_true",
                   help="skip the full model's additive projection, so no N_lo / N_up")
    p.add_argument("--noise-ceiling", type=float, default=None,
                   help="the bracket's noise ceiling (R2_ceiling in docs/method.md): an "
                        "UPPER bound on the explainable fraction of the response variance "
                        "(default 1, always valid). The assay-noise ceiling this command "
                        "reports is a point estimate, not an upper bound, so it is not "
                        "applied automatically")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--n-repeats", type=int, default=2)
    p.add_argument("--collinearity-threshold", type=float, default=0.9)
    p.add_argument("--n-null", type=int, default=25,
                   help="with --null, additive-null permutation replicates (default 25; the "
                        "p-value floor is 1/(n_null+1))")
    p.add_argument("--replicate-col", default=None,
                   help="column of compound identifiers; repeated values are treated as "
                        "replicate measurements and give a data-driven assay-noise R^2 ceiling")
    p.add_argument("--sigma", type=float, default=None,
                   help="per-measurement noise SD (activity units) for the R^2 ceiling "
                        "when there are no replicates")
    p.add_argument("--endpoint", default=None,
                   help="endpoint name (pKi/pIC50/...) for a literature noise sigma when "
                        "neither replicates nor --sigma are given; defaults to --y-col")
    p.add_argument("--nn-sigma", action="store_true",
                   help="with no replicates, estimate the noise sigma from the feature "
                        "matrix by nearest-neighbor response differences (Devroye et al. "
                        "2018). The estimate overshoots the noise at finite n, so the "
                        "ceiling it gives is a point estimate biased low, reported beside "
                        "the bracket and not applied to it")
    p.add_argument("--no-ceiling", action="store_true",
                   help="skip the assay-noise R^2 ceiling")
    p.add_argument("--detection-floor", action="store_true",
                   help="simulate the detection floor of the depth-1 reading N_1: the "
                        "smallest planted nonadditive fraction it distinguishes from zero at "
                        "this dataset's n, p and R^2 (planted order-2 signal). Costs about 20 "
                        "extra runs of the two arms, on synthetic data, so off by default")
    p.add_argument("--floor-warn-below", type=float, default=15.0,
                   help="without the bracket: N_1 (in %%) under which the run warns that "
                        "the reading may sit below the detection floor (default 15)")
    p.add_argument("--floor-draws", type=int, default=3,
                   help="synthetic draws per planted fraction for --detection-floor "
                        "(default 3)")
    # Heavy analyses are OFF by default (keep the default run fast) and opt-in:
    p.add_argument("--perf", action="store_true",
                   help="also run performance-based interaction importance "
                        "(held-out ΔR² per pair/triple); slow, off by default")
    p.add_argument("--ebm", action="store_true",
                   help="also run the EBM/GA2M cross-check (needs the 'ebm' extra); "
                        "off by default")
    p.add_argument("--null", action="store_true",
                   help="also run the additive-null Monte Carlo p-values of the fitted rung "
                        "differences (off by default; the bracket's N_lo > 0 is the "
                        "per-dataset significance test)")
    p.add_argument("--full", action="store_true",
                   help="run every analysis: top-pair ranking, held-out ΔR², "
                        "null calibration, and the EBM cross-check")
    p.add_argument("--exhaustive-triples", action="store_true",
                   help="with --perf, scan every triple (slow; finds pure "
                        "high-order interactions that heredity screens miss)")
    # On by default (fast enough); use these to turn them off:
    p.add_argument("--no-interactions", action="store_true",
                   help="skip the H-statistic top-pair ranking")
    # The null is off by default; --no-null still cancels --null/--full.
    p.add_argument("--no-null", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--timing-test", dest="estimate_only",
                   action="store_true",
                   help="time a small sample of every enabled step's fits on this data and "
                        "this machine, print an estimate per step and a total, and exit "
                        "without running the analysis. Costs a percent or so of the run it "
                        "describes. Advisable before any large run: a normal run says so, "
                        "and names the sample count where that starts, when it projects "
                        "itself past 30 minutes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1,
                   help="parallel workers for the CV fits / null / interaction scan "
                        "(-1 = all cores)")
    return p


def _json_ready(data):
    """``data`` with every non-finite float replaced by None, recursively. ``json`` writes
    those as a bare NaN or Infinity, which is not valid JSON and which strict parsers
    reject. None is written as null, the summary's own convention for a missing value."""
    if isinstance(data, dict):
        return {k: _json_ready(value) for k, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [_json_ready(value) for value in data]
    if isinstance(data, numbers.Real) and not math.isfinite(data):
        return None
    return data


def _analysis_options(args, name: str) -> dict:
    """The keyword arguments both entry paths of :func:`ordecomp.analyze` share."""
    run_perf = args.perf or args.full
    run_ebm = args.ebm or args.full
    run_interactions = args.full or not args.no_interactions
    run_null = (args.null or args.full) and not args.no_null
    bracket = not args.no_bracket
    return dict(
        name=name, max_ladder_depth=args.max_ladder_depth, full_depth=args.full_depth,
        bracket=bracket, noise_ceiling=args.noise_ceiling,
        n_splits=args.n_splits, n_repeats=args.n_repeats,
        collinearity_threshold=args.collinearity_threshold,
        run_ebm=run_ebm, run_interactions=run_interactions,
        run_perf=run_perf, exhaustive_triples=args.exhaustive_triples,
        run_null=run_null, n_null=args.n_null, random_state=args.seed,
        n_jobs=args.jobs,
        announce_estimates=True, estimate_only=args.estimate_only,
        floor_draws=(args.floor_draws if args.detection_floor else 0),
    )


def _add_noise_ceiling(args, df, fit_matrix, summary) -> None:
    """Add the assay-noise R2 ceiling to ``summary`` when the run has what it needs:
    replicates, a supplied or literature sigma, or ``--nn-sigma``. ``fit_matrix`` is the
    matrix the fits used (precomputed columns, or the featurization built from SMILES).
    The ceiling says whether a modest R2 is noise-limited or model-limited."""
    from .noise import noise_ceiling, LITERATURE_SIGMA
    group_ids = None
    if args.replicate_col:
        if args.replicate_col in df.columns:
            group_ids = df[args.replicate_col].values
        else:
            print(f"warning: replicate column {args.replicate_col!r} not found; "
                  f"falling back to --sigma/--endpoint", file=sys.stderr)
    endpoint = args.endpoint or args.y_col
    can_ceiling = (group_ids is not None or args.sigma is not None or args.nn_sigma
                   or (endpoint and endpoint.lower() in LITERATURE_SIGMA))
    if can_ceiling:
        try:
            nn_kw = {}
            if args.nn_sigma:
                nn_kw = dict(X=fit_matrix, sigma_from_X=True, run_fits=False)
            ceiling = noise_ceiling(df[args.y_col].values, ids=group_ids,
                                    sigma=args.sigma, endpoint=endpoint, **nn_kw)
            ceiling_summary = ceiling.summary()
            # a point estimate of the ceiling, not an upper bound, so the bracket
            # does not use it; --noise-ceiling supplies the bracket's ceiling
            ceiling_summary["applied_to_bracket"] = False
            if ceiling.r2_ceiling and ceiling.r2_ceiling > 0 and summary.get("R2_full") is not None:
                ceiling_summary["r2_full"] = summary["R2_full"]
                ceiling_summary["fraction_of_ceiling"] = round(
                    float(summary["R2_full"]) / ceiling.r2_ceiling, 4)
            summary["noise_ceiling"] = ceiling_summary
            print(f"noise ceiling: {ceiling.verdict}")
        except Exception as e:
            print(f"warning: noise ceiling skipped: {e}", file=sys.stderr)


def _run_detection_floor(args, name: str, summary) -> None:
    """Run the detection-floor sweep and add it to ``summary``: the smallest planted N
    that the depth-1 reading N_1 resolves above its own synthetic null at this
    (n, p, R2). It bounds what a true N below it would look like. It does not classify
    the observed N_1, which is attenuated at small n."""
    r2_full, N_pct = summary.get("R2_full"), summary.get("N_1_pct")
    from .calibration import detection_floor
    import numpy as np
    r2_clipped = float(np.clip(r2_full, 0.05, 0.95))
    try:
        from time import perf_counter
        t_floor = perf_counter()
        floor = detection_floor(
            n_samples=int(summary["n_samples"]), n_features=int(summary["n_features"]),
            r2_ceiling=r2_clipped, n_draws=args.floor_draws, random_state=args.seed,
            max_ladder_depth=args.max_ladder_depth, full_depth=args.full_depth,
            n_splits=args.n_splits, n_repeats=args.n_repeats, n_jobs=args.jobs)
        if "timing" in summary:              # beside the estimate analyze() stored for it
            summary["timing"]["steps"].setdefault("detection_floor", {})["seconds"] = round(
                perf_counter() - t_floor, 2)
        detected = floor.loc[floor.get("detected", False) == True, "N_true"]
        floor_pct = float(detected.min()) if len(detected) else None
        null_row = floor.loc[floor.N_true == 0.0]
        null_bias = float(null_row.N_hat_mean.iloc[0]) if len(null_row) else None
        summary["detection_floor"] = {
            "status": "run",
            "floor_N_pct": floor_pct,
            "null_recovered_N_pct": null_bias,
            "null_threshold_pct": floor.attrs.get("threshold"),
            "N_1_observed_pct": round(N_pct, 2),
            "reading": (
                "a true nonadditive fraction up to the floor cannot be excluded by N_1 at this n, p "
                "and R2; the observed N_1 is attenuated and is not classified "
                "against the floor"
            ),
            "planted_order": 2,
            "n_draws": args.floor_draws,
            "r2_ceiling_used": r2_clipped,
            "grid": floor.round(3).to_dict(orient="records"),
        }
        floor.to_csv(os.path.join(args.out, f"{name}_detection_floor.csv"), index=False)
        if floor_pct is None:
            print(f"detection floor: no planted fraction up to {floor.N_true.max():.0f}% was "
                  f"recovered by N_1 above the null at n={summary['n_samples']}; a small "
                  f"observed N_1 (here {N_pct:.1f}%) is not evidence of additivity")
        else:
            print(
                f"detection floor: {floor_pct:.0f}% at n={summary['n_samples']}, "
                f"p={summary['n_features']}, R2={r2_full:.2f} (planted 0 reads "
                f"{null_bias:+.1f}%). A true nonadditive fraction up to {floor_pct:.0f}% cannot be "
                f"excluded by N_1, so read the observed N_1={N_pct:.1f}% as 'additive "
                f"to within {floor_pct:.0f}% at this sample size', not as 'additive'."
            )
    except Exception as e:
        print(f"warning: detection floor skipped: {e}", file=sys.stderr)


def _note_lower_bound_not_significant(bracket_block) -> None:
    """With the bracket, detection is N_lo > 0; the N_1 threshold is not needed."""
    note = ("the lower bound is not significant (N_lo = 0): nonadditivity was not "
            "detected at this sample size. That is not evidence that the response is "
            "additive; the upper bound says how much nonadditive signal the data "
            "cannot rule out.")
    bracket_block["note"] = note
    print("caution: " + note)


def _note_small_depth1_reading(args, summary, N_pct) -> None:
    """Without the bracket, caution against reading a small N_1 as additivity."""
    note = (f"observed N_1={N_pct:.1f}% is under {args.floor_warn_below:.0f}%. The "
            f"reading is attenuated at small n, and a true N up to this "
            f"dataset's detection floor cannot be excluded, so read it as 'additive "
            f"to within the floor at this sample size', not as 'additive'. Rerun with "
            f"the bracket (drop --no-bracket) or with --detection-floor.")
    summary["detection_floor"] = {"status": "not run", "N_1_observed_pct": round(N_pct, 2),
                                  "warn_below_pct": args.floor_warn_below, "note": note}
    print("caution: " + note)


def _write_tables(analysis, out_dir: str, name: str) -> None:
    """Write the ranking tables and the correlation matrix beside the summary."""
    if analysis.interactions is not None:
        analysis.interactions.pairwise.to_csv(
            os.path.join(out_dir, f"{name}_pairwise_Hstat.csv"), index=False
        )
        analysis.interactions.threeway.to_csv(
            os.path.join(out_dir, f"{name}_threeway_Hstat.csv"), index=False
        )
    if analysis.perf is not None:
        analysis.perf.pairwise.to_csv(
            os.path.join(out_dir, f"{name}_pairwise_performance.csv"), index=False
        )
        analysis.perf.threeway.to_csv(
            os.path.join(out_dir, f"{name}_threeway_performance.csv"), index=False
        )
    analysis.collinearity.corr.to_csv(os.path.join(out_dir, f"{name}_correlation.csv"))


def _print_headline(name: str, analysis, summary, bracket_block, N_pct) -> None:
    """One line to stdout; the full detail is in the JSON file."""
    r2_full = summary.get("R2_full")
    if r2_full is not None:
        line = f"\n{name}: R2_full={r2_full:.3f}"
        result = analysis.result           # raw values, so the line rounds once, as the log does
        if bracket_block is not None:
            import numpy as np
            as_percent = lambda value: (
                "n/a" if value is None or not np.isfinite(value) else f"{100 * value:.1f}%"
            )
            # the reported bracket, [N_lo, N_up], with the
            # fold-mean lower bound beside it
            line += (
                f", nonadditive fraction in [{as_percent(result.N_lo)}, {as_percent(result.N_up)}]"
                f" ({'significant' if bracket_block['significant'] else 'not significant'},"
                f" fold-mean N_lo_mean={as_percent(result.N_lo_mean)})"
            )
        if N_pct is not None:
            line += f", N_1={100 * result.N_1:+.1f}%"
        top_pair = summary.get("top_pairwise_Hstat")
        if top_pair:
            line += f", top pair {top_pair[0]['feature_i']}×{top_pair[0]['feature_j']}"
        print(line)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from .pipeline import analyze

    df = pd.read_csv(args.csv)
    if not args.features and args.smiles_col not in df.columns:
        print(f"error: smiles column {args.smiles_col!r} not found; columns={list(df.columns)}",
              file=sys.stderr)
        return 2
    if args.y_col not in df.columns:
        print(f"error: y column {args.y_col!r} not found; columns={list(df.columns)}",
              file=sys.stderr)
        return 2

    name = args.name or os.path.splitext(os.path.basename(args.csv))[0]
    if not args.estimate_only:       # the timing test writes nothing; a run fails early on a bad path
        os.makedirs(args.out, exist_ok=True)

    common = _analysis_options(args, name)
    if args.features:
        exclude = {args.y_col, args.smiles_col, args.replicate_col}
        feat_cols = [column for column in df.columns if column not in exclude]
        if not feat_cols:
            print("error: --features set but no feature columns remain after excluding "
                  f"{sorted(column for column in exclude if column)}", file=sys.stderr)
            return 2
        smiles_ref = df[args.smiles_col].tolist() if args.smiles_col in df.columns else None
        analysis = analyze(smiles=smiles_ref, y=df[args.y_col].values,
                           features=df[feat_cols], **common)
    else:
        analysis = analyze(
            df[args.smiles_col].tolist(), df[args.y_col].values,
            descriptor_set=args.descriptor_set, include_fingerprint=args.fingerprint,
            fingerprint_bits=args.fp_bits, **common,
        )

    if analysis is None:      # --timing-test: estimates were printed, nothing to write
        return 0

    summary = analysis.summary()

    if not args.no_ceiling:
        fit_matrix = df[feat_cols] if args.features else analysis.features.X
        _add_noise_ceiling(args, df, fit_matrix, summary)

    # Whether nonadditivity is detected is the bracket's question (N_lo > 0); the
    # detection floor and the two cautions below say how to read a small result.
    N_pct = summary.get("N_1_pct")
    bracket_block = summary.get("bracket")
    if N_pct is not None and args.detection_floor:
        _run_detection_floor(args, name, summary)
    elif bracket_block is not None and not bracket_block["significant"]:
        _note_lower_bound_not_significant(bracket_block)
    elif bracket_block is None and N_pct is not None and N_pct < args.floor_warn_below:
        _note_small_depth1_reading(args, summary, N_pct)
    if not summary.get("resolved", True):
        print("caution: R2_full does not clear twice its fold-to-fold SD, so this dataset is "
              "unresolved. The bracket is still valid, only wide; N_1 divides by R2_full "
              "and should not be quoted")

    summary_path = os.path.join(args.out, f"{name}_summary.json")
    with open(summary_path, "w") as handle:
        json.dump(_json_ready(summary), handle, indent=2, default=str)

    _write_tables(analysis, args.out, name)

    if not args.no_figures:
        try:
            from . import plots
            plots.save_all(analysis, args.out, name)
            print(f"figures written to {args.out}/")
        except Exception as e:
            print(f"warning: figure generation failed: {e}", file=sys.stderr)

    _print_headline(name, analysis, summary, bracket_block, N_pct)
    print(f"summary written to {summary_path}")
    print(f"all outputs in {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
