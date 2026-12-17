#!/usr/bin/env python3
"""Assert that every number the docs quote matches the file or constant it came from.

The ReadTheDocs pages and the docstrings autodoc renders quote results from runs
(a panel median, a count of series, a coverage count) and settings from the code
(the confidence level, the schedule). Nothing in the build checked them, so a rerun
or a changed default could move a value out from under a sentence. This does that
check, the way the manuscripts' check_consistency.py does it for the TeX.

    python docs/check_numbers.py                      # from the repo root
    python docs/check_numbers.py --list               # what is covered, without running
    python docs/check_numbers.py --uncovered method.md
    python docs/check_numbers.py --write-fragments    # regenerate docs/_generated/*.md
    ORDECOMP_RECORD_ROOT=~ python docs/check_numbers.py

Four kinds of source:

  * ``package``: the installed ordecomp (defaults and constants). SKIP when it does
    not import.
  * ``record:<name>``: a file of the run of record, named in docs/record/MANIFEST.tsv
    with a label for its directory, its path inside that directory, its SHA-256 and
    its provenance. docs/record/roots.local.tsv, which is not committed, says which
    directory under the record root (the parent of this repo by default) each label is. The files stay in the manuscript repositories until
    the papers are public; the gate verifies the hash so it is reading the run of
    record and not a moved file. SKIP when the file is absent, FAIL when it is present
    with another hash (a new run of record: update the manifest, rerun, retype).
  * ``repo:<path>``: a file shipped in this repository (the example data, the example
    runs' summaries under examples/expected/, the fold-time benchmark).
  * ``none``: a number with no saved source. Reported NOT CHECKED on every run until a
    file exists; the fix is to produce one.

Tables are not typed: the pages include fragments under docs/_generated/, each rendered
from a file in this repository by a function below. The gate re-renders every fragment
and fails if the committed text differs; ``--write-fragments`` rewrites them.

Each check reads its quoted value out of the document through docs/number_anchors.tsv:
a snippet of the sentence with the number as @@ (other numbers in the snippet are @@
too, and ``which`` says which one is read). A reworded sentence stops matching and
fails loudly. ``--uncovered PAGE`` lists the numbers in a page's prose that no anchor
reads and docs/number_exempt.tsv does not excuse (definitions, analytic facts,
version numbers, and whole sections measured on an earlier release).

Exit status is 1 if any check fails, so CI can gate on it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import inspect
import json
import math
import os
import re
import statistics as st
import sys
from typing import Callable, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ANCHORS = os.path.join(HERE, "number_anchors.tsv")
EXEMPT = os.path.join(HERE, "number_exempt.tsv")
MANIFEST = os.path.join(HERE, "record", "MANIFEST.tsv")
# Which directory each label of the manifest stands for on this machine. The file is local
# and not committed. Each line is a label, a tab and a directory, either absolute or
# relative to the record root (the parent of this repository by default, ORDECOMP_RECORD_ROOT
# to override). A label with no line counts as absent, and its checks are reported SKIP.
LOCAL_ROOTS = os.path.join(HERE, "record", "roots.local.tsv")

NUMBER_PATTERN = r"([-+−]?\d[\d,]*(?:\.\d+)?)"


# --------------------------------------------------------------------------- #
#  sources
# --------------------------------------------------------------------------- #

class Record:
    """Files of the run of record, located through the manifest and pinned by hash."""

    def __init__(self, root: str):
        self.root = root
        self.entries: Dict[str, dict] = {}
        self._rows: Dict[str, list] = {}
        self.hash_problems: Dict[str, str] = {}
        with open(MANIFEST) as handle:
            for row in csv.DictReader(_strip_comments(handle), delimiter="\t"):
                self.entries[row["name"]] = row
        # label -> directory, absolute or relative to the record root
        self.directories: Dict[str, str] = {}
        if os.path.exists(LOCAL_ROOTS):
            with open(LOCAL_ROOTS) as handle:
                for line in _strip_comments(handle):
                    if line.strip():
                        label, directory = line.rstrip("\n").split("\t")[:2]
                        self.directories[label.strip()] = os.path.expanduser(directory.strip())

    def path(self, name: str) -> Optional[str]:
        """Where the file is on this machine, or None when its label has no directory here.

        A manifest path is ``<label>/<path inside that directory>``.
        """
        label, _, inside = self.entries[name]["path"].partition("/")
        if label not in self.directories:
            return None
        return os.path.join(self.root, self.directories[label], inside)

    def status(self, name: str) -> Optional[str]:
        """None when the file is present and its hash matches, else the reason."""
        if name not in self.entries:
            return f"not in MANIFEST: {name}"
        p = self.path(name)
        if p is None or not os.path.exists(p):
            return f"absent: {self.entries[name]['path']}"
        if name not in self.hash_problems:
            want = self.entries[name]["sha256"].strip().lower()
            actual = _sha256(p)
            self.hash_problems[name] = "" if actual.startswith(want) else (
                f"hash mismatch for {self.entries[name]['path']}: manifest {want[:16]}, "
                f"file {actual[:16]} (a new run of record? update MANIFEST.tsv, then retype)")
        return self.hash_problems[name] or None

    def rows(self, name: str) -> list:
        if name not in self._rows:
            with open(self.path(name)) as handle:
                self._rows[name] = list(csv.DictReader(handle))
        return self._rows[name]

    def repo_text(self, rel: str) -> str:
        with open(os.path.join(REPO, rel)) as handle:
            return handle.read()

    def repo_rows(self, rel: str) -> list:
        """A CSV inside this repository (shipped examples, results): no manifest, no hash."""
        key = "repo:" + rel
        if key not in self._rows:
            with open(os.path.join(REPO, rel)) as handle:
                self._rows[key] = list(csv.DictReader(handle))
        return self._rows[key]

    def repo_json(self, rel: str) -> dict:
        """A JSON file inside this repository (an example run's summary)."""
        key = "repo-json:" + rel
        if key not in self._rows:
            with open(os.path.join(REPO, rel)) as handle:
                self._rows[key] = json.load(handle)
        return self._rows[key]


class Package:
    """The installed ordecomp, or the reason it is unavailable."""

    def __init__(self):
        self.error: Optional[str] = None
        try:
            self.mod = importlib.import_module("ordecomp")
            self.cfg = self.mod.estimator_config()
            self.cli = importlib.import_module("ordecomp.cli")
            self.projection = importlib.import_module("ordecomp.projection")
            self.calibration = importlib.import_module("ordecomp.calibration")
            self.estimate = importlib.import_module("ordecomp.estimate")
            self.mmp = importlib.import_module("ordecomp.chem.mmp")
            self.pipeline = importlib.import_module("ordecomp.pipeline")
            self.features = importlib.import_module("ordecomp.chem.molecules")
            self.interactions = importlib.import_module("ordecomp.interactions")
            self.perf = importlib.import_module("ordecomp.perf_importance")
        except Exception as exc:  # noqa: BLE001 - any import problem is a SKIP, not a crash
            self.error = f"ordecomp does not import here ({type(exc).__name__}: {exc})"

    def cli_default(self, flag: str):
        parser = self.cli.build_parser()
        for action in parser._actions:
            if flag in action.option_strings:
                return action.default
        raise KeyError(flag)

    def default_of(self, func, name: str):
        return inspect.signature(func).parameters[name].default


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strip_comments(fh):
    for line in fh:
        if not line.lstrip().startswith("#"):
            yield line


def _f(x) -> float:
    return float(x)


# --------------------------------------------------------------------------- #
#  the checks: label -> (source, derive)
# --------------------------------------------------------------------------- #

CHECKS: List[Tuple[str, str, Callable]] = []


def add(label: str, source: str, derive: Callable) -> None:
    CHECKS.append((label, source, derive))


# ---- package constants and defaults ----------------------------------------
add("bracket confidence level (percent)", "package", lambda p, r: 100.0 * p.mod.BRACKET_CONFIDENCE)
add("bracket confidence level", "package", lambda p, r: p.mod.BRACKET_CONFIDENCE)
# the union bound over the two additive arms (N_up), and over those and the lower end
add("nominal level of N_up by the union bound (percent)", "package",
    lambda p, r: 100.0 * (1.0 - 2.0 * (1.0 - p.mod.BRACKET_CONFIDENCE)))
add("nominal level of the two ends together by the union bound (percent)", "package",
    lambda p, r: 100.0 * (1.0 - 3.0 * (1.0 - p.mod.BRACKET_CONFIDENCE)))
add("leak limit", "package", lambda p, r: p.mod.LEAK_WARNING_THRESHOLD)
add("leak target exponent", "package", lambda p, r: -math.log10(p.projection.LEAK_STOP_THRESHOLD))
add("CV folds (n_splits default)", "package",
    lambda p, r: p.default_of(p.mod.nonadditivity_bracket, "n_splits"))
add("CV repeats (n_repeats default)", "package",
    lambda p, r: p.default_of(p.mod.nonadditivity_bracket, "n_repeats"))
add(
    "full model depth",
    "package",
    lambda p, r: p.default_of(p.mod.depth_ladder, "full_depth"),
)
add("learning rate, deeper rungs", "package", lambda p, r: p.cfg["learning_rate"])
add("learning rate, depth-1 arm", "package", lambda p, r: p.cfg["learning_rate_by_depth"][1])
add("early-stopping patience", "package", lambda p, r: p.cfg["n_iter_no_change"])
add("validation split (percent)", "package", lambda p, r: 100.0 * p.cfg["validation_fraction"])
add("L2 regularization", "package", lambda p, r: p.cfg["l2_regularization"])
add("iteration cap", "package", lambda p, r: p.cfg["max_iter"])
add("collinearity threshold", "package",
    lambda p, r: p.default_of(p.pipeline.analyze, "collinearity_threshold"))
add("null replicates default", "package", lambda p, r: p.cli_default("--n-null"))
add("matched-pair z", "package", lambda p, r: p.default_of(p.mmp.mmp_nonadditivity, "z_threshold"))
add("advice threshold (minutes)", "package", lambda p, r: p.estimate.TIMING_ADVICE_THRESHOLD_SECONDS / 60.0)
add("longest fit in fold times", "package", lambda p, r: p.estimate.LONGEST_TASK_IN_FOLD_TIMES)
add("curated descriptor count", "package", lambda p, r: len(p.features.COMMON_DESCRIPTOR_NAMES))
add("ladder-depth default (CLI)", "package", lambda p, r: p.cli_default("--ladder-depth"))
add("residual floor default", "package", lambda p, r: p.cfg["residual_floor"])


# fit counts of a default run, from the defaults they follow from
def _folds(p):
    return p.default_of(p.pipeline.analyze, "n_splits") * p.default_of(
        p.pipeline.analyze, "n_repeats"
    )


def _floor_runs(p):
    return len(p.default_of(p.calibration.detection_floor, "N_true_grid")) * p.cli_default(
        "--floor-draws"
    )


def _arms(p):
    # the rungs up to max_ladder_depth, and the full model
    return p.cli_default("--ladder-depth") + 1


add("default run: folds", "package", lambda p, r: _folds(p))


# the corrected margin of docs/background.md, from the default cross-validation and level
def _test_train_ratio(p):
    return 1.0 / (p.default_of(p.pipeline.analyze, "n_splits") - 1)


def _t_quantile(p):
    from scipy.stats import t as student_t
    return float(student_t.ppf(p.mod.BRACKET_CONFIDENCE, _folds(p) - 1))


add("corrected margin: naive variance factor, 1/J", "package", lambda p, r: 1.0 / _folds(p))
add("corrected margin: corrected variance factor", "package",
    lambda p, r: 1.0 / _folds(p) + _test_train_ratio(p))
add("corrected margin: growth of the standard error", "package",
    lambda p, r: math.sqrt((1.0 / _folds(p) + _test_train_ratio(p)) * _folds(p)))
add("corrected margin: degrees of freedom", "package", lambda p, r: _folds(p) - 1)
add("corrected margin: Student t quantile", "package", lambda p, r: _t_quantile(p))
add("default run: boosting fits", "package", lambda p, r: _folds(p) * _arms(p))
add("detection floor: runs", "package", lambda p, r: _floor_runs(p))
add("detection floor: boosting fits", "package", lambda p, r: _floor_runs(p) * _folds(p) * _arms(p))
add(
    "H-statistic: triples scanned at most",
    "package",
    lambda p, r: min(
        math.comb(p.default_of(p.interactions.h_statistic_ranking, "top_features_for_triples"), 3),
        p.default_of(p.interactions.h_statistic_ranking, "max_triples"),
    ),
)
add("perf: pair shortlist", "package",
    lambda p, r: p.default_of(p.perf.performance_interaction_importance, "n_pairs_shortlist"))
add("perf: pairs scanned exhaustively up to", "package",
    lambda p, r: p.default_of(p.perf.performance_interaction_importance, "max_pairs_exhaustive"))
add("perf: triples scanned at most", "package",
    lambda p, r: p.default_of(p.perf.performance_interaction_importance, "max_triples"))
add("advice: rows above which a default one-worker run gets the note", "package",
    lambda p, r: p.estimate.advisory_n(*p.estimate.run_fold_equivalents(
        n_splits=p.default_of(p.pipeline.analyze, "n_splits"),
        n_repeats=p.default_of(p.pipeline.analyze, "n_repeats"))))


# ---- run of record: planted-truth coverage of the fold-mean upper bound --------
# The survey's planted benchmark at 0.13.0, smooth main effects, n = 3000, at the exact
# ceiling. The survey's benchmark scripts keep their own column names: its N_up is the fold-mean bound (the
# package's N_up_mean) and its N_up_conf the bound with the margin (the package's N_up).
PLANTED = "survey_planted_013_n3000"


def _coverage(p, r):
    return sum(_f(row["N_up"]) < _f(row["truth"]) for row in r.rows(PLANTED))


add("coverage: draws where the fold-mean N_up fell below truth", "record:" + PLANTED, _coverage)
add("coverage: draws", "record:" + PLANTED, lambda p, r: len(r.rows(PLANTED)))
add("coverage: n", "record:" + PLANTED, lambda p, r: _f(r.rows(PLANTED)[0]["n"]))


# ---- files shipped in this repository ----------------------------------------
CROP_CSV = "examples/data/crop_yield.csv"
FEAT_CSV = "examples/data/example_features.csv"
SCAFFOLD_CSV = "examples/data/example_scaffolds.csv"
MAKE_EXAMPLE = "examples/data/make_example.py"


def _scaffold_cores(repo) -> int:
    """How many cores make_example.py puts in example_scaffolds.csv."""
    source = repo.repo_text(MAKE_EXAMPLE)
    block = re.search(r"^SCAFFOLD_CORES = \{(.*?)^\}", source, re.S | re.M)
    if block is None:
        raise AssertionError(f"{MAKE_EXAMPLE} has no SCAFFOLD_CORES dict")
    return len(re.findall(r'^\s*"', block.group(1), re.M))

add("examples: molecules in example_features.csv", "repo:" + FEAT_CSV,
    lambda p, r: len(r.repo_rows(FEAT_CSV)))
add("examples: feature columns in crop_yield.csv", "repo:" + CROP_CSV,
    lambda p, r: len(set(r.repo_rows(CROP_CSV)[0]) - {"yield_t_ha"}))
add("examples: descriptor columns in example_features.csv", "repo:" + FEAT_CSV,
    lambda p, r: len(set(r.repo_rows(FEAT_CSV)[0]) - {"smiles", "pIC50"}))
# The generator writes the same number of molecules on each core, so the shipped file's row
# count over the number of cores is what the page quotes. Both come from make_example.py.
add("examples: molecules per core in example_scaffolds.csv", "repo:" + SCAFFOLD_CSV,
    lambda p, r: len(r.repo_rows(SCAFFOLD_CSV)) / _scaffold_cores(r))


# What the generators planted. Each response is additive terms, one tanh.tanh product and
# noise (examples/data/make_crop_yield.py and make_example.py). These recompute the
# product's share of the noiseless signal's variance from the shipped feature columns, by
# the generators' recipes: change a recipe there and it must change here. The crop table is
# standardized over its own rows, as its generator does, so that share is exact. The
# molecular generator standardizes over the 1,764 enumerated molecules and then samples
# 600, so the share recomputed over the shipped rows (70.2%) differs a little from the
# generator's own (71.3%), and the README says "about".
def _z(values: List[float], eps: float = 0.0) -> List[float]:
    center, spread = st.fmean(values), st.pstdev(values)
    return [(value - center) / (spread + eps) for value in values]


def _product_share(add_terms: List[float], product: List[float]) -> float:
    signal = [a + b for a, b in zip(add_terms, product)]
    return 100.0 * st.pvariance(product) / st.pvariance(signal)


def _crop_planted_share(p, r) -> float:
    rows = r.repo_rows(CROP_CSV)
    z_rain, z_temp, z_fert, z_soil, zsun = (_z([_f(row[k]) for row in rows]) for k in (
        "rainfall_mm", "avg_temp_c", "fertilizer_kg_ha", "soil_quality", "sunlight_hrs"))
    add_terms = [0.80 * (0.9 * a + 0.7 * b + 0.5 * c - 0.5 * (d * d - 1))
                 for a, b, c, d in zip(z_rain, z_soil, zsun, z_temp)]
    product = [1.00 * math.tanh(1.4 * a) * math.tanh(1.4 * b) for a, b in zip(z_fert, z_rain)]
    return _product_share(add_terms, product)


def _mol_planted_share(p, r) -> float:
    rows = r.repo_rows(FEAT_CSV)
    z_logp, z_mr, z_tpsa, z_acceptors = (_z([_f(row[k]) for row in rows], 1e-9) for k in (
        "MolLogP", "MolMR", "TPSA", "NumHAcceptors"))
    add_terms = [
        0.40 * (0.9 * a - 0.45 * b + 0.30 * c) for a, b, c in zip(z_logp, z_tpsa, z_acceptors)
    ]
    product = [1.60 * math.tanh(1.4 * a) * math.tanh(1.4 * b) for a, b in zip(z_logp, z_mr)]
    return _product_share(add_terms, product)


add("examples: planted product's share of the signal variance, crop_yield.csv (percent)",
    "repo:" + CROP_CSV, _crop_planted_share)
add("examples: planted product's share of the signal variance, example_features.csv (percent)",
    "repo:" + FEAT_CSV, _mol_planted_share)


def _py_floor(p, r):
    match = re.search(r'requires-python\s*=\s*">=\s*(\d+\.\d+)"', r.repo_text("pyproject.toml"))
    return float(match.group(1))


def _ci_versions(r):
    match = re.search(r"python-version:\s*\[([^\]]*)\]", r.repo_text(".github/workflows/ci.yml"))
    versions = re.findall(r'"(\d+\.\d+)"', match.group(1))
    return sorted(versions, key=lambda version: tuple(int(part) for part in version.split(".")))


add("supported Python floor", "repo:pyproject.toml", _py_floor)
add(
    "CI Python versions: lowest",
    "repo:.github/workflows/ci.yml",
    lambda p, r: float(_ci_versions(r)[0]),
)
add(
    "CI Python versions: second",
    "repo:.github/workflows/ci.yml",
    lambda p, r: float(_ci_versions(r)[1]),
)
add(
    "CI Python versions: third",
    "repo:.github/workflows/ci.yml",
    lambda p, r: float(_ci_versions(r)[2]),
)
add(
    "CI Python versions: highest",
    "repo:.github/workflows/ci.yml",
    lambda p, r: float(_ci_versions(r)[-1]),
)


# ---- shipped in this repository: the fold-time benchmark ------------------------
FOLDS = "benchmark/fold_times_0.13.0.csv"


def _fold_rows(r) -> List[dict]:
    """One dict per dataset of the fold-time benchmark, in order of row count: mean
    seconds per fit over the timed folds, and the sums the pages quote. ``fold`` is the
    default run's fold (depth-1 arm, full model and projection), ``ladder3`` the same
    with the rungs at depth 2 and 3, ``observed4`` and ``null4`` the four rungs without
    the projection on the observed and on the null response. ``ms1`` and ``ms8`` are
    milliseconds per boosting iteration of the depth-1 arm and of the full model (its
    fit alone, without the projection): mean seconds over mean iterations."""
    by_key: Dict[Tuple[int, str], list] = {}
    for row in r.repo_rows(FOLDS):
        by_key.setdefault((int(row["n"]), row["series"]), []).append(row)
    out = []
    for (n, name), series_rows in sorted(by_key.items()):
        def mean(kind, rung, col="seconds", xs=series_rows):
            return st.mean(
                _f(row[col]) for row in xs if row["kind"] == kind and row["rung"] == rung
            )

        folds = sorted({row["fold"] for row in series_rows if row["kind"] == "observed"})
        per_fold = [
            sum(
                _f(row["seconds"])
                for row in series_rows
                if row["kind"] == "observed"
                and row["fold"] == f
                and row["rung"] in ("1", "8+projection")
            )
            for f in folds
        ]
        depth1_seconds, full, fullp = (
            mean("observed", "1"),
            mean("observed", "8"),
            mean("observed", "8+projection"),
        )
        r2, r3 = mean("observed", "2"), mean("observed", "3")
        out.append(
            dict(
                n=n,
                p=int(series_rows[0]["p"]),
                series=name,
                d1=depth1_seconds,
                fullp=fullp,
                fold=depth1_seconds + fullp,
                share=depth1_seconds / (depth1_seconds + fullp),
                fold_spread=max(per_fold) / min(per_fold),
                ladder3=depth1_seconds + r2 + r3 + fullp,
                observed4=depth1_seconds + r2 + r3 + full,
                null4=sum(mean("null_response", k) for k in ("1", "2", "3", "8")),
                it1=mean("observed", "1", "n_iter"),
                it8=mean("observed", "8", "n_iter"),
                ms1=1000.0 * depth1_seconds / mean("observed", "1", "n_iter"),
                ms8=1000.0 * full / mean("observed", "8", "n_iter"),
            )
        )
    return out


def _law_ratios(p, r) -> List[float]:
    """Each dataset's measured default fold over the stored reference law at its n."""
    return [row["fold"] / p.estimate.projected_seconds(row["n"], 1.0, 0.0) for row in _fold_rows(r)]


def _fold_exponent(p, r) -> float:
    """Slope of log(fold seconds) on log(rows): the exponent of a power law fitted to the folds."""
    log_n = [math.log(row["n"]) for row in _fold_rows(r)]
    log_seconds = [math.log(row["fold"]) for row in _fold_rows(r)]
    mean_log_n, mean_log_seconds = st.mean(log_n), st.mean(log_seconds)
    return sum((a - mean_log_n) * (b - mean_log_seconds) for a, b in zip(log_n, log_seconds)) / sum(
        (a - mean_log_n) ** 2 for a in log_n
    )


SMALL_DATASET_ROWS = 1000    # the row count the timing page splits the datasets at


def _share(r, small: bool, pick) -> float:
    return 100.0 * pick(row["share"] for row in _fold_rows(r) if (row["n"] < SMALL_DATASET_ROWS) == small)


add("fold times: datasets", "repo:" + FOLDS, lambda p, r: len(_fold_rows(r)))
add("fold times: fewest rows", "repo:" + FOLDS, lambda p, r: min(x["n"] for x in _fold_rows(r)))
add("fold times: most rows", "repo:" + FOLDS, lambda p, r: max(x["n"] for x in _fold_rows(r)))
add("fold times: features", "repo:" + FOLDS, lambda p, r: max(x["p"] for x in _fold_rows(r)))
add("fold times: depth-1 share of a fold, smallest under 1,000 rows (percent)", "repo:" + FOLDS,
    lambda p, r: _share(r, True, min))
add("fold times: depth-1 share of a fold, largest under 1,000 rows (percent)", "repo:" + FOLDS,
    lambda p, r: _share(r, True, max))
add("fold times: depth-1 share of a fold, smallest from 1,000 rows (percent)", "repo:" + FOLDS,
    lambda p, r: _share(r, False, min))
add("fold times: depth-1 share of a fold, largest from 1,000 rows (percent)", "repo:" + FOLDS,
    lambda p, r: _share(r, False, max))
add("fold times: fold of the dataset with the most rows (s)", "repo:" + FOLDS,
    lambda p, r: _fold_rows(r)[-1]["fold"])
add(
    "fold times: longest fold (s)",
    "repo:" + FOLDS,
    lambda p, r: max(x["fold"] for x in _fold_rows(r)),
)
add("fold times: rows of the dataset with the longest fold", "repo:" + FOLDS,
    lambda p, r: max(_fold_rows(r), key=lambda x: x["fold"])["n"])
add("fold times: largest ratio between a dataset's two timed folds", "repo:" + FOLDS,
    lambda p, r: max(x["fold_spread"] for x in _fold_rows(r)))
add(
    "fold times: default fold over the stored law, smallest",
    "package",
    lambda p, r: min(_law_ratios(p, r)),
)
add(
    "fold times: default fold over the stored law, largest",
    "package",
    lambda p, r: max(_law_ratios(p, r)),
)
add(
    "fold times: exponent of a power law fitted to the default folds",
    "repo:" + FOLDS,
    _fold_exponent,
)
add("fold times: milliseconds per boosting iteration, depth-1 arm, smallest", "repo:" + FOLDS,
    lambda p, r: min(x["ms1"] for x in _fold_rows(r)))
add("fold times: milliseconds per boosting iteration, depth-1 arm, largest", "repo:" + FOLDS,
    lambda p, r: max(x["ms1"] for x in _fold_rows(r)))
add("fold times: milliseconds per boosting iteration, full model, smallest", "repo:" + FOLDS,
    lambda p, r: min(x["ms8"] for x in _fold_rows(r)))
add("fold times: milliseconds per boosting iteration, full model, largest", "repo:" + FOLDS,
    lambda p, r: max(x["ms8"] for x in _fold_rows(r)))
add("ladder: fold at max-order 3 over the default fold, smallest", "repo:" + FOLDS,
    lambda p, r: min(x["ladder3"] / x["fold"] for x in _fold_rows(r)))
add("ladder: fold at max-order 3 over the default fold, largest", "repo:" + FOLDS,
    lambda p, r: max(x["ladder3"] / x["fold"] for x in _fold_rows(r)))
add("ladder: null fold over observed fold of the same four rungs, smallest", "repo:" + FOLDS,
    lambda p, r: min(x["null4"] / x["observed4"] for x in _fold_rows(r)))
add("ladder: null fold over observed fold of the same four rungs, largest", "repo:" + FOLDS,
    lambda p, r: max(x["null4"] / x["observed4"] for x in _fold_rows(r)))


# ---- shipped in this repository: the two example runs' summaries ------------------
CROP_SUMMARY_PATH = "examples/expected/crop_yield_summary.json"
FEATURES_SUMMARY_PATH = "examples/expected/example_features_summary.json"


def _example_checks(tag: str, rel: str) -> None:
    add(f"example {tag}: R2_full", "repo:" + rel, lambda p, r: r.repo_json(rel)["R2_full"])
    add(f"example {tag}: N_1 (percent)", "repo:" + rel, lambda p, r: r.repo_json(rel)["N_1_pct"])
    # N_lo_pct is the margined lower end and N_lo_mean_pct the fold mean, mirroring
    # N_up_pct / N_up_mean_pct.
    for key, name in (("N_lo_pct", "N_lo_conf"), ("N_up_pct", "N_up"), ("N_lo_mean_pct", "fold-mean N_lo")):
        add(f"example {tag}: {name} (percent)", "repo:" + rel,
            lambda p, r, key=key: r.repo_json(rel)["bracket"][key])
    add(f"example {tag}: run time (seconds)", "repo:" + rel,
        lambda p, r: r.repo_json(rel)["timing"]["total_seconds"])


_example_checks("crop_yield", CROP_SUMMARY_PATH)
_example_checks("example_features", FEATURES_SUMMARY_PATH)


def _estimate_ratios(r) -> List[float]:
    out = []
    for relative_path in (CROP_SUMMARY_PATH, FEATURES_SUMMARY_PATH):
        for t in r.repo_json(relative_path)["timing"]["steps"].values():
            if "estimate_seconds" in t and "seconds" in t:
                out.append(t["estimate_seconds"] / t["seconds"])
    return out


add(
    "example runs: smallest estimate over measured time",
    "repo:" + FEATURES_SUMMARY_PATH,
    lambda p, r: min(_estimate_ratios(r)),
)
add(
    "example runs: largest estimate over measured time",
    "repo:" + FEATURES_SUMMARY_PATH,
    lambda p, r: max(_estimate_ratios(r)),
)
add("example example_features: run time (minutes)", "repo:" + FEATURES_SUMMARY_PATH,
    lambda p, r: r.repo_json(FEATURES_SUMMARY_PATH)["timing"]["total_seconds"] / 60.0)
add("example example_features: seconds spent estimating before the run", "repo:" + FEATURES_SUMMARY_PATH,
    lambda p, r: r.repo_json(FEATURES_SUMMARY_PATH)["timing"]["estimate_overhead_seconds"])
add("example example_features: largest variance-inflation factor", "repo:" + FEATURES_SUMMARY_PATH,
    lambda p, r: r.repo_json(FEATURES_SUMMARY_PATH)["collinearity"]["max_VIF"])


# ---- the k = 2 completeness check (ladder repo, 2026-09-25) -------------------------
# Located 2026-11-08 in record_2/benchmark/k2_completeness_rows.csv (60 rows: 20 reps
# per planted cell at n = 3000). The docs' N_lo(2) is the cell mean of N_lo2_abs on the order3
# cell, the truth it is read against is that cell's mean beyond-pairwise share, and the leak
# capacity floor is the largest in-sample leak_2 over all 60 reps (review/k2_completeness_verdict.md).
ORDER2_RECORD = "k2_completeness_010"


def _k2_order3(r):
    return [row for row in r.rows(ORDER2_RECORD) if row["composition"] == "order3"]


add("order-2 bracket check: N_lo(2) against planted truth at n = 3000", "record:" + ORDER2_RECORD,
    lambda p, r: sum(_f(x["N_lo2_abs"]) for x in _k2_order3(r)) / len(_k2_order3(r)))
add("order-2 bracket check: planted beyond-pairwise truth on the order3 cell", "record:" + ORDER2_RECORD,
    lambda p, r: sum(_f(x["truth_beyond"]) for x in _k2_order3(r)) / len(_k2_order3(r)))
add("order-2 bracket check: n", "record:" + ORDER2_RECORD, lambda p, r: _f(r.rows(ORDER2_RECORD)[0]["n"]))
add("order-2 projection: in-sample leak capacity floor on 3,000 rows", "record:" + ORDER2_RECORD,
    lambda p, r: max(_f(x["leak_2_max"]) for x in r.rows(ORDER2_RECORD)))
add(
    "order-2 projection: rows of the leak check",
    "record:" + ORDER2_RECORD,
    lambda p, r: _f(r.rows(ORDER2_RECORD)[0]["n"]),
)


# --------------------------------------------------------------------------- #
#  generated fragments: tables rendered from files in this repository
# --------------------------------------------------------------------------- #

FRAGMENTS: List[Tuple[str, List[str], Callable]] = []    # (path under docs/, source files, render)


def fragment(rel: str, sources: List[str], render: Callable) -> None:
    FRAGMENTS.append((rel, sources, render))


def _table(header: List[str], rows: List[List[str]], align: str) -> str:
    def line(cells):
        return "| " + " | ".join(cells) + " |"
    rule = "|" + "|".join({"l": ":---", "r": "---:"}[a] for a in align) + "|"
    return "\n".join([line(header), rule] + [line(row) for row in rows]) + "\n"


def _render_fold_times(r) -> str:
    rows = [
        [
            f"{row['n']:,}",
            f"{row['d1']:.1f}",
            f"{row['fullp']:.1f}",
            f"{row['fold']:.1f}",
            f"{100 * row['share']:.0f}%",
            f"{row['it1']:,.0f}",
            f"{row['it8']:,.0f}",
        ]
        for row in _fold_rows(r)
    ]
    return _table(
        [
            "rows",
            "depth-1 arm (s)",
            "full model and projection (s)",
            "fold (s)",
            "depth-1 share",
            "iterations, depth-1 arm",
            "iterations, full model",
        ],
        rows,
        "rrrrrrr",
    )


def _render_ladder_fold_times(r) -> str:
    rows = [
        [
            f"{row['n']:,}",
            f"{row['fold']:.1f}",
            f"{row['ladder3']:.1f}",
            f"{row['ladder3'] / row['fold']:.2f}",
            f"{row['null4']:.1f}",
            f"{row['null4'] / row['observed4']:.2f}",
        ]
        for row in _fold_rows(r)
    ]
    return _table(["rows", "default fold (s)", "fold at `--ladder-depth 3` (s)", "ratio",
                   "null fold, four rungs (s)", "null / observed"], rows, "rrrrrr")


def _render_estimate_accuracy(r) -> str:
    names = {"ladder": "core fits", "ladder_declustered": "de-correlated fits",
             "interactions": "H-statistic ranking"}
    rows = []
    for relative_path in (CROP_SUMMARY_PATH, FEATURES_SUMMARY_PATH):
        summ = r.repo_json(relative_path)
        label = f"`{summ['name']}` ({summ['n_samples']} rows, {summ['n_features']} features)"
        for step, t in summ["timing"]["steps"].items():
            if "estimate_seconds" in t and "seconds" in t:
                rows.append([label, names.get(step, step), f"{t['estimate_seconds']:.1f}",
                             f"{t['seconds']:.1f}", f"{t['estimate_seconds'] / t['seconds']:.2f}"])
    return _table(["dataset", "step", "estimated (s)", "measured (s)", "estimated / measured"],
                  rows, "llrrr")


fragment("_generated/fold_times.md", [FOLDS], _render_fold_times)
fragment("_generated/ladder_fold_times.md", [FOLDS], _render_ladder_fold_times)
fragment("_generated/estimate_accuracy.md", [CROP_SUMMARY_PATH, FEATURES_SUMMARY_PATH], _render_estimate_accuracy)


# --------------------------------------------------------------------------- #
#  anchors: reading the quoted number out of the document
# --------------------------------------------------------------------------- #

def read_tsv(path: str) -> List[dict]:
    with open(path) as handle:
        return list(csv.DictReader(_strip_comments(handle), delimiter="\t"))


def doc_text(rel: str) -> str:
    with open(os.path.join(REPO, rel)) as handle:
        return handle.read()


def snippet_regex(snippet: str) -> re.Pattern:
    parts = [re.escape(s) for s in snippet.split("@@")]
    body = NUMBER_PATTERN.join(parts)
    return re.compile(body.replace(r"\ ", r"\s+"), re.S)


def parse_num(tok: str) -> float:
    return float(tok.replace(",", "").replace("−", "-"))


def default_tol(tok: str) -> float:
    tok = tok.replace(",", "")
    decimals = len(tok.split(".")[1]) if "." in tok else 0
    return 0.5 * 10 ** (-decimals)


def quoted(anchor: dict, texts: Dict[str, str]):
    """(value, token, span, problem) for one anchor row."""
    relative_path = anchor["file"]
    if relative_path not in texts:
        texts[relative_path] = doc_text(relative_path)
    pattern = snippet_regex(anchor["snippet"])
    hits = list(pattern.finditer(texts[relative_path]))
    if not hits:
        return None, None, None, f"snippet not found in {relative_path}"
    if len(hits) > 1:
        return None, None, None, f"snippet matches {len(hits)} times in {relative_path}"
    match = hits[0]
    which = int(anchor.get("which") or 1)
    token = match.group(which)
    return parse_num(token), token, match.span(which), None


# --------------------------------------------------------------------------- #
#  running
# --------------------------------------------------------------------------- #

def run(args) -> int:
    anchors = read_tsv(ANCHORS)
    by_label: Dict[str, List[dict]] = {}
    for a in anchors:
        by_label.setdefault(a["label"], []).append(a)
    package = Package()
    record = Record(args.record_root)
    texts: Dict[str, str] = {}
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "NOT CHECKED": 0}
    unanchored: List[str] = []

    for label, source, derive in CHECKS:
        rows = by_label.pop(label, [])
        if source == "none":
            counts["NOT CHECKED"] += 1
            print(f"NOT CHECKED  {label}")
            continue
        if source == "package":
            if package.error:
                counts["SKIP"] += 1
                print(f"SKIP  {label}: {package.error}")
                continue
        elif source.startswith("repo:"):
            if not os.path.exists(os.path.join(REPO, source[5:])):
                counts["FAIL"] += 1
                print(f"FAIL  {label}: {source[5:]} is missing from the repository")
                continue
        else:
            problem = record.status(source.split(":", 1)[1])
            if problem and problem.startswith("hash mismatch"):
                counts["FAIL"] += 1
                print(f"FAIL  {label}: {problem}")
                continue
            if problem:
                counts["SKIP"] += 1
                print(f"SKIP  {label}: {problem}")
                continue
        try:
            value = derive(package, record)
        except Exception as exc:  # noqa: BLE001
            counts["FAIL"] += 1
            print(f"FAIL  {label}: derivation raised {type(exc).__name__}: {exc}")
            continue
        if not rows:
            unanchored.append(label)
            counts["FAIL"] += 1
            print(f"FAIL  {label}: no anchor row reads it from a document (derived {value:g})")
            continue
        for a in rows:
            q, token, _, problem = quoted(a, texts)
            if problem:
                counts["FAIL"] += 1
                print(f"FAIL  {label} [{a['file']}]: {problem}")
                continue
            scale = float(a.get("scale") or 1)
            tolerance = float(a["tol"]) if a.get("tol") else default_tol(token)
            derived = value * scale
            if abs(q - derived) <= tolerance + 1e-12:
                counts["PASS"] += 1
                if args.verbose:
                    print(f"PASS  {label} [{a['file']}]: quotes {token}, derived {derived:g}")
            else:
                counts["FAIL"] += 1
                print(f"FAIL  {label} [{a['file']}]: quotes {token}, derived {derived:.6g} "
                      f"(tol {tolerance:g}) from {source}")

    for label, rows in by_label.items():
        counts["FAIL"] += 1
        print(f"FAIL  anchor row has no check: {label!r} ({rows[0]['file']})")

    for relative_path, sources, render in FRAGMENTS:
        name = f"fragment docs/{relative_path}"
        missing = [src for src in sources if not os.path.exists(os.path.join(REPO, src))]
        path = os.path.join(HERE, relative_path)
        if missing:
            counts["FAIL"] += 1
            print(f"FAIL  {name}: {', '.join(missing)} missing from the repository")
        elif not os.path.exists(path):
            counts["FAIL"] += 1
            print(f"FAIL  {name}: not written yet (python docs/check_numbers.py --write-fragments)")
        elif open(path).read() != render(record):
            counts["FAIL"] += 1
            print(f"FAIL  {name}: differs from what {', '.join(sources)} renders to "
                  "(python docs/check_numbers.py --write-fragments, then read the page)")
        else:
            counts["PASS"] += 1
            if args.verbose:
                print(f"PASS  {name}: matches {', '.join(sources)}")

    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped, "
          f"{counts['NOT CHECKED']} not checked")
    return 1 if counts["FAIL"] else 0


def write_fragments(args) -> int:
    """Render every generated fragment from its source files and write it under docs/."""
    record = Record(args.record_root)
    for relative_path, sources, render in FRAGMENTS:
        path = os.path.join(HERE, relative_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as handle:
            handle.write(render(record))
        print(f"wrote docs/{relative_path}  (from {', '.join(sources)})")
    return 0


def list_checks() -> int:
    anchors = read_tsv(ANCHORS)
    files = {}
    for a in anchors:
        files.setdefault(a["label"], []).append(a["file"])
    for label, source, _ in CHECKS:
        where = ", ".join(sorted(set(files.get(label, [])))) or "-"
        print(f"{source:40s} {label}  [{where}]")
    return 0


def uncovered(args) -> int:
    """Numbers in a page's prose that no anchor reads and no exemption excuses."""
    relative_path = (
        args.uncovered
        if os.path.exists(os.path.join(REPO, args.uncovered))
        else os.path.join("docs", args.uncovered)
    )
    text = doc_text(relative_path)
    covered: List[Tuple[int, int]] = []
    for a in read_tsv(ANCHORS):
        if a["file"] != relative_path:
            continue
        pattern = snippet_regex(a["snippet"])
        for match in pattern.finditer(text):
            covered.append(match.span())
    masked = mask_code(text)
    exempt_spans: List[Tuple[int, int]] = []
    for e in read_tsv(EXEMPT):
        if e["file"] != relative_path:
            continue
        if e["snippet"].startswith("section:"):
            # headings are found on the masked text, so a "#" comment inside a code block is not one
            exempt_spans.append(section_span(masked, e["snippet"][len("section:"):].strip()))
        else:
            for match in snippet_regex(e["snippet"]).finditer(text):
                exempt_spans.append(match.span())
    # a number token; "0.13.0"-style version strings yield none
    token = re.compile(r"(?<![\w./\-$^{])[-+]?\d(?:[\d,]*\d)?(?:\.\d+)?%?(?![\w/])(?!\.\d)")
    n = 0
    for match in token.finditer(masked):
        tok = match.group(0)
        if re.fullmatch(r"[12]\d{3}", tok) or tok in ("0", "1", "2", "3"):
            continue
        if any(s <= match.start() and match.end() <= e for s, e in covered + exempt_spans):
            continue
        line = text.count("\n", 0, match.start()) + 1
        context = text[max(0, match.start() - 40): match.end() + 40].replace("\n", " ")
        print(f"{relative_path}:{line}: {tok}    ...{context}...")
        n += 1
    print(f"\n{n} uncovered numbers in {relative_path}")
    return 0


def mask_code(text: str) -> str:
    """Blank out fenced code blocks, inline code and HTML tags, keeping offsets. A MyST directive
    (```{note}, ```{list-table}) is a fence pair whose body is prose, so its body stays."""
    out = []
    in_fence = False
    masking = False
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith("```"):
            if not in_fence:
                in_fence = True
                masking = not stripped[3:].lstrip().startswith("{")
            else:
                in_fence = False
                masking = False
            out.append(" " * (len(line) - 1) + "\n" if line.endswith("\n") else " " * len(line))
            continue
        out.append(
            " " * (len(line.rstrip("\n"))) + ("\n" if line.endswith("\n") else "")
            if masking
            else line
        )
    masked = "".join(out)
    masked = re.sub(r"`[^`\n]*`", lambda match: " " * len(match.group(0)), masked)
    masked = re.sub(r"<[^<>\n]+>", lambda match: " " * len(match.group(0)), masked)
    return masked


def section_span(text: str, heading: str) -> Tuple[int, int]:
    """Character span of a Markdown section: its heading line to the next heading of the same or higher level."""
    match = re.search(r"^(#+)\s*" + re.escape(heading) + r"\s*$", text, re.M)
    if not match:
        raise SystemExit(f"exempt section not found: {heading!r}")
    level = len(match.group(1))
    next_heading = re.compile(r"^#{1,%d}\s" % level, re.M).search(text, match.end())
    return match.start(), next_heading.start() if next_heading else len(text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--record-root",
        default=os.environ.get("ORDECOMP_RECORD_ROOT", os.path.dirname(REPO)),
        help="directory that holds the directories of roots.local.tsv (default: the parent of this repo)",
    )
    parser.add_argument(
        "--list", action="store_true", help="list the checks and where each is anchored"
    )
    parser.add_argument("--uncovered", metavar="PAGE", help="numbers in docs/PAGE no check reads")
    parser.add_argument("--write-fragments", action="store_true",
                    help="regenerate the tables under docs/_generated/ from their source files")
    parser.add_argument("-v", "--verbose", action="store_true", help="print PASS lines too")
    args = parser.parse_args()
    if args.list:
        return list_checks()
    if args.write_fragments:
        return write_fragments(args)
    if args.uncovered:
        return uncovered(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
