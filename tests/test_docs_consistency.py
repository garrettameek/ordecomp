"""Checks that the README and the docs name only things that exist.

Three checks:
    - every ``ordecomp ...`` command line in a bash block parses with the real command line
    - every ``--flag`` written in backticks in the prose is a flag of the command line
    - no superseded name is left in the docs, examples, benchmarks, source or tests

The rename tables in ``docs/stability.md`` list the superseded names on purpose, so that
page is left out of the last two checks. The docs are not in the sdist, so the checks skip
when the repository's ``docs/`` folder is absent.
"""
import re
import shlex
from pathlib import Path

import pytest

from ordecomp.cli import build_parser

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGES = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]
RENAME_TABLE_PAGE = REPO_ROOT / "docs" / "stability.md"

# Names the renames after 0.15.0 removed. Generic words (cfg, k, te, res, ...) cannot be
# searched for, so only names that mean nothing else are listed.
SUPERSEDED = (
    r"\b(interaction_spectrum|interaction_spectra|InteractionSpectrum|spectrum_summary"
    r"|order_null_calibration|basis_spectrum_sweep|NonadditivityResult|plot_spectrum"
    r"|LEAK_LIMIT|LEAK_TARGET|PROJ_KNOTS|PROJ_EXTRA_PASSES|ORDER_COLORS|ORDER_LABELS"
    r"|LONGEST_FIT_IN_FOLDS|FLOOR_GRID_POINTS|ADVISE_ABOVE_SECONDS|DEFAULT_SIZES"
    r"|_rung_fit|_rung_keys|_make_cst_gbm|qshare|qa2|qa2_oof|var_qA|var_qA_oof"
    r"|additive_cst|additive_cst_depths|r2_additive_cst|r2_additive_sel|N_cst|max_order)\b"
    r"|\bordecomp\.(decomposition|mmp|crosswalk)\b"
    r"|--estimate-only"
)
# Files that name superseded names on purpose: the rename tables, and tests that assert
# the names are gone.
NAMES_ON_PURPOSE = {
    RENAME_TABLE_PAGE,
    REPO_ROOT / "tests" / "test_public_api.py",
    Path(__file__).resolve(),
}
SCANNED_SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".cff", ".txt", ".tsv"}
SCANNED_FOLDERS = ["src", "tests", "docs", "examples", "benchmark"]

needs_docs = pytest.mark.skipif(not (REPO_ROOT / "docs").is_dir(),
                                reason="the docs are not in the sdist")


def _bash_command_lines():
    for page in PAGES:
        text = page.read_text()
        for block in re.findall(r"^```bash\s*\n(.*?)^```", text, re.S | re.M):
            for line in block.splitlines():
                command = line.split(" #")[0].strip()
                if command.startswith("ordecomp "):
                    yield page.name, command


@needs_docs
def test_every_documented_command_line_parses():
    parser = build_parser()
    failures = []
    for page_name, command in _bash_command_lines():
        try:
            parser.parse_args(shlex.split(command)[1:])
        except SystemExit:
            failures.append(f"{page_name}: {command}")
    assert not failures, "command lines the parser rejects:\n" + "\n".join(failures)


@needs_docs
def test_every_flag_named_in_the_prose_exists():
    known = {option for action in build_parser()._actions for option in action.option_strings}
    unknown = []
    for page in PAGES:
        if page == RENAME_TABLE_PAGE:
            continue
        for code_span in re.findall(r"`[^`\n]*`", page.read_text()):
            for flag in re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", code_span):
                if flag not in known:
                    unknown.append(f"{page.name}: {flag}")
    assert not unknown, "flags the command line does not have:\n" + "\n".join(sorted(set(unknown)))


@needs_docs
def test_no_superseded_name_is_left():
    files = [REPO_ROOT / "README.md"]
    for folder in SCANNED_FOLDERS:
        files += [path for path in (REPO_ROOT / folder).rglob("*")
                  if path.suffix in SCANNED_SUFFIXES and "_build" not in path.parts
                  and "__pycache__" not in path.parts]
    hits = []
    for path in files:
        if path.resolve() in NAMES_ON_PURPOSE:
            continue
        for line_number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            for match in re.finditer(SUPERSEDED, line):
                hits.append(f"{path.relative_to(REPO_ROOT)}:{line_number}: {match.group(0)}")
    assert not hits, "superseded names still in use:\n" + "\n".join(hits)
