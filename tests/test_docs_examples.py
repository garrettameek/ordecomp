"""Runs every Python code block in the README and the docs.

Each page's blocks run in order in one namespace, so a block can use what an earlier block
on the page made (``pairs``, ``triples``, ...). The names the pages assume without
defining them (``X``, ``y``, ``df``, ``smiles``, ...) are set from ``examples/data/``
before every block, because separate examples on one page mean different tables by them.
A ``table.csv`` is written for the pages that read one.

The fits run on a short schedule, set below. The check is that every documented call,
argument and attribute exists and runs, not that a number matches.

A page is skipped when an optional package its blocks need is missing: RDKit for SMILES,
interpret for the EBM, statsmodels and xgboost for the export recipes. The docs and the
example data are not in the sdist, so the whole file skips there.

These runs take minutes, so the file is deselected by default. Run it with
``pytest -m docs_examples``.
"""
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.docs_examples

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples" / "data"
PAGES = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]
OPTIONAL_PACKAGES = ("rdkit", "interpret", "statsmodels", "xgboost")

# Shorter than the suite-wide schedule of conftest.py: these runs only need every call to
# complete.
DOCS_SCHEDULE = {
    "ORDECOMP_LEARNING_RATE": "0.1",
    "ORDECOMP_MAX_ITER": "150",
    "ORDECOMP_N_ITER_NO_CHANGE": "10",
    "ORDECOMP_ROLLBACK": "0",
    "ORDECOMP_PERF_LEARNING_RATE": "0.1",
    "ORDECOMP_PERF_MAX_ITER": "150",
    "ORDECOMP_PERF_N_ITER_NO_CHANGE": "10",
    "ORDECOMP_PERF_ROLLBACK": "0",
}


def _python_blocks(page):
    text = page.read_text()
    for match in re.finditer(r"^```python\s*\n(.*?)^```", text, re.S | re.M):
        line_number = text[: match.start()].count("\n") + 1
        yield line_number, match.group(1)


def _pages_with_code():
    if not (REPO_ROOT / "docs").is_dir() or not EXAMPLES.is_dir():
        return []
    return [page for page in PAGES if any(True for _ in _python_blocks(page))]


def _packages_needed(code):
    needed = {name for name in OPTIONAL_PACKAGES
              if re.search(rf"^\s*(import|from)\s+{name}\b", code, re.M)}
    if "smiles" in code:
        needed.add("rdkit")
    return sorted(needed)


def _names_the_pages_assume(work_dir):
    """The variables the docs use without defining them, from the shipped examples."""
    features = pd.read_csv(EXAMPLES / "example_features.csv")
    series = pd.read_csv(EXAMPLES / "example_series.csv")
    X = features.drop(columns=["smiles", "pIC50"])
    y = features["pIC50"].to_numpy()
    half = len(features) // 2
    rows = np.random.default_rng(0).permutation(len(X))
    train_rows, test_rows = rows[: int(0.8 * len(X))], rows[int(0.8 * len(X)):]
    crop = pd.read_csv(EXAMPLES / "crop_yield.csv")
    crop.rename(columns={"yield_t_ha": "y"}).to_csv(work_dir / "table.csv", index=False)
    return dict(
        X=X, y=y, df=features, smiles=features["smiles"].tolist(),
        compound_ids=[f"compound_{i}" for i in range(len(features))],
        df_a=series.iloc[:half].reset_index(drop=True),
        df_b=series.iloc[half:].reset_index(drop=True),
        X_a=X.iloc[:half], y_a=y[:half], X_b=X.iloc[half:], y_b=y[half:],
        X_train=X.iloc[train_rows], y_train=y[train_rows],
        X_test=X.iloc[test_rows], y_test=y[test_rows],
    )


@pytest.mark.parametrize("page", _pages_with_code(), ids=lambda page: page.name)
def test_every_python_block_on_the_page_runs(page, tmp_path, monkeypatch):
    blocks = list(_python_blocks(page))
    for package in _packages_needed("\n".join(code for _, code in blocks)):
        pytest.importorskip(package)
    for name, value in DOCS_SCHEDULE.items():
        monkeypatch.setenv(name, value)
    environment_before = dict(os.environ)
    (tmp_path / "examples").symlink_to(REPO_ROOT / "examples")
    assumed = _names_the_pages_assume(tmp_path)
    namespace = {}
    monkeypatch.chdir(tmp_path)
    try:
        for line_number, code in blocks:
            namespace.update(assumed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    exec(compile(code, f"{page.name}:{line_number}", "exec"), namespace)
                except Exception as error:
                    pytest.fail(f"{page.name}, block at line {line_number}: "
                                f"{type(error).__name__}: {error}")
    finally:
        # a block may set ORDECOMP_* itself; put the environment back for the next test
        os.environ.clear()
        os.environ.update(environment_before)
