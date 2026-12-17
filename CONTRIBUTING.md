# Contributing to ordecomp

Thanks for your interest in improving ordecomp.

## Development setup

```bash
git clone https://github.com/garrettameek/ordecomp
cd ordecomp
# conda (recommended for RDKit):
conda env create -f environment.yml && conda activate ordecomp
# or pip:
pip install -e ".[dev]"
```

## Running the tests

```bash
pytest -q
```

The test suite (`tests/`) checks that the bracket bounds planted nonadditivity on
synthetic data, that the public API and its names stay stable
(`tests/test_public_api.py`), and that featurization and collinearity diagnostics
behave. The optional ladder has its own file (`tests/test_ladder.py`). Please keep the
suite green and add tests for new behavior.

A few files guard what the docs and the paper repositories depend on:

- `tests/test_docs_consistency.py`: the command lines and `--flags` the docs show exist,
  and no superseded name is left.
- `tests/test_paper_repo_helpers.py`: the private helpers the paper repositories call keep
  their module and parameters. Change one only together with the scripts that call it.
- `tests/test_docs_examples.py`: every Python block of the README and the docs runs. It
  takes minutes, so it is deselected by default:

```bash
pytest -m docs_examples
```

With the dev extra, `pytest-randomly` runs the tests in a new order each time and prints
the seed. A failure that only one order shows is a real bug (a test or a worker process
depending on state another test left). Rerun it with `pytest --randomly-seed=<seed>`.

## Numbers in the documentation

Every number the docs or a rendered docstring quotes is read back out of the text
and compared with where it came from: a package default or constant, a file shipped
in the repository, or a file of the run of record named in
`docs/record/MANIFEST.tsv`. Run the gate from the repository root:

```bash
python docs/check_numbers.py
python docs/check_numbers.py --uncovered method.md
```

When you type a number into a page, add a check in `docs/check_numbers.py` (three
lines) and a row in `docs/number_anchors.tsv` that reads it from the sentence; a
number that is a definition or an analytic fact goes in `docs/number_exempt.tsv`
with its reason. `--uncovered` is zero for every page and should stay there. A
number with no saved source is registered as `none` and reported NOT CHECKED until
a file exists.

The tables on the timing and ladder pages are not typed. They are rendered from
`benchmark/fold_times_0.13.0.csv` and the example summaries under `examples/expected/` into
`docs/_generated/`, and the gate fails when a committed fragment differs from what
its source renders to. After replacing a source file, regenerate them:

```bash
python docs/check_numbers.py --write-fragments
```

## Pull requests

- Open an issue first for substantial changes.
- Please keep PRs focused; include tests and a short description of the change.
- CI (GitHub Actions) runs the test suite and the docs number gate on Python 3.10,
  3.11, 3.12 and 3.13, and once more with RDKit installed, which is the only job that
  runs the SMILES-path tests. Further jobs run the suite with the EBM extra, on macOS and
  at the lowest dependency versions `pyproject.toml` allows, and install the built wheel
  in a clean environment.

## Reporting issues

Please include a minimal reproducible example (feature matrix or SMILES + target,
and the exact call) and the versions of `ordecomp`, `scikit-learn`, and `rdkit`.
