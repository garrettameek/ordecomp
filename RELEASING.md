# Releasing `ordecomp` to PyPI

One-time and per-release steps to publish the package and make the docs live.
Run everything from the repo root in a clean checkout.

## 0. Pre-flight

- [ ] Working tree clean (`git status`) and on the release commit.
- [ ] The version number follows the policy in `docs/stability.md`: a patch for bug
      fixes, docs and what a run prints, a minor bump for any change to a public
      signature, a return field or a documented numeric convention.
- [ ] Version is consistent in **four** places: `pyproject.toml` (`version`),
      `src/ordecomp/__init__.py` (`__version__`), `CITATION.cff` (`version:`),
      and `docs/conf.py` (`release`/`version`).
- [ ] `docs/stability.md` has a section for this release. The running list headed
      "After <previous version> (unreleased)" becomes that section, and it says
      whether any number the fits produce changed.
- [ ] The checks pass on the release commit:

```bash
pytest -q
python docs/check_numbers.py
python -m sphinx -W -b html docs docs/_build/html
```

- [ ] `dist/`, `build/`, and `*.egg-info` are git-ignored (they are local build
      artifacts, never committed).

## 0b. The timing page

The timing page and its tables are generated from `benchmark/fold_times_<version>.csv`,
a measurement taken at the version in its name on the machine its `.json` file records,
and from the timing blocks of the two example summaries under `examples/expected/`. Take a new
measurement when the fitting code or the default schedule changed, or when the page
should describe a different machine. It needs a quiet machine and the eight reference
feature tables (`benchmark/README.md`).

```bash
python benchmark/time_folds.py --fmat DIR --out benchmark/fold_times_<version>.csv
ordecomp examples/data/crop_yield.csv --features --y-col yield_t_ha --out results/
ordecomp examples/data/example_features.csv --features --y-col pIC50 --out results/
cp results/crop_yield_summary.json results/example_features_summary.json examples/expected/
python docs/check_numbers.py --write-fragments
python docs/check_numbers.py
```

- [ ] The last command lists every sentence whose number no longer matches. Retype those
      numbers, and the description of the machine in `README.md`, `docs/timing.md`,
      `benchmark/README.md` and the docstring of `benchmark/time_folds.py`.
- [ ] If the file name changed, update `FOLDS` in `docs/check_numbers.py` and the other
      places that name it (`grep -rn fold_times_ .`).

## 1. Clean any stale build artifacts

```bash
rm -rf dist build src/*.egg-info
```
This is insurance, so the build cannot pick up an artifact from an earlier build.

## 2. Build the distributions

```bash
python -m pip install --upgrade build twine
python -m build            # writes dist/ordecomp-<version>.tar.gz and ...-py3-none-any.whl
```

- [ ] Confirm the produced files are named **`ordecomp-<version>.*`**.

## 3. Validate metadata

```bash
twine check dist/*
```
- [ ] Both files report `PASSED`.

## 4. Confirm the name is still free (right before uploading)

```bash
pip index versions ordecomp        # expect: no matching distribution / not found
```
Or load https://pypi.org/project/ordecomp/ (expect 404). PyPI is first-come and
only the upload reserves the name.

## 5. Rehearse on TestPyPI (recommended)

```bash
twine upload --repository testpypi dist/*
# in a fresh virtualenv:
pip install --index-url https://test.pypi.org/simple/ \
            --extra-index-url https://pypi.org/simple/ ordecomp
ordecomp --help
python -c "import ordecomp; print(ordecomp.__version__); print(ordecomp.noise_ceiling)"
```
- [ ] CLI runs and `noise_ceiling` imports from the top level.

## 6. Publish to PyPI

```bash
twine upload dist/*
```
- [ ] Verify in a clean venv: `pip install ordecomp && ordecomp --help`.

## 7. Tag the release and archive a DOI

```bash
git tag -a v<version> -m "ordecomp <version>"
git push origin v<version>
git rev-parse v<version>:src
```
- [ ] Put the hash the last command prints in the release notes. It is the tree hash of
      `src/`, which identifies the source whatever the commit history around it, so a
      run recorded against this version in another repository can be matched to it.
- [ ] Create a GitHub Release from the tag.
- [ ] Enable the **GitHub–Zenodo** integration first (one-time) so the release
      mints an archival **DOI**. The survey's Reproducibility Statement names the
      package.
- [ ] Each manuscript states the `ordecomp` version of its run of record (the survey SI).
      If the release is a later version than a
      run of record, the manuscript says so, and `docs/stability.md` must state that
      the fits are unchanged between the two.

## 8. Make the docs live (Read the Docs)

The config (`.readthedocs.yaml`, `docs/conf.py`) is already correct and mocks the
heavy dependencies, so the build needs no scientific stack.
- [ ] Log in at readthedocs.org and **Import a Project** → select the GitHub repo
      `garrettameek/ordecomp`. This claims the `ordecomp` slug and builds
      `https://ordecomp.readthedocs.io`.
- [ ] Confirm the first build succeeds and the Docs badge in the README turns
      green.
- [ ] (Optional) Once live, point the manuscripts' software links at
      `https://ordecomp.readthedocs.io`.

## Notes

- Distribution name and import name are both `ordecomp`; PEP 503 normalization
  has no separator variants to worry about (no `-`/`_`/`.` in the name).
- conda-forge is also free if you later want a conda package
  (submit a recipe to `conda-forge/staged-recipes`).

## After a preprint is posted

- [ ] Add a `preferred-citation` block to `CITATION.cff` with the preprint's DOI (the
      survey is the methods paper), and update the
      Citing text in the README and `docs/index.md`.
- [ ] Cut a patch release so the Zenodo record carries the updated citation.
