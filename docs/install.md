# Installation

`ordecomp` is a Python package. The "full" install has a chemistry
dependency: RDKit is needed for turning SMILES into features, and installs
most reliably from conda-forge. The precomputed-feature path
(`ordecomp <csv> --features`) runs without it.

## pip

```bash
pip install ordecomp            # core; precomputed-feature path only
pip install "ordecomp[chem]"    # + RDKit, for the SMILES featurization path
pip install "ordecomp[ebm]"     # + EBM / GA2M cross-check (interpret-core)
pip install "ordecomp[full]"    # + RDKit, EBM, xgboost
```

## conda

```bash
conda env create -f environment.yml
conda activate ordecomp
```

## From source

```bash
git clone https://github.com/garrettameek/ordecomp
cd ordecomp
pip install -e ".[dev]"
pytest -q          # run the test suite
```

Supported Python: 3.10+ (CI covers 3.10, 3.11, 3.12, 3.13). CI also runs the suite at the
lowest dependency versions `pyproject.toml` allows.
