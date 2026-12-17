"""Minimal end-to-end example.

Runs the nonadditivity analysis on any CSV with a SMILES column and an activity
column, prints the summary (the bracket [N_lo, N_up], the fold-mean N_lo_mean, N_1
and the diagnostics), and writes figures.

    # shipped example (no arguments needed):
    python examples/quickstart.py

    # your own data:
    python examples/quickstart.py path/to/data.csv --smiles-col smiles --y-col pIC50
"""
import argparse
import json

import pandas as pd

from ordecomp import analyze
from ordecomp import plots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", default="examples/data/example_series.csv")
    parser.add_argument("--smiles-col", default="smiles")
    parser.add_argument("--y-col", default="pIC50")
    parser.add_argument("--out", default="quickstart_out")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    result = analyze(
        df[args.smiles_col].tolist(),
        df[args.y_col].values,
        name="quickstart",
    )
    print(json.dumps(result.summary(), indent=2, default=str))
    plots.save_all(result, args.out, "quickstart")
    print(f"figures in {args.out}/")


if __name__ == "__main__":
    main()
