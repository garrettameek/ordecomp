"""End-to-end checks of the CLI: the default run (the bracket), the cautions it
prints, the detection floor, and the opt-in ladder.

Every test runs on a precomputed feature matrix (``--features``) so RDKit is not
needed, with a shallow full model and few folds so they stay fast. The suite-wide
schedule fixture in conftest.py does the rest.
"""
import pytest
import json

import numpy as np
import pandas as pd

from ordecomp.cli import main


# --ladder-depth is left at its default of 1: the two arms and the projection, no ladder
FAST_CLI_FLAGS = ["--features", "--no-figures", "--no-interactions", "--no-ceiling",
        "--full-depth", "3", "--n-splits", "3", "--n-repeats", "1"]


def _additive_csv(path, n=400, seed=0):
    """Write a CSV of four normal features and a response y that is additive in them."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = 1.5 * X.a + X.b - 0.8 * X.c + rng.normal(scale=0.3, size=n)
    X["y"] = y
    X.to_csv(path, index=False)


def test_small_N_1_without_the_bracket_prints_caution(tmp_path, capsys):
    csv_path = tmp_path / "add.csv"
    _additive_csv(csv_path)
    exit_code = main(
        [str(csv_path), "--y-col", "y", "--out", str(tmp_path / "o"), *FAST_CLI_FLAGS,
         "--no-bracket"]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "caution:" in out and "detection floor" in out
    summ = json.load(open(tmp_path / "o" / "add_summary.json"))
    assert "bracket" not in summ
    assert summ["detection_floor"]["status"] == "not run"
    assert summ["detection_floor"]["N_1_observed_pct"] < 15


def test_default_run_reports_the_bracket_and_an_undetected_lower_bound(tmp_path, capsys):
    """On additive data the default command prints the bracket and a caution that the lower
    bound is not significant. It runs no ladder and no null."""
    csv_path = tmp_path / "add.csv"
    _additive_csv(csv_path)
    exit_code = main([str(csv_path), "--y-col", "y", "--out", str(tmp_path / "o"), *FAST_CLI_FLAGS])
    assert exit_code == 0
    out = capsys.readouterr().out
    summ = json.load(open(tmp_path / "o" / "add_summary.json"))
    bracket = summ["bracket"]
    assert (
        bracket["N_lo_pct"] <= bracket["N_up_pct"]
        and bracket["N_up_mean_pct"] <= bracket["N_up_pct"]
    )
    assert bracket["confidence_level"] == 0.95 and bracket["noise_ceiling"] == 1.0
    assert summ["resolved"] is True and "N_1_pct" in summ
    # additive truth: the lower bound is not significant, and the caution says what that means
    assert bracket["significant"] is False
    assert "caution:" in out and "not significant" in out and "not evidence" in out
    # the headline is the reported bracket, [N_lo, N_up], with the
    # fold-mean lower bound beside it
    assert (
        f"nonadditive fraction in [{bracket['N_lo_pct']:.1f}%, {bracket['N_up_pct']:.1f}%]" in out
    )
    assert "N_lo_conf_pct" not in bracket and "N_lo_mean_pct" in bracket
    assert "fold-mean N_lo_mean=" in out
    # no ladder and no null unless asked for
    assert set(summ["D"]) == {"D1", "D_higher"} and "null_p_values" not in summ


def test_the_ladder_and_its_null_are_opt_in(tmp_path):
    csv_path = tmp_path / "add.csv"
    _additive_csv(csv_path)
    exit_code = main([str(csv_path), "--y-col", "y", "--out", str(tmp_path / "o"), *FAST_CLI_FLAGS,
               "--ladder-depth", "2", "--null", "--n-null", "2"])
    assert exit_code == 0
    summ = json.load(open(tmp_path / "o" / "add_summary.json"))
    assert set(summ["D"]) == {"D1", "D2", "D_higher"}
    # p-values for the rung differences that were fitted, and only those
    assert set(summ["null_p_values"]) == {"D2", "D_higher"}
    # the bracket does not depend on the extra rung
    assert "bracket" in summ and summ["bracket"]["N_lo_pct"] <= summ["bracket"]["N_up_pct"]


def test_the_null_at_the_default_depth_tests_only_the_fitted_difference(tmp_path):
    csv_path = tmp_path / "add.csv"
    _additive_csv(csv_path)
    exit_code = main([str(csv_path), "--y-col", "y", "--out", str(tmp_path / "o"), *FAST_CLI_FLAGS,
               "--null", "--n-null", "2"])
    assert exit_code == 0
    summ = json.load(open(tmp_path / "o" / "add_summary.json"))
    assert set(summ["null_p_values"]) == {"D_higher"}


def test_noise_ceiling_flag_is_the_brackets_ceiling(tmp_path):
    csv_path = tmp_path / "add.csv"
    _additive_csv(csv_path)
    exit_code = main(
        [str(csv_path), "--y-col", "y", "--out", str(tmp_path / "o"), *FAST_CLI_FLAGS,
         "--noise-ceiling", "0.99"]
    )
    assert exit_code == 0
    summ = json.load(open(tmp_path / "o" / "add_summary.json"))
    assert summ["bracket"]["noise_ceiling"] == 0.99


@pytest.mark.slow
def test_detection_floor_flag_reports_a_floor(tmp_path, capsys):
    csv_path = tmp_path / "add.csv"
    _additive_csv(csv_path)
    exit_code = main([str(csv_path), "--y-col", "y", "--out", str(tmp_path / "o"), *FAST_CLI_FLAGS,
               "--detection-floor", "--floor-draws", "2"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "detection floor:" in out and "caution:" not in out
    summ = json.load(open(tmp_path / "o" / "add_summary.json"))
    df = summ["detection_floor"]
    assert df["status"] == "run"
    assert df["planted_order"] == 2
    assert "reading" in df and "null_recovered_N_pct" in df
    # the grid starts at the null and the null threshold is what the floor is judged against
    assert df["grid"][0]["N_true"] == 0.0
    assert (tmp_path / "o" / "add_detection_floor.csv").exists()
    # the floor is a bound on the true N, never a verdict on the observed one
    assert "observed_below_floor" not in df
    assert "cannot be excluded" in out


def test_the_summary_file_is_strict_json(tmp_path):
    """The H-statistic records carry NaN where a column was not computed (the spreads
    of a single anchor draw). The file must still parse under a strict reader, which
    rejects a bare NaN: those values are written as null."""
    csv_path = tmp_path / "add.csv"
    _additive_csv(csv_path, n=200)
    args = [flag for flag in FAST_CLI_FLAGS if flag != "--no-interactions"]
    assert main([str(csv_path), "--y-col", "y", "--out", str(tmp_path / "o"), *args]) == 0

    def refuse(token):
        """Fail on NaN or Infinity, as a strict JSON reader does."""
        raise ValueError(token)

    summ = json.loads((tmp_path / "o" / "add_summary.json").read_text(), parse_constant=refuse)
    top_row = summ["top_pairwise_Hstat"][0]
    assert top_row["Omega_sd"] is None                      # one anchor draw has no spread
    # Omega is the pair's pure-interaction variance over Var(y), so it is filled in
    y = pd.read_csv(csv_path)["y"].to_numpy()
    assert top_row["Omega"] == pytest.approx(top_row["V"] / np.var(y), rel=1e-12)


def test_nn_sigma_gives_a_ceiling_beside_the_bracket(tmp_path):
    csv_path = tmp_path / "add.csv"
    _additive_csv(csv_path)
    fast = [flag for flag in FAST_CLI_FLAGS if flag != "--no-ceiling"]
    exit_code = main(
        [str(csv_path), "--y-col", "y", "--out", str(tmp_path / "o"), *fast, "--nn-sigma"]
    )
    assert exit_code == 0
    summ = json.load(open(tmp_path / "o" / "add_summary.json"))
    ceiling = summ["noise_ceiling"]
    assert ceiling["sigma_source"] == "nearest-neighbor"
    assert ceiling["applied_to_bracket"] is False
    assert summ["bracket"]["noise_ceiling"] == 1.0      # the bracket's ceiling is untouched
    assert 0.2 < ceiling["sigma"] < 0.6                       # planted sigma 0.3, overshoot allowed
    assert ceiling["nn"]["k"] == 1
