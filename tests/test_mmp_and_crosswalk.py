"""Tests for the chemistry modules mmp and crosswalk."""
import numpy as np
import pytest

from ordecomp import mmp_nonadditivity, basis_ladder_sweep
from ordecomp.chem.mmp import _cubes, _cycles


def test_cube_na3_recovers_planted_threeway():
    # combos map an R-tuple to (activity, compound_id)
    combos = {}
    for i, r1 in enumerate("aA"):
        for j, r2 in enumerate("bB"):
            for k, r3 in enumerate("cC"):
                combos[(r1, r2, r3)] = (1.0 * i + 0.5 * j + 0.3 * k + 1.2 * (i * j * k),
                                     f"{r1}{r2}{r3}")
    cubes = _cubes(combos, 100)
    assert len(cubes) == 1
    assert abs(abs(cubes[0][3]) - 1.2) < 1e-9      # |NA3| == planted 3-way coef
    assert len(cubes[0][4]) == 8                    # eight traceable corner ids


def test_cycle_na2_recovers_planted_pairwise():
    combos = {(r1, r2): (1.0 * i + 0.5 * j + 0.7 * (i * j), f"{r1}{r2}")
              for i, r1 in enumerate("aA") for j, r2 in enumerate("bB")}
    cycles = _cycles(combos, 100)
    assert len(cycles) == 1
    assert abs(cycles[0][2] - 0.7) < 1e-9
    assert len(cycles[0][3]) == 4                     # four traceable corner ids


def test_mmp_nonadditivity_enumerates_cycles():
    pytest.importorskip("rdkit", reason="SMILES path needs the [chem] extra")
    smis = ["Cc1cc(Cl)cc(F)c1", "CCc1cc(Cl)cc(F)c1", "Cc1cc(Br)cc(F)c1",
            "CCc1cc(Br)cc(F)c1", "Cc1cc(Cl)cc(I)c1", "CCc1cc(Cl)cc(I)c1",
            "Cc1cc(Br)cc(I)c1", "CCc1cc(Br)cc(I)c1"]
    y = [5.1, 5.6, 5.3, 6.4, 5.0, 5.4, 5.2, 6.9]
    structure_result = mmp_nonadditivity(smis, y, orders=(2,), min_core_heavy=4, noise=0.3)
    assert structure_result.n_compounds == 8
    assert len(structure_result.cycles) >= 1
    assert set(["core", "NA", "abs_NA", "significant"]).issubset(structure_result.cycles.columns)


def test_basis_ladder_sweep_shape():
    pytest.importorskip("rdkit", reason="SMILES path needs the [chem] extra")
    smis = ["Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1", "Clc1ccccc1", "Brc1ccccc1",
            "Fc1ccccc1", "Oc1ccccc1", "Nc1ccccc1", "c1ccccc1C(=O)O", "c1ccccc1CO"]
    y = np.linspace(4.0, 6.0, len(smis))
    bases = [dict(name="common2D", descriptor_set="common"),
             dict(name="morgan", descriptor_set="none", include_fingerprint=True)]
    out = basis_ladder_sweep(smis, y, bases=bases, n_splits=3, n_repeats=1)
    assert list(out["basis"]) == ["common2D", "morgan"]
    assert {"R2", "N_1", "beyond_pairwise"}.issubset(out.columns)
