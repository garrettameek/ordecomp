"""Regenerate the cheminformatics planted-interaction example.

Writes three files under examples/data/:

* example_series.csv    -- smiles + pIC50 (the SMILES/potency form)
* example_features.csv  -- smiles + the curated RDKit descriptors + pIC50
                           (frozen features: runs via `--features` with no RDKit
                           and is reproducible across RDKit versions)
* example_scaffolds.csv -- smiles + the same descriptors + pIC50, on six ring
                           systems, for trying scaffold-grouped folds

A combinatorial diaryl-amide R-group series whose activity carries additive
main effects plus ONE planted pairwise interaction, MolLogP x MolMR (a tanh.tanh
product of the two standardized descriptors). The product is most of the signal
as constructed, but the other descriptors mix the same lipophilicity and size
information, so in the 14-descriptor basis most of it is additive. README.md
says what a run reports and why.

The scaffold file puts the same kind of response on six cores. The acyl ring is a benzene
or one of five azines, so each core is its own Bemis-Murcko scaffold, and each shifts the
response by a small constant of its own. The series files have one core, so a scaffold
split cannot run on them.

    python examples/data/make_example.py      # run from the repo root

Requires rdkit + numpy + pandas + the ordecomp package. Deterministic (seed 7 for the
series files, seed 11 for the scaffold file).
"""
import csv
import itertools
import os

import numpy as np

RNG = np.random.default_rng(7)
SUBS = ["[H]", "C", "Cl", "F", "OC", "O", "C(F)(F)F", "C#N", "N", "C(C)C",
        "S(C)(=O)=O", "C(=O)N", "CO", "CC"]
SUBS_R3 = ["[H]", "C", "Cl", "F", "OC", "C(F)(F)F", "C#N", "N", "C(=O)O"]


def build(r1, r2, r3):
    from rdkit import Chem
    r2 = "" if r2 == "[H]" else "(" + r2 + ")"
    mol = Chem.MolFromSmiles(f"O=C(Nc1cc({r1})ccc1{r2})c1ccc({r3})cc1")
    return Chem.MolToSmiles(mol) if mol else None


# The acyl ring of the scaffold example, with the slot for its substituent R3. All six are
# six-membered rings of the same size, so the descriptors cover the same range on each core
# and a fold that holds a core out is interpolating, not extrapolating.
SCAFFOLD_CORES = {
    "phenyl": "c1ccc({r3})cc1",
    "pyridin-3-yl": "c1ccc({r3})nc1",
    "pyridin-2-yl": "c1cc({r3})ccn1",
    "pyrimidin-5-yl": "c1cnc({r3})nc1",
    "pyrazin-2-yl": "c1cnc({r3})cn1",
    "pyridazin-3-yl": "c1ccc({r3})nn1",
}
MOLECULES_PER_CORE = 80
CORE_SHIFT_SD = 0.1          # standard deviation of the constant each core adds to pIC50


def build_on_core(core, r1, r2, r3):
    from rdkit import Chem
    r2 = "" if r2 == "[H]" else "(" + r2 + ")"
    acyl_ring = SCAFFOLD_CORES[core].format(r3=r3)
    mol = Chem.MolFromSmiles(f"O=C(Nc1cc({r1})ccc1{r2}){acyl_ring}")
    return Chem.MolToSmiles(mol) if mol else None


def write_scaffold_example(outdir):
    """Write example_scaffolds.csv: the planted response on six cores, frozen features.

    The steps:
        1) Build every R-group combination on each core and draw the same number of
           molecules from each.
        2) Compute the response as the series files do: additive main effects, the
           planted MolLogP x MolMR product and noise, plus a constant for each core.
        3) Featurize with the same descriptors as example_features.csv.

    It uses its own random generator, so the two series files do not change.
    """
    from rdkit import Chem
    from rdkit.Chem import Crippen, Lipinski, rdMolDescriptors
    from ordecomp.chem.molecules import featurize

    rng = np.random.default_rng(11)
    smiles, core_of_molecule = [], []
    for core in SCAFFOLD_CORES:
        on_core = sorted({smiles_string for r1, r2, r3 in itertools.product(SUBS, SUBS, SUBS_R3)
                          if (smiles_string := build_on_core(core, r1, r2, r3))})
        chosen = np.sort(rng.choice(len(on_core), size=MOLECULES_PER_CORE, replace=False))
        smiles += [on_core[i] for i in chosen]
        core_of_molecule += [core] * MOLECULES_PER_CORE
    mol_objects = [Chem.MolFromSmiles(smiles_string) for smiles_string in smiles]

    def descriptor(fn):
        return np.array([fn(mol) for mol in mol_objects], float)

    def standardize(values):
        return (values - values.mean()) / (values.std() + 1e-9)

    z_logp = standardize(descriptor(Crippen.MolLogP))
    z_mr = standardize(descriptor(Crippen.MolMR))
    z_tpsa = standardize(descriptor(rdMolDescriptors.CalcTPSA))
    z_acceptors = standardize(descriptor(Lipinski.NumHAcceptors))
    additive = 0.40 * (0.9 * z_logp - 0.45 * z_tpsa + 0.30 * z_acceptors)
    planted = 1.60 * np.tanh(1.4 * z_logp) * np.tanh(1.4 * z_mr)
    core_shift = dict(zip(SCAFFOLD_CORES, rng.normal(0.0, CORE_SHIFT_SD, len(SCAFFOLD_CORES))))
    shift = np.array([core_shift[core] for core in core_of_molecule])
    noise = rng.normal(0.0, 0.42, len(smiles))
    pIC50 = np.round(np.clip(6.0 + additive + planted + shift + noise, 3.7, 9.6), 2)

    feats = featurize(smiles, pIC50, descriptor_set="common")
    out = feats.X.round(5).copy()
    out.insert(0, "smiles", feats.smiles)
    out["pIC50"] = np.round(feats.y, 2)
    out.to_csv(os.path.join(outdir, "example_scaffolds.csv"), index=False)
    print(f"wrote example_scaffolds.csv ({len(out)} rows, {len(SCAFFOLD_CORES)} scaffolds)")


def main():
    from rdkit.Chem import Crippen, Lipinski, rdMolDescriptors
    from rdkit import Chem
    from ordecomp.chem.molecules import featurize

    mols = sorted({smiles_string for r1, r2, r3 in itertools.product(SUBS, SUBS, SUBS_R3)
                   if (smiles_string := build(r1, r2, r3))})
    mol_objects = [Chem.MolFromSmiles(smiles_string) for smiles_string in mols]

    def c(fn):
        return np.array([fn(mol) for mol in mol_objects], float)

    def z(v):
        return (v - v.mean()) / (v.std() + 1e-9)

    z_logp = z(c(Crippen.MolLogP)); z_mr = z(c(Crippen.MolMR))
    z_tpsa = z(c(rdMolDescriptors.CalcTPSA)); z_acceptors = z(c(Lipinski.NumHAcceptors))
    additive = 0.40 * (0.9 * z_logp - 0.45 * z_tpsa + 0.30 * z_acceptors)
    inter = 1.60 * np.tanh(1.4 * z_logp) * np.tanh(1.4 * z_mr)   # planted pairwise
    y = np.clip(6.0 + additive + inter + RNG.normal(0, 0.42, len(mols)), 3.7, 9.6)

    n = min(600, len(mols))
    chosen = np.sort(RNG.choice(len(mols), size=n, replace=False))
    smiles = [mols[i] for i in chosen]
    pIC50 = np.round(y[chosen], 2)

    outdir = "examples/data"
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "example_series.csv"), "w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["smiles", "pIC50"])
        for smiles_string, value in zip(smiles, pIC50):
            writer.writerow([smiles_string, value])

    # frozen feature form: exactly what the SMILES path would featurize
    feats = featurize(smiles, pIC50, descriptor_set="common")
    out = feats.X.round(5).copy()
    out.insert(0, "smiles", feats.smiles)
    out["pIC50"] = np.round(feats.y, 2)
    out.to_csv(os.path.join(outdir, "example_features.csv"), index=False)
    print(f"wrote example_series.csv ({n} rows) and "
          f"example_features.csv ({feats.X.shape[1]} features)")
    write_scaffold_example(outdir)


if __name__ == "__main__":
    if os.path.basename(os.getcwd()) == "data":
        os.chdir("../..")
    main()
