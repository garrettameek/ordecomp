# Example datasets

Small, self-contained datasets for trying `ordecomp` without downloading a
benchmark. All are **synthetic** with a **known planted interaction**, so you
can check what the bracket and the interaction rankings report.

| file | kind | columns | run it with |
|------|------|---------|-------------|
| `example_series.csv`   | cheminformatics (SMILES) | `smiles`, `pIC50` | `ordecomp example_series.csv --y-col pIC50` |
| `example_features.csv` | cheminformatics (frozen features) | `smiles`, 14 RDKit descriptors, `pIC50` | `ordecomp example_features.csv --features --y-col pIC50` |
| `crop_yield.csv`       | generic tabular (no chemistry) | 5 agronomic features, `yield_t_ha` | `ordecomp crop_yield.csv --features --y-col yield_t_ha` |
| `example_scaffolds.csv` | cheminformatics, six scaffolds (frozen features) | `smiles`, RDKit descriptors, `pIC50` | the scaffold-fold recipe in [Usage](../../docs/usage.md#scaffold-aware-validation) |

Generators (deterministic, fixed seed):

* `make_example.py`   -> `example_series.csv`, `example_features.csv` **and** `example_scaffolds.csv`
* `make_crop_yield.py` -> `crop_yield.csv`

Run either from the repo root, e.g. `python examples/data/make_example.py`.

## Why four files

`example_series.csv` is the natural QSAR form (structures + activity); it needs
RDKit to featurize. `example_features.csv` is the **same data already
featurized**: `ordecomp` runs on it via `--features` with no RDKit installed,
and because the descriptor values are frozen the result is identical across
RDKit versions (no descriptor drift). `crop_yield.csv` shows that the method is
not chemistry-specific: it works on any feature matrix.

`example_scaffolds.csv` puts the same kind of planted response on six acyl rings, a benzene
and five azines, each its own Bemis–Murcko scaffold, with 80 molecules on each and a small
constant shift per core. The series files have a single scaffold, so scaffold-grouped folds
need this file. The six rings are all six-membered, so the descriptors cover the same range
on every core and a held-out core is interpolated rather than extrapolated. It carries one
descriptor more than `example_features.csv`, `NumAromaticHeterocycles`, which is zero for
every molecule of the single-core series and is dropped there as a constant column. Under
scaffold-grouped folds the run still detects nonadditivity, at a lower `R2_full` and a wider
bracket than the same file under random folds, which is what
[Usage](../../docs/usage.md#scaffold-aware-validation) describes.

## What was planted, and what to expect

Each response is a sum of one-feature effects, one product of two features, and noise.
The product is `tanh(1.4 z_a) · tanh(1.4 z_b)` on the two standardized features. It has
no additive part when the two features are independent and each is symmetric about its
mean.

What the default run reports (the `--features` commands above). The summaries are
saved as `examples/expected/crop_yield_summary.json` and
`examples/expected/example_features_summary.json`:

| dataset | planted pair | R²_full | bracket `[N_lo, N_up]` | fold-mean `N_lo_mean` | `N_1` | top H-statistic pair |
|---------|--------------|---------|-----------------------------|------------------|-------|----------------------|
| `crop_yield` | `rainfall_mm × fertilizer_kg_ha` (fertilizer only helps with enough water) | 0.83 | [9.9%, 33.6%] | 13.0% | 20.9% | `rainfall_mm × fertilizer_kg_ha` |
| `example_features` | `MolLogP × MolMR` | 0.79 | [1.2%, 28.8%] | 3.7% | 17.5% | `MolLogP × MolMR` |

On both, the lower bound is significant (`N_lo > 0`), so nonadditivity is detected,
and the H-statistic ranks the planted pair first. `example_series` holds the molecules
of `example_features` as SMILES. Its run featurizes them again, and the frozen table
rounds each descriptor to five decimals, so the two runs differ slightly.

**`crop_yield`.** The five features are independent, so the planted product is
nonadditive in full. It is 21% of the signal's variance, and the bracket covers it. The
lower end counts only the gain the full model shows over its own additive projection on
held-out rows, less a confidence margin. The upper end, at the default ceiling of 1,
charges every unexplained share of the variance to possible nonadditive signal.

**`example_features` and `example_series`.** As constructed, the product is about 70% of
the signal's variance, yet the run puts the nonadditive share at no more than 28.8%.
Both statements hold. The other twelve descriptors mix the same lipophilicity and size
information (the largest variance-inflation factor in the run's collinearity block is
2,540), and a sum of one-descriptor functions over such mixtures represents most of the
product. The nonadditive share belongs to the response and the feature basis together:
see [Basis dependence](../../docs/method.md#basis-dependence).

Exact numbers depend on the CV seed, the platform and, for the SMILES form, the RDKit
version. With the same `ordecomp` release, the scikit-learn version and the processor type
alone can move the bracket and `N_1` by about a percentage point, so a run on your machine
can differ from the table above in its first decimal and sometimes in its last whole digit. On the molecular examples the assay-noise ceiling readout is not meaningful
(the injected noise is below the literature value assumed for a pIC50), so pass
`--no-ceiling` if it distracts.
