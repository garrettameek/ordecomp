# Structure-space nonadditivity (matched pairs)

The bracket works in *descriptor space*: it bounds the share of predictable signal
that no additive function of a given feature matrix can represent. `ordecomp` also
ships a complementary, model-free measurement in *structure space*, straight from
matched compounds, with no descriptors and no fitted model involved. This is the
descriptor-free counterpart to matched-molecular-pair nonadditivity analysis.
This module is not validated against a published result.

The idea is a book-keeping identity on activity values. Take two substitution
sites and the four molecules that make every combination of two groups at each
site, a *double-transformation cycle*. If the sites act additively, the corners
cancel:

$$
\mathrm{NA}_2 = y(A,B) - y(A,b) - y(a,B) + y(a,b) \approx 0 \quad \text{for additive SAR.}
$$

Here $y(A,B)$ is the activity of the molecule that carries group $A$ at the first site
and group $B$ at the second, and the lowercase letters are the reference groups.
A nonzero $\mathrm{NA}_2$ that survives assay noise is a pairwise (order-2)
effect between the two sites. Matched-pair nonadditivity is therefore itself a
discrete mixed second difference: an order-2 statement about substitution sites, not
about descriptors.

A structure-space test one order higher uses three sites and eight molecules, a
*triple-transformation cube*. Its mixed third difference is

$$
\begin{aligned}
\mathrm{NA}_3 ={}& y(A,B,C) - y(A,B,c) - y(A,b,C) - y(a,B,C) \\
&+ y(A,b,c) + y(a,B,c) + y(a,b,C) - y(a,b,c).
\end{aligned}
$$

Here $y(A,B,C)$ is the activity of the molecule that carries group $A$ at the first
site, $B$ at the second and $C$ at the third, and the lowercase letters are again the
reference groups. A term is added when it has an even number of reference groups and
subtracted when it has an odd number.

$\mathrm{NA}_3$ is exactly zero for any additive-plus-pairwise SAR, so a nonzero,
noise-surviving $\mathrm{NA}_3$ is direct, model-free evidence of a third-order
structure–activity relationship. Cubes are much rarer than cycles in typical series,
and each carries eight measurements' worth of noise, so expect few of them and read
`na3_rate` against its noise level.

```python
from ordecomp import mmp_nonadditivity

res = mmp_nonadditivity(
    smiles, y,
    ids=compound_ids,     # optional
    orders=(2, 3),        # double cycles and triple cubes
    noise=0.3,            # per-measurement assay std (same units as y)
)

res.cycles         # per-cycle table: core, R-groups, NA, significant, corner ids
res.cubes          # per-cube table: core, R-groups, NA, significant, corner ids
res.na2_rate       # fraction of cycles whose nonadditivity survives assay noise
res.na3_rate       # same for cubes: third-order nonadditivity in structure space
res.summary()      # compact dict of counts, rates, and median |NA|
```

A nonadditivity over $n$ corners (four for a cycle, eight for a cube) has standard deviation
$\sqrt{n}\cdot\text{noise}$. A
cycle or cube is flagged significant when $|\mathrm{NA}| > z\sqrt{n}\cdot\text{noise}$
($z = 1.96$, about 95%). With `noise = 0` no significance test is possible and
the rates are `NaN`; use the `median_abs_na2` / `median_abs_na3` magnitudes
instead.

```{note}
Attachment-point labeling for highly symmetric cores can be ambiguous.
The enumerator here is deterministic and adequate for the asymmetric cores
that dominate real lead-optimization series. For a publication-grade
nonadditivity table, cross-check against a dedicated matched-pair index (mmpdb)
or Kramer's NonadditivityAnalysis. The `ids` you pass are recorded on every
corner.
```

## Aligning the two views across a panel

`structure_vs_descriptor_order` runs both measurements over a set of targets and
returns one row per target, so the structure-space rates can be set beside the
descriptor-space depth-1 reading $N_1$. The two views answer different questions, and
measured nonadditivity depends on the representation ([Method](method.md#basis-dependence)),
so treat a correlation between them as exploratory.

```python
from ordecomp import structure_vs_descriptor_order

table = structure_vs_descriptor_order(
    {"target_A": df_a, "target_B": df_b},   # {target: DataFrame}
    smiles_col="smiles", y_col="pIC50", noise=0.3,
)
# columns: n, na2_rate, na3_rate, median_abs_na2/3, R2, N_1,
#          and the optional ladder's D2_share, D3_share, beyond_pairwise
```

The last three columns are rung differences of one model family, not per-order shares
([The within-family ladder](ladder.md)).
