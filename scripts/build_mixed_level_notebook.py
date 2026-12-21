"""Generate docs/notebooks/mixed-level-designs.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text))


md(
    r"""# Mixed-Level Fractions, Orthogonal Arrays and Taguchi Designs

Regular fractional factorials and Plackett-Burman designs assume every factor
has two levels. Real screening problems often do not: three catalysts, four
solvents, two bases and three temperatures is a $3 \times 4 \times 2 \times 3 = 72$-run
full factorial, and none of those factors can be squeezed into a low/high pair
without throwing information away.

This chapter covers three tools for that situation:

| Function | What it gives you | Runs |
|---|---|---|
| `generalized_subset_design(levels, reduction)` | A balanced fraction of *any* mixed-level factorial, split into `reduction` complementary subsets {cite:p}`Surowiec2017` | about $\prod_f L_f / \text{reduction}$ |
| `orthogonal_array_design(levels)` | Factors assigned to the columns of a catalogued orthogonal array (L4 ... L81) | the array's $N$ |
| `taguchi_design(control, noise)` + `taguchi_analysis` | Taguchi's crossed inner/outer array and its signal-to-noise analysis {cite:p}`Taguchi1987,Phadke1989` | $N_\text{inner} \times N_\text{outer}$ |

All three return randomized rows (`run_order`) with your level values, so
`anova_report` and the workbook tools work on them unchanged.

## Plan

1. A generalized subset design (GSD) for the four-factor reaction screen:
   size, level balance, the complementary subsets, and an ANOVA on simulated
   data.
2. Orthogonal arrays: the catalogue, Taguchi column numbering, and a
   mixed-level L18.
3. A Taguchi robust-design study: control factors crossed with noise factors,
   signal-to-noise ratios, and the best settings.
"""
)

code(
    """import tempfile
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from discopt.doe import (
    anova_report,
    full_factorial_design,
    generalized_subset_design,
    generalized_subset_indices,
    is_orthogonal_array,
    level_means,
    orthogonal_array,
    orthogonal_array_catalog,
    orthogonal_array_design,
    taguchi_analysis,
    taguchi_design,
)
from discopt.doe.cli import NewParams, do_anova, do_new
from discopt.doe.workbook import Workbook

rng = np.random.default_rng(2017)"""
)

md(
    r"""## 1. Generalized subset designs

A GSD deals the levels of each factor round-robin into `reduction` partitions
and combines the partitions across factors with a cyclic orthogonal array
{cite:p}`Surowiec2017`. The result is `reduction` disjoint subsets that
together make up the full factorial. Each subset has about $1/\text{reduction}$
of the runs. When every factor has at least `reduction` levels, every level of
every factor appears in each subset, in near-equal numbers. A factor with fewer
levels can lose levels from a subset, and `generalized_subset_design` then
warns.

With `reduction=3` the 72-run screen becomes 24 runs:"""
)

code(
    """levels = {
    "catalyst": ["Pd", "Ni", "Cu"],
    "solvent": ["THF", "DMF", "MeCN", "toluene"],
    "base": ["K2CO3", "Et3N"],
    "T": [60, 80, 100],
}
full = full_factorial_design(levels)
gsd = generalized_subset_design(levels, reduction=3, seed=1)
print(f"full factorial: {len(full)} runs, GSD: {len(gsd)} runs")
for row in gsd.rows[:6]:
    print(row)"""
)

md(
    r"""Every level of every factor is present. That includes the two-level base,
which has fewer levels than the reduction, so it is not guaranteed; no warning
was raised, so this subset kept both. Because the solvent has a multiple of 3
levels, every factor's levels are *exactly* balanced:"""
)

code(
    """for f, lv in levels.items():
    counts = {v: sum(r[f] == v for r in gsd.rows) for v in lv}
    print(f"{f:9s}", counts)"""
)

md(
    r"""A fraction cannot show every *pair* of levels, but a GSD spreads the
pairs it does show evenly. The left panel counts how often each
catalyst x solvent pair appears in the 24-run subset. The right panel stacks the
three complementary subsets, which between them cover the full factorial
exactly once:"""
)

code(
    """def pair_counts(rows, a="catalyst", b="solvent"):
    M = np.zeros((len(levels[a]), len(levels[b])), dtype=int)
    for r in rows:
        M[levels[a].index(r[a]), levels[b].index(r[b])] += 1
    return M


subsets = generalized_subset_design(levels, 3, subset=[0, 1, 2], seed=1)
fig, axes = plt.subplots(1, 2, figsize=(9, 3), constrained_layout=True)
for ax, rows, title in [
    (axes[0], gsd.rows, "subset 0 (24 runs)"),
    (axes[1], subsets.rows, "subsets 0+1+2 (72 runs)"),
]:
    M = pair_counts(rows)
    ax.imshow(M, cmap="Blues", vmin=0, vmax=2 * M.max())  # uniform = balanced
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, M[i, j], ha="center", va="center")
    ax.set_xticks(range(4), levels["solvent"])
    ax.set_yticks(range(3), levels["catalyst"])
    ax.set_title(title)
plt.show()

idx = generalized_subset_indices([3, 4, 2, 3], 3)
print("subset sizes:", [len(s) for s in idx])"""
)

md(
    r"""Requesting several subsets (`subset=[0, 1]`) returns them as consecutive
`block`s, each randomized on its own. This is the GSD counterpart of a
fold-over: run subset 0, and if the screen raises questions, run subset 1 to
fill in more of the factorial.

### Analysing a GSD

The design is built for main effects. Here is a simulated yield in which the
catalyst and temperature matter, the solvent matters a little, and the base
does nothing:"""
)

code(
    """true = {
    "catalyst": {"Pd": 8.0, "Ni": 0.0, "Cu": -8.0},
    "solvent": {"THF": 1.0, "DMF": 2.0, "MeCN": -1.0, "toluene": -2.0},
    "base": {"K2CO3": 0.0, "Et3N": 0.0},
    "T": {60: -5.0, 80: 0.0, 100: 5.0},
}
rows = [
    {**r, "yield": 60 + sum(true[f][r[f]] for f in true) + rng.normal(0, 1.0)}
    for r in gsd.rows
]
print(anova_report(rows, "yield", factors=list(levels)))"""
)

md(
    r"""The ANOVA ranks the factors correctly from 24 runs. Two caveats apply.

First, a GSD is **not orthogonal** in general, so main effects can be slightly
correlated, and `anova_report` warns about this, as above. The sums of squares
are *sequential* (Type I): each factor's SS is what it explains after the
factors listed before it. They still add up to the total, but they depend on
the order of the factors. Reversing the order shows both:"""
)

code(
    """def ss_by_source(table):
    return {r.source: r.ss for r in table.rows}


with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # the same non-orthogonality warning as above
    forward = ss_by_source(anova_report(rows, "yield", factors=list(levels)))
    reverse = ss_by_source(anova_report(rows, "yield", factors=list(levels)[::-1]))

parts = sum(v for k, v in forward.items() if k != "Total")
print(f"sum of the SS rows {parts:.4f}  vs  Total {forward['Total']:.4f}")
print(f"{'factor':<9}{'listed first':>14}{'listed last':>13}")
for f in levels:
    print(f"{f:<9}{forward[f]:14.4f}{reverse[f]:13.4f}")"""
)

md(
    r"""In this subset the catalyst and temperature columns are partly
correlated, so the variation they share moves from one to the other with the
order, while the solvent and base rows do not change. The ranking survives
here; on a more strongly non-orthogonal design it might not.

For the same reason, a plain mean of the response at each level mixes in the
other factors' effects. The `discopt doe anova` command reports
**least-squares (adjusted) level means** from the main-effects model for a
GSD workbook: each level compared at the average of the other factors. Here
the same 24 measurements go into a GSD workbook (`discopt doe new
generalized-subset`), matched to its runs by their factor settings, and the
command's Python entry point `do_anova` analyses it:"""
)

code(
    """wb_path = Path(tempfile.mkdtemp()) / "gsd.xlsx"
do_new(
    NewParams(
        output=wb_path, n=1, inputs=[], response_name="yield", measurement_error=1.0,
        criterion="anova", seed=1, n_starts=1,
        template="generalized-subset", levels=levels, reduction=3,
    )
)
measured = {tuple(r[f] for f in levels): r["yield"] for r in rows}
wb = Workbook.open(wb_path)
wb.record_responses({int(r["run_id"]): measured[tuple(r[f] for f in levels)]
                     for r in wb.pending_runs()})
wb.save()

result = do_anova({"workbook": str(wb_path)})
print(result["summary"])"""
)

md(
    r"""The ANOVA table is the one computed above. The adjusted means recover the
simulated effects (60 plus the true level effect, e.g. Pd 68, Ni 60, Cu 52;
T 55, 60, 65) to within the noise.

The same table comes straight from the design rows, without a workbook, with
`level_means`. It returns plain level means when the design is orthogonal and
least-squares (adjusted) means from the main-effects model when it is not,
the population marginal means of {cite:t}`Searle1980`. Its `kind` says which
you got:"""
)

code(
    """table = level_means(rows, "yield", factors=list(levels), levels=levels)
print(table.kind)
print(table)"""
)

md(r"""The plain means are printed next to the adjusted ones:""")

code(
    """adjusted = {f: table[f].as_dict() for f in levels}
print(f"{'level':<14}{'true':>7}{'adjusted':>10}{'plain':>8}")
for f in ["catalyst", "T"]:
    for v in levels[f]:
        plain = np.mean([r["yield"] for r in rows if r[f] == v])
        print(f"{f + '=' + str(v):<14}{60 + true[f][v]:7.1f}{adjusted[f][v]:10.2f}{plain:8.2f}")"""
)

md(
    r"""Where the two disagree most (Ni, T = 80 and T = 100) the adjusted mean is
the closer one: the plain mean at those levels picks up whichever catalysts and
temperatures happen to share their runs in this subset."""
)

md(
    r"""Second, a GSD aliases interactions with
main effects in ways that depend on the levels and the reduction. Treat it as
a screening design, and fit interactions only after checking that the model
matrix supports them.

## 2. Orthogonal arrays

An orthogonal array of strength 2 is a stronger guarantee. Every pair of
columns shows every combination of levels equally often, so main effects are
estimated independently of one another {cite:p}`Hedayat1999`. The catalogue
holds Taguchi's standard arrays. Most are Rao-Hamming arrays over a finite field
{cite:p}`Rao1947`; L12 is the 12-run Plackett-Burman design
{cite:p}`PlackettBurman1946`, and L18 is Taguchi's mixed-level table
{cite:p}`Taguchi1987,Phadke1989`:"""
)

code(
    """for info in orthogonal_array_catalog():
    print(f"{info.name:5s} {info.runs:3d} runs   {info.signature}")"""
)

md(
    r"""Columns follow Taguchi's numbering. For the two-level arrays and L9/L27,
each column is the defining contrast shown in `generators`: in L8, column 3 is
the A x B interaction column and column 7 is A x B x C. Use these labels to
keep an interaction you care about off columns that hold other factors."""
)

code(
    """info = {i.name: i for i in orthogonal_array_catalog()}
print("L8 columns:", dict(enumerate(info["L8"].generators, start=1)))
print(orthogonal_array("L8") + 1)  # printed 1-based, as in the tables"""
)

md(
    r"""`orthogonal_array_design` picks the smallest array that fits the factors
and assigns each factor to a column. It fills the basic columns first and then
the highest-order interaction columns, so three two-level factors in an L8 form
the full $2^3$ factorial, and four form the resolution IV half fraction.
`columns=` overrides the assignment, using Taguchi's **1-based** column
numbers.

Mixed two- and three-level factors fit in the L18 ($2^1 3^7$), the workhorse
of Taguchi practice:"""
)

code(
    """oa = orthogonal_array_design(
    {
        "base": ["K2CO3", "Et3N"],
        "catalyst": ["Pd", "Ni", "Cu"],
        "T": [60, 80, 100],
        "time_h": [1, 2, 4],
        "loading": [0.5, 1.0, 2.0],
    },
    seed=3,
)
print(oa.array, "columns", oa.columns, "-", len(oa), "runs")
print("strength 2:", is_orthogonal_array(orthogonal_array(oa.array)))"""
)

md(
    r"""### When no array matches the levels

Two 2-level and three 3-level factors, or one 4-level factor among 2-level
ones, match no catalogued array exactly. `orthogonal_array_design` then uses
the two textbook Taguchi techniques {cite:p}`Phadke1989`:

* **Dummy levels.** A 2-level factor goes on a 3-level column, and its first
  level is run twice as often. The main effects stay orthogonal, because every
  pair of columns keeps *proportional* frequencies.
* **Column merging.** Columns $a$, $b$ and $a \times b$ of a two-level array
  together carry one 4-level factor.

`assignment` records which technique each factor needed. An exact fit is
always preferred when one exists."""
)

code(
    """two2_three3 = orthogonal_array_design(
    {"base": ["K2CO3", "Et3N"], "degas": ["no", "yes"],
     "catalyst": ["Pd", "Ni", "Cu"], "T": [60, 80, 100], "time_h": [1, 2, 4]},
    seed=3,
)
print(two2_three3.array, dict(zip(two2_three3.factors, two2_three3.assignment)))
print("degas counts:", {v: sum(r["degas"] == v for r in two2_three3.rows) for v in ["no", "yes"]})

four_and_twos = orthogonal_array_design(
    {"solvent": ["THF", "DMF", "MeCN", "toluene"], "base": ["K2CO3", "Et3N"],
     "degas": ["no", "yes"], "light": ["off", "on"]},
    seed=3,
)
print(four_and_twos.array, "columns", four_and_twos.columns)"""
)

md(
    r"""Analyse these designs with `anova_report` and, for a Taguchi study, the
response tables of `taguchi_analysis`. Do not use `effects_estimates`, which
is meant for two-level designs: given a 3-level factor, it reports a single
"effect" between two of the levels. With dummy levels the level counts are
unequal (`degas` above has 12 runs at `no` and 6 at `yes`), but
`anova_report` recognises the proportional frequencies and reports exact,
order-independent sums of squares.

To check that, simulate a yield on the dummy-level L18 and analyse it with
the factors in both orders. A separate random generator keeps the Taguchi
example below unchanged."""
)

code(
    """oa_effects = {
    "base": {"K2CO3": 0.0, "Et3N": 3.0},
    "degas": {"no": 0.0, "yes": 1.5},
    "catalyst": {"Pd": 6.0, "Ni": 0.0, "Cu": -6.0},
    "T": {60: -4.0, 80: 0.0, 100: 4.0},
    "time_h": {1: -1.0, 2: 0.0, 4: 1.0},
}
rng_oa = np.random.default_rng(18)
oa_rows = [
    {**r, "yield": 60 + sum(oa_effects[f][r[f]] for f in oa_effects) + rng_oa.normal(0, 1.0)}
    for r in two2_three3.rows
]

with warnings.catch_warnings():
    warnings.simplefilter("error")  # any unbalanced / non-orthogonal warning would raise
    oa_table = anova_report(oa_rows, "yield", factors=list(oa_effects))
    oa_reverse = anova_report(oa_rows, "yield", factors=list(oa_effects)[::-1])
print(oa_table)
print("balanced:", oa_table.balanced, " proportional:", oa_table.proportional)

forward, reverse = ss_by_source(oa_table), ss_by_source(oa_reverse)
parts = sum(v for k, v in forward.items() if k != "Total")
print(f"sum of the SS rows {parts:.4f}  vs  Total {forward['Total']:.4f}")
print("same SS in reverse order:",
      all(np.isclose(forward[f], reverse[f]) for f in oa_effects))"""
)

md(
    r"""No warning is raised and the table carries no "unbalanced" note: the
design is unbalanced (`balanced` is `False`) but has proportional frequencies,
so every factor's SS is the same whichever order the factors are listed in.
Because the main effects are orthogonal, differences between plain level
means are unconfounded too. (The plain means themselves are not: with unequal
level counts each factor's means share an offset from the other factors, so
`level_means` returns least-squares means here.) The `degas` effect is
estimated from 12 runs against 6:"""
)

code(
    """for f in ["degas", "base"]:
    lv = list(oa_effects[f])
    m = {v: np.mean([r["yield"] for r in oa_rows if r[f] == v]) for v in lv}
    print(f"{f}: {lv[1]} - {lv[0]} = {m[lv[1]] - m[lv[0]]:.2f}"
          f"  (true {oa_effects[f][lv[1]] - oa_effects[f][lv[0]]:.1f})")"""
)

md(
    r"""## 3. Taguchi robust design

Taguchi's aim is to find control-factor settings whose response varies
little when uncontrollable *noise* varies, not only settings that give a good
average {cite:p}`Taguchi1987,Phadke1989`. The classical layout crosses two
arrays. An *inner* array varies the control factors, an *outer* array varies
the noise factors, and every inner run is tested at every outer run.

Here an L9 inner array holds four three-level control factors of a coating
process, and an L4 outer array holds three two-level noise factors. That is
$9 \times 4 = 36$ runs:"""
)

code(
    """control = {
    "temp": [150, 170, 190],
    "speed": [1.0, 1.5, 2.0],
    "viscosity": ["low", "mid", "high"],
    "primer": ["A", "B", "C"],
}
noise = {
    "humidity": ["dry", "humid"],
    "substrate_lot": ["lot1", "lot2"],
    "ambient": ["cool", "warm"],
}
tg = taguchi_design(control, noise, seed=0)
print(f"inner {tg.inner.array}, outer {tg.outer.array}: {len(tg)} runs")"""
)

md(
    r"""The simulated thickness has a target of 20 µm. Speed sets the mean, so
it is an *adjustment* factor. Viscosity sets how strongly humidity disturbs
the coating, so it is the robustness lever. The analysis has to tell the two
apart."""
)

code(
    """sens = {"low": 2.5, "mid": 1.0, "high": 0.3}  # relative humidity sensitivity
mean_by_speed = {1.0: 24.0, 1.5: 20.0, 2.0: 16.0}
temp_shift = {150: -0.5, 170: 0.0, 190: 0.5}


def thickness(r):
    # Noise acts in proportion to the film thickness, so speed scales the
    # mean *and* its spread -- the case the nominal-the-best S/N is built for.
    h = 1.0 if r["humidity"] == "humid" else -1.0
    lot = 1.0 if r["substrate_lot"] == "lot2" else -1.0
    rel = 0.05 * sens[r["viscosity"]] * h + 0.02 * lot + rng.normal(0, 0.01)
    return (mean_by_speed[r["speed"]] + temp_shift[r["temp"]]) * (1 + rel)


data = [{**r, "thickness": thickness(r)} for r in tg.rows]
# design= supplies the control factors and level order, and checks for
# missing or incomplete control settings.
res = taguchi_analysis(data, "thickness", kind="nominal", design=tg)
print(res.summary())"""
)

md(
    r"""The nominal-the-best S/N, $10\log_{10}(\bar y^2 / s^2)$, ranks viscosity
first: `high` viscosity makes the coating insensitive to humidity. The second
table shows that speed moves the *mean* by about 8 µm across its levels. This
is Taguchi's two-step recipe. First choose the levels that maximise S/N, then
use a factor with a small S/N effect and a large mean effect (here speed) to
put the mean on target."""
)

code(
    """fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), constrained_layout=True)
for ax, table, label in [
    (axes[0], res.level_sn, "mean S/N (dB)"),
    (axes[1], res.level_mean, "mean thickness (µm)"),
]:
    x0, centres = 0, []
    for f in res.factors:
        lv = list(table[f])
        xs = np.arange(x0, x0 + len(lv))
        ax.plot(xs, [table[f][v] for v in lv], "o-")
        for x, v in zip(xs, lv):
            ax.annotate(str(v), (x, table[f][v]), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=8)
        centres.append(xs.mean())
        x0 += len(lv) + 1
    ax.set_xticks(centres, res.factors)
    ax.margins(y=0.12)
    ax.set_ylabel(label)
axes[0].axhline(res.grand_sn, color="0.6", lw=0.8)
axes[1].axhline(res.grand_mean, color="0.6", lw=0.8)
plt.show()

best = dict(res.best_levels, speed=1.5)  # S/N choice, then adjust the mean with speed
print("chosen settings:", best)
print(f"predicted S/N {res.predict_sn(best):.1f} dB, mean {res.predict_mean(best):.2f} µm")"""
)

md(
    r"""Always follow with a **confirmation run** at the chosen settings.
The prediction is additive, and if the confirmation disagrees with it,
interactions the orthogonal array aliased away are at work.

Without noise factors, `taguchi_design(control, replicates=n)` repeats each
inner run `n` times, and the S/N then reflects replication error.
`kind="larger"` and `kind="smaller"` cover larger- and smaller-the-better
responses. `kind="nominal_variance"` ($-10\log_{10} s^2$) suits a response
whose mean is adjusted by shifting rather than scaling.

```{note}
Taguchi's S/N ratios mix the mean and the spread into one number, and crossed
arrays are expensive {cite:p}`Box1988,Nair1992`. A widely used alternative is to put control and noise
factors in **one** design (a combined array), fit a model with control x noise
interactions, and read robustness off those interactions
{cite:p}`Myers2016`. The crossed array remains the simplest layout to explain
and run, and its analysis needs no model fitting.
```

## Summary

* `generalized_subset_design` fractions any mixed-level factorial by an
  integer `reduction`. The complementary subsets add up to the full factorial,
  so a screen can grow in stages. `level_means` ranks its factors with
  least-squares (adjusted) level means.
* `orthogonal_array_design` gives exactly orthogonal main effects in the
  catalogued arrays (L4-L81, including the mixed L18), with Taguchi column
  numbering and generator labels.
* `taguchi_design` crosses control and noise arrays. `taguchi_analysis`
  computes S/N ratios, response tables, ranks, best levels and additive
  predictions.

## References

* {cite:t}`Surowiec2017` — generalized subset designs.
* {cite:t}`Searle1980` — least-squares (adjusted) level means.
* {cite:t}`Hedayat1999` — the theory and construction of orthogonal arrays.
* {cite:t}`Taguchi1987`, {cite:t}`Phadke1989` — robust design and S/N ratios.
* {cite:t}`Box1988`, {cite:t}`Nair1992` — critiques of S/N ratios and the
  crossed-array layout.
* {cite:t}`Myers2016` — response-surface treatment of robust design.
"""
)

nb["cells"] = cells

dest = Path("docs/notebooks/mixed-level-designs.ipynb")
dest.parent.mkdir(parents=True, exist_ok=True)
with dest.open("w") as f:
    nbf.write(nb, f)
print(f"wrote {dest} with {len(cells)} cells")
