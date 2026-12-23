"""Generate docs/notebooks/well-plates.ipynb."""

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
    r"""# Designs on well plates

A design says *which* conditions to run. On a 96- or 384-well plate there is a
second choice: *which well* each one goes in. Edge wells evaporate and warm
first, dispensers and readers drift across columns, and no two plates are quite
the same. If a condition fills one row, its effect cannot be told from that
row's.

`plate_layout` takes any design and spreads it over the plate, and
`plate_analysis` removes the position effects from the readings. The two belong
together: balancing makes the adjustment cheap, and the adjustment is what turns
balance into precision.
"""
)

code(
    r"""import matplotlib.pyplot as plt
import numpy as np

from discopt.doe import (
    dose_response,
    full_factorial_design,
    normalize_plates,
    plate_analysis,
    plate_layout,
    plate_quality,
)"""
)

md(
    r"""## Laying out a plate

Seven catalysts, 12 wells each, with 6 blanks and 6 wells of a positive control.
Controls given as a count are spread over the plate with the samples."""
)

code(
    r"""catalysts = [{"catalyst": c} for c in "ABCDEFG"]
layout = plate_layout(
    catalysts, wells=96, replicates=12, controls={"blank": 6, "pos": 6}, seed=1
)
print(layout.plate_map("catalyst"))
print()
print(layout.summary())"""
)

md(
    r"""The dots in this map are the controls, which have no catalyst. The *efficiency* is
the precision kept when position is adjusted for: 1 would mean that estimating
the row and column effects costs nothing.

`layout.to_csv(...)` writes the table for the robot, and `layout.save(...)` with
`PlateLayout.load(...)` keeps the layout until the readings arrive.

## Analysing the readings

Here is a simulated plate. Catalyst G is truly better by 1 noise SD. The outer
rows read low and the signal drifts across the columns."""
)

code(
    r"""rng = np.random.default_rng(4)
effect = dict.fromkeys("ABCDEF", 10.0) | {"G": 11.0}


def reader(layout, value, noise=1.0):
    "Simulate the plate reader: an array shaped like each plate."
    n_rows, n_cols = layout.shape
    bias = np.linspace(-1.5, 1.5, n_cols) + np.zeros((n_rows, 1))
    bias[[0, -1]] -= 2.0
    grids = {}
    for p in range(1, layout.n_plates + 1):
        grid = np.full(layout.shape, np.nan)
        for r in layout.rows:
            if r["plate"] == p:
                i, j = "ABCDEFGHIJKLMNOP".index(r["row"]), r["column"] - 1
                grid[i, j] = value(r) + bias[i, j] + rng.normal(scale=noise)
        grids[p] = grid
    return grids


def signal(r):
    if r["role"] == "sample":
        return effect[r["catalyst"]]
    return {"blank": 5.0, "pos": 30.0}[r["role"]]


data = layout.with_response(reader(layout, signal))
fit = plate_analysis(data)
print(fit)"""
)

code(
    r"""naive = plate_analysis(data, position=())
for name, result in {"ignoring position": naive, "adjusted": fit}.items():
    d = result.difference(7, 1)  # condition numbers: G is 7, A is 1
    print(f"{name:>18}: G - A = {d['difference']:.2f} +/- {d['se']:.2f}, p = {d['p']:.3f}")
print({k: round(v, 2) for k, v in plate_quality(data, positive="pos", negative="blank")[0].items()})"""
)

md(
    r"""Both analyses are fair, because the layout is balanced, but the unadjusted one
carries the position effects as noise, and its standard error is almost twice as large. Z' {cite:p}`Zhang1999-zfactor` is computed from
the raw controls, so it includes the position effects.

The corrected readings are in the returned layout:"""
)

code(
    r"""fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
for ax, column in zip(axes, ["y", "y_corrected"]):
    grid = np.array(fit.layout.grid(column), dtype=float)
    if column == "y":  # the controls would swamp the color scale
        for r in layout.rows:
            if r["role"] != "sample":
                grid["ABCDEFGH".index(r["row"]), r["column"] - 1] = np.nan
    im = ax.imshow(grid, vmin=5, vmax=15, cmap="viridis")
    ax.set_xticks(range(12), range(1, 13))
    ax.set_yticks(range(8), "ABCDEFGH")
    ax.set_title(column)
fig.colorbar(im, ax=axes, label="reading");"""
)

md(
    r"""## Designs without replicates

A plate can also hold 96 different runs. There is then no replicate to compare, but
the layout keeps each *factor* uncorrelated with position, and the analysis fits a
polynomial instead of one mean per condition."""
)

code(
    r"""grid = full_factorial_design(
    {"T": range(20, 60, 5), "conc": [0.1, 0.2, 0.3, 0.4], "solvent": ["MeOH", "MeCN", "THF"]},
    seed=0,
)
screen = plate_layout(grid, seed=0)
print(screen.summary())

shift = {"MeOH": 0.0, "MeCN": 1.0, "THF": -1.0}
screen = screen.with_response(
    reader(screen, lambda r: 0.1 * r["T"] + 5 * r["conc"] + shift[r["solvent"]])
)
print(plate_analysis(screen, model="linear"))"""
)

md(
    r"""Numeric factors are coded to -1..1 over their range, and the levels of a category sum
to zero (the last level is minus the sum of the others).

## Factors that belong to a whole plate

An incubation temperature is set per plate, so the plate is its replicate, however many
wells it holds. `plate_by` keeps it constant on each plate, and at least two plates per
setting are needed to test it."""
)

code(
    r"""runs = [{"T_inc": t, "dose": d} for t in (30, 37) for d in (0, 1, 3, 10)]
multi = plate_layout(runs, replicates=45, plate_by="T_inc", n_plates=6, exclude="edge", seed=0)
print(multi.summary().splitlines()[0])

# No temperature effect at all, but the plates differ with an SD of 0.4.
offset = rng.normal(scale=0.4, size=6)
multi = multi.with_response(
    reader(multi, lambda r: 5 + 0.1 * r["dose"] + offset[r["plate"] - 1])
)
print(plate_analysis(multi))"""
)

md(
    r"""`T_inc` is tested against `Plate error` with 4 degrees of freedom, not against the
hundreds of wells. Treating each well as a replicate would mistake the ordinary
differences between plates for a temperature effect.

## Dose-response curves

`keep_together` puts all doses of a compound on one plate, and `spread_copies` (the default)
puts its replicates on different plates. `dose_response` fits the curves and the position
effects in one problem, so the limits of the EC50 include the uncertainty of the correction."""
)

code(
    r"""doses = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
runs = [{"compound": c, "dose": d} for c in ["K1", "K2", "K3", "K4", "K5", "K6"] for d in doses]
curves = plate_layout(
    runs, replicates=2, n_plates=2, keep_together="compound",
    controls={"dmso": 8, "kill": 8}, seed=0,
)
true_ec50 = dict(zip(["K1", "K2", "K3", "K4", "K5", "K6"], [0.1, 0.2, 0.5, 1, 2, 5]))


def inhibition(r):
    if r["role"] != "sample":
        return {"dmso": 100.0, "kill": 0.0}[r["role"]]
    return 100 / (1 + r["dose"] / true_ec50[r["compound"]])


curves = curves.with_response(reader(curves, inhibition, noise=3))
result = dose_response(
    curves, dose="dose", group="compound", shared=["bottom", "top"],
    use_controls={"dmso": "bottom", "kill": "top"},
)
print("true EC50:", true_ec50)
print(result)"""
)

md(
    r"""## Screens

For a primary screen, with one well per compound and mostly inactive compounds,
`normalize_plates` offers the usual scales, including the B-score
{cite:p}`Brideau2003-bscore`. Files from a plate reader come in through `read_plates`."""
)

code(
    r"""library = plate_layout([{"compound": k} for k in range(80)], controls={"dmso": 16}, seed=0)
active = {7, 33, 61}
library = library.with_response(
    reader(library, lambda r: 100.0 - 8 * (r["compound"] in active), noise=1)
)
scored = normalize_plates(library, method="bscore")
samples = [r for r in scored.rows if r["role"] == "sample"]
for r in sorted(samples, key=lambda r: r["y_bscore"])[:5]:
    print(r["compound"], r["well"], round(r["y_bscore"], 1))"""
)

md(
    r"""## Volumes for a liquid handler

When the factors are volumes, `worklist` lists the transfers, tops every well up to a
total, and refuses volumes that the instrument cannot dispense. When the factors are final
concentrations, pass the concentration of each stock instead, as in
`stocks={"drug": [0.1, 10]}`; each well then uses the strongest stock it can."""
)

code(
    r"""mix = [{"acid": a, "base": b} for a in (0, 10, 20) for b in (0, 5, 40)]
wells = plate_layout(mix, wells=24, replicates=2, seed=0)
transfers = wells.worklist(["acid", "base"], fill="water", total=100, min_volume=2, pad=True)
print(len(transfers), "transfers")
for t in transfers[:4]:
    print(t)"""
)

md(
    r"""## From the command line

The same three steps are `discopt doe plate` verbs, so a plate campaign needs no Python.
`layout` reads a workbook's pending runs, or a CSV whose header names the factors, and
writes the layout as JSON; `worklist` and `analyze` read that file back, so the readings
can arrive days after the plates were poured.

```bash
discopt doe optimize c.xlsx --batch-size 88 --batch-strategy thompson
discopt doe plate layout c.xlsx --control blank:4 --control ref:4 --exclude edge --seed 0
discopt doe plate worklist c.plate.json --stock drug=1000 --fill buffer --total 200 -o work.csv
discopt doe plate analyze c.plate.json --readings reader.csv --model quadratic --position surface
discopt doe plate dose-response c.plate.json --dose drug --group compound --share bottom --share top
```

`layout` prints the plate map and what the balance cost; `analyze` prints the ANOVA, the
adjusted means and, with `--compare`, every condition against a reference. An optimize
batch has no two wells alike, so it needs `--model linear` or `--model quadratic`: with
`conditions`, each well is its own condition and nothing is left to estimate the noise.
Add `--json` to any of them to get the same numbers as data. The same four steps are a
**Well plates** panel in `discopt doe gui`, which draws the plate as a heat map and the
dose-response curves over the wells they were fitted to."""
)

md(
    r"""## Limits

* The layout treats wells as independently addressable. It does not know that a
  multichannel head fills a whole column at once. A factor dispensed that way belongs to
  the column, as a plate-level factor belongs to the plate.
* Row and column effects are additive. For a bias that scales the signal, analyse the
  logarithm.
* A full 96-well plate spends 18 degrees of freedom on rows and columns. With few wells
  use `position=("surface",)`, a smooth surface with 5, or share the pattern over plates with
  `per_plate=False`.
* Keeping replicates apart is a preference, not a guarantee; `layout.neighbour_pairs()` counts
  the exceptions. PLAID {cite:p}`Francisco2023-plaid` enforces such rules by constraint programming.
* Repeated reads of one well are not replicates. Summarize each well first (a rate, an
  end point) and analyse that.
"""
)

nb["cells"] = cells

dest = Path("docs/notebooks/well-plates.ipynb")
dest.parent.mkdir(parents=True, exist_ok=True)
with dest.open("w") as f:
    nbf.write(nb, f)
print(f"wrote {dest} with {len(cells)} cells")
