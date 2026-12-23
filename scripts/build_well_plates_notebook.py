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

from discopt.doe import full_factorial_design, plate_analysis, plate_layout, z_prime"""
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
    return {"blank": 0.0, "pos": 25.0}[r["role"]]


data = layout.with_response(reader(layout, signal))
fit = plate_analysis(data)
print(fit)"""
)

code(
    r"""naive = plate_analysis(data, position=())
for name, result in {"ignoring position": naive, "adjusted": fit}.items():
    d = result.difference(7, 1)  # condition numbers: G is 7, A is 1
    print(f"{name:>18}: G - A = {d['difference']:.2f} +/- {d['se']:.2f}, p = {d['p']:.3f}")
print("Z' per plate:", z_prime(data, positive="pos", negative="blank"))"""
)

md(
    r"""Both analyses are fair, because the layout is balanced, but the unadjusted one
carries the position effects as noise, and its standard error is almost twice as large.
(Even so, 12 wells each are too few to be sure of a difference of one noise SD.) Z' {cite:p}`Zhang1999-zfactor` is computed from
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

## Volumes for a liquid handler

When the factors are volumes, `worklist` lists the transfers, tops every well up to a
total, and refuses volumes that the instrument cannot dispense."""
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
    r"""## Limits

* The layout treats wells as independently addressable. It does not know that a
  multichannel head fills a whole column at once. A factor dispensed that way belongs to
  the column, as a plate-level factor belongs to the plate.
* Row and column effects are additive. For a bias that scales the signal, analyse the
  logarithm.
* A full 96-well plate spends 18 degrees of freedom on rows and columns. With few wells
  use `position=("edge",)`, or share the pattern over plates with `per_plate=False`.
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
