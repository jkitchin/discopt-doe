"""Write docs/notebooks/media-optimization.ipynb."""

import json
from pathlib import Path

C = []


def md(text):
    C.append(
        {
            "cell_type": "markdown",
            "id": f"media-{len(C):02d}",
            "metadata": {},
            "source": text.strip("\n").splitlines(keepends=True),
        }
    )


def code(text):
    C.append(
        {
            "cell_type": "code",
            "id": f"media-{len(C):02d}",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True),
        }
    )


md(r"""
# Optimizing a microbial growth medium

A medium has more candidate components than anyone can afford to vary one at a
time: a carbon source, one or two nitrogen sources, phosphate, magnesium, a
trace-metal mix, a vitamin mix, salt. Each is a knob, each costs a well, and the
readout -- OD600 at a fixed time -- is cheap enough that a 96-well plate is the
natural unit of work.

This is that campaign, end to end: screen eight components on one plate, keep the
few that matter, then put a response surface on those. The reason it is a *plate*
notebook and not a plain design notebook is the thing every plate experimentalist
already knows: **the outer wells evaporate**. By 24 h the edge of a 96-well plate
has lost enough volume to read high by a couple of tenths of an OD, which is
larger than most of the effects being screened. The design has to be laid out so
that no component rides on the edge, and the analysis has to take the position
effects out.
""")

code("""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"

import matplotlib.pyplot as plt
import numpy as np

from discopt.doe import (
    box_behnken_design,
    canonical_analysis,
    definitive_screening_design,
    effects_estimates,
    plate_analysis,
    plate_layout,
    plate_quality,
    quadratic_from_fit,
)
""")

md(r"""
## Stage 1: eight components, one plate

Eight components, each with a low and a high worth trying. A **definitive
screening design** {cite:p}`jones2011` is the right shape here: it estimates
all eight main effects clear of each other and of any two-factor interaction, and
it carries three levels per component, so a component that saturates shows up as
curvature rather than hiding. Eight components cost 18 runs here -- sixteen in
fold-over pairs plus two centres -- which is under a fifth of a plate, leaving
room for replicates and controls.
""")

code("""
components = {
    "glucose": (2.0, 20.0),     # g/L, carbon source
    "yeast_ext": (1.0, 10.0),   # g/L, complex nitrogen + growth factors
    "NH4Cl": (0.5, 5.0),        # g/L, defined nitrogen
    "K2HPO4": (0.5, 5.0),       # g/L, phosphate and buffering
    "MgSO4": (0.1, 1.0),        # g/L
    "trace": (0.1, 2.0),        # x of a trace-metal stock
    "NaCl": (0.0, 10.0),        # g/L, osmolarity
    "vitamins": (0.0, 1.0),     # x of a vitamin stock
}

design = definitive_screening_design(components, center_points=2, seed=3)
print(f"{len(design.rows)} runs for {len(components)} components")
""")

md(r"""
Four wells per run fills most of the plate, and the rest goes to controls: wells
of medium with no inoculum (the blank, which also catches contamination) and
wells of the current house medium (the reference every result will be quoted
against).
""")

code("""
layout = plate_layout(
    design.rows,
    wells=96,
    replicates=4,
    controls={"uninoculated": 4, "reference": 8},
    seed=11,
)
print(layout.summary())
""")

md(r"""
Two numbers in that summary are the ones to read before pipetting anything.
*Efficiency* is the precision kept once row, column and plate effects are
estimated and removed; 0.85 means the position adjustment costs 15% of the
information, which is the premium paid for not being fooled by the edge. The
*share explained by position* is per component: if any of them were much above
the others, that component would be partly confounded with where it sits, and no
analysis could separate the two afterwards.

## The plate comes back

Simulated here, so that the answer is known. The truth is ordinary microbiology:
carbon saturates (a Monod term in glucose), nitrogen is co-limiting, phosphate
buys a little through buffering, and salt is mildly inhibitory. The other four
components do nothing -- which is the usual outcome of a screen, and the reason
to run one.

On top of that sits the plate itself: the outer ring reads about 0.22 OD high
from evaporation, and the reader drifts gently across the columns.
""")

code('''
rng = np.random.default_rng(7)

_BASE = {
    "glucose": 11.0, "yeast_ext": 5.5, "NH4Cl": 2.75, "K2HPO4": 2.75,
    "MgSO4": 0.55, "trace": 1.05, "NaCl": 0.0, "vitamins": 0.5,
}


def true_od(r):
    """OD600 at 24 h: carbon saturates, nitrogen co-limits, salt inhibits."""
    m = {**_BASE, **{k: float(v) for k, v in r.items() if k in _BASE}}
    carbon = 1.15 * m["glucose"] / (m["glucose"] + 6.0)
    nitrogen = 0.55 * m["yeast_ext"] / (m["yeast_ext"] + 2.5)
    buffer = 0.22 * m["K2HPO4"] / (m["K2HPO4"] + 1.0)
    return 0.15 + 2.4 * carbon * (0.45 + nitrogen) + buffer - 0.012 * m["NaCl"]


def read_plate(lay, noise=0.035):
    """The plate reader: outer wells evaporate, the signal drifts across columns."""
    n_rows, n_cols = lay.shape
    bias = np.linspace(-0.04, 0.04, n_cols) + np.zeros((n_rows, 1))
    bias[[0, -1], :] += 0.22
    bias[:, [0, -1]] += 0.22
    grids = {}
    for p in range(1, lay.n_plates + 1):
        grid = np.full(lay.shape, np.nan)
        for r in lay.rows:
            if r["plate"] != p:
                continue
            i, j = "ABCDEFGHIJKLMNOP".index(r["row"]), r["column"] - 1
            v = {"uninoculated": 0.04, "reference": 1.35}.get(r["role"]) or true_od(r)
            grid[i, j] = v + bias[i, j] + rng.normal(scale=noise)
        grids[p] = grid
    return grids


data = layout.with_response(read_plate(layout), name="OD600")
quality = plate_quality(data, response="OD600", positive="reference", negative="uninoculated")
print({k: round(v, 2) for k, v in quality[0].items()})
''')

md(r"""
Z' of 0.65 {cite:p}`Zhang1999-zfactor` would pass any screening lab's gate (0.5
is the usual line). Note what it does *not* tell you: it is computed from the raw
control wells, so the evaporation is inside it. A plate can have a respectable Z'
and still mislead every comparison on it. The CV on the blank is enormous for the
dull reason that the blank is nearly zero.

## Taking the position out

`plate_analysis` fits the position effects alongside the model and writes the
adjusted readings back. Here the screen is run twice -- once on the raw numbers,
once on the adjusted ones -- which is the comparison worth having.
""")

code("""
fit = plate_analysis(data, response="OD600", model="linear")
samples = [r for r in fit.layout.rows if r["role"] == "sample"]

for column in ("OD600", "OD600_corrected"):
    effects = effects_estimates(samples, column, factors=list(components))
    print(f"{column}:")
    for e in sorted(effects, key=lambda e: -abs(e["effect"]))[:5]:
        print(f"  {e['factor']:>10}  {e['effect']:+.3f} +/- {e['se']:.3f}   p = {e['p']:.3g}")
""")

md(r"""
Both analyses find glucose and yeast extract, as anything would. Two differences
matter:

* Every standard error shrinks by about a fifth, because the evaporation has
  stopped counting as noise.
* **NaCl changes verdict.** Its true effect is real and negative; on the raw
  readings it is p = 0.27 and would have been dropped, and on the adjusted ones
  it is p = 0.03 and survives. The edge did not invent an effect here -- the
  layout was balanced, so it could not -- it buried one.

That is the whole argument for laying plates out deliberately, in one line of
output: not that the unadjusted analysis lies, but that it is too blunt to see a
real effect you paid 96 wells to measure.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
for ax, column in zip(axes, ["OD600", "OD600_corrected"]):
    grid = np.array(fit.layout.grid(column), dtype=float)
    for r in layout.rows:  # the controls would swamp the colour scale
        if r["role"] != "sample":
            grid["ABCDEFGH".index(r["row"]), r["column"] - 1] = np.nan
    im = ax.imshow(grid, vmin=0.4, vmax=1.6, cmap="viridis")
    ax.set_xticks(range(12), range(1, 13))
    ax.set_yticks(range(8), "ABCDEFGH")
    ax.set_title(column)
fig.colorbar(im, ax=axes, label="OD600");
""")

md(r"""
The left panel is what the reader wrote down: the outer ring is bright whatever
is in it. The right panel is what the plate was actually trying to say.

## Stage 2: a surface on the three that matter

Five of the eight are out. Glucose, yeast extract and phosphate get a
**Box-Behnken design** {cite:p}`BoxBehnken1960` -- 15 runs, three levels each, no
corner of the cube (which here would mean the most concentrated medium of all,
often the one that precipitates or inhibits). The ranges move *outwards*, because
the screen found both strong components still climbing at their high setting.
""")

code("""
ranges = {"glucose": (10.0, 40.0), "yeast_ext": (4.0, 14.0), "K2HPO4": (1.0, 5.0)}
rsm = box_behnken_design(ranges, center_points=3, seed=5)

rsm_layout = plate_layout(
    rsm.rows, wells=96, replicates=5,
    controls={"uninoculated": 4, "reference": 4}, seed=2,
)
rsm_data = rsm_layout.with_response(read_plate(rsm_layout), name="OD600")
rsm_fit = plate_analysis(rsm_data, response="OD600", model="quadratic")
print(rsm_fit.anova)
""")

md(r"""
The row and column terms are significant, as they should be on a real plate, and
the well-to-well SD the fit reports is the honest replicate noise with position
removed. Now the question a surface is for: where is the best medium, and is it
anywhere near where we looked?
""")

code("""
terms = {c["term"]: c["estimate"] for c in rsm_fit.coefficients}
terms["Intercept"] = 0.0
quad = quadratic_from_fit(terms, ["glucose", "yeast_ext", "K2HPO4"])
canonical = canonical_analysis(quad["estimates"])
print(canonical.summary())

centre = {k: (lo + hi) / 2 for k, (lo, hi) in ranges.items()}
half = {k: (hi - lo) / 2 for k, (lo, hi) in ranges.items()}
for name, x in zip(ranges, canonical.stationary_point):
    real = centre[name] + x * half[name]
    inside = "inside" if abs(x) <= 1 else "OUTSIDE the explored range"
    print(f"  {name:>10}: {real:5.1f} g/L  ({inside})")
""")

md(r"""
All three eigenvalues are negative, so the surface really does have a maximum
rather than a saddle or a ridge. But it sits at a coded distance of 2.1 from the
centre, with glucose and yeast extract both past the faces of the design. The
model is extrapolating, and a quadratic extrapolates confidently and badly: the
true carbon response is a saturation, which no parabola knows about.

So the result of this plate is not a recommended medium. It is a direction, and
the next plate centres on 40 g/L glucose and 14 g/L yeast extract and asks
whether the climb continues. That is the normal rhythm of media work -- push
until something saturates or turns over, and only then polish -- and it is worth
saying plainly because a response surface will always hand back a stationary
point, inside the region or not.

## What this costs at the bench

Three plates, give or take: one screen, one surface, one confirmation of the
chosen medium against the house reference with enough replicates to quote a
difference. Against the one-factor-at-a-time alternative -- eight components,
three levels, a plate each -- it is a fifth of the work, and unlike OFAT it
cannot be fooled by the interaction between carbon and nitrogen, which is the one
every medium has.

A few practical notes that the numbers above assume:

* **Fill the outer ring with medium even if you do not read it.** `plate_layout`
  can leave it out of the design entirely with `exclude="edge"`; a sacrificial
  ring of buffer costs 36 wells and removes the largest position effect at
  source, which is cheaper than correcting for it if you have the wells to spare.
* **Randomize once and keep the file.** `layout.to_csv(...)` is the pipetting
  map and `layout.save(...)` keeps the assignment until the readings arrive,
  which can be days later. Re-deriving "which well was which" from memory is how
  plate campaigns are lost.
* **Keep the controls as counts, not fixed wells.** A reference confined to
  column 1 shares column 1's bias, and then it is not a reference.
* **Watch the replicate noise, not the R-squared.** The well-to-well SD printed
  by `plate_analysis` is what limits the smallest difference worth chasing; here
  it is about 0.037 OD, so a 0.05 OD improvement needs several wells to call.
""")

nb = {
    "cells": C,
    "metadata": {"language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path("docs/notebooks/media-optimization.ipynb")
out.write_text(json.dumps(nb, indent=1) + "\n")
print(f"wrote {out} with {len(C)} cells")
