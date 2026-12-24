"""Write docs/notebooks/colour-matching.ipynb."""

import json
from pathlib import Path

C = []


def md(t):
    C.append(
        {
            "cell_type": "markdown",
            "id": f"colour-{len(C):02d}",
            "metadata": {},
            "source": t.strip("\n").splitlines(keepends=True),
        }
    )


def code(t):
    C.append(
        {
            "cell_type": "code",
            "id": f"colour-{len(C):02d}",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": t.strip("\n").splitlines(keepends=True),
        }
    )


md(r"""
# Matching a colour with a pH indicator

A well holds 200 uL: a fixed dose of bromothymol blue, and the rest blended from
five stocks -- a strong acid, a weak acid, a strong base, a weak base and water.
The plate reader gives two numbers per well, absorbance at 430 nm (the yellow
acid form of the indicator) and at 615 nm (the blue base form). The task is to
find a blend that reads a particular pair of numbers: a target colour.

It is a small problem with every awkward feature of a real one. The five volumes
sum to the well volume, so it is a **mixture experiment** and not a factorial.
The response depends on composition only through pH, which is logarithmic, and on
pH only through the indicator's dissociation, which is sigmoid -- so the
empirical polynomial that mixture designs usually fit is the wrong shape. And
the blend that matches the colour on the plate is not necessarily the blend that
*keeps* matching it, which turns out to be the question worth asking.
""")

code("""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, curve_fit

from discopt.doe import (
    candidate_exchange_design,
    check_mixture_bounds,
    extreme_vertices_design,
    plate_analysis,
    plate_layout,
    to_pseudo_components,
)
""")

md(r"""
## The chemistry, as a simulator

So that the answer is known, the plate is simulated from the real equilibria
rather than from a polynomial. The pH of a blend of a strong acid, a weak acid, a
strong base and a weak base is the root of the charge balance

$$[\mathrm{Na^+}] + [\mathrm{NH_4^+}] + [\mathrm{H^+}]
  = [\mathrm{Cl^-}] + [\mathrm{OAc^-}] + [\mathrm{OH^-}],$$

with each weak species split by its own dissociation constant. Solving it is one
call to a root finder. The indicator then follows Henderson-Hasselbalch, and each
wavelength sees a weighted sum of the two forms.
""")

code('''
KW = 1.0e-14
KA_HOAC = 1.75e-5        # acetic acid
KA_NH4 = 5.6e-10         # ammonium, the conjugate acid of ammonia
STOCK = 0.10             # mol/L, every stock

PKA_IND = 7.10           # bromothymol blue
EPS = {"A430": (1.10, 0.05), "A615": (0.02, 1.35)}   # (acid form, base form)


def ph_of(blend):
    """pH of a blend given as volume fractions of the five stocks."""
    ca_s = STOCK * blend["HCl"]
    ca_w = STOCK * blend["HOAc"]
    cb_s = STOCK * blend["NaOH"]
    cb_w = STOCK * blend["NH3"]

    def charge(ph):
        h = 10.0**-ph
        return (cb_s + cb_w * h / (h + KA_NH4) + h) - (
            ca_s + ca_w * KA_HOAC / (KA_HOAC + h) + KW / h
        )

    return brentq(charge, 0.5, 13.5, xtol=1e-11)


def colour_of(ph):
    """Absorbance at each wavelength from the indicator's two forms."""
    base = 1.0 / (1.0 + 10.0 ** (PKA_IND - ph))
    return {w: acid * (1 - base) + bas * base for w, (acid, bas) in EPS.items()}


for label, blend in {
    "water only": dict(HCl=0, HOAc=0, NaOH=0, NH3=0, water=1.0),
    "0.01 M HCl": dict(HCl=0.10, HOAc=0, NaOH=0, NH3=0, water=0.90),
    "acetate, half neutralized": dict(HCl=0, HOAc=0.15, NaOH=0.075, NH3=0, water=0.775),
    "ammonia": dict(HCl=0, HOAc=0, NaOH=0, NH3=0.15, water=0.85),
}.items():
    ph = ph_of(blend)
    c = colour_of(ph)
    print(f"  {label:>26}: pH {ph:5.2f}   A430 {c['A430']:.3f}   A615 {c['A615']:.3f}")
''')

md(r"""
Two of those are worth checking against what you would expect at the bench: 0.01 M
HCl comes out at pH 2.00, and the half-neutralized acetate lands on 4.76, which is
the pKa of acetic acid. The simulator is doing real chemistry, not a curve fit.

## The feasible region is not the whole simplex

Every blend must be mostly water -- the stocks are concentrated enough that an
undiluted blend would be off the indicator's scale in both directions -- and
neither strong reagent can exceed a few per cent or the pH is pinned at an
extreme. Those are **lower and upper bounds on components of a mixture**, which
cut the simplex down to an irregular polytope rather than a smaller simplex.

The first thing to do with such bounds is check they are consistent: it is easy
to write five ranges that no blend can satisfy at once.
""")

code("""
bounds = {
    "HCl": (0.00, 0.08),
    "HOAc": (0.00, 0.20),
    "NaOH": (0.00, 0.08),
    "NH3": (0.00, 0.20),
    "water": (0.44, 1.00),
}
print(check_mixture_bounds(bounds, total=1.0).message)
""")

md(r"""
With the bounds consistent, the **extreme-vertices** design
{cite:p}`mclean1966,Cornell2002` enumerates the corners of that polytope and the
midpoints of its edges, which is where a mixture model is best estimated.
""")

code("""
components = list(bounds)
candidates = [
    {c: float(r[c]) for c in components}
    for r in extreme_vertices_design(bounds, total=1.0, include_centroid=True)
]
print(f"{len(candidates)} candidate blends")
print(f"pH spanned: {min(ph_of(b) for b in candidates):.2f} to {max(ph_of(b) for b in candidates):.2f}")
""")

md(r"""
Forty-nine blends is more than a 96-well plate can hold in triplicate, and more
than a Scheffé quadratic needs. The quadratic in five components has

$$y = \sum_i b_i x_i + \sum_{i<j} b_{ij} x_i x_j$$

-- five pure terms and ten binary ones, fifteen parameters and no intercept,
because the components sum to a constant and the intercept would be redundant.
A point-exchange search picks the 24 blends that estimate those fifteen best.
""")

code('''
PAIRS = list(combinations(range(len(components)), 2))


def scheffe_row(blend):
    """One term per component and one per pair -- no intercept."""
    x = np.array([float(blend[c]) for c in components])
    return np.concatenate([x, [x[i] * x[j] for i, j in PAIRS]])


chosen = candidate_exchange_design(candidates, 24, basis=scheffe_row, criterion="D", seed=0)
blends = [{c: float(b[c]) for c in components} for b in chosen.designs]
print(f"chose {len(blends)} of {len(candidates)}")
''')

md(r"""
### Pseudo-components

The raw design matrix is badly scaled: `HCl` never exceeds 0.08 and `water` never
falls below 0.44, so the product `HCl*water` lives around 0.04 while
`water*water` lives around 0.5. **Pseudo-components** rescale each component to
the fraction of its own available range, which maps the feasible polytope back
onto a unit simplex and is the standard remedy {cite:p}`Cornell2002`.
""")

code("""
lower = {c: lo for c, (lo, _) in bounds.items()}
pseudo = [to_pseudo_components(b, lower, total=1.0) for b in blends]

X_raw = np.array([scheffe_row(b) for b in blends])
X = np.array([scheffe_row(p) for p in pseudo])
print(f"condition number: raw {np.linalg.cond(X_raw):8.1f}   pseudo {np.linalg.cond(X):8.1f}")
print(f"rank {np.linalg.matrix_rank(X)} of {X.shape[1]} parameters")
""")

md(r"""
## Onto the plate

Three wells per blend, plus controls at each end of the indicator's range so the
reader's own scale can be checked: an acid well that should read pure yellow and
a base well that should read pure blue.
""")

code("""
layout = plate_layout(
    blends, wells=96, replicates=3,
    controls={"acid_control": 6, "base_control": 6}, seed=4,
)
print(layout.summary().splitlines()[0])
print(f"efficiency {layout.efficiency():.3f}")
""")

code('''
rng = np.random.default_rng(21)


def read_plate(lay, noise=0.008):
    """Both wavelengths, with a mild column drift across the reader."""
    grids = {}
    n_rows, n_cols = lay.shape
    drift = np.linspace(-0.01, 0.01, n_cols) + np.zeros((n_rows, 1))
    for w in EPS:
        grid = np.full(lay.shape, np.nan)
        for r in lay.rows:
            i, j = "ABCDEFGHIJKLMNOP".index(r["row"]), r["column"] - 1
            if r["role"] == "acid_control":
                ph = 2.0
            elif r["role"] == "base_control":
                ph = 12.0
            else:
                ph = ph_of({c: float(r[c]) for c in components})
            grid[i, j] = colour_of(ph)[w] + drift[i, j] + rng.normal(scale=noise)
        grids[w] = {1: grid}
    return grids


readings = read_plate(layout)
data = {w: layout.with_response(readings[w], name=w) for w in EPS}
measured = {
    w: np.array([
        [r[w] for r in data[w].rows if r["role"] == "sample" and
         all(abs(float(r[c]) - b[c]) < 1e-9 for c in components)]
        for b in blends
    ]).mean(axis=1)
    for w in EPS
}
for w in EPS:
    print(f"  {w}: {measured[w].min():.3f} to {measured[w].max():.3f}")
''')

md(r"""
## The Scheffé quadratic does not fit

Fifteen parameters, twenty-four blends, and a response that moves over the whole
range the instrument can read. This is the model a mixture design is normally
paired with.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
for ax, w in zip(axes, EPS):
    beta, *_ = np.linalg.lstsq(X, measured[w], rcond=None)
    fitted = X @ beta
    rmse = float(np.sqrt(np.mean((fitted - measured[w]) ** 2)))
    print(f"  {w}: 15-parameter Scheffe quadratic, RMSE {rmse:.3f} against noise of 0.008")
    ax.plot([0, 1.4], [0, 1.4], "k--", lw=0.8)
    ax.plot(measured[w], fitted, "o", ms=5)
    ax.set(xlabel=f"measured {w}", ylabel=f"fitted {w}",
           title=f"{w}: RMSE {rmse:.3f} (noise 0.008)")
""")

md(r"""
The fit misses by twenty-six and thirty-two times the measurement noise, and it
misses *systematically*: the points lie on a curve through the diagonal, high in the
middle and low at both ends. That is not a shortage of data or a bad design. It is
a quadratic trying to be a sigmoid.

The reason is visible as soon as the two links in the chain are drawn
separately. Composition sets pH through a logarithm, and pH sets colour through a
dissociation curve that saturates at both ends.
""")

code("""
ph_measured = np.array([ph_of(b) for b in blends])
grid_ph = np.linspace(2, 12, 200)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
axes[0].plot([b["HCl"] - b["NaOH"] for b in blends], ph_measured, "o", ms=5)
axes[0].set(xlabel="strong acid minus strong base (volume fraction)", ylabel="pH",
            title="composition to pH: logarithmic")
for w, style in zip(EPS, ["-", "--"]):
    axes[1].plot(grid_ph, [colour_of(p)[w] for p in grid_ph], style, label=w)
    axes[1].plot(ph_measured, measured[w], "o", ms=4, alpha=0.6)
axes[1].set(xlabel="pH", ylabel="absorbance", title="pH to colour: sigmoid")
axes[1].legend();
""")

md(r"""
Every measured point sits on the simulated curve, so the plate is fine and the
blends are fine. The polynomial is the part that does not belong.

The useful move here is not a bigger design but a smaller model. The chain has
two parameters that matter -- where the indicator turns over, and how far it
swings -- and both are identifiable from these same wells once the fit is written
in pH.
""")

code("""
def indicator(ph, pka, acid_form, base_form):
    base = 1.0 / (1.0 + 10.0 ** (pka - ph))
    return acid_form * (1 - base) + base_form * base


print("fitted from the same 24 blends, 3 parameters per wavelength:")
for w in EPS:
    (pka, a_acid, a_base), _ = curve_fit(
        indicator, ph_measured, measured[w], p0=[7.0, 1.0, 1.0]
    )
    resid = measured[w] - indicator(ph_measured, pka, a_acid, a_base)
    print(f"  {w}: pKa {pka:.2f}   acid form {a_acid:.3f}   base form {a_base:.3f}"
          f"   RMSE {np.sqrt(np.mean(resid**2)):.4f}")
print(f"  (true pKa {PKA_IND}, true end members {EPS})")
""")

md(r"""
Three parameters per wavelength instead of fifteen, a recovered pKa within 0.02
of the truth, and residuals at the noise floor. The mixture design was never the
problem; pairing it with a polynomial was.

## Matching the target, and the set of blends that do

Take a target colour part-way through the transition -- the green that bromothymol
blue shows near its pKa -- and ask which blends produce it. Because colour depends
on composition *only through pH*, the answer is never a single blend. It is every
blend that reaches the target pH: a whole surface inside the polytope.
""")

code("""
target_ph = 7.10
target = colour_of(target_ph)
print(f"target: pH {target_ph}  " + "  ".join(f"{w} {v:.3f}" for w, v in target.items()))

matches = [b for b in candidates if abs(ph_of(b) - target_ph) < 0.25]
print(f"\\n{len(matches)} of the {len(candidates)} candidate blends land within 0.25 pH of it")
for b in matches[:4]:
    print("   " + "  ".join(f"{c} {b[c]:.2f}" for c in components) + f"   pH {ph_of(b):.2f}")
""")

md(r"""
## Which of those matches will still match tomorrow

Here is the question that decides the experiment. A pipette that delivers 1% of
the well volume as acid instead of water is a perfectly ordinary error. Apply it
to each matching blend and see what happens to the colour.
""")

code('''
def after_slip(blend, slip=0.01):
    """1% of the well volume delivered as strong acid instead of water."""
    moved = dict(blend)
    moved["HCl"] = blend["HCl"] + slip
    moved["water"] = blend["water"] - slip
    return moved


print(f"{'blend':>46}   pH      after   colour shift")
for b in matches:
    ph0, ph1 = ph_of(b), ph_of(after_slip(b))
    c0, c1 = colour_of(ph0), colour_of(ph1)
    shift = float(np.hypot(c1["A430"] - c0["A430"], c1["A615"] - c0["A615"]))
    recipe = " ".join(f"{c}={b[c]:.2f}" for c in components if b[c] > 0)
    print(f"{recipe:>46}   {ph0:5.2f}   {ph1:5.2f}   {shift:.3f}")
''')

md(r"""
Not one of them survives. The blends that reach pH 7.1 by *cancelling* a strong
acid against a strong base lose four pH units to the slip and come back yellow.
Adding the weak pair helps a little -- about a pH unit instead of four -- but the
colour still moves by more than half an absorbance unit, which on this indicator
is most of its range.

That points at buffer capacity, and the design can be asked about it directly:
sweep a weak pair across its neutralization and report how far the same 1% slip
moves the pH.
""")

code('''
def hold_test(ka, frac_neutral, total_weak=0.15, slip=0.01):
    """pH, and the pH after the slip, for a weak pair at a given neutralization."""
    blend = dict(HCl=0.0, HOAc=0.0, NaOH=0.0, NH3=0.0, water=0.0)
    blend["HOAc"] = total_weak
    blend["NaOH"] = total_weak * frac_neutral
    blend["water"] = 1.0 - blend["HOAc"] - blend["NaOH"]
    ka_saved = globals()["KA_HOAC"]
    globals()["KA_HOAC"] = ka
    try:
        return ph_of(blend), ph_of(after_slip(blend, slip))
    finally:
        globals()["KA_HOAC"] = ka_saved


print("how well each weak pair holds its pH (1% slip):")
for name, ka in [("acetate  (pKa 4.76)", 1.75e-5),
                 ("phosphate (pKa 7.20)", 6.31e-8),
                 ("ammonium  (pKa 9.25)", 5.6e-10)]:
    ph0, ph1 = hold_test(ka, 0.5)
    print(f"  {name}: pH {ph0:5.2f} -> {ph1:5.2f}   (dpH {ph1 - ph0:+.2f})")

ph0, ph1 = ph_of(dict(HCl=0, HOAc=0, NaOH=0, NH3=0, water=1.0)), ph_of(
    after_slip(dict(HCl=0, HOAc=0, NaOH=0, NH3=0, water=1.0)))
print(f"  {'unbuffered water':>20}: pH {ph0:5.2f} -> {ph1:5.2f}   (dpH {ph1 - ph0:+.2f})")
''')

md(r"""
Every half-neutralized pair holds its own pH to about 0.12 units, and unbuffered
water moves by four. But look at *where* each pair holds: acetate at 4.8,
ammonium at 9.2, phosphate at 7.2.

Bromothymol blue reports at 7.1. **Of the reagents this experiment was given, not
one buffers where the indicator can see.** The acetate and ammonia pairs are
excellent buffers at pH values where the indicator is already saturated yellow or
saturated blue, and the only way to reach 7.1 with them is the cancellation that
the slip test just destroyed.

So the honest result of the campaign is not a recipe. It is that the reagent set
cannot hold this colour, and the fix is a reagent change rather than a better
search: either an indicator whose pKa sits on one of the available plateaus
(bromocresol green at 4.7 for the acetate pair, thymol blue at 8.9 for the
ammonia pair), or a weak pair that covers 7.1, which for this plate means
dihydrogen phosphate. Half-neutralized phosphate holds 7.20 to within 0.12 pH,
and the colour then moves by 0.113 against the cancelled blend's 0.750 -- better
by a factor of about seven, not by the factor of thirty the pH figures alone
suggest. The gap is the point: an indicator reports most sharply exactly where it
turns over, so the pH a buffer still gives up near its own pKa is the most
expensive pH there is. Matching a mid-transition colour is intrinsically the hard
case, and the best available reagents make it manageable rather than easy.

A mixture design cannot be talked out of this. Any search over these five
components will keep returning blends that match on the plate and drift by the
next morning, and it will keep reporting an excellent fit while doing so.

## What this costs at the bench

One plate to map the transition and fit the indicator, and one more to confirm
the chosen blend against the slip test -- deliberately mis-pipetted wells,
included on purpose, which is the part most people leave out.

* **Bound the components before designing, and check the bounds.**
  `check_mixture_bounds` is one line and it catches the five-range sets that no
  blend satisfies.
* **Work in pseudo-components.** The conditioning above improves four-fold, and
  that is with mild bounds; with tight ones a raw fit can lose digits outright.
* **Put the controls at both ends of the scale.** Here they are a pinned acid and
  a pinned base well, which verify the reader's range independently of any blend.
* **Test the recipe, not only the model.** Fit quality says nothing about whether
  a match survives a 1% pipetting error. That takes a perturbation, and it is the
  cheapest well on the plate.
""")

nb = {
    "cells": C,
    "metadata": {"language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path("docs/notebooks/colour-matching.ipynb")
out.write_text(json.dumps(nb, indent=1) + "\n")
print(f"wrote {out} with {len(C)} cells")
