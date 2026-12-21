"""Generate docs/notebooks/doehlert-designs.ipynb.

Re-run after changing :func:`discopt.doe.doehlert_design`,
:func:`discopt.doe.shift_doehlert` or :func:`discopt.doe.add_doehlert_factor`,
then execute the notebook with
``uv run python scripts/execute_notebooks.py doehlert-designs``.
"""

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
    r"""# Doehlert Designs

A Doehlert design (a *uniform shell* design) places $k^2 + k$ runs evenly on
a sphere around a centre point {cite:p}`Doehlert1970`. With two factors the
runs form a regular hexagon; with three, a cuboctahedron. Every run is the same
distance from its nearest neighbours, so the region is covered uniformly, and
the design supports a full quadratic model with as few runs as a central
composite or Box-Behnken design, or fewer.

What sets it apart is that the runs sit on a regular lattice. When the
response surface says the optimum lies beyond the current region, the design
can be **moved** onto one of its own runs, and the new design shares several
points with the old one. A factor can also be **added** later, reusing every
run already done {cite:p}`Ferreira2004`.

`discopt.doe` provides:

- `doehlert_coded(k)`: the $k^2 + k$ shell points in coded units.
- `doehlert_design(factors, center_points=3)`: the design in natural units.
- `shift_doehlert(design, new_center)`: move the design, reusing old runs.
- `add_doehlert_factor(design, name, bounds)`: add a factor, reusing every
  old run.

## Plan

1. The coded designs for two and three factors, and their geometry.
2. A two-factor design in natural units, a simulated experiment, and a
   quadratic fit with canonical analysis.
3. Moving the design to its best run, and refitting.
4. Adding a third factor, then moving the enlarged design.
"""
)

code(
    """import itertools

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist, squareform

from discopt.doe import (
    SymbolicModel,
    add_doehlert_factor,
    canonical_analysis,
    doehlert_coded,
    doehlert_design,
    fit_least_squares,
    shift_doehlert,
    stationary_point_ci,
)

np.set_printoptions(precision=4, suppress=True)"""
)

md(
    r"""## 1. The coded designs

`doehlert_coded(k)` returns the shell without the centre point. For two factors
it is the regular hexagon $(\pm 1, 0)$, $(\pm 0.5, \pm 0.866)$; for three, the
twelve vertices of a cuboctahedron {cite:p}`Doehlert1970`:"""
)

code(
    """print("k = 2\\n", doehlert_coded(2))
print("k = 3\\n", doehlert_coded(3))"""
)

md(
    r"""The lines in the plots join the runs that are one unit apart, the nearest
neighbours:"""
)

code(
    """def unit_edges(pts):
    return [(i, j) for i, j in itertools.combinations(range(len(pts)), 2)
            if np.isclose(np.linalg.norm(pts[i] - pts[j]), 1.0)]


fig = plt.figure(figsize=(10, 4.6))
ax = fig.add_subplot(1, 2, 1)
p2 = doehlert_coded(2)
for i, j in unit_edges(p2):
    ax.plot(*p2[[i, j]].T, color="0.75", lw=0.8)
ax.plot(*p2.T, "o", color="C0")
ax.plot(0, 0, "s", color="C1")
ax.set_aspect("equal")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_title("k = 2: hexagon (square = centre)")

ax3 = fig.add_subplot(1, 2, 2, projection="3d")
p3 = doehlert_coded(3)
for i, j in unit_edges(p3):
    ax3.plot(*p3[[i, j]].T, color="0.75", lw=0.8)
ax3.scatter(*p3.T, color="C0", depthshade=False)
ax3.scatter(0, 0, 0, color="C1", marker="s", depthshade=False)
ax3.set_xlabel("$x_1$")
ax3.set_ylabel("$x_2$")
ax3.set_zlabel("$x_3$")
ax3.set_box_aspect(np.ptp(p3, axis=0), zoom=0.85)
for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
    axis.set_ticks([-1, 0, 1])
ax3.set_title(f"k = 3: cuboctahedron ({len(unit_edges(p3))} edges)")
plt.tight_layout()
plt.show()"""
)

md(
    r"""### Geometry, checked

With the centre, a $k$-factor design has $k^2 + k + 1$ distinct points. Every
shell point is at distance 1 from the centre and at distance 1 from its nearest
neighbours on the shell. The number of distinct levels per factor is 5 for the
first factor, 3 for the last, and 7 for every factor in between
{cite:p}`DoehlertKlee1972`. The table computes each of these for 2 to 6
factors:"""
)

code(
    """print(f"{'k':>2}{'points':>8}{'k^2+k+1':>9}{'radius':>16}{'nn distance':>16}  levels")
for k in range(2, 7):
    shell = doehlert_coded(k)
    pts = np.vstack([shell, np.zeros(k)])
    radius = np.linalg.norm(shell, axis=1)
    D = squareform(pdist(shell))
    np.fill_diagonal(D, np.inf)
    nn = D.min(axis=1)  # nearest shell neighbour of each shell point
    levels = [len(np.unique(pts[:, j].round(12))) for j in range(k)]
    print(f"{k:2d}{len(pts):8d}{k * k + k + 1:9d}"
          f"{radius.min():8.4f}-{radius.max():.4f}{nn.min():8.4f}-{nn.max():.4f}  {levels}")"""
)

md(
    r"""### Factor order matters

Because the factors get different numbers of levels, the order you list them in
changes the design. Put the factor you most want resolved where it gets the most
levels (the middle, once there are three or more factors) and the one that is
hardest or costliest to change last, where it gets only 3. With two factors,
listing temperature first gives it 5 levels; listing it second gives it 3:"""
)

code(
    """def levels(design):
    return {f: sorted({r[f] for r in design.rows}) for f in design.factors}


print(levels(doehlert_design({"T": (300.0, 400.0), "P": (1.0, 5.0)})))
print(levels(doehlert_design({"P": (1.0, 5.0), "T": (300.0, 400.0)})))"""
)

md(
    r"""## 2. A two-factor experiment

`doehlert_design` scales each factor to its own bounds, so the largest coded
level of each factor lands exactly on its upper bound. The circle becomes an
ellipse in natural units, and "equal distances" holds in coded units. The
default `center_points=3` gives 7 + 2 = 9 runs: one centre belongs to the
design, and two more replicates estimate pure error."""
)

code(
    """factors = {"T": (300.0, 400.0), "P": (1.0, 5.0)}
design = doehlert_design(factors, seed=0)
for r in design.rows:
    print(r)"""
)

md(
    r"""The simulated yield has its maximum at $T = 410$ K, $P = 3.8$ bar, just
outside the region the first design covers. Each run is also made at settings
that differ slightly from the planned ones, as in a real laboratory: the
recorded settings, not the planned ones, go into the fit."""
)

code(
    """CENTER = np.array([350.0, 3.0])  # coding: x = (setting - CENTER) / HALF
HALF = np.array([50.0, 2.0])
T_OPT, P_OPT = 410.0, 3.8


def true_yield(T, P):
    u1 = (T - T_OPT) / HALF[0]
    u2 = (P - P_OPT) / HALF[1]
    return 85 - 6 * u1**2 - 4 * u2**2 + 2 * u1 * u2


rng = np.random.default_rng(7)


def run(planned):
    \"\"\"Make one run: the recorded settings deviate a little from the plan.\"\"\"
    T = planned["T"] + rng.normal(0, 0.5)
    P = planned["P"] + rng.normal(0, 0.02)
    y = true_yield(T, P) + rng.normal(0, 0.3)
    return {"T": round(T, 1), "P": round(P, 2), "yield": round(float(y), 3)}


measured = [run(r) for r in design.rows]  # measured[i] is the run of design.rows[i]
for m in measured:
    print(f"T={m['T']:6.1f}  P={m['P']:5.2f}  yield={m['yield']:6.2f}")"""
)

md(
    r"""Fit the full quadratic in coded units with `fit_least_squares`, then
locate and classify its stationary point with `canonical_analysis`, the
classical second step of response-surface work {cite:p}`Box1951,Myers2016`:"""
)

code(
    """model = SymbolicModel(
    source="b0 + b1*x1 + b2*x2 + b11*x1**2 + b22*x2**2 + b12*x1*x2",
    parameter_names=("b0", "b1", "b2", "b11", "b22", "b12"),
    input_names=("x1", "x2"),
    response_name="yield",
)


def coded_rows(rows):
    return [{"x1": (m["T"] - CENTER[0]) / HALF[0], "x2": (m["P"] - CENTER[1]) / HALF[1],
             "yield": m["yield"]} for m in rows]


fit = fit_least_squares(model, coded_rows(measured))
print("estimates:", {k: round(v, 3) for k, v in fit["estimates"].items()})
print("residual degrees of freedom:", fit["degrees_of_freedom"])

ca = canonical_analysis(fit)
print(f"nature: {ca.nature}, eigenvalues {ca.eigenvalues}")
print(f"stationary point (coded) {ca.stationary_point}, "
      f"{ca.distance:.2f} coded units from the centre")
print("stationary point (natural):", CENTER + HALF * ca.stationary_point)"""
)

md(
    r"""The surface is a maximum, but its stationary point is more than one coded
unit from the centre, outside every run of the design. A quadratic is not to be
trusted that far out. The next step is to move the design toward it."""
)

md(
    r"""## 3. Moving the design

`shift_doehlert(design, new_center)` moves the design so that `new_center`
becomes its centre. The new centre must be a point of the design's lattice,
which every run is, so the usual choice is the best run. A recorded row can be
passed as it is: settings within a quarter of a level step of a lattice point
snap onto it (here the best run was made at $T = 399.6$ rather than 400)
{cite:p}`Ferreira2004`."""
)

code(
    """best = int(np.argmax([m["yield"] for m in measured]))
print("best run:", measured[best], "planned as", {f: design.rows[best][f] for f in factors})

shift = shift_doehlert(design, measured[best], seed=1)
print(f"centre {shift.center}, offset {shift.offset}")
print(f"{len(shift.new_runs)} new runs, {len(shift.reused_runs)} reused, "
      f"left out (indices into design.rows): {shift.left_out}")
for r in shift.design.rows:
    print(r)"""
)

md(
    r"""A one-step move shares $2k = 4$ distinct points with the old design: the
old centre, the new centre (the best run), and the two runs next to both. That
leaves 3 new shell runs. On top of those, the new design asks for
`center_points=3` replicates at its centre. The best run counts as one, so two
more are new: 5 new runs in all. The two extra replicates of the *old* centre
are carried too, because they are points of the new design and a measured run
is never dropped. The three runs on the far side of the old design are
`left_out`.

With `center_points=1` only the 3 shell runs are new:"""
)

code(
    """one = shift_doehlert(design, measured[best], center_points=1, seed=1)
print(f"center_points=1: {len(one.new_runs)} new, {len(one.reused_runs)} reused")"""
)

md(
    r"""The step sizes do not change, so the moved design runs past the old
bounds. That is the point of the move, but if a factor has a hard limit, pass
`limits=` and the call refuses a design whose new runs break it:"""
)

code(
    """try:
    shift_doehlert(design, measured[best], limits={"T": (300.0, 420.0)})
except ValueError as e:
    print("ValueError:", e)"""
)

md(
    r"""### Refitting with the measured settings

A reused row of `shift.design` holds the *lattice* point, not the settings the
run was made at (the reused best run is listed at $T = 400$, $P = 3$). Its
`source` is the index of the row in the previous design, so the recorded
settings and response come from `measured[source]`. Only the new runs need to
be made:"""
)

code(
    """new_measured = iter([run(r) for r in shift.new_runs])  # in shift.new_runs order
shifted_data = [
    measured[r["source"]] if r["reused"] else next(new_measured)
    for r in shift.design.rows
]
print(f"{len(shifted_data)} runs in the moved design, "
      f"{sum(r['reused'] for r in shift.design.rows)} of them from the first design")

fit2 = fit_least_squares(model, coded_rows(shifted_data))
ca2 = canonical_analysis(fit2)
ci = stationary_point_ci(fit2, center=CENTER, half_range=HALF)
print(f"nature: {ca2.nature}")
print(f"stationary point: T = {ci.natural_point[0]:.1f} "
      f"[{ci.natural_lower[0]:.1f}, {ci.natural_upper[0]:.1f}], "
      f"P = {ci.natural_point[1]:.2f} [{ci.natural_lower[1]:.2f}, {ci.natural_upper[1]:.2f}]")
print(f"true maximum:     T = {T_OPT:.1f}, P = {P_OPT:.2f}")"""
)

md(
    r"""The `new_runs` come in randomized run order, and the rows of
`shift.design` list the new runs first in that same order, so pairing them as
above is safe. The stationary point now lies inside the moved design, and
`stationary_point_ci` gives a delta-method interval on its location.

The plot shows both designs over the true yield surface:"""
)

code(
    """TT, PP = np.meshgrid(np.linspace(280, 470, 200), np.linspace(0, 6, 200))
fig, ax = plt.subplots(figsize=(6.5, 4.2))
cs = ax.contour(TT, PP, true_yield(TT, PP), levels=12, colors="0.7", linewidths=0.8)
ax.clabel(cs, fontsize=7)
old = np.array([[r["T"], r["P"]] for r in design.rows])
new = np.array([[r["T"], r["P"]] for r in shift.design.rows if not r["reused"]])
reused = np.array([[r["T"], r["P"]] for r in shift.design.rows if r["reused"]])
ax.plot(*old.T, "o", mfc="none", color="C0", ms=9, label="first design")
ax.plot(*reused.T, "o", color="C0", ms=5, label="reused")
ax.plot(*new.T, "^", color="C1", ms=8, label="new runs")
ax.plot(*ci.natural_point, "*", color="C3", ms=12, label="fitted optimum")
ax.set_xlabel("T (K)")
ax.set_ylabel("P (bar)")
ax.legend(loc="lower left", fontsize=8)
plt.show()"""
)

md(
    r"""## 4. Adding a factor

A $k$-factor Doehlert design is the slice of the $(k+1)$-factor design in which
the new factor sits at its centre {cite:p}`Ferreira2004`. So if the first
design was run with a flow rate held at 1.0 mL/min, `add_doehlert_factor` turns
it into a three-factor design that reuses every run and adds $2(k + 1) = 6$ new
ones. The new factor goes last and gets 3 levels; the old last factor, `P`,
goes from 3 levels to 7."""
)

code(
    """added = add_doehlert_factor(design, "flow", (0.5, 1.5), seed=2)
print(f"{len(added.new_runs)} new runs, {len(added.reused_runs)} reused, "
      f"left out: {added.left_out}")
print(levels(added.design))"""
)

md(
    r"""The result is exactly the three-factor design you would have built from
the start with the same bounds. Compare the sets of distinct points:"""
)

code(
    """def point_set(d):
    return {tuple(round(float(r[f]), 9) for f in d.factors) for r in d.rows}


fresh = doehlert_design({"T": (300.0, 400.0), "P": (1.0, 5.0), "flow": (0.5, 1.5)})
print("same points as a fresh 3-factor design:", point_set(added.design) == point_set(fresh))
print("distinct points:", len(point_set(fresh)), "= 3^2 + 3 + 1")"""
)

md(
    r"""The enlarged design can be moved like any other. In practice the new
centre would be the best run; to show the bookkeeping, take the first reused
shell run. A one-step move again shares $2k = 6$ distinct points with the
previous design. The old centre's three replicates are all carried, so the
reused rows outnumber the shared points:"""
)

code(
    """target = next(r for r in added.design.rows if r["reused"] and not r["is_center"])
chained = shift_doehlert(added.design, target, seed=3)
shared = {tuple(r[f] for f in chained.design.factors)
          for r in chained.design.rows if r["reused"]}
print("new centre:", chained.center)
print(f"{len(chained.new_runs)} new runs, {len(chained.reused_runs)} reused rows, "
      f"{len(shared)} distinct shared points")"""
)

md(
    r"""## Summary

- `doehlert_design` gives $k^2 + k + 1$ distinct points, evenly spaced on a
  sphere in coded units, with 5, 7, ..., 7, 3 levels in factor order. List the
  factors accordingly.
- Fit a quadratic and run `canonical_analysis`. If the optimum lies outside
  the design, `shift_doehlert` moves the design onto its best run and reuses
  $2k$ shell points plus any centre replicates that still belong.
- `add_doehlert_factor` adds a factor and reuses every run.
- Reused rows hold lattice coordinates; fit with the settings each run was
  actually made at, found through `source`.
- From the command line, `discopt doe new doehlert`, `discopt doe shift` and
  `discopt doe add-factor` do the same on a workbook ({doc}`doe_cli`).

## References

- {cite:t}`Doehlert1970` — uniform shell designs.
- {cite:t}`DoehlertKlee1972` — the level counts and level reduction.
- {cite:t}`Ferreira2004` — the Doehlert matrix in practice: moving the design
  and adding factors.
- {cite:t}`Box1951`, {cite:t}`Myers2016` — response-surface methodology and
  canonical analysis.
"""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

out = Path(__file__).resolve().parent.parent / "docs" / "notebooks" / "doehlert-designs.ipynb"
nbf.write(nb, out)
print(f"wrote {out}")
