"""Generate docs/notebooks/maxpro-designs.ipynb.

Re-run after changing :func:`discopt.doe.maxpro_design` or the MaxPro option of
:func:`discopt.doe.latin_hypercube_design`, then execute the notebook with
``uv run python scripts/execute_notebooks.py maxpro-designs``.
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
    r"""# Maximum Projection (MaxPro) Designs

A space-filling design is what you run when you do not yet have a model: the
first batch for a surrogate, a map of a region before deciding where to look
closely. The usual recipe is a Latin hypercube made *maximin*, so that the two
closest runs are as far apart as possible {cite:p}`morris1995`.

Maximin has a blind spot. It measures distance in the full $k$-dimensional
space, and two runs can be far apart there while sharing nearly the same value
of one factor. In most real experiments only a few of the factors you vary turn
out to matter ("effect sparsity"). If only temperature and pressure matter, the
design that counts is its **projection** onto those two factors, and a maximin
design can have near-duplicate runs in that projection.

The **maximum projection** criterion {cite:p}`joseph2015` fixes this. It
minimizes

$$
\psi(D) = \Bigl(\binom{n}{2}^{-1} \sum_{i<j}
          \prod_{l=1}^{k} \frac{1}{(x_{il} - x_{jl})^2}\Bigr)^{1/k}
$$

on the unit cube. The product blows up when two runs nearly agree in *any*
single factor, so the design has to keep runs apart in every projection at
once: every single factor, every pair, every subset.

`discopt.doe` provides:

| Call | Design |
| --- | --- |
| `maxpro_design(factors, n)` | MaxPro design, polished continuously (the default) |
| `maxpro_design(factors, n, latin=True)` | MaxPro Latin hypercube: one run per stratum per factor |
| `latin_hypercube_design(factors, n, optimize="maxpro")` | the same MaxPro Latin hypercube |
| `maxpro_criterion(design)` | $\psi(D)$ of any design (smaller is better) |
| `space_filling_metrics(design)["maxpro"]` | the same number, next to the other metrics |

## Plan

1. Build a maximin Latin hypercube and two MaxPro designs for five factors and
   compare their metrics.
2. Look at the projections onto two factors, which is where they differ.
3. Measure that over every pair of factors.
4. Build the same designs from the CLI.
"""
)

code(
    """import itertools
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"

import matplotlib.pyplot as plt
import numpy as np

from discopt.doe import (
    latin_hypercube_design,
    maxpro_criterion,
    maxpro_design,
    space_filling_metrics,
)"""
)

md(
    r"""## 1. Three designs, five factors, 20 runs

The factors are in natural units; every metric is computed after scaling each
factor to $[0, 1]$, which the designs do for you."""
)

code(
    """factors = {
    "T": (300.0, 400.0),  # K
    "P": (1.0, 5.0),  # bar
    "flow": (0.1, 2.0),  # mL/min
    "ratio": (0.5, 3.0),
    "t": (10.0, 60.0),  # min
}
n = 20

designs = {
    "maximin LHS": latin_hypercube_design(factors, n, optimize="maximin", seed=1),
    "MaxPro LHS": maxpro_design(factors, n, latin=True, seed=1),
    "MaxPro": maxpro_design(factors, n, seed=1),
}

print(f"{'design':<14}{'min dist':>10}{'phi_p':>9}{'CD':>9}{'MaxPro':>9}")
for name, d in designs.items():
    m = d.metrics()
    print(
        f"{name:<14}{m['min_distance']:>10.3f}{m['phi_p']:>9.2f}"
        f"{m['centered_discrepancy']:>9.4f}{m['maxpro']:>9.2f}"
    )"""
)

md(
    r"""Each design wins on the criterion it was built for. The maximin
Latin hypercube has the largest minimum distance in the full five-dimensional
space. The MaxPro designs have a much smaller $\psi$, and they pay for it with
some of that full-space distance: optimizing for every projection is not free.

The continuous MaxPro design, free to leave the Latin strata, has the smallest
$\psi$ but the largest centred discrepancy. It pushes runs toward the faces of
the box, so it is less *uniform* in the discrepancy sense even though it is
better spread in the projections. Which number matters depends on what you
will do with the runs, which is why `space_filling_metrics` reports them
all."""
)

md(
    r"""## 2. What the projections look like

Suppose only two of the five factors matter. The design you have effectively
run is its projection onto those two, and you do not know in advance which pair
it will be. So for each design, look at its **worst** two-factor projection,
the pair of factors in which its two closest runs are closest. The red lines
join each run to its nearest neighbour in that projection."""
)

code(
    """def worst_projection(design):
    u = design.to_unit_matrix()
    best = None
    for a, b in itertools.combinations(range(u.shape[1]), 2):
        d = space_filling_metrics(u[:, [a, b]])["min_distance"]
        if best is None or d < best[0]:
            best = (d, a, b)
    return best


fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
for ax, (name, d) in zip(axes, designs.items()):
    dmin, a, b = worst_projection(d)
    u = d.to_unit_matrix()[:, [a, b]]
    dist = np.linalg.norm(u[:, None] - u[None], axis=2)
    np.fill_diagonal(dist, np.inf)
    for i, j in enumerate(dist.argmin(axis=1)):
        ax.plot(*u[[i, j]].T, color="tab:red", lw=1, alpha=0.6)
    ax.scatter(*u.T, s=30, zorder=3)
    ax.set_title(f"{name}: worst pair ({d.factors[a]}, {d.factors[b]})\\nclosest runs {dmin:.3f} apart")
    ax.set_xlabel(f"{d.factors[a]} (scaled)")
    ax.set_ylabel(f"{d.factors[b]} (scaled)")
    ax.set_aspect("equal")
plt.tight_layout()
plt.show()"""
)

md(
    r"""In its worst projection the maximin design has runs that are nearly
the same experiment once the other three factors are ignored; if that pair of
factors is the one that matters, those runs mostly tell you the same thing
twice. The MaxPro designs' worst projections are noticeably better. One design
and one seed prove little, so the next section repeats the comparison."""
)

md(
    r"""## 3. Every pair of factors, several seeds

With five factors there are ten pairs. Collect the closest pair of runs in
every two-factor projection, for five random seeds of each design."""
)

code(
    """def pairwise_min_distances(design):
    u = design.to_unit_matrix()
    out = []
    for a, b in itertools.combinations(range(u.shape[1]), 2):
        out.append(space_filling_metrics(u[:, [a, b]])["min_distance"])
    return np.array(out)


makers = {
    "maximin LHS": lambda s: latin_hypercube_design(factors, n, optimize="maximin", seed=s),
    "MaxPro LHS": lambda s: maxpro_design(factors, n, latin=True, seed=s),
    "MaxPro": lambda s: maxpro_design(factors, n, seed=s),
}
seeds = range(5)
results = {
    name: np.concatenate([pairwise_min_distances(make(s)) for s in seeds])
    for name, make in makers.items()
}

for name, vals in results.items():
    print(f"{name:<12} worst pair {vals.min():.3f}   mean {vals.mean():.3f}")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.boxplot(list(results.values()), tick_labels=list(results))
ax.set_ylabel("closest pair of runs\\nin a 2-factor projection")
ax.set_title(f"{len(seeds)} seeds x 10 factor pairs, n = {n}")
plt.tight_layout()
plt.show()"""
)

md(
    r"""Both MaxPro designs keep runs further apart in the two-factor
projections, and the difference is largest in the worst projection, the one
you would regret: the maximin design's closest pair there is about a third
of the MaxPro designs'.

That is a statement about the geometry, which is what the criterion
guarantees. Whether it buys a more accurate surrogate depends on the response:
with many runs per factor or a smooth response every reasonable space-filling
design does about as well. The case for MaxPro is strongest when you expect
only some factors to matter and want the design to stay useful whichever they
are, which is the usual situation for a Gaussian-process surrogate with a
separate length scale per factor {cite:p}`joseph2015`."""
)

md(
    r"""### Single-factor projections

In one dimension a Latin hypercube is already perfect: one run per stratum. The
continuous MaxPro design gives that up a little and pushes some runs toward the
edges of the range, where a surrogate otherwise extrapolates. Use
`latin=True` (or `latin_hypercube_design(..., optimize="maxpro")`) when you
want the stratification exactly."""
)

code(
    """fig, axes = plt.subplots(len(designs), 1, figsize=(8, 3), sharex=True)
for ax, (name, d) in zip(axes, designs.items()):
    u = d.to_unit_matrix()[:, 0]
    ax.plot(u, np.zeros_like(u), "|", markersize=18)
    for edge in np.linspace(0, 1, n + 1):
        ax.axvline(edge, color="0.85", lw=0.5, zorder=0)
    ax.set_yticks([])
    ax.set_ylabel(name, rotation=0, ha="right", va="center")
axes[-1].set_xlabel("T (scaled); grey lines are the Latin strata")
plt.tight_layout()
plt.show()"""
)

md(
    r"""## 4. From the command line

`discopt doe new maxpro` writes the design into a workbook like every other
template, and `--latin` keeps the Latin structure. A Latin hypercube can also
be made MaxPro with `--optimize maxpro`. The workbook records a regression
basis (`linear` by default) so `discopt doe fit` and `discopt doe extend` work
on it once you have filled in the responses.

```bash
discopt doe new maxpro -o maxpro.xlsx \\
    --input T:300:400 --input P:1:5 --input flow:0.1:2 --n 12
discopt doe new latin-hypercube -o lhs.xlsx \\
    --input T:300:400 --input P:1:5 --input flow:0.1:2 --n 12 --optimize maxpro
```

The cell below runs the first command and reads the design back."""
)

code(
    """from discopt.doe.workbook import Workbook

discopt = Path(sys.executable).with_name("discopt")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "maxpro.xlsx"
    cmd = [
        str(discopt), "doe", "new", "maxpro", "-o", str(path),
        "--input", "T:300:400", "--input", "P:1:5", "--input", "flow:0.1:2",
        "--n", "12", "--seed", "3",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    wb = Workbook.open(path)
    runs = wb.all_runs()
    print(wb.template_name(), wb.template_args())
    x = np.array([[r["T"], r["P"], r["flow"]] for r in runs])
    print(f"{len(runs)} runs; MaxPro criterion "
          f"{maxpro_criterion(x, bounds=[(300, 400), (1, 5), (0.1, 2)]):.2f}")"""
)

md(
    r"""## Summary

- Use a MaxPro design when you expect only some of the factors to matter and
  do not know which. It keeps runs apart in every projection, where a maximin
  design only does so in the full space.
- `maxpro_design(factors, n)` is the default; `latin=True` keeps one run per
  stratum per factor.
- Compare any designs with `space_filling_metrics`, which now reports the
  MaxPro criterion next to the minimum distance, $\phi_p$ and centred
  discrepancy.
- For a design that can be extended run by run, use a Sobol sequence
  (`quasi_random_design`); for factors that can only take a few values, a
  uniform design ({doc}`uniform-designs`)."""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

out = Path(__file__).resolve().parent.parent / "docs" / "notebooks" / "maxpro-designs.ipynb"
nbf.write(nb, out)
print(f"wrote {out}")
