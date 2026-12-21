"""Generate docs/notebooks/uniform-designs.ipynb.

Re-run after changing :func:`discopt.doe.uniform_design` or
:func:`discopt.doe.design_discrepancy`, then execute the notebook with
``uv run python scripts/execute_notebooks.py uniform-designs``.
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
    r"""# Uniform Designs

A **uniform design** {cite:p}`fang1980,wang1981,fang2000,fang2018` spreads $n$ runs over the
factor box as evenly as possible, measured by a *discrepancy*: how far the
fraction of runs in each sub-box is from that sub-box's share of the volume.
Two things set it apart from a Latin hypercube:

- **Each factor takes only a few levels.** A uniform design $U(n; q^k)$ is
  *U-type*: each of the $k$ factors takes $q$ equally spaced values, each one
  used $n / q$ times. That fits experiments where a factor can only be set to a
  handful of values (oven set points, standard catalyst loadings, a dosing pump
  with fixed steps), but where you still want the runs to cover the space
  rather than sit on a factorial grid.
- **Discrepancy is minimized directly**, over the whole box and every
  lower-dimensional projection of it, for the exact $n$ you will run. A Sobol
  sequence keeps discrepancy low too, but as a sequence that can be extended;
  a uniform design is optimized for one fixed size.

The usual justification {cite:p}`fang2000` is robustness: if you do not trust
any particular model form, spreading the runs evenly limits how badly any
smooth model can be misled by where you happened to put them.

`discopt.doe` provides:

| Call | Does |
| --- | --- |
| `uniform_design(factors, n, levels=q)` | builds $U(n; q^k)$; `levels` must divide `n` (default `n`) |
| `uniform_design(..., discrepancy=...)` | `"centered"` (default), `"wrap-around"` or `"mixture"` |
| `design_discrepancy(design, method=...)` | the squared discrepancy of any design (smaller is more uniform) |

Construction: good-lattice-point designs {cite:p}`fang1994` (including the
leave-one-out variant) and a few random balanced designs are scored, and the
best is improved by threshold accepting over within-column swaps
{cite:p}`fang2000`, which keep each column balanced. Each swap's effect on the
discrepancy is updated in $O(n)$ operations {cite:p}`jin2005`.

## Plan

1. Build a two-factor uniform design and look at it next to a random design
   with the same levels.
2. Compare discrepancies with random balanced designs and Latin hypercubes.
3. Choose between the three discrepancies.
4. Check the robustness claim: fit a quadratic to a response that is not
   quadratic.
5. Build the design from the CLI.
"""
)

code(
    """import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"

import matplotlib.pyplot as plt
import numpy as np

from discopt.doe import design_discrepancy, latin_hypercube_design, uniform_design


def random_u_type(n, q, k, rng):
    \"\"\"A random balanced design: each column a shuffle of the q levels, n/q times each.\"\"\"
    levels = (2 * np.arange(q) + 1) / (2 * q)
    base = np.repeat(np.arange(q), n // q)
    return levels[np.column_stack([rng.permutation(base) for _ in range(k)])]"""
)

md(
    r"""## 1. Twelve runs, four levels each

Temperature can be set to four values between 60 and 100 °C, and catalyst
loading to four values between 0.5 and 2.5 wt%. The levels sit at the centres
of four equal intervals, $(2l - 1)/(2q)$ on the unit scale, as in the published
uniform-design tables."""
)

code(
    """factors = {"T": (60.0, 100.0), "cat": (0.5, 2.5)}
ud = uniform_design(factors, 12, levels=4, seed=0)

print("T levels:  ", sorted({r["T"] for r in ud.rows}))
print("cat levels:", sorted({r["cat"] for r in ud.rows}))
for r in ud.rows[:4]:
    print(r)"""
)

code(
    """# A typical random design with the same levels: the median-discrepancy one of 200.
rng = np.random.default_rng(3)
pool = sorted((random_u_type(12, 4, 2, rng) for _ in range(200)), key=design_discrepancy)
rand = pool[len(pool) // 2]

fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
for ax, (name, u) in zip(
    axes, [("uniform design", ud.to_unit_matrix()), ("typical random balanced design", rand)]
):
    ax.scatter(*u.T, s=60, zorder=3)
    for g in np.linspace(0, 1, 5):
        ax.axvline(g, color="0.85", lw=0.8)
        ax.axhline(g, color="0.85", lw=0.8)
    ax.set_title(f"{name}\\nCD = {design_discrepancy(u):.4f}")
    ax.set_xlabel("T (scaled)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
axes[0].set_ylabel("catalyst (scaled)")
plt.tight_layout()
plt.show()"""
)

md(
    r"""Both designs use each level of each factor exactly three times, so
their one-factor projections are identical. They differ only in how the levels
are paired up. On the right is a *typical* random pairing, the one with the
median discrepancy out of 200. Fewer markers are visible because some of its
runs are exact repeats of others (with 16 grid cells and 12 runs that is easy to
do by chance), which leaves larger regions empty. Some random pairings do nearly as well as the uniform design; the
point of the search is that you get one of those every time instead of
gambling."""
)

md(
    r"""## 2. How much more uniform?

Compare the centred discrepancy of uniform designs with 200 random balanced
designs on the same levels, and with discrepancy-optimized Latin hypercubes
(which are free to use $n$ levels per factor), for three factors."""
)

code(
    """k = 3
f3 = {f"x{i}": (0.0, 1.0) for i in range(k)}
rng = np.random.default_rng(0)

print(f"{'n':>3}{'q':>4}{'uniform':>10}{'random best':>13}{'random median':>15}{'LHS':>9}")
for n, q in [(12, 12), (12, 4), (20, 5), (24, 6)]:
    u = design_discrepancy(uniform_design(f3, n, levels=q, seed=0))
    r = [design_discrepancy(random_u_type(n, q, k, rng)) for _ in range(200)]
    lhs = np.mean([design_discrepancy(latin_hypercube_design(f3, n, seed=s)) for s in range(5)])
    print(f"{n:>3}{q:>4}{u:>10.4f}{min(r):>13.4f}{np.median(r):>15.4f}{lhs:>9.4f}")"""
)

md(
    r"""The uniform design beats the best of 200 random balanced designs every
time. With one level per run ($q = n$) it also beats a discrepancy-optimized
Latin hypercube. With fewer levels it cannot: a coarse grid is less uniform
than a continuous design however the runs are arranged, and that is the price
of restricting the factors to $q$ values. Choose $q$ from what the equipment
allows, not from the table.

The search is not guaranteed to find the global optimum, but on a problem small
enough to enumerate (8 runs, 4 levels, 2 factors: 2520 designs) it finds it
from each seed the test suite tries."""
)

md(
    r"""## 3. Which discrepancy?

Each discrepancy weighs the box differently {cite:p}`hickernell1998,zhou2013`:

- **centred** ($CD$): measures every projection, and does not change if a
  factor is reflected about its midpoint. The classical default.
- **wrap-around** ($WD$): treats the box as a torus, so the edges are not
  special; it does not change if a factor is shifted cyclically.
- **mixture** ($MD$): combines the two and avoids blind spots of each (the
  centred discrepancy, for example, can favour designs that crowd the
  centre). It is the current recommendation of the uniform-design literature.

Build one design for each and score all three on all three measures."""
)

code(
    """f4 = {f"x{i}": (0.0, 1.0) for i in range(4)}
methods = ["centered", "wrap-around", "mixture"]
built = {m: uniform_design(f4, 20, levels=5, discrepancy=m, seed=0) for m in methods}

print(f"{'built for':<14}" + "".join(f"{m:>13}" for m in methods))
for m, d in built.items():
    print(f"{m:<14}" + "".join(f"{design_discrepancy(d, method=s):>13.5f}" for s in methods))"""
)

md(
    r"""Each design is best, or tied for best, on the measure it was built
for. Read each column on its own: the three measures are on different scales.
The differences between the designs are small next to the gap from a random
design (section 2), so the choice of discrepancy matters much less than using
a uniform design at all."""
)

md(
    r"""## 4. Robustness to the wrong model

The argument for a uniform design is that it does not bet on a model. To test
that, take a response that is *not* quadratic in three factors,

$$
y = e^{-1.5[(x_1 - 0.7)^2 + (x_2 - 0.3)^2]}\,(1 + 0.5 \sin 3x_3) + 0.3\,x_1 x_3,
$$

fit a full quadratic (10 coefficients) to 20 runs at 5 levels per factor, and
measure the prediction error over the whole box. Do the same for 300 random
balanced designs with the same levels."""
)

code(
    """def response(X):
    return np.exp(-1.5 * ((X[:, 0] - 0.7) ** 2 + (X[:, 1] - 0.3) ** 2)) * (
        1 + 0.5 * np.sin(3 * X[:, 2])
    ) + 0.3 * X[:, 0] * X[:, 2]


def quadratic_basis(X):
    k = X.shape[1]
    cols = [np.ones(len(X))] + [X[:, i] for i in range(k)]
    cols += [X[:, i] * X[:, j] for i in range(k) for j in range(i, k)]
    return np.column_stack(cols)


test = np.random.default_rng(5).random((5000, 3))


def prediction_rmse(X):
    coef = np.linalg.lstsq(quadratic_basis(X), response(X), rcond=None)[0]
    return np.sqrt(np.mean((quadratic_basis(test) @ coef - response(test)) ** 2))


n, q = 20, 5
ud_err = [prediction_rmse(uniform_design(f3, n, levels=q, seed=s).to_unit_matrix()) for s in range(5)]

rng = np.random.default_rng(1)
rand_err = []
while len(rand_err) < 300:
    X = random_u_type(n, q, 3, rng)
    if np.linalg.matrix_rank(quadratic_basis(X)) == 10:  # skip the rare singular ones
        rand_err.append(prediction_rmse(X))
rand_err = np.array(rand_err)

print("uniform designs (5 seeds):", np.round(ud_err, 4))
print(f"random designs: median {np.median(rand_err):.4f}, "
      f"90th percentile {np.percentile(rand_err, 90):.4f}")
for s, e in enumerate(ud_err):
    print(f"  seed {s}: better than {np.mean(rand_err > e):.0%} of random designs")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(rand_err, bins=40, color="0.7", label="random balanced designs")
for i, e in enumerate(ud_err):
    ax.axvline(e, color="tab:blue", lw=1.5, label="uniform designs" if i == 0 else None)
ax.set_xlabel("RMSE of the fitted quadratic over the box")
ax.set_ylabel("designs")
ax.legend()
plt.tight_layout()
plt.show()"""
)

md(
    r"""Most of the uniform designs land in the good tail of the random
designs: they fit the wrong model better than most random arrangements of the
same levels, because no region of the box is left empty. Not every one does.
Two designs with nearly the same discrepancy can still differ in how well they
suit one particular response, and here one seed comes out no better than a
typical random design. Discrepancy is a proxy for "no bad surprises", not a
guarantee for every response; what it buys reliably is that you avoid the bad
tail on the right of the histogram.

This is the honest size of the effect. With only a few more runs than
coefficients (try $n = 12$, $q = 4$) any 12-run design is a fragile basis for a
10-coefficient model, and the comparison becomes noisy. A uniform design is a
good default for *where* to put a fixed number of runs, not a substitute for
having enough of them. If you are sure of the model, a D-optimal design for it
(`optimal_experiment`, or the `linear` and `response-surface` templates) is
better still."""
)

md(
    r"""## 5. From the command line

```bash
discopt doe new uniform -o ud.xlsx \\
    --input T:60:100 --input cat:0.5:2.5 --input t:10:60 \\
    --n 20 --n-levels 5 --discrepancy mixture
discopt doe status ud.xlsx
# ... fill in the response column ...
discopt doe fit ud.xlsx          # the workbook's basis, linear unless --basis quadratic
```

`--n-levels` must divide `--n`; leaving it out gives one level per run. The
cell below runs the first command and checks the balance."""
)

code(
    """from collections import Counter

from discopt.doe.workbook import Workbook

discopt = Path(sys.executable).with_name("discopt")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "ud.xlsx"
    cmd = [
        str(discopt), "doe", "new", "uniform", "-o", str(path),
        "--input", "T:60:100", "--input", "cat:0.5:2.5", "--input", "t:10:60",
        "--n", "20", "--n-levels", "5", "--discrepancy", "mixture", "--seed", "1",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    wb = Workbook.open(path)
    runs = wb.all_runs()
    print(wb.template_name(), wb.template_args())
    print("T levels and counts:", sorted(Counter(r["T"] for r in runs).items()))"""
)

md(
    r"""## Summary

- Use a uniform design when the factors can only take a few values and you
  want even coverage without committing to a model. `uniform_design(factors,
  n, levels=q)` builds it; `q` must divide `n`.
- It beats random balanced designs on uniformity and, in the example above, on
  the prediction error of a misspecified model.
- `discrepancy="mixture"` is the modern recommendation; the default
  `"centered"` matches most published tables. The choice matters less than
  the design itself.
- With continuous factors, a Latin hypercube or a MaxPro design
  ({doc}`maxpro-designs`) is usually the better space-filling choice; for a
  design you will extend run by run, use a Sobol sequence
  (`quasi_random_design`)."""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

out = Path(__file__).resolve().parent.parent / "docs" / "notebooks" / "uniform-designs.ipynb"
nbf.write(nb, out)
print(f"wrote {out}")
