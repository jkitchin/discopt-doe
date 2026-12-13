"""Generate docs/notebooks/categorical-descriptors.ipynb from this script.

Run with ``python scripts/build_descriptor_optimization_notebook.py``, then
execute it with ``python scripts/execute_notebooks.py categorical-descriptors``.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text))


md(
    r"""# Choosing a Solvent: Categorical Factors with Descriptors

Catalysts, ligands, solvents and additives are choices, not dials. An optimizer
has no way to know that ethanol is more like methanol than like hexane unless
you tell it. This notebook shows how to tell it, with the `descriptors=` argument
of `optimize_round`, and what you gain or lose by doing so.

The idea comes from **Gryffin** {cite:p}`hase2021-gryffin`, a Bayesian optimizer
for categorical variables that uses physicochemical descriptors to decide which
options are alike. The last section compares the two packages.

You will see:

1. how plain categorical factors are handled, and what that cannot do;
2. how descriptors let the surrogate rank solvents nobody has tried;
3. how many experiments that saves, including when the descriptors are useless;
4. how this relates to Gryffin.
"""
)

code(
    """import os
os.environ["JAX_PLATFORMS"] = "cpu"

import tempfile
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from discopt.doe import optimize_round
from discopt.doe.workbook import InputSpec, Workbook

# With few, unreplicated runs the GP reports that it cannot estimate the noise.
# That is expected here and would be repeated on every round.
warnings.filterwarnings("ignore", category=UserWarning)
"""
)

md(
    r"""## The problem

We want the solvent and temperature that maximize a yield. There are 15 solvents
and 5 temperatures, so 75 possible experiments.

Each solvent is described by three numbers: its dielectric constant, its dipole
moment (debye), and the Reichardt polarity $E_T(30)$ (kcal/mol). The values are
rounded handbook values, good enough to say which solvents are alike; look up
proper ones for real work."""
)

code(
    """#            dielectric  dipole  ET(30)
SOLVENTS = {
    "hexane":       [1.9,  0.0, 31.0],
    "toluene":      [2.4,  0.4, 33.9],
    "dioxane":      [2.2,  0.5, 36.0],
    "THF":          [7.6,  1.8, 37.4],
    "EtOAc":        [6.0,  1.8, 38.1],
    "chloroform":   [4.8,  1.0, 39.1],
    "DCM":          [8.9,  1.6, 40.7],
    "acetone":      [20.7, 2.9, 42.2],
    "DMF":          [36.7, 3.8, 43.2],
    "DMSO":         [46.7, 4.0, 45.1],
    "acetonitrile": [37.5, 3.9, 45.6],
    "2-propanol":   [19.9, 1.6, 48.4],
    "ethanol":      [24.5, 1.7, 51.9],
    "methanol":     [32.7, 1.7, 55.4],
    "water":        [78.4, 1.9, 63.1],
}
TEMPERATURES = [40.0, 55.0, 70.0, 85.0, 100.0]
CANDIDATES = [{"solvent": s, "T": t} for s in SOLVENTS for t in TEMPERATURES]
"""
)

md(
    r"""The yield is **simulated**, so that we know the right answer. It favours
medium-polarity solvents and a temperature near 85, and each solvent also gets an
offset of its own (standard deviation 4) that no descriptor explains. Real
solvents are like that too."""
)

code(
    """_offset = dict(zip(SOLVENTS, np.random.default_rng(3).normal(0.0, 4.0, len(SOLVENTS))))


def simulated_yield(solvent, T):
    polarity = SOLVENTS[solvent][2]
    smooth = 80.0 * np.exp(-(((polarity - 45.0) / 8.0) ** 2) - ((T - 83.0) / 35.0) ** 2)
    return float(np.clip(smooth + _offset[solvent], 0.0, 100.0))


best = max(CANDIDATES, key=lambda d: simulated_yield(**d))
print("best experiment:", best, f"-> {simulated_yield(**best):.1f} %")
"""
)

md(
    """## One round, with and without descriptors

Suppose five solvents have been tried at 70 °C. `new_campaign` writes those runs
to a workbook; `record` fills in the simulated yields, the part you would do by
hand after running the experiments."""
)

code(
    """workdir = Path(tempfile.mkdtemp())


def record(wb, run_ids, designs):
    \"\"\"Fill in the measured yield of each run.\"\"\"
    sheet = wb._wb["runs"]
    column = [c.value for c in sheet[1]].index("yield") + 1
    values = dict(zip(run_ids, (simulated_yield(**d) for d in designs)))
    for row in sheet.iter_rows(min_row=2):
        if row[0].value in values:
            sheet.cell(row=row[0].row, column=column, value=values[row[0].value])
    wb.save()


def new_campaign(name, designs):
    Workbook.create(
        workdir / f"{name}.xlsx",
        template=None,
        template_args={},
        # The levels of a categorical factor are text; its bounds are unused.
        input_specs=[InputSpec("solvent", 0.0, 1.0), InputSpec("T", 40.0, 100.0)],
        criterion="custom",
        measurement_error=1.0,
        seed=0,
        response_name="yield",
    )
    wb = Workbook.open(workdir / f"{name}.xlsx")
    record(wb, wb.append_runs(0, designs), designs)
    return wb


tried = ["hexane", "dioxane", "DCM", "ethanol", "water"]
start = [{"solvent": s, "T": 70.0} for s in tried]
for d in start:
    print(f"{d['solvent']:10} {simulated_yield(**d):5.1f} %")
"""
)

md(
    """Now ask for four experiments, first treating the solvents as bare names, then
with their descriptors. `candidates=` restricts the search to our 75 experiments."""
)

code(
    """def ask(wb, **kwargs):
    return optimize_round(wb, criterion="maximize", candidates=CANDIDATES, seed=0, **kwargs)


names_only = ask(new_campaign("names", start), batch_size=4, categorical={"solvent": list(SOLVENTS)})
described = ask(new_campaign("described", start), batch_size=4, descriptors={"solvent": SOLVENTS})

for label, result in [("names only", names_only), ("with descriptors", described)]:
    print(label)
    for d in result.next_designs:
        print(f"   {d['solvent']:13} {d['T']:5.0f} C   (would give {simulated_yield(**d):.0f} %)")
"""
)

md(
    r"""With names only, every solvent is equally different from every other (a *one-hot*
encoding), so the ten untried solvents all get the same prediction and the choice
among them is arbitrary. With descriptors the surrogate can see which untried
solvents resemble the ones that worked.

A `descriptors` table also declares the factor as categorical, so `categorical=`
is not needed for it. The values can be named instead of positional
(`{"THF": {"dielectric": 7.6, "dipole": 1.8}, ...}`), and units do not matter,
because each descriptor is standardized.

## How many experiments does it save?

One round proves little, so repeat the whole search from several random starts and
count the experiments needed to measure the best one. We also test a third case,
**shuffled descriptors**: the same numbers assigned to the wrong solvents. That is
the worst case, where the descriptors have nothing to do with the response."""
)

code(
    """def campaign(name, seed, **kwargs):
    \"\"\"Number of experiments until the best one has been measured.\"\"\"
    rng = np.random.default_rng(seed)
    designs = [CANDIDATES[i] for i in rng.choice(len(CANDIDATES), 4, replace=False)]
    wb = new_campaign(f"{name}-{seed}", designs)
    n = len(designs)
    while best not in designs:
        result = ask(wb, **kwargs)
        designs = result.next_designs
        record(wb, result.new_run_ids, designs)
        n += len(designs)
    return n


def shuffled(seed):
    order = np.random.default_rng(1000 + seed).permutation(len(SOLVENTS))
    values = list(SOLVENTS.values())
    return {s: values[i] for s, i in zip(SOLVENTS, order)}


SEEDS = range(10)
counts = {
    "descriptors": [campaign("d", s, descriptors={"solvent": SOLVENTS}) for s in SEEDS],
    "names only": [campaign("n", s, categorical={"solvent": list(SOLVENTS)}) for s in SEEDS],
    "shuffled descriptors": [
        campaign("s", s, descriptors={"solvent": shuffled(s)}) for s in SEEDS
    ],
}
for label, c in counts.items():
    print(f"{label:21} mean {np.mean(c):5.1f}   range {min(c)}-{max(c)}")
print(f"{'random order':21} mean {(len(CANDIDATES) + 1) / 2:5.1f}   (expected)")
"""
)

code(
    """fig, ax = plt.subplots(figsize=(7, 2.6))
for y, (label, c) in enumerate(counts.items()):
    jitter = np.linspace(-0.14, 0.14, len(c))
    ax.scatter(c, y + jitter, s=45, color="#257de0", edgecolor="white", linewidth=1.2, zorder=3)
    ax.plot([np.mean(c)] * 2, [y - 0.3, y + 0.3], color="#0b0b0b", lw=2, zorder=4)
ax.axvline((len(CANDIDATES) + 1) / 2, color="#8a8984", ls="--", lw=1)
ax.text((len(CANDIDATES) + 1) / 2, -0.6, " random order", color="#52514e", va="center")
ax.set_yticks(range(len(counts)), list(counts))
ax.set_ylim(len(counts) - 0.5, -0.85)
ax.set_xlim(0, None)
ax.set_xlabel("experiments until the best one is measured")
ax.grid(axis="x", color="#e1e0d9", lw=0.8)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
plt.tight_layout()
plt.show()
"""
)

md(
    r"""Each dot is one campaign and the black bar is the mean. Here descriptors roughly
halve the number of experiments. Shuffled descriptors do no harm compared with
names only. With ten campaigns, the difference between those two rows is well within
the scatter.

## Why bad descriptors do little harm

By default the surrogate sees the descriptors *and* one indicator column per
solvent. Two solvents with similar descriptors start out alike, but the data can
still pull them apart. `level_effects=False` removes the indicators, so a solvent can
only be what its descriptors say it is.

`benchmarks/gryffin_comparison` measures what that costs, on 441 candidates with a
linear response and a descriptor of known correlation with it. The numbers are the
mean percentage of candidates measured before reaching the optimum (20 seeds):

* names only: 7.0
* descriptors, default:
  * correlation 1.0: 1.5
  * correlation 0.8: 3.9
  * correlation 0.5: 6.3
  * correlation 0.0: 8.0
* descriptors with `level_effects=False`:
  * correlation 1.0: 1.4
  * correlation 0.8: 9.3
  * correlation 0.5: 17.6
  * correlation 0.0: 28.4

So keep the default unless you know that the descriptors explain the response almost
completely.

## No repeated experiments

`optimize_round` does not propose a run that is already in the workbook, whether it
is finished, failed or still pending. That matters with a finite list of candidates:
a surrogate that allows for measurement noise can otherwise ask for the best run so
far over and over. In the same benchmark, allowing repeats meant that 49 of 60
names-only campaigns had not found the optimum after 150 runs.

Pass `allow_repeats=True` if you *want* replicates chosen for you. When no new
candidate is left, `optimize_round` raises a `ValueError`: you have run everything."""
)

md(
    r"""## Comparison with Gryffin

{cite:t}`hase2021-gryffin` introduced three ways to treat categorical options. Two
have a counterpart here:

* *naive*, all options equally different: `categorical=`;
* *static*, distances between options taken from descriptors: `descriptors=`;
* *dynamic*, where the optimizer learns new combinations of the descriptors as data
  come in: **not available here**. The Gaussian process can weight each descriptor
  you supply, but not combine them.

The surrogates differ. Gryffin builds a kernel density estimate with a Bayesian
neural network; `optimize_round` uses a Gaussian process by default.

The paper finds that static descriptors beat the naive mode when their correlation
with the response is at least 0.8 and are comparable below that, and the benchmark
above shows the same pattern. Dynamic Gryffin gains from descriptors with a
correlation as low as 0.1, so **consider Gryffin when you have many descriptors and
suspect that only some combination of them matters**. It also ranks several
objectives in order of importance, with tolerances, where `objectives=` here maps the
trade-off instead.

We did not run Gryffin itself: our benchmark follows the descriptions in the paper,
and its claims are quoted from there. `benchmarks/gryffin_comparison/REPORT.md` has
the details.

## Practical advice

* **Use a few descriptors with a plausible link to the response.** Two to five is
  usually enough; every extra one is another length-scale to learn.
* **Describe every level.** Missing values are refused, not imputed.
* **No numbers to hand?** Use `categorical=`. It is a sound default.
* **Use `candidates=`** to list the experiments you can actually run, such as the
  temperatures your block can hold or the combinations that are safe.
* `categorical=` and `descriptors=` are arguments of the Python function. The
  command `discopt doe optimize` does not take them yet."""
)

nb["cells"] = cells

dest = Path("docs/notebooks/categorical-descriptors.ipynb")
with dest.open("w") as f:
    nbf.write(nb, f)
print(f"wrote {dest} with {len(cells)} cells")
