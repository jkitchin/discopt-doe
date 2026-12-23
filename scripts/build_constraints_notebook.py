"""Generate docs/notebooks/designing-with-constraints.ipynb from this script.

Run with ``uv run python scripts/build_constraints_notebook.py``, then execute it
with ``uv run python scripts/execute_notebooks.py designing-with-constraints``.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(
    r"""
# Designing with constraints

The settings an experiment may use are rarely just a range per factor. A run may
not cost more than so much, a liquid has to be viscous enough to measure, two
reagents must never meet. This notebook designs experiments under such limits.
The kinds are:

- `Limit`: a known function of the **settings**, such as a cost.
- `ResponseLimit`: a **response**, such as a viscosity, which the model predicts
  or an earlier run measured.
- `NotTogether`: factors of which at most **one** may be present in a run.
- `AbsentOr`, `PresentCount`, `IfThen`: a factor that is absent or within a range, how many
  factors a run may contain, and requirements that hold only under a condition.
- `Steps`: a factor that takes only certain values.
- Rules on the runs of a batch together, such as `HardToChange` and `MaxChange`: runs that
  share a setup, the order of the runs, how many recipes there are.
- `AvoidFailures`: keep away from settings where runs failed.

They are data, not code, so a workbook can store them, the command line takes them
as text, and the result can say which of them restrict each run.
"""
)

md(
    r"""
## The system

Two thickeners, $A$ and $B$, raise the viscosity of a solution:

$$\eta = \eta_0 \, e^{a A + b B}$$

We want $\eta_0$, $a$ and $b$. Thickener $B$ is the stronger and the more
expensive one, and the two form a gel when they are combined.
"""
)

code(
    r"""
import matplotlib.pyplot as plt
import numpy as np
import discopt.modeling as dm
import pandas as pd
from discopt.estimate import Experiment, ExperimentModel

from discopt.doe import (
    AbsentOr,
    AvoidFailures,
    HardToChange,
    IfThen,
    Limit,
    MaxChange,
    NotTogether,
    PresentCount,
    ResponseLimit,
    Steps,
    after_runs,
    batch_optimal_experiment,
)
from discopt.doe.linear_design import linear_batch_design
from discopt.doe.symbolic import SymbolicModel, fit_least_squares


class Thickeners(Experiment):
    def create_model(self, **kwargs):
        m = dm.Model("thickeners")
        eta0 = m.continuous("eta0", lb=1, ub=100)
        a = m.continuous("a", lb=0, ub=1)
        b = m.continuous("b", lb=0, ub=2)
        A = m.continuous("A", lb=0, ub=10)
        B = m.continuous("B", lb=0, ub=5)
        return ExperimentModel(
            model=m,
            unknown_parameters={"eta0": eta0, "a": a, "b": b},
            design_inputs={"A": A, "B": B},
            responses={"viscosity": eta0 * dm.exp(a * A + b * B)},
            measurement_error={"viscosity": 4.0},
        )


experiment = Thickeners()
bounds = {"A": (0.0, 10.0), "B": (0.0, 5.0)}
theta = {"eta0": 20.0, "a": 0.25, "b": 0.5}

# The same formula in symbolic form, for quick predictions and the fit below.
model = SymbolicModel(
    "eta0 * exp(a*A + b*B)", ("eta0", "a", "b"), ("A", "B"), "viscosity", measurement_error=4.0
)


def table(batch):
    df = pd.DataFrame(batch.designs)
    df["cost"] = 3 * df.A + 12 * df.B
    df["viscosity"] = [model.predict(theta, d) for d in batch.designs]
    df.index = range(1, len(df) + 1)
    return df.round(2)


free = batch_optimal_experiment(experiment, theta, bounds, n_experiments=6, seed=0)
table(free)
"""
)

md(
    r"""
Without constraints the design does what D-optimality asks for: large amounts, and
both thickeners in the same run. None of the runs with both can be made.

## A cost, and two things that must not meet
"""
)

code(
    r"""
cost = Limit("3*A + 12*B", upper=50, name="cost")
no_gel = NotTogether("A", "B")

batch = batch_optimal_experiment(
    experiment, theta, bounds, n_experiments=6, constraints=[cost, no_gel], seed=0
)
table(batch)
"""
)

md(
    r"""
Every run now has at most one thickener, and the one left out is *exactly* zero.
Some runs use $A$ and others $B$: a search that treated $A B = 0$ as an ordinary
equation would get stuck with the factor it started with, so each allowed
combination is searched separately and the best run is kept.

If traces are harmless, say how much: `NotTogether("A", "B", tol=0.1)`.

The result says what restricts each run:
"""
)

code(
    r"""
for i, active in enumerate(batch.active_constraints, start=1):
    print(i, active)
"""
)

md(
    r"""
An active constraint is worth questioning, because relaxing it would improve the
design. A constraint that is never active costs nothing. What do these two cost in
total? Compare the standard errors the two designs promise. The unconstrained ones
are out of reach, but they are the yardstick.
"""
)

code(
    r"""
def std_errors(designs):
    return np.sqrt(np.diag(np.linalg.inv(model.fim(theta, designs))))


cheaper = batch_optimal_experiment(
    experiment,
    theta,
    bounds,
    n_experiments=6,
    constraints=[Limit("3*A + 12*B", upper=30, name="cost"), no_gel],
    seed=0,
)
pd.DataFrame(
    {
        "no constraints": std_errors(free.designs),
        "cost <= 50, no gel": std_errors(batch.designs),
        "cost <= 30, no gel": std_errors(cheaper.designs),
    },
    index=model.parameter_names,
).round(4)
"""
)

md(
    r"""
## A limit on a response

Above a viscosity of 120 the solution is hard to pump. That is a limit on what comes
*out* of a run, so it uses the model:
"""
)

code(
    r"""
pumpable = ResponseLimit("viscosity", upper=120)

first = batch_optimal_experiment(
    experiment, theta, bounds, n_experiments=6, constraints=[cost, no_gel, pumpable], seed=0
)
table(first)
"""
)

md(
    r"""
The prediction is only as good as the parameters behind it. Here it is a guess, so
the design keeps to a limit on *guessed* viscosities. Suppose the solvent is really
thicker and $\eta_0$ is 24, not 20:
"""
)

code(
    r"""
truth = {"eta0": 24.0, "a": 0.25, "b": 0.5}
rng = np.random.default_rng(1)

measured = [model.predict(truth, d) + rng.normal(0, 4.0) for d in first.designs]
[round(v, 1) for v in measured]
"""
)

md(
    r"""
Several runs came out well above 120. Now there are data, so fit them and design the
next runs with a margin. `confidence=0.95` keeps a run only if the *predicted*
viscosity is below 120 with 95 % confidence, given how well the data so far determine
the parameters. That information is `prior_fim`.
"""
)

code(
    r"""
rows = [{**d, "viscosity": y} for d, y in zip(first.designs, measured)]
fit = fit_least_squares(model, rows, theta, sigma="declared")
estimate, information = fit["estimates"], fit["fim"]
print({k: round(v, 3) for k, v in estimate.items()})

rows = []
for confidence in (None, 0.95, 0.999):
    nxt = batch_optimal_experiment(
        experiment,
        estimate,
        bounds,
        n_experiments=3,
        prior_fim=information,
        constraints=[cost, no_gel, ResponseLimit("viscosity", upper=120, confidence=confidence)],
        seed=0,
    )
    rows.append(
        {
            "confidence": confidence or "none",
            "highest predicted": max(model.predict(estimate, d) for d in nxt.designs),
            "highest true": max(model.predict(truth, d) for d in nxt.designs),
        }
    )
pd.DataFrame(rows).round(1)
"""
)

md(
    r"""
The margin is not a fixed safety factor. It is wide where the model is unsure and it
shrinks as data come in. Three things to know about it:

- It covers the uncertainty of the *parameters*, to first order. The scatter of a
  single measurement is not included, and neither is a wrong model.
- It is per run and per side of the limit, not for the whole batch at once.
- It needs data that identify every parameter. Without them, leave `confidence` out.

The first two can be changed. `whole_batch=True` asks that all runs of the batch are below
the limit at once, and `measured=True` that the measured values are, noise included:
"""
)

code(
    r"""
rows = []
for label, options in {
    "true value, each run": {},
    "true value, whole batch": {"whole_batch": True},
    "measured value, whole batch": {"whole_batch": True, "measured": True},
}.items():
    limit = ResponseLimit("viscosity", upper=120, confidence=0.95, **options)
    nxt = batch_optimal_experiment(
        experiment,
        estimate,
        bounds,
        n_experiments=3,
        prior_fim=information,
        constraints=[cost, no_gel, limit],
        seed=0,
    )
    highest = max(model.predict(estimate, d) for d in nxt.designs)
    rows.append({"0.95 for the": label, "highest predicted": highest})
print("\n".join(nxt.batch_constraints))
pd.DataFrame(rows).round(1)
"""
)

md(
    r"""
For a model in time (`ODEExperiment`), `throughout=True` keeps the limit during the whole
run up to its last sample, not only when a sample is taken.

No confidence of any kind protects against a **wrong model**. If crossing the limit is
dangerous, the margin has to come from elsewhere.

## A limit on the whole batch

Some budgets are for all the runs together. With 30 units of $A$ and 6 units of $B$
in the cupboard:
"""
)

code(
    r"""
stock = [
    Limit("A", upper=30, name="stock of A", over="batch"),
    Limit("B", upper=6, name="stock of B", over="batch"),
]
batch = batch_optimal_experiment(
    experiment, theta, bounds, n_experiments=6, constraints=[cost, no_gel, *stock], seed=0
)
print("\n".join(batch.batch_constraints))
table(batch)
"""
)

md(
    r"""
The total counts the runs designed in this call. For a budget that earlier runs have
already drawn on, write `over="campaign"` and take those runs off with `after_runs`. The
command line does this by itself, with the runs in the workbook:
"""
)

code(
    r"""
budget = Limit("A", upper=50, name="A for the campaign", over="campaign")
left = after_runs(budget, batch.designs)
print(left[0])
"""
)

md(
    r"""
## Which factors a run contains

`NotTogether` is one rule about presence. Three others are common. A dose below what the
balance can weigh is useless, so $A$ is either left out or at least 2. And a third
additive $C$ needs $B$ to dissolve:
"""
)

code(
    r"""
three = linear_batch_design(
    "linear",
    6,
    parameter_names=["b0", "b_A", "b_B", "b_C"],
    input_names=["A", "B", "C"],
    design_bounds={"A": (0, 10), "B": (0, 5), "C": (0, 5)},
    constraints=[
        AbsentOr("A", 2, 10),
        IfThen("C present", "B present", present_from=1),
        PresentCount("A", "B", "C", at_most=2),
    ],
    seed=0,
)
for run in three.designs:
    print({k: round(v, 2) for k, v in run.items()})
"""
)

md(
    r"""
`present_from=1` is needed because the rule can *ask* for $B$. Otherwise a trace of $B$
would satisfy it.

## An oven that is slow to change

Now a coating is cured at temperature $T$ with a catalyst loading $x$. The oven is set in
steps of 10 °C and takes half a day to settle, so eight samples have to share four
settings, and each setting may differ from the one before by at most 60 °C:
"""
)

code(
    r"""
oven = [
    Steps("T", 10),
    HardToChange("T", setups=4, variance_ratio=1),
    MaxChange("T", 60),
]
cure = linear_batch_design(
    "linear",
    8,
    parameter_names=["b0", "b_T", "b_x"],
    input_names=["T", "x"],
    design_bounds={"T": (100, 200), "x": (0, 1)},
    constraints=oven,
    seed=0,
)
plan = pd.DataFrame(cure.designs, index=range(1, 9)).round(2)
plan.insert(0, "setup", cure.setups)
print("\n".join(cure.batch_constraints))
plan
"""
)

md(
    r"""
The table is in the order to make the samples. Setups 3 and 4 are at the same
temperature on purpose: the oven is set anew in between, which shows how well a setting
repeats. The samples of one setup share whatever went
wrong with that setting of the oven, so for the effect of $T$ they count for less than
eight separate runs would. `variance_ratio` states how large that shared error is: the variance
between setups over the variance between samples of one setup. A workbook keeps the setups
in a column `setup`, and `discopt doe fit` estimates the ratio once there are enough of them.

Randomizing the run order normally protects against a slow drift. Here the order is
restricted, and the last line of the report says what a drift could still do.

## Runs that failed

Suppose the coating cracked in the two samples that were cured hot with much catalyst. They
have no number to fit, but the next design should keep away from there:
"""
)

code(
    r"""
fine = [{"T": 100, "x": 0}, {"T": 100, "x": 1}, {"T": 150, "x": 0.5}, {"T": 200, "x": 0}]
cracked = [{"T": 200, "x": 1}, {"T": 180, "x": 0.9}]
careful = linear_batch_design(
    "linear",
    4,
    parameter_names=["b0", "b_T", "b_x"],
    input_names=["T", "x"],
    design_bounds={"T": (100, 200), "x": (0, 1)},
    constraints=[AvoidFailures(fine, cracked)],
    seed=0,
)
pd.DataFrame(careful.designs, index=range(1, 5)).round(2)
"""
)

md(
    r"""
The rule guesses the chance of success from six yes/no outcomes, so it is rough. With a workbook,
`discopt doe extend runs.xlsx --failed 5 6` does the same.

## When the constraints cannot all hold

Nothing is relaxed silently. If no run satisfies the constraints, the error names
the ones that conflict, not the whole list:
"""
)

code(
    r"""
try:
    batch_optimal_experiment(
        experiment,
        theta,
        bounds,
        n_experiments=2,
        constraints=[cost, no_gel, Limit("A + B", lower=11, name="solids")],
    )
except ValueError as e:
    print(e)
"""
)

md(
    r"""
## Optimizing under constraints

To find the *best* settings there may be no model at all. `optimize_round` takes the
same constraints. A `ResponseLimit` then names a **measured column** of the workbook.
A second surrogate learns that column. Proposals are weighted by the probability that
they meet the limit, and one that would probably break it is left out.

Here is a coating whose gloss we want to maximize, with a viscosity that must stay
below 90 to be sprayable. Neither function is known to the optimizer.
"""
)

code(
    r"""
import tempfile
import warnings
from pathlib import Path

from discopt.doe import optimize_round
from discopt.doe.cli import NewParams, do_new
from discopt.doe.workbook import Workbook


def lab(run):
    A, B = float(run["A"]), float(run["B"])
    return {
        "gloss": 60 + 6 * A - 0.3 * A**2 + 14 * B - 1.5 * B**2,
        "viscosity": model.predict(truth, {"A": A, "B": B}),
    }


path = Path(tempfile.mkdtemp()) / "coating.xlsx"
rules = ["3*A + 12*B <= 50", "not together: A, B", "viscosity <= 90"]
new = do_new(
    NewParams(
        output=path,
        n=6,
        inputs=[("A", 0, 10), ("B", 0, 5)],
        response_name="gloss",
        measurement_error=0.0,
        criterion="active-learning",
        seed=0,
        n_starts=1,
        template="optimize",
        extra_columns=["viscosity"],
        constraints=rules,
    )
)
print(new["warnings"][0])
"""
)

md(
    r"""
The constraints are written as text here, the form the command line uses. The first
runs keep to the cost and never combine $A$ and $B$, but nobody knows their viscosity
yet. The rounds that follow learn it:
"""
)

code(
    r"""
from discopt.doe import parse_constraint

constraints = [parse_constraint(r, responses=["viscosity"]) for r in rules]


def measure():
    wb = Workbook.open(path)
    results = {run["run_id"]: lab(run) for run in wb.pending_runs()}
    wb.record_responses(
        {i: r["gloss"] for i, r in results.items()},
        extra={i: {"viscosity": r["viscosity"]} for i, r in results.items()},
    )
    wb.save()


measure()
for _ in range(4):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = optimize_round(
            workbook=Workbook.open(path),
            criterion="maximize",
            batch_size=2,
            constraints=constraints,
            seed=0,
        )
    measure()

runs = pd.DataFrame(Workbook.open(path).completed_runs())
runs["allowed"] = runs.viscosity <= 90
runs[["run_id", "batch", "A", "B", "gloss", "viscosity", "allowed"]].round(2)
"""
)

code(
    r"""
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for factor, color, marker in (("A", "#0072B2", "o"), ("B", "#D55E00", "s")):
    grid = np.linspace(0, 10 if factor == "A" else 50 / 12, 100)
    curve = [lab({"A": 0, "B": 0} | {factor: x}) for x in grid]
    ax.plot([c["viscosity"] for c in curve], [c["gloss"] for c in curve], color=color, lw=1)
    used = runs[runs[factor] > 0]
    ax.scatter(used.viscosity, used.gloss, color=color, marker=marker, label=f"runs with {factor}")
ax.axvline(90, color="0.4", ls="--", lw=1)
ax.text(92, ax.get_ylim()[0] + 1, "too viscous", color="0.4")
ax.set_xlabel("viscosity")
ax.set_ylabel("gloss")
ax.legend(frameon=False)
fig.tight_layout()

best = runs[runs.allowed].sort_values("gloss").iloc[-1]
limit = np.log(90 / truth["eta0"])
exact = max(
    lab({"A": limit / truth["a"], "B": 0})["gloss"], lab({"A": 0, "B": limit / truth["b"]})["gloss"]
)
print(f"best allowed run: gloss {best.gloss:.1f}; best possible under the limits: {exact:.1f}")
"""
)

md(
    r"""
Two of the first runs broke the viscosity limit. Before there are data that is
unavoidable, and those runs are what teaches where the limit lies. They count as data but never as the best
run so far. If a run above the limit is dangerous rather than merely useless, ask
for more certainty with `ResponseLimit(..., confidence=0.95)`, or
write a `Limit` on the settings that is safe for sure.

## From the command line

`doe new`, `doe extend` and `doe optimize` take `--constraint`, as often as needed:

```bash
discopt doe new symbolic -o thickener.xlsx --n 6 \
    --input A:0:10 --input B:0:5 --response viscosity --error 4 \
    --expr "eta0*exp(a*A + b*B)" --param eta0=20 --param a=0.25 --param b=0.5 \
    --constraint "cost: 3*A + 12*B <= 50" \
    --constraint "not together: A, B"

# measure, then
discopt doe fit thickener.xlsx
discopt doe extend thickener.xlsx --n 3
```

The workbook keeps the constraints, so `extend` applies them again. Giving
`--constraint` to `extend` replaces the stored ones, and `--clear-constraints` drops
them. After a fit you can add the response limit:

```bash
discopt doe extend thickener.xlsx --n 3 \
    --constraint "cost: 3*A + 12*B <= 50" \
    --constraint "not together: A, B" \
    --constraint "viscosity <= 120 (confidence 0.95)"
```

The GUI and the browser app have a box for the same text.

## Summary

- **Cost, total solids, a safe region**: `Limit("3*A + 12*B", upper=50)`. The same value for
  `lower` and `upper` makes it an equation.
- **A stock or a budget for all runs**: `Limit(..., over="batch")`, or `over="campaign"` to
  count earlier runs too.
- **Never combine**: `NotTogether("A", "B")`. With three factors or more, still only one is
  present. To forbid only some pairs, give one `NotTogether` for each pair.
- **A viscosity, a by-product, a temperature rise**: `ResponseLimit`, with `confidence`
  once there are data.
- **Interactions**: two factors that are never together have no measurable interaction.
  Use a model without that term; `doe new` warns if the runs cannot estimate it.
- **Fixed designs** (factorial, Latin square, central composite and so on) choose their runs in
  advance and cannot take constraints. Use a design that is searched for instead.
- **Absent, or between 5 and 20**: `AbsentOr("A", 5, 20)`.
- **At most 3 of these 8**: `PresentCount(..., at_most=3)`.
- **Only if**: `IfThen("T > 80", "p >= 2")`.
- **Only whole steps, or listed sizes**: `Steps("T", 5)`, `Steps("vial", values=[2, 5, 20])`.
- **Set once for several runs**: `HardToChange("T", setups=4)`.
- **The batch as a whole**: `DistinctRecipes`, `MaxChange`, `CleanAfter`, `MinDistance` and
  `Required`. They apply where a whole batch is designed at once, so not in `optimize_round`.
- **Runs that failed**: `AvoidFailures`, or `--failed` on the command line.
"""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
out = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "notebooks"
    / "designing-with-constraints.ipynb"
)
nbf.write(nb, out)
print(f"wrote {out}")
