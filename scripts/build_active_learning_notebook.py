"""Generate docs/notebooks/active-learning.ipynb from this script.

Run once with ``python scripts/build_active_learning_notebook.py``.
"""

from __future__ import annotations

import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text))


md(
    r"""# Active-Learning Optimization with a Surrogate

This notebook walks through `discopt.doe.optimize_round` — an
**active-learning** loop that finds the input minimizing or maximizing
a measured response, using as few experiments as possible.

The idea, going back at least to {cite:t}`Box1951` for response-surface
methods and {cite:t}`Jones1998` for Bayesian optimization with
Gaussian processes, is to never run a fixed design. Instead, after
every batch of experiments:

1. fit a probabilistic *surrogate* model to the responses you have
   so far;
2. use an *acquisition function* to score where the next experiment
   would be most useful — exploiting the surrogate's predicted
   optimum, while exploring where the surrogate is uncertain;
3. run the recommended batch, append the results, and repeat.

The key abstraction is that the optimizer only ever needs the
surrogate's predicted **mean and standard deviation** at candidate
points. Anything that can produce those two arrays — a GP with a
kernel of your choice {cite:p}`Rasmussen2006`, a Bayesian linear
model, an LPR local-prediction regressor, your own object — slots in.

## When to use this notebook's approach

* You want **the best input**, not the most precise model parameters.
  (For parameter estimation, use `optimal_experiment` instead.)
* Experiments are expensive — full factorials or response-surface
  designs are too wasteful.
* You can usually already screen out irrelevant factors with
  `factorial_2level_design` before optimizing.

## Plan of this notebook

1. A 1D toy problem with closed-form ground truth, to build intuition
   for the loop.
2. The same problem with a *user-supplied GP kernel* (Matern + white
   noise), to demonstrate the bring-your-own-model path.
3. A 2D example showing batch recommendation + the GP's posterior.
4. Practical guidance: choosing a surrogate, choosing an acquisition,
   stopping criteria, and known limitations.
"""
)

code(
    """import os
os.environ["JAX_PLATFORMS"] = "cpu"

import warnings
import numpy as np
import matplotlib.pyplot as plt
from openpyxl import load_workbook

from discopt.doe import (
    OptimizationCriterion,
    gp_surrogate,
    optimize_round,
)
from discopt.doe.workbook import InputSpec, Workbook

from sklearn.exceptions import ConvergenceWarning

# Filter on the category, not the text: a ConvergenceWarning's message reads
# "lbfgs failed to converge ...", so message=".*ConvergenceWarning.*" matched
# nothing and the warnings (with absolute site-packages paths) landed in the
# rendered docs.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Seeded, and shared by the simulated measurements below, so re-running this
# notebook reproduces the numbers on the page.
rng = np.random.default_rng(0)
noise = np.random.default_rng(7)
"""
)

md(
    """## 1. A 1D problem with a true optimum

The simulated response is

$$y(x) = -(x - 2)^2 + 3 + \\varepsilon, \\qquad \\varepsilon \\sim \\mathcal{N}(0, 0.05^2)$$

so the true maximum is $y^\\star = 3$ at $x^\\star = 2$. The
optimizer does not know this — it only sees the responses we feed
it through the workbook.

We start the loop by seeding it with four random runs."""
)

code(
    """def truth_1d(x):
    return -(x - 2.0) ** 2 + 3.0 + 0.05 * noise.normal()

WORKBOOK = "/tmp/active_learning_1d.xlsx"
Workbook.create(
    WORKBOOK,
    template=None,
    template_args={},
    input_specs=[InputSpec("x", -5.0, 5.0)],
    criterion="custom",
    measurement_error=0.05,
    seed=0,
    response_name="y",
)
wb = Workbook.open(WORKBOOK)
init_x = np.array([-4.0, -1.0, 1.5, 4.0])
wb.append_runs(0, [{"x": float(x)} for x in init_x])
wb.save()

# Fill the responses we "measured"
book = load_workbook(WORKBOOK)
sh = book["runs"]
for i, x in enumerate(init_x, start=2):
    sh.cell(row=i, column=4, value=float(truth_1d(x)))
book.save(WORKBOOK)

list(Workbook.open(WORKBOOK).completed_runs())
"""
)

md(
    """### Running one round

A single call to `optimize_round` does the four steps in turn —
read completed runs → fit the surrogate → score candidates → append
the next batch."""
)

code(
    """def fill_responses(path, run_ids, designs, truth_fn):
    book = load_workbook(path)
    sh = book["runs"]
    by_id = {rid: d for rid, d in zip(run_ids, designs)}
    for row in sh.iter_rows(min_row=2):
        rid = row[0].value
        if rid in by_id:
            row[3].value = float(truth_fn(by_id[rid]["x"]))
    book.save(path)


# The "gp" preset estimates the measurement noise from the data. It cannot
# tell noise below ~10% of the response spread from signal (it floors the
# noise there, and warns), so when you know your instrument's noise, say so.
GP_1D = gp_surrogate(noise=0.05)

result = optimize_round(
    workbook=WORKBOOK,
    criterion=OptimizationCriterion.MAXIMIZE,
    surrogate=GP_1D,                       # the preset, with the known noise
    acquisition="expected_improvement",    # the standard BO choice
    batch_size=2,
    seed=0,
)
print("next batch:", result.next_designs)
print("incumbent so far:", result.incumbent_x, "->", round(result.incumbent_y, 3))
fill_responses(WORKBOOK, result.new_run_ids, result.next_designs, truth_1d)
"""
)

md(
    """### Iterating to convergence

We run six rounds of two experiments each and watch the incumbent
approach the truth."""
)

code(
    """history = []
for rnd in range(6):
    result = optimize_round(
        workbook=WORKBOOK,
        criterion=OptimizationCriterion.MAXIMIZE,
        surrogate=GP_1D,
        acquisition="expected_improvement",
        batch_size=2,
        seed=rnd + 1,
    )
    fill_responses(WORKBOOK, result.new_run_ids, result.next_designs, truth_1d)
    completed = Workbook.open(WORKBOOK).completed_runs()
    ys = [float(r["y"]) for r in completed]
    best = max(range(len(ys)), key=lambda i: ys[i])
    history.append({
        "round": rnd,
        "n_runs": len(completed),
        "best_y": ys[best],
        "best_x": float(completed[best]["x"]),
    })

for h in history:
    print(h)
print()
print(f"truth max: y=3.0 at x=2.0")
"""
)

md(
    """### Visualizing what the surrogate believes

After all rounds we refit the GP to every completed run and plot its
mean + 95% credible band, the truth, and the points the optimizer
chose to evaluate."""
)

code(
    """from discopt.doe.surrogate import coerce_surrogate

completed = Workbook.open(WORKBOOK).completed_runs()
X = np.array([[float(r["x"])] for r in completed])
y = np.array([float(r["y"]) for r in completed])

s = coerce_surrogate(GP_1D)  # the same GP the rounds used
s.fit(X, y)

xs = np.linspace(-5, 5, 400).reshape(-1, 1)
mu, sd = s.predict(xs)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(xs.ravel(), -(xs.ravel() - 2.0) ** 2 + 3.0, "k--", label="truth")
ax.plot(xs.ravel(), mu, "C0-", label="GP mean")
ax.fill_between(xs.ravel(), mu - 1.96 * sd, mu + 1.96 * sd,
                color="C0", alpha=0.2, label="GP 95%")
ax.scatter(X[: len(init_x), 0], y[: len(init_x)], color="k",
           marker="o", label="seed runs")
ax.scatter(X[len(init_x):, 0], y[len(init_x):], color="C3",
           marker="x", label="active-learning picks")
ax.axvline(2.0, color="grey", linestyle=":", alpha=0.4)
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("GP surrogate after the loop")
ax.legend(loc="lower center")
plt.tight_layout(); plt.show()
"""
)

md(
    """The picks cluster near $x = 2$ — exactly where they should — but
notice a few exploration picks well away from the incumbent. That is
the EI acquisition doing its job: it discounts the predicted-mean
gain by the surrogate's uncertainty, so points where the GP is
nervous still get sampled."""
)

md(
    """## 2. Bring-your-own GP kernel

The string preset `"gp"` chooses Matern(5/2) + white noise. If you
want a different kernel — or any other UQ-providing scikit-learn
estimator — pass the estimator directly. The adapter detects
`predict(X, return_std=True)` and wires it up automatically."""
)

code(
    """from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

# Reset workbook to compare apples to apples
WORKBOOK2 = "/tmp/active_learning_1d_rbf.xlsx"
Workbook.create(
    WORKBOOK2, template=None, template_args={},
    input_specs=[InputSpec("x", -5.0, 5.0)],
    criterion="custom", measurement_error=0.05, seed=0, response_name="y",
)
wb2 = Workbook.open(WORKBOOK2)
wb2.append_runs(0, [{"x": float(x)} for x in init_x])
wb2.save()
book = load_workbook(WORKBOOK2)
sh = book["runs"]
for i, x in enumerate(init_x, start=2):
    sh.cell(row=i, column=4, value=float(truth_1d(x)))
book.save(WORKBOOK2)

my_gp = GaussianProcessRegressor(
    kernel=ConstantKernel(1.0) * RBF(length_scale=1.0)
           + WhiteKernel(noise_level=0.01),
    normalize_y=True,
    n_restarts_optimizer=4,
)

for rnd in range(4):
    result = optimize_round(
        workbook=WORKBOOK2,
        criterion=OptimizationCriterion.MAXIMIZE,
        surrogate=my_gp,                  # <-- the estimator directly
        acquisition="expected_improvement",
        batch_size=2,
        seed=rnd + 100,
    )
    fill_responses(WORKBOOK2, result.new_run_ids, result.next_designs, truth_1d)

completed = Workbook.open(WORKBOOK2).completed_runs()
ys = [float(r["y"]) for r in completed]
best = max(range(len(ys)), key=lambda i: ys[i])
print(f"RBF kernel: best y = {ys[best]:.3f} at x = {float(completed[best]['x']):.3f}")
print(f"using {len(completed)} total runs")
"""
)

md(
    """The same code path also accepts other UQ models. For example
`pycse.sklearn.lpr.LinearLPR` exposes `predict(X, return_interval=True)`;
the adapter detects that and converts the interval to a pseudo-σ
without any wrapper code on your side. If you have your own
Bayesian model, implement the two-method `Surrogate` protocol and
set `_is_discopt_surrogate = True` on the class to bypass the
adapter entirely."""
)

md(
    """## 3. A 2D example

Two inputs, a banana-ish response, four random seed points, six
rounds of three picks each. The plot shows where the optimizer chose
to evaluate, overlaid on the GP's posterior mean."""
)

code(
    """def truth_2d(x1, x2):
    return -((x1 - 1.0) ** 2 + 4 * (x2 - 0.5 * x1 ** 2) ** 2) + 0.02 * noise.normal()

WORKBOOK3 = "/tmp/active_learning_2d.xlsx"
Workbook.create(
    WORKBOOK3, template=None, template_args={},
    input_specs=[InputSpec("x1", -2.0, 2.0), InputSpec("x2", -2.0, 2.0)],
    criterion="custom", measurement_error=0.05, seed=0, response_name="y",
)
wb3 = Workbook.open(WORKBOOK3)
seed_pts = rng.uniform(-2, 2, size=(6, 2))
wb3.append_runs(0, [{"x1": float(p[0]), "x2": float(p[1])} for p in seed_pts])
wb3.save()
book = load_workbook(WORKBOOK3)
sh = book["runs"]
for i, p in enumerate(seed_pts, start=2):
    sh.cell(row=i, column=5, value=float(truth_2d(p[0], p[1])))
book.save(WORKBOOK3)

def fill_2d(path, run_ids, designs, truth_fn):
    book = load_workbook(path)
    sh = book["runs"]
    by_id = {rid: d for rid, d in zip(run_ids, designs)}
    for row in sh.iter_rows(min_row=2):
        rid = row[0].value
        if rid in by_id:
            d = by_id[rid]
            row[4].value = float(truth_fn(d["x1"], d["x2"]))
    book.save(path)

for rnd in range(6):
    result = optimize_round(
        workbook=WORKBOOK3,
        criterion=OptimizationCriterion.MAXIMIZE,
        surrogate=gp_surrogate(noise=0.02),  # the known measurement noise
        acquisition="expected_improvement",
        batch_size=3,
        seed=rnd,
    )
    fill_2d(WORKBOOK3, result.new_run_ids, result.next_designs, truth_2d)

completed = Workbook.open(WORKBOOK3).completed_runs()
X = np.array([[float(r["x1"]), float(r["x2"])] for r in completed])
y = np.array([float(r["y"]) for r in completed])
print(f"2D run: {len(completed)} total runs, best y={y.max():.3f} at {X[y.argmax()]}")
print(f"truth max: y=0 at (x1, x2) = (1, 0.5)")
"""
)

code(
    """# Visualize: GP posterior mean + sampled points
from discopt.doe.surrogate import coerce_surrogate

s = coerce_surrogate(gp_surrogate(noise=0.02))
s.fit(X, y)

g = np.linspace(-2, 2, 80)
G1, G2 = np.meshgrid(g, g)
Xg = np.column_stack([G1.ravel(), G2.ravel()])
mu, _ = s.predict(Xg)
Mu = mu.reshape(G1.shape)

fig, ax = plt.subplots(figsize=(6, 5))
cs = ax.contourf(G1, G2, Mu, levels=20, cmap="viridis")
plt.colorbar(cs, ax=ax, label="GP mean")
ax.scatter(X[:6, 0], X[:6, 1], color="white", edgecolor="k",
           marker="o", s=60, label="seed")
ax.scatter(X[6:, 0], X[6:, 1], color="red", edgecolor="k",
           marker="x", s=60, label="active-learning")
ax.scatter([1.0], [0.5], color="yellow", marker="*", s=200,
           edgecolor="k", label="true max")
ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.legend(loc="lower left")
ax.set_title("GP posterior mean + active-learning picks")
plt.tight_layout(); plt.show()
"""
)

md(
    r"""## 4. A whole plate at a time

High-throughput work does not propose three runs: it fills a 96- or 384-well plate, so one
round *is* one plate. Two things break at that size, and `batch_strategy` is how they are
fixed.

By default a batch is built greedily: pick the best candidate, pretend its response is the
surrogate's predicted mean, refit, pick again. For a handful of runs that is the right
thing. For ninety-six it is not, on two counts. The imputed means flatten the acquisition
function, by orders of magnitude and quickly -- watch what the expected improvement of the
24th and 48th picks below has decayed to -- so the rest of the plate is filled by a
criterion that can no longer tell its candidates apart. And it refits the surrogate once
per pick, which is 95 fits of a model that grows with every run.

`batch_strategy="thompson"` draws one plausible response surface per pick from the
surrogate's joint posterior and takes its best candidate {cite:p}`HernandezLobato2017`.
Each draw is a different plausible optimum, so the plate spreads over the places that could
be best, in proportion to how likely each is to be. The surrogate is fitted once, whatever
the batch size. `"auto"`, the default, uses it from 8 runs up."""
)

code(
    """import shutil
import time

strategies = {}
for strategy in ["fantasy", "thompson"]:
    shutil.copy(WORKBOOK3, "/tmp/plate_round.xlsx")
    start = time.perf_counter()
    out = optimize_round(
        workbook="/tmp/plate_round.xlsx",
        criterion=OptimizationCriterion.MAXIMIZE,
        surrogate=gp_surrogate(noise=0.02),
        batch_size=48,
        batch_strategy=strategy,
        seed=0,
    )
    strategies[strategy] = out
    picks = ", ".join(f"{out.acquisition_scores[i]:.2e}" for i in [0, 23, 47])
    print(f"{strategy:9s} {time.perf_counter() - start:5.1f} s   picks 1, 24, 48 scored {picks}")
"""
)

code(
    """fig, axes = plt.subplots(
    1, 2, figsize=(11, 4.4), sharex=True, sharey=True, layout="constrained"
)
for ax, (strategy, out) in zip(axes, strategies.items()):
    P = np.array([[d["x1"], d["x2"]] for d in out.next_designs])
    ax.contour(G1, G2, Mu, levels=12, colors="0.8", linewidths=0.8)
    ax.scatter(X[:, 0], X[:, 1], c="0.5", s=18, label="already run")
    ax.scatter(P[:, 0], P[:, 1], c=np.arange(len(P)), cmap="plasma", s=45,
               edgecolor="k", linewidth=0.4, label="proposed (dark = first)")
    ax.scatter([1.0], [0.5], color="yellow", marker="*", s=220, edgecolor="k")
    ax.set_title(f"{strategy}: 48 runs in one batch")
    ax.set_xlabel("x1")
axes[0].set_ylabel("x2")
axes[0].legend(loc="lower left", fontsize=8)
plt.show()
"""
)

md(
    r"""Mean imputation walks outward from the predicted optimum, each pick pushed off the
last; the late picks are placed by what is left rather than by what is informative.
Thompson sampling instead clusters where the optimum plausibly is, and keeps a tail of runs
in the places that are still in contention.

The proposals are plain dicts, so they go straight to `plate_layout`, which balances them
over the plate and adds the controls -- a bowl-shaped incubator gradient would otherwise
look like a response to the factors:"""
)

code(
    """from discopt.doe import plate_layout

shutil.copy(WORKBOOK3, "/tmp/plate_round.xlsx")
plate_round = optimize_round(
    workbook="/tmp/plate_round.xlsx",
    criterion=OptimizationCriterion.MAXIMIZE,
    surrogate=gp_surrogate(noise=0.02),
    batch_size=88,
    batch_strategy="thompson",
    seed=1,
)
plate = plate_layout(plate_round.next_designs, controls={"blank": 4, "ref": 4}, seed=0)
print(plate.summary())
"""
)

md(
    r"""`plate.worklist(...)` then turns the settings into transfer volumes, and once the
readings come back, `plate_analysis` removes the row, column and edge effects before the
next round sees the responses. See [](well-plates.ipynb).

### How much is lost by committing a whole plate at once?

`benchmarks/batch_active_learning` spends the same budget of 96 runs in rounds of 8, 24 and
96 on test functions whose optimum is known, and scores the regret of the run each campaign
would finally recommend. Two results worth knowing before planning a campaign:

* Thompson sampling is 20 to 40 times faster to propose a plate, and about as accurate:
  over 10 seeds it had the lower regret in 4 to 8 of them depending on the case. Treat it
  as "about as good, much faster", not as a better answer. The flattened acquisition
  function costs less than it looks like it should, because by the late picks the
  surrogate already knows roughly where to look.
* Batch size costs far more than the batch rule, and the cost grows with the number of
  factors. On a 2-input problem one plate of 96 does about as well as twelve rounds of 8.
  On a 6-input one it does not come close (regret 0.45 against 0.09, where a random design
  gets 0.75): a single round cannot react to anything it measures, and no batch rule
  repairs that. With many factors, prefer several smaller plates, or screen first."""
)

md(
    """## 5. Practical guidance

### Choosing a surrogate

| Surrogate         | When                                                | Tradeoff                                          |
|-------------------|-----------------------------------------------------|---------------------------------------------------|
| `"gp"`            | default; few runs (< 200); smooth response          | scales as $O(n^3)$; needs hyperparameter fit     |
| `"response-surface"` | classical Box-Wilson; want interpretable model   | restricted to degree-2; weak far from sampled X   |
| `GaussianProcessRegressor(kernel=...)` | you want a specific kernel           | same scaling as `"gp"`; you own the kernel        |
| `pycse.sklearn.lpr.LinearLPR()`        | LPR's local linear UQ                | adapter converts interval to σ automatically      |
| Custom `Surrogate` | you have a bespoke Bayesian model                  | full control; you implement `fit` + `predict`     |

### Choosing an acquisition

* `expected_improvement` — start here. Self-tuning balance of
  exploration and exploitation. The default in {cite:t}`Jones1998`.
* `ucb` / `lcb` — same idea, simpler math; tune via
  `acquisition_kwargs={"kappa": ...}`. Larger κ → more exploration.
* `steepest_ascent` — Box-Wilson behavior; ignores uncertainty.
  Pair with `"response-surface"` if you want to reproduce classical
  RSM. Don't pair with a GP — you'd be throwing away the σ.

### Stopping

There is no fixed budget. Common heuristics:

* stop when the incumbent has not improved for $k$ rounds;
* stop when the acquisition score at the best candidate falls
  below a tolerance (low EI means the GP no longer expects
  improvement anywhere);
* stop when you've spent the budget you can afford.

### Limitations of the current implementation

* Categorical factors need `categorical=` (and, when you have them,
  `descriptors=`), which the Python API takes but the command line does not.
  See [](categorical-descriptors.ipynb).
* Known constraints other than box bounds go in through `candidates=` or a
  `candidate_sampler`; failed runs marked with `infeasible_runs=` or
  `feasibility_column=` are learned from.
* Thompson sampling needs a surrogate that can draw from a joint
  posterior (the `"gp"` and `"response-surface"` presets, a
  scikit-learn GP, or any estimator that falls back to bootstrap
  refits). With anything else a large batch falls back to mean
  imputation, with a warning.
* A batch is chosen from the candidate pool, so a plate-sized batch
  wants a pool well over the batch size (the default is 2048); with
  `batch_strategy="thompson"` the joint draw over that pool is cubic
  in its size, once per round.

## References

* {cite:t}`Box1951` — classical steepest-ascent / response-surface
  methodology.
* {cite:t}`Jones1998` — Efficient Global Optimization (EGO):
  Kriging surrogate + Expected Improvement.
* {cite:t}`Rasmussen2006` — the standard reference on GP regression.
* {cite:t}`HernandezLobato2017` — Thompson sampling for batches of
  hundreds, as used here for plate-sized rounds.
* {cite:t}`Snoek2012` — modern recipes for batch Bayesian
  optimization in hyperparameter tuning, applicable to physical
  experimentation as well.
"""
)

nb["cells"] = cells

dest = Path("docs/notebooks/active-learning.ipynb")
dest.parent.mkdir(parents=True, exist_ok=True)
with dest.open("w") as f:
    nbf.write(nb, f)
print(f"wrote {dest} with {len(cells)} cells")
