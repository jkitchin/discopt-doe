# discopt-doe

![discopt-doe banner](docs/doe-banner.png)

[![ci](https://github.com/jkitchin/discopt-doe/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jkitchin/discopt-doe/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/discopt-doe.svg)](https://pypi.org/project/discopt-doe/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/discopt-doe?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/discopt-doe)

Design-of-experiments plugin for the [discopt](https://github.com/jkitchin/discopt)
modeling language. Installs as the `discopt.doe` namespace package — code written
against `from discopt.doe import ...` works unchanged.

Three complementary entry points:

1. **"What is the best operating condition?"** — active-learning optimization:
   fit a surrogate to completed experiments, recommend the next batch via an
   acquisition function (EI, UCB, steepest ascent), track everything in an
   Excel workbook.
2. **"Does this factor matter?"** — classical designs: 2-level full/fractional
   factorials, generalized subset designs, orthogonal arrays and Taguchi
   robust designs, mixture designs, Latin/Graeco-Latin squares, main-effect
   estimates, ANOVA.
3. **"How precisely can I estimate the model parameters?"** — model-based DoE:
   exact D/A/E-optimal design from the Fisher Information Matrix (JAX
   autodiff), identifiability/estimability diagnostics, profile likelihood,
   model discrimination, sequential estimate–design loops.

Parameter estimation (`discopt.estimate`) lives in the base package; both
share the same `Experiment` interface.

## Try it without installing anything

**[jkitchin.github.io/discopt-doe/app/](https://jkitchin.github.io/discopt-doe/app/)**
runs the design workflow in your browser — pick a design, download the
spreadsheet, fill in your measurements, upload it back for fitting and ANOVA.
It is Pyodide running the real package, not a reimplementation, and the
workbooks it produces are the same ones the CLI reads. Nothing leaves your
machine. See [docs/browser-app.md](docs/browser-app.md).

### The full app, with one command

The browser page has no jax, so it cannot run `extend`, `optimize`, or a model
of your own (`--module`). The local GUI can do all of these. If you have
[uv](https://docs.astral.sh/uv/), one line downloads everything (Python
included) into uv's cache and opens the app, with no environment to set up:

```bash
uvx --from discopt --with "discopt-doe[gui]" discopt doe gui
```

`discopt` comes first because it provides the `discopt` command, and
`discopt-doe` adds the `doe` subcommand to it. Pass a workbook to open it
(`... discopt doe gui campaign.xlsx`), or `--port N` / `--no-browser`. The same
prefix runs every CLI verb, e.g. `uvx --from discopt --with discopt-doe discopt
doe status campaign.xlsx`.

The first run downloads jax, jaxlib, scipy and Streamlit (well over a gigabyte
of cache), and later runs start from the cache. To pin a version, write
`"discopt-doe[gui]==X.Y.Z"`. To pick up a newer release, add `--refresh`. A
`--module` model is found in the working directory or next to the workbook, so
keeping `my_model.py` beside `campaign.xlsx` just works. A model that lives in
an installable package can be added with another `--with` (e.g.
`--with ./my-models`).

## Install

Both `discopt-doe` and its `discopt>=0.17` dependency are published on
[PyPI](https://pypi.org/project/discopt-doe/), so a plain pip install resolves
everything:

```bash
pip install discopt-doe            # core
pip install "discopt-doe[gui]"     # + Streamlit workbook GUI
pip install "discopt-doe[ml]"      # + scikit-learn surrogates
pip install "discopt-doe[diffrax]" # + adaptive / stiff ODE solvers (prototype)
```

Or with uv:

```bash
uv pip install "discopt-doe[gui]"
```

To just run the app without installing it, see
[the one-command route](#the-full-app-with-one-command) above.

From source, to work on the package itself:

```bash
git clone https://github.com/jkitchin/discopt-doe
cd discopt-doe
uv sync --all-extras        # core + gui + ml + diffrax + dev
```

## Quick start

FIM-based optimal design:

```python
from discopt.doe import compute_fim, optimal_experiment, DesignCriterion

fim = compute_fim(experiment, param_values={"k": 2.0}, design_values={"T": 350.0})
design = optimal_experiment(
    experiment,
    param_values={"k": 2.0},
    design_bounds={"T": (300, 400)},
    criterion=DesignCriterion.D_OPTIMAL,
)
print(design.summary())
```

Active-learning round against a workbook:

```python
from discopt.doe import optimize_round, OptimizationCriterion

result = optimize_round(
    workbook="opt.xlsx",
    criterion=OptimizationCriterion.MAXIMIZE,
    surrogate="gp",
    acquisition="expected_improvement",
    batch_size=4,
)
print(result.next_designs)
```

Choosing among solvents, ligands or other named options: give each option a few
numbers that describe it, and a run with one informs the choice of similar ones
(the idea of [Gryffin](https://doi.org/10.1063/5.0048164)). Use
`categorical={"solvent": [...]}` when you have no such numbers.

```python
result = optimize_round(
    workbook="opt.xlsx",
    descriptors={"solvent": {"THF": [7.6, 1.8], "DMF": [36.7, 3.8], "water": [78.4, 1.9]}},
)
```

Several objectives at once -- with a mechanistic model, or trading information
against cost:

```python
from discopt.doe import design_tradeoff, model_based_optimize_round

# Yield vs. impurity: model-based ParEGO; returns the model's predicted Pareto front.
result = model_based_optimize_round(
    "reactor.xlsx", experiment=experiment,
    objectives={"yield": "maximize", "impurity": "minimize"}, batch_size=3,
)

# How much information does each hour of experiment cost?
front = design_tradeoff(
    experiment, param_values, design_bounds,
    tradeoff=lambda d: max(d.values()), sense="minimize",
)
print(front.summary())
```

Design for what you actually need to know, not for every parameter:
a prediction at an operating point, a derived quantity, or a few parameters
with the rest as nuisance, optionally to a tolerance. Then certify how close
to optimal the design is:

```python
from discopt.doe import Target, batch_optimal_experiment, certify_design

target = Target.responses(at=[{"T": 365.0, "t": 4.0}], tolerances={"B": 0.004})
batch = batch_optimal_experiment(
    experiment, theta, bounds, 2, criterion="trace", target=target, prior_fim=prior
)
print(batch.target_precision().summary())          # SE and SE/tolerance per target
print(certify_design(experiment, theta, batch.designs, target,
                     design_bounds=bounds, prior_fim=prior).summary())
```

`sequential_doe(..., target=target, stop_at_tolerance=True)` stops a campaign
as soon as the goal is met, `robust_optimal_experiment(..., target=target)`
keeps the design good over parameter uncertainty, and `profile_target` checks
the promised precision against the profile likelihood once data are in. The
GUI and the browser app take targets too. See
[Targeted design](docs/targeted-design.md) and the
[worked example](docs/notebooks/targeted-design-example.ipynb).

Keep every run within limits: a cost, a viscosity, two reagents that must not meet:

```python
from discopt.doe import Limit, NotTogether, ResponseLimit

batch = batch_optimal_experiment(
    experiment, theta, {"A": (0, 10), "B": (0, 5)}, 4,
    constraints=[
        Limit("3*A + 12*B", upper=50, name="cost"),
        ResponseLimit("viscosity", lower=40),
        NotTogether("A", "B"),
    ],
)
```

There are also rules for a factor that is absent or in a range (`AbsentOr`), for how many
are present (`PresentCount`), for if-then (`IfThen`), for values in steps (`Steps`), for
factors that are hard to change (`HardToChange`), and for the runs of a batch together
(number of recipes, order, cleaning, spacing, controls). On the command line the first is
`--constraint "cost: 3*A + 12*B <= 50"`, and the workbook remembers it. See
[Designing with constraints](docs/notebooks/designing-with-constraints.ipynb).

Identifiability diagnostics before you spend beam time:

```python
from discopt.doe import diagnose_identifiability, estimability_rank

diag = diagnose_identifiability(experiment, param_values)
est = estimability_rank(experiment, param_values)
```

And after every fit, the identification report: t-tests and confidence intervals
per parameter, a chi-square adequacy (lack-of-fit) test, a FIM rank check that
flags unidentifiable parameters, and highly correlated pairs:

```python
from discopt.doe import identification_report

report = identification_report(fit)   # any EstimationResult, e.g. exp.estimate(data)
print(report.summary())
report.adequate, report.all_significant, report.identifiable
```

## Command line

Installing this package adds the `doe` subcommand to the base discopt CLI
(via the `"discopt.cli"` entry-point group):

```bash
discopt doe templates                 # list workbook templates
discopt doe new linear -o run.xlsx --input T:300:400 --n 8
discopt doe status run.xlsx
discopt doe fit run.xlsx              # fit parameters to completed rows
discopt doe anova run.xlsx           # ANOVA F-table (latin/factorial designs)
discopt doe screen screen.xlsx       # Lasso selection of active factors (supersaturated)
discopt doe extend run.xlsx --n 4     # design the next batch
discopt doe foldover screen.xlsx      # de-alias a 2-level screening design
discopt doe shift dhl.xlsx -o next.xlsx --to-best max   # move a Doehlert design
discopt doe add-factor dhl.xlsx -o big.xlsx --input S:10:30  # add a factor to one
discopt doe optimize run.xlsx        # one active-learning round (optimize template)
discopt doe plate layout run.xlsx --control blank:8 --exclude edge  # put the runs on well plates
discopt doe plate analyze run.plate.json --readings reader.csv     # and read the plates back
discopt doe gui run.xlsx              # Streamlit GUI (needs [gui] extra)
```

Classical designs over a continuous factor box — space-filling, or built for a
quadratic response surface — need no model up front:

```bash
discopt doe new latin-hypercube   -o lhs.xlsx --input T:300:400 --input P:1:5 --n 12
discopt doe new maxpro            -o mp.xlsx  --input T:300:400 --input P:1:5 --input F:0.1:2 --n 12
discopt doe new uniform           -o ud.xlsx  --input T:300:400 --input P:1:5 --n 12 --n-levels 4
discopt doe new central-composite -o ccd.xlsx --input T:300:400 --input P:1:5
discopt doe new box-behnken       -o bbd.xlsx --input T:300:400 --input P:1:5 --input F:0.1:2
discopt doe new doehlert          -o dhl.xlsx --input T:300:400 --input P:1:5 --input F:0.1:2
```

A Doehlert campaign can be moved toward its best run, or given another factor,
reusing the runs the two designs share. Each command writes a new workbook with
those runs already filled in:

```bash
discopt doe shift      dhl.xlsx -o dhl2.xlsx --to-best max
discopt doe add-factor dhl.xlsx -o dhl3.xlsx --input S:10:30
```

`fit` estimates the recorded basis (`--basis linear|quadratic`) by least
squares, so a Box-Behnken or central-composite campaign goes straight from
`new` to `fit` with no model definition. `extend` augments it through the same
basis: the new runs are D-optimal given every run already planned (measured or
not, since a linear model's information does not depend on the responses), and
it reports how much narrower the coefficient intervals become.

A two-level screening campaign (`factorial-2level`, `fractional-factorial`,
`plackett-burman`) is followed up differently. Optimal runs would not undo its
aliasing, so `extend` refuses it and points to `foldover`, which appends the
mirror image of the original corner runs as batch 2: every main effect is then
clear of the two-factor interactions. `--factor NAME` reverses one factor only,
which clears that factor and its interactions.

```bash
discopt doe new fractional-factorial -o screen.xlsx \
    --factor a:-1:1 --factor b:-1:1 --factor c:-1:1 --factor d:-1:1 --factor e:-1:1 \
    --generator d=ab --generator e=ac          # resolution III, 8 runs
discopt doe foldover screen.xlsx              # + 8 mirror runs: resolution IV
```

With more candidate factors than runs, a `supersaturated` design screens them
on the assumption that only a few matter. There is no ANOVA for it, so analyse
it with `screen`, which selects the active factors with the Lasso and prints a
follow-up factorial on them to confirm the result:

```bash
discopt doe new supersaturated -o ss.xlsx \
    --factor x1:0:10 --factor x2:0:10 ... --factor x22:0:10   # 12 runs by default
discopt doe screen ss.xlsx      # active factors, effects, and the follow-up command
```

Central-composite keeps every run inside the bounds you give by default; pass
`--outside-bounds` for the textbook scaling where the axial points sit beyond
them.

Factors with more than two levels, such as catalysts or solvents, and Taguchi
robust designs are templates too:

```bash
discopt doe new orthogonal-array -o oa.xlsx \
    --levels base:K2CO3,Et3N --levels catalyst:Pd,Ni,Cu \
    --levels T:60,80,100 --levels time_h:1,2,4      # 18 of the 54 runs: L18
discopt doe new taguchi -o robust.xlsx --levels temp:150,170,190 --levels speed:1,2,3 \
    --noise humidity:dry,humid --noise lot:a,b --sn nominal
discopt doe anova robust.xlsx                 # S/N response tables, best levels, ANOVA
```

or in Python:

```python
from discopt.doe import (
    generalized_subset_design, orthogonal_array_design, taguchi_design, taguchi_analysis,
)

levels = {"catalyst": ["Pd", "Ni", "Cu"], "solvent": ["THF", "DMF", "MeCN", "PhMe"],
          "T": [60, 80, 100]}
gsd = generalized_subset_design(levels, reduction=3)   # 12 of the 36 runs, levels balanced
oa = orthogonal_array_design({"base": ["K2CO3", "Et3N"], "catalyst": ["Pd", "Ni", "Cu"],
                              "T": [60, 80, 100], "time_h": [1, 2, 4]})   # picks L18 (2^1 3^7)

tg = taguchi_design({"temp": [150, 170, 190], "speed": [1, 2, 3]},      # inner array
                    {"humidity": ["dry", "humid"], "lot": ["a", "b"]})  # outer array
# Run tg.rows and record the response "y" in each row. Here it is simulated:
rows = [{**r, "y": 20 * r["speed"] * (1.05 if r["humidity"] == "humid" else 0.95)}
        for r in tg.rows]
res = taguchi_analysis(rows, "y", kind="nominal", design=tg)
print(res.summary())                                   # S/N tables, ranks, best levels
```

For a model of your own — including one nonlinear in its parameters — write the
response and its parameters directly:

```bash
discopt doe new symbolic -o arrhenius.xlsx \
    --expr "k0 * exp(-Ea / (8.314 * T))" \
    --param k0=2.0 --param Ea=5000 \
    --input T:300:500 --n 6
discopt doe fit arrhenius.xlsx        # nonlinear least squares, analytic Jacobian
discopt doe extend arrhenius.xlsx --n 4   # next batch, re-centred on the fit
```

The expression is differentiated with sympy, so ∂y/∂θ is exact rather than a
finite difference. A nonlinear model's information depends on its parameter
values, so `--param` gives the nominal point the design is built around; `fit`
then `extend` re-centres it on what the data say.

When one expression is not enough (several measured responses per run, or a
model you already have as a `discopt.estimate.Experiment`), load it with
`new module`. The runs sheet gets one column per response of the
`ExperimentModel`, with the model's `measurement_error` as each response's
sigma:

```bash
discopt doe new module --module mypkg.partition:Partition -o part.xlsx \
    --bounds pH:2:8 --params aA=0.5 --params bA=0.8 --params cA=-0.1 \
    --params aB=-0.3 --params bB=-0.6 --params cB=0.05 \
    --sigma B_aq=0.03 --n 8                 # override one response's sigma
discopt doe fit part.xlsx                   # weighted least squares over every response
discopt doe extend part.xlsx --n 10 --batch-strategy joint
```

Any campaign designed around a model can be designed for a **target** instead
of all parameters. The target is stored in the workbook, reused by `extend`,
and reported against its tolerance by `status`:

```bash
discopt doe new symbolic ... --criterion trace \
    --target-response B@T=365,t=4 --tolerance B=0.004     # a prediction
#   --target Ea --tolerance Ea=0.02 --relative-precision   # a parameter, to 2 %
#   --target-expr "half_life=log(2)/k"                     # a formula
discopt doe extend ccd.xlsx --n 2 --target b12            # augment a CCD for one interaction
```

Leave a cell blank when something was not measured. A run counts as done once
any response is filled in, and blanks are dropped from the fit, not read as
zero. `fit` gives the same estimates and intervals as
`sequential_doe(..., initial_runs=...)` on the same rows, and reports the reduced
chi-square so you can check the declared errors. The
[CLI notebook](docs/notebooks/doe_cli.ipynb) works through a two-species,
two-phase example.

## GUI

`discopt doe gui [workbook.xlsx]` launches a Streamlit app over a campaign
workbook (install the `[gui]` extra, which also pulls scikit-learn for the
active-learning round, or run it without installing:
`uvx --from discopt --with "discopt-doe[gui]" discopt doe gui`). It wraps the
same `do_*` functions as the CLI:

- **Create** a new campaign from a template, browsing to an output folder.
- **Edit responses** in-app or in Excel, then Save; the **Rename** panel can
  rename factors/response — note this clears the fit artifacts, so re-run Fit.
- **Fit / Extend / Optimize / ANOVA** panels drive the corresponding verb, and
  a **History** panel shows the workbook's audit log.

Flags: `--port N`, `--no-browser`. The `DISCOPT_DOE_WORKBOOK` environment
variable pre-selects a workbook. Keep charts in a separate file — the CLI/GUI
rewrite the workbook and openpyxl does not preserve embedded charts (a `.bak`
is written before the first save).

## Development

The project is uv-managed:

```bash
uv sync --all-extras   # create .venv with everything
uv run pytest          # fast test set (slow tests excluded by default)
uv run pytest -m ''    # everything
```

To develop against a local discopt checkout instead of the PyPI release, add
a `[tool.uv.sources]` override pointing `discopt` at your editable clone:

```toml
[tool.uv.sources]
discopt = { path = "../discopt", editable = true }
```

Docs are a Jupyter Book:

```bash
uv run jupyter-book build docs/
```

## Claude Code skill

The package bundles a `/discopt-doe` skill and four expert agents (DoE,
estimability, identifiability, model discrimination) for Claude Code:

```bash
discopt-doe-install-skill            # install to ~/.claude
discopt-doe-install-skill --project  # install to ./.claude (versioned)
```

The skill and agents also follow the [Agent Skills](https://agentskills.io/specification)
repository layout (`skills/discopt-doe/SKILL.md`, `agents/*.md`), so they can be installed
straight from GitHub with [knowhow](https://github.com/jkitchin/knowhow), for Claude Code,
VS Code (Copilot), Codex, OpenCode, Gemini CLI, Cursor and other agents, without
installing this package first. The skill still needs `discopt-doe` installed to run.

```bash
uvx knowhow add jkitchin/discopt-doe --list               # what's available
uvx knowhow add jkitchin/discopt-doe --skill discopt-doe  # the skill, into this project
uvx knowhow add jkitchin/discopt-doe --all -g                  # skill + agents, all projects
# or, skill only: npx skills add jkitchin/discopt-doe --skill discopt-doe
```

knowhow records installs in lock files, so `uvx knowhow check` / `upgrade` pick up new
versions of the skill.

## Related work

discopt-doe is not the only open-source option, and for some jobs it is not the
best one. What distinguishes it is the combination of classical designs,
model-based design, and a workbook/CLI/app workflow in one package; where another
tool is a better fit, use it.

**Model-based design of experiments.** These are the closest neighbours — they
design experiments from a mechanistic model and its Fisher information.

- [**Pyomo.DoE**](https://pyomo.readthedocs.io/en/stable/explanation/analysis/doe/doe.html)
  — MBDoE for models written in Pyomo, solving the design problem as a
  nonlinear program with finite-difference sensitivities. If your model
  is already an algebraic or DAE Pyomo model, or you need design variables
  subject to serious process constraints, this is more powerful than what is
  here. Wang & Dowling, *AIChE J* **68** (2022), e17813. The two packages are
  compared head to head, against exact references rather than against each
  other, in [`benchmarks/pyomo_doe_comparison/REPORT.md`](benchmarks/pyomo_doe_comparison/REPORT.md);
  several correctness fixes in discopt-doe came out of it.
- [**pydex**](https://github.com/KennedyKusumo/pydex) — optimal *continuous*
  (approximate) designs: it optimises weights over a candidate set through scipy
  or cvxpy, which is the natural home for the equivalence theorem. discopt-doe
  builds exact designs of a fixed number of runs instead; the two answer
  different questions about the same problem.
- [**Pyomo.parmest**](https://pyomo.readthedocs.io/en/stable/explanation/analysis/parmest/index.html)
  — the estimation half of the same loop: parameter fitting with bootstrap and
  likelihood-ratio confidence regions. It pairs naturally with Pyomo.DoE.
- [**PyOED**](https://arxiv.org/abs/2301.08336) — model-constrained OED for
  inverse problems and data assimilation, aimed at PDE-scale problems.

**Classical and algorithmic designs.**

- [**pyDOE3**](https://github.com/relf/pyDOE3) — the maintained descendant of
  pyDOE/pyDOE2: factorial, fractional factorial, Plackett–Burman, Box–Behnken,
  central composite and Latin hypercube generators. Small, dependency-light, and
  a fine choice if a design matrix is all you need.
- [**dexpy**](https://statease.github.io/dexpy/) — classical DOE from Stat-Ease,
  with D-optimal construction and power analysis.
- [**OApackage**](https://github.com/eendebakpt/oapackage) — orthogonal arrays,
  conference designs and D-efficient designs, with the combinatorial search done
  properly in C++.
- [**pyoptex**](https://github.com/RobinvdHaar/pyoptex) — optimal design with
  extensible criteria and design structures, including split-plot and other
  restricted randomizations.

**Sequential optimization and surrogates.** Chapters on Bayesian optimization
here are deliberately introductory; for production campaigns these are stronger.

- [**BoTorch**](https://botorch.org/) and [**Ax**](https://ax.dev/) — Bayesian
  optimization on PyTorch, with multi-objective, batch and constrained variants.
- [**BayBE**](https://emdgroup.github.io/baybe/) — Bayesian experimental design
  aimed squarely at chemistry and formulation, with good handling of categorical
  and mixture-like search spaces.
- [**Gryffin**](https://github.com/aspuru-guzik-group/gryffin) — Bayesian
  optimization of categorical variables guided by descriptors, which it can also
  recombine as data come in; see `benchmarks/gryffin_comparison/REPORT.md`.
- [**SMT**](https://smt.readthedocs.io/) — surrogate modelling toolbox, including
  sampling plans and gradient-enhanced models.

**Outside Python.** R remains the deepest ecosystem for classical DOE:
`DoE.base` and `FrF2` for factorial and fractional designs, `AlgDesign` for
D/A/I-optimal construction, `rsm` for response-surface work, and `daewr` for the
designs in Lawson's textbook. `JMP`, `Design-Expert` and `Minitab` are the
commercial standards; the capability map in the book is written against the
workflow those tools support, without naming them.

## Literature

The methods implemented here are referenced throughout the docs; the full
bibliography is in [docs/references.bib](docs/references.bib) (Atkinson &
Donev optimal design, Franceschini & Macchietto MBDoE, Yao estimability,
Raue profile likelihood, Hunter–Reiner/Buzzi-Ferraris discrimination, and
more).
