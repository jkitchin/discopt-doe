# Model-Based Design of Experiments

`discopt.doe` provides optimal design of experiments for models with unknown
parameters, using exact JAX autodiff for Fisher Information Matrix
computation. It builds on the parameter-estimation layer in `discopt.estimate`
(part of the base discopt package): both share the same `Experiment`
interface, so a model defined once serves estimation and design alike.

## The Experiment Interface (recap)

You subclass `discopt.estimate.Experiment` and implement `create_model()`,
which returns an `ExperimentModel` with labeled components:

| Component | Type | Purpose |
|-----------|------|---------|
| `unknown_parameters` | `dict[str, Variable]` | Parameters to estimate (optimized as variables) |
| `design_inputs` | `dict[str, Variable]` | Experimental conditions the experimenter controls |
| `responses` | `dict[str, Expression]` | Model predictions at measurement points |
| `measurement_error` | `dict[str, float]` | Standard deviation $\sigma_i$ for each response |

```python
from discopt.estimate import Experiment, ExperimentModel
import discopt.modeling as dm

class MyExperiment(Experiment):
    def create_model(self, **kwargs):
        m = dm.Model("my_exp")
        k = m.continuous("k", lb=0, ub=10)       # unknown parameter
        T = m.continuous("T", lb=300, ub=400)     # design input
        y_pred = k * dm.exp(-1000 / T)            # model prediction
        return ExperimentModel(
            model=m,
            unknown_parameters={"k": k},
            design_inputs={"T": T},
            responses={"y": y_pred},
            measurement_error={"y": 0.05},
        )
```

See the base discopt documentation for the estimation workflow
(`estimate_parameters`, confidence intervals, covariance).

## Fisher Information Matrix

The FIM quantifies how much information an experiment provides about unknown
parameters {cite:p}`Franceschini2008`:

$$\text{FIM} = J^T \Sigma^{-1} J$$

where $J_{ij} = \partial y_i / \partial \theta_j$ is the sensitivity Jacobian.
discopt computes $J$ via **exact JAX autodiff** — no finite differences, no
step-size tuning, no extra model solves {cite:p}`Wang2022`.

```python
from discopt.doe import compute_fim

fim_result = compute_fim(experiment, {"k": 2.0}, {"T": 350.0})
print(fim_result.d_optimal)     # log det(FIM) — D-optimality
print(fim_result.a_optimal)     # trace(FIM^{-1}) — A-optimality
print(fim_result.e_optimal)     # min eigenvalue — E-optimality
```

## Design Criteria {cite:p}`Atkinson2007`

| Criterion | Formula | Interpretation |
|-----------|---------|----------------|
| **D-optimal** | $\max \log \det(\text{FIM})$ | Minimize volume of confidence ellipsoid |
| **A-optimal** | $\min \text{tr}(\text{FIM}^{-1})$ | Minimize average parameter variance |
| **E-optimal** | $\max \lambda_{\min}(\text{FIM})$ | Minimize worst-case variance |
| **ME-optimal** | $\min \kappa(\text{FIM})$ | Balance information across parameters |

## Optimal Experimental Design

`optimal_experiment()` finds design conditions that maximize the chosen
information criterion:

```python
from discopt.doe import optimal_experiment, DesignCriterion

design = optimal_experiment(
    experiment,
    param_values={"k": 2.0},
    design_bounds={"T": (300, 400)},
    criterion=DesignCriterion.D_OPTIMAL,
)
print(design.design)                    # {"T": 387.2}
print(design.predicted_standard_errors) # predicted SE if experiment is run
```

## Constraints on the Runs

Some settings are not allowed even though each input is within its bounds: a run
that costs too much, or two reagents that must never be mixed. State them with
{class}`~discopt.doe.Limit` and {class}`~discopt.doe.NotTogether`:

```python
from discopt.doe import Limit, NotTogether, batch_optimal_experiment

batch = batch_optimal_experiment(
    experiment,
    param_values,
    {"A": (0, 10), "B": (0, 10)},
    n_experiments=4,
    constraints=[
        Limit("3*A + 12*B", upper=50, name="cost"),
        NotTogether("A", "B"),
    ],
)
print(batch.summary())            # lists the active constraints of each run
```

Every run satisfies every constraint, to a relative tolerance of 1e-6 for a
`Limit`. Different runs may use different factors of a `NotTogether`; the one left
out is exactly zero, or at most `tol` with `NotTogether("A", "B", tol=0.1)`. If no
run can satisfy the constraints, the search stops and names the ones that
conflict.

Three more rules say which factors a run contains:

- `AbsentOr("A", 5, 20)`: no A, or between 5 and 20 of it.
- `PresentCount("A", "B", "C", "D", at_most=2)`: at most two of these four. Also
  `at_least=` and `exactly=`.
- `IfThen("A present", "B present")`, `IfThen("T > 80", "p >= 2")`: a requirement that
  holds only under a condition. A run exactly at the condition's limit is free of it.

A rule that can require a factor needs to know how much of it counts as present. That is
the lower end of its `AbsentOr` range, a lower bound above zero, or `present_from=`.

`Steps("T", 5)` allows only multiples of 5, `Steps("T", 5, start=22)` allows 22, 27, ...,
and `Steps("vial", values=[2, 5, 20])` allows only those three. The search first treats
the factor as continuous, then moves to allowed values and tries their neighbors: a good
design, not certainly the best.

### Limits on a response

To limit a *response* rather than a known function of the settings, use
{class}`~discopt.doe.ResponseLimit`. With `confidence`, a run is kept only if the
prediction $\hat y$ stays inside the limit by a margin,

$$\hat y - z_c \sqrt{J M^{-1} J^\top} \ge \text{lower},$$

where $M$ is the information in the data so far (`prior_fim`), $J$ the sensitivity
of the response to the parameters, and $z_c$ the normal quantile. The margin is
first-order. What the confidence covers is your choice:

- By default, the *true mean* response of *each run*, and each side of a two-sided limit,
  separately. Of 20 runs at the limit with confidence 0.95, about one is expected to be
  over it.
- `whole_batch=True`: all runs of the batch at once. The margin grows with the number of
  runs. It is the smaller of Bonferroni's and Scheffé's, so it is on the safe side, and
  `batch_constraints` in the result gives the joint probability itself.
- `measured=True`: the *measured* value, so the measurement noise is part of the margin.
  Combine it with `whole_batch=True` when no reading at all may be over.
- `throughout=True`, for an {class}`~discopt.doe.ODEExperiment`: the whole run from its
  start to the last sampling time, not only the sampling times. An intermediate may peak
  between two samples. `response` may then name a state that is not measured. The limit is
  checked at 101 equally spaced times, so a spike shorter than 1 % of the run can be
  missed. Nothing after the last sample is checked: if the reaction goes on after it, the
  limit does not cover that time.

As text these are `"T <= 400 (confidence 0.95 for the batch, measured)"` and
`"T <= 400 (confidence 0.95, throughout)"`.

```{warning}
The confidence is about the parameters of the model you gave. None of these margins
protects against a model that is wrong. A limit that matters for safety needs a margin
from elsewhere, and an interlock.
```

### Totals

`Limit(..., over="batch")` bounds the total over the runs
designed together, and `over="campaign"` the total over all runs. A Python search does
not know the earlier runs, so take them off with
{func}`~discopt.doe.after_runs`: `constraints=after_runs(constraints, runs)`. The
command line and `optimize_round` do this with the runs in the workbook, including
planned ones without a result.

### Factors that are hard to change

`HardToChange("T", setups=4)` allows four settings of $T$ in a batch, each shared by
several runs; `runs_per_setup=3` limits how many fit in one. Several factors that are set
together go in one rule: `HardToChange("T", "P", setups=4)`.

The runs of a setup share its error. With $\sigma_s^2$ the variance between setups and
$\sigma^2$ that between runs of one setup, `variance_ratio` is $\sigma_s^2/\sigma^2$. The
design, the predicted standard errors and the fit all use it, and the result says how much
the design depends on it. The default is 1. Use 0 for equipment that only holds
the factor at one value and adds no error of its own.

`designs` lists the runs in the order to make them, and `setups` numbers the setup of each.
A workbook has a `setup` column. Runs with the same entry share a setup, also across batches; a blank
entry is a setup of its own. If the experiment went differently, correct that column
before `fit`. When at least 3 degrees of freedom are left between setups, and one within
them, `fit` estimates the ratio and later rounds use it; otherwise it assumes the rule's.
`--setup-ratio` sets it by hand.

### Rules on the runs of a batch together

- `DistinctRecipes(at_most=4)`: a batch of any size from four recipes.
  `DistinctRecipes(replicates=2)`: at least two runs repeat another one, which measures
  the run error without trusting the model.
- `MaxChange("T", 20)`: $T$ changes by at most 20 from one run to the next.
- `CleanAfter("dye", at_most=1)`: a run without dye follows one with dye at most once.
- `MinDistance(0.2)`: any two runs are at least 0.2 apart, with each factor scaled to run
  from 0 to 1.
- `Required({"T": 300, "P": 1}, times=2)`: two runs of the batch are controls, and the others
  are designed around what they tell.

`MaxChange` and `CleanAfter` make the run order part of the design, so do not randomize
it. Randomizing is what normally protects the effects from a slow drift, for example of
the room temperature. The search picks, among the allowed orders, one that mixes little drift
into the effects, and `batch_constraints` says what a steady drift would still do.

These rules hold within one batch: the next one starts with new setups and a new order.
They work in batch, linear and sequential designs. Searches that pick runs one at a time,
such as `optimize_round`, refuse them.

### Runs that fail

A run without a result still says where not to go. `sequential_doe` treats a run whose
response is missing as failed, `failed_runs=` adds earlier ones, and new runs need an
estimated chance of success of at least `avoid_failures` (0.5). Outside that loop, use
the constraint `AvoidFailures(completed, failed)`; on the command line, name the runs:
`discopt doe extend runs.xlsx --failed 7 9`. The chance is a rough interpolation of a
few yes/no outcomes and says nothing about safety.

### How the search works

The same `constraints=` works in the sequential, robust, discrimination and
optimization functions. The search runs once per combination of factors that the
rules allow. With more than 24 combinations ("at most 3 of 8" has 56) it starts from the
most promising ones and swaps factors for as long as that helps, which gives a good
design but not certainly the best. A worked example is in
{doc}`designing-with-constraints`.

## Design Space Exploration

Visualize how FIM metrics vary across the design space:

```python
from discopt.doe import explore_design_space
import numpy as np

result = explore_design_space(
    experiment,
    param_values={"k": 2.0},
    design_ranges={"T": np.linspace(300, 400, 20)},
)
result.plot_sensitivity(criterion="log_det_fim")
```

## Sequential DoE

The most powerful workflow alternates estimation and design:

1. **Estimate** parameters from all collected data
2. **Compute FIM** at current estimates
3. **Design** the next experiment to maximize information gain
4. **Run** the experiment and collect new data
5. Repeat — confidence intervals shrink each round

```python
from discopt.doe import sequential_doe

history = sequential_doe(
    experiment=exp,
    initial_data=data,
    initial_guess={"k": 1.0},
    design_bounds={"T": (300, 400)},
    n_rounds=5,
    run_experiment=my_lab_runner,  # callable that runs real experiments
)
for r in history:
    print(f"Round {r.round}: k={r.estimation.parameters['k']:.3f}")
```

## Identifiability Analysis

Before running experiments, check that parameters are structurally identifiable
from the proposed measurements:

```python
from discopt.doe import check_identifiability

result = check_identifiability(experiment, {"k": 2.0, "A": 5.0})
print(result.is_identifiable)          # True/False
print(result.fim_rank)                 # rank of FIM
print(result.problematic_parameters)   # unidentifiable params
```

## API Reference

Key entry points:

**`discopt.doe`**
- {func}`~discopt.doe.compute_fim` — Fisher Information Matrix via JAX autodiff
- {func}`~discopt.doe.optimal_experiment` — find best experimental conditions,
  optionally subject to {class}`~discopt.doe.Limit`, {class}`~discopt.doe.NotTogether`,
  {class}`~discopt.doe.DesignConstraint` functions or response bounds
- {func}`~discopt.doe.batch_optimal_experiment` — several runs at once (greedy,
  joint or penalized; see {class}`~discopt.doe.BatchStrategy`)
- {func}`~discopt.doe.robust_optimal_experiment` — designs that hold up over
  several parameter guesses
- {func}`~discopt.doe.ode_experiment` — dynamic (ODE) experiments with sampling times
- {func}`~discopt.doe.explore_design_space` — grid evaluation with plotting
- {func}`~discopt.doe.sequential_doe` — full estimate-design loop
- {func}`~discopt.doe.check_identifiability` — parameter identifiability check
- {class}`~discopt.doe.DesignCriterion` — D/A/E/ME/I/G optimality constants
  (I and G average or bound the prediction variance over a design region)
- {class}`~discopt.doe.FIMResult` — FIM with all optimality metrics

**`discopt.estimate`** (base package)
- {class}`~discopt.estimate.Experiment` — base class for experiment definitions
- {class}`~discopt.estimate.ExperimentModel` — annotated model with metadata
- {func}`~discopt.estimate.estimate_parameters` — run parameter estimation

## Comparison with Pyomo.DoE

| Feature | Pyomo.DoE {cite:p}`Wang2022` | discopt.doe |
|---------|------------|-------------|
| Sensitivity Jacobian | Finite differences (relative step $10^{-3}\theta$) | Exact JAX autodiff |
| Design search | One simultaneous NLP solved by Ipopt, single start | Multistart scan + L-BFGS-B / SLSQP |
| Dynamic models | `pyomo.dae` discretization + finite differences | RK4 / trapezoid, or adaptive (stiff) solvers via diffrax; autodiff |
| Multi-experiment (batch) designs | Not supported | Greedy, joint and penalized |
| GPU acceleration | No | Yes (JAX backend) |
| Parameter estimation | Separate package (parmest) | Integrated (`discopt.estimate`) |

A head-to-head comparison against exact references, including where Pyomo.DoE
finds better optima, is in `benchmarks/pyomo_doe_comparison/REPORT.md` in the
repository.
