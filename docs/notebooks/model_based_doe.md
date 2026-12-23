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

To limit a *response* rather than a known function of the settings, use
{class}`~discopt.doe.ResponseLimit`. With `confidence`, a run is kept only if the
prediction $\hat y$ stays inside the limit by a margin,

$$\hat y - z_c \sqrt{J M^{-1} J^\top} \ge \text{lower},$$

where $M$ is the information in the data so far (`prior_fim`), $J$ the sensitivity
of the response to the parameters, and $z_c$ the normal quantile. The margin is
first-order, holds for each run and each side separately, and leaves out the noise of
a single measurement. `Limit(..., over="batch")` bounds the total over the runs
designed together.

The same `constraints=` works in the sequential, robust, discrimination and
optimization functions. The search runs once per combination that `NotTogether`
allows, so it takes longer the more there are. A worked example is in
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
