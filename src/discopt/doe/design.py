"""Optimal experimental design via FIM criterion optimization.

Finds experimental conditions that maximize the information content
of an experiment, as measured by criteria derived from the Fisher
Information Matrix.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence, cast

import numpy as np
from scipy.optimize import minimize

from discopt.doe._design_gradient import criterion_gradient, eigen_objective_gradient
from discopt.doe.batch_rules import BatchRule, BatchSearch, MinDistance, criterion_score
from discopt.doe.constraints import (
    Branch,
    CompiledConstraints,
    Constraint,
    MAX_SEARCHED,
    N_TIMES,
    Prediction,
    ResponsePredictor,
    as_list,
    compile_constraints,
    covariance_factor,
    has_response_limit,
    linear_prediction,
    prior_covariance,
    undefined,
    visit_branches,
)
from discopt.doe.fim import (
    FIMResult,
    ParameterScaledExperiment,
    parameter_scale,
    predict_responses,
    _make_design_gradient_evaluator,
    _make_direct_fim_evaluator,
    compute_fim,
    compute_fim_batch,
)
from discopt.doe.linear_design import log_det, numerically_singular, trace_inverse

# The mixture-constraint geometry lives in discopt.doe.simplex, which has no
# FIM or Experiment dependency — a Scheffé design in a WebAssembly build needs
# these three without being able to import this module at all. Re-exported
# here so the import paths that predate that split keep working.
from discopt.doe.simplex import (
    DesignConstraint,
    project_to_simplex,  # noqa: F401 - re-exported for backwards compatibility
    sample_simplex,  # noqa: F401 - re-exported for backwards compatibility
    sum_constraint,  # noqa: F401 - re-exported for backwards compatibility
)
from discopt.doe.targets import (
    ResolvedTarget,
    Target,
    TargetPrecision,
    _check_target_criterion,
)
from discopt.estimate import Experiment
from discopt.doe._seed import IntSeedLike, normalize_seed

if TYPE_CHECKING:  # DesignRegion is imported lazily where it is built
    from discopt.doe.linear_design import DesignRegion

_SINGULAR_SENTINEL = 1e12


def _is_target(region: Any) -> bool:
    """``region`` is a :class:`~discopt.doe.targets.ResolvedTarget`, not a DesignRegion."""
    return bool(getattr(region, "is_target", False))


class DesignCriterion:
    """Design optimality criteria constants.

    The first four are about the *parameters*: how small the confidence
    ellipsoid is (D), the total variance (A), the worst-determined direction
    (E), how spherical it is (ME). The last two are about *predictions* over a
    region you name, and need one: I is the average variance of the fitted
    response over the region, G its maximum.
    """

    D_OPTIMAL = "determinant"
    A_OPTIMAL = "trace"
    E_OPTIMAL = "min_eigenvalue"
    ME_OPTIMAL = "condition_number"
    I_OPTIMAL = "average_variance"
    G_OPTIMAL = "max_variance"


class BatchStrategy:
    """Strategies for batch / parallel experimental design."""

    GREEDY = "greedy"
    JOINT = "joint"
    PENALIZED = "penalized"


@dataclass
class DesignResult:
    """Result of optimal experimental design.

    Attributes
    ----------
    design : dict[str, float]
        Optimal values for each design input.
    fim_result : FIMResult
        FIM at the optimal design.
    criterion_value : float
        Value of the optimized design criterion.
    target : ResolvedTarget or None
        The target the criterion was evaluated on, when one was given.
    active_constraints : list of str or None
        With ``constraints``: those that restrict this run (limits reached, and
        which factors a ``NotTogether`` left out).
    """

    design: dict[str, float]
    fim_result: FIMResult
    criterion_value: float
    target: ResolvedTarget | None = None
    active_constraints: list[str] | None = None

    def target_precision(self) -> TargetPrecision | None:
        """Predicted precision of the targets if this experiment is run."""
        return None if self.target is None else self.target.precision(self.fim)

    @property
    def fim(self) -> np.ndarray:
        """Fisher Information Matrix at optimal design."""
        return self.fim_result.fim

    @property
    def parameter_covariance(self) -> np.ndarray:
        """Predicted parameter covariance if this experiment is run."""
        try:
            return np.linalg.inv(self.fim)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(self.fim)

    @property
    def predicted_standard_errors(self) -> np.ndarray:
        """Predicted standard errors for each parameter."""
        return np.sqrt(np.diag(self.parameter_covariance))

    @property
    def metrics(self) -> dict[str, float]:
        """All optimality metrics."""
        return self.fim_result.metrics

    def summary(self) -> str:
        """Human-readable summary of the optimal design."""
        lines = ["Optimal Experimental Design", "=" * 50]
        for name, val in self.design.items():
            lines.append(f"  {name:>15s} = {val:.6g}")
        lines.append("")
        m = self.metrics
        lines.append(f"  D-opt (log det FIM) = {m['log_det_fim']:.4g}")
        lines.append(f"  A-opt (trace FIM⁻¹) = {m['trace_fim_inv']:.4g}")
        lines.append(f"  E-opt (min eigenval) = {m['min_eigenvalue']:.4g}")
        lines.append(f"  Condition number     = {m['condition_number']:.4g}")
        lines.append("")
        se = self.predicted_standard_errors
        for i, name in enumerate(self.fim_result.parameter_names):
            lines.append(f"  SE({name}) = {se[i]:.4g}")
        if self.target is not None:
            lines += ["", self.target.precision(self.fim).summary()]
        if self.active_constraints:
            lines += ["", "  Active constraints:"]
            lines += [f"    {text}" for text in self.active_constraints]
        return "\n".join(lines)


@dataclass
class BatchDesignResult:
    """Result of joint / batch optimal experimental design.

    Attributes
    ----------
    designs : list[dict[str, float]]
        Optimal values for each of the ``N`` designs in the batch.
    fim_results : list[FIMResult]
        Per-experiment FIMs, each computed without the prior or other
        batch members folded in (so ``sum(r.fim for r in fim_results)
        + prior_fim == joint_fim``). Runs that share the error of a setup
        (``setups``) say less together than these add up to.
    joint_fim : numpy.ndarray
        Sum of per-experiment FIMs plus ``prior_fim`` (if supplied).
        This is the FIM that the chosen criterion was evaluated on.
    criterion_value : float
        Value of the optimized design criterion on ``joint_fim``.
    strategy : str
        Name of the batch strategy used (see :class:`BatchStrategy`).
    per_round_criterion : list[float] or None
        For greedy / penalized strategies, the criterion value after
        each successive pick. ``None`` for the joint strategy and under rules on
        the runs together.
    target : ResolvedTarget or None
        The target the criterion was evaluated on, when one was given.
    active_constraints : list of list of str, or None
        With ``constraints``: for each run, those that restrict it.
    batch_constraints : list of str, or None
        The limits on a total over the batch, each with the total reached, and the
        rules on the runs together.
    setups : list of int, or None
        The setup of each run, numbered from 1, under a
        :class:`~discopt.doe.batch_rules.HardToChange` rule.
    """

    designs: list[dict[str, float]]
    fim_results: list[FIMResult]
    joint_fim: np.ndarray
    criterion_value: float
    strategy: str
    per_round_criterion: list[float] | None = None
    target: ResolvedTarget | None = None
    active_constraints: list[list[str]] | None = None
    batch_constraints: list[str] | None = None
    setups: list[int] | None = None

    def target_precision(self) -> TargetPrecision | None:
        """Predicted precision of the targets after running the full batch."""
        return None if self.target is None else self.target.precision(self.joint_fim)

    @property
    def n_experiments(self) -> int:
        return len(self.designs)

    @property
    def parameter_covariance(self) -> np.ndarray:
        """Predicted parameter covariance after running the full batch."""
        try:
            return np.linalg.inv(self.joint_fim)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(self.joint_fim)

    @property
    def predicted_standard_errors(self) -> np.ndarray:
        """Predicted standard errors for each parameter."""
        return np.sqrt(np.diag(self.parameter_covariance))

    @property
    def metrics(self) -> dict[str, float]:
        """All optimality metrics evaluated on the joint FIM."""
        return _metrics_from_fim(self.joint_fim)

    @property
    def parameter_names(self) -> list[str]:
        return self.fim_results[0].parameter_names if self.fim_results else []

    def to_design_result(self) -> DesignResult:
        """Return a single-experiment ``DesignResult`` view (requires N=1)."""
        if self.n_experiments != 1:
            raise ValueError(
                f"to_design_result requires n_experiments == 1, got {self.n_experiments}"
            )
        return DesignResult(
            design=self.designs[0],
            fim_result=self.fim_results[0],
            criterion_value=self.criterion_value,
            target=self.target,
            active_constraints=self.active_constraints[0] if self.active_constraints else None,
        )

    def summary(self) -> str:
        """Human-readable summary of the batch design."""
        lines = [
            f"Batch Optimal Design (N={self.n_experiments}, strategy={self.strategy})",
            "=" * 60,
        ]
        for i, design in enumerate(self.designs):
            lines.append(f"  Experiment {i + 1}:")
            for name, val in design.items():
                lines.append(f"    {name:>15s} = {val:.6g}")
        lines.append("")
        m = self.metrics
        lines.append(f"  D-opt (log det joint FIM) = {m['log_det_fim']:.4g}")
        lines.append(f"  A-opt (trace joint FIM⁻¹) = {m['trace_fim_inv']:.4g}")
        lines.append(f"  E-opt (min eigenval)      = {m['min_eigenvalue']:.4g}")
        lines.append(f"  Condition number          = {m['condition_number']:.4g}")
        lines.append("")
        se = self.predicted_standard_errors
        for i, name in enumerate(self.parameter_names):
            lines.append(f"  SE({name}) = {se[i]:.4g}")
        if self.target is not None:
            lines += ["", self.target.precision(self.joint_fim).summary()]
        if self.active_constraints and any(self.active_constraints):
            lines += ["", "  Active constraints:"]
            for i, texts in enumerate(self.active_constraints):
                lines += [f"    Experiment {i + 1}: {text}" for text in texts]
        if self.batch_constraints:
            lines += ["", "  Limits on the batch:"]
            lines += [f"    {text}" for text in self.batch_constraints]
        return "\n".join(lines)


def _metrics_from_fim(fim: np.ndarray) -> dict[str, float]:
    """All optimality metrics computed from a raw FIM matrix."""
    tr_inv = trace_inverse(fim)
    return {
        "log_det_fim": log_det(fim),
        "trace_fim_inv": tr_inv,
        "min_eigenvalue": float(np.min(np.linalg.eigvalsh(fim))),
        "condition_number": float(np.linalg.cond(fim)),
    }


PREDICTION_CRITERIA = (DesignCriterion.I_OPTIMAL, DesignCriterion.G_OPTIMAL)


def _criterion_from_fim(
    fim: np.ndarray,
    criterion: str,
    region: "DesignRegion | None" = None,
    *,
    smooth: bool = False,
) -> float:
    """Evaluate a design criterion directly on a FIM matrix.

    ``region`` is required for the prediction criteria and ignored by the
    others. ``smooth=True`` asks G for its soft maximum, a differentiable
    stand-in the local optimizer can follow; the exact maximum is piecewise and
    a gradient search stalls on its kinks. Report the exact one.

    ``region`` may instead be a resolved target (see :mod:`discopt.doe.targets`),
    in which case the criterion is evaluated on the targets' covariance.
    """
    if _is_target(region):
        return region.criterion(fim, criterion, smooth=smooth)
    if criterion in PREDICTION_CRITERIA:
        if region is None:
            raise ValueError(
                f"criterion {criterion!r} predicts over a region, so it needs one: pass "
                "prediction_bounds or prediction_points (see experiment_region)"
            )
        if criterion == DesignCriterion.I_OPTIMAL:
            return region.average_variance(fim)
        return region.soft_max_variance(fim) if smooth else region.max_variance(fim)
    metrics = _metrics_from_fim(fim)
    if criterion == DesignCriterion.D_OPTIMAL:
        return metrics["log_det_fim"]
    elif criterion == DesignCriterion.A_OPTIMAL:
        return metrics["trace_fim_inv"]
    elif criterion == DesignCriterion.E_OPTIMAL:
        return metrics["min_eigenvalue"]
    elif criterion == DesignCriterion.ME_OPTIMAL:
        return metrics["condition_number"]
    else:
        raise ValueError(f"Unknown criterion: {criterion!r}")


def experiment_region(
    experiment: Experiment,
    param_values: Mapping[str, float],
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    points: Sequence[Mapping[str, float]] | None = None,
    n_points: int = 256,
    seed: IntSeedLike = 0,
    constraints: Sequence[Constraint] | None = None,
) -> "DesignRegion":
    """Where a design has to predict well, for the I and G criteria.

    For a model nonlinear in its parameters the row ``f(x)`` that the
    prediction variance is built from is the *sensitivity* row
    ``dy/dtheta`` at ``x``, evaluated at the nominal parameters -- the same
    rows the FIM is assembled from. This computes them once for every point in
    the region, which is what makes an I- or G-optimal search affordable: they
    depend on the nominals and the region, never on the design being searched,
    so each candidate costs one solve against a precomputed matrix.

    An experiment with several responses (a dynamic experiment measuring a
    state at four times has four) contributes one row per response per point,
    so I averages over points *and* responses, and G takes the worst of them.

    Parameters
    ----------
    experiment, param_values
        The experiment and the nominal parameters the sensitivities are taken
        at, as for :func:`~discopt.doe.compute_fim`.
    bounds : mapping, optional
        Box to sample the region from, usually the design bounds.
    points : sequence of mapping, optional
        Explicit points, used as given instead of sampling.
    n_points, seed
        Sample size and seed when sampling from ``bounds``.
    constraints : a constraint or a list of them, optional
        Sample only runs that satisfy these, so that the criterion does not
        reward predicting well where no run is allowed. With ``NotTogether`` the
        points are shared equally between the allowed combinations. Limits on the
        total of a batch do not restrict it. Explicit
        ``points`` are used as given.

    ``seed`` is a non-negative integer, or a ``numpy.random.Generator`` from which one integer is
    drawn (so two calls with one generator give two different results).
    """
    seed = normalize_seed(seed)
    from discopt.doe.linear_design import DesignRegion
    from discopt.doe.prediction import region_points

    if points is None:
        if not bounds:
            raise ValueError("give either bounds to sample the region from, or points")
        names = list(bounds)
        compiled = _compile(constraints, bounds, experiment, param_values)
        compiled = None if compiled is None else compiled.relaxed()
        if compiled is not None:
            compiled = compiled.per_run()  # a point of the region is not one of a batch
        if compiled is None:
            points = region_points(names, int(n_points), bounds=bounds, seed=seed)
        else:
            rng = np.random.default_rng(seed)
            X = compiled.sample(
                int(n_points), lambda box, k: rng.uniform(box[:, 0], box[:, 1], (k, len(box)))
            )
            points = [dict(zip(names, map(float, x))) for x in X]
    rows = [dict(r) for r in points]
    if not rows:
        raise ValueError("the prediction region has no points")
    names = list(rows[0])

    results = compute_fim_batch(experiment, dict(param_values), rows)
    jac = np.stack([np.atleast_2d(np.asarray(r.jacobian, dtype=float)) for r in results])
    n_points_actual, n_responses, n_par = jac.shape
    flat = jac.reshape(n_points_actual * n_responses, n_par)
    coords = np.array([[float(r[n]) for n in names] for r in rows], dtype=float)
    repeated = np.repeat(coords, n_responses, axis=0)
    weights = np.full(flat.shape[0], 1.0 / flat.shape[0])
    return DesignRegion(flat, weights, flat, repeated, repeated, "sensitivity")


def _resolve_target(
    target: Target | ResolvedTarget | None,
    experiment: Experiment,
    param_values: Mapping[str, float],
    criterion: str,
    prediction_region: Any,
    prediction_points: Any,
) -> ResolvedTarget | None:
    """Turn ``target=`` into the matrix the searches evaluate, and check it fits."""
    if target is None:
        return None
    if prediction_region is not None or prediction_points is not None:
        raise ValueError(
            "a target replaces the prediction region; to target predictions over a region "
            "use Target.region(bounds=..., points=...) (combinable with other targets)"
        )
    if isinstance(target, Target):
        resolved = target.resolve(experiment, param_values)
        if isinstance(experiment, ParameterScaledExperiment):
            # The FIM is taken w.r.t. φ = θ / s, so ∂ψ/∂φ = S ∂ψ/∂θ. (A
            # ResolvedTarget is taken as already in the FIM's coordinates.)
            resolved = dataclasses.replace(resolved, K=experiment.scale[:, None] * resolved.K)
    elif isinstance(target, ResolvedTarget):
        resolved = target
    else:
        raise TypeError(f"target must be a Target or ResolvedTarget, got {type(target).__name__}")
    _check_target_criterion(resolved, criterion)
    return resolved


def _warn_if_target_not_estimable(fim: np.ndarray, target: ResolvedTarget) -> None:
    import warnings

    prec = target.precision(fim)
    if not prec.estimable:
        warnings.warn(
            f"the FIM at the optimal design does not identify the targets {target.names}: "
            "no candidate design makes them estimable. Add a prior_fim from other "
            "experiments, design a batch (batch_optimal_experiment), or reduce the targets.",
            stacklevel=3,
        )


def optimal_experiment(
    experiment: Experiment,
    param_values: dict[str, float],
    design_bounds: dict[str, tuple[float, float]],
    *,
    criterion: str = DesignCriterion.D_OPTIMAL,
    prior_fim: np.ndarray | None = None,
    equality_constraints: Sequence[DesignConstraint] | None = None,
    inequality_constraints: Sequence[DesignConstraint] | None = None,
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None = None,
    prediction_region: "DesignRegion | None" = None,
    prediction_points: Sequence[Mapping[str, float]] | None = None,
    n_prediction_points: int = 256,
    n_starts: int = 10,
    local_refine: bool = True,
    n_refine: int = 4,
    initial_designs: Sequence[Mapping[str, float]] | None = None,
    response_bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    scale_parameters: bool = False,
    target: Target | ResolvedTarget | None = None,
    seed: IntSeedLike = 42,
    constraints: Sequence[Constraint] | None = None,
) -> DesignResult:
    """Find optimal experimental conditions by maximizing information gain.

    Evaluates the FIM criterion at multiple starting points within the
    design bounds and refines the best candidate with a bounded local
    solver. When constraints are supplied, the refiner switches to SLSQP.

    Parameters
    ----------
    experiment : Experiment
        Experiment definition.
    param_values : dict[str, float]
        Current best parameter estimates (nominal values).
    design_bounds : dict[str, tuple[float, float]]
        Bounds on each design input variable.
    criterion : str, default DesignCriterion.D_OPTIMAL
        Design criterion: ``"determinant"`` (D), ``"trace"`` (A),
        ``"min_eigenvalue"`` (E), ``"condition_number"`` (ME),
        ``"average_variance"`` (I) or ``"max_variance"`` (G). The last two are
        about predictions rather than parameters, so they need a region to
        predict over: by default the design bounds, sampled at
        ``n_prediction_points``, or give ``prediction_points`` or a
        ``prediction_region`` built with :func:`experiment_region`.
    prediction_region : DesignRegion, optional
        A region built once with :func:`experiment_region`, to reuse across
        calls. Only the I and G criteria read it.
    prediction_points : sequence of mapping, optional
        Explicit points to predict at, instead of sampling the design bounds.
    n_prediction_points : int, default 256
        Sample size when the region is sampled from the design bounds.
    prior_fim : numpy.ndarray, optional
        Prior FIM from previous experiments.
    equality_constraints : sequence of callable, optional
        Constraints ``g(design) == 0``. For mixture designs use
        :func:`sum_constraint`.
    inequality_constraints : sequence of callable, optional
        Constraints ``h(design) >= 0`` (scipy SLSQP convention).
    constraints : a constraint or a list of them, optional
        Constraints given as data rather than functions:
        ``[Limit("3*A + 12*B", upper=50), NotTogether("A", "B")]``. A
        :class:`~discopt.doe.Limit` acts like the matching callable constraint.
        For :class:`~discopt.doe.NotTogether` the search runs once per allowed
        combination and the best result is kept, so the time grows with their
        number. Can be combined with the callables above. The default region of
        the I and G criteria then holds only runs that satisfy ``constraints``
        (the callables do not restrict it).
        A :class:`~discopt.doe.ResponseLimit` limits what the model predicts at
        ``param_values``; its ``confidence`` takes the parameter uncertainty from
        ``prior_fim``. A limit on a batch total applies here to this one run.
        Constraints that no run can satisfy
        raise ``ValueError`` naming the ones that conflict.
    feasible_projection : callable, optional
        Maps a raw candidate to a constraint-feasible candidate. Used to
        seed the multi-start with feasible points. For mixture designs
        pass a partial of :func:`project_to_simplex`.
    n_starts : int, default 10
        Number of random starting points to evaluate.
    local_refine : bool, default True
        If True, refine the best multi-start candidate with
        scipy.optimize.minimize (L-BFGS-B without constraints, SLSQP
        when ``equality_constraints`` or ``inequality_constraints`` are
        supplied).
    initial_designs : sequence of mapping, optional
        Designs to add to the multi-start candidates -- the current operating
        point, a design from a previous round, a literature design. In a
        high-dimensional design space random starts rarely land in the basin
        of a good design that is already known. Values are clipped to
        ``design_bounds``; every design input must be given.
    response_bounds : mapping name -> (lower, upper), optional
        Bounds on *predicted responses* at the nominal parameters -- what the
        experiment does, not how it is set: a maximum temperature, a minimum
        conversion, a concentration limit (``None`` for an open side). Each
        becomes an inequality constraint evaluated with
        :func:`~discopt.doe.predict_responses`. For a quantity that is not
        measured, or any other function of the predictions, write the
        constraint yourself in ``inequality_constraints`` with
        ``predict_responses`` inside.
    scale_parameters : bool, default False
        Evaluate the criterion on the FIM of the *relative* parameters,
        ``S F S`` with ``S = diag(|θ_nominal|)`` (pyomo.doe's
        ``scale_nominal_param_value``). A-, E- and ME-optimal designs depend on
        the parameters' units and change; D-, I- and G-optimal ones do not.
        ``prior_fim`` stays in unscaled units (it is scaled with the FIM), the
        returned ``fim_result`` is unscaled, and ``criterion_value`` is the
        scaled criterion that was optimized.
    target : Target or ResolvedTarget, optional
        Evaluate ``criterion`` on the precision of chosen targets instead of
        all parameters: a parameter subset (the rest are nuisance), weighted
        parameters, linear combinations, or model outputs at operating points
        (see :class:`~discopt.doe.Target`). ``"trace"`` becomes the weighted
        variance sum ``Σ w_j Var(ψ_j)``, ``"determinant"`` ``-log det Σ_ψ``,
        ``"min_eigenvalue"`` the smallest eigenvalue of ``Σ_ψ⁻¹``, and
        ``"max_variance"`` the largest weighted variance. The targets'
        precision is in ``result.target_precision()``. Targeted criteria do
        not depend on parameter units, so ``scale_parameters`` is ignored.
        With a singular ``prior_fim``, a target can be estimable but improvable
        only by *replicating* a run already made (the criterion then jumps at
        exactly that point, and no local search finds it): pass those runs as
        ``initial_designs`` so they are candidates. The batch searches do this
        for their own earlier picks.
    n_refine : int, default 4
        Number of the best-scoring multi-start candidates the local solver is
        started from (unconstrained problems); the best refined design wins.
        Refining only the single best candidate lands in a local optimum
        whenever the criterion is multimodal in the design, and can stall
        outright when the first step reaches a singular region.
    seed : int or numpy.random.Generator, default 42
        Random seed for reproducibility.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different results). Must be non-negative.

    Returns
    -------
    DesignResult
        Optimal design, FIM, and metrics.
    """
    seed = normalize_seed(seed)
    if response_bounds:
        inequality_constraints = list(inequality_constraints or []) + _response_bound_constraints(
            experiment, param_values, response_bounds
        )
    resolved = _resolve_target(
        target, experiment, param_values, criterion, prediction_region, prediction_points
    )
    if resolved is not None:
        scale_parameters = False  # targeted criteria are invariant to parameter scaling
    if scale_parameters and not isinstance(experiment, ParameterScaledExperiment):
        wrapped = ParameterScaledExperiment(experiment, parameter_scale(experiment, param_values))
        res = optimal_experiment(
            wrapped,
            param_values,
            design_bounds,
            criterion=criterion,
            prior_fim=prior_fim,
            equality_constraints=equality_constraints,
            inequality_constraints=inequality_constraints,
            feasible_projection=feasible_projection,
            prediction_region=prediction_region,
            prediction_points=prediction_points,
            n_prediction_points=n_prediction_points,
            n_starts=n_starts,
            local_refine=local_refine,
            n_refine=n_refine,
            initial_designs=initial_designs,
            seed=seed,
            constraints=constraints,
        )
        return dataclasses.replace(res, fim_result=wrapped.unscaled(res.fim_result))
    design_names = list(design_bounds.keys())
    prior_fim = _validate_design_problem(experiment, param_values, design_bounds, prior_fim)
    eq = list(equality_constraints) if equality_constraints else []
    ineq = list(inequality_constraints) if inequality_constraints else []
    compiled = _compile(constraints, design_bounds, experiment, param_values, prior_fim)
    if compiled is not None:
        if criterion in PREDICTION_CRITERIA and resolved is None and prediction_region is None:
            # Once, over all the branches: they must be judged on the same region.
            prediction_region = experiment_region(
                experiment,
                param_values,
                bounds=None if prediction_points is not None else design_bounds,
                points=prediction_points,
                n_points=n_prediction_points,
                seed=seed,
                constraints=compiled.per_run().relaxed(),
            )
        found = _search_branches(
            experiment,
            param_values,
            compiled.relaxed(),
            design_bounds,
            criterion,
            prior_fim,
            resolved if resolved is not None else prediction_region,
            feasible_projection,
            initial_designs,
            lambda bounds, projection, initial: optimal_experiment(
                experiment,
                param_values,
                bounds,
                criterion=criterion,
                prior_fim=prior_fim,
                equality_constraints=eq + bounds.equality,
                inequality_constraints=ineq + bounds.inequality,
                feasible_projection=projection,
                prediction_region=prediction_region,
                n_starts=n_starts,
                local_refine=local_refine,
                n_refine=n_refine,
                initial_designs=initial,
                target=resolved,
                seed=seed,
            ),
        )
        if not compiled.stepped:
            return found
        region = resolved if resolved is not None else prediction_region
        [design], [fim], value = _settle(
            experiment,
            param_values,
            compiled,
            [found.design],
            criterion,
            prior_fim,
            region,
            eq,
            ineq,
        )
        return dataclasses.replace(
            found,
            design=design,
            fim_result=compute_fim(experiment, param_values, design, prior_fim=prior_fim),
            criterion_value=value,
            active_constraints=compiled.active(design),
        )
    constrained = bool(eq or ineq)
    candidates = _multi_start_candidates(
        design_bounds, n_starts, seed, projection=feasible_projection
    )
    initial_designs = list(initial_designs or ())
    if criterion in (DesignCriterion.E_OPTIMAL, DesignCriterion.ME_OPTIMAL):
        # E and ME are nonsmooth (eigenvalues cross) and near-flat around the
        # nearly singular designs random candidates tend to be, so a gradient
        # refinement from them does not move (bi-exponential sampling times:
        # E = 1e-7 against an optimum of 120). The D-optimal design spreads
        # information over every direction and sits in the right basin, so it
        # joins the candidates.
        import warnings

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d_seed = optimal_experiment(
                    experiment,
                    param_values,
                    design_bounds,
                    criterion=DesignCriterion.D_OPTIMAL,
                    prior_fim=prior_fim,
                    equality_constraints=eq,
                    inequality_constraints=ineq,
                    feasible_projection=feasible_projection,
                    n_starts=n_starts,
                    local_refine=local_refine,
                    n_refine=n_refine,
                    initial_designs=initial_designs,
                    target=resolved,
                    seed=seed,
                )
            initial_designs.append(d_seed.design)
        except Exception:  # noqa: BLE001 - the E/ME search runs without the seed
            pass
    for given in initial_designs:
        missing = [n for n in design_names if n not in given]
        if missing:
            raise ValueError(f"initial design {dict(given)} is missing design inputs {missing}")
        candidates.append(
            {
                n: float(np.clip(float(given[n]), design_bounds[n][0], design_bounds[n][1]))
                for n in design_names
            }
        )
    if constrained:
        # Random points in the box rarely satisfy the constraints (four
        # sampling times summing to <= 5 in [0.05, 30]^4: essentially never), so
        # add each infeasible candidate's projection onto the feasible set.
        # Without feasible seeds the refinement starts from one infeasible point
        # and whatever feasible corner SLSQP reaches first is accepted. Points a
        # feasible_projection already made feasible are left alone.
        candidates = candidates + _project_candidates(candidates, design_bounds, eq, ineq)

    # Best-by-criterion candidate, ignoring constraints — used only as the
    # SLSQP refinement seed. The scan ranks purely by the criterion, so when
    # constraints are present this incumbent is typically infeasible and must
    # not be returned as-is.
    region = prediction_region if resolved is None else resolved
    if criterion in PREDICTION_CRITERIA and region is None:
        # The sensitivity rows depend on the nominals and the region only, so
        # they are computed once here and reused by every candidate evaluation.
        region = experiment_region(
            experiment,
            param_values,
            bounds=None if prediction_points is not None else design_bounds,
            points=prediction_points,
            n_points=n_prediction_points,
            seed=seed,
        )

    def singular_everywhere() -> DesignResult | None:
        return _search_with_ridge(
            experiment,
            param_values,
            design_bounds,
            criterion,
            prior_fim,
            resolved,
            lambda ridged: optimal_experiment(
                experiment,
                param_values,
                design_bounds,
                criterion=criterion,
                prior_fim=ridged,
                equality_constraints=eq,
                inequality_constraints=ineq,
                feasible_projection=feasible_projection,
                n_starts=n_starts,
                local_refine=local_refine,
                n_refine=n_refine,
                initial_designs=initial_designs,
                seed=seed,
            ),
        )

    seed_design, scan_criterion, scan_fim_result = _scan_candidates(
        experiment, param_values, candidates, criterion, prior_fim, region
    )
    if seed_design is None or scan_fim_result is None:
        # Re-evaluate one candidate to surface the underlying failure (a bad
        # parameter name, a shape mismatch, ...) instead of a generic message.
        # _scan_candidates swallows the batch exception to stay robust.
        try:
            compute_fim(experiment, param_values, candidates[0], prior_fim=prior_fim)
        except Exception as e:  # noqa: BLE001 -- surfaced as the cause below
            raise RuntimeError(
                "No feasible design point found; the FIM could not be evaluated "
                "at any candidate (see the chained error for the cause)."
            ) from e
        if resolved is not None:
            raise RuntimeError(
                f"No candidate design makes the targets {resolved.names} estimable on its "
                "own. Pass a prior_fim from earlier experiments, or design a batch with "
                "batch_optimal_experiment, so that the information can accumulate."
            )
        ranked = singular_everywhere()
        if ranked is not None:
            _warn_if_singular(ranked.fim_result.fim, ranked.fim_result.parameter_names)
            return ranked
        raise RuntimeError("No feasible design point found")

    if not constrained:
        best_design, best_criterion, best_fim_result = (
            seed_design,
            scan_criterion,
            scan_fim_result,
        )
    else:
        # Restrict the incumbent result to constraint-feasible candidates.
        feasible = [c for c in candidates if _is_feasible(c, eq, ineq)]
        if feasible:
            best_design, best_criterion, best_fim_result = _scan_candidates(
                experiment, param_values, feasible, criterion, prior_fim, region
            )
        else:
            best_design = None
            best_criterion = -np.inf if _is_maximization(criterion) else np.inf
            best_fim_result = None

    if local_refine:
        seeds = [seed_design]
        if n_refine > 1:
            pool = (
                [c for c in candidates if _is_feasible(c, eq, ineq)] if constrained else candidates
            )
            top = _top_candidates(
                experiment, param_values, pool, criterion, prior_fim, region, n_refine
            )
            if constrained:
                seeds = top + ([seed_design] if seed_design not in top else [])
            else:
                seeds = top or [seed_design]
        refined = None
        for start in seeds:
            attempt = _refine_single_design(
                experiment,
                param_values,
                start,
                design_names,
                design_bounds,
                criterion,
                prior_fim,
                region=region,
                equality_constraints=eq,
                inequality_constraints=ineq,
            )
            # SLSQP does not guarantee exact feasibility. Drop an infeasible
            # attempt here: it often looks best, and would displace feasible ones.
            if attempt is None or (constrained and not _is_feasible(attempt[0], eq, ineq)):
                continue
            if refined is None or _is_better(attempt[1], refined[1], criterion):
                refined = attempt
        if refined is not None:
            if best_design is None or _is_better(refined[1], best_criterion, criterion):
                best_design, best_criterion, best_fim_result = refined

        # Constrained fallback: refining only the best-by-criterion seed can
        # fail when that seed is far from the feasible set — SLSQP may report
        # "incompatible constraints" and diverge to a singular corner (observed
        # on some BLAS/LAPACK builds, e.g. macOS/Accelerate), leaving no
        # feasible design even though one exists. Before giving up, retry SLSQP
        # from every candidate and keep the best feasible result.
        if constrained and best_design is None:
            fallback = _best_feasible_refinement(
                experiment,
                param_values,
                candidates,
                design_names,
                design_bounds,
                criterion,
                prior_fim,
                eq,
                ineq,
                region,
            )
            if fallback is not None:
                best_design, best_criterion, best_fim_result = fallback

    if best_design is None or best_fim_result is None:
        # Only designs that break the constraints may identify every parameter.
        if any(_is_feasible(c, eq, ineq) for c in candidates):
            ranked = singular_everywhere()
            if ranked is not None:
                _warn_if_singular(ranked.fim_result.fim, ranked.fim_result.parameter_names)
                return ranked
        raise RuntimeError(
            "No constraint-feasible design point found. Pass "
            "feasible_projection (e.g. a partial of project_to_simplex) to "
            "seed the multi-start with constraint-satisfying candidates."
        )

    if resolved is not None:
        _warn_if_target_not_estimable(best_fim_result.fim, resolved)
    else:
        _warn_if_singular(best_fim_result.fim, best_fim_result.parameter_names)
    _warn_if_integration_inaccurate(experiment, param_values, [best_design])

    return DesignResult(
        design=best_design,
        fim_result=best_fim_result,
        criterion_value=best_criterion,
        target=resolved,
    )


def _search_with_ridge(
    experiment: Experiment,
    param_values: dict[str, float],
    design_bounds: dict[str, tuple[float, float]],
    criterion: str,
    prior_fim: np.ndarray | None,
    target: ResolvedTarget | None,
    search: Callable[[np.ndarray], DesignResult],
) -> DesignResult | None:
    """The D-optimal ``search`` where every design has a singular FIM, so all score ``-inf``.

    The designs still differ in what they say about the parameters they do
    identify, so ``search(prior)`` ranks them against a small ridge. The result
    has the exact FIM. ``None`` if a ridge is not the remedy.
    """
    import warnings

    prior = _ridged_prior(experiment, param_values, design_bounds, criterion, prior_fim, target)
    if prior is None:
        return None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="the FIM at the optimal design")
        found = search(prior)
    fim_result = compute_fim(experiment, param_values, found.design, prior_fim=prior_fim)
    return dataclasses.replace(
        found, fim_result=fim_result, criterion_value=_evaluate_criterion(fim_result, criterion)
    )


def _ridged_prior(
    experiment: Experiment,
    param_values: dict[str, float],
    design_bounds: dict[str, tuple[float, float]],
    criterion: str,
    prior_fim: np.ndarray | None,
    region: Any,
) -> np.ndarray | None:
    """A prior that makes singular designs comparable by log det, or ``None``.

    ``None`` if the prior is not singular, which also ends the recursion of a
    search that calls itself with the result.
    """
    if criterion != DesignCriterion.D_OPTIMAL or _is_target(region):
        return None
    if prior_fim is not None and not numerically_singular(prior_fim):
        return None
    ridge = _selection_ridge(experiment, param_values, design_bounds)
    return None if ridge is None else _selection_prior(prior_fim, ridge)


def _branch_projection(
    branch: Mapping[str, tuple[float, float]],
    design_bounds: Mapping[str, tuple[float, float]],
    projection: Callable[[dict[str, float]], dict[str, float]] | None,
) -> Callable[[dict[str, float]], dict[str, float]] | None:
    """The user's projection, unless the branch fixes factors it does not know about.

    ``project_to_simplex`` would give an absent factor a share again. It only
    seeds the search, which without it projects the candidates itself.
    """
    whole = all(tuple(branch[n]) == tuple(map(float, design_bounds[n])) for n in branch)
    return projection if whole else None


def _fim_undefined(
    experiment: Experiment, param_values: dict[str, float], design: dict[str, float]
) -> bool:
    """Whether the model has no finite FIM at ``design`` (singular is fine)."""
    try:
        fim = compute_fim(experiment, param_values, design).fim
    except Exception:  # noqa: BLE001 - any failure to evaluate
        return True
    return not np.all(np.isfinite(fim))


def _branch_fims(
    experiment: Experiment,
    param_values: dict[str, float],
    compiled: CompiledConstraints,
) -> list[list[np.ndarray]]:
    """Each branch's Fisher information at its witness and a few random runs.

    A cheap look at every branch, to choose the ones worth searching when there
    are too many to search them all.
    """
    rng = np.random.default_rng(0)
    per_branch = max(2, min(16, 2000 // len(compiled.branches)))
    runs: list[dict[str, float]] = []
    owner: list[int] = []
    for k, witness in enumerate(compiled.witnesses):
        X = compiled.sample_branch(k, per_branch, lambda box, n: _draw_uniform(box, n, rng))
        here = [witness, *(dict(zip(compiled.names, map(float, x))) for x in X)]
        runs += here
        owner += [k] * len(here)
    results: list[FIMResult | None]
    try:
        results = list(compute_fim_batch(experiment, param_values, runs))
    except Exception:  # noqa: BLE001 - one run may have no model value
        results = []
        for run in runs:
            try:
                results.append(compute_fim(experiment, param_values, run))
            except Exception:  # noqa: BLE001
                results.append(None)
    fims: list[list[np.ndarray]] = [[] for _ in compiled.branches]
    for k, result in zip(owner, results):
        if result is not None and np.all(np.isfinite(result.fim)):
            fims[k].append(np.asarray(result.fim))
    return fims


def _draw_uniform(box: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(box[:, 0], box[:, 1], size=(n, len(box)))


def _best_value(
    fims: Sequence[np.ndarray], prior: np.ndarray | None, criterion: str, region: Any
) -> float:
    """The best criterion value over ``fims``, each added to ``prior``; smaller is better."""
    best = np.inf
    for fim in fims:
        try:
            value = _criterion_from_fim(fim if prior is None else fim + prior, criterion, region)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
        if np.isfinite(value):
            best = min(best, -value if _is_maximization(criterion) else value)
    return best


def _branch_guess(
    experiment: Experiment,
    param_values: dict[str, float],
    compiled: CompiledConstraints,
    design_bounds: Mapping[str, tuple[float, float]],
    criterion: str,
    prior_fim: np.ndarray | None,
    region: Any,
) -> Callable[[int], float]:
    """``guess(k)`` for :func:`visit_branches`, which calls it only with many branches."""
    if len(compiled.branches) <= MAX_SEARCHED:
        return lambda k: 0.0
    fims = _branch_fims(experiment, param_values, compiled)
    # One run rarely identifies every parameter, so rank against a ridged prior.
    ridge = _selection_ridge(experiment, param_values, dict(design_bounds))
    prior = _selection_prior(prior_fim, ridge)
    return lambda k: _best_value(fims[k], prior, criterion, region)


# Added to the value of a branch where no design identifies every parameter, so
# that it ranks behind every branch where one does.
_SINGULAR_BRANCH = 1e9


def _search_branches(
    experiment: Experiment,
    param_values: dict[str, float],
    compiled: CompiledConstraints,
    design_bounds: Mapping[str, tuple[float, float]],
    criterion: str,
    prior_fim: np.ndarray | None,
    region: Any,
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None,
    initial_designs: Sequence[Mapping[str, float]] | None,
    search: Callable[..., DesignResult],
) -> DesignResult:
    """Run ``search(bounds, projection, initial_designs)`` on the branches; keep the best.

    Every branch, or with many the promising ones (see :func:`visit_branches`).
    """
    import warnings

    best: DesignResult | None = None
    best_warnings: list[Any] = []
    failure: RuntimeError | None = None
    undefined: list[dict[str, float]] = []

    ridge: np.ndarray | None = None

    def ridged(found: DesignResult) -> float:
        # Ranks the branches in which no design identifies every parameter.
        nonlocal ridge
        if ridge is None:
            ridge = _selection_ridge(experiment, param_values, dict(design_bounds))
        return -np.inf if ridge is None else log_det(found.fim_result.fim + ridge)

    def visit(k: int) -> float | None:
        nonlocal best, best_warnings, failure
        branch, witness = compiled.branches[k], compiled.witnesses[k]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                found = search(
                    branch,
                    _branch_projection(branch, design_bounds, feasible_projection),
                    [*(initial_designs or ()), witness],
                )
            except RuntimeError as e:
                failure = failure or e
                # The model may be undefined there (log(A) with A absent), which is
                # not the same as that combination being the worse choice.
                if _fim_undefined(experiment, param_values, witness):
                    undefined.append(witness)
                return None
        singular = found.criterion_value == -np.inf
        if (
            best is None
            or _is_better(found.criterion_value, best.criterion_value, criterion)
            or (singular and best.criterion_value == -np.inf and ridged(found) > ridged(best))
        ):
            best, best_warnings = found, caught
        if singular:
            return _SINGULAR_BRANCH - ridged(found)
        return -found.criterion_value if _is_maximization(criterion) else found.criterion_value

    guess = _branch_guess(
        experiment, param_values, compiled, design_bounds, criterion, prior_fim, region
    )
    visit_branches(compiled, visit, guess)
    if best is None:
        assert failure is not None
        labels = "; ".join(str(c) for c in compiled.constraints)
        raise RuntimeError(f"{failure} The constraints were: [{labels}].") from (
            failure.__cause__ or failure
        )
    if undefined:
        warnings.warn(
            "a combination that the constraints allow was skipped, because the model has no "
            f"finite Fisher information there (for example at {undefined[0]})",
            stacklevel=3,
        )
    for w in best_warnings:
        warnings.warn(w.message, w.category, stacklevel=3)
    return dataclasses.replace(best, active_constraints=compiled.active(best.design))


# A FIM whose correlation form (unit diagonal) is this ill-conditioned is
# singular to working precision: its smallest eigenvalue is round-off, so the
# D/A/E criterion values, and the design that optimizes them, are noise.
_SINGULAR_CORRELATION_COND = 1e12


def _warn_if_singular(fim: np.ndarray, parameter_names: Sequence[str], stacklevel: int = 3) -> None:
    """Warn when the optimal design's FIM cannot identify the parameters.

    Uses the diagonal-normalized FIM, so parameters in very different units
    (a pre-exponential factor and an activation energy) do not trigger it.
    ``stacklevel`` counts from this function, so the default points at the
    caller of a public function that calls it directly.
    """
    import warnings

    fim = np.asarray(fim, dtype=float)
    diag = np.diag(fim)
    names = list(parameter_names)
    if np.any(diag <= 0) or not np.all(np.isfinite(fim)):
        blind = [n for n, d in zip(names, diag) if not d > 0]
        warnings.warn(
            f"the FIM at the optimal design carries no information about {blind}; "
            "the design criterion is degenerate and the returned design is arbitrary.",
            stacklevel=stacklevel,
        )
        return
    scale = 1.0 / np.sqrt(diag)
    corr = fim * scale[:, None] * scale[None, :]
    eig, vec = np.linalg.eigh(0.5 * (corr + corr.T))
    if eig[-1] <= 0 or eig[0] <= eig[-1] / _SINGULAR_CORRELATION_COND:
        v = vec[:, 0]
        involved = [n for n, c in zip(names, v) if abs(c) > 0.1]
        warnings.warn(
            "the FIM at the optimal design is numerically singular (condition number "
            f"of its correlation form {eig[-1] / max(eig[0], 1e-300):.1e}): the "
            f"combination of {involved} is not identifiable from this experiment, so "
            "the criterion value and the design are dominated by round-off. Add a "
            "prior_fim from other experiments, more responses, or fix/reparameterize "
            "those parameters (see diagnose_identifiability).",
            stacklevel=stacklevel,
        )


# Relative change of the FIM, on doubling a fixed-step integrator's n_steps,
# above which the design an optimizer returned is reported as unreliable.
_INTEGRATION_FIM_RTOL = 1e-2


def _warn_if_integration_inaccurate(
    experiment: Experiment,
    param_values: Mapping[str, float],
    designs: Sequence[Mapping[str, float]],
    stacklevel: int = 3,
) -> None:
    """Warn when a fixed-step ODE integration is not converged at a returned design.

    A design search maximizes the FIM *as integrated*. With the fixed-step
    ``"rk4"`` (or ``"trapezoid"``) methods a design input that speeds the
    dynamics up (a temperature, a dose) can push the step outside the
    integrator's stability region, where the computed sensitivities blow up
    and look like enormous information: a search then "finds" its optimum
    there. One extra FIM per returned design, with twice the steps, exposes
    that. ``method="diffrax"`` (adaptive) is not checked here.
    """
    import warnings

    from discopt.doe.dynamic import ODEExperiment

    ode = experiment
    for _ in range(8):
        if ode is None or isinstance(ode, ODEExperiment):
            break
        ode = getattr(ode, "experiment", None)
    if not isinstance(ode, ODEExperiment) or ode.method == "diffrax":
        return
    try:
        fine = dataclasses.replace(ode, n_steps=2 * int(ode.n_steps))
        theta = {n: float(param_values[n]) for n in ode.parameter_names}
    except Exception:  # noqa: BLE001 - nothing to check against
        return
    for design in designs:
        try:
            coarse_fim = ode.fim(theta, design)
            fine_fim = fine.fim(theta, design)
        except Exception:  # noqa: BLE001 - a check must never break a search
            continue
        if np.all(np.isfinite(coarse_fim)) and np.all(np.isfinite(fine_fim)):
            scale = max(float(np.max(np.abs(fine_fim))), float(np.max(np.abs(coarse_fim))))
            change = float(np.max(np.abs(coarse_fim - fine_fim))) / max(scale, 1e-300)
        else:
            change = float("inf")
        if change > _INTEGRATION_FIM_RTOL:
            shown = {k: float(v) for k, v in design.items()}
            warnings.warn(
                f"the returned design {shown} is unreliable: its FIM changes by "
                f"{change:.2g} (relative) when the ODE's n_steps={ode.n_steps} is doubled, "
                f"so the fixed-step {ode.method!r} integration is not converged -- or is "
                "unstable -- there, and the optimizer may have chosen it for the integration "
                "error rather than the information. Increase n_steps or use "
                "method='diffrax' (pip install discopt-doe[diffrax]), then re-run the "
                "design; experiment.check_accuracy(theta, design) checks a single design.",
                UserWarning,
                stacklevel=stacklevel,
            )
            return


def _response_bound_constraints(
    experiment: Experiment,
    param_values: Mapping[str, float],
    response_bounds: Mapping[str, tuple[float | None, float | None]],
) -> list[DesignConstraint]:
    """``h(design) >= 0`` constraints from bounds on predicted responses."""
    em = experiment.create_model(**dict(param_values))
    unknown = [n for n in response_bounds if n not in em.responses]
    if unknown:
        raise ValueError(
            f"response_bounds names unknown response(s) {unknown}; the responses are "
            f"{list(em.response_names)}"
        )
    theta = dict(param_values)
    constraints: list[DesignConstraint] = []
    for name, bounds in response_bounds.items():
        lo, hi = bounds
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"response_bounds[{name!r}]: lower bound {lo} exceeds upper {hi}")
        if hi is not None:
            constraints.append(
                lambda d, n=name, u=float(hi): u - predict_responses(experiment, theta, d)[n]
            )
        if lo is not None:
            constraints.append(
                lambda d, n=name, lb=float(lo): predict_responses(experiment, theta, d)[n] - lb
            )
    return constraints


def _response_predictor(
    experiment: Experiment, param_values: Mapping[str, float], prior_fim: np.ndarray | None
) -> ResponsePredictor:
    """Predictions at the nominal parameters, with standard errors from ``prior_fim``."""
    return _linear_predictor(experiment, param_values, lambda: prior_covariance(prior_fim))


def _linear_predictor(
    experiment: Experiment,
    param_values: Mapping[str, float],
    covariance: Callable[[], np.ndarray],
) -> ResponsePredictor:
    """Predictions at ``param_values``, linear in the parameters around them."""
    if isinstance(experiment, ParameterScaledExperiment):
        experiment = experiment.experiment
    theta = dict(param_values)
    model = experiment.create_model(**theta)
    names = list(model.response_names)
    factors: list[np.ndarray] = []

    def factor() -> np.ndarray:
        if not factors:
            factors.append(covariance_factor(np.asarray(covariance(), dtype=float)))
        return factors[0]

    def evaluate(design: dict[str, float], need_std: bool) -> list[dict[str, tuple[float, float]]]:
        L = factor() if need_std else None
        try:
            mean = predict_responses(experiment, theta, design)
            if L is None:
                return [{n: Prediction(mean[n]) for n in names}]
            J = np.asarray(compute_fim(experiment, theta, design).jacobian, dtype=float)
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError):
            return [{n: undefined(n_p) for n in names}]  # undefined there: violated
        return [{n: linear_prediction(mean[n], row, L) for n, row in zip(names, J)}]

    path_names = list(getattr(experiment, "path_names", []))
    n_p = len(model.parameter_names)

    def evaluate_path(design: dict[str, float], need_std: bool) -> list[dict[str, Prediction]]:
        L = factor() if need_std else None
        try:
            _, values, slopes = experiment.path(theta, design, N_TIMES)  # type: ignore[attr-defined]
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError):
            return [{n: undefined(n_p, N_TIMES) for n in path_names}]
        if L is None:
            return [{n: Prediction(values[n], np.zeros(N_TIMES)) for n in path_names}]
        return [{n: linear_prediction(values[n], slopes[n], L) for n in path_names}]

    return ResponsePredictor(
        names,
        evaluate,
        noise=[{n: float(model.measurement_error[n]) for n in names}],
        n_parameters=n_p,
        path_names=path_names,
        evaluate_path=evaluate_path,
    )


def _compile(
    constraints: Any,
    bounds: Mapping[str, tuple[float, float]],
    experiment: Experiment,
    param_values: Mapping[str, float],
    prior_fim: np.ndarray | None = None,
    n_runs: int = 1,
    batch_rules: bool = False,
    batch_size: int | None = None,
) -> CompiledConstraints | None:
    """:func:`compile_constraints` with this model's predictions for the response limits."""
    predictor = None
    if has_response_limit(constraints):
        predictor = _response_predictor(experiment, param_values, prior_fim)
    return compile_constraints(
        constraints,
        bounds,
        n_runs=n_runs,
        predictor=predictor,
        batch_rules=batch_rules,
        batch_size=batch_size,
    )


def _validate_design_problem(
    experiment: Experiment,
    param_values: Mapping[str, float],
    design_bounds: Mapping[str, tuple[float, float]],
    prior_fim: np.ndarray | None,
) -> np.ndarray | None:
    """Refuse inputs the searches would otherwise mis-handle silently.

    Returns ``prior_fim`` as an array in the experiment's parameter order (a
    :class:`~discopt.doe.fim.FIMResult` prior is reordered by name).

    * A vector-valued design input (one ``Variable`` of size n): the searches
      treat every design input as one scalar, so its n entries were all set to
      the same value -- n sampling times at one time, a degenerate design.
    * A malformed ``prior_fim`` (wrong shape, non-finite, not symmetric, not
      positive semi-definite): a wrong shape surfaced as "No feasible design
      point found", and an asymmetric or indefinite matrix was used as given.
    """
    from discopt.doe.fim import check_prior_fim, fim_parameter_names

    try:
        em = experiment.create_model(**dict(param_values))
    except Exception:  # noqa: BLE001 - let the search surface a build failure
        return prior_fim
    for name in design_bounds:
        var = em.design_inputs.get(name)
        size = int(getattr(var, "size", 1) or 1) if var is not None else 1
        if size > 1:
            raise ValueError(
                f"design input {name!r} is a vector of {size} entries; the design "
                "searches optimize scalar inputs and would set every entry to the same "
                f"value. Declare them as separate scalar inputs ({name}0, {name}1, ...)."
            )
    if prior_fim is not None:
        return check_prior_fim(prior_fim, fim_parameter_names(em))
    return None


# An input whose bounds span at least this ratio (lower bound > 0) also gets
# log-uniform multi-start candidates.
_LOG_SPAN = 100.0


def _multi_start_candidates(
    design_bounds: dict[str, tuple[float, float]],
    n_starts: int,
    seed: int,
    projection: Callable[[dict[str, float]], dict[str, float]] | None = None,
) -> list[dict[str, float]]:
    """Generate random interior + boundary design candidates.

    When ``projection`` is supplied, each candidate is passed through it
    before being returned (used to seed multi-start with feasible points
    for problems with equality constraints, e.g. mixture designs).
    """
    rng = np.random.default_rng(seed)
    design_names = list(design_bounds.keys())

    def draw(name: str, log_scale: bool) -> float:
        lo, hi = design_bounds[name]
        if log_scale and lo > 0 and hi / lo >= _LOG_SPAN:
            return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        return float(rng.uniform(lo, hi))

    candidates: list[dict[str, float]] = []
    for i in range(n_starts):
        # Every other candidate is drawn log-uniformly in inputs that span
        # decades (sampling times, concentrations). Uniform draws on
        # [0.01, 60] put a time below 2 only 3% of the time, so a model with a
        # fast mode (a rate constant of 5) got no candidate that sees it: every
        # FIM was singular and flat, and the refinement could not move.
        candidates.append({name: draw(name, i % 2 == 1) for name in design_names})

    for name in design_names:
        lo, hi = design_bounds[name]
        for val in (lo, hi):
            point = {n: (design_bounds[n][0] + design_bounds[n][1]) / 2 for n in design_names}
            point[name] = val
            candidates.append(point)

    if projection is not None:
        candidates = [projection(c) for c in candidates]
    return candidates


def _scan_candidates(
    experiment: Experiment,
    param_values: dict[str, float],
    candidates: list[dict[str, float]],
    criterion: str,
    prior_fim: np.ndarray | None,
    region: "DesignRegion | None" = None,
) -> tuple[dict[str, float] | None, float, FIMResult | None]:
    """Evaluate each candidate and return the best."""
    best_design: dict[str, float] | None = None
    best_criterion = -np.inf if _is_maximization(criterion) else np.inf
    best_fim_result: FIMResult | None = None

    # Multi-RHS: evaluate every candidate's FIM in one batched pass (no
    # per-candidate solve / Jacobian re-trace for explicit response models).
    fim_results: list[FIMResult | None]
    try:
        fim_results = list(
            compute_fim_batch(experiment, param_values, candidates, prior_fim=prior_fim)
        )
    except Exception:
        fim_results = [None] * len(candidates)

    for design_point, fim_result in zip(candidates, fim_results):
        if fim_result is None:
            continue
        try:
            crit_val = _evaluate_criterion(fim_result, criterion, region)
        except Exception:
            continue

        if _is_better(crit_val, best_criterion, criterion):
            best_criterion = crit_val
            best_design = design_point
            best_fim_result = fim_result

    return best_design, best_criterion, best_fim_result


def _project_candidates(
    candidates: list[dict[str, float]],
    design_bounds: dict[str, tuple[float, float]],
    equality_constraints: Sequence[DesignConstraint],
    inequality_constraints: Sequence[DesignConstraint],
) -> list[dict[str, float]]:
    """Constraint-feasible seeds derived from infeasible candidates.

    With inequality constraints only, find one interior point that maximizes
    the smallest constraint slack, then pull each infeasible candidate toward it
    along the connecting segment (bisection) until it is feasible. Seeds stay
    interior and keep the candidates' spread. A nearest-point projection would
    instead pile them onto the constraint and the box faces -- for sampling
    times, several at the same bound, which is a singular design SLSQP cannot
    leave. Equality constraints fall back to that projection, the only
    construction that keeps them satisfied. Work is in bounds-normalized
    coordinates; candidates that cannot be made feasible are dropped.
    """
    names = list(design_bounds)
    lo = np.array([design_bounds[n][0] for n in names], dtype=float)
    span = np.array([design_bounds[n][1] - design_bounds[n][0] for n in names], dtype=float)
    unit = np.where(span > 0, span, 1.0)  # an input fixed by its bounds stays fixed
    eq, ineq = list(equality_constraints), list(inequality_constraints)

    def to_design(z: np.ndarray) -> dict[str, float]:
        return {n: float(v) for n, v in zip(names, lo + np.clip(z, 0.0, 1.0) * span)}

    def feasible(z: np.ndarray) -> bool:
        return _is_feasible(to_design(z), eq, ineq)

    infeasible = [
        (np.array([c[n] for n in names], dtype=float) - lo) / unit
        for c in candidates
        if not _is_feasible(c, eq, ineq)
    ]
    if not infeasible:
        return []
    bounds01 = [(0.0, 1.0)] * len(names)

    if not eq:
        # max s  s.t.  h_i(x) >= s, x in the box
        z0 = np.append(np.full(len(names), 0.5), 0.0)
        cons = [
            {"type": "ineq", "fun": (lambda v, h=h: float(h(to_design(v[:-1]))) - v[-1])}
            for h in ineq
        ]
        try:
            res = minimize(
                lambda v: -v[-1],
                z0,
                jac=lambda v: np.append(np.zeros(len(names)), -1.0),
                method="SLSQP",
                bounds=bounds01 + [(None, None)],
                constraints=cons,
            )
            center = np.clip(res.x[:-1], 0.0, 1.0)
        except Exception:
            center = None
        if center is not None and feasible(center):
            out = [to_design(center)]
            for z in infeasible:
                a, b = 0.0, 1.0  # fraction of the way from the center to z
                for _ in range(30):
                    mid = 0.5 * (a + b)
                    if feasible(center + mid * (z - center)):
                        a = mid
                    else:
                        b = mid
                out.append(to_design(center + a * (z - center)))
            return out

    cons = [{"type": "eq", "fun": (lambda z, g=g: float(g(to_design(z))))} for g in eq] + [
        {"type": "ineq", "fun": (lambda z, h=h: float(h(to_design(z))))} for h in ineq
    ]
    out = []
    for z0 in infeasible:
        try:
            res = minimize(
                lambda z: float(np.sum((z - z0) ** 2)),
                z0,
                jac=lambda z: 2.0 * (z - z0),
                method="SLSQP",
                bounds=bounds01,
                constraints=cons,
            )
        except Exception:
            continue
        if feasible(res.x):
            out.append(to_design(res.x))
    return out


# Criteria refined on a log scale. A, E and ME span many decades across a design
# box (A: 1e-2 at the optimum, 1e7 near a singular corner; E: ~1e-6 in the
# units of an activation energy), which stalls a gradient search -- L-BFGS-B's
# gradient tolerance is absolute, so a criterion of size 1e-6 looks converged
# at the first step. I and G are variances in the squared units of the response,
# so they are just as arbitrary in size (5e-4 stopped the search 0.5% short in
# the design). log() is monotone, so the optimum is unchanged.
_LOG_SCALED_CRITERIA = (
    DesignCriterion.A_OPTIMAL,
    DesignCriterion.E_OPTIMAL,
    DesignCriterion.ME_OPTIMAL,
    DesignCriterion.I_OPTIMAL,
    DesignCriterion.G_OPTIMAL,
)


def _log_scaled(criterion: str, region: Any) -> bool:
    """Refine on a log scale? Targeted variances span decades like A does."""
    if _is_target(region):
        return criterion != DesignCriterion.D_OPTIMAL
    return criterion in _LOG_SCALED_CRITERIA


def _eigen_matrix(fim: np.ndarray, region: Any) -> np.ndarray | None:
    """The matrix whose eigenvalues E / ME judge: the FIM, or the target information."""
    if _is_target(region):
        return region.information(fim)
    return fim


def _nelder_mead_polish(objective: Callable, res: Any, bounds: list) -> Any:
    """Derivative-free polish of a bounded refinement; keeps the better point.

    L-BFGS-B's finite-difference line search can stop after one iteration on
    the eigenvalue criteria (bi-exponential sampling times: E stuck at 111.3,
    optimum 119.7, depending on round-off in the start point). Nelder-Mead in
    bounds-normalized, clipped coordinates does not depend on that gradient.
    """
    lo = np.array([b[0] for b in bounds], dtype=float)
    span = np.array([b[1] - b[0] for b in bounds], dtype=float)
    unit = np.where(span > 0, span, 1.0)  # an input fixed by its bounds stays fixed

    def to_x(z: np.ndarray) -> np.ndarray:
        return lo + np.clip(z, 0.0, 1.0) * span

    nm = minimize(
        lambda z: objective(to_x(z)),
        (np.asarray(res.x, dtype=float) - lo) / unit,
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 200 * len(bounds) + 400},
    )
    if np.isfinite(nm.fun) and nm.fun < res.fun:
        res.x, res.fun = to_x(nm.x), float(nm.fun)
    return res


def _smooth_eigen_objective(fim: np.ndarray, criterion: str, tau: float) -> float:
    """Smooth minimization objective for E (-soft-min log λ) or ME (log-cond).

    Eigenvalues are compared on a log scale, so ``tau`` is a relative width:
    at 0.01 eigenvalues within ~1% of each other are blended.
    """
    fim = np.asarray(fim, dtype=float)
    ev = np.linalg.eigvalsh(0.5 * (fim + fim.T))
    if not np.all(np.isfinite(ev)) or ev[0] <= 0:
        return _SINGULAR_SENTINEL
    logs = np.log(ev)

    def soft_max(v: np.ndarray) -> float:
        m = float(np.max(v))
        return m + tau * float(np.log(np.sum(np.exp((v - m) / tau))))

    soft_min = -soft_max(-logs)
    if criterion == DesignCriterion.E_OPTIMAL:
        return -soft_min
    return soft_max(logs) - soft_min


def _log_objective(crit: float, maximize: bool) -> float:
    """Minimization objective ``±log(crit)``; a non-positive value is singular."""
    if not crit > 0:
        return _SINGULAR_SENTINEL
    value = float(np.log(crit))
    return -value if maximize else value


def _top_candidates(
    experiment: Experiment,
    param_values: dict[str, float],
    candidates: list[dict[str, float]],
    criterion: str,
    prior_fim: np.ndarray | None,
    region: "DesignRegion | None",
    k: int,
) -> list[dict[str, float]]:
    """The ``k`` best candidates with a finite criterion, best first."""
    try:
        fims = compute_fim_batch(experiment, param_values, candidates, prior_fim=prior_fim)
    except Exception:
        return []
    scored = []
    # With a target, rank refinement seeds on the smoothed criterion: on a
    # singular FIM the exact one can tie every candidate (a target estimable
    # only by replicating one exact point), leaving the seeds arbitrary.
    smooth = _is_target(region)
    for design_point, fim_result in zip(candidates, fims):
        try:
            value = _evaluate_criterion(fim_result, criterion, region, smooth=smooth)
        except Exception:
            continue
        if np.isfinite(value):
            scored.append((value, design_point))
    scored.sort(key=lambda t: -t[0] if _is_maximization(criterion) else t[0])
    return [d for _, d in scored[:k]]


def _adaptive_solver_fd_step(experiment: Experiment) -> float | None:
    """Finite-difference step, in bounds-normalized units, for an adaptive solver.

    Only the fallback needs it: a model JAX can differentiate with respect to
    the design is searched with an exact gradient (:class:`_DesignSearch`).

    ``None`` for every model whose criterion is smooth to round-off. For an
    ODE experiment integrated with ``method="diffrax"`` the criterion carries
    error of order the solver's ``rtol``; a step of ``sqrt(rtol)`` of the
    design range balances that noise against the truncation error.
    """
    # One definition, shared with the searches that have no exact gradient.
    from discopt.doe._fd import adaptive_fd_step

    return adaptive_fd_step(experiment)


# How far a design may violate a constraint and still count as feasible.
_FEASIBILITY_TOL = 1e-6


class _DesignSearch:
    """scipy search over design inputs, with an exact gradient where there is one.

    ``value(x)`` is the minimized objective in physical units.
    ``value_and_grad(x)``, when given, returns it with its exact gradient; the
    gradient is ``None`` or non-finite where it does not exist (a singular FIM,
    ``x**n`` differentiated at a bound of 0), and the objective is differenced at
    that point only. If it raises, at the start of a run or part way through, the
    model cannot be differentiated twice and the search is differenced from there.

    Searches with an exact gradient run in bounds-normalized coordinates, since
    scipy's gradient tolerance is absolute and design inputs have arbitrary
    units. Both scipy methods start from a unit Hessian, so their first step *is*
    the gradient, and on a unit box it can leap out of the start's basin; the box
    is widened to keep that step within ``_FIRST_STEP`` of the range.

    Without one, an adaptive ODE solver (``fd_eps`` given) is searched in the same
    coordinates with central differences at a step above its error, and any other
    model in physical coordinates with scipy's default differences.
    """

    _FIRST_STEP = 0.1  # largest first step, as a fraction of each input's range
    _MAX_RESTARTS = 3

    def __init__(
        self,
        value: Callable[[np.ndarray], float],
        value_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray | None]] | None,
        bounds: Sequence[tuple[float, float]],
        fd_eps: float | None,
    ) -> None:
        self._value = value
        self._value_and_grad = value_and_grad
        self._fd_eps = fd_eps
        self._bounds = [(float(a), float(b)) for a, b in bounds]
        self._lo = np.array([b[0] for b in self._bounds])
        self._hi = np.array([b[1] for b in self._bounds])
        self._span = np.where(self._hi > self._lo, self._hi - self._lo, 1.0)
        self._width = 1.0  # of the normalized box
        # False once value_and_grad has raised: the model is then differenced.
        self._exact = True

    @property
    def _normalized(self) -> bool:
        return self._value_and_grad is not None or self._fd_eps is not None

    @property
    def bounds(self) -> list[tuple[float, float]]:
        if not self._normalized:
            return self._bounds
        return [(0.0, self._width if b > a else 0.0) for a, b in self._bounds]

    def to_x(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        if not self._normalized:
            return z
        return np.clip(self._lo + z / self._width * self._span, self._lo, self._hi)

    def from_x(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return (x - self._lo) / self._span * self._width if self._normalized else x

    def value(self, z: np.ndarray) -> float:
        return self._value(self.to_x(z))

    def _difference(self, z: np.ndarray) -> np.ndarray:
        """Central differences (one-sided at a bound) at a fixed fraction of the range."""
        h = (self._fd_eps or 1e-6) * self._width
        grad = np.zeros(len(z))
        for k, (a, b) in enumerate(self.bounds):
            up, down = z.copy(), z.copy()
            up[k], down[k] = min(z[k] + h, b), max(z[k] - h, a)
            if up[k] > down[k]:
                grad[k] = (self.value(up) - self.value(down)) / (up[k] - down[k])
        return grad

    def _fun_and_jac(self, z: np.ndarray) -> tuple[float, np.ndarray]:
        assert self._value_and_grad is not None
        z = np.asarray(z, dtype=float)
        if self._exact:
            try:
                value, grad = self._value_and_grad(self.to_x(z))
            except Exception:  # noqa: BLE001 - not twice differentiable: difference it
                # Can happen at any point of a run, not only at its start; keep the
                # run's coordinates and difference from here on.
                self._exact = False
            else:
                if grad is not None and np.all(np.isfinite(grad)):
                    return value, grad * self._span / self._width
                return value, self._difference(z)
        return self.value(z), self._difference(z)

    def minimize(self, x0: np.ndarray, constraints: Sequence[tuple[str, Callable]] = ()) -> Any:
        """Refine from ``x0``; ``constraints`` are ``("eq" | "ineq", g(x))`` pairs.

        Returns the scipy result, whose ``x`` is in physical units.

        A constrained search with an exact gradient is restarted from its result
        while that helps: SLSQP linearizes the constraints, and stalls on the kink
        of one such as ``max(times) <= limit``.
        """
        res = self._minimize_once(x0, constraints)
        if not constraints or self._value_and_grad is None:
            return res

        def violation(x: np.ndarray) -> float:
            gaps = [abs(float(g(x))) if kind == "eq" else -float(g(x)) for kind, g in constraints]
            return max(0.0, *gaps)

        for _ in range(self._MAX_RESTARTS):
            again = self._minimize_once(res.x, constraints)
            was, now = violation(res.x), violation(again.x)
            if now > max(was, _FEASIBILITY_TOL):
                break
            if was <= _FEASIBILITY_TOL and not again.fun < res.fun - 1e-6:
                break
            res = again
        return res

    def _minimize_once(self, x0: np.ndarray, constraints: Sequence[tuple[str, Callable]]) -> Any:
        if self._value_and_grad is not None:
            self._width = 1.0
            _, grad = self._fun_and_jac(self.from_x(x0))
            if self._exact:
                # A step g/width in a box of this width is g/width^2 of the range.
                steepest = float(np.max(np.abs(grad), initial=0.0))
                self._width = max(1.0, np.sqrt(steepest / self._FIRST_STEP))
        if not self._exact:
            # value_and_grad raised, here or in an earlier run: difference the
            # whole search, in the coordinates that implies.
            self._value_and_grad = None
        kwargs: dict[str, Any] = {"bounds": self.bounds, "method": "L-BFGS-B"}
        if constraints:
            kwargs["method"] = "SLSQP"
            kwargs["constraints"] = [
                {"type": kind, "fun": (lambda z, g=g: float(g(self.to_x(z))))}
                for kind, g in constraints
            ]
        fun: Callable = self.value
        if self._value_and_grad is not None:
            fun, kwargs["jac"] = self._fun_and_jac, True
            if not constraints:
                kwargs["options"] = {"gtol": 1e-5 / self._width}  # 1e-5 on the unit box
        elif self._fd_eps is not None:
            # Not scipy's differences: its relative step vanishes next to z = 0.
            kwargs["jac"] = self._difference
        res = minimize(fun, self.from_x(x0), **kwargs)
        res.x = self.to_x(res.x)
        return res


def _objective_gradient(
    fim: np.ndarray, criterion: str, region: Any, crit: float, *, smooth: bool
) -> np.ndarray | None:
    """``d(objective)/dF`` for the objective ``±crit``, or ``±log(crit)`` where log-scaled."""
    G = criterion_gradient(fim, criterion, region, smooth=smooth)
    if G is None:
        return None
    if _log_scaled(criterion, region):
        G = G / crit
    return -G if _is_maximization(criterion) else G


def _refine_single_design(
    experiment: Experiment,
    param_values: dict[str, float],
    seed_design: dict[str, float],
    design_names: list[str],
    design_bounds: dict[str, tuple[float, float]],
    criterion: str,
    prior_fim: np.ndarray | None,
    equality_constraints: Sequence[DesignConstraint] = (),
    inequality_constraints: Sequence[DesignConstraint] = (),
    *,
    region: "DesignRegion | None" = None,
) -> tuple[dict[str, float], float, FIMResult] | None:
    """Local refinement of a single design via scipy L-BFGS-B or SLSQP."""
    maximize = _is_maximization(criterion)
    bounds = [design_bounds[n] for n in design_names]
    x0 = np.array([seed_design[n] for n in design_names], dtype=float)

    # The scipy refiner evaluates the FIM many times. For a pure explicit response
    # model, build the model and JIT-compile the response Jacobian ONCE here and
    # reuse it across every evaluation, instead of rebuilding + re-tracing per
    # call inside compute_fim. Falls back to per-call compute_fim (which solves)
    # for constrained / implicit-state models, where the evaluator is None.
    evaluator = _make_direct_fim_evaluator(experiment, param_values, prior_fim=prior_fim)
    # The same models give an exact design gradient: JAX differentiates the
    # sensitivities with respect to the design inputs.
    with_gradient = _make_design_gradient_evaluator(
        experiment, param_values, design_names, prior_fim=prior_fim
    )

    def eval_fim(design: dict[str, float]) -> FIMResult:
        if evaluator is not None:
            return evaluator(design)
        return compute_fim(experiment, param_values, design, prior_fim=prior_fim)

    def to_design(x: np.ndarray) -> dict[str, float]:
        return {n: float(v) for n, v in zip(design_names, x)}

    log_scale = _log_scaled(criterion, region)
    eigen = criterion in (DesignCriterion.E_OPTIMAL, DesignCriterion.ME_OPTIMAL)
    # E and ME are refined on a smooth stand-in (soft-min / soft-max of the
    # log-eigenvalues at a temperature tau), tightened in stages, then reported
    # exactly. The exact criteria have a kink wherever two eigenvalues cross, and
    # the refinement stalls there -- or not, run to run, with round-off.
    temperature = [0.1]

    def from_fim(fim_result: FIMResult) -> float:
        if eigen:
            mat = _eigen_matrix(fim_result.fim, region)
            if mat is None:
                return _SINGULAR_SENTINEL
            return _smooth_eigen_objective(mat, criterion, temperature[0])
        crit = _evaluate_criterion(fim_result, criterion, region, smooth=True)
        if not np.isfinite(crit):
            return _SINGULAR_SENTINEL
        if log_scale:
            return _log_objective(crit, maximize)
        return -crit if maximize else crit

    def objective(x: np.ndarray) -> float:
        try:
            return from_fim(eval_fim(to_design(x)))
        except Exception:
            return _SINGULAR_SENTINEL

    def objective_and_gradient(x: np.ndarray) -> tuple[float, np.ndarray | None]:
        assert with_gradient is not None
        fim_result, pull_back = with_gradient(to_design(x))
        fim = np.asarray(fim_result.fim)
        try:
            value = from_fim(fim_result)
            if value >= _SINGULAR_SENTINEL:
                return value, None
            if eigen:
                G = eigen_objective_gradient(
                    fim, criterion, region if _is_target(region) else None, temperature[0]
                )
            else:
                crit = _evaluate_criterion(fim_result, criterion, region, smooth=True)
                G = _objective_gradient(fim, criterion, region, crit, smooth=True)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return _SINGULAR_SENTINEL, None
        return value, None if G is None else pull_back(G)

    search = _DesignSearch(
        objective,
        None if with_gradient is None else objective_and_gradient,
        bounds,
        _adaptive_solver_fd_step(experiment),
    )
    constraints = [("eq", lambda x, g=g: g(to_design(x))) for g in equality_constraints] + [
        ("ineq", lambda x, h=h: h(to_design(x))) for h in inequality_constraints
    ]
    try:
        res = search.minimize(x0, constraints)
        if eigen and not constraints:
            for tau in (0.01, 0.001):
                temperature[0] = tau
                res = search.minimize(np.asarray(res.x))
            res = _nelder_mead_polish(objective, res, bounds)
    except Exception:
        return None

    if not res.success and not np.isfinite(res.fun):
        return None

    design = to_design(np.asarray(res.x))
    try:
        fim_result = eval_fim(design)
    except Exception:
        return None
    crit_val = _evaluate_criterion(fim_result, criterion, region)
    if not np.isfinite(crit_val):
        return None
    return design, crit_val, fim_result


def _best_feasible_refinement(
    experiment: Experiment,
    param_values: dict[str, float],
    seeds: Sequence[dict[str, float]],
    design_names: list[str],
    design_bounds: dict[str, tuple[float, float]],
    criterion: str,
    prior_fim: np.ndarray | None,
    equality_constraints: Sequence[DesignConstraint],
    inequality_constraints: Sequence[DesignConstraint],
    region: "DesignRegion | None" = None,
) -> tuple[dict[str, float], float, FIMResult] | None:
    """Refine from each seed via SLSQP; return the best feasible refinement.

    Used as a robustness fallback for constrained problems: refining a single
    seed can diverge to an infeasible/singular point on some platforms, so we
    scan every candidate seed and keep the constraint-feasible refined design
    with the best criterion. Returns ``None`` if no seed yields a feasible
    refinement.
    """
    best: tuple[dict[str, float], float, FIMResult] | None = None
    for seed in seeds:
        refined = _refine_single_design(
            experiment,
            param_values,
            seed,
            design_names,
            design_bounds,
            criterion,
            prior_fim,
            region=region,
            equality_constraints=equality_constraints,
            inequality_constraints=inequality_constraints,
        )
        if refined is None:
            continue
        r_design, r_criterion, _ = refined
        if not _is_feasible(r_design, equality_constraints, inequality_constraints):
            continue
        if best is None or _is_better(r_criterion, best[1], criterion):
            best = refined
    return best


def _evaluate_criterion(
    fim_result: FIMResult,
    criterion: str,
    region: "DesignRegion | None" = None,
    *,
    smooth: bool = False,
) -> float:
    """Evaluate a design criterion from a FIM result."""
    if _is_target(region):
        return region.criterion(np.asarray(fim_result.fim), criterion, smooth=smooth)
    if criterion in PREDICTION_CRITERIA:
        return _criterion_from_fim(np.asarray(fim_result.fim), criterion, region, smooth=smooth)
    if criterion == DesignCriterion.D_OPTIMAL:
        return fim_result.d_optimal
    elif criterion == DesignCriterion.A_OPTIMAL:
        return fim_result.a_optimal
    elif criterion == DesignCriterion.E_OPTIMAL:
        return fim_result.e_optimal
    elif criterion == DesignCriterion.ME_OPTIMAL:
        return fim_result.me_optimal
    else:
        raise ValueError(f"Unknown criterion: {criterion!r}")


def _is_maximization(criterion: str) -> bool:
    """Return True if the criterion should be maximized."""
    return criterion in (DesignCriterion.D_OPTIMAL, DesignCriterion.E_OPTIMAL)


def _is_better(new_val: float, best_val: float, criterion: str) -> bool:
    """Check if new_val is better than best_val for the given criterion."""
    if _is_maximization(criterion):
        return new_val > best_val
    return new_val < best_val


def _is_feasible(
    design: dict[str, float],
    equality_constraints: Sequence[DesignConstraint],
    inequality_constraints: Sequence[DesignConstraint],
    tol: float = _FEASIBILITY_TOL,
) -> bool:
    """True if ``design`` satisfies all constraints within ``tol``.

    Equality constraints ``g`` require ``|g(design)| <= tol``; inequality
    constraints ``h`` require ``h(design) >= -tol`` (scipy SLSQP convention).
    """
    for g in equality_constraints:
        if abs(float(g(design))) > tol:
            return False
    for h in inequality_constraints:
        if float(h(design)) < -tol:
            return False
    return True


def batch_optimal_experiment(
    experiment: Experiment,
    param_values: dict[str, float],
    design_bounds: dict[str, tuple[float, float]],
    n_experiments: int,
    *,
    criterion: str = DesignCriterion.D_OPTIMAL,
    strategy: str = BatchStrategy.GREEDY,
    prior_fim: np.ndarray | None = None,
    prediction_region: "DesignRegion | None" = None,
    prediction_points: Sequence[Mapping[str, float]] | None = None,
    n_prediction_points: int = 256,
    equality_constraints: Sequence[DesignConstraint] | None = None,
    inequality_constraints: Sequence[DesignConstraint] | None = None,
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None = None,
    n_starts: int = 10,
    local_refine: bool = True,
    min_distance: float | None = None,
    seed: IntSeedLike = 42,
    exchange_passes: int = 2,
    response_bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    scale_parameters: bool = False,
    target: Target | ResolvedTarget | None = None,
    initial_designs: Sequence[Mapping[str, float]] | None = None,
    constraints: Sequence[Constraint] | None = None,
) -> BatchDesignResult:
    """Design a batch of ``N`` experiments to run in parallel.

    Experiments are independent, so their Fisher information adds:
    ``FIM_total = Σ_i FIM(d_i) + FIM_prior``. Strategies differ in how
    they search the joint design space.

    Parameters
    ----------
    experiment : Experiment
        Experiment definition.
    param_values : dict[str, float]
        Nominal parameter values.
    design_bounds : dict[str, tuple[float, float]]
        Bounds on each design input variable.
    n_experiments : int
        Number of experiments in the batch (must be ``>= 1``).
    criterion : str, default ``DesignCriterion.D_OPTIMAL``
        Design criterion evaluated on the joint FIM.
    strategy : str, default ``BatchStrategy.GREEDY``
        Batch selection strategy. One of ``"greedy"``, ``"joint"``,
        ``"penalized"``.
    prior_fim : numpy.ndarray, optional
        Prior FIM from previously collected data.
    n_starts : int, default 10
        Multi-start budget used by each internal single-design search
        (greedy / penalized) or the joint search.
    local_refine : bool, default True
        If True, apply scipy L-BFGS-B refinement at the relevant stage
        (single-design refinement for greedy / penalized, joint-vector
        refinement for joint).
    min_distance : float, optional
        Minimum normalised distance between selected designs. ``"penalized"`` searches
        with a penalty; for the other strategies it is the rule
        ``MinDistance(min_distance)`` in ``constraints``.
    seed : int or numpy.random.Generator, default 42
        Random seed for reproducibility.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different results). Must be non-negative.
    exchange_passes : int, default 2
        ``"greedy"`` only. Greedy selection never revisits an early pick, so
        the batch is polished by up to this many exchange sweeps: each run in
        turn is re-optimized given all the others and replaced if that
        improves the criterion. ``0`` gives pure greedy selection.
    response_bounds : mapping name -> (lower, upper), optional
        Bounds on predicted responses, applied to every experiment of the batch;
        see :func:`optimal_experiment`.
    scale_parameters : bool, default False
        Criterion on the relative-parameter FIM ``S F S``; see
        :func:`optimal_experiment`. ``fim_results`` and ``joint_fim`` are
        returned unscaled.
    target : Target or ResolvedTarget, optional
        Evaluate ``criterion`` on the joint precision of chosen targets; see
        :func:`optimal_experiment`. A batch can make targets estimable that no
        single run can.
    initial_designs : sequence of mapping, optional
        Extra starting candidates for every greedy pick (and so for the joint
        search, which starts from the greedy batch): the runs already made, a
        known good design. With a target and a singular prior, replicating a
        run already made can be the only way to improve it.
    constraints : a constraint or a list of them, optional
        Applied to every run separately; see :func:`optimal_experiment`.
        Different runs may use different factors of a ``NotTogether``. The
        A ``Limit(..., over="batch")`` applies to the total of the batch: the
        greedy and penalized strategies let each run use an even share of what is
        left (greedy then redistributes it in a joint refinement, unless
        ``local_refine`` is False), and the joint one applies the total itself.
        For ``NotTogether``, the
        greedy and penalized strategies choose per run; the joint one searches
        every way of sharing the runs among the allowed combinations when there
        are at most 20, and otherwise the greedy batch's and those one run away
        from it.
        Rules on the runs together (``HardToChange``, ``DistinctRecipes``, ``MaxChange``,
        ``CleanAfter``, ``MinDistance``, ``Required``) are applied after that: the batch
        of the chosen strategy is a start for a search of the whole batch.

    Returns
    -------
    BatchDesignResult
    """
    seed = normalize_seed(seed)
    if n_experiments < 1:
        raise ValueError(f"n_experiments must be >= 1, got {n_experiments}")

    if response_bounds:
        # Applied to every experiment of the batch.
        inequality_constraints = list(inequality_constraints or []) + _response_bound_constraints(
            experiment, param_values, response_bounds
        )
    resolved = _resolve_target(
        target, experiment, param_values, criterion, prediction_region, prediction_points
    )
    if resolved is not None:
        scale_parameters = False  # targeted criteria are invariant to parameter scaling
    if scale_parameters and not isinstance(experiment, ParameterScaledExperiment):
        wrapped = ParameterScaledExperiment(experiment, parameter_scale(experiment, param_values))
        res = batch_optimal_experiment(
            wrapped,
            param_values,
            design_bounds,
            n_experiments,
            criterion=criterion,
            strategy=strategy,
            prior_fim=prior_fim,
            prediction_region=prediction_region,
            prediction_points=prediction_points,
            n_prediction_points=n_prediction_points,
            equality_constraints=equality_constraints,
            inequality_constraints=inequality_constraints,
            feasible_projection=feasible_projection,
            n_starts=n_starts,
            local_refine=local_refine,
            min_distance=min_distance,
            seed=seed,
            exchange_passes=exchange_passes,
            initial_designs=initial_designs,
            constraints=constraints,
        )
        pieces = [wrapped.unscaled(r) for r in res.fim_results]
        sc = wrapped.scale
        return dataclasses.replace(
            res, fim_results=pieces, joint_fim=res.joint_fim / sc[:, None] / sc[None, :]
        )
    prior_fim = _validate_design_problem(experiment, param_values, design_bounds, prior_fim)
    eq = list(equality_constraints) if equality_constraints else []
    ineq = list(inequality_constraints) if inequality_constraints else []
    rules = [c for c in as_list(constraints) if isinstance(c, BatchRule)]
    if min_distance and n_experiments > 1 and (rules or strategy != BatchStrategy.PENALIZED):
        constraints = [*as_list(constraints), MinDistance(float(min_distance))]
    compiled = _compile(
        constraints,
        design_bounds,
        experiment,
        param_values,
        prior_fim,
        n_runs=n_experiments,
        batch_rules=True,
    )

    region = prediction_region if resolved is None else resolved
    if criterion in PREDICTION_CRITERIA and region is None:
        region = experiment_region(
            experiment,
            param_values,
            bounds=None if prediction_points is not None else design_bounds,
            points=prediction_points,
            n_points=n_prediction_points,
            seed=seed,
            constraints=None if compiled is None else compiled.per_run().relaxed(),
        )

    if compiled is not None and compiled.batch_rules:
        if feasible_projection is not None:
            raise ValueError("rules about the runs together cannot be combined with a projection")
        if strategy not in (BatchStrategy.GREEDY, BatchStrategy.JOINT, BatchStrategy.PENALIZED):
            raise ValueError(f"Unknown batch strategy: {strategy!r}")

        def without_rules(m: int, known: np.ndarray) -> np.ndarray:
            free = batch_optimal_experiment(
                experiment,
                param_values,
                design_bounds,
                m,
                criterion=criterion,
                strategy=strategy,
                prior_fim=known if prior_fim is not None or m < n_experiments else None,
                prediction_region=None if resolved is not None else region,
                equality_constraints=eq,
                inequality_constraints=ineq,
                n_starts=n_starts,
                local_refine=local_refine,
                seed=seed,
                exchange_passes=exchange_passes,
                target=resolved,
                initial_designs=initial_designs,
                constraints=compiled.without_rules(),
            )
            return np.array([[d[n] for n in compiled.names] for d in free.designs])

        res = _ruled_batch(
            experiment,
            param_values,
            compiled,
            n_experiments,
            without_rules,
            criterion=criterion,
            strategy=strategy,
            prior_fim=prior_fim,
            region=region,
            equality=eq,
            inequality=ineq,
            n_starts=min(4, (n_starts + 2) // 3),
            seed=seed,
        )
        _warn_if_integration_inaccurate(experiment, param_values, res.designs)
        if resolved is not None:
            _warn_if_target_not_estimable(res.joint_fim, resolved)
            return dataclasses.replace(res, target=resolved)
        _warn_if_singular(res.joint_fim, res.fim_results[0].parameter_names)
        return res

    # Gradients cannot follow allowed values: search between them, then settle on them.
    search = None if compiled is None else compiled.relaxed()
    if strategy == BatchStrategy.GREEDY:
        res = _greedy_batch(
            experiment,
            param_values,
            design_bounds,
            n_experiments,
            criterion=criterion,
            prior_fim=prior_fim,
            region=region,
            equality_constraints=eq,
            inequality_constraints=ineq,
            feasible_projection=feasible_projection,
            n_starts=n_starts,
            local_refine=local_refine,
            seed=seed,
            exchange_passes=exchange_passes,
            initial_designs=list(initial_designs or ()),
            constraints=search,
        )
    elif strategy == BatchStrategy.JOINT:
        # Seed the joint search with the greedy batch: the joint optimum is at
        # least as good by definition, and a joint search from random stacks
        # alone can end below it (replicated optima are hard to reach from
        # distinct random points).
        try:
            greedy = _greedy_batch(
                experiment,
                param_values,
                design_bounds,
                n_experiments,
                criterion=criterion,
                prior_fim=prior_fim,
                region=region,
                equality_constraints=eq,
                inequality_constraints=ineq,
                feasible_projection=feasible_projection,
                n_starts=n_starts,
                local_refine=local_refine,
                seed=seed,
                exchange_passes=exchange_passes,
                initial_designs=list(initial_designs or ()),
                constraints=search,
            )
            extra_starts = [greedy.designs]
        except Exception:  # noqa: BLE001 - the joint search runs without it
            extra_starts = []
        res = _joint_batch(
            experiment,
            param_values,
            design_bounds,
            n_experiments,
            criterion=criterion,
            prior_fim=prior_fim,
            region=region,
            equality_constraints=eq,
            inequality_constraints=ineq,
            feasible_projection=feasible_projection,
            n_starts=n_starts,
            local_refine=local_refine,
            seed=seed,
            extra_starts=extra_starts,
            constraints=search,
        )
    elif strategy == BatchStrategy.PENALIZED:
        res = _penalized_batch(
            experiment,
            param_values,
            design_bounds,
            n_experiments,
            criterion=criterion,
            prior_fim=prior_fim,
            region=region,
            equality_constraints=eq,
            inequality_constraints=ineq,
            feasible_projection=feasible_projection,
            n_starts=n_starts,
            local_refine=local_refine,
            min_distance=min_distance,
            seed=seed,
            constraints=search,
        )
    else:
        raise ValueError(f"Unknown batch strategy: {strategy!r}")
    if compiled is not None:
        if compiled.stepped:
            apart = float(min_distance) if strategy == BatchStrategy.PENALIZED else 0.0

            def too_close(ds: list[dict[str, float]]) -> float:
                gaps = [
                    _min_normalized_distance(x, ds[:i], design_bounds) for i, x in enumerate(ds)
                ]
                return max(0.0, apart - min(gaps))

            designs, fims, value = _settle(
                experiment,
                param_values,
                compiled,
                res.designs,
                criterion,
                prior_fim,
                region,
                eq,
                ineq,
                too_close if apart > 0 else None,
            )
            res = _batch_result(res, designs, fims, criterion, prior_fim, region)
        res = dataclasses.replace(
            res,
            active_constraints=[compiled.active(d) for d in res.designs],
            batch_constraints=compiled.batch_report(res.designs) or None,
        )
    # Judged on the whole batch: the runs picked on the way there are
    # singular by construction until there are as many as parameters.
    _warn_if_integration_inaccurate(experiment, param_values, res.designs)
    if resolved is not None:
        _warn_if_target_not_estimable(res.joint_fim, resolved)
        return dataclasses.replace(res, target=resolved)
    _warn_if_singular(res.joint_fim, res.fim_results[0].parameter_names)
    return res


def _ruled_batch(
    experiment: Experiment,
    param_values: dict[str, float],
    compiled: CompiledConstraints,
    n_experiments: int,
    start: Callable[[int, np.ndarray], np.ndarray],
    *,
    criterion: str,
    strategy: str,
    prior_fim: np.ndarray | None,
    region: Any,
    equality: Sequence[DesignConstraint],
    inequality: Sequence[DesignConstraint],
    n_starts: int,
    seed: int,
) -> BatchDesignResult:
    """A batch under the rules on the runs together."""
    names = compiled.names
    rng = np.random.default_rng(seed)
    centre = {n: 0.5 * (lo + hi) for n, (lo, hi) in compiled.bounds.items()}
    n_responses, n_params = compute_fim(experiment, param_values, centre).jacobian.shape

    def jacobian(x: np.ndarray) -> np.ndarray:
        try:
            design = dict(zip(names, map(float, x)))
            return compute_fim(experiment, param_values, design).whitened_jacobian
        except Exception:  # noqa: BLE001 - a run the model cannot predict is not chosen
            return np.full((n_responses, n_params), np.nan)

    # A scale for each parameter, from a few runs over the box.
    some = compiled.per_run().sample(
        8, lambda box, k: rng.uniform(box[:, 0], box[:, 1], (k, len(box)))
    )
    squares = [np.sum(jacobian(x) ** 2, axis=0) for x in [np.array(list(centre.values())), *some]]
    typical = np.mean([q for q in squares if np.all(np.isfinite(q))] or [np.ones(n_params)], axis=0)
    typical = np.where(typical > 0, typical, max(float(typical.max()), 1.0))
    size = len(region.names) if _is_target(region) else n_params
    search = BatchSearch(
        compiled,
        n_experiments,
        jacobian,
        np.zeros((n_params, n_params)) if prior_fim is None else prior_fim,
        criterion_score(lambda m: _criterion_from_fim(m, criterion, region), criterion, size),
        1e-9 * typical,
        equality=equality,
        inequality=inequality,
        seed=seed,
    )
    plan = search.run(start, n_starts)
    designs = [dict(zip(names, map(float, x))) for x in plan.X]
    return BatchDesignResult(
        designs=designs,
        fim_results=[compute_fim(experiment, param_values, d) for d in designs],
        joint_fim=plan.fim,
        criterion_value=_criterion_from_fim(plan.fim, criterion, region),
        strategy=strategy,
        active_constraints=[compiled.active(d) for d in designs],
        batch_constraints=[*compiled.batch_report(designs), *plan.notes] or None,
        setups=plan.setups,
    )


def _settle(
    experiment: Experiment,
    param_values: dict[str, float],
    compiled: CompiledConstraints,
    designs: Sequence[Mapping[str, float]],
    criterion: str,
    prior_fim: np.ndarray | None,
    region: Any,
    equality: Sequence[DesignConstraint] = (),
    inequality: Sequence[DesignConstraint] = (),
    miss: Callable[[list[dict[str, float]]], float] | None = None,
) -> tuple[list[dict[str, float]], list[FIMResult], float]:
    """``designs`` moved to allowed values, the FIM of each run, and the criterion."""
    known: dict[tuple[float, ...], FIMResult] = {}

    def fim_of(d: Mapping[str, float]) -> FIMResult:
        key = tuple(d[n] for n in compiled.names)
        if key not in known:
            known[key] = compute_fim(experiment, param_values, dict(d), prior_fim=None)
        return known[key]

    def total(ds: Sequence[Mapping[str, float]]) -> np.ndarray:
        fim = sum(fim_of(d).fim for d in ds)
        return fim if prior_fim is None else fim + prior_fim

    # Too few runs to estimate everything: compare them with a ridge, as the picks were.
    start = total(designs)
    ridge = None
    if not _is_target(region) and numerically_singular(start):
        ridge = _selection_ridge(experiment, param_values, compiled.bounds)
    sign = -1.0 if _is_maximization(criterion) else 1.0

    def score(ds: list[dict[str, float]]) -> float:
        fim = total(ds)
        return sign * _criterion_from_fim(fim if ridge is None else fim + ridge, criterion, region)

    settled = compiled.settle(designs, score, equality=equality, inequality=inequality, miss=miss)
    value = _criterion_from_fim(total(settled), criterion, region)
    return settled, [fim_of(d) for d in settled], value


def _batch_result(
    res: BatchDesignResult,
    designs: list[dict[str, float]],
    fims: list[FIMResult],
    criterion: str,
    prior_fim: np.ndarray | None,
    region: Any,
) -> BatchDesignResult:
    """``res`` for other runs."""
    total = np.zeros_like(fims[0].fim) if prior_fim is None else np.array(prior_fim, dtype=float)
    per_round = []
    for r in fims:
        total = total + r.fim
        per_round.append(_criterion_from_fim(total, criterion, region))
    return dataclasses.replace(
        res,
        designs=designs,
        fim_results=fims,
        joint_fim=total,
        criterion_value=per_round[-1],
        per_round_criterion=per_round,
    )


def _selection_ridge(
    experiment: Experiment,
    param_values: dict[str, float],
    design_bounds: dict[str, tuple[float, float]],
) -> np.ndarray | None:
    """A ridge far below the FIM's own scale, for ranking one-at-a-time picks.

    With fewer runs than parameters the accumulated FIM is singular, so every
    candidate scores log det = -inf and which one "wins" is decided by BLAS
    roundoff (or, where the roundoff is exact, nothing wins and the search
    fails). The scale comes from one run at the centre of the design box.
    """
    try:
        centre = {n: 0.5 * (lo + hi) for n, (lo, hi) in design_bounds.items()}
        f0 = compute_fim(experiment, param_values, centre, prior_fim=None).fim
        scale = float(np.trace(f0)) / f0.shape[0]
        return 1e-8 * (scale if np.isfinite(scale) and scale > 0 else 1.0) * np.eye(f0.shape[0])
    except Exception:  # noqa: BLE001 - without a scale the picks run unregularized
        return None


def _selection_prior(running: np.ndarray | None, ridge: np.ndarray | None) -> np.ndarray | None:
    """The prior to rank the next pick against: ``running`` plus ``ridge`` while singular.

    The ridge only steers the choice; callers record the exact per-run FIMs.
    """
    if ridge is None:
        return running
    if running is None:
        return ridge
    if numerically_singular(running):
        return running + ridge
    return running


def _greedy_batch(
    experiment: Experiment,
    param_values: dict[str, float],
    design_bounds: dict[str, tuple[float, float]],
    n_experiments: int,
    *,
    criterion: str,
    prior_fim: np.ndarray | None,
    region: "DesignRegion | None" = None,
    equality_constraints: Sequence[DesignConstraint] = (),
    inequality_constraints: Sequence[DesignConstraint] = (),
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None = None,
    n_starts: int,
    local_refine: bool,
    seed: int,
    exchange_passes: int = 0,
    initial_designs: Sequence[Mapping[str, float]] = (),
    constraints: CompiledConstraints | None = None,
) -> BatchDesignResult:
    """Greedy batch: pick one design at a time, folding each FIM into the prior.

    Optionally polished by exchange sweeps (see :func:`batch_optimal_experiment`).
    """
    running_prior = prior_fim.copy() if prior_fim is not None else None
    designs: list[dict[str, float]] = []
    fim_results: list[FIMResult] = []
    per_round: list[float] = []

    import warnings

    ridge = _selection_ridge(experiment, param_values, design_bounds)

    for i in range(n_experiments):
        # With fewer runs than parameters the accumulated FIM is singular by
        # construction; batch_optimal_experiment checks the finished batch.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="the FIM at the optimal design")
            picked = optimal_experiment(
                experiment,
                param_values,
                design_bounds,
                criterion=criterion,
                prior_fim=_selection_prior(running_prior, ridge),
                equality_constraints=equality_constraints or None,
                inequality_constraints=inequality_constraints or None,
                feasible_projection=feasible_projection,
                n_starts=n_starts,
                local_refine=local_refine,
                # The batch's own region/target: rebuilding it here re-sampled
                # the design box and dropped prediction_points.
                prediction_region=None if _is_target(region) else region,
                target=region if _is_target(region) else None,
                # Replicating an earlier pick is a candidate: while the FIM is
                # singular it can be the only run that helps a target.
                initial_designs=(
                    list(initial_designs) + (list(designs) if _is_target(region) else []) or None
                ),
                seed=seed + i,
                constraints=(
                    None
                    if constraints is None
                    else constraints.next_run(designs, n_experiments - i)
                ),
            )
        per_fim = compute_fim(experiment, param_values, picked.design, prior_fim=None)
        designs.append(picked.design)
        fim_results.append(per_fim)
        running_prior = per_fim.fim.copy() if running_prior is None else running_prior + per_fim.fim
        per_round.append(_criterion_from_fim(running_prior, criterion, region))

    assert running_prior is not None  # n_experiments >= 1

    # Exchange refinement: re-optimize each run given all the others.
    maximize = criterion in (DesignCriterion.D_OPTIMAL, DesignCriterion.E_OPTIMAL)
    current = _criterion_from_fim(running_prior, criterion, region)
    for sweep in range(max(0, int(exchange_passes)) if np.isfinite(current) else 0):
        improved = False
        for i in range(len(designs)):
            others = running_prior - fim_results[i].fim
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="the FIM at the optimal design")
                    picked = optimal_experiment(
                        experiment,
                        param_values,
                        design_bounds,
                        criterion=criterion,
                        prior_fim=others,
                        equality_constraints=equality_constraints or None,
                        inequality_constraints=inequality_constraints or None,
                        feasible_projection=feasible_projection,
                        n_starts=n_starts,
                        local_refine=local_refine,
                        prediction_region=None if _is_target(region) else region,
                        target=region if _is_target(region) else None,
                        initial_designs=(
                            list(initial_designs)
                            + (
                                [d for j, d in enumerate(designs) if j != i]
                                if _is_target(region)
                                else []
                            )
                            or None
                        ),
                        seed=seed + n_experiments + sweep * n_experiments + i,
                        constraints=(
                            None
                            if constraints is None
                            else constraints.next_run(
                                [d for j, d in enumerate(designs) if j != i], 1
                            )
                        ),
                    )
            except Exception:  # noqa: BLE001 - a failed re-search keeps the greedy pick
                continue
            per_fim = compute_fim(experiment, param_values, picked.design, prior_fim=None)
            trial = others + per_fim.fim
            value = _criterion_from_fim(trial, criterion, region)
            gain = (value - current) if maximize else (current - value)
            if np.isfinite(value) and gain > 1e-10 * max(1.0, abs(current)):
                designs[i] = picked.design
                fim_results[i] = per_fim
                running_prior = trial
                current = value
                improved = True
        if not improved:
            break

    if constraints is not None and constraints.batch_limits and local_refine:
        # Runs picked one at a time cannot trade a shared budget with each other.
        try:
            together = _joint_search(
                experiment,
                param_values,
                [constraints.branches[constraints.branch_of(d)] for d in designs],
                criterion=criterion,
                prior_fim=prior_fim,
                region=region,
                equality_constraints=equality_constraints,
                inequality_constraints=inequality_constraints,
                n_starts=0,
                local_refine=True,
                seed=seed,
                extra_starts=[designs],
                n_refine=1,
                constraints=constraints,
            )
        except RuntimeError:
            together = None
        if together is not None and _is_better(together.criterion_value, current, criterion):
            designs, fim_results = together.designs, together.fim_results
            running_prior = together.joint_fim

    # Per-round criterion in final run order.
    per_round = []
    acc = prior_fim.copy() if prior_fim is not None else None
    for r in fim_results:
        acc = r.fim.copy() if acc is None else acc + r.fim
        per_round.append(_criterion_from_fim(acc, criterion, region))

    return BatchDesignResult(
        designs=designs,
        fim_results=fim_results,
        joint_fim=running_prior,
        criterion_value=per_round[-1],
        strategy=BatchStrategy.GREEDY,
        per_round_criterion=per_round,
    )


# The joint search is run for every way of sharing the runs among the branches of
# the constraints, up to this many.
_MAX_BRANCH_SHARES = 20


def _branch_shares(n_experiments: int, n_branches: int, start: Sequence[int]) -> list[list[int]]:
    """Which branch each run takes, one list per joint search; ``start`` comes first.

    Run order does not matter, so these are multisets: all of them when there are
    few, else ``start`` and those that move one of its runs to another branch.
    """
    from itertools import combinations_with_replacement
    from math import comb

    if comb(n_branches + n_experiments - 1, n_experiments) <= _MAX_BRANCH_SHARES:
        others = [list(c) for c in combinations_with_replacement(range(n_branches), n_experiments)]
    else:
        others = [
            [*start[:i], b, *start[i + 1 :]]
            for i in range(n_experiments)
            for b in range(n_branches)
        ]
    shares, seen = [], set()
    for share in [list(start), *others]:
        key = tuple(sorted(share))
        if key not in seen:
            seen.add(key)
            shares.append(share)
    return shares


def _promising_shares(
    experiment: Experiment,
    param_values: dict[str, float],
    constraints: CompiledConstraints,
    shares: list[list[int]],
    start: Sequence[int],
    batch: Sequence[dict[str, float]],
    criterion: str,
    prior_fim: np.ndarray | None,
    region: Any,
) -> list[list[int]]:
    """``start`` and the shares whose moved run looks best next to the rest of ``batch``."""
    fims = _branch_fims(experiment, param_values, constraints)
    own = [np.asarray(compute_fim(experiment, param_values, d).fim) for d in batch]
    total = np.sum(own, axis=0) + (0.0 if prior_fim is None else prior_fim)

    def value(share: list[int]) -> float:
        moved = [i for i, (a, b) in enumerate(zip(share, start)) if a != b]
        if not moved:
            return -np.inf
        return _best_value(fims[share[moved[0]]], total - own[moved[0]], criterion, region)

    return sorted(shares, key=value)[:_MAX_BRANCH_SHARES]


def _joint_batch(
    experiment: Experiment,
    param_values: dict[str, float],
    design_bounds: dict[str, tuple[float, float]],
    n_experiments: int,
    *,
    criterion: str,
    prior_fim: np.ndarray | None,
    region: "DesignRegion | None" = None,
    **options: Any,
) -> BatchDesignResult:
    """Joint batch, ranked against a ridge if no batch identifies every parameter."""

    def search(prior: np.ndarray | None) -> BatchDesignResult:
        return _joint_over_branches(
            experiment,
            param_values,
            design_bounds,
            n_experiments,
            criterion=criterion,
            prior_fim=prior,
            region=region,
            **options,
        )

    try:
        return search(prior_fim)
    except RuntimeError:
        ridged = _ridged_prior(
            experiment, param_values, design_bounds, criterion, prior_fim, region
        )
        if ridged is None:
            raise
    found = search(ridged)
    exact = _batch_result(found, found.designs, found.fim_results, criterion, prior_fim, region)
    return dataclasses.replace(exact, per_round_criterion=None)


def _joint_over_branches(
    experiment: Experiment,
    param_values: dict[str, float],
    design_bounds: dict[str, tuple[float, float]],
    n_experiments: int,
    *,
    criterion: str,
    equality_constraints: Sequence[DesignConstraint] = (),
    inequality_constraints: Sequence[DesignConstraint] = (),
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None = None,
    extra_starts: Sequence[list[dict[str, float]]] = (),
    constraints: CompiledConstraints | None = None,
    **options: Any,
) -> BatchDesignResult:
    """Joint batch; with ``constraints``, the best over the branches the runs can take."""
    if constraints is None:
        return _joint_search(
            experiment,
            param_values,
            [design_bounds] * n_experiments,
            criterion=criterion,
            equality_constraints=equality_constraints,
            inequality_constraints=inequality_constraints,
            feasible_projection=feasible_projection,
            extra_starts=extra_starts,
            **options,
        )
    start = [constraints.branch_of(d) for d in extra_starts[0]] if extra_starts else None
    best: BatchDesignResult | None = None
    failure: RuntimeError | None = None
    shares = _branch_shares(n_experiments, len(constraints.branches), start or [0] * n_experiments)
    if len(constraints.branches) > MAX_SEARCHED:
        if start is None:
            shares = shares[:_MAX_BRANCH_SHARES]
        else:
            shares = _promising_shares(
                experiment,
                param_values,
                constraints,
                shares,
                start,
                extra_starts[0],
                criterion,
                options["prior_fim"],
                options.get("region"),
            )
    for share in shares:
        run_bounds = [constraints.branches[b] for b in share]
        try:
            found = _joint_search(
                experiment,
                param_values,
                run_bounds,
                criterion=criterion,
                equality_constraints=equality_constraints,
                inequality_constraints=inequality_constraints,
                constraints=constraints,
                feasible_projection=(
                    feasible_projection
                    if all(_branch_projection(b, design_bounds, lambda d: d) for b in run_bounds)
                    else None
                ),
                # The greedy batch lies in its own share only.
                extra_starts=extra_starts if share == start else (),
                **options,
            )
        except RuntimeError as e:
            failure = failure or e
            continue
        if best is None or _is_better(found.criterion_value, best.criterion_value, criterion):
            best = found
    if best is None:
        assert failure is not None
        labels = "; ".join(str(c) for c in constraints.constraints)
        raise RuntimeError(f"{failure} The constraints were: [{labels}].") from failure
    return best


def _joint_search(
    experiment: Experiment,
    param_values: dict[str, float],
    run_bounds: Sequence[dict[str, tuple[float, float]]],
    *,
    criterion: str,
    prior_fim: np.ndarray | None,
    region: "DesignRegion | None" = None,
    equality_constraints: Sequence[DesignConstraint] = (),
    inequality_constraints: Sequence[DesignConstraint] = (),
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None = None,
    n_starts: int,
    local_refine: bool,
    seed: int,
    extra_starts: Sequence[list[dict[str, float]]] = (),
    n_refine: int = 4,
    constraints: CompiledConstraints | None = None,
) -> BatchDesignResult:
    """Galvanina-style joint batch: optimize N design vectors simultaneously.

    ``run_bounds`` holds each run's own design box: with ``constraints``, one of
    their branches, whose limits that run has to satisfy.
    """
    n_experiments = len(run_bounds)
    # Per run, its (equality, inequality) limits. The starts are stricter: every
    # run within its even share of a batch limit.
    run_limits = [(list(equality_constraints), list(inequality_constraints))] * n_experiments
    start_limits = run_limits
    batch_limits: list[tuple[str, Callable]] = []
    if constraints is not None:
        batch_limits = constraints.batch_residuals()
        alone = constraints.per_run()
        branches = cast("Sequence[Branch]", run_bounds)
        start_limits = [
            ([*equality_constraints, *b.equality], [*inequality_constraints, *b.inequality])
            for b in branches
        ]
        run_limits = [
            (
                [*equality_constraints, *alone.equality, *(r for is_eq, r in b.own if is_eq)],
                [
                    *inequality_constraints,
                    *alone.inequality,
                    *(r for is_eq, r in b.own if not is_eq),
                ],
            )
            for b in branches
        ]
    design_names = list(run_bounds[0].keys())
    d = len(design_names)
    maximize = _is_maximization(criterion)
    flat_bounds = [bounds[n] for bounds in run_bounds for n in design_names]
    lows = np.array([b[0] for b in flat_bounds], dtype=float)
    highs = np.array([b[1] for b in flat_bounds], dtype=float)
    has_constraints = any(eq or ineq for eq, ineq in start_limits)

    def feasible(z: np.ndarray) -> bool:
        if not has_constraints:
            return True
        runs = unpack(z)
        return (constraints is None or constraints.batch_ok(runs)) and all(
            _is_feasible(p, eq, ineq) for p, (eq, ineq) in zip(runs, run_limits)
        )

    def unpack(z: np.ndarray) -> list[dict[str, float]]:
        stacks = z.reshape(n_experiments, d)
        return [
            {name: float(stacks[i, j]) for j, name in enumerate(design_names)}
            for i in range(n_experiments)
        ]

    def joint_fim_and_pieces(
        designs: list[dict[str, float]],
    ) -> tuple[np.ndarray, list[FIMResult]] | None:
        if not designs:
            return None
        pieces: list[FIMResult] = []
        try:
            first = compute_fim(experiment, param_values, designs[0], prior_fim=None)
        except Exception:
            return None
        pieces.append(first)
        total: np.ndarray = first.fim.copy()
        for design in designs[1:]:
            try:
                piece = compute_fim(experiment, param_values, design, prior_fim=None)
            except Exception:
                return None
            pieces.append(piece)
            total = total + piece.fim
        if prior_fim is not None:
            total = total + prior_fim
        return total, pieces

    log_scale = _log_scaled(criterion, region)

    def objective(z: np.ndarray) -> float:
        designs = unpack(z)
        result = joint_fim_and_pieces(designs)
        if result is None:
            return _SINGULAR_SENTINEL
        fim, _ = result
        crit = _criterion_from_fim(fim, criterion, region)
        if not np.isfinite(crit):
            return _SINGULAR_SENTINEL
        if log_scale:
            return _log_objective(crit, maximize)
        return -crit if maximize else crit

    with_gradient = _make_design_gradient_evaluator(experiment, param_values, design_names)

    def objective_and_gradient(z: np.ndarray) -> tuple[float, np.ndarray | None]:
        assert with_gradient is not None
        pieces = [with_gradient(design) for design in unpack(z)]
        fim = sum(np.asarray(r.fim) for r, _ in pieces)
        if prior_fim is not None:
            fim = fim + prior_fim
        try:
            crit = _criterion_from_fim(fim, criterion, region)
            if not np.isfinite(crit) or (log_scale and crit <= 0):
                return _SINGULAR_SENTINEL, None
            value = _log_objective(crit, maximize) if log_scale else -crit if maximize else crit
            G = _objective_gradient(fim, criterion, region, crit, smooth=False)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return _SINGULAR_SENTINEL, None
        if G is None:
            return value, None
        return value, np.concatenate([pull_back(G) for _, pull_back in pieces])

    search = _DesignSearch(
        objective,
        None if with_gradient is None else objective_and_gradient,
        flat_bounds,
        _adaptive_solver_fd_step(experiment),
    )

    rng = np.random.default_rng(seed)

    def project_stack(z: np.ndarray) -> np.ndarray:
        rows = []
        for point, bounds, (start_eq, start_ineq) in zip(unpack(z), run_bounds, start_limits):
            if feasible_projection is not None:
                point = feasible_projection(point)
            if has_constraints and not _is_feasible(point, start_eq, start_ineq):
                moved = _project_candidates([point], bounds, start_eq, start_ineq)
                # The last is this point, after the interior one it is pulled toward.
                point = moved[-1] if moved else point
            rows.append([point[name] for name in design_names])
        return np.array(rows, dtype=float).ravel()

    # Multi-start: pure random stacks + a few structured ones.
    starts: list[np.ndarray] = []
    for _ in range(n_starts):
        z = rng.uniform(lows, highs)
        starts.append(project_stack(z))
    # Structured: one stack with each row at a distinct quantile of each bound.
    if n_experiments >= 2 and n_starts > 0:
        quantiles = np.repeat(np.linspace(0.0, 1.0, n_experiments), d)
        structured = lows + quantiles * (highs - lows)
        starts.append(project_stack(structured))

    stack_constraints: list[tuple[str, Callable]] = []
    for i, (run_eq, run_ineq) in enumerate(run_limits):
        for g in run_eq:
            stack_constraints.append(("eq", lambda z, ii=i, gg=g: gg(unpack(z)[ii])))
        for h in run_ineq:
            stack_constraints.append(("ineq", lambda z, ii=i, hh=h: hh(unpack(z)[ii])))
    for kind, total in batch_limits:
        stack_constraints.append((kind, lambda z, g=total: g(unpack(z))))

    def _refine_joint(z0: np.ndarray) -> tuple[np.ndarray, float]:
        """Local refinement of one stacked start: SLSQP with constraints, else L-BFGS-B."""
        try:
            res = search.minimize(z0, stack_constraints)
            # SLSQP need not end feasible: accept only a feasible stack.
            if not feasible(np.asarray(res.x)):
                return z0, _SINGULAR_SENTINEL
        except Exception:
            return z0, _SINGULAR_SENTINEL
        if not np.isfinite(res.fun):
            return z0, _SINGULAR_SENTINEL
        return np.asarray(res.x), float(res.fun)

    for stack in extra_starts:
        starts.append(np.array([[p[n] for n in design_names] for p in stack], dtype=float).ravel())

    scored = [(objective(z0), i) for i, z0 in enumerate(starts)]
    scored = [(v, i) for v, i in scored if np.isfinite(v) and v < _SINGULAR_SENTINEL]
    if not scored:
        raise RuntimeError("joint batch: no feasible starting point found")
    scored.sort()
    # Refinement may start from any stack, but only a feasible one can be the
    # answer: an infeasible start often scores best.
    best_val = np.inf
    final_z: np.ndarray | None = None
    for value, i in scored:
        if feasible(starts[i]):
            best_val, final_z = value, starts[i].copy()
            break
    # Refine the best few starts, not only the best: the joint criterion is
    # multimodal in the stacked designs (every permutation is an optimum, and
    # replicate structure separates basins).
    refine_from = [starts[i] for _, i in scored[:n_refine]]
    for extra in starts[len(starts) - len(extra_starts) :]:
        if not any(extra is z for z in refine_from):
            refine_from.append(extra)
    if local_refine:
        for z_start in refine_from:
            z_ref, v_ref = _refine_joint(z_start)
            if v_ref < best_val:
                final_z, best_val = z_ref, v_ref
    if final_z is None:
        raise RuntimeError(
            "joint batch: no batch satisfying the constraints was found. Pass "
            "feasible_projection to seed the search with feasible runs."
        )
    designs = unpack(final_z)
    final = joint_fim_and_pieces(designs)
    if final is None:
        raise RuntimeError("joint batch: final FIM evaluation failed")
    joint_fim, pieces = final
    criterion_value = _criterion_from_fim(joint_fim, criterion, region)

    return BatchDesignResult(
        designs=designs,
        fim_results=pieces,
        joint_fim=joint_fim,
        criterion_value=criterion_value,
        strategy=BatchStrategy.JOINT,
        per_round_criterion=None,
    )


def _penalized_batch(
    experiment: Experiment,
    param_values: dict[str, float],
    design_bounds: dict[str, tuple[float, float]],
    n_experiments: int,
    *,
    criterion: str,
    prior_fim: np.ndarray | None,
    region: "DesignRegion | None" = None,
    equality_constraints: Sequence[DesignConstraint] = (),
    inequality_constraints: Sequence[DesignConstraint] = (),
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None = None,
    n_starts: int,
    local_refine: bool,
    min_distance: float | None,
    seed: int,
    constraints: CompiledConstraints | None = None,
) -> BatchDesignResult:
    """Distance-penalized greedy: pick one at a time, reject picks too close."""
    min_dist = float(min_distance) if min_distance is not None else 0.0
    design_names = list(design_bounds.keys())

    running_prior = prior_fim.copy() if prior_fim is not None else None
    designs: list[dict[str, float]] = []
    fim_results: list[FIMResult] = []
    per_round: list[float] = []
    ridge = _selection_ridge(experiment, param_values, design_bounds)

    for i in range(n_experiments):
        now = None if constraints is None else constraints.next_run(designs, n_experiments - i)
        constrained = now is not None or bool(equality_constraints or inequality_constraints)
        # Ranked against a ridged prior while the batch has fewer runs than
        # parameters (see _selection_ridge); the recorded FIMs are exact.
        selection_prior = _selection_prior(running_prior, ridge)
        found: tuple[dict[str, float], float, FIMResult] | None = None
        any_candidate = False

        def visit(k: int) -> float | None:
            nonlocal found, any_candidate
            eq, ineq = list(equality_constraints), list(inequality_constraints)
            branch: Mapping[str, tuple[float, float]] = design_bounds
            extra: list[dict[str, float]] = []
            if now is not None:
                branch, extra = now.branches[k], [now.witnesses[k]]
                eq += now.branches[k].equality
                ineq += now.branches[k].inequality
            projection = _branch_projection(branch, design_bounds, feasible_projection)

            def pool(count: int, pool_seed: int) -> list[dict[str, float]]:
                candidates = _multi_start_candidates(
                    branch, count, pool_seed, projection=projection
                )
                if constrained:
                    # Only runs that satisfy the constraints may be picked, and
                    # random points in the box rarely do.
                    candidates = candidates + _project_candidates(candidates, branch, eq, ineq)
                    candidates = [c for c in candidates + extra if _is_feasible(c, eq, ineq)]
                return _filter_by_min_distance(candidates, designs, design_bounds, min_dist)

            # Retry with a bigger pool before giving up.
            filtered = pool(n_starts, seed + i) or pool(n_starts * 5, seed + 1000 + i)
            if not filtered:
                return None
            any_candidate = True

            # The region (I/G) or design target goes to both the scan and the
            # refinement: without it the picks were ranked by the untargeted
            # criterion, and I/G or a targeted max_variance found no candidate.
            pick, pick_crit, pick_fim = _scan_candidates(
                experiment, param_values, filtered, criterion, selection_prior, region
            )
            if pick is None or pick_fim is None:
                return None

            if local_refine:
                refined = _refine_single_design(
                    experiment,
                    param_values,
                    pick,
                    design_names,
                    branch,
                    criterion,
                    selection_prior,
                    region=region,
                    equality_constraints=eq,
                    inequality_constraints=ineq,
                )
                if (
                    refined is not None
                    and _is_feasible(refined[0], eq, ineq)
                    and _min_normalized_distance(refined[0], designs, design_bounds) >= min_dist
                    and _is_better(refined[1], pick_crit, criterion)
                ):
                    pick, pick_crit, pick_fim = refined
            if found is None or _is_better(pick_crit, found[1], criterion):
                found = pick, pick_crit, pick_fim
            return -pick_crit if _is_maximization(criterion) else pick_crit

        if now is None:
            visit(0)
        else:
            guess = _branch_guess(
                experiment, param_values, now, design_bounds, criterion, running_prior, region
            )
            visit_branches(now, visit, guess)

        if not any_candidate:
            raise RuntimeError(
                f"penalized batch: no candidate respects min_distance={min_dist} "
                f"from the {len(designs)} already-selected designs"
                + (" and satisfies the constraints." if constrained else ".")
            )
        if found is None:
            raise RuntimeError("penalized batch: no feasible candidate found")
        best = found[0]

        per_fim = compute_fim(experiment, param_values, best, prior_fim=None)
        designs.append(best)
        fim_results.append(per_fim)
        running_prior = per_fim.fim.copy() if running_prior is None else running_prior + per_fim.fim
        per_round.append(_criterion_from_fim(running_prior, criterion, region))

    assert running_prior is not None
    return BatchDesignResult(
        designs=designs,
        fim_results=fim_results,
        joint_fim=running_prior,
        criterion_value=per_round[-1],
        strategy=BatchStrategy.PENALIZED,
        per_round_criterion=per_round,
    )


def _normalized_distance(
    a: dict[str, float],
    b: dict[str, float],
    design_bounds: dict[str, tuple[float, float]],
) -> float:
    """Euclidean distance between two designs after normalising each axis to [0, 1]."""
    total = 0.0
    for name, (lo, hi) in design_bounds.items():
        scale = hi - lo
        if scale <= 0:
            continue
        total += ((a[name] - b[name]) / scale) ** 2
    return float(np.sqrt(total))


def _min_normalized_distance(
    candidate: dict[str, float],
    existing: list[dict[str, float]],
    design_bounds: dict[str, tuple[float, float]],
) -> float:
    """Minimum normalised distance from candidate to any existing design."""
    if not existing:
        return float("inf")
    return min(_normalized_distance(candidate, e, design_bounds) for e in existing)


def _filter_by_min_distance(
    candidates: list[dict[str, float]],
    existing: list[dict[str, float]],
    design_bounds: dict[str, tuple[float, float]],
    min_dist: float,
) -> list[dict[str, float]]:
    """Drop candidates within min_dist (normalised) of any existing design."""
    if min_dist <= 0.0 or not existing:
        return list(candidates)
    return [
        c for c in candidates if _min_normalized_distance(c, existing, design_bounds) >= min_dist
    ]
