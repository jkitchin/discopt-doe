"""Optimal design for models that are linear in their parameters.

Every built-in template in :mod:`discopt.doe.templates` — ``linear``,
``polynomial-1d``, ``response-surface-2d``/``-3d``, and the three ``scheffe-*``
mixture models — has the form

    y(x, θ) = f(x)ᵀ θ

for a basis-function vector ``f(x)`` that does not involve θ. The sensitivity
Jacobian ∂y/∂θ is therefore exactly ``f(x)``, independent of the parameter
values, and the Fisher information collapses to

    FIM = Xᵀ X / σ²        where  X = [f(x₁); …; f(x_n)]

with no differentiation of any kind. That matters for two reasons:

* **It is exact.** This is not an approximation of what
  :func:`~discopt.doe.design.optimal_experiment` computes by autodiff — it is
  the same matrix, reached in closed form. ``tests/test_linear_design.py``
  pins the two together to machine precision.
* **It has no heavy dependencies.** The autodiff path needs jax, which has no
  WebAssembly build, so it cannot run in a browser. This module needs only
  numpy and ``scipy.optimize``, both of which do.

The design *is* still a numerical optimization — the criterion is a nonlinear
function of the design point — so ``scipy.optimize.minimize`` does the same
multi-start search that :mod:`discopt.doe.design` runs. Only the FIM
evaluation inside the loop differs, and it is far cheaper here.

For models that are *not* linear in their parameters (anything built through
``discopt doe new module``), use :func:`~discopt.doe.design.optimal_experiment`
instead; this module will refuse an unknown template rather than silently
computing the wrong Jacobian.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from discopt.doe._design_gradient import SOFT_MAX_POWER
from discopt.doe._seed import IntSeedLike, normalize_seed
from discopt.doe.batch_rules import BatchSearch, criterion_score, hard_to_change
from discopt.doe.constraints import (
    CompiledConstraints,
    Constraint,
    compile_constraints,
    lost_parameters_message,
    visit_branches,
)
from discopt.doe.setups import grouped_information

# Criterion names. These are the same string values as
# ``discopt.doe.design.DesignCriterion`` — deliberately duplicated rather than
# imported, because that module reaches jax through discopt.doe.fim and this
# one must stay importable without it. The two are pinned together in
# tests/test_linear_design.py.
D_OPTIMAL = "determinant"
A_OPTIMAL = "trace"
E_OPTIMAL = "min_eigenvalue"
ME_OPTIMAL = "condition_number"

CRITERIA = (D_OPTIMAL, A_OPTIMAL, E_OPTIMAL, ME_OPTIMAL)

# Prediction-oriented criteria. Unlike the four above they are not functions of
# the FIM alone: they also need the region over which predictions matter (a
# :class:`DesignRegion`). I (also called V or IV) is the average variance of the
# fitted response over the region, G its maximum; both are minimized.
I_OPTIMAL = "average_prediction_variance"
G_OPTIMAL = "max_prediction_variance"
REGION_CRITERIA = (I_OPTIMAL, G_OPTIMAL)
ALL_CRITERIA = CRITERIA + REGION_CRITERIA

# Short names accepted wherever a criterion is: the textbook letters.
CRITERION_ALIASES = {
    "D": D_OPTIMAL,
    "A": A_OPTIMAL,
    "E": E_OPTIMAL,
    "ME": ME_OPTIMAL,
    "I": I_OPTIMAL,
    "V": I_OPTIMAL,
    "IV": I_OPTIMAL,
    "G": G_OPTIMAL,
    # The spelling the rest of the package uses (DesignCriterion, the CLI's
    # --criterion choices, the design targets). Without these, `new symbolic
    # --criterion I` failed: the CLI maps "I" to "average_variance" before the
    # basis search sees it.
    "average_variance": I_OPTIMAL,
    "max_variance": G_OPTIMAL,
}

# Criteria where a larger value is a better design.
_MAXIMIZED = frozenset({D_OPTIMAL, E_OPTIMAL})

# Names of the criteria on a design target (discopt.doe.targets); the region
# criteria map to their targeted counterparts.
_TARGET_NAMES = {
    I_OPTIMAL: "average_variance",
    G_OPTIMAL: "max_variance",
    "average_variance": "average_variance",
    "max_variance": "max_variance",
}


def _is_target(region: Any) -> bool:
    return bool(getattr(region, "is_target", False))


def target_criterion_name(criterion: str) -> str:
    """A criterion name or letter as the targeted criteria spell it."""
    name = str(criterion)
    if name in _TARGET_NAMES:
        return _TARGET_NAMES[name]
    name = normalize_criterion(name)
    return _TARGET_NAMES.get(name, name)


# Returned by the objective when the FIM is singular or the criterion is
# non-finite, so a failed evaluation loses to every real one without letting
# NaN propagate into the optimizer.
_SINGULAR_SENTINEL = 1e12

# Optimal-design criteria are flat near their optimum, and the default
# tolerances stop well short of it (a D-optimal quadratic centre point landed at
# 4.86 instead of 5.0). Tight tolerances cost a few extra iterations per start.
_LBFGSB_OPTIONS = {"ftol": 1e-13, "gtol": 1e-10, "maxiter": 2000}
_SLSQP_OPTIONS = {"ftol": 1e-13, "maxiter": 500}

# How far a returned run may violate a constraint, relative to the constraint's
# scale (see _feasibility_checker). The same value as design._FEASIBILITY_TOL.
_FEASIBILITY_TOL = 1e-6


class InfeasibleDesignError(ValueError, RuntimeError):
    """No design point satisfies the constraints within the design bounds.

    A ``ValueError`` (the inputs describe an empty feasible set, or one the
    search cannot find) that is also a ``RuntimeError``, which is what these
    searches raised for every failure before the feasibility check existed.
    """


# Relative size of the ridge used while the accumulated FIM is rank-deficient:
# small enough never to outvote real information, large enough to make the
# criterion non-degenerate.
_RANK_RIDGE = 1e-8

# Templates whose response is linear in the parameters, and thus whose
# Jacobian is the basis row returned by `design_row`.
LINEAR_TEMPLATES = frozenset(
    {
        "linear",
        "polynomial-1d",
        "response-surface-2d",
        "response-surface-3d",
        "scheffe-linear",
        "scheffe-quadratic",
        "scheffe-special-cubic",
        # The classical generators are design recipes, not models: each one
        # records the basis it is meant to be analysed with in
        # ``template_args["basis"]``.
        "latin-hypercube",
        "maxpro",
        "uniform",
        "central-composite",
        "box-behnken",
        "doehlert",
        "definitive-screening",
    }
)

# Templates whose fitted model comes from template_args["basis"].
CLASSICAL_TEMPLATES = frozenset(
    {
        "latin-hypercube",
        "maxpro",
        "uniform",
        "central-composite",
        "box-behnken",
        "doehlert",
        "definitive-screening",
    }
)

# Bases a classical design can be analysed with.
BASES = ("linear", "quadratic")


def basis_parameter_names(basis: str, n_inputs: int) -> list[str]:
    """Return the coefficient names for a k-factor ``basis``.

    ``"linear"`` gives ``b0`` plus one main effect per factor. ``"quadratic"``
    gives the full quadratic — intercept, main effects, pure squares, then
    two-factor interactions — generalising ``response-surface-2d``/``-3d`` to
    any factor count, which is what lets a 5-factor Box-Behnken design be
    fitted at all.
    """
    if basis == "linear":
        return ["b0"] + [f"b{i + 1}" for i in range(n_inputs)]
    if basis == "quadratic":
        main = [f"b{i + 1}" for i in range(n_inputs)]
        squares = [f"b{i + 1}{i + 1}" for i in range(n_inputs)]
        cross = [f"b{i + 1}{j + 1}" for i in range(n_inputs) for j in range(i + 1, n_inputs)]
        names = ["b0", *main, *squares, *cross]
        if len(set(names)) != len(names):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(
                f"the quadratic basis in {n_inputs} factors would give duplicate coefficient "
                f"names {dup[:5]} (e.g. the main effect of factor 11 and the square of factor "
                "1 are both 'b11'); the bNN naming supports at most 10 factors"
            )
        return names
    raise ValueError(f"unknown basis {basis!r}; expected one of {list(BASES)}")


def basis_terms(
    template: str,
    template_args: Mapping[str, Any],
    parameter_names: Sequence[str],
    input_names: Sequence[str],
) -> list[dict[str, int]]:
    """Return the basis function multiplying each parameter, as factor powers.

    Every basis here is a monomial in the factors, so a term is fully described
    by the power of each factor in it: ``{}`` is the intercept, ``{"T": 1}`` is
    a main effect, ``{"T": 2}`` a pure square, ``{"T": 1, "P": 1}`` a two-factor
    interaction. The i-th entry is the term :func:`design_row` evaluates into
    column i, so the two must be read together — a change to one is wrong
    without the same change to the other, and
    ``tests/test_linear_design.py::test_basis_terms_reproduce_the_design_row``
    fails if they disagree.

    This is what lets a caller *write the model down* — ``y = b0 + b1·T +
    b11·T²`` — from workbook metadata alone, without a symbolic layer. The
    arguments are exactly :func:`design_row`'s, minus the run.

    Returns
    -------
    list of dict
        One mapping of factor name to positive integer power per parameter, in
        ``parameter_names`` order.
    """
    names = list(input_names)

    if template in CLASSICAL_TEMPLATES:
        # A design recipe, not a model: the basis travels in the metadata.
        basis = str(template_args.get("basis", "quadratic"))
        if basis == "linear":
            template = "linear"
        elif basis == "quadratic":
            return [{}, *_main_terms(names), *_square_terms(names), *_cross_terms(names)]
        else:
            raise ValueError(f"unknown basis {basis!r}; expected one of {list(BASES)}")

    if template == "linear":
        return [{}, *_main_terms(names)]

    if template == "polynomial-1d":
        x = names[0]
        degree = int(template_args.get("degree", len(parameter_names) - 1))
        return [{} if j == 0 else {x: j} for j in range(degree + 1)]

    if template in ("response-surface-2d", "response-surface-3d"):
        return [{}, *_main_terms(names), *_square_terms(names), *_cross_terms(names)]

    if template in ("scheffe-linear", "scheffe-quadratic", "scheffe-special-cubic"):
        # Mixture models have no intercept: the factors sum to a constant, so
        # one would be perfectly collinear with the main effects.
        terms = _main_terms(names)
        if template == "scheffe-linear":
            return terms
        terms += _cross_terms(names)
        if template == "scheffe-quadratic":
            return terms
        q = len(names)
        terms += [
            {names[i]: 1, names[j]: 1, names[k]: 1}
            for i in range(q)
            for j in range(i + 1, q)
            for k in range(j + 1, q)
        ]
        return terms

    raise ValueError(
        f"unknown template {template!r}; linear-design supports {sorted(LINEAR_TEMPLATES)}"
    )


def _main_terms(names: Sequence[str]) -> list[dict[str, int]]:
    return [{n: 1} for n in names]


def _square_terms(names: Sequence[str]) -> list[dict[str, int]]:
    return [{n: 2} for n in names]


def _cross_terms(names: Sequence[str]) -> list[dict[str, int]]:
    k = len(names)
    return [{names[i]: 1, names[j]: 1} for i in range(k) for j in range(i + 1, k)]


def design_row(
    template: str,
    template_args: Mapping[str, Any],
    parameter_names: Sequence[str],
    input_names: Sequence[str],
    row: Mapping[str, Any],
) -> np.ndarray:
    """Return the design-matrix row ``f(x)`` for one run.

    The entries are the basis functions multiplying each parameter,
    evaluated at this run's inputs, ordered to match ``parameter_names``.
    Because the built-in templates are linear in their parameters, this row
    is simultaneously the regression basis used to fit them and the
    sensitivity Jacobian ∂y/∂θ used to design them.

    Parameters
    ----------
    template : str
        Template name; must be one of :data:`LINEAR_TEMPLATES`.
    template_args : mapping
        Template metadata. Only ``degree`` is read, for ``polynomial-1d``.
    parameter_names : sequence of str
        Ordered parameter names, used to infer the polynomial degree when
        ``template_args`` omits it.
    input_names : sequence of str
        Ordered factor names.
    row : mapping
        Factor values for this run, keyed by name.

    Returns
    -------
    numpy.ndarray
        Basis vector of length ``len(parameter_names)``.
    """
    xs = {name: float(row[name]) for name in input_names}

    if template in CLASSICAL_TEMPLATES:
        # A design recipe, not a model: the analysis basis travels in the
        # workbook metadata alongside the generator's own options.
        basis = str(template_args.get("basis", "quadratic"))
        if basis == "linear":
            template = "linear"
        elif basis == "quadratic":
            vals = [xs[n] for n in input_names]
            k = len(input_names)
            cross = [vals[i] * vals[j] for i in range(k) for j in range(i + 1, k)]
            return np.array([1.0, *vals, *[v * v for v in vals], *cross], dtype=np.float64)
        else:
            raise ValueError(f"unknown basis {basis!r}; expected one of {list(BASES)}")

    if template == "linear":
        return np.array([1.0] + [xs[n] for n in input_names], dtype=np.float64)

    if template == "polynomial-1d":
        x = xs[input_names[0]]
        degree = int(template_args.get("degree", len(parameter_names) - 1))
        return np.array([x**j for j in range(degree + 1)], dtype=np.float64)

    if template in ("response-surface-2d", "response-surface-3d"):
        n = len(input_names)
        vals = [xs[n_] for n_ in input_names]
        cross = [vals[i] * vals[j] for i in range(n) for j in range(i + 1, n)]
        return np.array([1.0, *vals, *[v * v for v in vals], *cross], dtype=np.float64)

    if template in ("scheffe-linear", "scheffe-quadratic", "scheffe-special-cubic"):
        vals = [xs[n_] for n_ in input_names]
        q = len(input_names)
        terms: list[float] = list(vals)
        if template == "scheffe-linear":
            return np.array(terms, dtype=np.float64)
        terms.extend(vals[i] * vals[j] for i in range(q) for j in range(i + 1, q))
        if template == "scheffe-quadratic":
            return np.array(terms, dtype=np.float64)
        terms.extend(
            vals[i] * vals[j] * vals[k]
            for i in range(q)
            for j in range(i + 1, q)
            for k in range(j + 1, q)
        )
        return np.array(terms, dtype=np.float64)

    raise ValueError(
        f"unknown template {template!r}; linear-design supports {sorted(LINEAR_TEMPLATES)}"
    )


def design_matrix(
    template: str,
    template_args: Mapping[str, Any],
    parameter_names: Sequence[str],
    input_names: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """Stack :func:`design_row` over ``rows`` into an ``(n_runs, n_params)`` matrix."""
    if not rows:
        return np.zeros((0, len(parameter_names)), dtype=np.float64)
    return np.array(
        [design_row(template, template_args, parameter_names, input_names, r) for r in rows],
        dtype=np.float64,
    )


def linear_fim(X: np.ndarray, sigma: float) -> np.ndarray:
    """Return ``Xᵀ X / σ²``, the Fisher information of a linear model.

    Parameters
    ----------
    X : numpy.ndarray
        Design matrix, shape ``(n_runs, n_params)``.
    sigma : float
        Measurement-error standard deviation; must be positive. A zero would
        make the information infinite, which silently poisons every criterion.
    """
    s = float(sigma)
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError(f"measurement error must be positive and finite, got {sigma!r}")
    Xa = np.asarray(X, dtype=np.float64)
    if Xa.ndim != 2:
        raise ValueError(f"design matrix must be 2-D, got shape {Xa.shape}")
    return Xa.T @ Xa / (s * s)


def normalize_criterion(criterion: str) -> str:
    """Map a criterion name or textbook letter (``"D"``, ``"I"``, ...) to its canonical name.

    Raises ``ValueError`` for an unknown name.
    """
    name = str(criterion)
    name = CRITERION_ALIASES.get(name, CRITERION_ALIASES.get(name.upper(), name))
    if name not in ALL_CRITERIA:
        raise ValueError(
            f"unknown criterion {criterion!r}; expected one of {list(ALL_CRITERIA)} "
            f"or {sorted(CRITERION_ALIASES)}"
        )
    return name


def numerically_singular(fim: np.ndarray) -> bool:
    """Rank-deficient up to round-off, judged on the correlation-scaled matrix.

    The scaling makes the answer independent of the parameters' units.
    """
    fim = np.asarray(fim, dtype=float)
    d = np.sqrt(np.clip(np.diag(fim), 0.0, None))
    if not np.all(np.isfinite(fim)) or np.any(d == 0):
        return True
    return int(np.linalg.matrix_rank(fim / d[:, None] / d)) < fim.shape[0]


def log_det(fim: np.ndarray) -> float:
    """``log det(FIM)``, or ``-inf`` unless the FIM is positive definite beyond round-off.

    ``slogdet`` stays finite where ``det`` over- or underflows, but its sign is
    no test of singularity: the determinant of a rank-deficient FIM is round-off
    of either sign, so about half of such designs got a finite value (which
    half depends on the platform's BLAS).
    """
    fim = np.asarray(fim, dtype=float)
    if not np.all(np.isfinite(fim)):
        return float("-inf")
    sign, value = np.linalg.slogdet(fim)
    if sign <= 0 or not np.isfinite(value) or numerically_singular(fim):
        return float("-inf")
    return float(value)


def trace_inverse(fim: np.ndarray) -> float:
    """A-optimality ``trace(FIM^{-1})``, or ``inf`` unless the FIM is positive definite.

    ``np.linalg.inv`` raises only for an *exactly* singular matrix. For a
    numerically singular FIM (rank-deficient up to round-off, e.g. two sampling
    times at the same point) it returns garbage whose trace is frequently a huge
    *negative* number, and a minimizing search then prefers exactly the designs
    that cannot estimate the parameters. Going through a Cholesky factor refuses
    any matrix that is not positive definite, and computes the trace stably as
    ``||L^{-1}||_F^2`` when it is.
    """
    fim = np.asarray(fim, dtype=float)
    if not np.all(np.isfinite(fim)):
        return float("inf")
    try:
        L = np.linalg.cholesky(0.5 * (fim + fim.T))
        L_inv = np.linalg.inv(L)
    except np.linalg.LinAlgError:
        return float("inf")
    value = float(np.sum(L_inv**2))
    return value if np.isfinite(value) else float("inf")


def evaluate_criterion(
    fim: np.ndarray, criterion: str, *, region: DesignRegion | None = None
) -> float:
    """Evaluate a design criterion on a FIM.

    Matches :func:`discopt.doe.design._evaluate_criterion` term for term:
    D is ``log det`` (:func:`log_det`, ``-inf`` for a singular FIM), A is
    ``trace(FIM⁻¹)``, E is the minimum eigenvalue, and ME is the condition number.

    The prediction criteria need ``region``: I is the average of
    ``f(x)ᵀ FIM⁻¹ f(x)`` over the region, ``trace(FIM⁻¹ W)`` with ``W`` the
    region's moment matrix, and G is its maximum over the region's grid.
    Because the FIM carries ``1/σ²``, both are variances of the fitted
    response in the response's own units. A singular FIM scores ``inf``.
    """
    if _is_target(region):
        # A design target (discopt.doe.targets.ResolvedTarget): the criterion
        # is taken on the targets' covariance.
        return region.criterion(fim, target_criterion_name(criterion))
    criterion = normalize_criterion(criterion)
    if criterion == D_OPTIMAL:
        return log_det(fim)
    if criterion == A_OPTIMAL:
        return trace_inverse(fim)
    if criterion == E_OPTIMAL:
        return float(np.min(np.linalg.eigvalsh(fim)))
    if criterion == ME_OPTIMAL:
        return float(np.linalg.cond(fim))
    if region is None:
        raise ValueError(
            f"criterion {criterion!r} is about prediction over a region; pass region= "
            "(see DesignRegion / design_region)"
        )
    if criterion == I_OPTIMAL:
        return region.average_variance(fim)
    return region.max_variance(fim)


def is_maximized(criterion: str) -> bool:
    """Return True when a larger criterion value means a better design."""
    if str(criterion) in ("average_variance", "max_variance"):
        return False
    return normalize_criterion(criterion) in _MAXIMIZED


# --------------------------------------------------------------------------
# Regions for the prediction criteria (I and G)
# --------------------------------------------------------------------------


@dataclass
class DesignRegion:
    """Where predictions matter, reduced to what the I and G criteria need.

    Attributes
    ----------
    moment_rows : numpy.ndarray
        ``(m, p)`` model rows ``f(x)`` at the integration points.
    weights : numpy.ndarray
        ``(m,)`` integration weights, summing to 1.
    grid_rows : numpy.ndarray
        ``(g, p)`` model rows on the grid over which G takes its maximum.
    points, grid_points : numpy.ndarray
        The corresponding input points, ``(m, k)`` and ``(g, k)``.
    method : str
        How the region was discretized, e.g. ``"gauss-legendre"``, ``"sobol"``,
        ``"points"``.
    """

    moment_rows: np.ndarray
    weights: np.ndarray
    grid_rows: np.ndarray
    points: np.ndarray
    grid_points: np.ndarray
    method: str

    @cached_property
    def moment_matrix(self) -> np.ndarray:
        """``W = ∫ f(x) f(x)ᵀ dx / vol``: the region's average outer product.

        Cached: a region is built once and never mutated, while the I criterion
        reads this on every candidate evaluation inside the design search, so
        recomputing the product each time is pure overhead.
        """
        F = self.moment_rows
        return F.T @ (F * self.weights[:, None])

    def average_variance(self, fim: np.ndarray) -> float:
        """I-criterion: average of ``f(x)ᵀ FIM⁻¹ f(x)`` over the region."""
        try:
            val = float(np.trace(np.linalg.solve(fim, self.moment_matrix)))
        except np.linalg.LinAlgError:
            return np.inf
        return val if np.isfinite(val) and val >= 0 else np.inf

    def soft_max_variance(self, fim: np.ndarray, q: float = SOFT_MAX_POWER) -> float:
        """Smooth upper-envelope of the variances, ``(mean v^q)^(1/q)``.

        A differentiable stand-in for :meth:`max_variance` that the local
        optimizer can follow (the exact maximum is piecewise, and a gradient
        search stalls on its kinks). It approaches the maximum as ``q`` grows.
        """
        try:
            sol = np.linalg.solve(fim, self.grid_rows.T)
        except np.linalg.LinAlgError:
            return np.inf
        v = np.einsum("ij,ji->i", self.grid_rows, sol)
        if not np.all(np.isfinite(v)) or np.min(v) < 0:
            return np.inf
        vmax = float(np.max(v))
        if vmax <= 0:
            return 0.0
        return vmax * float(np.mean((v / vmax) ** q)) ** (1.0 / q)

    def max_variance(self, fim: np.ndarray) -> float:
        """G-criterion: maximum of ``f(x)ᵀ FIM⁻¹ f(x)`` over the region's grid."""
        try:
            sol = np.linalg.solve(fim, self.grid_rows.T)
        except np.linalg.LinAlgError:
            return np.inf
        v = np.einsum("ij,ji->i", self.grid_rows, sol)
        val = float(np.max(v))
        return val if np.isfinite(val) and np.min(v) > -1e-12 * max(1.0, val) else np.inf


# Gauss-Legendre nodes per dimension (tensor rule) and uniform grid points per
# dimension (for G), chosen to keep the total near a few thousand points.
_GL_NODES = {1: 24, 2: 16, 3: 10, 4: 7}
_GRID_POINTS = {1: 201, 2: 41, 3: 13, 4: 7}


def design_region(
    basis: Callable[[np.ndarray], np.ndarray],
    input_names: Sequence[str],
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    points: Sequence[Mapping[str, float]] | np.ndarray | None = None,
    weights: Sequence[float] | None = None,
    inequality_constraints: Sequence[Callable[[dict[str, float]], float]] | None = None,
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None = None,
    n_points: int = 4096,
    seed: IntSeedLike = 0,
) -> DesignRegion:
    """Discretize a region for the I and G criteria.

    * **Explicit points** (``points``, e.g. from
      :func:`discopt.doe.prediction.region_points` for a mixture simplex): used
      as-is, for both the average (equal ``weights`` unless given) and the
      maximum.
    * **A box** (``bounds``, no constraints) with up to 4 factors: the average
      uses a tensor Gauss-Legendre rule, exact for polynomial models of degree
      up to 13 per factor or more; the maximum is taken on a uniform tensor grid
      that includes the faces and corners, where polynomial prediction variance
      peaks. With 5 or more factors the average uses ``n_points`` scrambled
      Sobol points, equally weighted, and the maximum those points plus the
      corners.
    * **A constrained box** (``inequality_constraints`` or a
      ``feasible_projection``): ``n_points`` Sobol points in the box, kept if
      they satisfy every ``h(x) >= 0`` and mapped by the projection. A
      projection does not generally give a *uniform* sample of the feasible set,
      so for mixtures prefer explicit ``points``.

    G is a maximum over finitely many points, so it can only under-estimate the
    true maximum; the dense grids above keep the error small for low-order
    polynomial models, and an explicit fine grid gives full control.

    Parameters
    ----------
    basis : callable
        ``f(x_vector) -> model row``, ``x_vector`` ordered by ``input_names``.
    input_names : sequence of str
        Factor names.
    bounds : mapping name -> (lb, ub), optional
        The box. Required unless ``points`` is given.
    points, weights : optional
        Explicit region points (mappings or an ``(m, k)`` array) and weights.
    inequality_constraints, feasible_projection : optional
        Restrict the box, as in :func:`linear_batch_design`.
    n_points : int, default 4096
        Sample size for sampled regions.
    seed : int or numpy.random.Generator, default 0
        Seed for the Sobol scrambling.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different results). Must be non-negative.
    """
    seed = normalize_seed(seed)
    names = list(input_names)
    k = len(names)

    def rows_of(X: np.ndarray) -> np.ndarray:
        return np.array([np.asarray(basis(x), dtype=np.float64) for x in X], dtype=np.float64)

    if points is not None:
        if isinstance(points, np.ndarray):
            X = np.atleast_2d(np.asarray(points, dtype=np.float64))
        else:
            X = np.array([[float(pt[n]) for n in names] for pt in points], dtype=np.float64)
        if X.shape[0] < 1 or X.shape[1] != k:
            raise ValueError(f"points must have shape (m, {k})")
        w = (
            np.full(X.shape[0], 1.0 / X.shape[0])
            if weights is None
            else np.asarray(weights, dtype=np.float64)
        )
        if w.shape != (X.shape[0],) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be non-negative, one per point, not all zero")
        F = rows_of(X)
        return DesignRegion(F, w / w.sum(), F, X, X, "points")

    if bounds is None:
        raise ValueError("design_region needs bounds= (a box) or points=")
    missing = [n for n in names if n not in bounds]
    if missing:
        raise ValueError(f"bounds missing entries for {missing}")
    lo = np.array([float(bounds[n][0]) for n in names])
    hi = np.array([float(bounds[n][1]) for n in names])
    if np.any(hi <= lo):
        raise ValueError("bounds must satisfy ub > lb")

    from itertools import product

    corners = np.array(list(product(*zip(lo, hi))), dtype=np.float64)
    constrained = bool(inequality_constraints) or feasible_projection is not None
    if not constrained and k in _GL_NODES:
        nodes, gw = np.polynomial.legendre.leggauss(_GL_NODES[k])
        grids = [lo[j] + (nodes + 1.0) * (hi[j] - lo[j]) / 2.0 for j in range(k)]
        X = np.array(list(product(*grids)), dtype=np.float64)
        w = np.array([np.prod(c) for c in product(*([gw] * k))], dtype=np.float64)
        G = np.array(
            list(product(*[np.linspace(lo[j], hi[j], _GRID_POINTS[k]) for j in range(k)])),
            dtype=np.float64,
        )
        F, FG = rows_of(X), rows_of(G)
        return DesignRegion(F, w / w.sum(), FG, X, G, "gauss-legendre")

    from scipy.stats import qmc

    m = 1 << max(4, int(np.ceil(np.log2(max(16, int(n_points))))))
    U = qmc.Sobol(d=k, scramble=True, seed=seed).random(m)
    X = lo + U * (hi - lo)
    if not constrained:
        # The corners belong in the grid for the maximum (G), where polynomial
        # prediction variance peaks, but not among the averaging points (I):
        # given equal weight next to the Sobol points they over-weighted the
        # corners, by 2^k / (2^k + n_points), biasing the moment matrix
        # (W[1,1] = 0.47 instead of 1/3 for 10 factors, and I of a 2^10
        # factorial 31 % high).
        F = rows_of(X)
        G = np.vstack([X, corners])
        return DesignRegion(F, np.full(X.shape[0], 1.0 / X.shape[0]), rows_of(G), X, G, "sobol")
    else:
        keep = []
        for x in X:
            d = dict(zip(names, map(float, x)))
            if feasible_projection is not None:
                d = feasible_projection(d)
            if all(float(h(d)) >= -1e-12 for h in (inequality_constraints or ())):
                keep.append([d[n] for n in names])
        if len(keep) < 2 * k + 2:
            raise ValueError(
                "too few sampled points satisfy the constraints to represent the region; "
                "pass explicit points="
            )
        X = np.array(keep, dtype=np.float64)
    F = rows_of(X)
    w = np.full(X.shape[0], 1.0 / X.shape[0])
    return DesignRegion(F, w, F, X, X, "sobol")


def _check_measurement_error(sigma: Any) -> float:
    """σ as a positive finite float, or a ``ValueError`` (as :func:`linear_fim`)."""
    try:
        s = float(sigma)
    except (TypeError, ValueError):
        raise ValueError(f"measurement_error must be a positive number, got {sigma!r}") from None
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError(
            f"measurement_error must be positive and finite, got {sigma!r}: it is the "
            "response standard deviation, and the information is 1/σ² per run"
        )
    return s


def _check_n_experiments(n: Any) -> int:
    """A run count as an int >= 1; a non-integer (``4.7``) is refused, not truncated."""
    if isinstance(n, bool):
        raise ValueError(f"n_experiments must be a positive integer, got {n!r}")
    try:
        as_int = int(n)
        integral = float(n) == float(as_int)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"n_experiments must be a positive integer, got {n!r}") from None
    if not integral:
        raise ValueError(f"n_experiments must be a whole number of runs, got {n!r}")
    if as_int < 1:
        raise ValueError(f"n_experiments must be >= 1, got {n!r}")
    return as_int


def _check_basis_shape(
    basis: Callable[[np.ndarray], np.ndarray],
    lbs: np.ndarray,
    ubs: np.ndarray,
    parameter_names: Sequence[str],
    described: str,
) -> None:
    """Evaluate the model row once, at the box centre, and check its length.

    A mismatch (``parameter_names`` for a cubic on a quadratic template,
    ``response-surface-2d`` with three inputs) otherwise surfaces deep in the
    search as "failed to find a finite criterion value ... check the bounds".
    """
    try:
        row = np.asarray(basis(0.5 * (lbs + ubs)), dtype=np.float64).ravel()
    except Exception as exc:  # noqa: BLE001 - re-raised with context
        raise ValueError(f"cannot evaluate the model row of {described}: {exc}") from exc
    if row.shape[0] != len(parameter_names):
        raise ValueError(
            f"{described} gives {row.shape[0]} model terms per run, but "
            f"{len(parameter_names)} parameter_names were given {list(parameter_names)}; "
            "they must match one to one (see discopt.doe.templates.template_parameter_names)"
        )


def _metrics(fim: np.ndarray) -> dict[str, float]:
    return {
        "log_det_fim": evaluate_criterion(fim, D_OPTIMAL),
        "trace_fim_inv": evaluate_criterion(fim, A_OPTIMAL),
        "min_eigenvalue": evaluate_criterion(fim, E_OPTIMAL),
        "condition_number": evaluate_criterion(fim, ME_OPTIMAL),
    }


@dataclass
class LinearDesignResult:
    """One optimal design point for a linear-in-parameters model.

    Attribute names mirror :class:`discopt.doe.design.DesignResult` so the two
    are interchangeable at the call site, but this one carries a plain FIM
    array instead of a ``FIMResult`` (that type lives in the jax-bound module).
    """

    design: dict[str, float]
    fim: np.ndarray
    criterion_value: float
    criterion: str
    parameter_names: list[str] = field(default_factory=list)
    #: The ``constraints=`` that restrict this run (None when there are none).
    active_constraints: list[str] | None = None

    @property
    def parameter_covariance(self) -> np.ndarray:
        """Predicted parameter covariance if this experiment is run."""
        try:
            return np.linalg.inv(self.fim)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(self.fim)

    @property
    def predicted_standard_errors(self) -> np.ndarray:
        """Predicted standard error for each parameter."""
        return np.sqrt(np.diag(self.parameter_covariance))

    @property
    def metrics(self) -> dict[str, float]:
        """All optimality metrics at this design."""
        return _metrics(self.fim)

    def summary(self) -> str:
        """Human-readable summary of the optimal design."""
        lines = ["Optimal Experimental Design (linear model)", "=" * 50]
        for name, val in self.design.items():
            lines.append(f"  {name:>15s} = {val:.6g}")
        lines.append("")
        m = self.metrics
        lines.append(f"  D-opt (log det FIM)  = {m['log_det_fim']:.4g}")
        lines.append(f"  A-opt (trace FIM⁻¹)  = {m['trace_fim_inv']:.4g}")
        lines.append(f"  E-opt (min eigenval) = {m['min_eigenvalue']:.4g}")
        lines.append(f"  Condition number     = {m['condition_number']:.4g}")
        if self.parameter_names:
            lines.append("")
            se = self.predicted_standard_errors
            for i, name in enumerate(self.parameter_names):
                lines.append(f"  SE({name}) = {se[i]:.4g}")
        if self.active_constraints is not None:
            lines.append("")
            lines.append("  Active constraints:" + ("" if self.active_constraints else " none"))
            lines.extend(f"    {c}" for c in self.active_constraints)
        return "\n".join(lines)


@dataclass
class LinearBatchDesignResult:
    """A batch of optimal design points for a linear-in-parameters model."""

    designs: list[dict[str, float]]
    joint_fim: np.ndarray
    criterion_value: float
    criterion: str
    per_round_criterion: list[float]
    parameter_names: list[str] = field(default_factory=list)
    #: Per run, the ``constraints=`` that restrict it (None when there are none).
    active_constraints: list[list[str]] | None = None
    #: The limits on the batch as a whole, each with the total reached.
    batch_constraints: list[str] | None = None
    #: The setup of each run, numbered from 1, under a ``HardToChange`` rule.
    setups: list[int] | None = None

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
        return np.sqrt(np.diag(self.parameter_covariance))

    @property
    def metrics(self) -> dict[str, float]:
        return _metrics(self.joint_fim)


def _basis_evaluator(
    template: str,
    template_args: Mapping[str, Any],
    parameter_names: Sequence[str],
    input_names: Sequence[str],
) -> Callable[[np.ndarray], np.ndarray]:
    """Return ``f(x_vector) -> basis row``, closing over the template metadata."""
    names = list(input_names)

    def basis(x: np.ndarray) -> np.ndarray:
        row = {n: float(v) for n, v in zip(names, x)}
        return design_row(template, template_args, parameter_names, names, row)

    return basis


def _setup_ratio(compiled: CompiledConstraints | None) -> float:
    rule = hard_to_change(compiled)
    return 0.0 if rule is None else rule.variance_ratio


def _uniform_draw(rng: np.random.Generator) -> Callable[[np.ndarray, int], np.ndarray]:
    return lambda box, k: rng.uniform(box[:, 0], box[:, 1], (k, len(box)))


def _on_vector(residual: Any) -> Callable[[np.ndarray], float]:
    """A compiled limit as SLSQP wants it: a float from the vector of settings."""
    return lambda x: float(residual.values(np.asarray(x, dtype=np.float64)[None, :])[0])


def _search_branches(
    basis: Callable[[np.ndarray], np.ndarray],
    accumulated: np.ndarray,
    sigma: float,
    *args: Any,
    compiled: CompiledConstraints | None,
    criterion: str,
    **kwargs: Any,
) -> tuple[np.ndarray, float] | None:
    """:func:`_search_one_point`, on the branches of the constraints when there are any."""
    if compiled is None:
        return _search_one_point(basis, accumulated, sigma, *args, criterion=criterion, **kwargs)
    sign = -1.0 if is_maximized(criterion) else 1.0
    best: tuple[np.ndarray, float] | None = None

    def visit(k: int) -> float | None:
        nonlocal best
        found = _search_one_point(
            basis,
            accumulated,
            sigma,
            *args,
            criterion=criterion,
            compiled=compiled,
            branch=k,
            **kwargs,
        )
        if found is None:
            return None
        if best is None or sign * found[1] < sign * best[1]:
            best = found
        return sign * found[1]

    rng = np.random.default_rng(0)
    n_p = accumulated.shape[0]
    ridge = np.asarray(kwargs.get("regularization", 0.0), dtype=np.float64)
    start = accumulated + (ridge if ridge.ndim == 2 else ridge * np.eye(n_p))

    def guess(k: int) -> float:
        """The best of a few random runs."""
        value = np.inf
        for x in compiled.sample_branch(k, 16, _uniform_draw(rng)):
            f = basis(x)
            trial = start + np.outer(f, f) / sigma**2
            try:
                v = sign * evaluate_criterion(trial, criterion, region=kwargs.get("region"))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                continue
            value = min(value, v) if np.isfinite(v) else value
        return value

    visit_branches(compiled, visit, guess)
    return best


def _search_one_point(
    basis: Callable[[np.ndarray], np.ndarray],
    accumulated: np.ndarray,
    sigma: float,
    lbs: np.ndarray,
    ubs: np.ndarray,
    criterion: str,
    n_starts: int,
    rng: np.random.Generator,
    input_names: Sequence[str],
    equality_constraints: Sequence[Callable[[dict[str, float]], float]],
    inequality_constraints: Sequence[Callable[[dict[str, float]], float]],
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None,
    regularization: float | np.ndarray = 0.0,
    region: DesignRegion | None = None,
    start: np.ndarray | None = None,
    compiled: CompiledConstraints | None = None,
    branch: int = 0,
) -> tuple[np.ndarray, float] | None:
    """Multi-start search for the point that best improves ``accumulated``.

    With ``compiled`` constraints the search stays in one of their branches,
    starts from runs that satisfy them, and returns only such a run.

    ``region`` is required for the I and G criteria. ``start``, when given, is
    tried as the first starting point (the exchange pass seeds it with the run
    being replaced, so a run already at the optimum is not lost to the random
    restarts).

    ``regularization`` adds a diagonal ridge (a scalar ``ε·I`` or a per-parameter
    vector) to every trial FIM before it is scored. It is only used while
    ``accumulated`` is rank-deficient, where the unregularized criterion is
    degenerate (the same ``-inf`` / ``inf`` for every candidate) and the choice
    of point would otherwise be arbitrary.

    With constraints, only points that satisfy every constraint (within
    :data:`_FEASIBILITY_TOL`, relative to the constraint's scale) are returned:
    SLSQP does not guarantee a feasible result, and an infeasible one often
    scores best. ``None`` means no finite, feasible point was found.
    """
    maximize = is_maximized(criterion)
    inv_var = 1.0 / (float(sigma) ** 2)
    reg = np.asarray(regularization, dtype=np.float64)
    if reg.ndim == 0:
        ridge = float(reg) * np.eye(accumulated.shape[0]) if float(reg) else 0.0
    else:
        ridge = np.diag(reg)

    def to_design(x: np.ndarray) -> dict[str, float]:
        return {n: float(v) for n, v in zip(input_names, x)}

    def project(x: np.ndarray) -> np.ndarray:
        if feasible_projection is None:
            return x
        projected = feasible_projection(to_design(x))
        return np.array([projected[n] for n in input_names], dtype=np.float64)

    def trial_fim(x: np.ndarray) -> np.ndarray:
        f = basis(x)
        # Rank-1 update: one more run adds f fᵀ/σ² to the information.
        return accumulated + np.outer(f, f) * inv_var + ridge

    def exact(x: np.ndarray) -> float:
        """The criterion itself, as a minimization objective."""
        try:
            value = evaluate_criterion(trial_fim(x), criterion, region=region)
        except Exception:
            return _SINGULAR_SENTINEL
        if not np.isfinite(value):
            return _SINGULAR_SENTINEL
        return -value if maximize else value

    def objective(x: np.ndarray, tau: float | None = None) -> float:
        """What the local search follows: a smooth, scale-free form of the criterion.

        A, I and G are followed on a log scale so the optimizer's tolerances do
        not depend on the measurement error or the units of the parameters
        (they once did: an I-optimal design got 11 % worse at σ = 1e-4). E and
        ME, which are not differentiable where eigenvalues meet, follow a
        soft-min / soft-max of the log-eigenvalues at width ``tau``.
        """
        try:
            trial = trial_fim(x)
            if _is_target(region):
                value = region.criterion(trial, target_criterion_name(criterion), smooth=True)
                if not np.isfinite(value):
                    return _SINGULAR_SENTINEL
                return -value if maximize else value
            if criterion in (E_OPTIMAL, ME_OPTIMAL) and tau is not None:
                return _smooth_eigen_objective(trial, criterion, tau)
            if criterion == G_OPTIMAL and region is not None:
                # Follow a smooth envelope of the maximum; callers re-score exactly.
                value = region.soft_max_variance(trial)
            else:
                value = evaluate_criterion(trial, criterion, region=region)
        except Exception:
            return _SINGULAR_SENTINEL
        if not np.isfinite(value):
            return _SINGULAR_SENTINEL
        if criterion == D_OPTIMAL:
            return -value
        if not value > 0:
            return _SINGULAR_SENTINEL
        return -float(np.log(value)) if maximize else float(np.log(value))

    constraints = [
        {"type": "eq", "fun": (lambda x, g=g: float(g(to_design(x))))} for g in equality_constraints
    ] + [
        {"type": "ineq", "fun": (lambda x, h=h: float(h(to_design(x))))}
        for h in inequality_constraints
    ]
    starts = max(1, int(n_starts))
    drawn: np.ndarray | None = None
    if compiled is not None:
        here = compiled.branches[branch]
        box = np.array([here[n] for n in input_names], dtype=np.float64)
        if feasible_projection is not None and not np.array_equal(box, np.c_[lbs, ubs]):
            feasible_projection = None  # it knows nothing of the factors left out here
        lbs, ubs = box[:, 0], box[:, 1]
        constraints += [{"type": "eq", "fun": _on_vector(r)} for r in here.equality]
        constraints += [{"type": "ineq", "fun": _on_vector(r)} for r in here.inequality]
        drawn = compiled.sample_branch(branch, starts, _uniform_draw(rng))
        starts = len(drawn)

    def allowed(x: np.ndarray) -> bool:
        assert compiled is not None
        d = to_design(x)
        return bool(
            compiled.mask(x[None, :])[0]
            and all(abs(float(g(d))) <= 1e-6 for g in equality_constraints)
            and all(float(h(d)) >= -1e-6 for h in inequality_constraints)
        )

    bounds = list(zip(lbs, ubs))
    feasible = _feasibility_checker(
        lbs, ubs, input_names, equality_constraints, inequality_constraints
    )
    # E and ME are refined on a soft-min of the log-eigenvalues, tightened in
    # stages; the other criteria are smooth enough as they are.
    taus: tuple[float | None, ...] = (
        (0.05, 0.005)
        if criterion in (E_OPTIMAL, ME_OPTIMAL) and not _is_target(region)
        else (None,)
    )

    def refine(x0: np.ndarray) -> np.ndarray | None:
        x = x0
        for tau in taus:
            try:
                if constraints:
                    res = minimize(
                        objective,
                        x,
                        args=(tau,),
                        method="SLSQP",
                        bounds=bounds,
                        constraints=constraints,
                        options=_SLSQP_OPTIONS,
                    )
                else:
                    res = minimize(
                        objective,
                        x,
                        args=(tau,),
                        method="L-BFGS-B",
                        bounds=bounds,
                        options=_LBFGSB_OPTIONS,
                    )
            except Exception:
                return None
            x = project(np.clip(np.asarray(res.x, dtype=np.float64), lbs, ubs))
        return x

    best_x: np.ndarray | None = None
    best_obj = np.inf

    def ok(x: np.ndarray) -> bool:
        return feasible(x) and (compiled is None or allowed(x))

    def consider(x: np.ndarray | None) -> None:
        nonlocal best_x, best_obj
        if x is None or not ok(x):
            return
        value = exact(x)
        if value < _SINGULAR_SENTINEL and value < best_obj:
            best_obj = value
            best_x = x

    for i_start in range(starts + (start is not None)):
        if start is not None and i_start == 0:
            x0 = project(np.clip(np.asarray(start, dtype=np.float64), lbs, ubs))
        else:
            x0 = project(
                rng.uniform(lbs, ubs) if drawn is None else drawn[i_start - (start is not None)]
            )
        x = refine(x0)
        if constraints and x is not None and not ok(x):
            # SLSQP often ends just outside a curved or narrow feasible set (or
            # inside an infeasible corner it was clipped to); restarting from
            # where it stopped usually lands on the boundary.
            for _ in range(2):
                x = refine(x)
                if x is None or ok(x):
                    break
        if compiled is not None and x is not None and not ok(x):
            # SLSQP may stop just outside a limit, or far outside when it fails.
            moved = compiled.nearest(branch, x)
            if moved is not None and ok(moved):
                x = moved
        consider(x)
        # A feasible start is itself a candidate: an exchange keeps the run it
        # was asked to replace when no feasible improvement is found.
        consider(x0)

    if best_x is None or best_obj >= _SINGULAR_SENTINEL:
        return None
    return best_x, (-best_obj if maximize else best_obj)


def _settle(
    compiled: CompiledConstraints,
    points: Sequence[np.ndarray],
    basis: Callable[[np.ndarray], np.ndarray],
    before: np.ndarray,
    sigma: float,
    criterion: str,
    region: Any,
    equality: Sequence[Callable[[dict[str, float]], float]],
    inequality: Sequence[Callable[[dict[str, float]], float]],
    ridge: Any = 0.0,
) -> tuple[list[np.ndarray], float]:
    """``points`` moved to the allowed values, and the criterion there."""
    names = compiled.names
    sign = -1.0 if is_maximized(criterion) else 1.0

    def value(designs: Sequence[Mapping[str, float]]) -> float:
        F = np.array([basis(np.array([d[n] for n in names])) for d in designs])
        fim = before + F.T @ F / float(sigma) ** 2 + ridge
        return float(evaluate_criterion(fim, criterion, region=region))

    settled = compiled.settle(
        [dict(zip(names, map(float, x))) for x in points],
        lambda designs: sign * value(designs),
        equality=equality,
        inequality=inequality,
    )
    return [np.array([d[n] for n in names]) for d in settled], value(settled)


def _feasibility_checker(
    lbs: np.ndarray,
    ubs: np.ndarray,
    input_names: Sequence[str],
    equality_constraints: Sequence[Callable[[dict[str, float]], float]],
    inequality_constraints: Sequence[Callable[[dict[str, float]], float]],
) -> Callable[[np.ndarray], bool]:
    """``feasible(x)``: True if ``x`` lies in the box and satisfies every constraint.

    The tolerance is :data:`_FEASIBILITY_TOL` times each constraint's own scale
    (its magnitude at the box centre and the two extreme corners, at least 1),
    so a constraint written in natural units (``T + 10*P <= 500``) is held to
    the same relative accuracy as one in coded units.
    """
    names = list(input_names)
    eq, ineq = tuple(equality_constraints), tuple(inequality_constraints)
    if not eq and not ineq:
        return lambda x: True

    def to_design(x: np.ndarray) -> dict[str, float]:
        return {n: float(v) for n, v in zip(names, x)}

    probes = [0.5 * (lbs + ubs), lbs, ubs]

    def scale(c: Callable[[dict[str, float]], float]) -> float:
        vals = []
        for z in probes:
            try:
                v = abs(float(c(to_design(z))))
            except Exception:  # noqa: BLE001 - a constraint undefined there gives no scale
                continue
            if np.isfinite(v):
                vals.append(v)
        return max([1.0, *vals])

    eq_tol = [_FEASIBILITY_TOL * scale(g) for g in eq]
    ineq_tol = [_FEASIBILITY_TOL * scale(h) for h in ineq]
    width = ubs - lbs

    def feasible(x: np.ndarray) -> bool:
        x = np.asarray(x, dtype=np.float64)
        if np.any(x < lbs - 1e-9 * width) or np.any(x > ubs + 1e-9 * width):
            return False
        d = to_design(x)
        try:
            for g, tol in zip(eq, eq_tol):
                v = float(g(d))
                if not np.isfinite(v) or abs(v) > tol:
                    return False
            for h, tol in zip(ineq, ineq_tol):
                v = float(h(d))
                if not np.isfinite(v) or v < -tol:
                    return False
        except Exception:  # noqa: BLE001 - a constraint that cannot be evaluated is not met
            return False
        return True

    return feasible


def _smooth_eigen_objective(fim: np.ndarray, criterion: str, tau: float) -> float:
    """Smooth minimization objective for E (-soft-min log λ) or ME (log-cond).

    Eigenvalues are compared on a log scale, so ``tau`` is a relative width
    (at 0.01, eigenvalues within ~1 % of each other are blended) and the
    objective does not depend on the scale of the FIM. The same surrogate as
    :func:`discopt.doe.design._smooth_eigen_objective`.
    """
    fim = np.asarray(fim, dtype=np.float64)
    ev = np.linalg.eigvalsh(0.5 * (fim + fim.T))
    if not np.all(np.isfinite(ev)) or ev[0] <= 0:
        return _SINGULAR_SENTINEL
    logs = np.log(ev)

    def soft_max(v: np.ndarray) -> float:
        m = float(np.max(v))
        return m + tau * float(np.log(np.sum(np.exp((v - m) / tau))))

    soft_min = -soft_max(-logs)
    if criterion == E_OPTIMAL:
        return -soft_min
    return soft_max(logs) - soft_min


def _resolve_region(
    region: DesignRegion | Sequence[Mapping[str, float]] | np.ndarray | None,
    criterion: str,
    basis: Callable[[np.ndarray], np.ndarray],
    names: Sequence[str],
    region_bounds: Mapping[str, tuple[float, float]] | None,
    design_bounds: Mapping[str, tuple[float, float]],
    inequality_constraints: Sequence[Callable[[dict[str, float]], float]] | None,
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None,
    seed: int,
    compiled: CompiledConstraints | None = None,
) -> DesignRegion | None:
    """Build the region the I/G criteria need; ``None`` for the FIM criteria."""
    if criterion not in REGION_CRITERIA:
        return None
    if isinstance(region, DesignRegion):
        return region
    if region is not None:
        return design_region(basis, names, points=region)
    if compiled is not None:
        # Predictions matter where runs are allowed, whatever a batch may total.
        box = design_bounds if region_bounds is None else region_bounds
        here = compile_constraints(compiled.per_run().relaxed(), {n: box[n] for n in names})
        assert here is not None
        X = here.sample(4096, _uniform_draw(np.random.default_rng(seed)))
        rows = [dict(zip(names, map(float, x))) for x in X]
        if feasible_projection is not None:
            rows = [feasible_projection(d) for d in rows]
            X = np.array([[d[n] for n in names] for d in rows], dtype=np.float64)
            rows = [d for d, ok in zip(rows, here.mask(X)) if ok]
        rows = [d for d in rows if all(float(h(d)) >= -1e-9 for h in inequality_constraints or ())]
        if not rows:
            raise ValueError("no sampled point of the region satisfies the constraints")
        return design_region(basis, names, points=rows)
    return design_region(
        basis,
        names,
        bounds=region_bounds if region_bounds is not None else design_bounds,
        inequality_constraints=inequality_constraints,
        feasible_projection=feasible_projection,
        seed=seed,
    )


def _gain_tolerance(criterion: str, current: float, region: Any = None) -> float:
    """Smallest improvement an exchange accepts, relative to the criterion's scale.

    D is a log-determinant, already scale-free, so its tolerance is absolute.
    The others scale with σ² and the parameters' units (A, I and G are
    variances), so an absolute threshold made the result depend on σ: with
    σ = 1e-6 every candidate exchange gain was below it and nothing moved.
    """
    if criterion == D_OPTIMAL and not _is_target(region):
        return 1e-10
    mag = abs(float(current))
    return 1e-10 * mag if np.isfinite(mag) and mag > 0 else 0.0


def _joint_polish(
    points: list[np.ndarray],
    accumulated: np.ndarray,
    basis: Callable[[np.ndarray], np.ndarray],
    prior_fim: np.ndarray | None,
    n_p: int,
    inv_var: float,
    criterion: str,
    region: DesignRegion | None,
    lbs: np.ndarray,
    ubs: np.ndarray,
    compiled: CompiledConstraints | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Optimize every run's coordinates at once; keep the result only if it is better.

    With ``compiled`` constraints each run stays in its branch, and the limits
    on the batch bind the runs together.
    """
    k = len(lbs)
    n = len(points)
    base = (
        np.zeros((n_p, n_p), dtype=np.float64)
        if prior_fim is None
        else np.asarray(prior_fim, dtype=np.float64)
    )

    def fim_of(z: np.ndarray) -> np.ndarray:
        F = np.array([basis(z[i * k : (i + 1) * k]) for i in range(n)], dtype=np.float64)
        return base + F.T @ F * inv_var

    # Minimized internally; a maximized criterion (D, E) is negated.
    sign = -1.0 if is_maximized(criterion) else 1.0

    def exact(z: np.ndarray) -> float:
        return sign * evaluate_criterion(fim_of(z), criterion, region=region)

    def scale_free(v: float) -> float:
        # A, I, G, E and ME are followed on a log scale, so the optimizer's
        # tolerances do not depend on σ or the parameters' units.
        if _is_target(region) or criterion == D_OPTIMAL:
            return v
        mag = sign * v
        return sign * float(np.log(mag)) if mag > 0 else _SINGULAR_SENTINEL

    z = np.concatenate(points)
    best_val = exact(z)
    lo_all, hi_all = np.tile(lbs, n), np.tile(ubs, n)
    constraints: list[dict[str, Any]] = []
    per_run = None if compiled is None else compiled.per_run()

    def rows_of(zz: np.ndarray) -> list[dict[str, float]]:
        assert compiled is not None
        return [dict(zip(compiled.names, map(float, x))) for x in zz.reshape(n, k)]

    if compiled is not None and per_run is not None:
        boxes = [per_run.branches[per_run.branch_of(d)] for d in rows_of(z)]
        lo_all = np.array([b[name][0] for b in boxes for name in compiled.names])
        hi_all = np.array([b[name][1] for b in boxes for name in compiled.names])
        for kind, residuals in (("eq", per_run.equality), ("ineq", per_run.inequality)):
            for r in residuals:
                constraints.append(
                    {"type": kind, "fun": lambda zz, r=r: r.values(zz.reshape(n, k))}
                )
        for i, b in enumerate(boxes):
            for is_eq, r in b.own:  # what a rule asks of a run in this branch
                constraints.append(
                    {
                        "type": "eq" if is_eq else "ineq",
                        "fun": lambda zz, r=r, i=i: r.values(zz.reshape(n, k)[i : i + 1]),
                    }
                )
        for kind, g in compiled.batch_residuals():
            constraints.append({"type": kind, "fun": lambda zz, g=g: g(rows_of(zz))})

    def allowed(zz: np.ndarray) -> bool:
        if compiled is None or per_run is None:
            return True
        return bool(per_run.mask(zz.reshape(n, k)).all()) and compiled.batch_ok(rows_of(zz))

    bounds = list(zip(lo_all, hi_all))
    if criterion == G_OPTIMAL and not _is_target(region):
        qs: tuple[float | None, ...] = (64.0, 512.0)
    elif criterion in (E_OPTIMAL, ME_OPTIMAL) and not _is_target(region):
        qs = (0.05, 0.005)  # soft-min widths, as in _search_one_point
    else:
        qs = (None,)
    # Symmetric designs are often saddle points of I and G (the gradient
    # vanishes by symmetry), so also start from a few small random jitters.
    jitter_rng = np.random.default_rng(12345)
    starts = [z] + [
        np.clip(z + 0.05 * (hi_all - lo_all) * jitter_rng.standard_normal(z.size), lo_all, hi_all)
        for _ in range(1 if criterion == G_OPTIMAL else 4)
    ]
    for z_start, q in [(zs, q) for zs in starts for q in qs]:

        def smooth(zz: np.ndarray, q=q) -> float:
            M = fim_of(zz)
            if q is None:
                v = scale_free(sign * evaluate_criterion(M, criterion, region=region))
            elif criterion in (E_OPTIMAL, ME_OPTIMAL):
                v = _smooth_eigen_objective(M, criterion, q)
            else:
                assert region is not None
                v = scale_free(region.soft_max_variance(M, q=q))
            return v if np.isfinite(v) else _SINGULAR_SENTINEL

        try:
            if constraints:
                res = minimize(
                    smooth,
                    z_start,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=constraints,
                    options=_SLSQP_OPTIONS,
                )
            else:
                res = minimize(
                    smooth, z_start, method="L-BFGS-B", bounds=bounds, options=_LBFGSB_OPTIONS
                )
        except Exception:  # noqa: BLE001 - a failed polish keeps the exchange result
            continue
        z_new = np.clip(np.asarray(res.x, dtype=np.float64), lo_all, hi_all)
        if not allowed(z_new):
            continue
        val = exact(z_new)
        if np.isfinite(val) and (
            not np.isfinite(best_val)
            or best_val - val > 0.01 * _gain_tolerance(criterion, sign * best_val, region)
        ):
            z, best_val = z_new, val
    new_points = [z[i * k : (i + 1) * k].copy() for i in range(n)]
    return new_points, fim_of(z)


def linear_optimal_design(
    template: str,
    *,
    parameter_names: Sequence[str],
    input_names: Sequence[str],
    design_bounds: Mapping[str, tuple[float, float]],
    template_args: Mapping[str, Any] | None = None,
    measurement_error: float = 1.0,
    criterion: str = D_OPTIMAL,
    prior_fim: np.ndarray | None = None,
    equality_constraints: Sequence[Callable[[dict[str, float]], float]] | None = None,
    inequality_constraints: Sequence[Callable[[dict[str, float]], float]] | None = None,
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None = None,
    n_starts: int = 10,
    seed: IntSeedLike = 42,
    region: DesignRegion | Sequence[Mapping[str, float]] | np.ndarray | None = None,
    region_bounds: Mapping[str, tuple[float, float]] | None = None,
    constraints: Constraint | Sequence[Constraint] | None = None,
) -> LinearDesignResult:
    """Find the single most informative next experiment.

    Parameters
    ----------
    template : str
        One of :data:`LINEAR_TEMPLATES`.
    parameter_names, input_names : sequence of str
        Ordered parameter and factor names. ``parameter_names`` fixes the
        FIM row/column order.
    design_bounds : mapping name -> (lb, ub)
        Feasible range per factor.
    template_args : mapping, optional
        Template metadata; ``degree`` is required for ``polynomial-1d``.
    measurement_error : float, default 1.0
        Response standard deviation σ.
    criterion : str, default ``"determinant"``
        One of :data:`ALL_CRITERIA`, or a textbook letter (``"D"``, ``"A"``,
        ``"E"``, ``"ME"``, ``"I"``, ``"G"``). I and G are about the variance of
        predictions over a region rather than about the coefficients.
    prior_fim : numpy.ndarray, optional
        Information already in hand, from completed runs. **Usually
        required**: a single run contributes a rank-1 matrix, so with more
        than one parameter the D-criterion of one experiment alone is
        ``-inf`` regardless of where you put it. Pass the FIM of the runs so
        far, or use :func:`linear_batch_design` to design several at once.
    equality_constraints, inequality_constraints : sequence of callable, optional
        Constraints on the design dict, ``g(d) == 0`` and ``h(d) >= 0``.
        Their presence switches the refiner to SLSQP.
    feasible_projection : callable, optional
        Maps an arbitrary design dict onto the feasible set — for mixtures,
        :func:`~discopt.doe.design.project_to_simplex`.
    n_starts : int, default 10
        Random restarts. The criterion surface is multi-modal, so more starts
        buy robustness at linear cost.
    seed : int or numpy.random.Generator, default 42
        Seed for the restart points.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different results). Must be non-negative.
    region : DesignRegion, points, or None
        For the I and G criteria: the region over which prediction variance is
        averaged / maximized. A :class:`DesignRegion`, explicit points
        (mappings or an array), or ``None`` to use ``region_bounds`` (default:
        ``design_bounds``, restricted by any constraints). See
        :func:`design_region`.
    region_bounds : mapping, optional
        The box for the default region, when it differs from ``design_bounds``.
    constraints : Limit, NotTogether or a list of them, optional
        Limits on expressions of the factors and rules that some factors are
        never used together; see :mod:`discopt.doe.constraints`. They also
        restrict the default region. A template says nothing about the values of
        its coefficients, so a :class:`~discopt.doe.ResponseLimit` is refused.

    Returns
    -------
    LinearDesignResult
        ``fim`` is the total information, ``prior_fim`` included.
    """
    seed = normalize_seed(seed)
    if template not in LINEAR_TEMPLATES:
        raise ValueError(
            f"{template!r} is not linear in its parameters; use "
            "discopt.doe.design.optimal_experiment (which needs jax) instead. "
            f"Linear templates: {sorted(LINEAR_TEMPLATES)}"
        )
    criterion = normalize_criterion(criterion)
    measurement_error = _check_measurement_error(measurement_error)

    names = list(input_names)
    missing = [n for n in names if n not in design_bounds]
    if missing:
        raise ValueError(f"design_bounds missing entries for {missing}")
    lbs = np.array([float(design_bounds[n][0]) for n in names], dtype=np.float64)
    ubs = np.array([float(design_bounds[n][1]) for n in names], dtype=np.float64)
    if np.any(ubs <= lbs):
        bad = [n for n, lo, hi in zip(names, lbs, ubs) if hi <= lo]
        raise ValueError(f"design_bounds must satisfy ub > lb; offending factors: {bad}")

    n_p = len(parameter_names)
    accumulated = (
        np.zeros((n_p, n_p), dtype=np.float64)
        if prior_fim is None
        else np.asarray(prior_fim, dtype=np.float64).copy()
    )
    if accumulated.shape != (n_p, n_p):
        raise ValueError(
            f"prior_fim shape {accumulated.shape} does not match "
            f"{n_p} parameters {list(parameter_names)}"
        )
    _check_basis_shape(
        _basis_evaluator(template, template_args or {}, parameter_names, names),
        lbs,
        ubs,
        parameter_names,
        f"template {template!r} with inputs {names}",
    )

    # A rank-deficient result must be rejected up front rather than at the end:
    # one run adds a rank-1 matrix, so with p parameters and no prior the total
    # can never exceed rank 1. Left alone, slogdet happily reports a finite
    # log-determinant for such a matrix (its determinant underflows to ~1e-81
    # rather than to exactly zero), so the search would return a confident
    # number for a design that cannot estimate anything.
    prior_rank = int(np.linalg.matrix_rank(accumulated)) if accumulated.any() else 0
    if prior_rank + 1 < n_p:
        raise RuntimeError(
            f"a single experiment adds rank 1 to a prior of rank {prior_rank}, which "
            f"cannot reach the {n_p} parameters {list(parameter_names)}: the FIM is "
            "singular everywhere in the design box, and every criterion is degenerate. "
            "Supply a prior_fim from completed runs, or design a batch of at least "
            f"{n_p - prior_rank} experiments with linear_batch_design."
        )

    compiled = compile_constraints(constraints, {n: design_bounds[n] for n in names})
    basis = _basis_evaluator(template, template_args or {}, parameter_names, names)
    region_obj = _resolve_region(
        region,
        criterion,
        basis,
        names,
        region_bounds,
        design_bounds,
        inequality_constraints,
        feasible_projection,
        seed,
        compiled,
    )
    found = _search_branches(
        basis,
        accumulated,
        measurement_error,
        lbs,
        ubs,
        compiled=None if compiled is None else compiled.relaxed(),
        criterion=criterion,
        n_starts=n_starts,
        rng=np.random.default_rng(seed),
        input_names=names,
        equality_constraints=tuple(equality_constraints or ()),
        inequality_constraints=tuple(inequality_constraints or ()),
        feasible_projection=feasible_projection,
        region=region_obj,
    )
    if found is None:
        if equality_constraints or inequality_constraints:
            raise InfeasibleDesignError(
                "no design point satisfying every constraint was found within the design "
                "bounds; the constraints may be infeasible in this box (check their signs: "
                "g(d) == 0 and h(d) >= 0), or the feasible set too small for random starts "
                "(pass a feasible_projection)."
            )
        raise RuntimeError(
            "optimal design search failed to find a finite criterion value within "
            "the design bounds; check the bounds and any constraints."
        )

    x, value = found
    if compiled is not None and compiled.stepped:
        [x], value = _settle(
            compiled,
            [x],
            basis,
            accumulated,
            measurement_error,
            criterion,
            region_obj,
            tuple(equality_constraints or ()),
            tuple(inequality_constraints or ()),
        )
    f = basis(x)
    total = accumulated + np.outer(f, f) / (float(measurement_error) ** 2)
    design = {n: float(v) for n, v in zip(names, x)}
    return LinearDesignResult(
        design=design,
        fim=total,
        criterion_value=float(value),
        criterion=criterion,
        parameter_names=list(parameter_names),
        active_constraints=None if compiled is None else compiled.active(design),
    )


def linear_batch_design(
    template: str,
    n_experiments: int,
    *,
    parameter_names: Sequence[str],
    input_names: Sequence[str],
    design_bounds: Mapping[str, tuple[float, float]],
    template_args: Mapping[str, Any] | None = None,
    measurement_error: float = 1.0,
    criterion: str = D_OPTIMAL,
    prior_fim: np.ndarray | None = None,
    equality_constraints: Sequence[Callable[[dict[str, float]], float]] | None = None,
    inequality_constraints: Sequence[Callable[[dict[str, float]], float]] | None = None,
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None = None,
    n_starts: int = 10,
    seed: IntSeedLike = 42,
    exchange_passes: int = 2,
    region: DesignRegion | Sequence[Mapping[str, float]] | np.ndarray | None = None,
    region_bounds: Mapping[str, tuple[float, float]] | None = None,
    target: Any = None,
    constraints: Constraint | Sequence[Constraint] | None = None,
) -> LinearBatchDesignResult:
    """Design ``n_experiments`` runs greedily, accumulating information.

    Experiments are independent, so their information adds:
    ``FIM_total = Σᵢ f(xᵢ) f(xᵢ)ᵀ / σ² + prior``. Each round picks the point
    that most improves the criterion given everything chosen so far, which is
    what makes a batch escape the rank-1 degeneracy of a single run.

    Parameters are as :func:`linear_optimal_design` (including ``region`` and
    ``region_bounds`` for the I and G criteria), plus:

    Parameters
    ----------
    n_experiments : int
        Number of runs to design. To make the joint FIM non-singular from
        scratch this must be at least ``len(parameter_names)``.

    With ``constraints=``, a ``Limit(..., over="batch")`` limits the total over
    these ``n_experiments`` runs.

    Returns
    -------
    LinearBatchDesignResult
        ``per_round_criterion`` records the criterion after each pick, which
        shows how fast the batch is buying information.

    Notes
    -----
    The first picks of a from-scratch batch are degenerate: until the
    accumulated FIM is full rank, every candidate scores ``log det = -inf``
    (and ``λ_min = 0``), so the requested criterion cannot rank them. Those
    rounds maximize ``log det(FIM + εI)`` instead, with ``ε`` a tiny multiple of
    the typical single-run information. That picks the most informative point
    first and then fills the missing directions, rather than an arbitrary
    point. Once the FIM is full rank the requested criterion takes over.

    Greedy selection never revisits an early pick, so the batch is then
    polished by up to ``exchange_passes`` exchange sweeps: each run in turn is
    removed and replaced by the best point given all the others, if that
    improves the criterion. Set ``exchange_passes=0`` for pure greedy. E-, ME-
    and G-optimal batches start from the D-optimal batch, which their exchange
    then improves on the exact criterion.

    With constraints every returned run satisfies them (to a relative 1e-6);
    :class:`InfeasibleDesignError` (a ``ValueError``) is raised when no feasible
    point can be found. Fewer runs than parameters give a singular design and a
    ``UserWarning``.

    ``seed`` is a non-negative integer, or a ``numpy.random.Generator`` from which one integer is
    drawn (so two calls with one generator give two different results).
    """
    seed = normalize_seed(seed)
    n_experiments = _check_n_experiments(n_experiments)
    if template not in LINEAR_TEMPLATES:
        raise ValueError(
            f"{template!r} is not linear in its parameters; use "
            "discopt.doe.design.batch_optimal_experiment (which needs jax) instead. "
            f"Linear templates: {sorted(LINEAR_TEMPLATES)}"
        )
    criterion = normalize_criterion(criterion)

    names = list(input_names)
    missing = [n for n in names if n not in design_bounds]
    if missing:
        raise ValueError(f"design_bounds missing entries for {missing}")
    lbs = np.array([float(design_bounds[n][0]) for n in names], dtype=np.float64)
    ubs = np.array([float(design_bounds[n][1]) for n in names], dtype=np.float64)
    if np.any(ubs <= lbs):
        bad = [n for n, lo, hi in zip(names, lbs, ubs) if hi <= lo]
        raise ValueError(f"design_bounds must satisfy ub > lb; offending factors: {bad}")

    n_p = len(parameter_names)
    accumulated = (
        np.zeros((n_p, n_p), dtype=np.float64)
        if prior_fim is None
        else np.asarray(prior_fim, dtype=np.float64).copy()
    )
    if accumulated.shape != (n_p, n_p):
        raise ValueError(
            f"prior_fim shape {accumulated.shape} does not match "
            f"{n_p} parameters {list(parameter_names)}"
        )

    basis = _basis_evaluator(template, template_args or {}, parameter_names, names)
    _check_basis_shape(
        basis, lbs, ubs, parameter_names, f"template {template!r} with inputs {names}"
    )
    return batch_design_from_basis(
        basis,
        n_experiments,
        parameter_names=parameter_names,
        input_names=names,
        design_bounds=design_bounds,
        measurement_error=measurement_error,
        criterion=criterion,
        prior_fim=accumulated,
        equality_constraints=equality_constraints,
        inequality_constraints=inequality_constraints,
        feasible_projection=feasible_projection,
        n_starts=n_starts,
        seed=seed,
        exchange_passes=exchange_passes,
        region=region,
        region_bounds=region_bounds,
        target=target,
        constraints=constraints,
    )


def batch_design_from_basis(
    basis: Callable[[np.ndarray], np.ndarray],
    n_experiments: int,
    *,
    parameter_names: Sequence[str],
    input_names: Sequence[str],
    design_bounds: Mapping[str, tuple[float, float]],
    measurement_error: float = 1.0,
    criterion: str = D_OPTIMAL,
    prior_fim: np.ndarray | None = None,
    equality_constraints: Sequence[Callable[[dict[str, float]], float]] | None = None,
    inequality_constraints: Sequence[Callable[[dict[str, float]], float]] | None = None,
    feasible_projection: Callable[[dict[str, float]], dict[str, float]] | None = None,
    n_starts: int = 10,
    seed: IntSeedLike = 42,
    exchange_passes: int = 2,
    region: DesignRegion | Sequence[Mapping[str, float]] | np.ndarray | None = None,
    region_bounds: Mapping[str, tuple[float, float]] | None = None,
    target: Any = None,
    constraints: Constraint | Sequence[Constraint] | None = None,
) -> LinearBatchDesignResult:
    """Greedy batch design driven by an arbitrary Jacobian-row provider.

    The search never needs to know *where* the row ``∂y/∂θ`` came from — only
    its value at a candidate point. Splitting that out is what lets a
    user-defined nonlinear model reuse this machinery unchanged: the linear
    templates supply a basis-function row, and
    :func:`discopt.doe.symbolic.basis_evaluator` supplies one differentiated by
    sympy at fixed nominal parameters.

    Parameters
    ----------
    basis : callable
        ``f(x_vector) -> ndarray`` of length ``len(parameter_names)``, where
        ``x_vector`` is ordered by ``input_names``.

    Other parameters are as :func:`linear_batch_design`; ``region`` and
    ``region_bounds`` (for the I and G criteria) as :func:`linear_optimal_design`.

    ``target`` (a :class:`~discopt.doe.targets.ResolvedTarget` over
    ``parameter_names``, e.g. from :func:`~discopt.doe.targets.basis_target`)
    evaluates ``criterion`` on the targets instead of all parameters. The
    exchange and joint-polish passes then run as soon as the *targets* are
    estimable, which can be with fewer runs than parameters.

    ``constraints`` are as for :func:`linear_batch_design`.

    ``seed`` is a non-negative integer, or a ``numpy.random.Generator`` from which one integer is
    drawn (so two calls with one generator give two different results).
    """
    seed = normalize_seed(seed)
    n_experiments = _check_n_experiments(n_experiments)
    measurement_error = _check_measurement_error(measurement_error)
    if target is not None:
        from discopt.doe.targets import _check_target_criterion

        if region is not None:
            raise ValueError("a target replaces the prediction region")
        if list(target.parameter_names) != list(parameter_names):
            raise ValueError(
                f"the target is over {list(target.parameter_names)}, the design over "
                f"{list(parameter_names)}"
            )
        criterion = target_criterion_name(criterion)
        _check_target_criterion(target, criterion)
    else:
        criterion = normalize_criterion(criterion)

    names = list(input_names)
    missing = [n for n in names if n not in design_bounds]
    if missing:
        raise ValueError(f"design_bounds missing entries for {missing}")
    lbs = np.array([float(design_bounds[n][0]) for n in names], dtype=np.float64)
    ubs = np.array([float(design_bounds[n][1]) for n in names], dtype=np.float64)
    if np.any(ubs <= lbs):
        bad = [n for n, lo, hi in zip(names, lbs, ubs) if hi <= lo]
        raise ValueError(f"design_bounds must satisfy ub > lb; offending factors: {bad}")

    n_p = len(parameter_names)
    accumulated = (
        np.zeros((n_p, n_p), dtype=np.float64)
        if prior_fim is None
        else np.asarray(prior_fim, dtype=np.float64).copy()
    )
    if accumulated.shape != (n_p, n_p):
        raise ValueError(
            f"prior_fim shape {accumulated.shape} does not match "
            f"{n_p} parameters {list(parameter_names)}"
        )
    _check_basis_shape(basis, lbs, ubs, parameter_names, "the model row (basis)")

    compiled = compile_constraints(
        constraints,
        {n: design_bounds[n] for n in names},
        n_runs=int(n_experiments),
        batch_rules=True,
    )
    ruled = compiled is not None and bool(compiled.batch_rules)
    if ruled and feasible_projection is not None:
        raise ValueError("rules about the runs together cannot be combined with a projection")
    region_obj = (
        target
        if target is not None
        else _resolve_region(
            region,
            criterion,
            basis,
            names,
            region_bounds,
            design_bounds,
            inequality_constraints,
            feasible_projection,
            seed,
            compiled,
        )
    )
    rng = np.random.default_rng(seed)
    inv_var = 1.0 / (float(measurement_error) ** 2)
    eq_cons = tuple(equality_constraints or ())
    ineq_cons = tuple(inequality_constraints or ())

    # Gradients cannot follow allowed values: search between them, then settle on them.
    search = None if compiled is None else compiled.relaxed()

    # Scale for the rank-deficiency ridge: the typical information in one run.
    if compiled is None:
        samples = rng.uniform(lbs, ubs, size=(32, len(names)))
    else:
        samples = compiled.per_run().sample(32, _uniform_draw(rng))
    if feasible_projection is not None:
        samples = np.array(
            [
                [feasible_projection(dict(zip(names, map(float, u))))[n] for n in names]
                for u in samples
            ],
            dtype=np.float64,
        )
    # Per-parameter ridge: a tiny fraction of each parameter's own typical
    # single-run information. An isotropic ridge is swamped when parameters
    # differ in scale by many orders of magnitude (an Arrhenius k0 ~ 1e9 next
    # to Ea ~ 1e4 gives information 1e-18 vs 1e-7), and every run then
    # collapsed onto one point.
    rows_f = np.array([basis(u) for u in samples], dtype=np.float64)
    typical = np.mean(rows_f**2, axis=0) * inv_var
    fallback = float(np.max(typical)) if np.any(typical > 0) else 1.0
    typical = np.where(np.isfinite(typical) & (typical > 0), typical, fallback)
    eps = _RANK_RIDGE * typical

    def full_rank(m: np.ndarray) -> bool:
        # With a target, "identified enough to score" means the targets are
        # estimable -- which can happen while the FIM is still singular.
        if target is not None:
            return bool(m.any()) and bool(target.precision(m).estimable)
        return fim_full_rank(m)

    def fim_full_rank(m: np.ndarray) -> bool:
        # Test rank on the correlation-scaled matrix, so a full-rank FIM with a
        # huge scale spread is not mistaken for a singular one.
        if not m.any():
            return False
        d = np.sqrt(np.clip(np.diag(m), 0.0, None))
        if np.any(d == 0):
            return False
        return int(np.linalg.matrix_rank(m / np.outer(d, d))) >= n_p

    # G-optimal designs are built from the D-optimal one: in the approximate
    # (large-N) limit the two coincide (the Kiefer-Wolfowitz equivalence
    # theorem), and the maximum-variance surface is too kinked for a greedy build
    # from scratch. The G exchange passes that follow can then only improve on it.
    #
    # E and ME are seeded the same way. Both are nonsmooth (λ_min is a kink
    # wherever eigenvalues meet, which is where E-optimal designs sit), so a
    # greedy build lands far from the optimum (first-order, 4 factors, 8 runs:
    # λ_min 5.2 where the 2^(4-1) fraction gives 8). The D-optimal design is
    # usually optimal or close for them too, and the E/ME exchange that follows
    # only accepts moves that improve the exact criterion.
    seeded_from_d = (G_OPTIMAL, E_OPTIMAL, ME_OPTIMAL)
    stages = (
        [D_OPTIMAL, criterion] if criterion in seeded_from_d and target is None else [criterion]
    )
    build = stages[0]

    def pick(
        base: np.ndarray,
        round_seed_rng: np.random.Generator,
        start: np.ndarray | None = None,
        stage_name: str | None = None,
        previous: Sequence[np.ndarray] = (),
        n_left: int = 1,
    ):
        # While ``base`` is rank-deficient every criterion is degenerate; rank
        # candidates by a lightly regularized log det, which is what fills in
        # the missing directions fastest.
        if target is not None and full_rank(base) and not fim_full_rank(base):
            # Targets estimable on a singular FIM: the exact criterion is
            # discontinuous there (only a run at exactly the right point helps),
            # so the search follows the ridge-regularized one; callers re-score
            # exactly.
            active, reg = (stage_name or build), eps
        elif full_rank(base):
            active, reg = (stage_name or build), 0.0
        elif target is not None:
            # The targeted criterion on a lightly regularized FIM: steers the
            # first runs toward what the targets need, not toward every
            # parameter.
            active, reg = build, eps
        else:
            active, reg = D_OPTIMAL, eps
        here = search
        if search is not None and search.batch_limits:
            here = search.next_run([dict(zip(names, x)) for x in previous], n_left)
        return _search_branches(
            basis,
            base,
            measurement_error,
            lbs,
            ubs,
            compiled=here,
            criterion=active,
            n_starts=n_starts,
            rng=round_seed_rng,
            input_names=names,
            equality_constraints=eq_cons,
            inequality_constraints=ineq_cons,
            feasible_projection=feasible_projection,
            regularization=reg,
            region=region_obj,
            start=start,
        )

    points: list[np.ndarray] = []
    plan = None
    if ruled:

        def without_rules(m: int, known: np.ndarray) -> np.ndarray:
            free = batch_design_from_basis(
                basis,
                m,
                parameter_names=parameter_names,
                input_names=names,
                design_bounds=design_bounds,
                measurement_error=measurement_error,
                criterion=criterion,
                prior_fim=known,
                equality_constraints=eq_cons,
                inequality_constraints=ineq_cons,
                n_starts=n_starts,
                seed=seed,
                exchange_passes=exchange_passes,
                region=None if target is not None else region_obj,
                target=target,
                constraints=compiled.without_rules(),
            )
            return np.array([[d[n] for n in names] for d in free.designs])

        plan = BatchSearch(
            compiled,
            int(n_experiments),
            lambda x: np.asarray(basis(x), dtype=float)[None, :] / float(measurement_error),
            accumulated,
            criterion_score(
                lambda m: evaluate_criterion(m, criterion, region=region_obj),
                criterion,
                n_p if target is None else len(target.names),
            ),
            eps,
            equality=eq_cons,
            inequality=ineq_cons,
            seed=seed,
        ).run(without_rules)
        points, accumulated = list(plan.X), plan.fim
    for _ in range(int(n_experiments) - len(points)):
        found = pick(accumulated, rng, previous=points, n_left=int(n_experiments) - len(points))
        if found is None:
            if eq_cons or ineq_cons:
                raise InfeasibleDesignError(
                    f"no design point satisfying every constraint was found on round "
                    f"{len(points) + 1}; the constraints may be infeasible within the design "
                    "bounds (check their signs: g(d) == 0 and h(d) >= 0), or the feasible "
                    "set too small for random starts (pass a feasible_projection)."
                )
            raise RuntimeError(
                "batch design search failed to find a finite criterion value "
                f"on round {len(points) + 1}; check the design bounds and constraints."
            )
        x, _ = found
        f = basis(x)
        accumulated = accumulated + np.outer(f, f) * inv_var
        points.append(x)

    if not full_rank(accumulated):
        warnings.warn(
            f"{n_experiments} run(s) cannot estimate the {n_p} parameters "
            f"{list(parameter_names)}: the joint information is singular, so the "
            "criterion is degenerate and the runs are not optimized for it. Design at "
            f"least {n_p} runs (fewer with a prior_fim of completed runs).",
            UserWarning,
            stacklevel=2,
        )

    # Exchange refinement: greedy never revisits an early pick, which leaves
    # runs stranded where they were only useful before the FIM was full rank.
    if plan is None and full_rank(accumulated):
        for stage in stages:
            maximize = is_maximized(stage)
            current = evaluate_criterion(accumulated, stage, region=region_obj)
            passes = max(0, int(exchange_passes))
            if stage != stages[0]:
                passes = max(passes, 2)
            for _ in range(passes):
                improved = False
                for i in range(len(points)):
                    fi = basis(points[i])
                    others = accumulated - np.outer(fi, fi) * inv_var
                    found = pick(
                        others,
                        rng,
                        start=points[i],
                        stage_name=stage,
                        previous=points[:i] + points[i + 1 :],
                    )
                    if found is None:
                        continue
                    x_new, _ = found
                    fn = basis(x_new)
                    trial = others + np.outer(fn, fn) * inv_var
                    if not full_rank(trial):
                        continue
                    value = evaluate_criterion(trial, stage, region=region_obj)
                    gain = (value - current) if maximize else (current - value)
                    if np.isfinite(value) and gain > _gain_tolerance(stage, current, region_obj):
                        points[i] = x_new
                        accumulated = trial
                        current = value
                        improved = True
                if not improved:
                    break

    # Joint polish for the prediction criteria on a plain box. Exchange moves one
    # run at a time, which stalls on the I/G surfaces where runs must move
    # together (a symmetric pair drifting outward); a local search over every
    # coordinate at once, accepted only if the exact criterion improves, fixes it.
    # So does a limit on the batch: once it is used up, no run can take more
    # unless another takes less.
    if (
        (
            criterion in REGION_CRITERIA
            or criterion in (E_OPTIMAL, ME_OPTIMAL)
            or target is not None
            or (compiled is not None and compiled.batch_limits)
        )
        and plan is None
        and full_rank(accumulated)
        and not eq_cons
        and not ineq_cons
        and feasible_projection is None
    ):
        points, accumulated = _joint_polish(
            points,
            accumulated,
            basis,
            prior_fim,
            n_p,
            inv_var,
            criterion,
            region_obj,
            lbs,
            ubs,
            search,
        )

    if compiled is not None and compiled.stepped and plan is None:
        before = np.zeros((n_p, n_p)) if prior_fim is None else np.asarray(prior_fim, dtype=float)
        points, _ = _settle(
            compiled,
            points,
            basis,
            before,
            measurement_error,
            criterion if full_rank(accumulated) else build if target is not None else D_OPTIMAL,
            region_obj,
            eq_cons,
            ineq_cons,
            ridge=0.0 if full_rank(accumulated) else np.diag(eps),
        )
        accumulated = before + sum(np.outer(f, f) for f in map(basis, points)) * inv_var

    if eq_cons or ineq_cons:
        # Every accepted run passed the feasibility check; this guards the
        # invariant, since an infeasible design must never be reported.
        feasible = _feasibility_checker(lbs, ubs, names, eq_cons, ineq_cons)
        bad = [i + 1 for i, x in enumerate(points) if not feasible(x)]
        if bad:
            raise InfeasibleDesignError(f"runs {bad} of the design violate the constraints")

    designs: list[dict[str, float]] = [{n: float(v) for n, v in zip(names, x)} for x in points]
    if compiled is not None and target is None and not full_rank(accumulated):
        message = lost_parameters_message(
            np.array([basis(x) for x in points]), parameter_names, compiled.constraints
        )
        if message:
            warnings.warn(message, UserWarning, stacklevel=2)

    # Report the criterion as the batch accumulates, in run order. While the FIM
    # is still rank-deficient report the degenerate value: evaluate_criterion
    # would otherwise hand back a finite-looking log-det (the determinant
    # underflows rather than reaching exactly zero), which reads as a real
    # score for a design that identifies nothing yet.
    per_round: list[float] = []
    running = (
        np.zeros((n_p, n_p), dtype=np.float64)
        if prior_fim is None
        else np.asarray(prior_fim, dtype=np.float64).copy()
    )
    known = running
    for k, x in enumerate(points, start=1):
        if plan is not None and plan.setups is not None:
            J = np.array([basis(u) for u in points[:k]]) / float(measurement_error)
            running = known + grouped_information(J, plan.setups[:k], _setup_ratio(compiled))
        else:
            f = basis(x)
            running = running + np.outer(f, f) * inv_var
        if full_rank(running):
            per_round.append(evaluate_criterion(running, criterion, region=region_obj))
        else:
            per_round.append(-np.inf if is_maximized(criterion) else np.inf)
    return LinearBatchDesignResult(
        designs=designs,
        joint_fim=accumulated,
        criterion_value=per_round[-1],
        criterion=criterion,
        per_round_criterion=per_round,
        parameter_names=list(parameter_names),
        active_constraints=None if compiled is None else [compiled.active(d) for d in designs],
        batch_constraints=(
            None
            if compiled is None
            else [*compiled.batch_report(designs), *(plan.notes if plan else [])] or None
        ),
        setups=None if plan is None else plan.setups,
    )


__all__ = [
    "ALL_CRITERIA",
    "A_OPTIMAL",
    "CRITERIA",
    "CRITERION_ALIASES",
    "DesignRegion",
    "D_OPTIMAL",
    "E_OPTIMAL",
    "G_OPTIMAL",
    "I_OPTIMAL",
    "InfeasibleDesignError",
    "REGION_CRITERIA",
    "LINEAR_TEMPLATES",
    "LinearBatchDesignResult",
    "LinearDesignResult",
    "ME_OPTIMAL",
    "basis_parameter_names",
    "basis_terms",
    "batch_design_from_basis",
    "design_matrix",
    "design_region",
    "design_row",
    "evaluate_criterion",
    "is_maximized",
    "linear_batch_design",
    "linear_fim",
    "linear_optimal_design",
    "normalize_criterion",
]
