"""Active-learning loop for response optimization.

When to use this module
-----------------------

Use :func:`optimize_round` when the question is **"what input gives the
best response?"** -- minimize cost, maximize yield, find the operating
point that lands on a target -- and experiments are expensive enough
that you cannot afford a full factorial or response-surface design.

This is *active learning*: every new run is chosen to be the most
informative for the optimization objective, not to fill out a fixed
matrix.

Contrast with the rest of :mod:`discopt.doe`:

* :func:`~discopt.doe.optimal_experiment` -- design for **parameter
  estimation** (maximize Fisher information). Different objective:
  precise model parameters, not best response.
* :func:`~discopt.doe.factorial_2level_design` -- design for
  **factor screening** ("does this factor matter at all?"). Use that
  first if you don't yet know which factors to optimize over.
* :func:`~discopt.doe.batch_optimal_experiment` -- batch FIM design.
  Same parameter-estimation objective, batch interface.

A good full sequence is **screen → optimize**: run a 2-level factorial
to drop irrelevant factors, then call :func:`optimize_round` on the
surviving ones.

How one round works
-------------------

A single call to :func:`optimize_round`:

1. opens the workbook and reads every row that has a non-empty
   response value (the *completed* runs);
2. (optionally) standardizes inputs to zero mean + unit variance;
3. fits the chosen :class:`~discopt.doe.surrogate.Surrogate` to the
   completed runs;
4. draws a pool of ``n_candidates`` Sobol points inside the input
   bounds;
5. scores each candidate with the acquisition function;
6. picks ``batch_size`` runs, in one of two ways (``batch_strategy``):
   mean imputation, which adds each pick back into the surrogate with
   its predicted mean so the next pick sees lower uncertainty there,
   or Thompson sampling, which draws a whole plausible response
   surface per pick and takes its best point. Mean imputation is the
   better choice for a handful of runs; past about eight its
   acquisition values go flat and the picks stop being informative, so
   a plate-sized batch should use Thompson sampling;
7. appends the batch to the workbook as new pending runs and returns
   an :class:`OptimizationRoundResult`.

You then run the experiments, fill in the response column of the
workbook, and call :func:`optimize_round` again. There is no fixed
budget -- stop when the incumbent stops improving, or when you've
spent the runs you can afford.

Surrogate choice (convenience vs. control)
------------------------------------------

The ``surrogate`` argument accepts three escalating levels of
specificity. They all funnel through
:func:`~discopt.doe.surrogate.coerce_surrogate`:

* **String preset** -- ``"gp"`` (default-ish; Matern(5/2) + white
  noise) or ``"response-surface"`` (degree-2 polynomial + Bayesian
  ridge). Zero knobs. Good for first contact.
* **Any scikit-learn-compatible estimator** -- wrapped automatically
  in :class:`~discopt.doe.surrogate._SklearnUQAdapter`, which probes
  for ``predict(X, return_std=True)`` (sklearn GP / BayesianRidge /
  ARDRegression), then ``predict(X, return_interval=True)``
  (`pycse.sklearn.lpr.LinearLPR`), then falls back to a residual
  bootstrap. This is the right path when you want a specific GP
  kernel or LPR-style local prediction without writing any adapter
  code.
* **Custom object** implementing the
  :class:`~discopt.doe.surrogate.Surrogate` protocol (``fit`` +
  ``predict`` returning ``(mean, std)``). Opt in by setting the class
  attribute ``_is_discopt_surrogate = True`` so the router does not
  re-wrap it. Full escape hatch for bespoke Bayesian models.

The acquisition function only sees ``(mean, std)`` arrays. It never
looks inside the surrogate. That is the abstraction boundary --
swap kernels, swap libraries, none of the optimization code cares.

Acquisition choice
------------------

* ``"expected_improvement"`` (alias ``"ei"``) -- the textbook
  Bayesian-optimization choice. Balances exploitation and exploration
  through the surrogate's uncertainty. Default.
* ``"ucb"`` / ``"lcb"`` / ``"confidence_bound"`` -- ``μ ± κ σ`` with
  the sign tied to direction. Tune the explore/exploit balance via
  ``acquisition_kwargs={"kappa": ...}``. Larger κ explores more.
* ``"steepest_ascent"`` -- ignores σ entirely; picks the point with
  the best predicted mean in the optimization direction. Use with a
  response-surface surrogate to reproduce classical Box-Wilson
  behavior. Not recommended with a GP -- without uncertainty you give
  up the main reason to fit a GP in the first place.
* ``"max_variance"`` (alias ``"uncertainty"``) -- pure exploration for
  active learning: the run where the surrogate is least certain. Use it to
  make a surrogate accurate everywhere, not to find an optimum.

Constraints and failed runs
---------------------------

**Known** constraints (a feasible region you can write down, a mixture
that must sum to 1) are handled by the candidate pool: pass
``candidates=`` (an array or run dicts) or a ``candidate_sampler``
callable, and only those points are scored. **Unknown** constraints --
runs that simply fail, with no response -- are learned: mark them with
``infeasible_runs=[run_id, ...]`` or a workbook ``feasibility_column``,
and a Gaussian-process classifier estimates each candidate's probability
of feasibility, which weights the acquisition (expected improvement
times P(feasible); Schonlau, Welch & Jones 1998; Gramacy et al. 2016).

Categorical and mixed-input factors
-----------------------------------

Declare a factor that takes one of a fixed set of values (a catalyst, a
solvent) with ``categorical={"solvent": ["THF", "DMF", ...]}``. By default its
levels are one-hot encoded, which makes every pair equally different: a run in
one solvent says nothing about which untried solvent to prefer.

If you know numbers that make levels *similar* -- polarity, pKa, a cone angle --
pass them as ``descriptors={"solvent": {"THF": [7.6, 1.75], ...}}``. The
surrogate then counts levels with similar properties as close, so one run
informs its neighbours and untried levels are ranked. The one-hot columns are
kept alongside, because properties rarely explain everything a level does: with
them the search falls back to roughly one-hot performance when the descriptors
turn out to be irrelevant, instead of being misled. ``level_effects=False``
drops them, which is faster only if the descriptors are known to be nearly
sufficient. The idea is that of the static formulation of Gryffin (Hase et al.
2021), used here with a Gaussian process instead of Gryffin's kernel-density
surrogate; ``benchmarks/gryffin_comparison`` has the numbers. Gryffin's *dynamic*
formulation, which learns new combinations of the descriptors, is not
implemented; the ``"gp"`` preset can only weight the descriptors you supply,
through its per-input length-scales.

Runs already in the workbook are not proposed again unless
``allow_repeats=True``. This matters when the candidate pool is finite (all
factors categorical, or explicit ``candidates``), where a surrogate that allows
for measurement noise can otherwise ask for the incumbent over and over.

Quick start
-----------

>>> from discopt.doe import optimize_round, OptimizationCriterion
>>> result = optimize_round(
...     workbook="opt.xlsx",
...     criterion=OptimizationCriterion.MAXIMIZE,
...     surrogate="gp",                 # or a sklearn estimator, or a Surrogate
...     acquisition="expected_improvement",
...     batch_size=4,
... )
>>> print(result.next_designs)
>>> print(f"incumbent so far: y={result.incumbent_y:.3f} at {result.incumbent_x}")

References
----------

* Jones, Schonlau, Welch (1998). *Efficient Global Optimization of
  Expensive Black-Box Functions.* JoGO 13:455-492. -- EI + Kriging.
* Box, Wilson (1951). *On the Experimental Attainment of Optimum
  Conditions.* JRSS-B 13:1-45. -- steepest-ascent / response-surface
  methodology.
* Hernandez-Lobato, Requeima, Pyzer-Knapp, Aspuru-Guzik (2017).
  *Parallel and Distributed Thompson Sampling for Large-scale
  Accelerated Exploration of Chemical Space.* ICML. -- Thompson
  sampling for batches of hundreds.
* Snoek, Larochelle, Adams (2012). *Practical Bayesian Optimization
  of Machine Learning Algorithms.* NeurIPS. -- modern BO recipes.
* Hase, Aldeghi, Hickman, Roch, Aspuru-Guzik (2021). *Gryffin: An
  algorithm for Bayesian optimization of categorical variables informed
  by expert knowledge.* Appl. Phys. Rev. 8:031406. -- descriptors for
  categorical factors.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from discopt.doe.acquisition import _mean_std, call_acquisition, resolve_acquisition
from discopt.doe.constraints import (
    PRESENCE_RULES,
    after_runs,
    CompiledConstraints,
    Constraint,
    ResponseLimit,
    compile_constraints,
)
from discopt.doe.failures import _success_classifier
from discopt.doe.surrogate import (
    GPSurrogate,
    Surrogate,
    coerce_surrogate,
    joint_latent_samples,
)
from discopt.doe.workbook import Workbook
from discopt.doe._seed import SeedLike, normalize_seed


#: From this many runs in one batch, ``batch_strategy="auto"`` uses Thompson sampling.
_THOMPSON_FROM = 8


class OptimizationCriterion(str, Enum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"

    @property
    def direction(self) -> int:
        return 1 if self is OptimizationCriterion.MAXIMIZE else -1


@dataclass
class OptimizationRoundResult:
    """Outcome of one active-learning round."""

    next_designs: list[dict[str, float]]
    new_run_ids: list[int]
    incumbent_x: dict[str, float] | None
    incumbent_y: float | None
    acquisition_scores: list[float]
    """Acquisition value of each recommended run; with
    ``batch_strategy="thompson"``, the sampled response that won the pick."""
    surrogate_mode: str | None
    n_completed: int
    workbook_path: str
    log: list[str] = field(default_factory=list)
    feasibility: list[float] | None = None
    """Estimated probability of feasibility of each recommended run, when
    failed runs were marked; otherwise None."""
    limit_probability: list[float] | None = None
    """Estimated probability that each recommended run meets every
    :class:`~discopt.doe.ResponseLimit`; None without one."""
    pareto_front: list[dict[str, Any]] | None = None
    """With several objectives, the non-dominated completed runs: the set where
    no other run is at least as good on every objective and better on one.
    Choosing a point on it is a judgement about value, not about data."""
    scalarization_weights: list[list[float]] | None = None
    """The objective weights drawn for each recommended run (ParEGO)."""
    batch_strategy: str = "fantasy"
    """How the batch was chosen: ``"fantasy"`` (mean imputation) or ``"thompson"``."""


def _candidate_rows(
    *,
    candidates: Any,
    candidate_sampler: Any,
    n_candidates: int,
    names: Sequence[str],
    bounds_arr: np.ndarray,
    encoder: "_InputEncoder",
    rng: np.random.Generator,
    constraints: "CompiledConstraints | None" = None,
) -> list[dict[str, Any]]:
    """The candidate pool as run dicts, in natural units and with level labels.

    With categorical factors the pool is the product of their levels with the
    continuous box: the same continuous points are offered at every level, so a
    level is never passed over because it happened to be sampled at worse
    conditions than another.

    With ``constraints`` every row satisfies them. A pool sampled here covers
    each combination of factors the rules allow, with the absent ones at zero; a
    pool the caller supplies is only filtered.
    """
    if candidates is not None:
        rows = _rows_from_candidates(candidates, names)
        missing = [n for n in names if any(n not in r for r in rows)]
        if missing:
            raise ValueError(f"candidate rows are missing input(s) {missing}")
        if constraints is not None:
            X = np.array([[float(r[n]) for n in constraints.names] for r in rows])
            keep = _satisfying(X, constraints.per_run())
            rows = [r for r, ok in zip(rows, keep) if ok]
        return rows

    def in_box(box: np.ndarray, n: int) -> np.ndarray:
        if constraints is None:
            return _sample_candidates(box, n, candidate_sampler, rng)

        def draw(b: np.ndarray, k: int) -> np.ndarray:
            return _sample_candidates(b, k, candidate_sampler, rng)

        pool = constraints.sample(n, draw)
        if constraints.batch_limits:
            # Runs beyond the even share, for when earlier ones leave more of it.
            pool = np.vstack([pool, constraints.per_run().sample(n, draw)])
        return pool

    if not encoder.has_categorical:
        if callable(candidate_sampler):
            matrix = _as_matrix(candidate_sampler(n_candidates, rng), names)
            if constraints is not None:
                matrix = matrix[_satisfying(matrix, constraints.per_run())]
        else:
            matrix = in_box(bounds_arr, n_candidates)
        return [{n: float(row[j]) for j, n in enumerate(names)} for row in matrix]

    combos: list[dict[str, Any]] = [{}]
    for name, levels in encoder.categorical.items():
        combos = [{**combo, name: level} for combo in combos for level in levels]
    per_combo = max(1, n_candidates // max(1, len(combos)))

    continuous = encoder.continuous
    if continuous:
        idx = [names.index(n) for n in continuous]
        box = bounds_arr[idx]
        if callable(candidate_sampler):
            matrix = _as_matrix(candidate_sampler(per_combo, rng), names)[:, idx]
            if constraints is not None:
                matrix = matrix[_satisfying(matrix, constraints.per_run())]
        else:
            matrix = in_box(box, per_combo)
    else:
        matrix = np.zeros((1, 0))

    rows: list[dict[str, Any]] = []
    for combo in combos:
        for row in matrix:
            rows.append({**{n: float(row[j]) for j, n in enumerate(continuous)}, **combo})
    return rows


def _compile_for_pool(
    constraints: Any,
    names: Sequence[str],
    bounds_arr: np.ndarray,
    categorical_names: set[str],
    candidates: Any,
    n_runs: int = 1,
    predictor: Any = None,
) -> "CompiledConstraints | None":
    """The constraints on the continuous inputs, checked before any surrogate is fitted."""
    try:
        return compile_constraints(
            constraints,
            {
                n: (float(lo), float(hi))
                for n, (lo, hi) in zip(names, bounds_arr)
                if n not in categorical_names
            },
            # Explicit candidates may lie outside the box; they are checked themselves.
            require_feasible=candidates is None,
            n_runs=n_runs,
            predictor=predictor,
        )
    except ValueError as e:
        if categorical_names:
            raise ValueError(
                f"{e} (constraints apply to the continuous inputs, not to "
                f"{sorted(categorical_names)})"
            ) from e
        raise


def _satisfying(X: np.ndarray, constraints: "CompiledConstraints") -> np.ndarray:
    """Which supplied candidates satisfy the constraints; raises when none does."""
    keep = constraints.mask(X)
    if len(X) and not keep.any():
        message = (
            f"none of the {len(X)} candidates satisfies the constraints; they break "
            f"[{'; '.join(constraints.violated(X))}]."
        )
        if any(isinstance(c, PRESENCE_RULES) for c in constraints.constraints):
            message += (
                " Supplied candidates are used as given, so a rule on which factors are present "
                "needs some with the absent factors at zero (or within its tol)."
            )
        raise ValueError(message)
    return keep


def _within_batch_limits(
    constraints: "CompiledConstraints",
    rows: Sequence[Mapping[str, Any]],
    chosen: Sequence[Mapping[str, Any]],
    n_left: int,
) -> np.ndarray:
    """Which candidates leave enough of every batch limit for the ``n_left - 1`` runs after them.

    An even share of what is left, if some candidate fits one. A coarse grid may
    have none; then any candidate that the cheapest (or, for a lower limit, the
    largest) others can still complete.
    """
    X = np.array([[float(r[n]) for n in constraints.names] for r in rows])
    done = np.array([[float(r[n]) for n in constraints.names] for r in chosen])
    share = np.ones(len(X), dtype=bool)
    possible = np.ones(len(X), dtype=bool)
    for total, limit in constraints.batch_totals():
        t = total(X)
        used = float(np.sum(total(done))) if len(done) else 0.0
        for bound, sign in ((limit.upper, 1.0), (limit.lower, -1.0)):
            if bound is None:
                continue
            left = sign * (bound - used)
            slack = 1e-6 * max(1.0, abs(bound))
            share &= sign * t <= left / n_left + slack
            possible &= sign * t + (n_left - 1) * np.min(sign * t) <= left + slack
    return share if share.any() else possible


def _measured(row: Mapping[str, Any], column: str) -> float | None:
    """The number in ``column``, or None when it is blank or not a number."""
    try:
        value = float(row.get(column))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


class _MeasuredLimits:
    """Response limits on measured columns, each with a surrogate of its column."""

    def __init__(
        self,
        limits: Sequence[ResponseLimit],
        rows: Sequence[Mapping[str, Any]],
        encoder: "_InputEncoder",
        surrogate: object,
        seed: int | None,
        batch_size: int = 1,
        standardized: bool = True,
    ) -> None:
        self.limits = list(limits)
        self.batch_size = int(batch_size)
        for c in limits:
            if c.throughout:
                raise ValueError(
                    f"constraint {str(c)!r}: a limit throughout the run needs a model of the run "
                    "in time, an ODEExperiment, not a surrogate"
                )
        self._surrogates: dict[str, Surrogate] = {}
        for column in dict.fromkeys(c.response for c in limits):
            if rows and column not in rows[0]:
                raise ValueError(
                    f"a ResponseLimit names {column!r}, which is not a column of the workbook; "
                    f"the columns are {sorted(map(str, rows[0]))}"
                )
            known = [r for r in rows if _measured(r, column) is not None]
            if not known:
                raise ValueError(f"no run has a measured {column!r} yet, so it cannot be limited")
            # A surrogate object belongs to the response (and may hold a model of
            # it), so the limited column gets a preset.
            preset = surrogate if isinstance(surrogate, str) else "gp"
            model = _surrogate_on_encoded(preset, seed, standardized)
            model.fit(encoder.encode(known), np.array([_measured(r, column) for r in known]))
            self._surrogates[column] = model

    def met(self, row: Mapping[str, Any]) -> bool:
        """Whether a run was measured to meet every limit."""
        for c in self.limits:
            value = _measured(row, c.response)
            if value is None:
                return False
            if c.lower is not None and value < c.lower:
                return False
            if c.upper is not None and value > c.upper:
                return False
        return True

    def judge(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """P(every limit met) at encoded rows, and whether each confidence is reached."""
        from scipy.stats import norm

        p = np.ones(len(X))
        allowed = np.ones(len(X), dtype=bool)
        for c in self.limits:
            mean, std = _mean_std(self._surrogates[c.response], X, latent=not c.measured)
            std = np.maximum(std, 1e-12 * np.maximum(1.0, np.abs(mean)))
            below = np.zeros(len(X)) if c.lower is None else norm.cdf((c.lower - mean) / std)
            above = np.zeros(len(X)) if c.upper is None else norm.sf((c.upper - mean) / std)
            p *= np.clip(1.0 - below - above, 0.0, 1.0)
            if c.confidence is not None:
                margin, _ = c.margin_for(self.batch_size)
                allowed &= np.maximum(below, above) <= norm.sf(margin) * (1 + 1e-9)
        return p, allowed


def _surrogate_on_encoded(surrogate: Any, seed: int | None, standardized: bool) -> Surrogate:
    """The surrogate for features the encoder produced.

    With standardized inputs the encoder already put every feature on its
    intended scale (standardized continuous inputs, unit-distance indicators,
    scaled descriptors), so a preset's length-scale bounds are meant in those
    units.
    """
    made = coerce_surrogate(surrogate, random_state=seed)
    if isinstance(surrogate, str) and standardized and isinstance(made, GPSurrogate):
        made.relative_length_scales = False
    return made


def _rows_from_candidates(candidates: Any, names: Sequence[str]) -> list[dict[str, Any]]:
    """Explicit candidates as run dicts, keeping any non-numeric level labels."""
    if isinstance(candidates, np.ndarray):
        return [{n: float(v) for n, v in zip(names, row)} for row in np.atleast_2d(candidates)]
    rows = []
    for item in candidates:
        if isinstance(item, Mapping):
            rows.append(dict(item))
        else:
            rows.append({n: v for n, v in zip(names, item)})
    return rows


def _pareto_mask(values: np.ndarray) -> np.ndarray:
    """``True`` where a row is not dominated, with every column "larger is better".

    A row is dominated when another is at least as good everywhere and strictly
    better somewhere.
    """
    n = len(values)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        better_or_equal = np.all(values >= values[i], axis=1)
        strictly_better = np.any(values > values[i], axis=1)
        dominated_by = better_or_equal & strictly_better
        if np.any(dominated_by):
            keep[i] = False
    return keep


def _chebyshev_scalarization(
    values: np.ndarray,
    weights: np.ndarray,
    rho: float = 0.05,
    *,
    scale: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """ParEGO's augmented Chebyshev scalarization, "larger is better".

    Each objective is first put on a 0-1 scale from what has been observed, so
    a yield in percent and an impurity in ppm can be weighed against each other
    at all. The Chebyshev form ``min_j w_j y_j`` is what lets a scalarized
    search reach the *concave* parts of a Pareto front, which a weighted sum
    cannot; the small augmentation term keeps it from stopping on a weakly
    dominated point (Knowles 2006).
    """
    lo, hi = (values.min(axis=0), values.max(axis=0)) if scale is None else scale
    span = np.where(hi > lo, hi - lo, 1.0)
    # ParEGO is written for minimization, and the direction matters: the
    # weighted *cost* that is largest is the one the max picks up, so a bigger
    # weight means that objective is emphasized. Scalarizing the rewards
    # instead inverts it -- a big weight on yield would then buy low yield.
    cost = 1.0 - (values - lo) / span
    weighted = cost * weights
    return -(np.max(weighted, axis=1) + rho * np.sum(weighted, axis=1))


def _objective_matrix(
    rows: Sequence[Mapping[str, Any]],
    objectives: Mapping[str, str],
) -> np.ndarray:
    """``(n, m)`` objective values, signed so that larger is always better."""
    columns = []
    for name, sense in objectives.items():
        sign = 1.0 if str(sense).lower().startswith("max") else -1.0
        try:
            columns.append(sign * np.array([float(r[name]) for r in rows], dtype=float))
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"objective column {name!r} is missing or not numeric in the completed runs"
            ) from exc
    return np.column_stack(columns)


def _level_key(level: Any) -> str:
    """A level's identity as text. A numeric 5 may come back from Excel as 5.0."""
    if isinstance(level, (int, float, np.number)) and not isinstance(level, bool):
        return f"{float(level):.12g}"
    return str(level)


def _descriptor_features(
    name: str, levels: Sequence[Any], table: Mapping[Any, Any], level_effects: bool
) -> np.ndarray:
    """One row per level: scaled descriptors, then indicators if ``level_effects``."""
    by_key = {_level_key(level): values for level, values in table.items()}
    missing = [level for level in levels if _level_key(level) not in by_key]
    extra = sorted(set(by_key) - set(map(_level_key, levels)))
    if missing or extra:
        raise ValueError(
            f"descriptors for {name!r} must cover exactly its levels: "
            f"missing {missing}, not a level {extra}"
        )
    values = [by_key[_level_key(level)] for level in levels]
    if all(isinstance(v, Mapping) for v in values):
        fields = list(values[0])
        if any(set(v) != set(fields) for v in values):
            raise ValueError(f"every level of {name!r} needs the same descriptors {fields}")
        values = [[v[f] for f in fields] for v in values]
    elif any(isinstance(v, Mapping) for v in values):
        raise ValueError(f"give the descriptors of {name!r} all as mappings or all as sequences")
    rows = [np.atleast_1d(np.asarray(v, dtype=float)) for v in values]
    if any(r.ndim != 1 or r.size == 0 or r.size != rows[0].size for r in rows):
        raise ValueError(f"every level of {name!r} needs the same number of descriptors")
    matrix = np.vstack(rows)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"descriptors for {name!r} contain missing or non-finite values")

    # A descriptor that is the same for every level says nothing about them.
    matrix = matrix[:, np.ptp(matrix, axis=0) > 0.0]
    if not level_effects and len(np.unique(matrix, axis=0)) < len(levels):
        # Levels the surrogate cannot tell apart would look like replicates of one
        # experiment, and their real difference would be booked as measurement noise.
        raise ValueError(
            f"some levels of {name!r} have identical descriptors, so the surrogate could "
            "not tell them apart; add a descriptor that separates them, or keep "
            "level_effects=True"
        )
    if matrix.shape[1]:
        matrix = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0) / math.sqrt(matrix.shape[1])
    return np.hstack([matrix, np.eye(len(levels))]) if level_effects else matrix


class _InputEncoder:
    """Turns run dicts into the numeric matrix a surrogate sees, and back.

    A GP measures distance between runs, so a categorical factor has to be
    encoded before it can be modelled at all. Coding levels as 0, 1, 2 invents
    an ordering and a spacing that the chemistry does not have -- it asserts
    that level 1 lies between the other two and is equally far from each. The
    honest encoding is **one-hot**: one indicator column per level, so every
    pair of levels is the same distance apart and none is between any others.

    With ``descriptors`` for a factor, columns that place its levels in
    descriptor space are added to the indicators, so levels with similar
    properties are closer than others and a run at one informs the rest. The
    indicators stay so that a level can still differ from its neighbours in ways
    the descriptors miss; ``level_effects=False`` drops them. Each descriptor is
    standardized over the levels, and the descriptor columns are divided by the
    square root of their number. The mean squared distance between levels then
    does not grow with the number of descriptors, so a factor described by ten
    numbers does not outweigh one described by two.

    Continuous inputs are standardized (mean 0, sd 1) when asked; the indicator
    columns are left alone, since their scale already is the distance between
    two levels.
    """

    def __init__(
        self,
        names: Sequence[str],
        categorical: Mapping[str, Sequence[Any]] | None,
        standardize: bool,
        descriptors: Mapping[str, Mapping[Any, Any]] | None = None,
        level_effects: bool = True,
    ) -> None:
        self.names = list(names)
        self.categorical = {str(k): list(v) for k, v in (categorical or {}).items()}
        # A descriptor table already lists the levels, so it can declare the factor.
        for name, table in (descriptors or {}).items():
            self.categorical.setdefault(str(name), list(table))
        unknown = [k for k in self.categorical if k not in self.names]
        if unknown:
            raise ValueError(f"categorical factor(s) {unknown} are not inputs {self.names}")
        for name, levels in self.categorical.items():
            if len(levels) < 2:
                raise ValueError(f"categorical factor {name!r} needs at least two levels")
            if len(set(map(_level_key, levels))) != len(levels):
                raise ValueError(f"categorical factor {name!r} has repeated levels")
        # One row of surrogate features per level: indicators and/or descriptors.
        self._level_features = {
            name: np.eye(len(levels)) for name, levels in self.categorical.items()
        }
        for name, table in (descriptors or {}).items():
            self._level_features[str(name)] = _descriptor_features(
                str(name), self.categorical[str(name)], table, level_effects
            )
        self.continuous = [n for n in self.names if n not in self.categorical]
        self.standardize = bool(standardize)
        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None

    @property
    def has_categorical(self) -> bool:
        return bool(self.categorical)

    def fit(self, rows: Sequence[Mapping[str, Any]]) -> "_InputEncoder":
        """Learn the standardization from the completed runs."""
        if self.continuous and self.standardize:
            values = np.array([[float(r[n]) for n in self.continuous] for r in rows], dtype=float)
            mu = values.mean(axis=0)
            sd = values.std(axis=0, ddof=0)
            self._mu, self._sd = mu, np.where(sd > 0.0, sd, 1.0)
        else:
            self._mu = np.zeros(len(self.continuous))
            self._sd = np.ones(len(self.continuous))
        return self

    def encode(self, rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
        """``(n, d)`` features: standardized continuous columns, then the level features."""
        if self._mu is None:
            raise RuntimeError("encoder used before fit")
        blocks = []
        if self.continuous:
            values = np.array([[float(r[n]) for n in self.continuous] for r in rows], dtype=float)
            blocks.append((values - self._mu) / self._sd)
        for name, levels in self.categorical.items():
            position = {_level_key(level): i for i, level in enumerate(levels)}
            index = []
            for row in rows:
                key = _level_key(row[name])
                if key not in position:
                    raise ValueError(
                        f"run has {name}={row[name]!r}, which is not one of its levels {levels}"
                    )
                index.append(position[key])
            blocks.append(self._level_features[name][index])
        return np.hstack(blocks) if blocks else np.zeros((len(rows), 0))

    def run_key(self, row: Mapping[str, Any]) -> tuple[Any, ...] | None:
        """A hashable identity for a run's settings; None if any is blank or unreadable."""
        key: list[Any] = []
        for name in self.names:
            value = row.get(name)
            if value is None:
                return None
            if name in self.categorical:
                key.append(_level_key(value))
                continue
            try:
                # 12 significant digits: enough to tell settings apart, few
                # enough to survive a round trip through a spreadsheet.
                key.append(float(f"{float(value):.12g}"))
            except (TypeError, ValueError):
                return None
        return tuple(key)


def optimize_round(
    workbook: str | Path | Workbook,
    *,
    criterion: OptimizationCriterion | str = OptimizationCriterion.MAXIMIZE,
    surrogate: object = "gp",
    acquisition: str | Callable = "expected_improvement",
    batch_size: int = 1,
    batch_strategy: str = "auto",
    n_candidates: int = 2048,
    candidate_sampler: str | Callable[..., Any] = "sobol",
    candidates: np.ndarray | Sequence[Sequence[float]] | Sequence[dict[str, float]] | None = None,
    bounds: Sequence[tuple[float, float]] | None = None,
    input_names: Sequence[str] | None = None,
    standardize_inputs: bool = True,
    seed: SeedLike = None,
    acquisition_kwargs: dict[str, Any] | None = None,
    infeasible_runs: Sequence[int] | None = None,
    feasibility_column: str | None = None,
    categorical: Mapping[str, Sequence[Any]] | None = None,
    objectives: Sequence[str] | Mapping[str, str] | None = None,
    descriptors: Mapping[str, Mapping[Any, Sequence[float] | Mapping[str, float]]] | None = None,
    level_effects: bool = True,
    allow_repeats: bool = False,
    constraints: Sequence[Constraint] | Constraint | None = None,
) -> OptimizationRoundResult:
    """Propose the next batch of experiments using an active-learning surrogate.

    Parameters
    ----------
    workbook : path or Workbook
        Workbook containing the completed runs. The next batch is appended.
    criterion : OptimizationCriterion or str
        ``"maximize"`` or ``"minimize"``.
    surrogate : str, sklearn estimator, or Surrogate
        Passed through :func:`~discopt.doe.surrogate.coerce_surrogate`.
    acquisition : str or callable
        Looked up via :func:`~discopt.doe.acquisition.resolve_acquisition`.
    batch_size : int, default 1
        Number of new experiments to recommend.
    batch_strategy : ``"auto"``, ``"fantasy"`` or ``"thompson"``, default ``"auto"``
        How a batch of more than one run is chosen.

        ``"fantasy"`` picks greedily by the acquisition function, adding each
        pick back into the surrogate with its predicted mean so the next pick
        sees no uncertainty there. It is the better choice for a few runs, but
        it refits the surrogate once per pick, and by about the eighth the
        imputed means have flattened the acquisition: expected improvement is
        then ~0 everywhere and the remaining picks carry little information.

        ``"thompson"`` instead draws one plausible response surface per pick
        from the surrogate's joint posterior and takes its best candidate
        (Hernandez-Lobato et al. 2017). Each draw is a different plausible
        optimum, so the batch spreads over them in proportion to how likely
        each is to be best, and the surrogate is fitted once however large the
        batch. This is what to use for a plate: tens to hundreds of runs at a
        time. It needs a surrogate that can draw jointly (the ``"gp"`` and
        ``"response-surface"`` presets, a scikit-learn GP, or any estimator
        wrapped with the bootstrap fallback); ``acquisition`` is not used.

        ``"auto"`` uses Thompson sampling from 8 runs up when the surrogate can
        draw jointly, and mean imputation otherwise.
    n_candidates : int, default 2048
        Size of the candidate pool sampled inside the bounding box. With
        ``batch_strategy="thompson"`` a joint draw over the whole pool costs
        O(n_candidates^3) once; a few thousand is comfortable.
    candidate_sampler : ``"sobol"``, ``"uniform"``, or callable
        Sobol gives better space-filling for the same budget. A callable
        ``f(n, rng)`` returns ``n`` candidates (an array ordered like
        ``input_names``, or run dicts) in natural units -- for a
        constrained region, e.g. mixtures drawn with
        :func:`~discopt.doe.sample_simplex`.
    candidates : array or sequence of run dicts, optional
        An explicit candidate pool in natural units; replaces sampling
        (``n_candidates`` and ``candidate_sampler`` are then ignored). Use it
        for known constraints, discrete settings, or a fixed grid.
    bounds : sequence of (lo, hi), optional
        Per-input box. Defaults to the input_specs stored in the workbook.
    input_names : sequence of str, optional
        Names of the input columns. Defaults to the workbook's input_specs
        in the original order.
    standardize_inputs : bool, default True
        If True, the surrogate sees inputs standardized to zero mean +
        unit variance (computed on the completed runs). Acquisition is
        evaluated in the standardized space; recommended points are
        unstandardized before being written back.
    seed : int or numpy.random.Generator, optional
        Reproducible candidate sampling.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different results). Must be non-negative.
    acquisition_kwargs : dict, optional
        Extra kwargs forwarded to the acquisition function (e.g.
        ``{"xi": 0.01}`` for EI, ``{"kappa": 2.5}`` for UCB).
    infeasible_runs : sequence of int, optional
        run_ids of runs that failed (no usable response). With
        ``feasibility_column`` they train a classifier whose probability of
        feasibility enters the acquisition; they never enter the surrogate.
        Candidates with P(feasible) < 0.5 are dropped; among the rest,
        expected-improvement and max-variance scores are multiplied by
        P(feasible), while every other acquisition (confidence bounds,
        steepest ascent, custom callables), whose scores are on the response's
        own scale, keeps its scores, so the recommendation does not change
        when a constant is added to the response.
    objectives : sequence of column names, or mapping name -> sense, optional
        Optimize several responses at once (ParEGO; Knowles 2006). Each round
        draws a random weight vector, scalarizes the objectives with an
        augmented Chebyshev function and runs the ordinary single-objective
        acquisition on it -- one weight vector per requested run, which is what
        makes a batch spread along the trade-off rather than crowd one end of
        it. A sequence uses ``criterion`` for every objective; a mapping gives
        each its own ``"maximize"``/``"minimize"``.

        The result then carries ``pareto_front`` (the non-dominated completed
        runs) instead of a single incumbent, because with several objectives
        there is no single best run. Which point on the front to take is a
        judgement about value, not about data.
    categorical : mapping name -> levels, optional
        Factors that take one of a fixed set of values (a catalyst, a solvent).
        They are one-hot encoded for the surrogate, and the candidate pool is
        the product of the levels with the continuous box, so every level is
        proposed on its merits. Coding them as 0, 1, 2 instead would assert an
        ordering and a spacing the chemistry does not have. The levels are
        written back to the workbook as given, not as numbers.
    descriptors : mapping name -> {level: numbers}, optional
        Numeric properties of a categorical factor's levels, e.g.
        ``{"solvent": {"THF": [7.6, 1.75], "DMF": [36.7, 3.82]}}``, or
        ``{"THF": {"dielectric": 7.6, "dipole": 1.75}, ...}`` with names. The
        surrogate then sees the (standardized) properties next to the one-hot
        indicators, so a run at one level informs similar ones. Every level
        needs the same descriptors. A factor given here need not be repeated in
        ``categorical``; factors without descriptors stay one-hot. Descriptors
        help to the extent that the response varies smoothly with them.
    level_effects : bool, default True
        Keep the one-hot columns of a factor that has ``descriptors``, so a level
        can differ from its neighbours in ways the descriptors do not capture.
        With False the surrogate sees only the descriptors: faster when they
        explain the response almost completely, and much slower than one-hot
        when they do not. No two levels may then share all their descriptors.
    allow_repeats : bool, default False
        By default, settings already in the workbook (completed, failed or
        still pending) are not proposed again. Pass True to let the acquisition
        choose to replicate a run, which can be worthwhile when the measurement
        is noisy. If fewer new candidates remain than ``batch_size``, the batch
        is shortened with a warning; if none remain, ``ValueError`` is raised.
    feasibility_column : str, optional
        A workbook column marking each finished run as feasible (1, True,
        "yes") or not (0, False, "no", "fail", "infeasible").
    constraints : a constraint or a list of them, optional
        Known constraints on the continuous inputs, e.g.
        ``[Limit("3*A + 12*B", upper=50), NotTogether("A", "B")]``. Every
        proposed run satisfies them. Completed runs need not: they still inform
        the surrogate, but only runs that satisfy the constraints count for the
        incumbent and ``pareto_front``. The sampled pool
        is drawn from the runs they allow, including runs where a factor that
        :class:`~discopt.doe.NotTogether` leaves out is exactly zero. A pool
        given as ``candidates`` or by a callable ``candidate_sampler`` is
        filtered instead. For limits you do *not* know in advance, see
        ``infeasible_runs``.

        ``Limit(..., over="batch")`` limits the total over the runs proposed in
        this round. Each run may use an even share of what the runs before it
        leave. ``over="campaign"`` counts the workbook's earlier runs too,
        measured or pending.

        ``ResponseLimit("viscosity", lower=200)`` limits a *measured* column of
        the workbook. The threshold is known but where it is crossed is not, so a
        surrogate of that column is fitted to the runs where it was measured, and
        the probability of meeting the limit weights the acquisition. A run more
        likely to break a limit than to meet it is left out while there is any
        other. The incumbent is the best run measured to meet every such limit; until there is one,
        the search looks for the first. With ``confidence=0.95`` only runs with
        at least that probability (for each side of the limit) are proposed; if
        there are none, the most probable one is, with a warning.
    """
    seed = normalize_seed(seed)
    crit = OptimizationCriterion(criterion) if isinstance(criterion, str) else criterion
    direction = crit.direction
    acq_fn = resolve_acquisition(acquisition)
    acq_kwargs = dict(acquisition_kwargs or {})

    if objectives is None:
        objective_senses: dict[str, str] = {}
    elif isinstance(objectives, Mapping):
        objective_senses = {str(k): str(v) for k, v in objectives.items()}
    else:
        objective_senses = {str(name): crit.value for name in objectives}
    if len(objective_senses) == 1:
        raise ValueError("objectives needs at least two columns; for one response use criterion=")

    wb = workbook if isinstance(workbook, Workbook) else Workbook.open(Path(workbook))

    specs = wb.input_specs()
    names = list(input_names) if input_names is not None else [s.name for s in specs]
    categorical_names = {str(k) for k in (*(categorical or {}), *(descriptors or {}))}
    if bounds is None:
        # A categorical factor has levels, not a range, so it needs no bounds --
        # and it may be a plain column rather than a declared input. Its row is
        # a placeholder the encoder never reads.
        spec_by_name = {s.name: s for s in specs}
        rows = []
        for name in names:
            if name in categorical_names:
                rows.append((0.0, 1.0))
            elif name in spec_by_name:
                rows.append((spec_by_name[name].lb, spec_by_name[name].ub))
            else:
                raise ValueError(
                    f"no bounds for input {name!r}: it is not in the workbook's input specs "
                    f"{sorted(spec_by_name)}, so pass bounds= or declare it categorical"
                )
        bounds_arr = np.array(rows, dtype=float)
    else:
        bounds_arr = np.asarray(list(bounds), dtype=float)
    if bounds_arr.shape != (len(names), 2):
        raise ValueError(f"bounds shape {bounds_arr.shape} does not match {len(names)} input(s)")

    rules = after_runs(constraints, wb.all_runs())
    outcome_limits = [c for c in rules if isinstance(c, ResponseLimit)]
    compiled = _compile_for_pool(
        [c for c in rules if not isinstance(c, ResponseLimit)],
        names,
        bounds_arr,
        categorical_names,
        candidates,
        int(batch_size),
    )

    response = wb.response_name()
    failed_ids = {int(r) for r in (infeasible_runs or [])} | set(wb.failed_runs())
    all_rows = wb.all_runs()
    if feasibility_column is not None:
        if all_rows and feasibility_column not in all_rows[0]:
            raise ValueError(f"feasibility column {feasibility_column!r} is not in the workbook")
        for r in all_rows:
            if _is_infeasible_mark(r.get(feasibility_column)):
                failed_ids.add(int(r["run_id"]))
    failed = [r for r in all_rows if int(r["run_id"]) in failed_ids]
    completed = [r for r in wb.completed_runs() if int(r["run_id"]) not in failed_ids]
    if outcome_limits and not objective_senses:
        # The limited column may have been measured where the response was not.
        completed = [r for r in completed if _measured(r, response) is not None]
    if not completed:
        raise ValueError(
            "no completed runs in workbook -- fill in at least one response "
            "column before calling optimize_round"
        )

    encoder = _InputEncoder(names, categorical, standardize_inputs, descriptors, level_effects)

    def _make_surrogate() -> Surrogate:
        return _surrogate_on_encoded(surrogate, seed, standardize_inputs)

    encoder.fit(completed)
    X = encoder.encode(completed)
    if objective_senses:
        Y = _objective_matrix(completed, objective_senses)
        y = _chebyshev_scalarization(Y, np.full(Y.shape[1], 1.0 / Y.shape[1]))
    else:
        Y = None
        y = np.array([float(r[response]) for r in completed], dtype=float)

    s = _make_surrogate()
    s.fit(X, y)
    outcome = None
    if outcome_limits:
        measured = [r for r in all_rows if int(r["run_id"]) not in failed_ids]
        outcome = _MeasuredLimits(
            outcome_limits,
            measured,
            encoder,
            surrogate,
            seed,
            int(batch_size),
            standardized=standardize_inputs,
        )

    rng = np.random.default_rng(seed)
    candidate_rows = _candidate_rows(
        candidates=candidates,
        candidate_sampler=candidate_sampler,
        n_candidates=int(n_candidates),
        names=names,
        bounds_arr=bounds_arr,
        encoder=encoder,
        rng=rng,
        constraints=compiled,
    )
    if not candidate_rows:
        raise ValueError("the candidate pool is empty")
    if not allow_repeats:
        done = {encoder.run_key(r) for r in all_rows} - {None}
        candidate_rows = [r for r in candidate_rows if encoder.run_key(r) not in done]
        if not candidate_rows:
            raise ValueError(
                "every candidate is already in the workbook, so there is nothing new to "
                "propose; pass allow_repeats=True to replicate runs"
            )
    if batch_strategy not in ("auto", "fantasy", "thompson"):
        raise ValueError(
            f"batch_strategy must be 'auto', 'fantasy' or 'thompson', got {batch_strategy!r}"
        )
    n_picks = min(int(batch_size), len(candidate_rows))
    if n_picks < int(batch_size):
        warnings.warn(
            f"only {n_picks} candidate(s) left to propose; batch_size={int(batch_size)} "
            "was shortened",
            stacklevel=2,
        )
    candidates_std = encoder.encode(candidate_rows)

    # Unknown constraints: P(feasible) from a classifier on feasible vs failed runs.
    p_feasible: np.ndarray | None = None
    if failed:
        X_fail = encoder.encode(failed)
        p_feasible = _feasibility_probability(X, X_fail, candidates_std, seed)

    # Limits on a measured outcome: P(met) from a surrogate of each limited column.
    p_limit = allowed = met = None
    if outcome is not None:
        p_limit, allowed = outcome.judge(candidates_std)
        met = np.array([outcome.met(r) for r in completed])
        if not allowed.any():
            warnings.warn(
                "no candidate meets the response limits with the requested confidence; proposing "
                f"the most probable (at best {float(np.max(p_limit)):.2g})",
                stacklevel=2,
            )
    if compiled is not None:
        # An earlier run that breaks a limit on the settings is no incumbent:
        # against its response no allowed run might look like an improvement.
        settings = np.array([[float(r[n]) for n in compiled.names] for r in completed])
        kept = compiled.per_run().mask(settings)
        if not kept.all():
            met = kept if met is None else met & kept
    # Without a run that met the constraints there is nothing to improve on yet.
    # Where they concern an outcome, the first thing to look for is such a run.
    no_incumbent = met is not None and not met.any()
    searching = no_incumbent and outcome is not None

    def _natural(row: Mapping[str, Any]) -> dict[str, Any]:
        return {n: (row[n] if n in encoder.categorical else float(row[n])) for n in names}

    pareto_front: list[dict[str, Any]] | None = None
    weights_used: list[list[float]] | None = None
    if Y is not None:
        # With several objectives there is no single best run, so the incumbent
        # is a *set*: the runs nothing else beats on every objective at once.
        mask = _pareto_mask(Y)
        if met is not None:
            mask = np.zeros(len(Y), dtype=bool)
            mask[met] = _pareto_mask(Y[met])
        pareto_front = [
            {**_natural(completed[i]), **{n: float(completed[i][n]) for n in objective_senses}}
            for i in np.flatnonzero(mask)
        ]
        weights_used = []
        incumbent_x = None
        incumbent_y = None
    else:
        incumbent_x = incumbent_y = None
        if not no_incumbent:
            goodness = direction * y if met is None else np.where(met, direction * y, -np.inf)
            incumbent_idx = int(np.argmax(goodness))
            incumbent_y = float(y[incumbent_idx])
            incumbent_x = _natural(completed[incumbent_idx])

    chosen_idx: list[int] = []
    chosen_scores: list[float] = []
    X_fantasy = X.copy()
    y_fantasy = y.copy()
    # With no incumbent any allowed run is an improvement: compare with the worst.
    incumbent_for_acq = incumbent_y if incumbent_y is not None else float(np.min(direction * y))
    if incumbent_y is None and Y is None:
        incumbent_for_acq *= direction

    # Thompson sampling: one plausible response surface per pick, drawn up front.
    # The surrogate is never refitted, so a batch of hundreds costs one fit.
    draws: np.ndarray | None = None
    objective_models: list[Surrogate] = []
    strategy = "fantasy"
    if n_picks > 1 and not searching and batch_strategy != "fantasy":
        if Y is None:
            draws = joint_latent_samples(s, candidates_std, n_picks, rng)
        else:
            # One surrogate per objective, so a draw is a plausible value of every
            # objective at once and the scalarization can be applied to the draw.
            for j in range(Y.shape[1]):
                model = coerce_surrogate(surrogate, random_state=seed)
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message="the fitted GP noise sits on its floor"
                    )
                    model.fit(X, Y[:, j])
                objective_models.append(model)
            per_objective = [
                joint_latent_samples(m, candidates_std, n_picks, rng) for m in objective_models
            ]
            if all(d is not None for d in per_objective):
                draws = np.stack(per_objective, axis=-1)  # (picks, candidates, objectives)
        if draws is None:
            objective_models = []
            if batch_strategy == "thompson":
                warnings.warn(
                    f"the surrogate ({type(s).__name__}) cannot draw from a joint posterior, "
                    "which Thompson sampling needs; falling back to mean imputation. Use the "
                    "'gp' preset, a scikit-learn GP, or a surrogate with sample_latent().",
                    stacklevel=2,
                )
        elif batch_strategy == "thompson" or n_picks >= _THOMPSON_FROM:
            strategy = "thompson"
        else:
            draws = None
            objective_models = []
    if strategy == "thompson" and objective_models:
        s = objective_models[0]

    available = np.ones(len(candidate_rows), dtype=bool)
    for k in range(n_picks):
        if compiled is not None and compiled.batch_limits:
            now = _within_batch_limits(
                compiled, candidate_rows, [candidate_rows[i] for i in chosen_idx], n_picks - k
            )
            if not np.any(available & now):
                warnings.warn(
                    f"only {k} run(s) proposed: no candidate left fits the batch limits "
                    f"[{'; '.join(str(c) for c in compiled.batch_limits)}]",
                    stacklevel=2,
                )
                break
        else:
            now = np.ones(len(candidate_rows), dtype=bool)
        if Y is not None and strategy == "thompson":
            # ParEGO weights still spread the batch along the trade-off; here they
            # scalarize a *drawn* set of objective values, on the scale of what has
            # been observed so that a weight means the same thing from pick to pick.
            w = rng.dirichlet(np.ones(Y.shape[1]))
            weights_used.append([float(v) for v in w])
            scores = _chebyshev_scalarization(draws[k], w, scale=(Y.min(axis=0), Y.max(axis=0)))
        elif Y is not None and not searching:
            # ParEGO: a fresh weight vector per requested run. The spread of a
            # batch comes from the spread of the weights, so the fantasy
            # refitting the single-objective path uses is neither needed nor
            # meaningful here -- a mean imputed under one scalarization says
            # nothing about the next one.
            w = rng.dirichlet(np.ones(Y.shape[1]))
            weights_used.append([float(v) for v in w])
            y_round = _chebyshev_scalarization(Y, w)
            s = _make_surrogate()
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="the fitted GP noise sits on its floor")
                s.fit(X, y_round)
            if no_incumbent:
                incumbent_for_acq = float(np.min(y_round))
            else:
                incumbent_for_acq = float(np.max(y_round if met is None else y_round[met]))

        if strategy == "thompson":
            if Y is None:  # with objectives the scalarized draw above is the score
                scores = direction * draws[k]
        elif searching:
            # Look for a first run that meets the limits. After the first pick the
            # uncertainty of the response keeps the batch from crowding one spot.
            scores = np.ones(len(candidate_rows))
            if k:
                scores = np.asarray(s.predict(candidates_std)[1], dtype=float).ravel()
        else:
            scores = call_acquisition(
                acq_fn,
                s,
                candidates_std,
                direction=1.0 if Y is not None else direction,
                y_best=incumbent_for_acq,
                acq_kwargs=acq_kwargs,
            )
            scores = np.asarray(scores, dtype=float).ravel()
        # A drawn response is signed like UCB, whatever the sign of its values.
        signed = strategy == "thompson"
        if p_feasible is not None:
            scores = _apply_feasibility(acq_fn, scores, p_feasible, response_scale=signed)
        if p_limit is not None:
            # As for P(feasible): by which acquisition is used, never by the sign
            # of this round's scores (that made the pick depend on an arbitrary
            # offset of the response), and a run more likely to break a limit
            # than to meet it is proposed only when no other is left.
            if not allowed.any():
                scores = p_limit
            else:
                likely_met = p_limit >= 0.5
                if not signed and (searching or _is_nonnegative_acquisition(acq_fn)):
                    scores = np.where(p_limit > 0, scores, 0.0) * p_limit
                    if not likely_met[available & now].any():
                        likely_met = np.ones(len(scores), dtype=bool)
                scores = np.where(likely_met, scores, -np.inf)
        # Choose among the rows not yet picked, rather than masking with -inf: the
        # feasibility screen may already have put every remaining score at -inf.
        open_idx = np.flatnonzero(available & now)
        if allowed is not None and allowed[open_idx].any():
            open_idx = open_idx[allowed[open_idx]]
        rank = scores
        if p_feasible is not None and not np.isfinite(scores[open_idx]).any():
            # Every remaining candidate is more likely to fail than not: take
            # the one most likely to work rather than an arbitrary first row.
            rank = p_feasible
        elif np.unique(scores[open_idx]).size == 1:
            # No run promises an improvement: at least meet the limits, or come close.
            if p_limit is not None:
                rank = p_limit
            elif compiled is not None:
                sense = 1.0 if Y is not None else direction
                rank = sense * np.asarray(s.predict(candidates_std)[0], dtype=float).ravel()
        pick = int(open_idx[np.argmax(rank[open_idx])])
        available[pick] = False
        chosen_idx.append(pick)
        chosen_scores.append(float(scores[pick]))

        if strategy == "thompson":
            continue  # the next draw, not a fantasy, diversifies here
        if Y is not None and not searching:
            continue  # the next weight vector, not a fantasy, diversifies here

        if k == n_picks - 1:
            break  # no pick left to diversify from the last one
        # Mean-imputation: pretend the chosen point's response is the
        # surrogate's mean. Re-fit so the next pick sees lower
        # uncertainty there and diversifies.
        mu_pick, _ = s.predict(candidates_std[pick : pick + 1])
        X_fantasy = np.vstack([X_fantasy, candidates_std[pick : pick + 1]])
        y_fantasy = np.concatenate([y_fantasy, mu_pick])
        likely = p_limit is None or p_limit[pick] >= 0.5
        if likely and direction * float(mu_pick[0]) > direction * incumbent_for_acq:
            incumbent_for_acq = float(mu_pick[0])
        s = _make_surrogate()
        # The fantasy points are noiseless by construction, so a noise estimate
        # on its floor says nothing here; the real fit above already warned.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="the fitted GP noise sits on its floor")
            s.fit(X_fantasy, y_fantasy)

    next_designs = [dict(candidate_rows[i]) for i in chosen_idx]
    batch_idx = wb.next_batch_index()
    new_run_ids = wb.append_runs(batch_idx, next_designs)
    wb.log(
        "optimize",
        {
            "criterion": crit.value,
            "acquisition": acquisition if isinstance(acquisition, str) else acq_fn.__name__,
            "batch_size": len(next_designs),
            "batch_strategy": strategy,
            "n_completed": len(completed),
            "surrogate_mode": getattr(s, "mode", None),
            **({"constraints": [str(c) for c in rules]} if rules else {}),
        },
    )
    wb.save()

    return OptimizationRoundResult(
        next_designs=next_designs,
        new_run_ids=new_run_ids,
        incumbent_x=incumbent_x,
        incumbent_y=incumbent_y,
        acquisition_scores=chosen_scores,
        surrogate_mode=getattr(s, "mode", None),
        n_completed=len(completed),
        workbook_path=str(wb.path),
        feasibility=None if p_feasible is None else [float(p_feasible[i]) for i in chosen_idx],
        limit_probability=None if p_limit is None else [float(p_limit[i]) for i in chosen_idx],
        pareto_front=pareto_front,
        scalarization_weights=weights_used,
        batch_strategy=strategy,
    )


# ──────────────────────────────────────────────────────────────────
# Candidate sampling
# ──────────────────────────────────────────────────────────────────


def _sample_candidates(
    bounds: np.ndarray, n: int, sampler: str, rng: np.random.Generator
) -> np.ndarray:
    """Draw ``n`` points uniformly in the box defined by ``bounds``."""
    d = bounds.shape[0]
    lo = bounds[:, 0]
    hi = bounds[:, 1]
    if sampler == "uniform":
        u = rng.uniform(size=(n, d))
    elif sampler == "sobol":
        try:
            from scipy.stats import qmc

            m = int(math.ceil(math.log2(max(n, 2))))
            engine = qmc.Sobol(d=d, scramble=True, seed=int(rng.integers(0, 2**31 - 1)))
            u = engine.random_base2(m=m)[:n]
        except ImportError:
            u = rng.uniform(size=(n, d))
    else:
        raise ValueError(f"unknown candidate_sampler {sampler!r}")
    return np.asarray(lo + (hi - lo) * u, dtype=float)


def _as_matrix(pool: Any, names: Sequence[str]) -> np.ndarray:
    """Candidates as an ``(n, d)`` array ordered like ``names``."""
    items = list(pool) if not isinstance(pool, np.ndarray) else pool
    if len(items) and isinstance(items[0], dict):
        return np.array([[float(r[n]) for n in names] for r in items], dtype=float)
    arr = np.atleast_2d(np.asarray(items, dtype=float))
    if arr.size and arr.shape[1] != len(names):
        raise ValueError(f"candidates have {arr.shape[1]} columns; expected {len(names)}")
    return arr


def _apply_feasibility(
    acq_fn: Callable,
    scores: np.ndarray,
    p_feasible: np.ndarray,
    *,
    response_scale: bool = False,
) -> np.ndarray:
    """Fold the probability of feasibility into the acquisition scores.

    Candidates with ``P(feasible) < 0.5`` are dropped for every acquisition.
    The rest are then weighted by *which* acquisition is used, never by the
    sign of this round's scores. Expected improvement and max-variance are
    non-negative by construction and zero for a worthless candidate, so the
    constrained-EI product ``score * P(feasible)`` (Gardner et al. 2014) is
    meaningful for them. A confidence bound, steepest ascent or any custom
    callable is on the scale of the response, so multiplying it by a
    probability would make the pick depend on an arbitrary offset of the
    response (``y`` and ``y + 100`` would get different recommendations);
    those keep their scores. ``response_scale`` says the scores are already on the scale
    of the response whatever the acquisition is, as a Thompson draw is, so that they are
    screened but not weighted.
    """
    if not response_scale and _is_nonnegative_acquisition(acq_fn):
        scores = scores * p_feasible
    return np.where(p_feasible >= 0.5, scores, -np.inf)


def _is_nonnegative_acquisition(acq_fn: Callable) -> bool:
    """Whether ``acq_fn`` is non-negative by construction (EI, max-variance)."""
    from discopt.doe.acquisition import expected_improvement, max_variance

    return acq_fn in (expected_improvement, max_variance)


_INFEASIBLE_MARKS = {"0", "false", "no", "n", "fail", "failed", "infeasible"}


def _feasibility_probability(
    X_ok: np.ndarray, X_fail: np.ndarray, candidates: np.ndarray, seed: int | None
) -> np.ndarray:
    """P(feasible) at the candidates from a GP classifier on feasible vs failed runs."""
    return _success_classifier(X_ok, X_fail, seed)(candidates)


def _is_infeasible_mark(value: Any) -> bool:
    if value is None or value == "":
        return False  # not yet marked
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return float(value) == 0.0
    return str(value).strip().lower() in _INFEASIBLE_MARKS


_ = Surrogate  # ensure protocol import is exported for downstream users


__all__ = [
    "OptimizationCriterion",
    "OptimizationRoundResult",
    "optimize_round",
]
