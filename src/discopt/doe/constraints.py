"""Declarative constraints on the runs of a design.

A constraint here is *data*, not a Python function: a limit on an expression in
the factor names (:class:`Limit`), a limit on a predicted response
(:class:`ResponseLimit`), or a rule that some factors are never used in the same
run (:class:`NotTogether`). One list of them goes to every search that takes
``constraints=``:

>>> from discopt.doe import Limit, NotTogether, ResponseLimit
>>> constraints = [
...     Limit("3*A + 12*B", upper=50),                  # a run may cost at most 50
...     Limit("3*A + 12*B", upper=400, over="batch"),   # and all of them, 400
...     ResponseLimit("viscosity", lower=200, confidence=0.95),
...     NotTogether("A", "B"),                          # never both in one run
... ]

Being data, they can be stored in a workbook (:func:`constraints_to_spec`,
:func:`constraints_from_spec`) and typed as text (:func:`parse_constraint`).

``NotTogether`` is an either/or rule, which a local solver cannot cross:
``A*B == 0`` has no path from "A absent" to "B absent" except through the point
where both are zero. So it is turned into *branches* -- copies of the design box
with the absent factors fixed at zero -- and each search is run on every branch.

Like :mod:`discopt.doe.simplex`, this module needs neither ``discopt.estimate``
nor the FIM machinery, so it imports in a WebAssembly build.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# Largest violation of a Limit that still counts as satisfied, relative to the
# size of the limit (or to the range of the expression over the design box,
# when that is smaller or the limit is zero).
LIMIT_TOL = 1e-6

# A limit this close (same relative units) is reported as active.
_ACTIVE_TOL = 1e-4

Bounds = Mapping[str, tuple[float, float]]


def _check_limits(c: Limit | ResponseLimit, what: str) -> None:
    for side in ("lower", "upper"):
        value = getattr(c, side)
        if value is None:
            continue
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f"{what}: {side}={value} is not finite; use None for an open side")
        object.__setattr__(c, side, value)
    if c.lower is None and c.upper is None:
        raise ValueError(f"{what} needs lower=, upper= or both")
    if c.lower is not None and c.upper is not None and c.lower > c.upper:
        raise ValueError(f"{what}: lower={c.lower:g} is above upper={c.upper:g}")


def _number(value: float) -> str:
    """Short, but still the same number when read back."""
    text = f"{value:g}"
    return text if float(text) == value else repr(float(value))


def _limit_text(quantity: str, lower: float | None, upper: float | None) -> str:
    if lower is not None and lower == upper:
        return f"{quantity} = {_number(upper)}"
    if lower is None:
        return f"{quantity} <= {_number(upper)}"
    if upper is None:
        return f"{quantity} >= {_number(lower)}"
    return f"{_number(lower)} <= {quantity} <= {_number(upper)}"


@dataclass(frozen=True)
class Limit:
    """A limit on a known function of the settings.

    Parameters
    ----------
    expression : str
        Arithmetic in the factor names, e.g. ``"3*A + 12*B"`` or ``"A / B"``,
        parsed by :func:`~discopt.doe.parse_expression` (no ``eval``).
    lower, upper : float, optional
        The limits, in the units of the expression. Give at least one; equal
        values make it an equality (``Limit("x1 + x2 + x3", 1, 1)``).
    name : str, optional
        A label for messages and reports, e.g. ``"cost"``.
    over : {"run", "batch"}, default "run"
        ``"run"`` applies the limit to every run. ``"batch"`` applies it to the
        *total* of the expression over the runs designed together in one call:
        a budget, or a stock of material. Runs already done do not count.

    Notes
    -----
    A run satisfies the limit to a relative tolerance of 1e-6 (``LIMIT_TOL``):
    ``upper=50`` accepts 50.00005. An expression that is undefined at a run
    (``log(A)`` at 0) counts as violated there.
    """

    expression: str
    lower: float | None = None
    upper: float | None = None
    name: str | None = None
    over: str = "run"

    def __post_init__(self) -> None:
        if not isinstance(self.expression, str) or not self.expression.strip():
            raise ValueError("Limit needs an expression in the factor names, e.g. '3*A + 12*B'")
        if self.over not in ("run", "batch"):
            raise ValueError(f"over must be 'run' or 'batch', got {self.over!r}")
        _check_limits(self, f"Limit({self.expression!r})")

    @property
    def is_equality(self) -> bool:
        return self.lower is not None and self.lower == self.upper

    def __str__(self) -> str:
        text = _limit_text(self.expression, self.lower, self.upper)
        if self.over == "batch":
            text += " (total over the batch)"
        return f"{self.name}: {text}" if self.name else text


@dataclass(frozen=True)
class _Share(Limit):
    """What one run may use of a batch-wide limit; reported as that limit."""

    origin: Limit | None = field(default=None)

    def __str__(self) -> str:
        return str(self.origin)


@dataclass(frozen=True)
class ResponseLimit:
    """A limit on a response, as the model predicts it.

    Where the model comes from depends on the search. The model-based searches
    predict with the model they design for; :func:`~discopt.doe.optimize_round`
    fits a surrogate to the measured column of that name. With rival models
    (:func:`~discopt.doe.discriminate_design`) every rival that has the response
    must satisfy the limit.

    Parameters
    ----------
    response : str
        The response's name.
    lower, upper : float, optional
        The limits; at least one.
    confidence : float, optional
        Probability, for each run and each limit, that the *true* mean response
        satisfies it, given how uncertain the parameters (or the surrogate) are.
        ``0.95`` keeps the prediction 1.645 standard errors inside the limit.
        Must be at least 0.5. By default the prediction itself has to satisfy
        the limit, which it then misses about half the time where the limit is
        active.
    name : str, optional
        A label for messages and reports.

    Notes
    -----
    The standard error comes from a linear approximation at the current
    estimates, ``sqrt(J inv(FIM) J')`` with the FIM of the data so far
    (``prior_fim``); :func:`~discopt.doe.robust_optimal_experiment` uses the
    spread over its parameter samples instead. Measurement noise is not part of
    it: a single measured value can still fall outside. ``confidence`` is per
    run: a batch of ten runs, all at the limit, has a higher chance that one of
    them misses.
    """

    response: str
    lower: float | None = None
    upper: float | None = None
    confidence: float | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.response, str) or not self.response.strip():
            raise ValueError("ResponseLimit needs the name of a response")
        what = f"ResponseLimit({self.response!r})"
        _check_limits(self, what)
        if self.lower is not None and self.lower == self.upper:
            raise ValueError(f"{what}: lower and upper must differ")
        if self.confidence is not None:
            confidence = float(self.confidence)
            if not 0.5 <= confidence < 1:
                raise ValueError(
                    f"{what}: confidence must be at least 0.5 and below 1, got {confidence:g}"
                )
            object.__setattr__(self, "confidence", confidence)

    @property
    def is_equality(self) -> bool:
        return False

    @property
    def margin(self) -> float:
        """How many standard errors the prediction must stay inside the limit."""
        if self.confidence is None:
            return 0.0
        from scipy.stats import norm

        return float(norm.ppf(self.confidence))

    def __str__(self) -> str:
        text = _limit_text(self.response, self.lower, self.upper)
        if self.confidence is not None:
            text += f" (confidence {_number(self.confidence)})"
        return f"{self.name}: {text}" if self.name else text


@dataclass(frozen=True, init=False)
class NotTogether:
    """At most one of these factors is present in any run.

    Different runs of a batch may use different ones.

    Parameters
    ----------
    *factors : str
        Two or more factor names. With three or more, still at most *one* is
        present; to forbid only some pairs, give one ``NotTogether`` per pair.
    tol : float, default 0.0
        The largest amount (absolute value, in the factors' units) that counts
        as absent. By default absent means exactly zero. With ``tol=0.1`` a run
        may hold up to 0.1 of a factor that is "absent".
    name : str, optional
        A label for messages and reports.

    Notes
    -----
    A factor can only be absent if its bounds reach zero (or ``tol``). When none
    of the allowed combinations is within the bounds, the search raises.
    """

    factors: tuple[str, ...]
    tol: float
    name: str | None

    def __init__(self, *factors: str, tol: float = 0.0, name: str | None = None) -> None:
        if not all(isinstance(f, str) for f in factors):
            raise TypeError("NotTogether takes factor names: NotTogether('A', 'B')")
        if len(set(factors)) != len(factors) or len(factors) < 2:
            raise ValueError(f"NotTogether needs two or more different factors, got {factors}")
        tol = float(tol)
        if not (np.isfinite(tol) and tol >= 0):
            raise ValueError(f"tol must be finite and >= 0, got {tol}")
        object.__setattr__(self, "factors", tuple(factors))
        object.__setattr__(self, "tol", tol)
        object.__setattr__(self, "name", name)

    def is_absent(self, value: Any) -> Any:
        """Whether an amount (or an array of them) counts as absent."""
        # The factor allows for the round-off of a value computed to sit at tol.
        return np.abs(value) <= self.tol * (1 + 1e-9)

    def __str__(self) -> str:
        text = f"not together: {', '.join(self.factors)}"
        if self.tol:
            text += f" (absent: up to {_number(self.tol)})"
        return f"{self.name}: {text}" if self.name else text


Constraint = Limit | ResponseLimit | NotTogether


def prior_covariance(prior_fim: np.ndarray | None) -> np.ndarray:
    """Parameter covariance of the data so far, for a ResponseLimit with ``confidence``."""
    if prior_fim is None:
        raise ValueError(
            "a ResponseLimit with confidence needs the parameter uncertainty: pass prior_fim, "
            "the Fisher information of the data so far (e.g. EstimationResult.fim)"
        )
    fim = np.asarray(prior_fim, dtype=float)
    # Judged after scaling to unit diagonal, so that units do not decide.
    d = np.sqrt(np.clip(np.diag(fim), 0.0, None))
    if np.all(d > 0):
        scaled = fim / np.outer(d, d)
        if np.linalg.eigvalsh(scaled)[0] > 1e-12:
            return np.linalg.inv(scaled) / np.outer(d, d)
    raise ValueError(
        "a ResponseLimit with confidence needs every parameter to be estimable from the data so "
        "far, and prior_fim is singular; leave out confidence until it is not"
    )


class ResponsePredictor:
    """Predicted responses of one run, for :class:`ResponseLimit`; remembers its answers.

    ``evaluate(design, need_std)`` returns one ``{response: (mean, std)}`` per
    model. A limit has to hold for every model that has the response.
    """

    # Points drawn to look for a run that satisfies the limits. A prediction
    # may solve a model, where an expression costs nothing.
    n_probe = 64

    def __init__(
        self,
        responses: Sequence[str],
        evaluate: Callable[[dict[str, float], bool], Sequence[Mapping[str, tuple[float, float]]]],
    ) -> None:
        self.responses = list(responses)
        self._evaluate = evaluate
        self._seen: dict[tuple, Any] = {}

    def predict(
        self, X: np.ndarray, names: Sequence[str], response: str, need_std: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard error, each ``(n_models, n_rows)``."""
        rows = []
        for x in np.asarray(X, dtype=float):
            key = (need_std, x.tobytes())
            if key not in self._seen:
                if len(self._seen) > 20000:
                    self._seen.clear()
                design = {n: float(v) for n, v in zip(names, x)}
                self._seen[key] = self._evaluate(design, need_std)
            rows.append([m[response] for m in self._seen[key] if response in m])
        out = np.array(rows, dtype=float).reshape(len(rows), -1, 2)
        return out[:, :, 0].T, out[:, :, 1].T


def _response_function(
    limit: ResponseLimit, names: Sequence[str], predictor: ResponsePredictor | None, sign: float
) -> Callable[[np.ndarray], np.ndarray]:
    """The prediction moved towards the limit by the margin: up for an upper limit."""
    if predictor is None:
        raise ValueError(
            f"constraint {str(limit)!r}: this search has no model that predicts a response; "
            "use Limit for a function of the settings"
        )
    if limit.response not in predictor.responses:
        raise ValueError(
            f"constraint {str(limit)!r}: unknown response {limit.response!r}; the responses "
            f"are {predictor.responses}"
        )
    margin, need_std = limit.margin, limit.confidence is not None

    def evaluate(X: np.ndarray) -> np.ndarray:
        if not len(X):
            return np.zeros(0)
        mean, std = predictor.predict(X, names, limit.response, need_std)
        values = mean - sign * margin * std if need_std else mean
        # The worst model decides; NaN from any of them propagates.
        return values.min(axis=0) if sign > 0 else values.max(axis=0)

    return evaluate


class _Residual:
    """One side of a :class:`Limit`, scaled: ``>= 0`` when satisfied (``== 0`` for an equality)."""

    def __init__(
        self, function: Callable[[np.ndarray], np.ndarray], names: Sequence[str], limit: float
    ) -> None:
        self.function, self.names, self.limit = function, list(names), limit
        self.sign = 1.0
        self.scale = 1.0

    def values(self, X: np.ndarray) -> np.ndarray:
        r = self.sign * (self.function(X) - self.limit) / self.scale
        # Undefined is violated. Left as NaN, every comparison with it is False
        # and "not violated" would pass for "satisfied".
        return np.where(np.isfinite(r), r, -1.0)

    def __call__(self, design: Mapping[str, float]) -> float:
        return float(self.values(np.array([[float(design[n]) for n in self.names]]))[0])


def _expression_function(limit: Limit, names: Sequence[str]) -> Callable[[np.ndarray], np.ndarray]:
    """``f(X)`` for rows ``X`` ordered like ``names``."""
    import sympy as sp

    from discopt.doe.symbolic import ModelSyntaxError, parse_expression

    try:
        expr = parse_expression(limit.expression, list(names))
    except ModelSyntaxError as e:
        raise ValueError(f"constraint {str(limit)!r}: {e}") from e
    if not expr.free_symbols:
        raise ValueError(f"constraint {str(limit)!r} does not depend on any factor")
    f = sp.lambdify([sp.Symbol(n, real=True) for n in names], expr, ["scipy", "numpy"])

    def evaluate(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        with np.errstate(all="ignore"):
            out = np.asarray(f(*X.T))
        if np.iscomplexobj(out):
            out = np.where(np.abs(out.imag) > 0, np.nan, out.real)
        return np.broadcast_to(np.asarray(out, dtype=float), (len(X),))

    return evaluate


class CompiledConstraints:
    """Constraints bound to one design box; built by :func:`compile_constraints`.

    Attributes
    ----------
    constraints : list
        The :class:`Limit` and :class:`NotTogether` objects.
    equality, inequality : list of callable
        The limits as scaled ``g(design) == 0`` and ``h(design) >= 0``.
    branches : list of dict
        Design boxes that together cover the runs ``NotTogether`` allows. Boxes
        in which no run satisfies the limits are left out.
    witnesses : list of dict
        One run per branch that satisfies everything.
    batch_limits : list of Limit
        The limits on a total over the batch. While searching for one run they
        take part as its share of what is left (see :meth:`next_run`).
    """

    def __init__(
        self,
        constraints: Sequence[Constraint],
        design_bounds: Bounds,
        *,
        require_feasible: bool = True,
        n_runs: int = 1,
        predictor: ResponsePredictor | None = None,
    ) -> None:
        self._given = list(constraints)
        self.predictor = predictor
        self.n_runs = int(n_runs)
        self._require_feasible = require_feasible
        self.batch_limits = [
            c for c in self._given if isinstance(c, Limit) and c.over == "batch" and _is_whole(c)
        ]
        self.constraints = [
            _share(c, 0.0, n_runs) if c in self.batch_limits else c for c in constraints
        ]
        self.names = list(design_bounds)
        self.bounds = {n: (float(lo), float(hi)) for n, (lo, hi) in design_bounds.items()}
        self._limits: dict[int, list[_Residual]] = {}
        box = self._box(self.bounds)
        slow = any(isinstance(c, ResponseLimit) for c in self.constraints)
        self._n_probe = getattr(predictor, "n_probe", 512) if slow else 512
        probe = np.vstack([_uniform(box, self._n_probe, np.random.default_rng(0)), box.T])
        for i, c in enumerate(self.constraints):
            if isinstance(c, NotTogether):
                unknown = [f for f in c.factors if f not in self.bounds]
                if unknown:
                    raise ValueError(
                        f"constraint {str(c)!r}: {unknown} not among the design inputs {self.names}"
                    )
            elif isinstance(c, (Limit, ResponseLimit)):
                self._limits[i] = self._residuals(c, probe)
            else:
                raise TypeError(
                    "constraints must be Limit, ResponseLimit or NotTogether objects, got "
                    f"{type(c).__name__}; functions go in equality_constraints / "
                    "inequality_constraints"
                )
        equal = [i for i in self._limits if self.constraints[i].is_equality]
        self.equality = [r for i in equal for r in self._limits[i]]
        self.inequality = [r for i in self._limits if i not in equal for r in self._limits[i]]

        everything = range(len(self.constraints))
        self.branches: list[dict[str, tuple[float, float]]] = []
        self.witnesses: list[dict[str, float]] = []
        if not require_feasible:
            self.branches = self._boxes(everything)
            return
        for branch, witness in self._feasible_boxes(everything):
            self.branches.append(branch)
            self.witnesses.append(witness)
        if not self.branches:
            self._raise_conflict()

    # -- construction ---------------------------------------------------------

    def _residuals(self, limit: Limit | ResponseLimit, probe: np.ndarray) -> list[_Residual]:
        expression = _expression_function(limit, self.names) if isinstance(limit, Limit) else None

        def side(value: float, sign: float) -> _Residual:
            if isinstance(limit, ResponseLimit):
                function = _response_function(limit, self.names, self.predictor, sign)
            else:
                function = expression
            r = _Residual(function, self.names, value)
            r.sign = sign
            values = function(probe)
            values = values[np.isfinite(values)]
            spread = float(np.ptp(values)) if len(values) else 0.0
            # So that one tolerance suits a limit of 1e-7 mol/L and one of 1e5
            # Pa. The spread alone will not do: over a wide box it can be far
            # larger than the limit, and would let the limit be missed by miles.
            # What a batch limit has left can be next to nothing; its size is that
            # of the whole limit.
            size = value
            if isinstance(limit, _Share):
                size = (limit.origin.lower if sign > 0 else limit.origin.upper) or 0.0
                size /= self.n_runs
            sizes = [s for s in (spread, abs(size)) if s > 0]
            r.scale = min(sizes) if sizes else 1.0
            return r

        if limit.is_equality:
            return [side(float(limit.upper), 1.0)]  # type: ignore[arg-type]
        out = []
        if limit.lower is not None:
            out.append(side(limit.lower, 1.0))
        if limit.upper is not None:
            out.append(side(limit.upper, -1.0))
        return out

    def _box(self, bounds: Bounds) -> np.ndarray:
        return np.array([bounds[n] for n in self.names], dtype=float).reshape(-1, 2)

    def _boxes(self, which: Sequence[int]) -> list[dict[str, tuple[float, float]]]:
        """The design box split by the ``NotTogether`` rules among ``which``."""
        # Each choice maps the absent factors to the largest amount allowed.
        choices: list[dict[str, float]] = [{}]
        for i in which:
            rule = self.constraints[i]
            if not isinstance(rule, NotTogether):
                continue
            grown = []
            for choice in choices:
                for present in rule.factors:
                    new = dict(choice)
                    for f in rule.factors:
                        if f != present:
                            new[f] = min(new.get(f, np.inf), rule.tol)
                    if new not in grown and self._can_be_absent(new):
                        grown.append(new)
            # Drop a choice contained in a less restrictive one: with "A or B"
            # and "B or C", "A and B absent" adds nothing to "B absent".
            choices = [
                a
                for a in grown
                if not any(
                    b is not a and all(a.get(f, np.inf) <= t for f, t in b.items()) for b in grown
                )
            ]
        return [
            {n: self._limited(n, c[n]) if n in c else self.bounds[n] for n in self.names}
            for c in choices
        ]

    def _limited(self, name: str, tol: float) -> tuple[float, float]:
        lo, hi = self.bounds[name]
        return max(lo, -tol) + 0.0, min(hi, tol) + 0.0  # + 0.0 turns -0.0 into 0.0

    def _can_be_absent(self, choice: Mapping[str, float]) -> bool:
        return all(lo <= hi for lo, hi in (self._limited(n, t) for n, t in choice.items()))

    def _feasible_boxes(
        self, which: Sequence[int]
    ) -> list[tuple[dict[str, tuple[float, float]], dict[str, float]]]:
        found = []
        for box in self._boxes(which):
            witness = self._find_run(box, which)
            if witness is not None:
                found.append((box, witness))
        return found

    def _find_run(self, bounds: Bounds, which: Sequence[int]) -> dict[str, float] | None:
        """A run in ``bounds`` that satisfies the limits among ``which``, or None."""
        eq = [r for i in which if i in self._limits for r in self._limits[i] if self._is_eq(i)]
        ineq = [
            r for i in which if i in self._limits for r in self._limits[i] if not self._is_eq(i)
        ]
        box = self._box(bounds)
        draws = _uniform(box, self._n_probe, np.random.default_rng(0))
        X = np.vstack([box.mean(axis=1), box.T, draws])
        slack = np.full(len(X), np.inf)
        for r in ineq:
            slack = np.minimum(slack, r.values(X))
        for r in eq:
            slack = np.minimum(slack, -np.abs(r.values(X)))
        if not eq and np.max(slack) >= 0:
            return self._run(X[int(np.argmax(slack))])
        for i in np.argsort(-slack, kind="stable")[:8]:
            x = _nearest(X[i], box, eq, ineq)
            if x is not None:
                return self._run(x)
        return None

    def _is_eq(self, i: int) -> bool:
        return self.constraints[i].is_equality

    def _run(self, x: np.ndarray) -> dict[str, float]:
        return {n: float(v) for n, v in zip(self.names, x)}

    def _raise_conflict(self) -> None:
        # Drop each constraint whose removal leaves the rest infeasible; what
        # remains conflicts, and would not without any one of them.
        core = list(range(len(self.constraints)))
        for i in list(core):
            rest = [j for j in core if j != i]
            if not self._feasible_boxes(rest):
                core = rest
        labels = "; ".join(str(self.constraints[i]) for i in core)
        ranges = ", ".join(f"{n} in [{lo:g}, {hi:g}]" for n, (lo, hi) in self.bounds.items())
        if len(core) == 1:
            message = f"no run within the design bounds satisfies the constraint [{labels}]"
        else:
            message = f"no run within the design bounds satisfies these together: [{labels}]"
        message += f" (bounds: {ranges})."
        if any(isinstance(self.constraints[i], _Share) for i in core):
            message += " The batch limit was divided evenly over the runs."
        if any(isinstance(self.constraints[i], NotTogether) for i in core):
            message += (
                " A factor counts as absent only at zero (or within tol), so its bounds must "
                "reach that."
            )
        raise ValueError(message)

    # -- use ------------------------------------------------------------------

    def mask(self, X: np.ndarray) -> np.ndarray:
        """Which rows (ordered like ``names``) satisfy every constraint."""
        X = np.asarray(X, dtype=float).reshape(-1, len(self.names))
        ok = np.ones(len(X), dtype=bool)
        # Predictions last, and only for the rows that are still in.
        order = sorted(
            range(len(self.constraints)),
            key=lambda i: isinstance(self.constraints[i], ResponseLimit),
        )
        for i in order:
            left = np.flatnonzero(ok)
            if len(left):
                ok[left] = self._mask_one(i, X[left])
        return ok

    def _mask_one(self, i: int, X: np.ndarray) -> np.ndarray:
        c = self.constraints[i]
        if isinstance(c, NotTogether):
            columns = [self.names.index(f) for f in c.factors]
            return np.sum(~c.is_absent(X[:, columns]), axis=1) <= 1
        ok = np.ones(len(X), dtype=bool)
        for r in self._limits[i]:
            v = r.values(X)
            ok &= np.abs(v) <= LIMIT_TOL if self._is_eq(i) else v >= -LIMIT_TOL
        return ok

    def violated(self, X: np.ndarray) -> list[str]:
        """The constraints broken by at least one row of ``X``."""
        X = np.asarray(X, dtype=float).reshape(-1, len(self.names))
        return [str(c) for i, c in enumerate(self.constraints) if not self._mask_one(i, X).all()]

    def active(self, design: Mapping[str, float]) -> list[str]:
        """The constraints that restrict this run: limits reached, factors left out."""
        out = []
        for i, c in enumerate(self.constraints):
            if isinstance(c, _Share) and self.n_runs > 1:
                continue  # an even share is where the search starts, not a limit on the run
            if isinstance(c, NotTogether):
                absent = [f for f in c.factors if c.is_absent(design[f])]
                out.append(f"{c}; absent here: {', '.join(absent)}")
            elif any(abs(r(design)) <= _ACTIVE_TOL for r in self._limits[i]):
                out.append(str(c))
        return out

    # -- limits on a total over the batch ---------------------------------------

    def next_run(self, previous: Sequence[Mapping[str, float]], n_left: int) -> CompiledConstraints:
        """The constraints for one more run, with ``n_left`` (it included) still to choose.

        The run may use ``1/n_left`` of what ``previous`` leaves of each batch
        limit. What a run does not use passes to the later ones, and every later
        share is at least as large as this one, so the batch can always be
        completed.
        """
        if not self.batch_limits:
            return self
        X = self._rows(previous)
        constraints = [
            _share(c, float(np.sum(self._total_function(c)(X))), n_left)
            if c in self.batch_limits
            else c
            for c in self._given
        ]
        return CompiledConstraints(constraints, self.bounds, predictor=self.predictor)

    def per_run(self) -> CompiledConstraints:
        """These constraints without the batch limits."""
        if not self.batch_limits:
            return self
        rest = [c for c in self._given if c not in self.batch_limits]
        return CompiledConstraints(
            rest, self.bounds, require_feasible=self._require_feasible, predictor=self.predictor
        )

    def _rows(self, designs: Sequence[Mapping[str, float]]) -> np.ndarray:
        return np.array([[float(d[n]) for n in self.names] for d in designs]).reshape(
            -1, len(self.names)
        )

    def _total_function(self, limit: Limit) -> Callable[[np.ndarray], np.ndarray]:
        return self._limits[self._given.index(limit)][0].function

    def batch_residuals(self) -> list[tuple[str, Callable[[Sequence[Mapping[str, float]]], float]]]:
        """``("eq" | "ineq", g(designs))`` on whole batches, scaled like the run limits."""
        out = []
        for c in self.batch_limits:
            function = self._total_function(c)
            for r in self._limits[self._given.index(c)]:
                # r.limit is one run's share, so this is the limit on the total.
                total, scale = r.limit * self.n_runs, r.scale * self.n_runs

                def g(designs, function=function, sign=r.sign, total=total, scale=scale):
                    value = sign * (float(np.sum(function(self._rows(designs)))) - total) / scale
                    return value if np.isfinite(value) else -1.0

                out.append(("eq" if c.is_equality else "ineq", g))
        return out

    def batch_totals(self) -> list[tuple[Callable[[np.ndarray], np.ndarray], Limit]]:
        """``(value of each row, limit)`` for every batch limit."""
        return [(self._total_function(c), c) for c in self.batch_limits]

    def batch_ok(self, designs: Sequence[Mapping[str, float]], tol: float = LIMIT_TOL) -> bool:
        """Whether a complete batch satisfies the batch limits."""
        return all(
            abs(g(designs)) <= tol if kind == "eq" else g(designs) >= -tol
            for kind, g in self.batch_residuals()
        )

    def batch_report(self, designs: Sequence[Mapping[str, float]]) -> list[str]:
        """One line per batch limit: the limit and the total reached."""
        X = self._rows(designs)
        return [
            f"{c}; total {float(np.sum(self._total_function(c)(X))):.6g}" for c in self.batch_limits
        ]

    def branch_of(self, design: Mapping[str, float]) -> int:
        """Index of the first branch that holds ``design``."""
        for k, box in enumerate(self.branches):
            if all(lo - 1e-9 <= design[n] <= hi + 1e-9 for n, (lo, hi) in box.items()):
                return k
        return 0

    def sample(self, n: int, draw: Callable[[np.ndarray, int], np.ndarray]) -> np.ndarray:
        """About ``n`` distinct runs that satisfy the constraints, shared over the branches.

        ``draw(box, k)`` returns ``k`` points in an ``(d, 2)`` array of bounds.
        Points that break a limit are redrawn; points off an equality are moved
        to the nearest run that satisfies it.
        """
        quota = max(1, -(-int(n) // len(self.branches)))
        X = np.vstack([self.sample_branch(k, quota, draw) for k in range(len(self.branches))])
        _, first = np.unique(X, axis=0, return_index=True)
        return X[np.sort(first)]

    def sample_branch(
        self, branch: int, n: int, draw: Callable[[np.ndarray, int], np.ndarray]
    ) -> np.ndarray:
        """At most ``n`` runs of one branch, drawn as in :meth:`sample`."""
        box = self._box(self.branches[branch])
        kept = np.zeros((0, len(self.names)))
        if self.equality:
            # A solve per point, so a smaller pool than rejection gives.
            moved = [
                _nearest(x, box, self.equality, self.inequality) for x in draw(box, min(n, 256))
            ]
            kept = np.array([x for x in moved if x is not None]).reshape(-1, len(self.names))
        else:
            for factor in (1, 4, 16, 64) if self._n_probe >= 512 else (1, 4):
                X = draw(box, n * factor)
                kept = np.vstack([kept, X[self.mask(X)]])
                if len(kept) >= n:
                    break
        if not len(kept) and self.witnesses:
            kept = np.array([[self.witnesses[branch][name] for name in self.names]])
        return kept[:n]

    def nearest(self, branch: int, x: np.ndarray) -> np.ndarray | None:
        """The run of a branch nearest ``x`` that satisfies the limits, if one is found."""
        return _nearest(x, self._box(self.branches[branch]), self.equality, self.inequality)


def _is_whole(c: Limit) -> bool:
    return not isinstance(c, _Share)


def _share(limit: Limit, used: float, n_left: int) -> _Share:
    """The limit on one of ``n_left`` runs when ``used`` of the total is spent."""

    def part(value: float | None) -> float | None:
        return None if value is None else (value - used) / n_left

    return _Share(limit.expression, part(limit.lower), part(limit.upper), origin=limit)


def _uniform(box: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(box[:, 0], box[:, 1], size=(n, len(box)))


def _nearest(
    x0: np.ndarray, box: np.ndarray, eq: Sequence[_Residual], ineq: Sequence[_Residual]
) -> np.ndarray | None:
    """The run nearest ``x0`` that satisfies the limits, or None if none was found."""
    from scipy.optimize import minimize

    lo, span = box[:, 0], box[:, 1] - box[:, 0]
    if not np.any(span > 0):
        x = lo.copy()
    else:
        unit = np.where(span > 0, span, 1.0)
        z0 = (np.asarray(x0, dtype=float) - lo) / unit

        def to_x(z: np.ndarray) -> np.ndarray:
            return np.clip(lo + np.clip(z, 0.0, 1.0) * span, box[:, 0], box[:, 1])

        def as_constraint(kind: str, r: _Residual) -> dict[str, Any]:
            return {"type": kind, "fun": lambda z: float(r.values(to_x(z)[None, :])[0])}

        try:
            res = minimize(
                lambda z: float(np.sum((z - z0) ** 2)),
                z0,
                jac=lambda z: 2.0 * (z - z0),
                method="SLSQP",
                bounds=[(0.0, 1.0)] * len(z0),
                constraints=[as_constraint("eq", r) for r in eq]
                + [as_constraint("ineq", r) for r in ineq],
                options={"ftol": 1e-10, "maxiter": 200},
            )
        except Exception:  # noqa: BLE001 - no run found from this start
            return None
        x = to_x(np.asarray(res.x))
    row = x[None, :]
    if any(abs(r.values(row)[0]) > LIMIT_TOL for r in eq):
        return None
    if any(r.values(row)[0] < -LIMIT_TOL for r in ineq):
        return None
    return x


def compile_constraints(
    constraints: Constraint | Sequence[Constraint] | CompiledConstraints | None,
    design_bounds: Bounds,
    *,
    require_feasible: bool = True,
    n_runs: int = 1,
    predictor: ResponsePredictor | None = None,
) -> CompiledConstraints | None:
    """Check ``constraints`` against a design box and prepare them for a search.

    Returns None when there are none. Raises ``ValueError`` naming the
    constraints that conflict when no run in the box satisfies them all (unless
    ``require_feasible`` is False). ``n_runs`` is the size of the batch being
    designed, for the batch limits; ``predictor`` serves the response limits.
    """
    if constraints is None:
        return None
    if isinstance(constraints, CompiledConstraints):
        same = {n: (float(lo), float(hi)) for n, (lo, hi) in design_bounds.items()}
        if constraints.bounds == same:
            return constraints
        predictor = constraints.predictor
        n_runs = constraints.n_runs
        constraints = constraints._given
    constraints = as_list(constraints)
    if not constraints:
        return None
    return CompiledConstraints(
        constraints,
        design_bounds,
        require_feasible=require_feasible,
        n_runs=n_runs,
        predictor=predictor,
    )


def as_list(constraints: Any) -> list[Constraint]:
    """``constraints`` as a list: None is empty, and one constraint may stand alone."""
    if constraints is None:
        return []
    if isinstance(constraints, (Limit, ResponseLimit, NotTogether)):
        return [constraints]
    if isinstance(constraints, CompiledConstraints):
        return list(constraints._given)
    return list(constraints)


def has_response_limit(constraints: Any) -> bool:
    """Whether any of ``constraints`` needs a prediction."""
    return any(isinstance(c, ResponseLimit) for c in as_list(constraints))


# -- as data and as text ------------------------------------------------------


def constraints_to_spec(
    constraints: Constraint | Sequence[Constraint] | None,
) -> list[dict[str, Any]]:
    """Constraints as a list of plain dicts, which JSON can store."""
    out = []
    for c in as_list(constraints):
        if isinstance(c, Limit):
            item = {"kind": "limit", "expression": c.expression, "over": c.over}
            item |= {"lower": c.lower, "upper": c.upper, "name": c.name}
        elif isinstance(c, ResponseLimit):
            item = {"kind": "response", "response": c.response, "confidence": c.confidence}
            item |= {"lower": c.lower, "upper": c.upper, "name": c.name}
        elif isinstance(c, NotTogether):
            item = {"kind": "not_together", "factors": list(c.factors), "tol": c.tol}
            item["name"] = c.name
        else:
            raise TypeError(f"not a constraint: {c!r}")
        out.append({k: v for k, v in item.items() if v is not None})
    return out


_SPEC_KEYS = {
    "limit": {"expression", "lower", "upper", "name", "over"},
    "response": {"response", "lower", "upper", "confidence", "name"},
    "not_together": {"factors", "tol", "name"},
}


def lost_parameters_message(
    sensitivities: np.ndarray, names: Sequence[str], constraints: Sequence[Any]
) -> str | None:
    """Say which parameters the runs allowed by the constraints cannot estimate.

    Two factors that are never together leave their interaction unknown, however
    many runs there are. ``sensitivities`` has a row per run and a column per
    parameter. ``None`` when all can be estimated, or when there are fewer runs than
    parameters, which is a different problem.
    """
    J = np.asarray(sensitivities, dtype=float)
    if not constraints or J.ndim != 2 or J.shape[0] < J.shape[1] or not np.all(np.isfinite(J)):
        return None
    norms = np.linalg.norm(J, axis=0)
    _, s, vt = np.linalg.svd(J / np.where(norms > 0, norms, 1.0), full_matrices=False)
    null = vt[s <= 1e-9 * max(s[0], 1e-300)]
    if not len(null):
        return None
    involved = [n for n, w in zip(names, np.abs(null).max(axis=0)) if w > 0.1]
    return (
        f"these runs cannot estimate {', '.join(involved)}: the constraints leave no runs "
        "that would tell. Use a model without the term, or relax a constraint "
        "(two factors that are never together have no measurable interaction)."
    )


def rename_in_spec(
    spec: Sequence[Mapping[str, Any]], names: Mapping[str, str]
) -> list[dict[str, Any]]:
    """A description from :func:`constraints_to_spec` with factors and responses renamed."""

    def rename(value: Any) -> Any:
        if isinstance(value, str):
            # All at once, so that swapping two names works.
            return re.sub(r"(?<![\w.])[^\W\d]\w*", lambda m: names.get(m.group(), m.group()), value)
        return [names.get(v, v) for v in value]

    fields = ("expression", "response", "factors")
    return [{k: rename(v) if k in fields else v for k, v in c.items()} for c in spec]


def constraints_from_spec(spec: Sequence[Mapping[str, Any]] | None) -> list[Constraint]:
    """The constraints described by :func:`constraints_to_spec`.

    Raises ``ValueError`` for an unknown kind or key, or a value the constraint
    refuses.
    """
    out: list[Constraint] = []
    for item in spec or []:
        if not isinstance(item, Mapping) or item.get("kind") not in _SPEC_KEYS:
            raise ValueError(f"not a constraint description: {item!r}; kinds: {list(_SPEC_KEYS)}")
        kind = item["kind"]
        kwargs = {str(k): v for k, v in item.items() if k != "kind"}
        unknown = sorted(set(kwargs) - _SPEC_KEYS[kind])
        if unknown:
            raise ValueError(f"unknown key(s) {unknown} in a {kind!r} constraint")
        try:
            if kind == "limit":
                out.append(Limit(**kwargs))
            elif kind == "response":
                out.append(ResponseLimit(**kwargs))
            else:
                out.append(NotTogether(*kwargs.pop("factors", ()), **kwargs))
        except TypeError as e:
            raise ValueError(f"constraint {item!r}: {e}") from e
    return out


_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_NOTE = re.compile(r"\s*\(\s*([^()]*?)\s*\)\s*$")


def parse_constraint(
    text: str, responses: Sequence[str] = (), factors: Sequence[str] = ()
) -> Constraint:
    """Read one constraint as a person would type it.

    ===================================================  ======================
    ``3*A + 12*B <= 50``                                 :class:`Limit`
    ``cost: 10 <= 3*A + 12*B <= 50``                     with a name
    ``3*A + 12*B <= 400 (batch)``                        total over the batch
    ``viscosity >= 200 (confidence 0.95)``               :class:`ResponseLimit`
    ``not together: A, B``                               :class:`NotTogether`
    ``not together: A, B (absent: up to 0.1)``           with ``tol=0.1``
    ===================================================  ======================

    A name on its own is a response when ``responses`` has it, or when a
    confidence is given; a name that is also in ``factors`` is a factor. The
    text ``str()`` gives for a constraint reads back as that constraint.
    """
    raw = " ".join(str(text).split())
    body, over, confidence, tol = raw, "run", None, 0.0
    note = _NOTE.search(body)
    if note:
        words = note.group(1).lower()
        conf = re.fullmatch(rf"confidence:?\s*({_NUMBER})\s*(%?)", words)
        absent = re.fullmatch(rf"(?:absent:?\s*(?:up to\s*)?|tol\s*=?\s*)({_NUMBER})", words)
        if words in ("batch", "over batch", "over the batch", "total over the batch"):
            over = "batch"
        elif words in ("run", "each run", "per run"):
            pass
        elif conf:
            confidence = float(conf.group(1)) / (100.0 if conf.group(2) else 1.0)
        elif absent:
            tol = float(absent.group(1))
        else:
            note = None  # parentheses of the expression
        if note:
            body = body[: note.start()].strip()

    name = None
    named = re.match(r"^([^:<>=]+?)\s*:\s*(.+)$", body)
    if named and named.group(1).lower() != "not together":
        name, body = named.group(1), named.group(2)

    try:
        rule = re.match(r"^not together\s*:?\s*(.+)$", body, flags=re.IGNORECASE)
        if rule:
            if over == "batch" or confidence is not None:
                raise ValueError("a 'not together' rule takes no batch or confidence note")
            members = [f for f in re.split(r"\s*,\s*|\s+and\s+", rule.group(1)) if f]
            return NotTogether(*members, tol=tol, name=name)
        if tol:
            raise ValueError("only a 'not together' rule takes an amount that counts as absent")
        quantity, lower, upper = _read_limits(body)
        is_response = quantity in responses and quantity not in factors
        if is_response or (confidence is not None and quantity not in factors):
            if over == "batch":
                raise ValueError("a limit on a response applies to each run, not to the batch")
            return ResponseLimit(quantity, lower, upper, confidence=confidence, name=name)
        if confidence is not None:
            raise ValueError(f"{quantity!r} is a factor; a confidence needs a response")
        return Limit(quantity, lower, upper, name=name, over=over)
    except ValueError as e:
        raise ValueError(f"cannot read the constraint {raw!r}: {e}") from None


def _read_limits(body: str) -> tuple[str, float | None, float | None]:
    """``quantity, lower, upper`` of ``a <= quantity <= b`` and its shorter forms."""
    parts = re.split(r"(<=|>=|==|=|<|>)", body)
    pieces, signs = [p.strip() for p in parts[::2]], [p[0] for p in parts[1::2]]
    numeric = [bool(re.fullmatch(_NUMBER, p)) for p in pieces]
    if "" in pieces or len(pieces) not in (2, 3):
        raise ValueError("write 'expression <= number', 'expression >= number' or 'a <= x <= b'")
    if len(pieces) == 3:
        if numeric != [True, False, True] or signs not in (["<", "<"], [">", ">"]):
            raise ValueError("a two-sided limit reads 'number <= expression <= number'")
        ends = [float(pieces[0]), float(pieces[2])]
        if signs[0] == ">":
            ends.reverse()
        return pieces[1], ends[0], ends[1]
    if sum(numeric) != 1:
        raise ValueError("one side must be a number and the other an expression")
    if numeric[0]:
        pieces.reverse()
        signs = [{"<": ">", ">": "<", "=": "="}[signs[0]]]
    value = float(pieces[1])
    if signs[0] == "=":
        return pieces[0], value, value
    return (pieces[0], None, value) if signs[0] == "<" else (pieces[0], value, None)
