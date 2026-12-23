"""Declarative constraints on the runs of a design.

A constraint here is *data*, not a Python function: a limit on an expression in
the factor names (:class:`Limit`), a limit on a predicted response
(:class:`ResponseLimit`), the values a factor can take (:class:`Steps`), or a rule
about which factors are present:
:class:`NotTogether`, :class:`PresentCount` (at most 3 of these 8),
:class:`AbsentOr` (absent, or at least 5) and :class:`IfThen`. One list of them
goes to every search that takes ``constraints=``:

>>> from discopt.doe import AbsentOr, IfThen, Limit, NotTogether, PresentCount
>>> from discopt.doe import ResponseLimit, Steps
>>> constraints = [
...     Limit("3*A + 12*B", upper=50),                  # a run may cost at most 50
...     Limit("3*A + 12*B", upper=400, over="batch"),   # and all of them, 400
...     ResponseLimit("viscosity", lower=200, confidence=0.95),
...     NotTogether("A", "B"),                          # never both in one run
...     AbsentOr("C", 5, 20),                           # no C, or 5 to 20 of it
...     PresentCount("A", "B", "C", "D", at_most=2),
...     IfThen("T > 80", "p >= 2"),
...     Steps("T", 5),                                  # a hotplate in steps of 5
... ]

Being data, they can be stored in a workbook (:func:`constraints_to_spec`,
:func:`constraints_from_spec`) and typed as text (:func:`parse_constraint`).

The rules are either/or, which a local solver cannot cross: ``A*B == 0`` has no
path from "A absent" to "B absent" except through the point where both are zero.
So they are turned into *branches* -- copies of the design box with, say, the
absent factors fixed at zero -- and each search is run on every branch. With more
than ``MAX_SEARCHED`` branches it starts from the most promising ones and goes on
to those that differ in one swap for as long as that helps
(:func:`visit_branches`): a good design, not certainly the best.

Allowed values (:class:`Steps`) are left out of the gradient searches, which run on
the relaxed constraints. :meth:`CompiledConstraints.settle` then moves the design to
allowed settings and improves it by exchange over the neighboring ones.

Like :mod:`discopt.doe.simplex`, this module needs neither ``discopt.estimate``
nor the FIM machinery, so it imports in a WebAssembly build.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import numpy as np

from discopt.doe.batch_rules import (
    BATCH_RULES,
    BatchRule,
    check_rules,
    hard_to_change,
    read_rule,
    rule_from_spec,
    rule_to_spec,
)
from discopt.doe.batch_rules import SPEC_KEYS as RULE_KEYS
from discopt.doe.failures import AvoidFailures

# Largest violation of a Limit that still counts as satisfied, relative to the
# size of the limit (or to the range of the expression over the design box,
# when that is smaller or the limit is zero).
LIMIT_TOL = 1e-6
# Equally spaced times, from the start to the last sample, at which a limit
# throughout a run is checked.
N_TIMES = 101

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
    over : {"run", "batch", "campaign"}, default "run"
        ``"run"`` applies the limit to every run. ``"batch"`` applies it to the
        *total* of the expression over the runs designed together in one call:
        a budget, or a stock of material. Runs already done do not count.
        ``"campaign"`` (``upper`` only) counts those too: ``extend``, ``optimize``
        and :func:`~discopt.doe.optimize_round` subtract what every run in the
        workbook uses, measured or still planned; elsewhere, pass the
        constraints through :func:`after_runs` with the earlier runs.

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
        if self.over not in ("run", "batch", "campaign"):
            raise ValueError(f"over must be 'run', 'batch' or 'campaign', got {self.over!r}")
        _check_limits(self, f"Limit({self.expression!r})")
        if self.over == "campaign" and self.lower is not None:
            raise ValueError(
                f"Limit({self.expression!r}): a limit over the campaign takes only an upper "
                "value; a later batch could always supply what is missing from a lower one"
            )

    @property
    def is_equality(self) -> bool:
        return self.lower is not None and self.lower == self.upper

    def __str__(self) -> str:
        text = _limit_text(self.expression, self.lower, self.upper)
        if self.over != "run":
            text += f" (total over the {self.over})"
        return f"{self.name}: {text}" if self.name else text


@dataclass(frozen=True)
class _Share(Limit):
    """What one run may use of a batch-wide limit; reported as that limit."""

    origin: Limit | None = field(default=None)

    def __str__(self) -> str:
        return str(self.origin)


@dataclass(frozen=True)
class _Remaining(Limit):
    """What earlier runs leave of a campaign-wide limit, for the batch being designed."""

    origin: Limit | None = field(default=None)
    used: float = 0.0

    def __str__(self) -> str:
        return f"{self.origin}; {self.used:.6g} used by earlier runs"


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
        Probability that the *true* mean response satisfies the limit, given how
        uncertain the parameters (or the surrogate) are; for each run, unless
        ``whole_batch``. ``0.95`` keeps the prediction 1.645 standard errors inside
        the limit. Must be at least 0.5. By default the prediction itself has to
        satisfy the limit, which it then misses about half the time where the limit
        is active.
    name : str, optional
        A label for messages and reports.
    whole_batch : bool, default False
        The confidence is that *all* runs of the batch satisfy the limit, not each
        one separately. The margin grows with the number of runs.
    measured : bool, default False
        The confidence is for the *measured* value: the margin includes the
        measurement error (and the error of a setup, with a hard-to-change factor).
    throughout : bool, default False
        The limit holds during the whole run, from its start to the last sampling
        time, not only when a sample is taken. For an
        :class:`~discopt.doe.ODEExperiment`; ``response`` is then the name of a
        measured quantity or a state, without a time.

    Notes
    -----
    The standard error comes from a linear approximation at the current
    estimates, ``sqrt(J inv(FIM) J')`` with the FIM of the data so far
    (``prior_fim``); :func:`~discopt.doe.robust_optimal_experiment` uses the
    spread over its parameter samples instead. Measurement noise is not part of
    it unless ``measured``: a single measured value can still fall outside.

    Where one confidence covers several statements (the runs of a batch, the times
    of a run, both sides of a two-sided limit), the margin is the smaller of two that
    are each sufficient: Bonferroni's, which divides the error probability by the
    number of statements, and Scheffe's, which holds for all settings at once and
    depends only on the number of parameters. Scheffe's does not apply to
    ``measured``, nor to the spread of parameter samples or a surrogate. Both are
    on the safe side; the batch report gives the probability itself, from
    parameters drawn from their estimated distribution. Two limits each have their
    own confidence. ``throughout`` is checked at 101 equally spaced times, so a
    spike shorter than 1 % of the run can be missed, and a run whose last sample is
    earlier is checked for a shorter time.

    None of this protects against a wrong model. The confidence is about the
    parameters of the model as given. A limit that matters for safety needs a
    margin from elsewhere, and an interlock.
    """

    response: str
    lower: float | None = None
    upper: float | None = None
    confidence: float | None = None
    name: str | None = None
    whole_batch: bool = False
    measured: bool = False
    throughout: bool = False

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
        for option in ("whole_batch", "measured", "throughout"):
            object.__setattr__(self, option, bool(getattr(self, option)))
        if self.confidence is None and (self.whole_batch or self.measured):
            option = "whole_batch" if self.whole_batch else "measured"
            raise ValueError(f"{what}: {option} says what a confidence is for; give confidence too")
        if self.measured and self.throughout:
            raise ValueError(
                f"{what}: a value is measured only at the sampling times, so a limit throughout "
                "the run cannot be on the measured value"
            )

    @property
    def is_equality(self) -> bool:
        return False

    @property
    def margin(self) -> float:
        """How many standard errors the prediction of one run must stay inside the limit."""
        return self.margin_for()[0]

    def margin_for(self, n_runs: int = 1, n_parameters: int | None = None) -> tuple[float, str]:
        """The margin in standard errors for a batch of ``n_runs``, and the method behind it.

        ``n_parameters`` is how many estimated parameters the predictions are linear
        in, or None when they are not known to be.
        """
        if self.confidence is None:
            return 0.0, "none"
        from scipy.stats import chi2, norm

        miss, statements = 1.0 - self.confidence, 1
        if self.whole_batch:
            statements *= int(n_runs)
        if self.throughout:
            statements *= N_TIMES
        if statements > 1 and self.lower is not None and self.upper is not None:
            statements *= 2
        margin = float(norm.isf(miss / statements))
        if statements == 1:
            return margin, "one statement"
        if n_parameters is not None and not self.measured:
            everywhere = float(np.sqrt(chi2.isf(miss, n_parameters)))
            if everywhere < margin:
                return everywhere, "Scheffe"
        return margin, "Bonferroni"

    def __str__(self) -> str:
        text = _limit_text(self.response, self.lower, self.upper)
        notes = []
        if self.confidence is not None:
            whole = " for the batch" if self.whole_batch else ""
            notes.append(f"confidence {_number(self.confidence)}{whole}")
        notes += [w for w in ("measured", "throughout") if getattr(self, w)]
        if notes:
            text += f" ({', '.join(notes)})"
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


def _check_factors(what: str, factors: Sequence[Any], at_least: int) -> tuple[str, ...]:
    if not all(isinstance(f, str) for f in factors):
        raise TypeError(f"{what} takes factor names: {what}('A', 'B')")
    if len(set(factors)) != len(factors) or len(factors) < at_least:
        raise ValueError(f"{what} needs {at_least} or more different factors, got {factors}")
    return tuple(factors)


def _check_amounts(what: str, tol: Any, present: Any) -> tuple[float, float | None]:
    tol = float(tol)
    if not (np.isfinite(tol) and tol >= 0):
        raise ValueError(f"tol must be finite and >= 0, got {tol}")
    if present is not None:
        present = float(present)
        if not (np.isfinite(present) and present > tol):
            raise ValueError(f"{what}: present_from must be above {tol:g}, got {present}")
    return tol, present


def _amounts_note(tol: float, present: float | None) -> str:
    notes = [f"absent: up to {_number(tol)}"] if tol else []
    if present is not None:
        notes.append(f"present: from {_number(present)}")
    return f" ({'; '.join(notes)})" if notes else ""


@dataclass(frozen=True)
class AbsentOr:
    """A factor is absent, or its amount lies in a range: none, or 5 to 20.

    Parameters
    ----------
    factor : str
        The factor. Its design bounds must reach zero, or it could never be absent.
    lower : float
        The smallest amount used when it is present. Other rules take this as the
        amount from which the factor counts as present.
    upper : float, optional
        The largest amount; the factor's design bound by default.
    tol : float, default 0.0
        The largest amount that still counts as absent.
    name : str, optional
        A label for messages and reports.
    """

    factor: str
    lower: float
    upper: float | None = None
    tol: float = 0.0
    name: str | None = None

    def __post_init__(self) -> None:
        _check_factors("AbsentOr", [self.factor], 1)
        what = f"AbsentOr({self.factor!r})"
        if self.lower is None:
            raise ValueError(f"{what} needs the smallest amount used when it is present")
        tol, _ = _check_amounts(what, self.tol, None)
        object.__setattr__(self, "tol", tol)
        _check_limits(self, what)
        if self.lower <= tol:
            raise ValueError(f"{what}: lower must be above {tol:g}, got {self.lower:g}")

    @property
    def factors(self) -> tuple[str, ...]:
        return (self.factor,)

    def __str__(self) -> str:
        text = f"{self.factor} absent or {_limit_text(self.factor, self.lower, self.upper)}"
        text += _amounts_note(self.tol, None)
        return f"{self.name}: {text}" if self.name else text


@dataclass(frozen=True, init=False)
class PresentCount:
    """How many of these factors are present in a run.

    ``PresentCount("A", "B", "C", "D", at_most=2)``. Different runs of a batch may
    use different ones.

    Parameters
    ----------
    *factors : str
        The factor names.
    at_least, at_most, exactly : int, optional
        The number present; ``exactly`` stands alone.
    tol : float, default 0.0
        The largest amount (absolute value) that counts as absent.
    present_from : float, optional
        The smallest amount that counts as present. ``at_least`` and ``exactly``
        need it, unless an :class:`AbsentOr` gives it for the factor: without it a
        trace too small to weigh would do.
    name : str, optional
        A label for messages and reports.
    """

    factors: tuple[str, ...]
    at_least: int
    at_most: int
    tol: float
    present_from: float | None
    name: str | None

    def __init__(
        self,
        *factors: str,
        at_least: int | None = None,
        at_most: int | None = None,
        exactly: int | None = None,
        tol: float = 0.0,
        present_from: float | None = None,
        name: str | None = None,
    ) -> None:
        names = _check_factors("PresentCount", factors, 1)
        if exactly is not None:
            if at_least is not None or at_most is not None:
                raise ValueError("PresentCount: give exactly, or at_least and/or at_most")
            at_least = at_most = exactly
        if at_least is None and at_most is None:
            raise ValueError("PresentCount needs at_least, at_most or exactly")
        low = 0 if at_least is None else at_least
        high = len(names) if at_most is None else at_most
        if int(low) != low or int(high) != high or not 0 <= low <= high <= len(names):
            raise ValueError(
                f"PresentCount: the number present must be whole and between 0 and {len(names)}, "
                f"got {low} to {high}"
            )
        tol, present_from = _check_amounts("PresentCount", tol, present_from)
        for key, value in (
            ("factors", names),
            ("at_least", int(low)),
            ("at_most", int(high)),
            ("tol", tol),
            ("present_from", present_from),
            ("name", name),
        ):
            object.__setattr__(self, key, value)

    def is_absent(self, value: Any) -> Any:
        """Whether an amount (or an array of them) counts as absent."""
        return np.abs(value) <= self.tol * (1 + 1e-9)

    def __str__(self) -> str:
        if self.at_least == self.at_most:
            count = f"exactly {self.at_least}"
        elif self.at_least == 0:
            count = f"at most {self.at_most}"
        elif self.at_most == len(self.factors):
            count = f"at least {self.at_least}"
        else:
            count = f"{self.at_least} to {self.at_most}"
        text = f"{count} of: {', '.join(self.factors)}{_amounts_note(self.tol, self.present_from)}"
        return f"{self.name}: {text}" if self.name else text


_PRESENCE = re.compile(r"^([^\W\d]\w*)\s+(?:is\s+)?(present|absent)$", flags=re.IGNORECASE)


@dataclass(frozen=True)
class IfThen:
    """A condition on the settings that brings a requirement with it.

    ``IfThen("A present", "B present")``, ``IfThen("T > 80", "p >= 2")``.

    Parameters
    ----------
    condition, requirement : str
        ``"A present"``, ``"A absent"``, or a limit on an expression in the factor
        names. A condition takes one strict limit, ``>`` or ``<``: a run exactly at
        it is free of the requirement.
    tol : float, default 0.0
        The largest amount (absolute value) that counts as absent.
    present_from : float, optional
        The smallest amount that counts as present, where the rule can ask for a
        factor to be present; see :class:`PresentCount`.
    name : str, optional
        A label for messages and reports.
    """

    condition: str
    requirement: str
    tol: float = 0.0
    present_from: float | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        for key in ("condition", "requirement"):
            text = getattr(self, key)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"IfThen needs a {key}, e.g. IfThen('T > 80', 'p >= 2')")
            text = " ".join(text.split())
            if _PRESENCE.match(text):
                factor, word = _PRESENCE.match(text).groups()  # type: ignore[union-attr]
                text = f"{factor} {word.lower()}"
            elif key == "condition":
                _, lower, upper = _read_limits(text)
                if "=" in text or (lower is not None and upper is not None):
                    raise ValueError(
                        f"IfThen: write the condition {text!r} as one limit with > or <. A design "
                        "goes right up to a limit, and a run exactly at it is free of the "
                        "requirement; if it should not be, move the limit a little"
                    )
            else:
                _read_limits(text)
            object.__setattr__(self, key, text)
        tol, present = _check_amounts("IfThen", self.tol, self.present_from)
        object.__setattr__(self, "tol", tol)
        object.__setattr__(self, "present_from", present)

    def __str__(self) -> str:
        text = f"if {self.condition} then {self.requirement}"
        text += _amounts_note(self.tol, self.present_from)
        return f"{self.name}: {text}" if self.name else text


# A step that leaves more values than this is as good as continuous.
_MAX_VALUES = 100_000


@dataclass(frozen=True)
class Steps:
    """The values a factor can be set to: multiples of a step, or a list.

    ``Steps("T", 5)`` for a hotplate in steps of 5, ``Steps("n", 1)`` for whole
    tablets, ``Steps("vial", values=[2, 5, 20])`` for fixed sizes.

    Parameters
    ----------
    factor : str
        The factor. The values that lie within its design bounds are used.
    step : float, optional
        The distance between values.
    values : sequence of float, optional
        The values themselves. Give this or ``step``.
    start : float, default 0.0
        A value the steps count from: ``Steps("T", 5, start=22)`` allows 22, 27, ...
        The default gives whole multiples of the step.
    name : str, optional
        A label for messages and reports.

    Notes
    -----
    A factor that another rule leaves out of a run is at zero there, whether or not
    zero is one of the values.

    The searches first treat the factor as continuous, then move to allowed values
    and exchange each for its neighbors while that helps: a good design, not
    certainly the best.
    """

    factor: str
    step: float | None = None
    values: tuple[float, ...] | None = None
    start: float = 0.0
    name: str | None = None

    def __post_init__(self) -> None:
        _check_factors("Steps", [self.factor], 1)
        what = f"Steps({self.factor!r})"
        if (self.step is None) == (self.values is None):
            raise ValueError(f"{what} needs a step or a list of values, and not both")
        object.__setattr__(self, "start", float(self.start))
        if not np.isfinite(self.start):
            raise ValueError(f"{what}: start must be finite")
        if self.step is not None:
            object.__setattr__(self, "step", float(self.step))
            if not (np.isfinite(self.step) and self.step > 0):
                raise ValueError(f"{what}: the step must be above 0, got {self.step}")
            return
        if self.start:
            raise ValueError(f"{what}: start goes with a step, not with a list of values")
        if isinstance(self.values, (str, int, float)):
            raise ValueError(f"{what}: values must be a list of numbers")
        values = tuple(sorted({float(v) for v in self.values}))  # type: ignore[union-attr]
        if not values or not np.all(np.isfinite(values)):
            raise ValueError(f"{what}: values must be a list of finite numbers")
        object.__setattr__(self, "values", values)

    @property
    def factors(self) -> tuple[str, ...]:
        return (self.factor,)

    def within(self, lo: float, hi: float) -> np.ndarray:
        """The allowed values from ``lo`` to ``hi``, ascending."""
        slack = 1e-9 * max(abs(lo), abs(hi), hi - lo)
        if self.values is not None:
            found = np.array(self.values)
        else:
            assert self.step is not None
            first = np.ceil((lo - self.start - slack) / self.step)
            last = np.floor((hi - self.start + slack) / self.step)
            if last - first >= _MAX_VALUES:
                raise ValueError(
                    f"constraint {str(self)!r} leaves more than {_MAX_VALUES} values in "
                    f"[{lo:g}, {hi:g}]; without it the factor is continuous"
                )
            # 3 * 0.1 is 0.30000000000000004; nobody wants to weigh that out.
            found = np.array(
                [float(f"{self.start + k * self.step:.12g}") for k in np.arange(first, last + 1)]
            )
        found = found[(found >= lo - slack) & (found <= hi + slack)]
        return np.clip(found, lo, hi) + 0.0

    def __str__(self) -> str:
        if self.values is not None:
            text = f"{self.factor} one of: {', '.join(map(_number, self.values))}"
        else:
            assert self.step is not None
            text = f"{self.factor} in steps of {_number(self.step)}"
            if self.start:
                text += f" from {_number(self.start)}"
        return f"{self.name}: {text}" if self.name else text


Constraint = (
    Limit
    | ResponseLimit
    | AvoidFailures
    | NotTogether
    | PresentCount
    | AbsentOr
    | IfThen
    | Steps
    | BatchRule
)
PRESENCE_RULES = (NotTogether, PresentCount, AbsentOr, IfThen)

_KINDS = (Limit, ResponseLimit, AvoidFailures, *PRESENCE_RULES, Steps, *BATCH_RULES)

# More combinations than this are refused: each is a design box of its own.
MAX_BRANCHES = 2000
# Up to this many are all searched; see visit_branches.
MAX_SEARCHED = 24


class Branch(dict):
    """A design box ``{factor: (lower, upper)}``, with the limits that hold in it."""

    equality: list[_Residual]
    inequality: list[_Residual]

    def __init__(self, box: Bounds, own: Sequence[tuple[bool, _Residual]] = ()) -> None:
        super().__init__(box)
        self.own = list(own)
        self.equality = [r for is_eq, r in own if is_eq]
        self.inequality = [r for is_eq, r in own if not is_eq]


@dataclass
class _Alternative:
    """One way to satisfy a rule: ranges for some factors, and limits on expressions."""

    ranges: dict[str, tuple[float, float]]
    limits: tuple[tuple[bool, Any], ...] = ()

    def within(self, other: _Alternative) -> bool:
        inside = all(
            f in self.ranges and lo <= self.ranges[f][0] and self.ranges[f][1] <= hi
            for f, (lo, hi) in other.ranges.items()
        )
        return inside and all(r in self.limits for r in other.limits)

    def and_also(self, other: _Alternative) -> _Alternative | None:
        ranges = dict(self.ranges)
        for f, (lo, hi) in other.ranges.items():
            a, b = ranges.get(f, (-np.inf, np.inf))
            ranges[f] = max(a, lo), min(b, hi)
            if ranges[f][0] > ranges[f][1]:
                return None
        more = tuple(r for r in other.limits if r not in self.limits)
        return _Alternative(ranges, self.limits + more)


def covariance_factor(covariance: np.ndarray) -> np.ndarray:
    """``L`` with ``L @ L.T == covariance``, for the loadings of a :class:`Prediction`."""
    w, V = np.linalg.eigh(0.5 * (covariance + covariance.T))
    return np.asarray(V * np.sqrt(np.clip(w, 0.0, None)))


def undefined(n_loadings: int, n_times: int | None = None) -> Prediction:
    """Where the model gives no value; a limit counts as violated there."""
    if n_times is None:
        return Prediction(np.nan, np.nan, np.full(n_loadings, np.nan))
    nothing = np.full(n_times, np.nan)
    return Prediction(nothing, nothing, np.full((n_times, n_loadings), np.nan))


def linear_prediction(mean: Any, J: np.ndarray, factor: np.ndarray) -> Prediction:
    """A prediction with sensitivities ``J`` (one row per time, if several)."""
    loadings = np.asarray(J, dtype=float) @ factor
    return Prediction(mean, np.sqrt(np.sum(loadings**2, axis=-1)), loadings)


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


class Prediction(NamedTuple):
    """A predicted response, or its values at several times (then the arrays have a row each).

    ``std`` is the standard error of the mean. ``loadings`` has a column per
    independent source of that error, with ``std**2 == sum(loadings**2)``; it says
    how the errors of different runs go together.
    """

    mean: Any
    std: Any = 0.0
    loadings: np.ndarray | None = None


class ResponsePredictor:
    """Predicted responses of one run, for :class:`ResponseLimit`; remembers its answers.

    ``evaluate(design, need_std)`` returns one ``{response: Prediction}`` per
    model (or ``(mean, std)``). A limit has to hold for every model that has the
    response. ``noise`` holds the standard deviation of a measurement of each
    response, one dict per model. ``n_parameters`` is how many parameters the
    predictions are linear in (the most of any model), None if unknown.
    ``evaluate_path`` is like ``evaluate`` for the quantities in ``path_names``
    along the run, at :data:`N_TIMES` times.
    """

    # Points drawn to look for a run that satisfies the limits. A prediction
    # may solve a model, where an expression costs nothing.
    n_probe = 64

    def __init__(
        self,
        responses: Sequence[str],
        evaluate: Callable[[dict[str, float], bool], Sequence[Mapping[str, Any]]],
        *,
        noise: Sequence[Mapping[str, float]] | None = None,
        n_parameters: int | None = None,
        path_names: Sequence[str] = (),
        evaluate_path: Callable[[dict[str, float], bool], Sequence[Mapping[str, Any]]]
        | None = None,
    ) -> None:
        self.responses = list(responses)
        self._evaluate = evaluate
        self.noise = noise
        self.n_parameters = n_parameters
        self.path_names = list(path_names)
        self._evaluate_path = evaluate_path
        self._seen: dict[tuple, Any] = {}

    def predictions(
        self,
        x: np.ndarray,
        names: Sequence[str],
        response: str,
        need_std: bool,
        throughout: bool = False,
    ) -> list[tuple[int, Prediction]]:
        """``(index of the model, prediction)`` of one run, for the models with the response."""
        x = np.asarray(x, dtype=float)
        key = (need_std, throughout, x.tobytes())
        if key not in self._seen:
            # A path holds 101 times per quantity.
            if len(self._seen) > (2000 if throughout else 20000):
                self._seen.clear()
            design = {n: float(v) for n, v in zip(names, x)}
            evaluate = self._evaluate_path if throughout else self._evaluate
            assert evaluate is not None
            self._seen[key] = evaluate(design, need_std)
        return [
            (k, Prediction(*m[response])) for k, m in enumerate(self._seen[key]) if response in m
        ]

    def noise_of(self, response: str, model: int = 0) -> float:
        """Standard deviation of one measurement."""
        if self.noise is None or response not in self.noise[model]:
            raise ValueError(
                f"a limit on the measured {response!r} needs its measurement error, which this "
                "search does not know"
            )
        return float(self.noise[model][response])

    def predict(
        self,
        X: np.ndarray,
        names: Sequence[str],
        response: str,
        need_std: bool,
        measured: float = 0.0,
        throughout: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation, each ``(n_models, n_rows)``, or times in a model.

        ``measured`` multiplies the variance of a measurement, which is added.
        """
        means, stds = [], []
        for x in np.asarray(X, dtype=float):
            found = self.predictions(x, names, response, need_std, throughout)
            means.append(np.concatenate([np.atleast_1d(p.mean) for _, p in found]))
            sd = [np.atleast_1d(p.std) for _, p in found]
            if measured:
                sd = [
                    np.sqrt(s**2 + measured * self.noise_of(response, k) ** 2)
                    for (k, _), s in zip(found, sd)
                ]
            stds.append(np.concatenate(sd))
        return np.array(means, dtype=float).T, np.array(stds, dtype=float).T

    def joint_probability(
        self,
        limit: ResponseLimit,
        X: np.ndarray,
        names: Sequence[str],
        measured: float = 0.0,
        n_draws: int = 4000,
    ) -> float | None:
        """Chance that every row of ``X`` satisfies ``limit``; None when not known.

        Parameters are drawn from their estimated distribution, one draw for all
        rows. With several models it is the smallest chance of any.
        """
        each: dict[int, list[Prediction]] = {}
        for x in np.asarray(X, dtype=float):
            for k, p in self.predictions(x, names, limit.response, True, limit.throughout):
                each.setdefault(k, []).append(p)
        chances = []
        for k, runs in each.items():
            if any(p.loadings is None for p in runs):
                return None
            rng = np.random.default_rng(0)
            z = rng.standard_normal((np.atleast_2d(runs[0].loadings).shape[1], n_draws))
            good = np.ones(n_draws, dtype=bool)
            for p in runs:
                y = np.atleast_1d(p.mean)[:, None] + np.atleast_2d(p.loadings) @ z
                if measured:
                    sd = np.sqrt(measured) * self.noise_of(limit.response, k)
                    y = y + sd * rng.standard_normal(y.shape)
                if limit.lower is not None:
                    good &= np.all(y >= limit.lower, axis=0)
                if limit.upper is not None:
                    good &= np.all(y <= limit.upper, axis=0)
            chances.append(float(np.mean(good)))
        return min(chances) if chances else None


def _response_function(
    limit: ResponseLimit,
    names: Sequence[str],
    predictor: ResponsePredictor | None,
    sign: float,
    batch_size: int = 1,
    noise_scale: float = 1.0,
) -> Callable[[np.ndarray], np.ndarray]:
    """The prediction moved towards the limit by the margin: up for an upper limit."""
    if predictor is None:
        raise ValueError(
            f"constraint {str(limit)!r}: this search has no model that predicts a response; "
            "use Limit for a function of the settings"
        )
    if limit.throughout and not predictor.path_names:
        raise ValueError(
            f"constraint {str(limit)!r}: a limit throughout the run needs a model of the run in "
            "time, an ODEExperiment"
        )
    known = predictor.path_names if limit.throughout else predictor.responses
    if limit.response not in known:
        raise ValueError(
            f"constraint {str(limit)!r}: unknown response {limit.response!r}; the "
            f"{'quantities along a run' if limit.throughout else 'responses'} are {known}"
        )
    need_std = limit.confidence is not None
    margin, _ = limit.margin_for(batch_size, predictor.n_parameters)
    noise = noise_scale if limit.measured else 0.0

    def evaluate(X: np.ndarray) -> np.ndarray:
        if not len(X):
            return np.zeros(0)
        if limit.measured or limit.throughout:
            mean, std = predictor.predict(
                X, names, limit.response, need_std, noise, limit.throughout
            )
        else:
            mean, std = predictor.predict(X, names, limit.response, need_std)
        values = mean - sign * margin * std if need_std else mean
        # The worst model (and time) decides; NaN from any of them propagates.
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
        The constraint objects.
    equality, inequality : list of callable
        The limits on every run as scaled ``g(design) == 0`` and ``h(design) >= 0``.
    branches : list of Branch
        Design boxes that together cover the runs the rules allow. Boxes in which
        no run satisfies the limits are left out. A search in one of them uses its
        ``equality`` and ``inequality``: the limits above, and those of an
        :class:`IfThen` that hold only there.
    witnesses : list of dict
        One run per branch that satisfies everything.
    batch_limits : list of Limit
        The limits on a total over the batch. While searching for one run they
        take part as its share of what is left (see :meth:`next_run`).
    batch_rules : list of BatchRule
        The rules on the runs together (:mod:`discopt.doe.batch_rules`). Nothing here
        applies them; a :class:`~discopt.doe.batch_rules.BatchSearch` does.
    stepped : bool
        Whether some factors only take certain values. Then every run returned here
        has them, and a gradient search should use :meth:`relaxed` and pass what it
        finds to :meth:`settle`.
    """

    def __init__(
        self,
        constraints: Sequence[Constraint],
        design_bounds: Bounds,
        *,
        require_feasible: bool = True,
        n_runs: int = 1,
        predictor: ResponsePredictor | None = None,
        relax_steps: bool = False,
        batch_size: int | None = None,
        noise_scale: float | None = None,
    ) -> None:
        self._relax_steps = bool(relax_steps)
        self.batch_rules = [c for c in constraints if isinstance(c, BatchRule)]
        # For the confidence of response limits. Kept apart from n_runs and the
        # rules, which a search for one run of the batch drops (next_run, per_run).
        self.batch_size = int(n_runs if batch_size is None else batch_size)
        if noise_scale is None:
            hard = hard_to_change(self.batch_rules)
            noise_scale = 1.0 if hard is None else 1.0 + hard.variance_ratio
        self._noise_scale = float(noise_scale)
        constraints = [c for c in constraints if not isinstance(c, BatchRule)]
        check_rules(self.batch_rules, design_bounds, int(n_runs))
        self._given = list(constraints)
        self.predictor = predictor
        self.n_runs = int(n_runs)
        self._require_feasible = require_feasible
        self.batch_limits = [
            c for c in self._given if isinstance(c, Limit) and c.over != "run" and _is_whole(c)
        ]
        self.constraints = [
            _share(c, 0.0, n_runs) if c in self.batch_limits else c for c in constraints
        ]
        self.names = list(design_bounds)
        self.bounds = {n: (float(lo), float(hi)) for n, (lo, hi) in design_bounds.items()}
        self._limits: dict[int, list[_Residual]] = {}
        self._alternatives: dict[int, list[_Alternative]] = {}
        self._values: dict[int, np.ndarray] = {}
        box = self._box(self.bounds)
        slow = any(isinstance(c, ResponseLimit) for c in self.constraints)
        self._n_probe = getattr(predictor, "n_probe", 512) if slow else 512
        probe = np.vstack([_uniform(box, self._n_probe, np.random.default_rng(0)), box.T])
        for i, c in enumerate(self.constraints):
            if isinstance(c, PRESENCE_RULES):
                self._alternatives[i] = self._ways(c, probe)
            elif isinstance(c, Steps):
                self._values[i] = self._allowed_values(c)
            elif isinstance(c, (Limit, ResponseLimit)):
                self._limits[i] = self._residuals(c, probe)
            elif isinstance(c, AvoidFailures):
                chance = c.chance(self.names, self.bounds)
                self._limits[i] = [_Residual(chance, self.names, c.at_least)]
            else:
                raise TypeError(
                    f"constraints must be {', '.join(k.__name__ for k in _KINDS)} objects, got "
                    f"{type(c).__name__}; functions go in equality_constraints / "
                    "inequality_constraints"
                )
        self.stepped = bool(self._values) and not self._relax_steps
        equal = [i for i in self._limits if self.constraints[i].is_equality]
        self.equality = [r for i in equal for r in self._limits[i]]
        self.inequality = [r for i in self._limits if i not in equal for r in self._limits[i]]

        everything = range(len(self.constraints))
        self.branches: list[Branch] = []
        self.witnesses: list[dict[str, float]] = []
        if not require_feasible:
            self.branches = [self._complete(b) for b in self._boxes(everything)]
            return
        for branch, witness in self._feasible_boxes(everything):
            self.branches.append(self._complete(branch))
            self.witnesses.append(witness)
        if not self.branches:
            self._raise_conflict()

    # -- construction ---------------------------------------------------------

    def _residuals(self, limit: Limit | ResponseLimit, probe: np.ndarray) -> list[_Residual]:
        expression = _expression_function(limit, self.names) if isinstance(limit, Limit) else None

        def side(value: float, sign: float) -> _Residual:
            if isinstance(limit, ResponseLimit):
                function = _response_function(
                    limit, self.names, self.predictor, sign, self.batch_size, self._noise_scale
                )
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

    def _complete(self, branch: Branch) -> Branch:
        """``branch`` with the limits that hold everywhere added to its own."""
        branch.equality = [*self.equality, *branch.equality]
        branch.inequality = [*self.inequality, *branch.inequality]
        return branch

    def _present_from(self, rule: Any, factor: str) -> float:
        """The amount from which ``factor`` counts as present, for a rule that asks for it."""
        given = [
            c.lower for c in self.constraints if isinstance(c, AbsentOr) and c.factor == factor
        ]
        lo, _ = self.bounds[factor]
        if lo < -rule.tol:
            raise ValueError(
                f"constraint {str(rule)!r} asks for {factor!r} to be present, which needs an "
                f"amount that is not negative; its bounds start at {lo:g}"
            )
        candidates = [v for v in (rule.present_from, *given) if v is not None]
        if lo > rule.tol:
            candidates.append(lo)
        if not candidates:
            raise ValueError(
                f"constraint {str(rule)!r} asks for {factor!r} to be present, so say how much "
                f"that is: 'present: from ...' (present_from=), or a rule such as "
                f"'{factor} absent or {factor} >= ...' (AbsentOr)"
            )
        return max(candidates)

    def _ways(self, rule: Any, probe: np.ndarray) -> list[_Alternative]:
        """The alternatives a rule leaves, each a range for some factors (or a limit)."""
        clauses = []
        if isinstance(rule, IfThen):
            clauses = [_PRESENCE.match(t) for t in (rule.condition, rule.requirement)]
            named = [m.group(1) for m in clauses if m]
        else:
            named = list(rule.factors)
        unknown = [f for f in named if f not in self.bounds]
        if unknown:
            raise ValueError(
                f"constraint {str(rule)!r}: {unknown} not among the design inputs {self.names}"
            )

        absent = (-rule.tol, rule.tol)

        def present(factor: str) -> tuple[float, float]:
            return self._present_from(rule, factor), np.inf

        if isinstance(rule, AbsentOr):
            lo, hi = self.bounds[rule.factor]
            if lo > rule.tol or hi < -rule.tol:
                raise ValueError(
                    f"constraint {str(rule)!r}: {rule.factor!r} can never be absent within its "
                    f"bounds [{lo:g}, {hi:g}]; let them start at 0"
                )
            upper = np.inf if rule.upper is None else rule.upper
            return [
                _Alternative({rule.factor: absent}),
                _Alternative({rule.factor: (rule.lower, upper)}),
            ]
        if isinstance(rule, IfThen):
            out = []
            for text, match, negate in zip(
                (rule.condition, rule.requirement), clauses, (True, False)
            ):
                if match:
                    factor, word = match.groups()
                    is_absent = (word == "absent") != negate
                    out.append(_Alternative({factor: absent if is_absent else present(factor)}))
                    continue
                quantity, lower, upper = _read_limits(text)
                if negate:
                    lower, upper = upper, lower
                if quantity in self.bounds:
                    ends = -np.inf if lower is None else lower, np.inf if upper is None else upper
                    out.append(_Alternative({quantity: ends}))
                    continue
                limit = Limit(quantity, lower, upper)
                try:
                    residuals = self._residuals(limit, probe)
                except ValueError as e:
                    raise ValueError(f"in {str(rule)!r}: {e}") from e
                out.append(_Alternative({}, tuple((limit.is_equality, r) for r in residuals)))
            return out

        at_least, at_most = 0, 1
        if isinstance(rule, PresentCount):
            at_least, at_most = rule.at_least, rule.at_most
        out = []
        # Of the factors that may be present, ``at_least`` have to be.
        for free in combinations(rule.factors, at_most):
            left_out = {f: absent for f in rule.factors if f not in free}
            for needed in combinations(free, at_least):
                out.append(_Alternative({**left_out, **{f: present(f) for f in needed}}))
                if len(out) > MAX_BRANCHES:
                    self._too_many([rule])
        return out

    def _allowed_values(self, c: Steps) -> np.ndarray:
        if c.factor not in self.bounds:
            raise ValueError(
                f"constraint {str(c)!r}: {c.factor!r} is not among the design inputs {self.names}"
            )
        lo, hi = self.bounds[c.factor]
        values = c.within(lo, hi)
        # Leaving a factor out needs no weighing: zero is allowed wherever a rule asks for it.
        ruled = False
        for rule in self.constraints:
            if isinstance(rule, IfThen):
                clauses = [_PRESENCE.match(t) for t in (rule.condition, rule.requirement)]
                ruled |= any(m is not None and m.group(1) == c.factor for m in clauses)
            elif isinstance(rule, PRESENCE_RULES):
                ruled |= c.factor in rule.factors
        if ruled and lo <= 0 <= hi:
            values = np.union1d(values, [0.0])
        return values

    def _grids(self, which: Sequence[int], box: Bounds) -> dict[int, np.ndarray]:
        """The allowed values inside ``box``, by column, of the factors that have them."""
        grids: dict[int, np.ndarray] = {}
        for i in which:
            if i not in self._values:
                continue
            factor = self.constraints[i].factor
            lo, hi = box[factor]
            column = self.names.index(factor)
            values = self._values[i]
            values = values[(values >= lo - 1e-9 * abs(lo)) & (values <= hi + 1e-9 * abs(hi))]
            if column in grids:  # two rules for one factor: the values both allow
                near = [np.any(np.isclose(v, grids[column], rtol=1e-9)) for v in values]
                values = values[np.array(near, dtype=bool)]
            grids[column] = values
        return grids

    def _too_many(self, rules: Sequence[Any]) -> None:
        raise ValueError(
            f"[{'; '.join(map(str, rules))}] allows more than {MAX_BRANCHES} combinations of "
            "factors, which is more than can be searched; rule some out first, or design in "
            "stages with fewer factors"
        )

    def _boxes(self, which: Sequence[int]) -> list[Branch]:
        """The design box split by the rules among ``which``."""
        rules = [i for i in which if i in self._alternatives]
        whole = {n: b for n, b in self.bounds.items()}
        choices = [_Alternative({})]
        for done, i in enumerate(rules):
            grown: list[_Alternative] = []
            for choice in choices:
                for way in self._alternatives[i]:
                    new = choice.and_also(way)
                    if new is None or new in grown or not self._reachable(new):
                        continue
                    grown.append(new)
            # Drop a choice contained in a less restrictive one: with "A or B"
            # and "B or C", "A and B absent" adds nothing to "B absent".
            choices = [a for a in grown if not any(b is not a and a.within(b) for b in grown)]
            if len(choices) > MAX_BRANCHES:
                self._too_many([self.constraints[j] for j in rules[: done + 1]])
        out = []
        for c in choices:
            box = {}
            for n, (lo, hi) in whole.items():
                a, b = c.ranges.get(n, (-np.inf, np.inf))
                box[n] = max(lo, a) + 0.0, min(hi, b) + 0.0  # + 0.0 turns -0.0 into 0.0
            grids = self._grids(which, box)
            if any(not len(values) for values in grids.values()):
                continue
            for column, values in grids.items():
                box[self.names[column]] = float(values[0]), float(values[-1])
            out.append(Branch(box, c.limits))
        return out

    def _reachable(self, choice: _Alternative) -> bool:
        return all(
            max(self.bounds[f][0], lo) <= min(self.bounds[f][1], hi)
            for f, (lo, hi) in choice.ranges.items()
        )

    def _feasible_boxes(self, which: Sequence[int]) -> list[tuple[Branch, dict[str, float]]]:
        found = []
        for box in self._boxes(which):
            witness = self._find_run(box, which)
            if witness is not None:
                found.append((box, witness))
        return found

    def _find_run(self, bounds: Branch, which: Sequence[int]) -> dict[str, float] | None:
        """A run in ``bounds`` that satisfies the limits among ``which``, or None."""
        eq = [r for i in which if i in self._limits for r in self._limits[i] if self._is_eq(i)]
        ineq = [
            r for i in which if i in self._limits for r in self._limits[i] if not self._is_eq(i)
        ]
        for is_eq, r in bounds.own:
            (eq if is_eq else ineq).append(r)
        box = self._box(bounds)
        draws = _uniform(box, self._n_probe, np.random.default_rng(0))
        X = np.vstack([box.mean(axis=1), box.T, draws])
        slack = np.full(len(X), np.inf)
        for r in ineq:
            slack = np.minimum(slack, r.values(X))
        for r in eq:
            slack = np.minimum(slack, -np.abs(r.values(X)))
        found = None
        if not eq and np.max(slack) >= 0:
            found = X[int(np.argmax(slack))]
        else:
            for i in np.argsort(-slack, kind="stable")[:8]:
                found = _nearest(X[i], box, eq, ineq)
                if found is not None:
                    break
        if found is None:
            return None
        grids = {} if self._relax_steps else self._grids(which, bounds)
        if grids:
            # An even share of a batch limit need not be a whole number of steps;
            # settle() sees to the total.
            shares = [
                r for i in which if isinstance(self.constraints[i], _Share) for r in self._limits[i]
            ]
            eq = [r for r in eq if r not in shares]
            ineq = [r for r in ineq if r not in shares]
            points = self._grid_points(found, box, grids, eq, ineq)
            return self._run(points[0]) if points else None
        return self._run(found)

    def _grid_points(
        self,
        x: np.ndarray,
        box: np.ndarray,
        grids: Mapping[int, np.ndarray],
        eq: Sequence[_Residual],
        ineq: Sequence[_Residual],
        most: int = 64,
    ) -> list[np.ndarray]:
        """Runs at allowed values that satisfy the limits, nearest ``x`` first."""
        x = np.clip(np.asarray(x, dtype=float), box[:, 0], box[:, 1])
        columns = list(grids)
        span = np.where(box[:, 1] > box[:, 0], box[:, 1] - box[:, 0], 1.0)
        continuous = [j for j in range(len(self.names)) if j not in grids and box[j, 1] > box[j, 0]]

        def rows_of(choices: Sequence[np.ndarray]) -> np.ndarray:
            mesh = np.meshgrid(*choices, indexing="ij")
            rows = np.tile(x, (mesh[0].size, 1))
            for column, values in zip(columns, mesh):
                rows[:, column] = values.ravel()
            return rows[np.argsort(np.sum(((rows - x) / span) ** 2, axis=1), kind="stable")]

        def satisfying(rows: np.ndarray, solves: int) -> list[np.ndarray]:
            ok = _satisfied(rows, eq, ineq)
            found = list(rows[ok][:most])
            if found or not continuous:
                return found
            for row in rows[:solves]:  # move the other factors to make up for the rounding
                fixed = box.copy()
                fixed[columns] = row[columns][:, None]
                moved = _nearest(row, fixed, eq, ineq)
                if moved is not None:
                    found.append(moved)
            return found

        near = []
        for column in columns:
            values = grids[column]
            above = int(np.searchsorted(values, x[column]))
            near.append(np.unique(values[[max(above - 1, 0), min(above, len(values) - 1)]]))
        while np.prod([float(len(v)) for v in near]) > 4096:
            # Round the factors with the finest steps to the nearest value only.
            wide = [k for k, v in enumerate(near) if len(v) > 1]
            k = min(wide, key=lambda k: np.ptp(near[k]) / span[columns[k]])
            near[k] = near[k][[int(np.argmin(np.abs(near[k] - x[columns[k]])))]]
        found = satisfying(rows_of(near), 32)
        if found:
            return found
        # None next to x: look at every combination, or walk when there are too many.
        slow = self._n_probe < 512
        if np.prod([float(len(grids[c])) for c in columns]) <= (2000 if slow else 200_000):
            return satisfying(rows_of([grids[c] for c in columns]), 200)
        row = rows_of([v[[int(np.argmin(np.abs(v - x[c])))]] for c, v in grids.items()])[0]
        broken = _violation(row, eq, ineq)
        for _ in range(1000):
            moves = self._grid_moves(row, grids)
            values = [_violation(m, eq, ineq) for m in moves]
            if not values or min(values) >= broken:
                break
            row, broken = moves[int(np.argmin(values))], min(values)
            if _satisfied(row[None, :], eq, ineq)[0]:
                break
        return satisfying(row[None, :], 1)

    def _grid_moves(self, x: np.ndarray, grids: Mapping[int, np.ndarray]) -> list[np.ndarray]:
        """``x`` with one stepped factor moved a step, or two of them."""
        single: dict[int, list[float]] = {}
        for column, values in grids.items():
            at = int(np.argmin(np.abs(values - x[column])))
            single[column] = [float(values[k]) for k in (at - 1, at + 1) if 0 <= k < len(values)]
        moves = []
        for column, ends in single.items():
            for v in ends:
                m = x.copy()
                m[column] = v
                moves.append(m)
                for other, values in grids.items():
                    if other == column:
                        continue
                    # A step the other way, or as many as make up for this one: what a
                    # fixed total asks for.
                    level = x[other] - (v - x[column])
                    makes_up = float(values[int(np.argmin(np.abs(values - level)))])
                    for w in {*single[other], makes_up} - {float(x[other])}:
                        if other > column or w not in single[other]:
                            m = x.copy()
                            m[column], m[other] = v, w
                            moves.append(m)
        return moves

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
        if any(isinstance(self.constraints[i], (NotTogether, PresentCount)) for i in core):
            message += (
                " A factor counts as absent only at zero (or within tol), so its bounds must "
                "reach that."
            )
        if any(isinstance(self.constraints[i], Steps) for i in core):
            message += " Only the allowed values were tried."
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
        if isinstance(c, Steps):
            if self._relax_steps:
                return np.ones(len(X), dtype=bool)
            values = self._values[i]
            if not len(values):
                return np.zeros(len(X), dtype=bool)
            x = X[:, self.names.index(c.factor)]
            above = np.clip(np.searchsorted(values, x), 0, len(values) - 1)
            nearest = np.minimum(
                np.abs(x - values[above]), np.abs(x - values[np.maximum(above - 1, 0)])
            )
            return nearest <= 1e-9 * np.maximum(np.abs(x), 1e-3 * np.ptp(values))
        if isinstance(c, (NotTogether, PresentCount)):
            amounts = X[:, [self.names.index(f) for f in c.factors]]
            there = np.sum(~c.is_absent(amounts), axis=1)
            if isinstance(c, NotTogether):
                return there <= 1
            ok = there <= c.at_most
            if c.at_least:
                needed = np.array([self._present_from(c, f) for f in c.factors])
                ok &= np.sum(amounts >= needed * (1 - LIMIT_TOL), axis=1) >= c.at_least
            return ok
        if i in self._alternatives:
            return np.any([self._holds(way, X) for way in self._alternatives[i]], axis=0)
        ok = np.ones(len(X), dtype=bool)
        for r in self._limits[i]:
            v = r.values(X)
            ok &= np.abs(v) <= LIMIT_TOL if self._is_eq(i) else v >= -LIMIT_TOL
        return ok

    def _holds(self, way: _Alternative, X: np.ndarray) -> np.ndarray:
        ok = np.ones(len(X), dtype=bool)
        for f, (lo, hi) in way.ranges.items():
            x = X[:, self.names.index(f)]
            if np.isfinite(lo):
                ok &= x >= lo - LIMIT_TOL * abs(lo)
            if np.isfinite(hi):
                ok &= x <= hi + LIMIT_TOL * abs(hi)
        for is_eq, r in way.limits:
            v = r.values(X)
            ok &= np.abs(v) <= LIMIT_TOL if is_eq else v >= -LIMIT_TOL
        return ok

    def _at_edge(self, way: _Alternative, design: Mapping[str, float]) -> bool:
        """Whether a run that satisfies ``way`` is up against one of its limits."""
        for f, ends in way.ranges.items():
            lo, hi = self.bounds[f]
            for end in ends:
                if lo < end < hi and abs(design[f] - end) <= _ACTIVE_TOL * abs(end):
                    return True
        return any(abs(r(design)) <= _ACTIVE_TOL for _, r in way.limits)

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
            if isinstance(c, Steps):
                continue  # holds for every run alike
            if isinstance(c, (NotTogether, PresentCount)):
                absent = [f for f in c.factors if c.is_absent(design[f])]
                n_present = len(c.factors) - len(absent)
                if isinstance(c, NotTogether) or n_present in (c.at_least, c.at_most):
                    out.append(f"{c}; absent here: {', '.join(absent) or 'none'}")
            elif isinstance(c, AbsentOr) and abs(design[c.factor]) <= c.tol * (1 + 1e-9):
                out.append(f"{c}; absent here")
            elif i in self._alternatives:
                row = np.array([[float(design[n]) for n in self.names]])
                ways = [w for w in self._alternatives[i] if self._holds(w, row)[0]]
                # A run that is free of the rule in some way is not restricted by it.
                if ways and all(self._at_edge(w, design) for w in ways):
                    out.append(str(c))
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
        return CompiledConstraints(
            constraints,
            self.bounds,
            predictor=self.predictor,
            relax_steps=self._relax_steps,
            **self._for_confidence(),
        )

    def _for_confidence(self) -> dict[str, Any]:
        """What the margins of the response limits depend on, for a recompilation."""
        return {"batch_size": self.batch_size, "noise_scale": self._noise_scale}

    def relaxed(self) -> CompiledConstraints:
        """These constraints with the stepped factors continuous, between their outer values."""
        if not self.stepped:
            return self
        return CompiledConstraints(
            self._given,
            self.bounds,
            require_feasible=self._require_feasible,
            n_runs=self.n_runs,
            predictor=self.predictor,
            relax_steps=True,
            **self._for_confidence(),
        )

    def without_rules(self) -> CompiledConstraints | None:
        """These constraints without the rules on the runs together, or None if none are left."""
        if not self.batch_rules:
            return self
        if not self._given:
            return None
        return CompiledConstraints(
            self._given,
            self.bounds,
            require_feasible=self._require_feasible,
            n_runs=self.n_runs,
            predictor=self.predictor,
            **self._for_confidence(),
        )

    def per_run(self) -> CompiledConstraints:
        """These constraints without the batch limits and rules."""
        if not self.batch_limits and not self.batch_rules:
            return self
        rest = [c for c in self._given if c not in self.batch_limits]
        return CompiledConstraints(
            rest,
            self.bounds,
            require_feasible=self._require_feasible,
            predictor=self.predictor,
            relax_steps=self._relax_steps,
            **self._for_confidence(),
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
        """One line per batch limit, with the total reached, and per confidence.

        A line on a confidence says what it is for and how likely all the runs
        together satisfy the limit, if the model is right.
        """
        X = self._rows(designs)
        lines = [
            f"{c}; total {float(np.sum(self._total_function(c)(X))):.6g}" for c in self.batch_limits
        ]
        for c in self._given:
            if not isinstance(c, ResponseLimit) or c.confidence is None:
                continue
            if self.predictor is None or (len(X) < 2 and not c.whole_batch):
                continue
            chance = self.predictor.joint_probability(
                c, X, self.names, self._noise_scale if c.measured else 0.0
            )
            line = f"{c}; "
            if not c.whole_batch:
                line += "a confidence for each run"
            elif self.batch_size < 2:
                line += "a batch of one run"
            else:
                margin, method = c.margin_for(self.batch_size, self.predictor.n_parameters)
                line += f"margin {margin:.3g} standard errors ({method})"
            if chance is not None:
                line += (
                    f"; if the model is right, all {len(X)} runs satisfy it with probability "
                    f"{chance:.2g}"
                )
            lines.append(line)
        return lines

    def branch_of(self, design: Mapping[str, float]) -> int:
        """Index of the first branch that holds ``design``."""
        for k, box in enumerate(self.branches):
            if all(lo - 1e-9 <= design[n] <= hi + 1e-9 for n, (lo, hi) in box.items()) and all(
                abs(r(design)) <= LIMIT_TOL if is_eq else r(design) >= -LIMIT_TOL
                for is_eq, r in box.own
            ):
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
        here = self.branches[branch]
        box = self._box(here)
        kept = np.zeros((0, len(self.names)))
        if self.stepped:
            grids = self._grids(range(len(self.constraints)), here)
            if here.equality:
                drawn = [
                    self._grid_points(x, box, grids, here.equality, here.inequality, 1)
                    for x in draw(box, min(n, 256))
                ]
                kept = np.array([p[0] for p in drawn if p]).reshape(-1, len(self.names))
            else:
                X = self.round_to_steps(branch, draw(box, n * 4 if self._n_probe >= 512 else n))
                kept = X[self.mask(X)]
            _, first = np.unique(kept, axis=0, return_index=True)
            kept = kept[np.sort(first)]
        elif here.equality:
            # A solve per point, so a smaller pool than rejection gives.
            moved = [
                _nearest(x, box, here.equality, here.inequality) for x in draw(box, min(n, 256))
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

    def round_to_steps(self, branch: int, X: np.ndarray) -> np.ndarray:
        """``X`` with every stepped factor at its nearest allowed value; limits may break."""
        X = np.array(X, dtype=float)
        if self.stepped:
            grids = self._grids(range(len(self.constraints)), self.branches[branch])
            for column, values in grids.items():
                above = np.clip(np.searchsorted(values, X[:, column]), 1, max(len(values) - 1, 1))
                low, high = values[above - 1], values[np.minimum(above, len(values) - 1)]
                X[:, column] = np.where(X[:, column] - low <= high - X[:, column], low, high)
        return X

    def nearest(self, branch: int, x: np.ndarray) -> np.ndarray | None:
        """The run of a branch nearest ``x`` that satisfies the limits, if one is found."""
        here = self.branches[branch]
        if self.stepped:
            grids = self._grids(range(len(self.constraints)), here)
            args = self._box(here), grids, here.equality, here.inequality
            points = self._grid_points(x, *args, 1)
            return points[0] if points else None
        return _nearest(x, self._box(here), here.equality, here.inequality)

    # -- allowed values -----------------------------------------------------------

    def settle(
        self,
        designs: Sequence[Mapping[str, float]],
        score: Callable[[list[dict[str, float]]], float] | None = None,
        *,
        equality: Sequence[Callable[[dict[str, float]], float]] = (),
        inequality: Sequence[Callable[[dict[str, float]], float]] = (),
        miss: Callable[[list[dict[str, float]]], float] | None = None,
        fixed: int = 0,
    ) -> list[dict[str, float]]:
        """A design from a search on :meth:`relaxed`, moved to allowed values.

        Every run goes to the best allowed setting next to it that satisfies the
        limits; then steps are exchanged for their neighbors, and the continuous
        factors adjusted, for as long as ``score(designs)`` (smaller better) falls.
        Without ``score`` the design stays as near as it can. ``equality`` and
        ``inequality`` are further ``g(design) == 0`` and ``h(design) >= 0``, and
        ``miss(designs)`` is by how much a requirement on the whole batch is missed. The
        first ``fixed`` runs are left as they are.

        Raises ``ValueError`` when no allowed setting is found.
        """
        out = [{n: float(d[n]) for n in self.names} for d in designs]
        if not self.stepped:
            return out
        return _Settler(self, out, score, equality, inequality, miss, fixed).run()

    def swap_distance(self, a: int, b: int) -> int:
        """How many factors two branches give a different range (two for a swap)."""
        return sum(self.branches[a][n] != self.branches[b][n] for n in self.names)


def _satisfied(
    X: np.ndarray, eq: Sequence[_Residual], ineq: Sequence[_Residual], tol: float = LIMIT_TOL
) -> np.ndarray:
    """Which rows satisfy the limits."""
    ok = np.ones(len(X), dtype=bool)
    for kind, residuals in (("eq", eq), ("ineq", ineq)):
        for r in residuals:
            left = np.flatnonzero(ok)
            if len(left):
                v = r.values(X[left])
                ok[left] = np.abs(v) <= tol if kind == "eq" else v >= -tol
    return ok


def _violation(x: np.ndarray, eq: Sequence[_Residual], ineq: Sequence[_Residual]) -> float:
    row = x[None, :]
    total = sum(abs(float(r.values(row)[0])) for r in eq)
    return total + sum(max(0.0, -float(r.values(row)[0])) for r in ineq)


def function_residual(g: Callable[[dict[str, float]], float], names: Sequence[str]) -> _Residual:
    """A constraint function of a design as a residual."""

    def values(X: np.ndarray) -> np.ndarray:
        return np.array([float(g(dict(zip(names, map(float, x))))) for x in X])

    return _Residual(values, names, 0.0)


class _Settler:
    """The work of :meth:`CompiledConstraints.settle`."""

    def __init__(self, compiled, designs, score, equality, inequality, miss, fixed) -> None:
        self.whole = compiled
        self.alone = compiled.per_run()
        self.names = compiled.names
        self.fixed = int(fixed)
        self.X = compiled._rows(designs)
        self.totals = compiled.batch_residuals()
        self.miss = miss

        self.extra_eq = [function_residual(g, self.names) for g in equality]
        self.extra_ineq = [function_residual(h, self.names) for h in inequality]
        everything = range(len(self.alone.constraints))
        self.grids = self.alone._grids(everything, self.alone.bounds)
        box = self.alone._box(self.alone.bounds)
        self.span = np.where(box[:, 1] > box[:, 0], box[:, 1] - box[:, 0], 1.0)
        start = self.X.copy()
        self._score = score or (
            lambda ds: float(np.sum(((self.whole._rows(ds) - start) / self.span) ** 2))
        )
        self._completed: dict[bytes, np.ndarray | None] = {}

    def designs(self, X: np.ndarray) -> list[dict[str, float]]:
        return [dict(zip(self.names, map(float, x))) for x in X]

    def score(self, X: np.ndarray) -> float:
        try:
            value = float(self._score(self.designs(X)))
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
            return np.inf  # undefined there
        return value if np.isfinite(value) else (-np.inf if value == -np.inf else np.inf)

    def excess(self, X: np.ndarray) -> float:
        """By how much the batch limits are missed."""
        total = 0.0
        for kind, g in self.totals:
            v = g(self.designs(X))
            miss = abs(v) if kind == "eq" else max(0.0, -v)
            total += miss if miss > LIMIT_TOL else 0.0
        if self.miss is not None:
            miss = float(self.miss(self.designs(X)))
            total += miss if miss > LIMIT_TOL else 0.0
        return total

    def key(self, X: np.ndarray) -> tuple[float, float]:
        excess = self.excess(X)
        # Where a limit is missed only getting back matters; the score need not be solved for.
        return (excess, 0.0) if excess else (0.0, self.score(X))

    @staticmethod
    def better(a: tuple[float, float], b: tuple[float, float]) -> bool:
        if a[0] != b[0]:
            return a[0] < b[0] - 1e-12
        if not np.isfinite(b[1]):
            return a[1] < b[1]
        return a[1] < b[1] - 1e-9 * max(abs(b[1]), 1e-9)

    def limits(self, branch: int) -> tuple[list[_Residual], list[_Residual]]:
        here = self.alone.branches[branch]
        return [*here.equality, *self.extra_eq], [*here.inequality, *self.extra_ineq]

    def allowed(self, x: np.ndarray) -> bool:
        row = x[None, :]
        return bool(self.alone.mask(row)[0] and _satisfied(row, self.extra_eq, self.extra_ineq)[0])

    def complete(self, x: np.ndarray) -> np.ndarray | None:
        """``x`` if allowed, else with its continuous factors moved so that it is, or None."""
        key = x.tobytes()
        if key not in self._completed:
            self._completed[key] = self._complete(x)
        return self._completed[key]

    def _complete(self, x: np.ndarray) -> np.ndarray | None:
        if self.allowed(x):
            return x
        if len(self.grids) == len(self.names):
            return None
        columns = list(self.grids)
        tried = 0
        for k in range(len(self.alone.branches)):
            box = self.alone._box(self.alone.branches[k])
            if np.any(x[columns] < box[columns, 0]) or np.any(x[columns] > box[columns, 1]):
                continue
            box[columns] = x[columns][:, None]
            moved = _nearest(x, box, *self.limits(k))
            if moved is not None and self.allowed(moved):
                return moved
            tried += 1
            if tried == 4:
                break
        return None

    def run(self) -> list[dict[str, float]]:
        X = self.X
        for i in range(self.fixed, len(X)):
            X[i] = self.nearby(i, X)
        best = self.key(X)
        X, best = self.adjust(X, best)
        for _ in range(4):
            X, best, moved = self.exchange(X, best)
            if not moved:
                break
            X, now = self.adjust(X, best)
            if not self.better(now, best):
                break
            best = now
        if best[0] > 0:
            steps = [str(c) for c in self.whole.constraints if isinstance(c, Steps)]
            limits = "; ".join(str(c) for c in self.whole.batch_limits)
            raise ValueError(
                f"found no batch at allowed values ([{'; '.join(steps)}]) that meets the "
                "requirements on the whole batch" + (f": [{limits}]" if limits else "")
            )
        return self.designs(X)

    def nearby(self, i: int, X: np.ndarray) -> np.ndarray:
        """The best allowed run next to row ``i``, the others as they are."""
        designs = self.designs(X[i : i + 1])
        first = self.alone.branch_of(designs[0])
        others = [k for k in range(len(self.alone.branches)) if k != first]
        for k in [first, *others[:MAX_SEARCHED]]:
            here = self.alone.branches[k]
            grids = self.alone._grids(range(len(self.alone.constraints)), here)
            points = self.alone._grid_points(X[i], self.alone._box(here), grids, *self.limits(k))
            points = [p for p in points if self.allowed(p)]
            if points:
                break
        else:
            steps = "; ".join(str(c) for c in self.whole.constraints if isinstance(c, Steps))
            raise ValueError(
                f"found no run at allowed values ([{steps}]) that satisfies the limits"
            )
        best, value = points[0], None
        for p in points if len(points) > 1 else ():
            trial = X.copy()
            trial[i] = p
            now = self.key(trial)
            if value is None or self.better(now, value):
                best, value = p, now
        return best

    def exchange(
        self, X: np.ndarray, best: tuple[float, float]
    ) -> tuple[np.ndarray, tuple[float, float], bool]:
        """Move steps to their neighbors while that improves the design."""
        moved = False
        for _ in range(100):
            improved = False
            for i in range(self.fixed, len(X)):
                for move in self.alone._grid_moves(X[i], self.grids):
                    x = self.complete(move)
                    if x is None:
                        continue
                    trial = X.copy()
                    trial[i] = x
                    now = self.key(trial)
                    if self.better(now, best):
                        X, best, improved = trial, now, True
                        break  # the other moves were made from the old run
            if self.totals and not improved:
                X, best, improved = self.trade(X, best)
            moved |= improved
            if not improved:
                break
        return X, best, moved

    def trade(
        self, X: np.ndarray, best: tuple[float, float]
    ) -> tuple[np.ndarray, tuple[float, float], bool]:
        """One run takes a step up and another a step down: what a batch limit leaves."""
        for column, values in self.grids.items():
            at = [int(np.argmin(np.abs(values - v))) for v in X[:, column]]
            for i in range(self.fixed, len(X)):
                for j in range(self.fixed, len(X)):
                    if i == j or at[i] + 1 >= len(values) or at[j] < 1:
                        continue
                    trial = X.copy()
                    trial[i, column], trial[j, column] = values[at[i] + 1], values[at[j] - 1]
                    rows = [self.complete(trial[i]), self.complete(trial[j])]
                    if rows[0] is None or rows[1] is None:
                        continue
                    trial[i], trial[j] = rows
                    now = self.key(trial)
                    if self.better(now, best):
                        return trial, now, True
        return X, best, False

    def adjust(
        self, X: np.ndarray, best: tuple[float, float]
    ) -> tuple[np.ndarray, tuple[float, float]]:
        """The continuous factors of every run at once, with the steps held."""
        from scipy.optimize import minimize

        places, ends, branches = [], [], {}
        for i in range(self.fixed, len(X)):
            k = branches[i] = self.alone.branch_of(self.designs(X[i : i + 1])[0])
            box = self.alone._box(self.alone.branches[k])
            for j in range(len(self.names)):
                if j not in self.grids and box[j, 1] > box[j, 0]:
                    places.append((i, j))
                    ends.append(box[j])
        if not places:
            return X, best
        rows, columns = np.array(places).T
        lo, hi = np.array(ends).T

        def to_X(z: np.ndarray) -> np.ndarray:
            new = X.copy()
            new[rows, columns] = np.clip(lo + np.clip(z, 0.0, 1.0) * (hi - lo), lo, hi)
            return new

        constraints: list[dict[str, Any]] = []
        for i, k in branches.items():
            for kind, residuals in zip(("eq", "ineq"), self.limits(k)):
                constraints += [
                    {"type": kind, "fun": lambda z, r=r, i=i: float(r.values(to_X(z)[[i]])[0])}
                    for r in residuals
                ]
        for kind, g in self.totals:
            constraints.append({"type": kind, "fun": lambda z, g=g: g(self.designs(to_X(z)))})
        if self.miss is not None:
            constraints.append(
                {"type": "ineq", "fun": lambda z: -float(self.miss(self.designs(to_X(z))))}
            )
        size = abs(self.score(X))
        size = size if np.isfinite(size) and size > 0 else 1.0

        def objective(z: np.ndarray) -> float:
            value = self.score(to_X(z)) / size
            return value if np.isfinite(value) else 1e6

        try:
            res = minimize(
                objective,
                (X[rows, columns] - lo) / (hi - lo),
                method="SLSQP",
                bounds=[(0.0, 1.0)] * len(places),
                constraints=constraints,
                options={"eps": 1e-6, "ftol": 1e-9, "maxiter": 100},
            )
        except Exception:  # noqa: BLE001 - keep the design as it is
            return X, best
        if not np.all(np.isfinite(res.x)):
            return X, best
        new = to_X(np.asarray(res.x))
        if not all(self.allowed(x) for x in new[self.fixed :]):
            return X, best
        now = self.key(new)
        return (new, now) if self.better(now, best) else (X, best)


def visit_branches(
    compiled: CompiledConstraints,
    visit: Callable[[int], float | None],
    guess: Callable[[int], float],
) -> None:
    """Search the branches: all of them, or with many the ones that look best.

    ``visit(k)`` searches branch ``k`` and returns the value it reached, smaller
    better, or None. ``guess(k)`` is a cheap estimate of that value. With more than
    ``MAX_SEARCHED`` branches, those with the best guesses are searched, and then
    the neighbors of the best one (one factor swapped for another) until none of
    them improves on it.
    """
    n = len(compiled.branches)
    if n <= MAX_SEARCHED:
        for k in range(n):
            visit(k)
        return
    guesses = [guess(k) for k in range(n)]
    order = sorted(range(n), key=lambda k: guesses[k] if np.isfinite(guesses[k]) else np.inf)
    batch, seen = order[: MAX_SEARCHED // 2], set()
    best, at = np.inf, order[0]
    while batch:
        improved = False
        for k in batch:
            seen.add(k)
            value = visit(k)
            if value is not None and value < best:
                best, at, improved = value, k, True
        if not improved and np.isfinite(best):
            return
        near = [k for k in order if k not in seen]
        if np.isfinite(best):
            near = [k for k in near if compiled.swap_distance(k, at) <= 2]
        batch = near[: MAX_SEARCHED // 4]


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
    batch_rules: bool = False,
    batch_size: int | None = None,
) -> CompiledConstraints | None:
    """Check ``constraints`` against a design box and prepare them for a search.

    Returns None when there are none. Raises ``ValueError`` naming the
    constraints that conflict when no run in the box satisfies them all (unless
    ``require_feasible`` is False). ``n_runs`` is the size of the batch being
    designed, for the batch limits; ``predictor`` serves the response limits.
    ``batch_rules`` says that the caller applies the rules on the runs together
    (:mod:`discopt.doe.batch_rules`); without it one of them is a ``ValueError``.
    ``batch_size`` is the number of runs a confidence for the whole batch covers,
    where that differs from ``n_runs``.
    """
    if constraints is None:
        return None
    rules = [str(c) for c in as_list(constraints) if isinstance(c, BatchRule)]
    if rules and not batch_rules:
        raise ValueError(
            f"[{'; '.join(rules)}]: this search chooses runs one at a time and cannot follow a "
            "rule about the runs together; linear_batch_design, symbolic_batch_design, "
            "batch_optimal_experiment and the workbook commands `new` and `extend` can"
        )
    relax_steps = False
    confidence: dict[str, Any] = {"batch_size": batch_size}
    if isinstance(constraints, CompiledConstraints):
        same = {n: (float(lo), float(hi)) for n, (lo, hi) in design_bounds.items()}
        if constraints.bounds == same:
            return constraints
        predictor = constraints.predictor
        n_runs = constraints.n_runs
        relax_steps = constraints._relax_steps
        confidence = constraints._for_confidence()
    constraints = as_list(constraints)
    if not constraints:
        return None
    return CompiledConstraints(
        constraints,
        design_bounds,
        require_feasible=require_feasible,
        n_runs=n_runs,
        predictor=predictor,
        relax_steps=relax_steps,
        **confidence,
    )


def as_list(constraints: Any) -> list[Constraint]:
    """``constraints`` as a list: None is empty, and one constraint may stand alone."""
    if constraints is None:
        return []
    if isinstance(constraints, _KINDS):
        return [constraints]
    if isinstance(constraints, CompiledConstraints):
        return [*constraints._given, *constraints.batch_rules]
    return list(constraints)


def after_runs(constraints: Any, runs: Sequence[Mapping[str, Any]]) -> list[Constraint]:
    """The constraints for the next batch, with ``runs`` taken off every campaign limit.

    ``runs`` are the settings of all earlier runs, measured or planned: a planned
    run will use its share too. Leave out one that will never be made.
    """
    out: list[Constraint] = []
    for c in as_list(constraints):
        if not isinstance(c, Limit) or c.over != "campaign":
            out.append(c)
            continue
        used = 0.0
        if len(runs):
            wanted = set(re.findall(r"(?<![\w.])[^\W\d]\w*", c.expression))
            names = [n for n in runs[0] if n in wanted]
            blank = [n for n in names if any(r.get(n) is None for r in runs)]
            if blank:
                raise ValueError(f"constraint {str(c)!r}: an earlier run has no value for {blank}")
            X = [[float(r[n]) for n in names] for r in runs]
            values = _expression_function(c, names)(np.array(X, dtype=float))
            if not np.all(np.isfinite(values)):
                raise ValueError(f"constraint {str(c)!r} is undefined at an earlier run")
            used = float(np.sum(values))
        assert c.upper is not None
        left = c.upper - used
        out.append(
            _Remaining(c.expression, None, left, name=c.name, over="batch", origin=c, used=used)
        )
    return out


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
        if isinstance(c, (_Remaining, _Share)):
            c = c.origin
        if isinstance(c, Limit):
            item = {"kind": "limit", "expression": c.expression, "over": c.over}
            item |= {"lower": c.lower, "upper": c.upper, "name": c.name}
        elif isinstance(c, ResponseLimit):
            item = {"kind": "response", "response": c.response, "confidence": c.confidence}
            item |= {"lower": c.lower, "upper": c.upper, "name": c.name}
            for option in ("whole_batch", "measured", "throughout"):
                item[option] = getattr(c, option) or None
        elif isinstance(c, AvoidFailures):
            item = {"kind": "avoid_failures", "at_least": c.at_least, "name": c.name}
            item |= {"completed": [dict(r) for r in c.completed]}
            item |= {"failed": [dict(r) for r in c.failed]}
        elif isinstance(c, NotTogether):
            item = {"kind": "not_together", "factors": list(c.factors), "tol": c.tol}
            item["name"] = c.name
        elif isinstance(c, PresentCount):
            item = {"kind": "present_count", "factors": list(c.factors), "at_least": c.at_least}
            item |= {"at_most": c.at_most, "tol": c.tol}
            item |= {"present_from": c.present_from, "name": c.name}
        elif isinstance(c, AbsentOr):
            item = {"kind": "absent_or", "factor": c.factor, "lower": c.lower, "upper": c.upper}
            item |= {"tol": c.tol, "name": c.name}
        elif isinstance(c, IfThen):
            item = {"kind": "if_then", "condition": c.condition, "requirement": c.requirement}
            item |= {"tol": c.tol, "present_from": c.present_from, "name": c.name}
        elif isinstance(c, Steps):
            item = {"kind": "steps", "factor": c.factor, "step": c.step, "name": c.name}
            item["values"] = None if c.values is None else list(c.values)
            item["start"] = c.start or None
        elif isinstance(c, BatchRule):
            item = rule_to_spec(c)
        else:
            raise TypeError(f"not a constraint: {c!r}")
        out.append({k: v for k, v in item.items() if v is not None})
    return out


_SPEC_KEYS = {
    "limit": {"expression", "lower", "upper", "name", "over"},
    "response": {"response", "lower", "upper", "confidence", "name"}
    | {"whole_batch", "measured", "throughout"},
    "avoid_failures": {"completed", "failed", "at_least", "name"},
    "not_together": {"factors", "tol", "name"},
    "present_count": {"factors", "at_least", "at_most", "tol", "present_from", "name"},
    "absent_or": {"factor", "lower", "upper", "tol", "name"},
    "if_then": {"condition", "requirement", "tol", "present_from", "name"},
    "steps": {"factor", "step", "values", "start", "name"},
    **RULE_KEYS,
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
        if isinstance(value, Mapping):
            return {names.get(k, k): v for k, v in value.items()}
        return [rename(v) if isinstance(v, Mapping) else names.get(v, v) for v in value]

    fields = ("expression", "response", "factors", "factor", "condition", "requirement")
    fields += ("settings", "completed", "failed")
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
            elif kind == "avoid_failures":
                out.append(AvoidFailures(**kwargs))
            elif kind == "absent_or":
                out.append(AbsentOr(**kwargs))
            elif kind == "if_then":
                out.append(IfThen(**kwargs))
            elif kind == "steps":
                out.append(Steps(**kwargs))
            elif kind in RULE_KEYS:
                out.append(rule_from_spec(kind, kwargs))
            else:
                rule = NotTogether if kind == "not_together" else PresentCount
                out.append(rule(*kwargs.pop("factors", ()), **kwargs))
        except TypeError as e:
            raise ValueError(f"constraint {item!r}: {e}") from e
    return out


_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_COUNT = re.compile(
    r"^(?:(at most|at least|exactly|up to|no more than)\s+(\d+)|(\d+)\s*(?:to|-)\s*(\d+))"
    r"\s+of\s*(?:these)?\s*:?\s+(.+)$",
    flags=re.IGNORECASE,
)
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
    ``y <= 6 (confidence 0.95 for the batch)``           with ``whole_batch=True``
    ``y <= 6 (confidence 0.95, measured)``               with ``measured=True``
    ``C_B <= 0.4 (throughout)``                          with ``throughout=True``
    ``not together: A, B``                               :class:`NotTogether`
    ``not together: A, B (absent: up to 0.1)``           with ``tol=0.1``
    ``A absent or 5 <= A <= 20``                         :class:`AbsentOr`
    ``at most 3 of: A, B, C, D, E``                      :class:`PresentCount`
    ``exactly 2 of: A, B, C (present: from 5)``          with ``present_from=5``
    ``if A present then B present (present: from 5)``    :class:`IfThen`
    ``if T > 80 then p >= 2``                            :class:`IfThen`
    ``3*A + 12*B <= 2000 (campaign)``                    earlier runs count too
    ``T in steps of 5``                                  :class:`Steps`
    ``T in steps of 5 from 22``                          22, 27, 32, ...
    ``n whole number``                                   steps of 1
    ``vial one of: 2, 5, 20``                            ``values=[2, 5, 20]``
    ``T hard to change: 3 setups, variance ratio 2``     :class:`HardToChange`
    ``T hard to change: 4 runs per setup``               as few setups as that allows
    ``at most 4 distinct recipes``                       :class:`DistinctRecipes`
    ``at least 2 replicates``                            :class:`DistinctRecipes`
    ``T changes by at most 10 between runs``             :class:`MaxChange`
    ``clean after dye at most 2 times``                  :class:`CleanAfter`
    ``runs at least 0.1 apart``                          :class:`MinDistance`
    ``include 2 at T=300, p=1``                          :class:`Required`
    ===================================================  ======================

    A name on its own is a response when ``responses`` has it, or when a
    confidence is given; a name that is also in ``factors`` is a factor. The
    text ``str()`` gives for a constraint reads back as that constraint, except for
    :class:`AvoidFailures`, which comes from runs.
    """
    raw = " ".join(str(text).split())
    try:
        batch_rule = read_rule(raw)
    except ValueError as e:
        raise ValueError(f"cannot read the constraint {raw!r}: {e}") from None
    if batch_rule is not None:
        return batch_rule
    body, over, tol, present = raw, "run", 0.0, None
    response_notes: dict[str, Any] | None = None
    note = _NOTE.search(body)
    if note:
        words = note.group(1).lower()
        amounts = re.fullmatch(
            rf"(?:(?:absent:?\s*(?:up to\s*)?|tol\s*=?\s*)({_NUMBER}))?\s*[;,]?\s*"
            rf"(?:present:?\s*(?:from\s*)?({_NUMBER}))?",
            words,
        )
        if words in ("batch", "over batch", "over the batch", "total over the batch"):
            over = "batch"
        elif words in ("campaign", "over campaign", "over the campaign", "total over the campaign"):
            over = "campaign"
        elif words in ("run", "each run", "per run"):
            pass
        elif (response_notes := _response_notes(words)) is not None:
            pass
        elif words and amounts:
            tol = float(amounts.group(1) or 0.0)
            present = None if amounts.group(2) is None else float(amounts.group(2))
        else:
            note = None  # parentheses of the expression
        if note:
            body = body[: note.start()].strip()

    name = None
    named = re.match(r"^([^:<>=]+?)\s*:\s*(.+)$", body)
    if named and not re.search(
        r"^not together$|^if\s|\sof(\s+these)?$", named.group(1), flags=re.IGNORECASE
    ):
        name, body = named.group(1), named.group(2)

    try:
        steps = _read_steps(body, name)
        if steps is not None:
            if note:
                raise ValueError("a rule about allowed values takes no note in parentheses")
            return steps
        rule = _read_rule(body, tol, present, name)
        if rule is not None:
            if over != "run" or response_notes:
                raise ValueError("a rule about factors takes no batch or confidence note")
            return rule
        if tol or present is not None:
            raise ValueError("only a rule about factors takes an amount that counts as absent")
        quantity, lower, upper = _read_limits(body)
        is_response = quantity in responses and quantity not in factors
        if is_response or (response_notes and quantity not in factors):
            if over != "run":
                raise ValueError(
                    "a limit on a response applies to each run, not to the batch; write "
                    "'(confidence 0.95 for the batch)' for a confidence that all runs satisfy it"
                )
            return ResponseLimit(quantity, lower, upper, name=name, **(response_notes or {}))
        if response_notes:
            what = "confidence" if "confidence" in response_notes else next(iter(response_notes))
            raise ValueError(f"{quantity!r} is a factor; a {what} note needs a response")
        return Limit(quantity, lower, upper, name=name, over=over)
    except ValueError as e:
        raise ValueError(f"cannot read the constraint {raw!r}: {e}") from None


def _response_notes(words: str) -> dict[str, Any] | None:
    """The options of a :class:`ResponseLimit` that a note states; None if it states others."""
    out: dict[str, Any] = {}
    for part in re.split(r"\s*[,;]\s*(?:and\s+)?", words):
        found = re.fullmatch(
            rf"confidence:?\s*({_NUMBER})\s*(%?)"
            r"(?:\s+(?:for|over)\s+(?:the\s+|each\s+)?(whole\s+batch|batch|run))?",
            part,
        )
        if found:
            out["confidence"] = float(found.group(1)) / (100.0 if found.group(2) else 1.0)
            if (found.group(3) or "run") != "run":
                out["whole_batch"] = True
        elif re.fullmatch(r"measured(?:\s+values?)?", part):
            out["measured"] = True
        elif re.fullmatch(r"throughout(?:\s+the\s+run)?", part):
            out["throughout"] = True
        else:
            return None
    return out


def _read_steps(body: str, name: str | None) -> Steps | None:
    """The allowed values that ``body`` states, or None when it states something else."""
    factor = r"^([^\W\d]\w*)\s+"
    found = re.match(
        rf"{factor}(?:in\s+)?(?:steps|multiples)\s+of\s+({_NUMBER})(?:\s+from\s+({_NUMBER}))?$",
        body,
        flags=re.IGNORECASE,
    )
    if found:
        start = float(found.group(3) or 0.0)
        return Steps(found.group(1), float(found.group(2)), start=start, name=name)
    found = re.match(rf"{factor}(?:is\s+)?(?:a\s+)?whole(?:\s+numbers?)?$", body, flags=re.I)
    if found:
        return Steps(found.group(1), 1.0, name=name)
    found = re.match(rf"{factor}(?:is\s+)?(?:one\s+of|in)\s*:?\s+(.+)$", body, flags=re.I)
    if found is None:
        return None
    values = [
        v for v in re.split(r"\s*,\s*(?:or\s+)?|\s+or\s+", found.group(2).strip("{}[] ")) if v
    ]
    if not values or not all(re.fullmatch(_NUMBER, v) for v in values):
        raise ValueError("write 'T in steps of 5' or 'T one of: 2, 5, 20', with numbers")
    return Steps(found.group(1), values=tuple(map(float, values)), name=name)


def _read_rule(body: str, tol: float, present: float | None, name: str | None) -> Any:
    """The rule about factors that ``body`` states, or None when it states a limit."""

    def members(text: str) -> list[str]:
        return [f for f in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", text) if f]

    found = re.match(r"^if\s+(.+?)(?:\s*,?\s+then\s+|\s*,\s*)(.+)$", body, flags=re.IGNORECASE)
    if found:
        return IfThen(*found.groups(), tol=tol, present_from=present, name=name)
    found = _COUNT.match(body)
    if found:
        word, k, low, high, names = found.groups()
        if word is None:
            count = {"at_least": int(low), "at_most": int(high)}
        else:
            key = {"at least": "at_least", "exactly": "exactly"}.get(word.lower(), "at_most")
            count = {key: int(k)}
        return PresentCount(*members(names), **count, tol=tol, present_from=present, name=name)
    found = re.match(r"^not together\s*:?\s*(.+)$", body, flags=re.IGNORECASE)
    alone = re.match(r"^(\w+)\s+(?:is\s+)?absent,?\s+or\s+(.+)$", body, flags=re.IGNORECASE)
    if (found or alone) and present is not None:
        raise ValueError("this rule takes no amount that counts as present")
    if found:
        return NotTogether(*members(found.group(1)), tol=tol, name=name)
    if alone:
        quantity, lower, upper = _read_limits(alone.group(2))
        if quantity != alone.group(1):
            raise ValueError(f"write '{alone.group(1)} absent or 5 <= {alone.group(1)} <= 20'")
        if lower is None:
            raise ValueError("give the smallest amount used when it is present")
        return AbsentOr(quantity, lower, upper, tol=tol, name=name)
    return None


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
