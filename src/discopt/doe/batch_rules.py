"""Rules on the set of runs in a batch, and the search that designs under them.

A limit or a presence rule (:mod:`discopt.doe.constraints`) judges one run at a time.
The rules here are about the runs together: which ones share a setup of a
hard-to-change factor, how many different recipes there are, how far apart they lie, in
what order they are made, and which runs have to be among them. They go in the same
``constraints=`` list.

Such a rule ties runs to each other, so no run can be chosen alone.
:class:`BatchSearch` starts from the design without the rules, forces it into their form,
and then improves the whole batch: it moves one setting, one setup or one recipe
at a time, and all the continuous settings at once.

This module needs only numpy and scipy, so it also runs in the browser build.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from discopt.doe.setups import (
    MIN_SETUP_DOF,
    check_ratio,
    grouped_information,
    per_response,
    setup_dof,
)

TOL = 1e-6


def _text(value: float) -> str:
    # 17 digits when fewer would not read back as the same number.
    short = f"{value:g}"
    return short if float(short) == value else repr(float(value))


def _names(what: str, factors: Sequence[Any]) -> tuple[str, ...]:
    if not all(isinstance(f, str) for f in factors):
        raise TypeError(f"{what} takes factor names: {what}('A', 'B')")
    if not factors or len(set(factors)) != len(factors):
        raise ValueError(f"{what} needs one or more different factors, got {factors}")
    return tuple(factors)


def _count(what: str, value: Any, least: int) -> int:
    if isinstance(value, bool) or int(value) != value or value < least:
        raise ValueError(f"{what} must be a whole number of {least} or more, got {value!r}")
    return int(value)


class BatchRule:
    """Base of the rules on the set of runs."""

    name: str | None
    _factors: tuple[str, ...] = ()

    def _named(self, text: str) -> str:
        return f"{self.name}: {text}" if self.name else text


@dataclass(frozen=True, init=False)
class HardToChange(BatchRule):
    """Factors that are set once for several runs.

    ``HardToChange("T", setups=3)`` allows three settings of the furnace, each shared by
    the runs made in it. With several factors, ``HardToChange("T", "P", setups=3)``,
    they are all set together.

    Runs of one setup share its error as well. ``variance_ratio`` is the
    variance of that error over the variance of one run around it; the design, the
    predicted precision and the fit of a workbook use it. It is usually not
    known beforehand, so the result says how much the design depends on it. Use 0 for equipment
    that only holds the factor at one value and adds no error, such as a plate at one
    temperature.

    Parameters
    ----------
    *factors : str
    setups : int, optional
        The most times the factors can be set. A setting used twice counts twice.
    runs_per_setup : int, optional
        The most runs in one setup. Without ``setups`` the batch gets as few setups as
        this allows.
    variance_ratio : float, default 1.0
    """

    factors: tuple[str, ...]
    setups: int | None
    runs_per_setup: int | None
    variance_ratio: float
    name: str | None

    def __init__(
        self,
        *factors: str,
        setups: int | None = None,
        runs_per_setup: int | None = None,
        variance_ratio: float = 1.0,
        name: str | None = None,
    ) -> None:
        if setups is None and runs_per_setup is None:
            raise ValueError("HardToChange needs setups, runs_per_setup or both")
        put = object.__setattr__
        put(self, "factors", _names("HardToChange", factors))
        put(self, "setups", None if setups is None else _count("setups", setups, 1))
        size = None if runs_per_setup is None else _count("runs_per_setup", runs_per_setup, 1)
        put(self, "runs_per_setup", size)
        put(self, "variance_ratio", check_ratio(variance_ratio))
        put(self, "name", name)

    @property
    def _factors(self) -> tuple[str, ...]:  # type: ignore[override]
        return self.factors

    def n_setups(self, n_runs: int) -> int:
        """How many setups a batch of ``n_runs`` gets."""
        fewest = 1 if self.runs_per_setup is None else -(-n_runs // self.runs_per_setup)
        return fewest if self.setups is None else min(self.setups, n_runs)

    def __str__(self) -> str:
        notes = [] if self.setups is None else [f"at most {self.setups} setups"]
        if self.runs_per_setup is not None:
            notes.append(f"at most {self.runs_per_setup} runs per setup")
        notes.append(f"variance ratio {_text(self.variance_ratio)}")
        return self._named(f"{', '.join(self.factors)} hard to change ({'; '.join(notes)})")


@dataclass(frozen=True)
class DistinctRecipes(BatchRule):
    """At most so many different runs in a batch, or at least so many repeats.

    ``DistinctRecipes(at_most=4)`` makes a batch of any size from four recipes.
    ``DistinctRecipes(replicates=2)`` asks for two or more runs that repeat another
    one, which measure the run error without trusting the model.
    """

    at_most: int | None = None
    replicates: int | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if (self.at_most is None) == (self.replicates is None):
            raise ValueError("DistinctRecipes needs at_most or replicates, not both")
        if self.at_most is not None:
            object.__setattr__(self, "at_most", _count("at_most", self.at_most, 1))
        else:
            object.__setattr__(self, "replicates", _count("replicates", self.replicates, 1))

    def most(self, n_runs: int) -> int:
        """The most distinct recipes among ``n_runs`` runs."""
        return self.at_most if self.at_most is not None else n_runs - int(self.replicates or 0)

    def __str__(self) -> str:
        if self.at_most is not None:
            return self._named(f"at most {self.at_most} distinct recipes")
        return self._named(f"at least {self.replicates} replicates")


@dataclass(frozen=True)
class MaxChange(BatchRule):
    """A factor changes by at most ``by`` from one run to the next, in run order."""

    factor: str
    by: float
    name: str | None = None

    def __post_init__(self) -> None:
        _names("MaxChange", (self.factor,))
        object.__setattr__(self, "by", float(self.by))
        if not (np.isfinite(self.by) and self.by > 0):
            raise ValueError(f"MaxChange needs a finite change above 0, got {self.by}")

    @property
    def _factors(self) -> tuple[str, ...]:  # type: ignore[override]
        return (self.factor,)

    def __str__(self) -> str:
        return self._named(f"{self.factor} changes by at most {_text(self.by)} between runs")


@dataclass(frozen=True, init=False)
class CleanAfter(BatchRule):
    """At most so many times cleaning after some materials.

    Cleaning is needed when a run without one of ``factors`` follows a run with
    it. ``CleanAfter("dye", at_most=1)`` puts the runs with the dye together. An amount up
    to ``tol`` counts as absent.
    """

    factors: tuple[str, ...]
    at_most: int
    tol: float
    name: str | None

    def __init__(
        self, *factors: str, at_most: int, tol: float = 0.0, name: str | None = None
    ) -> None:
        put = object.__setattr__
        put(self, "factors", _names("CleanAfter", factors))
        put(self, "at_most", _count("at_most", at_most, 0))
        put(self, "tol", float(tol))
        if not (np.isfinite(self.tol) and self.tol >= 0):
            raise ValueError(f"tol must be finite and >= 0, got {tol}")
        put(self, "name", name)

    @property
    def _factors(self) -> tuple[str, ...]:  # type: ignore[override]
        return self.factors

    def __str__(self) -> str:
        text = f"clean after {', '.join(self.factors)} at most {self.at_most} times"
        return self._named(text + (f" (absent: up to {_text(self.tol)})" if self.tol else ""))


@dataclass(frozen=True)
class MinDistance(BatchRule):
    """Any two runs of a batch lie at least ``distance`` apart.

    The distance is measured with every factor scaled to run from 0 to 1 over its bounds, so
    it is at most the square root of the number of factors. Repeats asked for by
    :class:`DistinctRecipes` or :class:`Required` are left out of it.
    """

    distance: float
    name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "distance", float(self.distance))
        if not (np.isfinite(self.distance) and self.distance > 0):
            raise ValueError(f"MinDistance needs a finite distance above 0, got {self.distance}")

    def __str__(self) -> str:
        return self._named(f"runs at least {_text(self.distance)} apart")


@dataclass(frozen=True, init=False)
class Required(BatchRule):
    """Runs that every batch has to include, such as controls or a standard recipe.

    ``Required({"T": 300, "P": 1}, times=2)`` takes two runs of the batch; the
    others are designed around what these tell. A required run may break a limit on one
    run, since you asked for it, but counts in the limits on a batch or campaign.
    """

    settings: tuple[tuple[str, float], ...]
    times: int
    name: str | None

    def __init__(
        self, settings: Mapping[str, float], times: int = 1, name: str | None = None
    ) -> None:
        items = tuple((str(k), float(v)) for k, v in dict(settings).items())
        if not items or not all(np.isfinite(v) for _, v in items):
            raise ValueError("Required needs a finite value for every factor")
        object.__setattr__(self, "settings", items)
        object.__setattr__(self, "times", _count("times", times, 1))
        object.__setattr__(self, "name", name)

    @property
    def _factors(self) -> tuple[str, ...]:  # type: ignore[override]
        return tuple(k for k, _ in self.settings)

    def __str__(self) -> str:
        at = ", ".join(f"{k}={_text(v)}" for k, v in self.settings)
        return self._named(f"include {self.times} at {at}")


BATCH_RULES = (HardToChange, DistinctRecipes, MaxChange, CleanAfter, MinDistance, Required)
ORDER_RULES = (MaxChange, CleanAfter)
_SPEC = {
    "hard_to_change": (HardToChange, ("setups", "runs_per_setup", "variance_ratio", "name")),
    "distinct_recipes": (DistinctRecipes, ("at_most", "replicates", "name")),
    "max_change": (MaxChange, ("factor", "by", "name")),
    "clean_after": (CleanAfter, ("at_most", "tol", "name")),
    "min_distance": (MinDistance, ("distance", "name")),
    "required": (Required, ("settings", "times", "name")),
}
SPEC_KEYS = {
    kind: set(keys) | ({"factors"} if cls in (HardToChange, CleanAfter) else set())
    for kind, (cls, keys) in _SPEC.items()
}


def rule_to_spec(rule: BatchRule) -> dict[str, Any]:
    """A rule as a plain dict, which JSON can store."""
    kind, keys = next((k, v[1]) for k, v in _SPEC.items() if type(rule) is v[0])
    item: dict[str, Any] = {"kind": kind}
    if isinstance(rule, (HardToChange, CleanAfter)):
        item["factors"] = list(rule.factors)
    for key in keys:
        value = getattr(rule, key)
        item[key] = dict(value) if key == "settings" else value
    return item


def rule_from_spec(kind: str, kwargs: Mapping[str, Any]) -> BatchRule:
    """The rule described by :func:`rule_to_spec`, without its ``kind``."""
    kwargs = dict(kwargs)
    return _SPEC[kind][0](*kwargs.pop("factors", ()), **kwargs)


_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def read_rule(text: str) -> BatchRule | None:
    """The rule that ``text`` states, or None when it states something else."""
    rule = _read(text, None)
    named = re.match(r"^([^:<>=]+?)\s*:\s*(.+)$", text)
    if rule is None and named:
        rule = _read(named.group(2), named.group(1))
    return rule


def _read(text: str, name: str | None) -> BatchRule | None:
    def match(pattern: str) -> re.Match[str] | None:
        return re.match(pattern + "$", text, flags=re.IGNORECASE)

    def members(names: str) -> list[str]:
        return [f for f in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", names) if f]

    found = match(r"^([\w ,]+?)\s+(?:is\s+|are\s+)?hard to change\s*[:,(]?\s*(.*?)\)?")
    if found:
        given: dict[str, Any] = {}
        for part in filter(None, re.split(r"\s*[;,]\s*(?:and\s+)?|\s+and\s+", found.group(2))):
            p = re.fullmatch(
                rf"(?:(?:at most\s+)?(\d+)\s+(setups?|runs? per setup))"
                rf"|variance ratio\s*=?\s*({_NUMBER})",
                part,
                flags=re.IGNORECASE,
            )
            if p is None:
                raise ValueError(
                    f"{part!r}: write 'T hard to change: 3 setups, 4 runs per setup, "
                    "variance ratio 1'"
                )
            if p.group(3) is not None:
                given["variance_ratio"] = float(p.group(3))
            else:
                per = "per" in p.group(2).lower()
                given["runs_per_setup" if per else "setups"] = int(p.group(1))
        return HardToChange(*members(found.group(1)), name=name, **given)
    found = match(r"^at most\s+(\d+)\s+(?:distinct|different)\s+(?:recipes?|runs?)")
    if found:
        return DistinctRecipes(at_most=int(found.group(1)), name=name)
    found = match(r"^at least\s+(\d+)\s+(?:replicates?|repeats?)(?:\s+runs?)?")
    if found:
        return DistinctRecipes(replicates=int(found.group(1)), name=name)
    found = match(rf"^(\w+)\s+changes?\s+(?:by\s+)?at most\s+({_NUMBER})(?:\s+(?:between|from).*)?")
    if found:
        return MaxChange(found.group(1), float(found.group(2)), name=name)
    found = match(
        r"^clean(?:ing)?\s+after\s+([\w ,]+?)\s*[:,]?\s+at most\s+(?:(\d+)(?:\s+times?)?|(once))"
        rf"(?:\s*\(absent:?\s*(?:up to\s*)?({_NUMBER})\))?"
    )
    if found:
        times = 1 if found.group(3) else int(found.group(2))
        tol = float(found.group(4) or 0.0)
        return CleanAfter(*members(found.group(1)), at_most=times, tol=tol, name=name)
    found = match(rf"^runs\s+at least\s+({_NUMBER})\s+apart")
    if found:
        return MinDistance(float(found.group(1)), name=name)
    found = match(r"^include\s+(?:(\d+)\s+)?(?:runs?\s+)?(?:at\s+)?(\w+\s*=.+)")
    if found:
        settings = {}
        for part in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", found.group(2)):
            one = re.fullmatch(rf"(\w+)\s*=\s*({_NUMBER})", part)
            if one is None:
                raise ValueError(f"{part!r}: write 'include 2 at T=300, P=1'")
            settings[one.group(1)] = float(one.group(2))
        return Required(settings, times=int(found.group(1) or 1), name=name)
    return None


def check_rules(rules: Sequence[BatchRule], bounds: Mapping[str, Any], n_runs: int) -> None:
    """Raise ``ValueError`` when a rule does not fit the factors or the number of runs."""
    for rule in rules:
        unknown = [f for f in rule._factors if f not in bounds]
        if unknown:
            raise ValueError(f"constraint {str(rule)!r}: unknown factor(s) {unknown}")
        if isinstance(rule, Required):
            missing = [n for n in bounds if n not in rule._factors]
            if missing:
                raise ValueError(f"constraint {str(rule)!r}: give a value for {missing} too")
            for f, v in rule.settings:
                lo, hi = map(float, bounds[f])
                slack = 1e-9 * max(abs(lo), abs(hi), hi - lo)
                if not lo - slack <= v <= hi + slack:
                    raise ValueError(
                        f"constraint {str(rule)!r}: {f}={v:g} is outside its bounds "
                        f"[{lo:g}, {hi:g}]"
                    )
        if isinstance(rule, HardToChange) and rule.setups and rule.runs_per_setup:
            if rule.setups * rule.runs_per_setup < n_runs:
                raise ValueError(
                    f"constraint {str(rule)!r} leaves room for "
                    f"{rule.setups * rule.runs_per_setup} runs, not {n_runs}"
                )
        if isinstance(rule, DistinctRecipes) and rule.most(n_runs) < 1:
            raise ValueError(f"constraint {str(rule)!r} needs more than {n_runs} runs")
    if sum(isinstance(r, HardToChange) for r in rules) > 1:
        raise ValueError(
            "only one HardToChange rule per design: list the factors that are set "
            "together in one rule"
        )
    needed = sum(r.times for r in rules if isinstance(r, Required))
    if needed > n_runs:
        raise ValueError(f"the required runs take {needed} runs, and the batch has {n_runs}")


@dataclass
class BatchPlan:
    """A batch found by :class:`BatchSearch`, in run order."""

    X: np.ndarray
    setups: list[int] | None
    fim: np.ndarray
    notes: list[str] = field(default_factory=list)


@dataclass
class _State:
    X: np.ndarray
    group: np.ndarray
    pinned: np.ndarray
    key: tuple[float, float] = (np.inf, np.inf)

    def take(self, order: Any) -> _State:
        return _State(self.X[order], self.group[order], self.pinned[order])

    def with_rows(self, rows: Mapping[int, np.ndarray]) -> _State:
        X = self.X.copy()
        for i, x in rows.items():
            X[i] = x
        return _State(X, self.group, self.pinned)


class BatchSearch:
    """Designs one batch under rules on the set of runs.

    Parameters
    ----------
    compiled : CompiledConstraints
        With the rules in ``compiled.batch_rules``.
    n_runs : int
    jacobian : callable
        ``x -> (responses, parameters)`` array, divided by the run error.
    prior : array
        Information from earlier runs.
    score : callable
        Of a Fisher information; smaller is better, and on a logarithmic scale.
    ridge : array
        A little information on each parameter, for the designs that miss some.
    equality, inequality : sequences of callable
        Further ``g(design) == 0`` and ``h(design) >= 0`` on every run.
    """

    def __init__(
        self,
        compiled: Any,
        n_runs: int,
        jacobian: Callable[[np.ndarray], np.ndarray],
        prior: np.ndarray,
        score: Callable[[np.ndarray], float],
        ridge: np.ndarray,
        *,
        equality: Sequence[Callable[[dict[str, float]], float]] = (),
        inequality: Sequence[Callable[[dict[str, float]], float]] = (),
        seed: int = 0,
    ) -> None:
        from discopt.doe.constraints import function_residual

        self.n = int(n_runs)
        self.names = list(compiled.names)
        self.rules = list(compiled.batch_rules)
        self.whole = compiled
        self.alone = compiled.per_run()
        self.jacobian, self.prior, self.score = jacobian, np.asarray(prior, float), score
        self.ridge = np.diag(np.asarray(ridge, float))
        self.rng = np.random.default_rng(seed)
        self.extra_eq = [function_residual(g, self.names) for g in equality]
        self.extra_ineq = [function_residual(h, self.names) for h in inequality]
        self.box = np.array([compiled.bounds[n] for n in self.names], dtype=float)
        width = self.box[:, 1] - self.box[:, 0]
        self.span = np.where(width > 0, width, 1.0)
        self.grids = self.alone._grids(range(len(self.alone.constraints)), self.alone.bounds)
        if not self.alone.stepped:
            self.grids = {}
        self.totals = compiled.batch_residuals()
        self.hard_rule = next((r for r in self.rules if isinstance(r, HardToChange)), None)
        self.hard = [self.names.index(f) for f in self.hard_rule.factors] if self.hard_rule else []
        self.easy = [j for j in range(len(self.names)) if j not in self.hard]
        self.ratio = self.hard_rule.variance_ratio if self.hard_rule else 0.0
        self.capacity = (self.hard_rule and self.hard_rule.runs_per_setup) or self.n
        self.most_distinct = min(
            [r.most(self.n) for r in self.rules if isinstance(r, DistinctRecipes)] or [self.n]
        )
        self.repeats_wanted = any(isinstance(r, DistinctRecipes) for r in self.rules)
        self.distance = max([r.distance for r in self.rules if isinstance(r, MinDistance)] or [0.0])
        self.changes = [
            (self.names.index(r.factor), r.by) for r in self.rules if isinstance(r, MaxChange)
        ]
        self.cleans = [
            ([self.names.index(f) for f in r.factors], r.tol, r.at_most)
            for r in self.rules
            if isinstance(r, CleanAfter)
        ]
        self.ordered = bool(self.changes or self.cleans)
        self.required = np.array(
            [
                [dict(r.settings)[n] for n in self.names]
                for r in self.rules
                if isinstance(r, Required)
                for _ in range(r.times)
            ]
        ).reshape(-1, len(self.names))
        self._rows: dict[bytes, np.ndarray] = {}
        self._completed: dict[tuple, np.ndarray | None] = {}
        self._pool: np.ndarray | None = None

    # -- judging a batch ----------------------------------------------------------

    def row(self, x: np.ndarray) -> np.ndarray:
        """The sensitivities of one run, remembered."""
        key = x.tobytes()
        if key not in self._rows:
            if len(self._rows) > 100_000:
                self._rows.clear()
            self._rows[key] = np.atleast_2d(np.asarray(self.jacobian(x), dtype=float))
        return self._rows[key]

    def information(self, X: np.ndarray, group: np.ndarray, ratio: float | None = None):
        J = np.array([self.row(x) for x in X])
        M = grouped_information(J, group, self.ratio if ratio is None else ratio)
        return self.prior + M

    def value(self, fim: np.ndarray) -> float:
        try:
            v = float(self.score(fim + self.ridge))
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
            return np.inf
        return v if not np.isnan(v) else np.inf

    def _designs(self, X: np.ndarray) -> list[dict[str, float]]:
        return [dict(zip(self.names, map(float, x))) for x in X]

    def distinct(self, X: np.ndarray) -> int:
        return len(np.unique(np.round((X - self.box[:, 0]) / self.span, 9), axis=0))

    def _pairs(self, X: np.ndarray, pinned: np.ndarray) -> tuple[np.ndarray, ...]:
        """The pairs that have to be apart, and the distance of each."""
        i, k = np.triu_indices(len(X), 1)
        d = np.sqrt(np.sum(((X[i] - X[k]) / self.span) ** 2, axis=1))
        keep = ~(pinned[i] & pinned[k])
        if self.repeats_wanted:
            keep &= d > 1e-9
        return i[keep], k[keep], d[keep]

    def miss(self, s: _State) -> float:
        """By how much the rules and the batch limits are missed."""
        X, total = s.X, 0.0
        if self.totals:
            designs = self._designs(X)
            for kind, g in self.totals:
                v = g(designs)
                v = abs(v) if kind == "eq" else max(0.0, -v)
                total += v if v > TOL else 0.0
        if self.most_distinct < self.n:
            total += max(0, self.distinct(X) - self.most_distinct)
        if self.distance and len(X) > 1:
            short = np.clip(self.distance - self._pairs(X, s.pinned)[2], 0.0, None)
            total += float(np.sum(short[short > TOL]))
        for j, by in self.changes:
            over = np.abs(np.diff(X[:, j])) - by
            over = over[over > TOL * self.span[j]]
            total += float(np.sum(over)) / self.span[j]
        for columns, tol, at_most in self.cleans:
            total += max(0, self.cleanings(X, columns, tol) - at_most)
        return total

    @staticmethod
    def cleanings(X: np.ndarray, columns: Sequence[int], tol: float) -> int:
        present = X[:, columns] > tol
        return int(np.sum(np.any(present[:-1] & ~present[1:], axis=1)))

    def judge(self, s: _State) -> _State:
        miss = self.miss(s)
        s.key = (miss, self.value(self.information(s.X, s.group)))
        return s

    @staticmethod
    def better(a: tuple[float, float], b: tuple[float, float]) -> bool:
        if abs(a[0] - b[0]) > 1e-10:
            return a[0] < b[0]
        return a[1] < b[1] - 1e-8 * max(1.0, abs(b[1])) if np.isfinite(b[1]) else a[1] < b[1]

    # -- single runs --------------------------------------------------------------

    def limits(self, branch: int) -> tuple[list[Any], list[Any]]:
        here = self.alone.branches[branch]
        return [*here.equality, *self.extra_eq], [*here.inequality, *self.extra_ineq]

    def allowed(self, x: np.ndarray) -> bool:
        from discopt.doe.constraints import _satisfied

        row = x[None, :]
        if np.any(x < self.box[:, 0] - 1e-9 * self.span) or np.any(
            x > self.box[:, 1] + 1e-9 * self.span
        ):
            return False
        return bool(self.alone.mask(row)[0] and _satisfied(row, self.extra_eq, self.extra_ineq)[0])

    def complete(self, x: np.ndarray, hold: Sequence[int] = ()) -> np.ndarray | None:
        """The allowed run nearest ``x`` with the ``hold`` columns as they are, or None."""
        x = np.clip(x, self.box[:, 0], self.box[:, 1])
        key = (x.tobytes(), tuple(hold))
        if key not in self._completed:
            self._completed[key] = self._complete(x, list(hold))
        return self._completed[key]

    def _complete(self, x: np.ndarray, hold: list[int]) -> np.ndarray | None:
        from discopt.doe.constraints import _nearest

        if self.allowed(x):
            return x
        if len(hold) == len(self.names):
            return None
        free = [j for j in range(len(self.names)) if j not in hold]
        boxes = []
        for k in range(len(self.alone.branches)):
            box = self.alone._box(self.alone.branches[k])
            slack = 1e-9 * self.span
            if np.any(x[hold] < (box[:, 0] - slack)[hold]) or np.any(
                x[hold] > (box[:, 1] + slack)[hold]
            ):
                continue
            gap = np.clip(x, box[:, 0], box[:, 1]) - x
            boxes.append((float(np.sum((gap / self.span)[free] ** 2)), k, box))
        for _, k, box in sorted(boxes, key=lambda b: b[:2])[:6]:
            box = box.copy()
            box[hold] = x[hold][:, None]
            if self.grids:
                grids = self.alone._grids(
                    range(len(self.alone.constraints)), self.alone.branches[k]
                )
                for j in hold:
                    if j in grids:
                        near = np.isclose(grids[j], x[j], rtol=1e-9, atol=1e-9 * self.span[j])
                        grids[j] = grids[j][near]
                if any(not len(v) for v in grids.values()):
                    continue
                points = self.alone._grid_points(x, box, grids, *self.limits(k), 1)
                moved = points[0] if points else None
            else:
                moved = _nearest(x, box, *self.limits(k))
            if moved is not None:
                moved = moved.copy()
                moved[hold] = x[hold]
                if self.allowed(moved):
                    return moved
        return None

    def pool(self) -> np.ndarray:
        """Random runs that satisfy the limits on one run."""
        if self._pool is None:

            def draw(box: np.ndarray, k: int) -> np.ndarray:
                # Half of the settings at an end of the range: where designs like to be.
                u = self.rng.random((k, len(box)))
                ends = self.rng.random(u.shape) < 0.5
                return box[:, 0] + np.where(ends, np.round(u), u) * (box[:, 1] - box[:, 0])

            X = self.alone.sample(64, draw)
            keep = [x for x in X if self.allowed(x)]
            if not keep:
                moved = [self.complete(x) for x in X]
                keep = [x for x in moved if x is not None]
            if not keep:
                raise ValueError("found no run that satisfies the limits")
            self._pool = np.array(keep)[self.rng.permutation(len(keep))]
        return self._pool

    def levels(self, j: int, at: float) -> np.ndarray:
        """Values to try for one factor."""
        if j in self.grids:
            v = self.grids[j]
            k = int(np.argmin(np.abs(v - at)))
            some = v[np.unique(np.linspace(0, len(v) - 1, min(len(v), 7)).astype(int))]
            values = np.concatenate([some, v[max(k - 1, 0) : k + 2]])
        else:
            lo, hi = self.box[j]
            near = at + np.array([-0.05, 0.05]) * (hi - lo)
            values = np.concatenate([np.linspace(lo, hi, 5), np.clip(near, lo, hi)])
        values = np.unique(values)
        return values[np.abs(values - at) > 1e-9 * self.span[j]]

    # -- starting designs -----------------------------------------------------------

    def arrange(self, free: np.ndarray) -> _State | None:
        """Runs forced into the form the rules ask for, or None when that fails."""
        m = self.n - len(self.required)
        free = np.asarray(free, dtype=float).reshape(-1, len(self.names))[:m]
        X = np.vstack([self.required, free])
        pinned = np.arange(self.n) < len(self.required)
        group = np.arange(self.n)
        if self.hard:
            made = self._group(X, pinned)
            if made is None:
                return None
            X, group = made
        s = _State(X, group, pinned)
        if self.most_distinct < self.n:
            s = self._merge(s)
        if self.hard:
            s = s.take(np.argsort(s.group, kind="stable"))
        if self.ordered:
            s = self._sort(s)
        return self.judge(s)

    def _group(self, X: np.ndarray, pinned: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        assert self.hard_rule is not None
        n_setups = self.hard_rule.n_setups(self.n)
        U = (X[:, self.hard] - self.box[self.hard, 0]) / self.span[self.hard]
        centers: list[np.ndarray] = []
        room: list[int] = []
        group = np.full(self.n, -1)
        for i in np.flatnonzero(pinned):
            for g, c in enumerate(centers):
                if room[g] > 0 and np.allclose(c, X[i, self.hard], rtol=1e-12, atol=0):
                    break
            else:
                g = len(centers)
                centers.append(X[i, self.hard])
                room.append(self.capacity)
            group[i] = g
            room[g] -= 1
        if len(centers) > n_setups:
            return None
        free = np.flatnonzero(~pinned)
        new = min(n_setups - len(centers), len(free))
        if new:
            # Blocks of neighbors along the direction in which the settings differ most.
            V = U[free] - U[free].mean(axis=0)
            axis = np.linalg.svd(V, full_matrices=False)[2][0]
            blocks = np.array_split(free[np.argsort(V @ axis, kind="stable")], new)
            for block in blocks:
                middle = np.median(U[block], axis=0)
                pick = block[int(np.argmin(np.sum((U[block] - middle) ** 2, axis=1)))]
                centers.append(X[pick, self.hard])
                room.append(self.capacity)
        C = (np.array(centers) - self.box[self.hard, 0]) / self.span[self.hard]
        even = min(self.capacity, -(-self.n // len(centers)))
        filled = [int(np.sum(group == g)) for g in range(len(centers))]
        for limit in (even, self.capacity):
            for i in free:
                if group[i] >= 0:
                    continue
                for g in np.argsort(np.sum((C - U[i]) ** 2, axis=1), kind="stable"):
                    if filled[g] < limit:
                        group[i] = g
                        filled[g] += 1
                        break
        if np.any(group < 0):
            return None
        out = X.copy()
        for i in free:
            row = self.at_setting(X[i], centers[group[i]])
            if row is None:
                return None
            out[i] = row
        return out, group

    def at_setting(self, x: np.ndarray, setting: np.ndarray) -> np.ndarray | None:
        """A run like ``x`` with the hard-to-change factors at ``setting``."""
        x = x.copy()
        x[self.hard] = setting
        return self.complete(x, self.hard)

    def _merge(self, s: _State) -> _State:
        """Turn the most similar runs into repeats until few enough are different."""
        X = s.X.copy()
        for _ in range(self.n):
            if self.distinct(X) <= self.most_distinct:
                break
            U = X / self.span
            best = None
            for i in range(self.n):
                for k in range(self.n):
                    d = float(np.sum((U[i] - U[k]) ** 2))
                    if d < 1e-18 or s.pinned[i]:
                        continue
                    count = int(np.sum(np.all(np.abs(U - U[i]) < 1e-9, axis=1)))
                    # Within a setup first: elsewhere the hard factors would have to agree too.
                    apart = bool(self.hard) and not np.allclose(U[i, self.hard], U[k, self.hard])
                    rank = (apart, count, d)
                    if best is None or rank < best[0]:
                        best = rank, i, k
            if best is None:
                break
            _, i, k = best
            same = np.all(np.abs(U - U[i]) < 1e-9, axis=1) & ~s.pinned
            for r in np.flatnonzero(same):
                if best[0][0]:  # the whole setup has to move
                    mates = np.flatnonzero(s.group == s.group[r])
                    if np.any(s.pinned[mates]):
                        continue
                    for q in mates:
                        moved = self.at_setting(X[q], X[k, self.hard])
                        X[q] = X[k] if moved is None else moved
                X[r] = X[k]
        return _State(X, s.group, s.pinned)

    def _sort(self, s: _State) -> _State:
        """An order in which little changes from one run to the next."""
        columns = [j for cols, _, _ in self.cleans for j in cols]
        keys = [(-(s.X[:, j] > 0).astype(float)) for j in columns]
        keys += [s.X[:, j] for j, _ in self.changes]
        order: list[int] = []
        means = {
            g: [float(np.mean(k[s.group == g])) for k in keys] for g in np.unique(s.group).tolist()
        }
        for g in sorted(means, key=lambda g: means[g]):
            here = np.flatnonzero(s.group == g)
            order += sorted(here.tolist(), key=lambda i: [float(k[i]) for k in keys])
        return s.take(np.array(order))

    # -- improving a batch ----------------------------------------------------------

    def _moves(self, s: _State):
        """Batches one change away from ``s``."""
        X, group, pinned = s.X, s.group, s.pinned
        # One setting of a whole setup.
        if self.hard:
            for g in np.unique(group):
                mates = np.flatnonzero(group == g)
                if np.any(pinned[mates]):
                    continue
                now = X[mates[0], self.hard]
                settings = []
                for a, j in enumerate(self.hard):
                    for v in self.levels(j, now[a]):
                        new = now.copy()
                        new[a] = v
                        settings.append(new)
                settings += [x[self.hard] for x in self.pool()[:8]]
                for new in settings:
                    rows = {int(i): self.at_setting(X[i], new) for i in mates}
                    if all(r is not None for r in rows.values()):
                        yield s.with_rows(rows)
        scaled = X / self.span
        for i in np.flatnonzero(~pinned):
            same = np.flatnonzero(np.all(np.abs(scaled - scaled[i]) < 1e-9, axis=1) & ~pinned)
            tied = self.most_distinct < self.n and len(same) > 1
            tries = []
            for j in self.easy:
                for v in self.levels(j, X[i, j]):
                    x = X[i].copy()
                    x[j] = v
                    tries.append(self.complete(x, [*self.hard, j]))
            if self.grids:
                easy = {j: v for j, v in self.grids.items() if j not in self.hard}
                tries += [self.complete(x, self.hard) for x in self.alone._grid_moves(X[i], easy)]
            for x in self.pool()[:12]:
                tries.append(self.at_setting(x, X[i, self.hard]) if self.hard else x)
            for x in tries:
                if x is None:
                    continue
                if tied and i == same[0]:
                    yield s.with_rows({int(q): x for q in same})
                yield s.with_rows({int(i): x})
            if self.most_distinct < self.n:
                for k in range(self.n):
                    if k not in same:
                        x = X[k]
                        if self.hard:
                            x = self.at_setting(x, X[i, self.hard])
                        if x is not None:
                            yield s.with_rows({int(i): x})
            if self.hard:
                yield from self._regroup(s, int(i))
        if self.ordered:
            yield from (s.take(order) for order in self._orders(group))

    def _regroup(self, s: _State, i: int):
        """Run ``i`` in another setup, or trading places with a run there."""
        for g in np.unique(s.group):
            if g == s.group[i]:
                continue
            mates = np.flatnonzero(s.group == g)
            setting = s.X[mates[0], self.hard]
            row = self.at_setting(s.X[i], setting)
            if row is None:
                continue
            if len(mates) < self.capacity and np.sum(s.group == s.group[i]) > 1:
                new = s.with_rows({i: row})
                new.group = s.group.copy()
                new.group[i] = g
                order = np.argsort([self._place(s.group, v) for v in new.group], kind="stable")
                yield new.take(order)
            for k in mates:
                if s.pinned[k] or k < i:
                    continue
                back = self.at_setting(s.X[k], s.X[i, self.hard])
                if back is not None:
                    yield s.with_rows({i: back, int(k): row})

    @staticmethod
    def _place(group: np.ndarray, g: int) -> int:
        return int(np.flatnonzero(group == g)[0])

    def _orders(self, group: np.ndarray):
        """Other run orders that keep every setup in one piece."""
        labels = list(dict.fromkeys(group.tolist()))
        blocks = [np.flatnonzero(group == g) for g in labels]
        if len(blocks) < len(group):
            for b, block in enumerate(blocks):
                for order in self._shuffles(len(block)):
                    new = [*blocks[:b], block[order], *blocks[b + 1 :]]
                    yield np.concatenate(new)
        for order in self._shuffles(len(blocks)):
            yield np.concatenate([blocks[k] for k in order])

    @staticmethod
    def _shuffles(m: int):
        for a in range(m):
            for b in range(a + 1, m):
                order = np.arange(m)
                order[[a, b]] = b, a
                yield order
                if b > a + 1:
                    yield np.concatenate(
                        [np.arange(a), np.arange(a, b + 1)[::-1], np.arange(b + 1, m)]
                    )
                    yield np.concatenate(
                        [np.arange(a), np.arange(a + 1, b + 1), [a], np.arange(b + 1, m)]
                    )

    def exchange(self, s: _State, passes: int = 20) -> _State:
        """Take single changes for as long as they improve the batch."""
        for _ in range(passes):
            improved = False
            for new in self._best_moves(s):
                s, improved = new, True
            if not improved:
                break
        return s

    def _best_moves(self, s: _State):
        # The moves were made from the batch before the last improvement, so start
        # over after each: a pass gives up when a whole round brings nothing.
        for _ in range(50 * self.n):
            for new in self._moves(s):
                if self.better(self.judge(new).key, s.key):
                    s = new
                    yield s
                    break
            else:
                return

    def _ties(self, s: _State) -> tuple[np.ndarray, np.ndarray]:
        """Which settings are one variable, ``(run, factor) -> variable``, and what is fixed."""
        n, d = s.X.shape
        label = np.arange(n * d).reshape(n, d)

        def join(cells: np.ndarray) -> None:
            label[np.isin(label, cells)] = cells.min()

        if self.hard:
            for g in np.unique(s.group):
                for j in self.hard:
                    join(np.unique(label[s.group == g, j]))
        if self.most_distinct < self.n:
            # A setting shared by two repeats is one variable, in every setup they are in.
            U = np.round((s.X - self.box[:, 0]) / self.span, 9)
            _, which = np.unique(U, axis=0, return_inverse=True)
            which = which.ravel()
            for r in np.unique(which):
                for j in range(d):
                    join(np.unique(label[which == r, j]))
        fixed = np.zeros((n, d), dtype=bool)
        fixed[s.pinned] = True
        fixed[:, list(self.grids)] = True
        fixed |= (self.box[:, 1] <= self.box[:, 0])[None, :]
        for columns, tol, _ in self.cleans:
            fixed[:, columns] |= s.X[:, columns] <= tol
        return label, np.isin(label, label[fixed])

    def polish(self, s: _State) -> _State:
        """Move all the continuous settings at once, with everything shared kept shared."""
        from scipy.optimize import minimize

        label, fixed = self._ties(s)
        free = np.unique(label[~fixed])
        if not len(free):
            return s
        cells = [np.nonzero(label == v) for v in free]
        branches = [
            self.alone.branch_of(d) if not s.pinned[i] else 0
            for i, d in enumerate(self._designs(s.X))
        ]
        boxes = np.array([self.alone._box(self.alone.branches[k]) for k in branches])
        lo = np.array([boxes[i, j, 0].max() for i, j in cells])
        hi = np.array([boxes[i, j, 1].min() for i, j in cells])
        usable = hi > lo
        if not np.any(usable):
            return s
        cells = [c for c, ok in zip(cells, usable) if ok]
        lo, hi = lo[usable], hi[usable]
        z0 = (np.array([s.X[i[0], j[0]] for i, j in cells]) - lo) / (hi - lo)

        def to_X(z: np.ndarray) -> np.ndarray:
            X = s.X.copy()
            for (i, j), v in zip(cells, np.clip(lo + np.clip(z, 0, 1) * (hi - lo), lo, hi)):
                X[i, j] = v
            return X

        constraints: list[dict[str, Any]] = []
        for i, k in enumerate(branches):
            if s.pinned[i]:
                continue
            for kind, residuals in zip(("eq", "ineq"), self.limits(k)):
                constraints += [
                    {"type": kind, "fun": lambda z, r=r, i=i: float(r.values(to_X(z)[[i]])[0])}
                    for r in residuals
                ]
        for kind, g in self.totals:
            constraints.append({"type": kind, "fun": lambda z, g=g: g(self._designs(to_X(z)))})
        for j, by in self.changes:
            for sign in (1.0, -1.0):
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda z, j=j, by=by, sign=sign: (
                            (by - sign * np.diff(to_X(z)[:, j])) / self.span[j]
                        ),
                    }
                )
        if self.distance:
            i, k, _ = self._pairs(s.X, s.pinned)
            if len(i):
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda z: (
                            np.sum(((lambda X: X[i] - X[k])(to_X(z)) / self.span) ** 2, axis=1)
                            - (self.distance * (1 + 1e-7)) ** 2
                        ),
                    }
                )

        def objective(z: np.ndarray) -> float:
            v = self.value(self.information(to_X(z), s.group))
            return v if np.isfinite(v) else 1e6

        try:
            res = minimize(
                objective,
                np.clip(z0, 0.0, 1.0),
                method="SLSQP",
                bounds=[(0.0, 1.0)] * len(cells),
                constraints=constraints,
                options={"eps": 1e-6, "ftol": 1e-9, "maxiter": 100},
            )
        except Exception:  # noqa: BLE001 - keep the batch as it is
            return s
        if not np.all(np.isfinite(res.x)):
            return s
        # Settings a hair from an end of their range go on it, where the limits allow that.
        at_ends = np.where(res.x < 1e-6, 0.0, np.where(res.x > 1 - 1e-6, 1.0, res.x))
        for z in (at_ends, np.asarray(res.x)):
            X = to_X(z)
            if all(self.allowed(x) for x in X[~s.pinned]):
                new = self.judge(_State(X, s.group, s.pinned))
                if self.better(new.key, s.key):
                    return new
        return s

    def improve(self, s: _State, rounds: int = 4) -> _State:
        for _ in range(rounds):
            before = s.key
            s = self.polish(self.exchange(s))
            if not self.better(s.key, before):
                break
        return s

    # -- the design -----------------------------------------------------------------

    def run(
        self, start: Callable[[int, np.ndarray], np.ndarray | None], n_starts: int = 4
    ) -> BatchPlan:
        """The best batch found.

        ``start(m, prior)`` designs ``m`` runs without the rules, given earlier
        information; ``n_starts`` further starts are random.
        """
        m = self.n - len(self.required)
        known = self.prior
        if len(self.required):
            known = self.information(self.required, np.arange(len(self.required)))
        starts: list[_State] = []
        if m:
            try:
                with warnings.catch_warnings():
                    # About a batch that is only a start, or lacks the required runs.
                    warnings.simplefilter("ignore")
                    first = start(m, known)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                first = None  # the random starts remain
            if first is not None and len(first):
                starts.append(self.arrange(first))  # type: ignore[arg-type]
            pool = self.pool()
            for _ in range(max(int(n_starts), 0) + (not starts)):
                rows = pool[self.rng.choice(len(pool), size=m, replace=len(pool) < m)]
                starts.append(self.arrange(rows))  # type: ignore[arg-type]
        else:
            starts.append(self.arrange(np.zeros((0, len(self.names)))))  # type: ignore[arg-type]
        best: _State | None = None
        for s in starts:
            if s is None:
                continue
            s = self.improve(s)
            if best is None or self.better(s.key, best.key):
                best = s
        if best is None or best.key[0] > 0:
            text = "; ".join(map(str, [*self.rules, *self.whole.batch_limits]))
            raise ValueError(f"found no batch of {self.n} runs that satisfies [{text}]")
        if self.ordered:
            best = self._against_drift(best)
        else:
            best = self._shuffle(best)
        return self._report(best)

    def _shuffle(self, s: _State) -> _State:
        """The setups, and the runs in each, in a random order."""
        blocks = [np.flatnonzero(s.group == g) for g in np.unique(s.group)]
        order = [self.rng.permutation(blocks[k]) for k in self.rng.permutation(len(blocks))]
        return self.judge(s.take(np.concatenate(order)))

    def _with_trend(self, s: _State) -> np.ndarray:
        """The information that is left when a steady drift is estimated as well."""
        J = np.array([self.row(x) for x in s.X])
        n, r, p = J.shape
        t = np.linspace(-1.0, 1.0, n) if n > 1 else np.zeros(1)
        trend = t[:, None, None] * np.eye(r)[None]
        M = grouped_information(np.concatenate([J, trend], axis=2), s.group, self.ratio)
        M[:p, :p] += self.prior
        return M[:p, :p] - M[:p, p:] @ np.linalg.pinv(M[p:, p:]) @ M[p:, :p]

    def _against_drift(self, s: _State) -> _State:
        """Among the allowed orders, one that mixes the least drift into the estimates."""
        now = self.value(self._with_trend(s))
        for _ in range(200):
            for order in self._orders(s.group):
                new = s.take(order)
                if self.miss(new) > 0:
                    continue
                value = self.value(self._with_trend(new))
                if value < now - 1e-9 * max(1.0, abs(now)):
                    s, now = self.judge(new), value
                    break
            else:
                break
        return s

    def _drift_cost(self, s: _State, fim: np.ndarray) -> float:
        """The most that estimating a drift widens the error of any effect or prediction.

        A ratio of standard errors, which does not depend on how the model is
        parameterized. Infinite when an effect is lost.
        """
        d = np.sqrt(np.diag(fim + self.ridge))
        w, V = np.linalg.eigh((fim + self.ridge) / np.outer(d, d))
        keep = w > 1e-10 * w.max()
        half = V[:, keep] / np.sqrt(w[keep])
        rest = half.T @ (self._with_trend(s) / np.outer(d, d)) @ half
        least = float(np.linalg.eigvalsh(0.5 * (rest + rest.T)).min())
        return 1.0 / np.sqrt(least) if least > 1e-6 else np.inf

    def _report(self, s: _State) -> BatchPlan:
        fim = self.information(s.X, s.group)
        notes, setups = [], None
        for r in self.rules:
            text = str(r)
            if isinstance(r, HardToChange):
                sizes = np.bincount(np.unique(s.group, return_inverse=True)[1])
                text += f"; {len(sizes)} setups of {', '.join(map(str, sizes))} runs"
            elif isinstance(r, DistinctRecipes):
                k = self.distinct(s.X)
                text += f"; {k} distinct, {self.n - k} repeats"
            elif isinstance(r, MaxChange) and self.n > 1:
                j = self.names.index(r.factor)
                text += f"; largest change {np.max(np.abs(np.diff(s.X[:, j]))):.6g}"
            elif isinstance(r, CleanAfter):
                columns = [self.names.index(f) for f in r.factors]
                text += f"; {self.cleanings(s.X, columns, r.tol)} times"
            elif isinstance(r, MinDistance) and self.n > 1:
                d = self._pairs(s.X, s.pinned)[2]
                text += f"; nearest {d.min():.6g}" if len(d) else ""
            notes.append(text)
        if self.hard:
            labels = list(dict.fromkeys(s.group.tolist()))
            setups = [labels.index(g) + 1 for g in s.group.tolist()]
            if self.ratio > 0:
                notes.append(self._ratio_note(s))
                J = np.array([self.row(x) for x in s.X])
                dof = setup_dof(J.reshape(-1, J.shape[2]), per_response(setups, J.shape[1]))[0]
                if dof < MIN_SETUP_DOF:
                    notes.append(
                        f"this batch alone has {dof} degrees of freedom left for the error "
                        "between setups, too few to estimate it: a fit has to assume the ratio"
                    )
        if self.ordered and self.n > 2:
            growth = self._drift_cost(s, fim)
            notes.append(
                "the run order is part of the design, so do not randomize it; a steady drift "
                "over the batch "
                + (
                    f"biases the effects, and fitting it widens their standard errors by up to "
                    f"{100 * (growth - 1):.0f}%"
                    if np.isfinite(growth)
                    else "cannot be told apart from an effect"
                )
            )
        return BatchPlan(s.X, setups, fim, notes)

    def _ratio_note(self, s: _State) -> str:
        """How good the batch stays when the variance ratio is not the assumed one."""
        kept = self.ratio
        found = []
        size = getattr(self.score, "size", 1.0)
        for ratio in (kept / 10.0, kept * 10.0):
            self.ratio = ratio
            try:
                here = self.judge(_State(s.X, s.group, s.pinned))
                best = self.improve(here, rounds=2)
            finally:
                self.ratio = kept
            loss = here.key[1] - best.key[1]
            found.append((ratio, float(np.exp(-loss / size))))
        parts = [f"{100 * e:.0f}% at a ratio of {r:g}" for r, e in found]
        verdict = (
            "the design hardly depends on the ratio"
            if min(e for _, e in found) >= 0.9
            else "the design depends on the ratio, so check it against earlier data"
        )
        return f"efficiency if the variance ratio is not {kept:g}: {' and '.join(parts)}; {verdict}"


def criterion_score(
    value: Callable[[np.ndarray], float], criterion: str, size: int
) -> Callable[[np.ndarray], float]:
    """A criterion as the score of a :class:`BatchSearch`: logarithmic, smaller better.

    ``size`` is the number of parameters, or targets, that a determinant is over.
    """
    from discopt.doe.linear_design import is_maximized

    log_det = "determinant" in criterion or criterion.startswith("D")
    sign = -1.0 if is_maximized(criterion) else 1.0

    def score(fim: np.ndarray) -> float:
        v = float(value(fim))
        if log_det:
            return sign * v
        return sign * float(np.log(v)) if v > 0 else np.inf

    score.size = float(size) if log_det else 1.0  # type: ignore[attr-defined]
    return score


def hard_to_change(constraints: Any) -> HardToChange | None:
    """The :class:`HardToChange` rule among some constraints, compiled or not."""
    rules = getattr(constraints, "batch_rules", constraints)
    if isinstance(rules, HardToChange):
        return rules
    if rules is None or not isinstance(rules, Sequence):
        return None
    return next((r for r in rules if isinstance(r, HardToChange)), None)
