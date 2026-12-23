"""Settings where runs failed, as a constraint on the next ones.

A run can fail to give a result at all: the emulsion breaks, the reactor plugs,
the crystal does not grow. Where that happens is not known beforehand, but the
runs so far say something about it. :class:`AvoidFailures` learns the chance of
success from them with a classifier and keeps new runs where it is high enough.

Needs scikit-learn (``pip install "discopt-doe[ml]"``) once it is used.
"""

from __future__ import annotations

import importlib.util
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# Around a failed run, in fractions of the design box: the classifier smooths over
# neighbors, and a lone failure among successes could otherwise be proposed again.
_NEAR = 0.05


def _certain(Z: np.ndarray) -> np.ndarray:
    return np.ones(len(Z))


@dataclass(frozen=True)
class AvoidFailures:
    """Keep new runs away from settings where runs are likely to fail.

    A Gaussian-process classifier fitted to the runs so far gives the chance that a
    run at some settings succeeds. New runs need a chance of at least ``at_least``.
    Without a successful run there is nothing to fit, and only the next rule applies.
    The settings of a failed run are left out in any case, with a small neighborhood
    (5 % of the range of each factor), unless a run succeeded there too.

    Parameters
    ----------
    completed, failed : sequence of dict
        The settings of the runs that gave a result and of those that did not. Other
        entries of a row are ignored, so rows of a workbook will do.
    at_least : float, default 0.5
        The smallest estimated chance of success, between 0 and 1. Higher values
        stay further from the failures and leave less room for the design.
    name : str, optional
        A label for messages and reports.

    Notes
    -----
    The chance is a rough interpolation of few yes/no outcomes. Far from every run
    it falls back towards the overall share of successes, so with many failures an
    unexplored region is left out as well. It says nothing about safety: where a
    failure is dangerous, state the limit yourself with :class:`Limit`.
    """

    completed: tuple[Mapping[str, Any], ...] = field(repr=False)
    failed: tuple[Mapping[str, Any], ...] = field(repr=False)
    at_least: float = 0.5
    name: str | None = None
    # A search compiles the constraints many times; the classifier is fitted once.
    _fitted: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for key in ("completed", "failed"):
            rows = getattr(self, key)
            if isinstance(rows, Mapping) or not all(isinstance(r, Mapping) for r in rows):
                raise ValueError(f"AvoidFailures: {key} must be a list of runs, each a dict")
            object.__setattr__(self, key, tuple(dict(r) for r in rows))
        if not self.failed:
            raise ValueError("AvoidFailures needs at least one failed run")
        level = float(self.at_least)
        if not 0 < level < 1:
            raise ValueError(f"AvoidFailures: at_least must be between 0 and 1, got {level:g}")
        object.__setattr__(self, "at_least", level)

    def __hash__(self) -> int:
        return hash((len(self.completed), len(self.failed), self.at_least, self.name))

    @property
    def is_equality(self) -> bool:
        return False

    def __str__(self) -> str:
        n = len(self.failed)
        text = (
            f"avoid settings like the {n} failed run{'s' if n > 1 else ''} "
            f"(estimated chance of success at least {self.at_least:g})"
        )
        return f"{self.name}: {text}" if self.name else text

    def chance(
        self, names: Sequence[str], bounds: Mapping[str, tuple[float, float]]
    ) -> Callable[[np.ndarray], np.ndarray]:
        """The estimated chance of success of rows ordered like ``names``."""
        key = tuple((n, float(bounds[n][0]), float(bounds[n][1])) for n in names)
        if key not in self._fitted:
            self._fitted[key] = self._fit(names, bounds)
        return self._fitted[key]

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_fitted": {}}  # functions do not pickle

    def _fit(
        self, names: Sequence[str], bounds: Mapping[str, tuple[float, float]]
    ) -> Callable[[np.ndarray], np.ndarray]:
        lo = np.array([bounds[n][0] for n in names], dtype=float)
        width = np.array([bounds[n][1] for n in names], dtype=float) - lo
        width = np.where(width > 0, width, 1.0)

        def scaled(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
            try:
                X = np.array([[float(r[n]) for n in names] for r in rows], dtype=float)
            except (KeyError, TypeError, ValueError):
                X = np.array([[np.nan]])
            if not np.all(np.isfinite(X)):
                raise ValueError(
                    f"constraint {str(self)!r}: every run needs a number for each of {list(names)}"
                )
            return (X - lo) / width

        bad = scaled(self.failed)
        lone = bad
        classify: Callable[[np.ndarray], np.ndarray] = _certain
        if self.completed:
            ok = scaled(self.completed)
            classify = _success_classifier(ok, bad)
            apart = np.linalg.norm(bad[:, None] - ok[None], axis=2).min(axis=1)
            lone = bad[apart > _NEAR]

        def chance(X: np.ndarray) -> np.ndarray:
            if not len(X):
                return np.zeros(0)
            Z = (np.asarray(X, dtype=float) - lo) / width
            p = classify(Z)
            if len(lone):
                d = np.linalg.norm(Z[:, None] - lone[None], axis=2).min(axis=1)
                # Rises from 0 at the failed run to 1/2 at the edge of its neighborhood.
                p = p * -np.expm1(-math.log(2.0) * (d / _NEAR) ** 2)
            return np.asarray(p, dtype=float)

        return chance


def _success_classifier(
    X_ok: np.ndarray, X_fail: np.ndarray, seed: int | None = None
) -> Callable[[np.ndarray], np.ndarray]:
    """P(success) as a function, from a GP classifier on successful and failed runs."""
    try:
        from sklearn.gaussian_process import GaussianProcessClassifier
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            'learning where runs fail needs scikit-learn: pip install "discopt-doe[ml]"'
        ) from e
    X_all = np.vstack([X_ok, X_fail])
    labels = np.concatenate([np.ones(len(X_ok)), np.zeros(len(X_fail))])
    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
        length_scale=1.0, length_scale_bounds=(0.05, 1e2), nu=2.5
    )
    clf = GaussianProcessClassifier(kernel=kernel, random_state=0 if seed is None else int(seed))
    clf.fit(X_all, labels)
    return lambda X: np.asarray(clf.predict_proba(X)[:, 1], dtype=float)


def avoid_failures(
    completed: Sequence[Mapping[str, Any]],
    failed: Sequence[Mapping[str, Any]],
    at_least: float = 0.5,
) -> AvoidFailures:
    """:class:`AvoidFailures`, or without scikit-learn only the neighborhoods, with a warning.

    For a loop, which must not stop on a missing package once experiments were made.
    """
    if completed and importlib.util.find_spec("sklearn") is None:
        warnings.warn(
            "learning where runs fail needs scikit-learn (pip install 'discopt-doe[ml]'); "
            "without it only the settings next to each failed run are left out",
            stacklevel=3,
        )
        # A failure where another run succeeded tells nothing about the settings.
        completed = []
    return AvoidFailures(tuple(completed), tuple(failed), at_least)


def gave_result(measured: Mapping[str, Any] | None, responses: Sequence[str] = ()) -> bool:
    """Whether a run returned at least one usable number, among ``responses`` if it has any."""
    if not measured:
        return False
    values = [v for k, v in measured.items() if k in set(responses)] or list(measured.values())
    for value in values:
        if value is None:
            continue
        numbers = np.asarray(value, dtype=float)
        if numbers.size and np.any(np.isfinite(numbers)):
            return True
    return False


def constraints_after_failures(
    constraints: Sequence[Any],
    completed: Sequence[Mapping[str, Any]],
    failed: Sequence[Mapping[str, Any]],
    bounds: Mapping[str, tuple[float, float]],
    at_least: float | None,
    n_runs: int = 1,
) -> list[Any]:
    """``constraints`` and, once runs failed, an :class:`AvoidFailures` for a design loop.

    If no run would be left, only the neighborhoods of the failed runs are avoided.
    """
    from discopt.doe.constraints import ResponseLimit, compile_constraints

    given = list(constraints)
    if at_least is None or not failed or not bounds:
        return given
    settings = [c for c in given if not isinstance(c, ResponseLimit)]
    learned = avoid_failures(completed, failed, at_least)
    try:
        compile_constraints([*settings, learned], bounds, n_runs=n_runs, batch_rules=True)
    except ValueError as e:
        warnings.warn(
            f"no allowed run has an estimated chance of success of {at_least:g} ({e}); "
            "only the settings next to each failed run are left out",
            stacklevel=3,
        )
        learned = AvoidFailures((), tuple(failed), at_least)
    return [*given, learned]


__all__ = ["AvoidFailures"]
