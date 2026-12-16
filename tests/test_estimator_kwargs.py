"""``estimator_kwargs`` reaches every inner fit of the refitting loops (issue #66).

A black-box model can need solver options (e.g. a limited-memory Hessian) to
make each fit affordable, and the profile / estimability / sequential loops run
many fits. These tests use an experiment with its own closed-form ``estimate``
method, so they record exactly what each fit received without running a solver.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from discopt.estimate import EstimationResult

import discopt.doe.discrimination_sequential as dseq
import discopt.doe.sequential as seq
from discopt.doe import mse_subset_selection, profile_all, profile_likelihood
from discopt.doe._estimation import DevianceFunction, estimate_parameters, estimator_options
from discopt.doe.runs import _FitStatus

OPTS = {"solver_options": {"pounce_options": {"hessian_approximation": "limited-memory"}}}


class LinearFit:
    """``y_i = a + b x_i`` (sigma 1), fitted in closed form; records every call."""

    parameter_names = ["a", "b"]
    parameter_specs = {"a": (0.0, -50.0, 50.0), "b": (0.0, -50.0, 50.0)}

    def __init__(self) -> None:
        self.x = np.linspace(0.0, 4.0, 6)
        self.calls: list[dict[str, Any]] = []

    def data(self) -> dict[str, float]:
        noise = np.array([0.1, -0.2, 0.05, 0.15, -0.1, 0.0])
        return {f"y_{i}": float(1.0 + 2.0 * xi + e) for i, (xi, e) in enumerate(zip(self.x, noise))}

    def estimate(self, data, *, initial_guess=None, fixed_parameters=None, **kwargs):
        self.calls.append(dict(kwargs))
        y = np.array([data[f"y_{i}"] for i in range(len(self.x))], dtype=float)
        X = np.column_stack([np.ones_like(self.x), self.x])
        fixed = dict(fixed_parameters or {})
        theta = np.zeros(2)
        free = [i for i, n in enumerate(self.parameter_names) if n not in fixed]
        for i, n in enumerate(self.parameter_names):
            if n in fixed:
                theta[i] = fixed[n]
        if free:
            resid = y - X @ theta
            theta[free] = np.linalg.lstsq(X[:, free], resid, rcond=None)[0]
        fim = 2.0 * X.T @ X  # discopt's convention: deviance curvature
        return EstimationResult(
            parameters=dict(zip(self.parameter_names, map(float, theta))),
            covariance=np.linalg.inv(fim),
            fim=fim,
            objective=float(np.sum((y - X @ theta) ** 2)),
            solve_result=_FitStatus(success=True, message="ok"),
            parameter_names=list(self.parameter_names),
            n_observations=len(y),
        )


def _all_carry(calls: list[dict[str, Any]]) -> bool:
    return bool(calls) and all(c.get("solver_options") == OPTS["solver_options"] for c in calls)


def test_profile_likelihood_forwards_to_every_fit():
    exp = LinearFit()
    prof = profile_likelihood(exp, exp.data(), "b", estimator_kwargs=OPTS)
    assert prof.ci_lower is not None and prof.ci_upper is not None
    # The global fit plus at least one refit in each direction.
    assert len(exp.calls) >= 3
    assert _all_carry(exp.calls)


def test_profile_likelihood_without_options_passes_none():
    exp = LinearFit()
    profile_likelihood(exp, exp.data(), "a", max_steps=5)
    assert exp.calls and all("solver_options" not in c for c in exp.calls)


def test_profile_all_forwards_to_global_and_profile_fits():
    exp = LinearFit()
    out = profile_all(exp, exp.data(), estimator_kwargs=OPTS, max_steps=5)
    assert set(out) == {"a", "b"}
    assert _all_carry(exp.calls)


def test_combination_profile_fallback_forwards_options():
    """A combination profile of a model with no compiled deviance evaluates by fixed fits."""
    exp = LinearFit()
    dev = DevianceFunction(exp, exp.data(), {"a": 1.0, "b": 2.0}, estimator_kwargs=OPTS)
    assert dev.path == "fixed-fit"
    exp.calls.clear()
    dev({"a": 1.0, "b": 2.0})
    assert _all_carry(exp.calls)


def test_multistart_deviance_gets_the_same_options():
    exp = LinearFit()
    estimate_parameters(exp, exp.data(), n_starts=3, seed=1, **OPTS)
    assert _all_carry(exp.calls)


def test_mse_subset_selection_forwards_options():
    exp = LinearFit()
    res = mse_subset_selection(
        exp, exp.data(), {"a": 1.0, "b": 2.0}, ranking=["b", "a"], estimator_kwargs=OPTS
    )
    assert res.recommended_k in (1, 2)
    assert _all_carry(exp.calls)


@pytest.mark.parametrize(
    ("call", "key"),
    [
        (lambda e: profile_likelihood(e, e.data(), "a", estimator_kwargs={"design": {}}), "design"),
        (
            lambda e: profile_likelihood(
                e, e.data(), "a", estimator_kwargs={"fixed_parameters": {"b": 1.0}}
            ),
            "fixed_parameters",
        ),
        (
            lambda e: mse_subset_selection(
                e,
                e.data(),
                {"a": 1.0, "b": 2.0},
                ranking=["a", "b"],
                estimator_kwargs={"n_starts": 4},
            ),
            "n_starts",
        ),
    ],
)
def test_keys_the_loop_sets_are_refused(call, key):
    exp = LinearFit()
    with pytest.raises(ValueError, match=key):
        call(exp)
    assert exp.calls == []


def test_estimator_options_rejects_a_non_mapping():
    with pytest.raises(TypeError, match="mapping"):
        estimator_options([("solver_options", {})])
    assert estimator_options(None) == {}


class _Stop(Exception):
    pass


def _recorder(seen: list[dict[str, Any]]):
    def fake(experiment, data, **kwargs):
        seen.append(kwargs)
        raise _Stop

    return fake


def test_sequential_doe_forwards_options(monkeypatch):
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(seq, "estimate_parameters", _recorder(seen))
    with pytest.raises(_Stop):
        seq.sequential_doe(
            LinearFit(), {"y_0": 1.0}, {"a": 0.0, "b": 0.0}, {}, estimator_kwargs=OPTS
        )
    assert seen[0]["solver_options"] == OPTS["solver_options"]
    assert seen[0]["initial_guess"] == {"a": 0.0, "b": 0.0}
    with pytest.raises(ValueError, match="initial_guess"):
        seq.sequential_doe(
            LinearFit(), {"y_0": 1.0}, {"a": 0.0}, {}, estimator_kwargs={"initial_guess": {}}
        )


def test_sequential_discrimination_forwards_options(monkeypatch):
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(dseq, "estimate_parameters", _recorder(seen))
    with pytest.raises(_Stop):
        dseq.sequential_discrimination(
            {"m1": LinearFit(), "m2": LinearFit()},
            {"y_0": 1.0},
            {"x": (0.0, 1.0)},
            estimator_kwargs=OPTS,
        )
    assert seen[0]["solver_options"] == OPTS["solver_options"]
