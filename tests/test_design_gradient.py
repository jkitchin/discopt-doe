"""Exact design gradients: JAX for dJ/du, closed forms for d(criterion)/dF."""

from __future__ import annotations

import discopt.doe.design as design_mod
import discopt.modeling as dm
import numpy as np
import pytest
from discopt.doe import batch_optimal_experiment, optimal_experiment
from discopt.doe._design_gradient import criterion_gradient, eigen_objective_gradient
from discopt.doe.fim import (
    ParameterScaledExperiment,
    _make_design_gradient_evaluator,
    compute_fim,
)
from discopt.doe.linear_design import DesignRegion
from discopt.doe.targets import ResolvedTarget
from discopt.estimate import Experiment, ExperimentModel

CRITERIA = ["determinant", "trace", "min_eigenvalue", "condition_number"]


def _numeric_gradient(f, F, h=1e-6):
    """Symmetric dF gradient by central differences on the symmetric entries."""
    G = np.zeros_like(F)
    p = len(F)
    for i in range(p):
        for j in range(i, p):
            E = np.zeros_like(F)
            E[i, j] = E[j, i] = h * np.sqrt(F[i, i] * F[j, j])
            slope = (f(F + E) - f(F - E)) / (2 * E[i, j])
            G[i, j] = G[j, i] = slope if i == j else slope / 2
    return G


def _fim(p=3, seed=0, scale=(1.0, 30.0, 0.1)):
    A = np.random.default_rng(seed).normal(size=(p + 3, p)) * np.asarray(scale)
    return A.T @ A


def _region(p=3):
    rows = np.random.default_rng(1).normal(size=(12, p))
    pts = np.arange(12.0)[:, None]
    return DesignRegion(rows, np.full(12, 1 / 12), rows, pts, pts, "points")


def _target(k=2, weights=(1.0, 3.0)):
    K = np.random.default_rng(2).normal(size=(3, k))
    return ResolvedTarget.from_matrix(K, ["a", "b", "c"], weights=list(weights)[:k])


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("criterion", CRITERIA + ["average_variance", "max_variance"])
@pytest.mark.parametrize("make_region", [_region, _target])
def test_criterion_gradient_matches_differences(criterion, smooth, make_region):
    F, region = _fim(), make_region()
    G = criterion_gradient(F, criterion, region, smooth=smooth)
    ref = _numeric_gradient(
        lambda M: design_mod._criterion_from_fim(M, criterion, region, smooth=smooth), F
    )
    d = np.sqrt(np.diag(F))  # compare in scaled units
    np.testing.assert_allclose(G * np.outer(d, d), ref * np.outer(d, d), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("target", [None, _target()])
@pytest.mark.parametrize("tau", [0.1, 0.01])
@pytest.mark.parametrize("criterion", ["min_eigenvalue", "condition_number"])
def test_smooth_eigen_gradient_matches_differences(criterion, tau, target):
    F = _fim(scale=(1.0, 1.1, 0.9))
    G = eigen_objective_gradient(F, criterion, target, tau)
    ref = _numeric_gradient(
        lambda M: design_mod._smooth_eigen_objective(
            M if target is None else target.information(M), criterion, tau
        ),
        F,
    )
    np.testing.assert_allclose(G, ref, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("criterion", ["min_eigenvalue", "condition_number"])
def test_smooth_eigen_gradient_at_a_repeated_eigenvalue(criterion):
    """Where E and ME designs often sit, and where d(eigenvectors) is singular."""
    F = np.diag([2.0, 2.0, 5.0])
    G = eigen_objective_gradient(F, criterion, None, 0.01)
    ref = _numeric_gradient(
        lambda M: design_mod._smooth_eigen_objective(M, criterion, 0.01), F, h=1e-5
    )
    assert np.all(np.isfinite(G))
    np.testing.assert_allclose(G, ref, atol=1e-6)


def test_singular_fim_and_inestimable_target_have_no_gradient():
    F = np.diag([1.0, 1.0, 0.0])
    for criterion in CRITERIA:
        assert criterion_gradient(F, criterion) is None
    target = ResolvedTarget.from_matrix(np.eye(3)[:, 2:], ["a", "b", "c"])
    assert criterion_gradient(F, "trace", target) is None


class _Hill(Experiment):
    """Two responses, two design inputs, C**n."""

    def create_model(self, **kwargs):
        m = dm.Model("hill")
        v = m.continuous("V", lb=0.01, ub=20)
        k = m.continuous("K", lb=0.01, ub=20)
        n = m.continuous("n", lb=0.1, ub=5)
        c = m.continuous("C", lb=0.0, ub=10)
        t = m.continuous("T", lb=0.1, ub=100)
        rate = v * c**n / (k**n + c**n)
        return ExperimentModel(
            model=m,
            unknown_parameters={"V": v, "K": k, "n": n},
            design_inputs={"C": c, "T": t},
            responses={"r": rate, "q": rate * dm.exp(-t / 50) + k * t / 100, "s": n * c + v},
            measurement_error={"r": 0.1, "q": 0.05, "s": 0.3},
        )


_HILL = {"V": 3.0, "K": 2.0, "n": 1.4}


@pytest.mark.parametrize("scaled", [False, True])
def test_design_gradient_matches_differences(scaled):
    exp = _Hill()
    if scaled:
        exp = ParameterScaledExperiment(exp, np.array([3.0, 2.0, 1.4]))
    prior = np.diag([1.0, 2.0, 3.0])
    names = ["T", "C"]  # not the model's own order
    ev = _make_design_gradient_evaluator(exp, _HILL, names, prior_fim=prior)
    x = np.array([20.0, 1.5])

    def fim(x):
        return compute_fim(exp, _HILL, dict(zip(names, x)), prior_fim=prior)

    result, pull_back = ev(dict(zip(names, x)))
    np.testing.assert_allclose(result.fim, fim(x).fim, rtol=1e-10)
    np.testing.assert_allclose(result.jacobian, fim(x).jacobian, rtol=1e-10)
    grad = pull_back(criterion_gradient(result.fim, "determinant"))
    ref = [
        (fim(x + h).d_optimal - fim(x - h).d_optimal) / (2 * h.sum()) for h in np.diag([1e-4, 1e-5])
    ]
    np.testing.assert_allclose(grad, ref, rtol=1e-6)


def test_search_differences_where_the_gradient_does_not_exist():
    """C**n at C = 0 has no finite derivative; the search still leaves the bound."""
    prior = np.diag([1.0, 1.0, 1.0])
    ev = _make_design_gradient_evaluator(_Hill(), _HILL, ["C", "T"], prior_fim=prior)
    _, pull_back = ev({"C": 0.0, "T": 20.0})
    assert not np.all(np.isfinite(pull_back(np.eye(3))))

    calls = []

    def value(x):
        calls.append(x)
        return float((x[0] - 3.0) ** 2)

    def value_and_grad(x):
        return value(x), (np.array([np.nan]) if x[0] == 0 else np.array([2 * (x[0] - 3.0)]))

    res = design_mod._DesignSearch(value, value_and_grad, [(0.0, 10.0)], None).minimize(
        np.array([0.0])
    )
    assert res.x[0] == pytest.approx(3.0, abs=1e-6)


def test_model_that_cannot_be_differentiated_twice_falls_back(monkeypatch):
    def broken(*args, **kwargs):
        def evaluator(design):
            raise TypeError("can't apply forward-mode differentiation (jvp) to a custom_vjp")

        return evaluator

    kwargs = dict(n_starts=4, seed=0, prior_fim=np.diag([1.0, 1.0, 1.0]))
    bounds = {"C": (0.01, 10.0), "T": (0.1, 100.0)}
    exact = optimal_experiment(_Hill(), _HILL, bounds, **kwargs)
    monkeypatch.setattr(design_mod, "_make_design_gradient_evaluator", broken)
    fallback = optimal_experiment(_Hill(), _HILL, bounds, **kwargs)
    assert fallback.criterion_value == pytest.approx(exact.criterion_value, rel=1e-5)


@pytest.mark.parametrize("constrained", [False, True])
def test_gradient_that_raises_mid_search_falls_back(constrained):
    """An error from JAX after the first call differences the rest, not drop the search."""
    calls = [0]

    def value(x):
        return float((x[0] - 3.0) ** 2 + (x[1] - 2.0) ** 2)

    def value_and_grad(x):
        calls[0] += 1
        if calls[0] > 2:
            raise TypeError("can't apply forward-mode differentiation (jvp) to a custom_vjp")
        return value(x), np.array([2 * (x[0] - 3.0), 2 * (x[1] - 2.0)])

    search = design_mod._DesignSearch(value, value_and_grad, [(0.0, 10.0), (0.0, 10.0)], None)
    constraints = [("ineq", lambda x: 10.0 - x[0] - x[1])] if constrained else []
    res = search.minimize(np.array([9.0, 0.5]), constraints)
    np.testing.assert_allclose(res.x, [3.0, 2.0], atol=1e-4)
    assert calls[0] == 3  # never called again once it raised


def test_optimal_experiment_survives_a_gradient_that_raises_later(monkeypatch):
    real = design_mod._make_design_gradient_evaluator

    def flaky(*args, **kwargs):
        inner = real(*args, **kwargs)
        calls = [0]

        def evaluator(design):
            calls[0] += 1
            if calls[0] > 3:
                raise TypeError("can't apply forward-mode differentiation (jvp) to a custom_vjp")
            return inner(design)

        return evaluator

    kwargs = dict(n_starts=4, seed=0, prior_fim=np.diag([1.0, 1.0, 1.0]))
    bounds = {"C": (0.01, 10.0), "T": (0.1, 100.0)}
    exact = optimal_experiment(_Hill(), _HILL, bounds, **kwargs)
    monkeypatch.setattr(design_mod, "_make_design_gradient_evaluator", flaky)
    fallback = optimal_experiment(_Hill(), _HILL, bounds, **kwargs)
    assert fallback.criterion_value == pytest.approx(exact.criterion_value, rel=1e-5)


def test_search_keeps_a_fixed_input_at_its_value():
    search = design_mod._DesignSearch(
        lambda x: float((x[0] - 3) ** 2 - x[1]),
        lambda x: (float((x[0] - 3) ** 2 - x[1]), np.array([2 * (x[0] - 3), -1.0])),
        [(0.0, 10.0), (4.0, 4.0)],
        None,
    )
    res = search.minimize(np.array([9.0, 4.0]))
    np.testing.assert_allclose(res.x, [3.0, 4.0], atol=1e-6)


@pytest.mark.parametrize("strategy", ["single", "joint"])
def test_searches_give_scipy_the_exact_gradient(monkeypatch, strategy):
    seen = []
    real = design_mod.minimize

    def spy(fun, x0, **kw):
        if kw["method"] != "Nelder-Mead":
            seen.append(kw)
        return real(fun, x0, **kw)

    monkeypatch.setattr(design_mod, "minimize", spy)
    bounds = {"C": (0.01, 10.0), "T": (0.1, 100.0)}
    if strategy == "single":
        optimal_experiment(_Hill(), _HILL, bounds, n_starts=2, prior_fim=np.eye(3))
    else:
        batch_optimal_experiment(_Hill(), _HILL, bounds, 2, strategy="joint", n_starts=2)
    assert seen and all(kw["jac"] is True for kw in seen)
    # Normalized: every input spans the same box, whatever its units.
    assert all(len(set(kw["bounds"])) == 1 and kw["bounds"][0][0] == 0 for kw in seen)


@pytest.mark.parametrize("span", [1e-3, 1.0, 1e4])
def test_first_step_stays_in_the_basin_of_the_start(span):
    """A unit-Hessian step on a unit box is the whole gradient: it left the basin."""

    def value(x):
        return float(-10 * np.cos(20 * x[0] / span))

    def value_and_grad(x):
        return value(x), np.array([200 * np.sin(20 * x[0] / span) / span])

    search = design_mod._DesignSearch(value, value_and_grad, [(0.0, span)], None)
    res = search.minimize(np.array([0.7 * span]))  # nearest minimum: 4 pi / 20
    assert res.x[0] / span == pytest.approx(4 * np.pi / 20, abs=1e-5)


class _Schedule(Experiment):
    """A -> B -> C sampled at three times, B and C assayed."""

    def create_model(self, k1=0.3, k2=0.05):
        m = dm.Model("abc")
        k1v = m.continuous("k1", lb=1e-3, ub=10.0)
        k2v = m.continuous("k2", lb=1e-3, ub=10.0)
        times = {f"t{i}": m.continuous(f"t{i}", lb=0.1, ub=40.0) for i in (1, 2, 3)}
        responses = {}
        for name, t in times.items():
            b = k1v / (k2v - k1v) * (dm.exp(-k1v * t) - dm.exp(-k2v * t))
            responses[f"B_{name}"] = b
            responses[f"C_{name}"] = 1.0 - dm.exp(-k1v * t) - b
        return ExperimentModel(
            m, {"k1": k1v, "k2": k2v}, times, responses, dict.fromkeys(responses, 0.01)
        )


def test_constrained_search_does_not_stall_on_the_kink_of_a_maximum():
    """One SLSQP run stops short, or ends infeasible, on ``max(times) <= limit``."""
    limit = 4.6
    theta, bounds = {"k1": 0.3, "k2": 0.05}, {f"t{i}": (0.1, 40.0) for i in (1, 2, 3)}
    short = [lambda d: limit - max(d.values())]
    best = compute_fim(_Schedule(), theta, dict.fromkeys(bounds, limit)).d_optimal
    rng = np.random.default_rng(0)
    for _ in range(20):
        start = {k: float(rng.uniform(*b)) * limit / 40 for k, b in bounds.items()}
        design, value, _ = design_mod._refine_single_design(
            _Schedule(), theta, start, list(bounds), bounds, "determinant", None,
            inequality_constraints=short,
        )  # fmt: skip
        assert design_mod._is_feasible(design, [], short)
        assert value == pytest.approx(best, abs=2e-3)


def test_infeasible_refinement_does_not_displace_a_feasible_one(monkeypatch):
    """The infeasible attempt has the better criterion, and used to win, then be dropped."""
    limit, real, calls = 4.6, design_mod._refine_single_design, []
    theta, bounds = {"k1": 0.3, "k2": 0.05}, {f"t{i}": (0.1, 40.0) for i in (1, 2, 3)}

    def first_attempt_leaves_the_feasible_set(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            return real(*args, **kwargs)
        fim = compute_fim(_Schedule(), theta, {"t1": 3.1, "t2": 3.1, "t3": 23.5})
        return {"t1": 3.1, "t2": 3.1, "t3": 23.5}, fim.d_optimal, fim

    monkeypatch.setattr(design_mod, "_refine_single_design", first_attempt_leaves_the_feasible_set)
    result = optimal_experiment(
        _Schedule(), theta, bounds, inequality_constraints=[lambda d: limit - max(d.values())]
    )
    assert len(calls) > 1
    best = compute_fim(_Schedule(), theta, dict.fromkeys(bounds, limit)).d_optimal
    assert result.criterion_value == pytest.approx(best, abs=2e-3)
