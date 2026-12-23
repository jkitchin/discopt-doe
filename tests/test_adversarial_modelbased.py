"""Regression tests from an adversarial review of the model-based DoE core.

Each test pins a case where the package used to return a plausible but wrong
answer silently: an unstable integration chosen as the optimal design, a
profile-likelihood interval interpolated across a huge step, a stale cached
FIM, a surrogate with unit noise, unit-dependent identifiability verdicts, an
FIM evaluated at an arbitrary design point, a prior added in the wrong
parameter order, and a finite-difference step that was absolute for small
parameters.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import warnings

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.doe import (
    check_identifiability,
    compute_fim,
    diagnose_identifiability,
    estimate_parameters,
    optimal_experiment,
    profile_likelihood,
)
from discopt.doe.dynamic import ode_experiment
from discopt.doe.model_based import ParametricSurrogate
from discopt.estimate import Experiment, ExperimentModel


class Decay(Experiment):
    """y = a * exp(-b t); parameters optionally declared in reverse order."""

    def __init__(self, sigma=0.05, reverse=False):
        self.sigma, self.reverse = sigma, reverse

    def create_model(self, **kw):
        m = dm.Model("decay")
        a = m.continuous("a", lb=0.01, ub=100)
        b = m.continuous("b", lb=0.001, ub=10)
        t = m.continuous("t", lb=0, ub=50)
        params = {"b": b, "a": a} if self.reverse else {"a": a, "b": b}
        return ExperimentModel(
            model=m,
            unknown_parameters=params,
            design_inputs={"t": t},
            responses={"y": a * dm.exp(-b * t)},
            measurement_error={"y": self.sigma},
        )


class TwoTimes(Experiment):
    def create_model(self, **kw):
        m = dm.Model("two")
        a = m.continuous("a", lb=0.01, ub=100)
        b = m.continuous("b", lb=0.001, ub=10)
        t1 = m.continuous("t1", lb=0, ub=50)
        t2 = m.continuous("t2", lb=0, ub=50)
        return ExperimentModel(
            model=m,
            unknown_parameters={"a": a, "b": b},
            design_inputs={"t1": t1, "t2": t2},
            responses={"y1": a * dm.exp(-b * t1), "y2": a * dm.exp(-b * t2)},
            measurement_error={"y1": 0.05, "y2": 0.05},
        )


P = {"a": 2.0, "b": 0.3}


# 1 -- an optimal design inside the RK4 instability region ---------------------


def test_optimal_experiment_warns_when_rk4_unstable_at_optimum():
    rhs = lambda t, x, p, u: {"A": -p["k"] * u["T"] * x["A"]}  # noqa: E731
    e = ode_experiment(
        rhs,
        states={"A": 2.0},
        parameters={"k": 0.5},
        measured=["A"],
        sample_times=[2.0],
        design_inputs={"T": (0.1, 150.0)},
        measurement_error=0.01,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = optimal_experiment(e, {"k": 0.5}, {"T": (0.1, 150.0)})
    msgs = [str(x.message) for x in w if "n_steps" in str(x.message)]
    assert res.design["T"] > 100  # the (wrong) optimum the unstable integration picks
    assert msgs and "unreliable" in msgs[0] and "diffrax" in msgs[0]


def test_optimal_experiment_no_integration_warning_when_converged():
    rhs = lambda t, x, p, u: {"A": -p["k"] * u["T"] * x["A"]}  # noqa: E731
    e = ode_experiment(
        rhs,
        states={"A": 2.0},
        parameters={"k": 0.5},
        measured=["A"],
        sample_times=[2.0],
        design_inputs={"T": (0.1, 3.0)},
        measurement_error=0.01,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = optimal_experiment(e, {"k": 0.5}, {"T": (0.1, 3.0)})
    assert not [x for x in w if "n_steps" in str(x.message)]
    assert res.design["T"] == pytest.approx(1.0, rel=1e-2)


# 2 -- profile interval interpolated across a huge step ------------------------


def test_profile_bisects_wide_crossing_bracket():
    ts = [0.5, 1, 2, 4, 8]
    e = ode_experiment(
        lambda t, x, p, u: {"A": -p["k"] * p["K"] * x["A"]},
        states={"A": 1.0},
        parameters={"k": (0.5, 0.01, 10), "K": (0.6, 0.01, 10)},
        measured=["A"],
        sample_times=ts,
        measurement_error=0.01,
    )
    rng = np.random.default_rng(0)
    data = {f"A@{t:g}": float(np.exp(-0.3 * t) + 0.01 * rng.normal()) for t in ts}
    fit = estimate_parameters(e, data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pr = profile_likelihood(e, data, "k", initial_estimate=fit)
    # k*K is fixed by the data at ~0.3 and K <= 10, so the lower limit is ~0.03
    # (the deviance is flat above it and rises steeply below). The old walk
    # interpolated between ~0.2 and the bound 0.01 and reported 0.204.
    kk = fit.parameters["k"] * fit.parameters["K"]
    assert pr.ci_lower == pytest.approx(kk / 10, rel=0.05)
    assert pr.ci_upper is None


# 3 -- stale FIM cache after in-place edits ------------------------------------


class Signal(Experiment):
    def __init__(self):
        self.u = np.ones(2000)

    def create_model(self, **kw):
        m = dm.Model("s")
        a = m.continuous("a", lb=0, ub=10)
        b = m.continuous("b", lb=0, ub=10)
        t = m.continuous("t", lb=0, ub=10)
        gain = float(self.u[1000])
        return ExperimentModel(
            model=m,
            unknown_parameters={"a": a, "b": b},
            design_inputs={"t": t},
            responses={"y1": gain * a * dm.exp(-b * t), "y2": a * t},
            measurement_error={"y1": 0.1, "y2": 0.1},
        )


def test_fim_cache_sees_in_place_edit_of_large_array():
    e = Signal()
    f1 = compute_fim(e, P, {"t": 1.0}).fim
    e.u[1000] = 5.0
    f2 = compute_fim(e, P, {"t": 1.0}).fim
    fresh = Signal()
    fresh.u = e.u.copy()
    f3 = compute_fim(fresh, P, {"t": 1.0}).fim
    assert not np.allclose(f1, f2)
    np.testing.assert_allclose(f2, f3)


class Holder:
    def __init__(self, gain):
        self.gain = gain


class Nested(Experiment):
    def __init__(self):
        self.cfg = Holder(1.0)

    def create_model(self, **kw):
        m = dm.Model("n")
        a = m.continuous("a", lb=0, ub=10)
        t = m.continuous("t", lb=0, ub=10)
        return ExperimentModel(
            model=m,
            unknown_parameters={"a": a},
            design_inputs={"t": t},
            responses={"y": self.cfg.gain * a * t},
            measurement_error={"y": 1.0},
        )


def test_fim_cache_sees_edit_inside_plain_object():
    e = Nested()
    assert compute_fim(e, {"a": 1.0}, {"t": 1.0}).fim[0, 0] == pytest.approx(1.0)
    e.cfg.gain = 3.0  # default repr shows only an address
    assert compute_fim(e, {"a": 1.0}, {"t": 1.0}).fim[0, 0] == pytest.approx(9.0)


def test_fingerprint_unfingerprintable_is_none():
    from discopt.doe.fim import _experiment_fingerprint

    class Opaque:
        __slots__ = ("x",)

    class Exp(Experiment):
        def __init__(self):
            self.o = Opaque()

        def create_model(self, **kw):  # pragma: no cover - not built
            raise NotImplementedError

    assert _experiment_fingerprint(Exp()) is None
    a, b = Signal(), Signal()
    assert _experiment_fingerprint(a) == _experiment_fingerprint(b)
    b.u[3] = 2.0
    assert _experiment_fingerprint(a) != _experiment_fingerprint(b)


# 4 -- ParametricSurrogate defaulted to unit noise variance --------------------


def test_parametric_surrogate_defaults_to_experiment_noise():
    s = ParametricSurrogate(
        Decay(sigma=0.05), input_names=["t"], response_name="y", initial_guess=P
    )
    assert s.measurement_noise_var == pytest.approx(0.05**2)
    ts = np.linspace(0, 10, 20)[:, None]
    rng = np.random.default_rng(0)
    y = 2 * np.exp(-0.3 * ts.ravel()) + 0.05 * rng.normal(size=20)
    s.fit(ts, y)
    _, sd = s.predict(np.array([[2.0]]))
    assert 0.05 <= sd[0] < 0.06
    explicit = ParametricSurrogate(
        Decay(sigma=0.05),
        input_names=["t"],
        response_name="y",
        initial_guess=P,
        measurement_noise_var=1.0,
    )
    assert explicit.measurement_noise_var == 1.0


# 5 -- unit-dependent check_identifiability ------------------------------------

TS = [0.5, 1, 2, 4, 8]


class Units(Experiment):
    def __init__(self, a_unit=1.0):
        self.u = a_unit

    def create_model(self, **kw):
        m = dm.Model("u")
        a = m.continuous("a", lb=0, ub=1e12)
        k = m.continuous("k", lb=0, ub=10)
        resp = {f"y{i}": (a * self.u) * dm.exp(-k * t) for i, t in enumerate(TS)}
        return ExperimentModel(
            model=m,
            unknown_parameters={"a": a, "k": k},
            design_inputs={},
            responses=resp,
            measurement_error={n: 0.05 for n in resp},
        )


def test_check_identifiability_is_unit_invariant():
    r1 = check_identifiability(Units(1.0), {"a": 2.0, "k": 0.3})
    r2 = check_identifiability(Units(1e-6), {"a": 2e6, "k": 0.3})
    assert r1.is_identifiable and r2.is_identifiable
    assert r1.fim_rank == r2.fim_rank == 2


class Product(Experiment):
    def create_model(self, **kw):
        m = dm.Model("product")
        a = m.continuous("a", lb=0.1, ub=10)
        b = m.continuous("b", lb=0.1, ub=10)
        return ExperimentModel(
            model=m,
            unknown_parameters={"a": a, "b": b},
            design_inputs={},
            responses={"y1": a * b * 1.0, "y2": a * b * 2.0},
            measurement_error={"y1": 0.1, "y2": 0.1},
        )


def test_check_and_diagnose_name_same_parameter_for_product():
    c = check_identifiability(Product(), {"a": 2.0, "b": 3.0})
    d = diagnose_identifiability(Product(), {"a": 2.0, "b": 3.0})
    assert not c.is_identifiable and not d.is_identifiable
    assert c.problematic_parameters == d.problematic_parameters


# 6 -- missing design values ----------------------------------------------------


def test_compute_fim_refuses_missing_design_values():
    with pytest.raises(ValueError, match=r"missing value\(s\) for design input\(s\) \['t'\]"):
        compute_fim(Decay(), P)
    with pytest.raises(ValueError, match="t2"):
        compute_fim(TwoTimes(), P, {"t1": 0.0})
    with pytest.raises(ValueError, match="missing"):
        diagnose_identifiability(TwoTimes(), P)


def test_ode_compute_fim_refuses_missing_design():
    e = ode_experiment(
        lambda t, x, p, u: {"A": -p["k"] * x["A"]},
        states={"A": 1.0},
        parameters={"k": (0.3, 0.0, 10.0)},
        measured=["A"],
        sample_times=["ts"],
        design_inputs={"ts": (1, 9)},
        measurement_error=0.05,
    )
    with pytest.raises(ValueError, match="ts"):
        compute_fim(e, {"k": 0.3})


class Pinned(Experiment):
    """A design input pinned by its own bounds needs no value."""

    def create_model(self, **kw):
        m = dm.Model("p")
        a = m.continuous("a", lb=0.01, ub=100)
        t = m.continuous("t", lb=2.0, ub=2.0)
        return ExperimentModel(
            model=m,
            unknown_parameters={"a": a},
            design_inputs={"t": t},
            responses={"y": a * t},
            measurement_error={"y": 1.0},
        )


def test_pinned_design_input_needs_no_value():
    assert compute_fim(Pinned(), {"a": 1.0}).fim[0, 0] == pytest.approx(4.0)


# 7 -- prior FIM in another parameter order -------------------------------------


def test_prior_fim_result_is_reordered_by_name():
    prior = compute_fim(Decay(), P, {"t": 0.0})  # order a, b
    r = compute_fim(Decay(reverse=True), P, {"t": 3.0}, prior_fim=prior)  # order b, a
    expected = compute_fim(Decay(reverse=True), P, {"t": 3.0}).fim + prior.fim[::-1, ::-1]
    assert r.parameter_names == ["b", "a"]
    np.testing.assert_allclose(r.fim, expected)
    res = optimal_experiment(Decay(reverse=True), P, {"t": (0.0, 20.0)}, prior_fim=prior)
    assert np.isfinite(res.criterion_value)


def test_prior_fim_result_with_other_parameters_is_refused():
    prior = compute_fim(Units(1.0), {"a": 2.0, "k": 0.3})  # parameters a, k
    with pytest.raises(ValueError, match="same parameters"):
        compute_fim(Decay(), P, {"t": 1.0}, prior_fim=prior)


# 8 -- finite-difference step for small parameters ------------------------------


class SmallRate(Experiment):
    def create_model(self, **kw):
        m = dm.Model("s")
        k = m.continuous("k", lb=1e-9, ub=1)
        t = m.continuous("t", lb=0, ub=1e6)
        return ExperimentModel(
            model=m,
            unknown_parameters={"k": k},
            design_inputs={"t": t},
            responses={"y": dm.exp(-k * t)},
            measurement_error={"y": 0.01},
        )


def test_finite_difference_step_is_relative_for_small_parameters():
    k, t = 2e-5, 1.5e5
    fd = compute_fim(SmallRate(), {"k": k}, {"t": t}, method="finite_difference")
    exact = -t * np.exp(-k * t)
    assert fd.jacobian[0, 0] == pytest.approx(exact, rel=1e-6)


# minor -- ODE response labels for times that agree to %g ----------------------


def test_ode_labels_distinguish_close_times():
    e = ode_experiment(
        lambda t, x, p, u: {"A": -p["k"] * x["A"]},
        states={"A": 1.0},
        parameters={"k": 0.1},
        measured=["A"],
        sample_times=[100000.0, 100000.4],
    )
    assert len(set(e.response_names)) == 2
    e2 = ode_experiment(
        lambda t, x, p, u: {"A": -p["k"] * x["A"]},
        states={"A": 1.0},
        parameters={"k": 0.1},
        measured=["A"],
        sample_times=[0.5, 2.0],
    )
    assert e2.response_names == ["A@0.5", "A@2"]
    with pytest.raises(ValueError, match="more than once"):
        ode_experiment(
            lambda t, x, p, u: {"A": -p["k"] * x["A"]},
            states={"A": 1.0},
            parameters={"k": 0.1},
            measured=["A"],
            sample_times=[2.0, 2.0],
        )
