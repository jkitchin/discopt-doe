"""Tests for ``ode_experiment(method="diffrax")``: adaptive solves through diffrax.

Checked against closed forms (exponential decay, A -> B -> C), against the
fixed-step RK4 integrator, and against an independent reference (SciPy's Radau
with central finite differences) on Robertson kinetics, a stiff problem where
the fixed-step schemes give NaN.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("diffrax")

from discopt.doe import (  # noqa: E402
    batch_optimal_experiment,
    compute_fim,
    optimal_experiment,
)
from discopt.doe.dynamic import ode_experiment  # noqa: E402
from discopt.doe.runs import campaign_experiment  # noqa: E402

SIGMA = 0.01


def _decay(**kw):
    base = dict(
        states={"A": 1.0},
        parameters={"k": (0.5, 1e-6, 10.0)},
        measured=["A"],
        sample_times=["t1"],
        design_inputs={"t1": (0.05, 10.0)},
        measurement_error=SIGMA,
        method="diffrax",
    )
    base.update(kw)
    return ode_experiment(lambda t, x, p, u: {"A": -p["k"] * x["A"]}, **base)


def _consecutive(times=(0.5, 1.0, 2.0, 4.0, 8.0), **kw):
    base = dict(method="diffrax")
    base.update(kw)
    return ode_experiment(
        lambda t, x, p, u: {
            "A": -p["k1"] * x["A"],
            "B": p["k1"] * x["A"] - p["k2"] * x["B"],
            "C": p["k2"] * x["B"],
        },
        states={"A": 1.0, "B": 0.0, "C": 0.0},
        parameters={"k1": 0.8, "k2": 0.3},
        measured=["A", "B"],
        sample_times=list(times),
        measurement_error=SIGMA,
        **base,
    )


@pytest.mark.parametrize("solver", ["kvaerno5", "tsit5"])
def test_decay_fim_matches_analytic_in_both_ad_modes(solver) -> None:
    """compute_fim differentiates in reverse mode, ODEExperiment.fim in forward mode."""
    exp = _decay(solver=solver, sample_times=["t1", 3.0])
    k, t = 0.5, 2.0
    exact = ((t * np.exp(-k * t)) ** 2 + (3.0 * np.exp(-3.0 * k)) ** 2) / SIGMA**2
    assert compute_fim(exp, {"k": k}, {"t1": t}).fim[0, 0] == pytest.approx(exact, rel=1e-6)
    assert exp.fim({"k": k}, {"t1": t})[0, 0] == pytest.approx(exact, rel=1e-6)


_CONSECUTIVE_TIMES = (0.5, 1.0, 2.0, 4.0, 8.0)


def _consecutive_analytic_fim(k1=0.8, k2=0.3):
    def analytic(theta):
        a, b = theta
        t = jnp.asarray(_CONSECUTIVE_TIMES)
        A = jnp.exp(-a * t)
        B = a / (b - a) * (jnp.exp(-a * t) - jnp.exp(-b * t))
        return jnp.stack([A, B], axis=1).reshape(-1)

    J = np.asarray(jax.jacfwd(analytic)(jnp.array([k1, k2])))
    return J.T @ J / SIGMA**2


def test_consecutive_reaction_fim_matches_analytic_solution() -> None:
    """Forward mode (ODEExperiment.fim) compiles in ~3 s here, against ~40 s for
    compute_fim's reverse mode through DirectAdjoint; the decay test covers that."""
    theta = {"k1": 0.8, "k2": 0.3}
    exact = _consecutive_analytic_fim()
    # Error control acts on the states, not the sensitivities: at rtol=1e-8 the
    # FIM is good to ~1e-6, and it converges as the tolerance tightens.
    np.testing.assert_allclose(_consecutive(_CONSECUTIVE_TIMES).fim(theta), exact, rtol=1e-5)
    tight = _consecutive(_CONSECUTIVE_TIMES, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(tight.fim(theta), exact, rtol=1e-8)


def test_unsorted_sampling_times_keep_their_responses() -> None:
    """SaveAt needs sorted times: the solve sorts them and must undo the sort."""
    exp = _consecutive(times=(4.0, 0.5, 8.0, 1.0))
    y = exp.predict({"k1": 0.8, "k2": 0.3})
    for t in (4.0, 0.5, 8.0, 1.0):
        # Error control is rtol=1e-8 relative plus atol=1e-10 absolute.
        assert y[f"A@{t:g}"] == pytest.approx(np.exp(-0.8 * t), rel=1e-7, abs=1e-9)


def test_designed_sampling_times_in_either_order() -> None:
    """Two designed sampling times may cross; each response follows its own time."""
    exp = _decay(sample_times=["t1", "t2"], design_inputs={"t1": (0.05, 10), "t2": (0.05, 10)})
    for t1, t2 in ((1.0, 3.0), (3.0, 1.0)):
        y = exp.predict({"k": 0.5}, {"t1": t1, "t2": t2})
        assert y["A@t1"] == pytest.approx(np.exp(-0.5 * t1), rel=1e-7)
        assert y["A@t2"] == pytest.approx(np.exp(-0.5 * t2), rel=1e-7)
        # dA(t)/dt = -k A(t): the sampling-time derivative is exact too.
        g = jax.grad(lambda a, b: exp.response_function(0.5, a, b)[0])(t1, t2)
        assert float(g) == pytest.approx(-0.5 * np.exp(-0.5 * t1), rel=1e-6)


def test_d_optimal_sampling_time_is_one_over_k() -> None:
    design = optimal_experiment(_decay(), {"k": 0.5}, {"t1": (0.05, 10.0)}, n_starts=2, seed=0)
    assert design.design["t1"] == pytest.approx(2.0, rel=1e-4)


def test_agrees_with_rk4_on_a_piecewise_temperature_profile() -> None:
    """breakpoints become jump_ts; the answer must match RK4 split at the same jumps."""
    temps = (300.0, 360.0, 320.0)
    bps = (1.0, 2.0)

    def rhs(t, x, p, u):
        T = jnp.where(t < bps[0], temps[0], jnp.where(t < bps[1], temps[1], temps[2]))
        k = p["A"] * jnp.exp(-p["E"] * (1.0 / T - 1.0 / 330.0))
        return {"A": -k * x["A"]}

    common = dict(
        states={"A": 1.0},
        parameters={"A": 0.7, "E": 2000.0},
        measured=["A"],
        sample_times=[0.5, 1.5, 2.5, 3.0],
        measurement_error=SIGMA,
        breakpoints=bps,
    )
    theta = {"A": 0.7, "E": 2000.0}
    ref = ode_experiment(rhs, method="rk4", n_steps=200, **common)
    dfx = ode_experiment(rhs, method="diffrax", **common)
    np.testing.assert_allclose(dfx.fim(theta), ref.fim(theta), rtol=1e-6)


def _robertson(sample_times=(0.4, 4.0, 40.0, 400.0), **kw):
    def rhs(t, x, p, u):
        a, b, c = x["A"], x["B"], x["C"]
        return {
            "A": -p["k1"] * a + p["k3"] * b * c,
            "B": p["k1"] * a - p["k3"] * b * c - p["k2"] * b * b,
            "C": p["k2"] * b * b,
        }

    return ode_experiment(
        rhs,
        states={"A": 1.0, "B": 0.0, "C": 0.0},
        parameters={"k1": 0.04, "k2": 3e7, "k3": 1e4},
        measured=["A", "C"],
        sample_times=list(sample_times),
        measurement_error=SIGMA,
        **kw,
    )


def test_stiff_robertson_sensitivities_match_independent_reference() -> None:
    """Robertson kinetics: Kvaerno5 vs Radau + central differences, both tight."""
    from scipy.integrate import solve_ivp

    theta = np.array([0.04, 3e7, 1e4])
    times = [0.4, 4.0, 40.0, 400.0]

    def ref_y(th):
        def f(t, y):
            return [
                -th[0] * y[0] + th[2] * y[1] * y[2],
                th[0] * y[0] - th[2] * y[1] * y[2] - th[1] * y[1] ** 2,
                th[1] * y[1] ** 2,
            ]

        s = solve_ivp(f, (0, 400), [1, 0, 0], "Radau", t_eval=times, rtol=1e-12, atol=1e-16)
        return np.concatenate([[s.y[0, i], s.y[2, i]] for i in range(len(times))])

    J_ref = np.zeros((8, 3))
    for j in range(3):
        h = 1e-5 * theta[j]
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        J_ref[:, j] = (ref_y(tp) - ref_y(tm)) / (2 * h)
    th = dict(zip(("k1", "k2", "k3"), theta))
    J = _robertson(method="diffrax").jacobian(th)
    # Compare relative sensitivities theta_j dy/dtheta_j (the raw columns span 9 decades).
    scale = np.max(np.abs(J_ref * theta))
    assert np.max(np.abs((J - J_ref) * theta)) / scale < 1e-7

    # The fixed-step schemes cannot integrate this at a practical step count.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert not np.all(np.isfinite(_robertson(method="rk4", n_steps=400).jacobian(th)))


def test_failed_solve_gives_nan_and_check_accuracy_reports_it() -> None:
    """max_steps exhausted: NaN responses, not an exception; check_accuracy says inf."""
    exp = _robertson(method="diffrax", solver="tsit5", max_steps=50)
    th = {"k1": 0.04, "k2": 3e7, "k3": 1e4}
    assert np.all(np.isnan(list(exp.predict(th).values())))
    # The sensitivities must be NaN too, not zero: a zero FIM would pass silently.
    assert np.all(np.isnan(exp.jacobian(th)))
    with pytest.warns(UserWarning, match="max_steps"):  # diffrax-specific advice
        assert np.all(np.isnan(compute_fim(exp, th).fim))
    with pytest.warns(UserWarning, match="not converged") as rec:
        assert exp.check_accuracy(th) == float("inf")
    msg = str(rec[0].message)
    # The advice matches the failure: raise max_steps / use a stiff solver,
    # not "tighten rtol/atol" (which would make a max_steps failure worse).
    assert "raise max_steps" in msg and "kvaerno5" in msg
    assert "tighten" not in msg


def test_check_accuracy_failed_stiff_solver_advises_max_steps_only() -> None:
    exp = _robertson(method="diffrax", solver="kvaerno5", max_steps=3)
    th = {"k1": 0.04, "k2": 3e7, "k3": 1e4}
    with pytest.warns(UserWarning, match="raise max_steps") as rec:
        assert exp.check_accuracy(th) == float("inf")
    msg = str(rec[-1].message)
    assert "stiff solver" not in msg and "tighten" not in msg


def test_check_accuracy_unconverged_finite_advises_tolerances() -> None:
    exp = _consecutive(rtol=1e-2, atol=1e-2)
    with pytest.warns(UserWarning, match="tighten the solver rtol/atol"):
        exp.check_accuracy({"k1": 0.8, "k2": 0.3}, rtol=1e-12)


def test_check_accuracy_is_small_at_default_tolerances() -> None:
    assert _consecutive().check_accuracy({"k1": 0.8, "k2": 0.3}, warn=False) < 1e-6


def test_estimate_recovers_parameters() -> None:
    exp = _consecutive()
    truth = {"k1": 0.8, "k2": 0.3}
    data = exp.predict(truth)
    fit = exp.estimate(data, initial_guess={"k1": 0.5, "k2": 0.5})
    assert fit.parameters["k1"] == pytest.approx(0.8, rel=1e-6)
    assert fit.parameters["k2"] == pytest.approx(0.3, rel=1e-6)
    np.testing.assert_allclose(fit.fim, exp.fim(truth), rtol=1e-5)


def test_campaign_of_runs_with_designed_initial_concentration() -> None:
    exp = ode_experiment(
        lambda t, x, p, u: {"A": -p["k"] * x["A"]},
        states={"A": "A0"},
        parameters={"k": 0.5},
        measured=["A"],
        sample_times=[1.0, 2.0],
        design_inputs={"A0": (0.1, 5.0)},
        measurement_error=SIGMA,
        method="diffrax",
    )
    runs = [{"A0": 1.0}, {"A0": 2.0}]
    camp = campaign_experiment(exp, runs)
    single = sum(exp.fim({"k": 0.5}, r) for r in runs)
    np.testing.assert_allclose(compute_fim(camp, {"k": 0.5}).fim, single, rtol=1e-8)


@pytest.mark.slow
def test_batch_design_matches_rk4() -> None:
    """batch_optimal_experiment vmaps the solve over candidate designs."""

    def rhs(t, x, p, u):
        k = p["A"] * jnp.exp(-p["E"] * (1.0 / u["T"] - 1.0 / 350.0))
        return {"A": -k * x["A"]}

    common = dict(
        states={"A": 1.0},
        parameters={"A": 0.5, "E": 3000.0},
        measured=["A"],
        sample_times=[1.0, 3.0],
        design_inputs={"T": (300.0, 400.0)},
        measurement_error=SIGMA,
    )
    theta = {"A": 0.5, "E": 3000.0}
    kw = dict(n_experiments=3, seed=0)
    a = batch_optimal_experiment(
        ode_experiment(rhs, method="diffrax", **common), theta, {"T": (300.0, 400.0)}, **kw
    )
    b = batch_optimal_experiment(
        ode_experiment(rhs, n_steps=100, **common), theta, {"T": (300.0, 400.0)}, **kw
    )
    ta = sorted(d["T"] for d in a.designs)
    tb = sorted(d["T"] for d in b.designs)
    np.testing.assert_allclose(ta, tb, atol=0.5)


def test_simulate_returns_trajectory() -> None:
    out = _consecutive().simulate({"k1": 0.8, "k2": 0.3}, times=[0.0, 1.0, 5.0])
    np.testing.assert_allclose(out["A"], np.exp(-0.8 * np.array([0.0, 1.0, 5.0])), rtol=1e-7)


def test_bad_options_are_rejected() -> None:
    with pytest.raises(ValueError, match="solver must be one of"):
        _decay(solver="euler")
    with pytest.raises(ValueError, match="rtol must be a finite positive number"):
        _decay(rtol=0.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"rtol": float("inf")}, "rtol must be a finite positive number"),
        ({"rtol": float("nan")}, "rtol must be a finite positive number"),
        ({"atol": float("inf")}, "atol must be a finite positive number"),
        ({"atol": -1e-9}, "atol must be a finite positive number"),
        ({"atol": True}, "atol must be a finite positive number"),
        ({"rtol": "tight"}, "rtol must be a finite positive number"),
        ({"max_steps": 1.5}, "max_steps must be an integer"),
        ({"max_steps": 4096.0}, "max_steps must be an integer"),
        ({"max_steps": True}, "max_steps must be an integer"),
        ({"max_steps": 0}, "max_steps must be an integer >= 1"),
    ],
)
def test_bad_tolerances_and_step_limits_name_the_argument(kwargs, match) -> None:
    # inf used to pass and die later in an opaque lineax error; 1.5 was
    # silently truncated and True accepted as 1.
    with pytest.raises(ValueError, match=match):
        _decay(**kwargs)


def test_numpy_integer_max_steps_is_accepted() -> None:
    _decay(max_steps=np.int64(100))


def test_refine_uses_a_finite_difference_step_above_the_solver_noise(monkeypatch) -> None:
    """Issue 93: scipy's default 1.5e-8 step measures diffrax's error, not the slope."""
    import discopt.doe._fd as fd_mod
    from discopt.doe._fd import adaptive_fd_step
    from discopt.doe.fim import ParameterScaledExperiment

    exp = _decay()
    assert adaptive_fd_step(exp) == pytest.approx(np.sqrt(exp.rtol))
    assert adaptive_fd_step(_decay(method="rk4")) is None
    wrapped = ParameterScaledExperiment(exp, np.array([0.5]))
    assert adaptive_fd_step(wrapped) == pytest.approx(np.sqrt(exp.rtol))
    assert adaptive_fd_step(_decay(method="rk4"), exp) == pytest.approx(np.sqrt(exp.rtol))

    seen = []
    real_minimize = fd_mod.minimize

    def spy(fun, x0, **kw):
        seen.append((np.asarray(x0, dtype=float).copy(), kw))
        return real_minimize(fun, x0, **kw)

    monkeypatch.setattr(fd_mod, "minimize", spy)
    design = optimal_experiment(
        exp, {"k": 0.5}, {"t1": (0.05, 10.0)}, n_starts=1, initial_designs=[{"t1": 5.0}]
    )
    assert design.design["t1"] == pytest.approx(2.0, rel=1e-4)
    x0, kw = seen[0]
    # coordinates normalized to [1, 2], so scipy's relative step stays at 1-2 x
    # sqrt(rtol) of the range even next to the lower bound
    assert kw["bounds"] == [(1.0, 2.0)]
    assert x0[0] == pytest.approx(1.0 + (5.0 - 0.05) / (10.0 - 0.05))
    assert kw["jac"] == "3-point"
    assert kw["options"] == {"finite_diff_rel_step": pytest.approx(1e-4)}


def test_minimize_in_box_maps_the_box_and_its_constraints() -> None:
    from discopt.doe._fd import minimize_in_box

    calls = []

    def f(x):
        calls.append(np.array(x, dtype=float))
        return float((x[0] - 3.0) ** 2 + (x[1] - 0.5) ** 2 + x[2] ** 2)

    # x0 next to the lower bound: the central-difference probes stay ~fd_eps of
    # the range away, not fd_eps * (distance from the bound)
    res = minimize_in_box(
        f,
        [1e-9, 0.0, 1.0],
        bounds=[(0.0, 10.0), (0.0, 1.0), (None, None)],
        fd_eps=1e-4,
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": lambda x: 2.5 - x[0]}],
    )
    np.testing.assert_allclose(res.x, [2.5, 0.5, 0.0], atol=1e-5)
    first = [c for c in calls[1:4] if c[1] == 0.0 and c[2] == 1.0]
    assert min(abs(c[0] - 1e-9) for c in first if c[0] != 1e-9) > 5e-4
    # no fd_eps: plain scipy, untouched coordinates
    plain = minimize_in_box(
        f, [1.0, 0.0, 1.0], bounds=[(0, 10)] * 3, fd_eps=None, method="L-BFGS-B"
    )
    np.testing.assert_allclose(plain.x, [3.0, 0.5, 0.0], atol=1e-4)


_ROB = {"k1": 0.04, "k2": 3e7, "k3": 1e4}


@pytest.mark.slow
def test_optimal_sampling_time_on_robertson_moves_off_its_start() -> None:
    """Issue 93: the refinement returned its start (t4 = 400) on stiff Robertson kinetics.

    log det rises from t4 = 400 s to a maximum near 925 s; the slope there is
    ~5e-4 per second, far below the solver noise seen by a 1.5e-8 s step.
    """
    m = _robertson(
        sample_times=(0.4, 4.0, 40.0, "t4"),
        design_inputs={"t4": (1.0, 4000.0)},
        method="diffrax",
    )
    d = optimal_experiment(
        m, _ROB, {"t4": (1.0, 4000.0)}, n_starts=1, seed=0, initial_designs=[{"t4": 400.0}]
    )
    assert 880.0 < d.design["t4"] < 970.0
    assert d.criterion_value > -47.881


@pytest.mark.slow
def test_joint_batch_refines_sampling_times_on_robertson() -> None:
    """Review of issue 93: the joint batch refinement kept scipy's default step.

    From the stack [2548.21, 1079.88] s it did not move (objective 45.870
    against 45.800 at the optimum).
    """
    from discopt.doe.design import _joint_batch

    m = _robertson(
        sample_times=(0.4, 4.0, 40.0, "t4"),
        design_inputs={"t4": (1.0, 4000.0)},
        method="diffrax",
    )
    start = [{"t4": 2548.21}, {"t4": 1079.88}]

    def total(designs):
        return np.linalg.slogdet(sum(compute_fim(m, _ROB, d).fim for d in designs))[1]

    res = _joint_batch(
        m,
        _ROB,
        {"t4": (1.0, 4000.0)},
        2,
        criterion="determinant",
        prior_fim=None,
        n_starts=0,
        local_refine=True,
        seed=0,
        extra_starts=[start],
        n_refine=1,
    )
    moved = [abs(d["t4"] - s["t4"]) for d, s in zip(res.designs, start)]
    assert max(moved) > 10.0
    assert total(res.designs) > total(start) + 0.01
