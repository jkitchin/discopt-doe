"""Tests for discopt.doe.identification_report.

The formulas are checked against scipy.stats on a hand-built result, and the
verdicts on real fits: noisy data from the true model passes the chi-square
adequacy test, a wrong model fails it, and a parameter the data cannot see
fails its t-test.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

from types import SimpleNamespace

import numpy as np
import pytest
from discopt.doe import identification_report
from discopt.doe.dynamic import ode_experiment
from scipy import stats

SIGMA = 0.01


def _result(**kw):
    base = {
        "parameters": {"a": 2.0, "b": 0.05},
        "parameter_names": ["a", "b"],
        "covariance": np.array([[0.01, 0.0018], [0.0018, 0.0016]]),
        "objective": 12.0,
        "n_observations": 12,
    }
    base.update(kw)
    return SimpleNamespace(**base)


def test_statistics_match_scipy() -> None:
    rep = identification_report(_result(), alpha=0.05)
    dof = 10
    assert rep.dof == dof
    t_ref = stats.t.ppf(0.975, dof)
    assert rep.t_ref == pytest.approx(t_ref)

    a = rep["a"]
    assert a.std_error == pytest.approx(0.1)
    assert a.t_value == pytest.approx(20.0)
    assert a.p_value == pytest.approx(2 * stats.t.sf(20.0, dof))
    assert (a.ci_lower, a.ci_upper) == pytest.approx((2 - t_ref * 0.1, 2 + t_ref * 0.1))
    assert a.relative_precision == pytest.approx(t_ref * 0.1 / 2.0)
    assert a.significant

    b = rep["b"]  # se 0.04, t = 1.25 < t_ref
    assert b.t_value == pytest.approx(1.25)
    assert not b.significant
    assert rep.insignificant == ["b"] and not rep.all_significant

    assert rep.chi2_ref == pytest.approx(stats.chi2.ppf(0.95, dof))
    assert rep.chi2_p_value == pytest.approx(stats.chi2.sf(12.0, dof))
    assert rep.reduced_chi2 == pytest.approx(1.2)
    assert rep.adequate is True
    assert rep.correlation[0, 1] == pytest.approx(0.0018 / (0.1 * 0.04))
    assert rep.high_correlations == []


def test_alpha_changes_intervals_and_tests() -> None:
    wide = identification_report(_result(), alpha=0.01)
    narrow = identification_report(_result(), alpha=0.2)
    assert wide["a"].ci_upper > narrow["a"].ci_upper
    assert wide.chi2_ref > narrow.chi2_ref


def test_lack_of_fit_and_scaling() -> None:
    rep = identification_report(_result(objective=40.0))
    assert rep.adequate is False
    assert any("lack of fit" in w for w in rep.warnings)
    scaled = identification_report(_result(objective=40.0), scale_by_chi2=True)
    assert scaled.covariance_scaled
    assert scaled["a"].std_error == pytest.approx(0.1 * np.sqrt(4.0))


def test_high_correlation_flagged() -> None:
    cov = np.array([[0.01, 0.00396], [0.00396, 0.0016]])  # rho = 0.99
    rep = identification_report(_result(covariance=cov))
    assert len(rep.high_correlations) == 1
    a, b, r = rep.high_correlations[0]
    assert (a, b) == ("a", "b") and r == pytest.approx(0.99)


def test_no_residual_dof() -> None:
    rep = identification_report(_result(n_observations=2, objective=0.0))
    assert rep.dof == 0 and rep.adequate is None
    assert np.isnan(rep.chi2_ref) and np.isnan(rep["a"].p_value)
    assert np.isfinite(rep["a"].ci_lower)  # falls back to t(1 dof), as the base estimator
    assert any("no residual" in w for w in rep.warnings)


def test_parameter_on_bound() -> None:
    cov = np.array([[0.01, np.nan], [np.nan, np.nan]])
    rep = identification_report(_result(covariance=cov, active_bounds={"b": "lower"}))
    assert rep.dof == 11  # the bound parameter is not estimated
    assert rep["b"].on_bound == "lower" and np.isnan(rep["b"].std_error)
    assert rep.all_significant  # parameters on a bound are excluded
    assert np.isnan(rep.correlation[1, 0])


def test_summary_and_dict() -> None:
    rep = identification_report(_result())
    text = rep.summary()
    assert "chi-square" in text and "adequate" in text and "*" in text
    d = rep.to_dict()
    assert d["parameters"][1]["significant"] is False and d["dof"] == 10


def test_bad_arguments() -> None:
    with pytest.raises(ValueError, match="alpha"):
        identification_report(_result(), alpha=1.5)
    with pytest.raises(ValueError, match="correlation_threshold"):
        identification_report(_result(), correlation_threshold=1.0)
    with pytest.raises(KeyError):
        identification_report(_result())["zzz"]


def _consecutive():
    return ode_experiment(
        lambda t, x, p, u: {
            "A": -p["k1"] * x["A"],
            "B": p["k1"] * x["A"] - p["k2"] * x["B"],
        },
        states={"A": 1.0, "B": 0.0},
        parameters={"k1": 0.8, "k2": 0.3},
        measured=["A", "B"],
        sample_times=[0.5, 1.0, 2.0, 4.0, 6.0, 8.0],
        measurement_error=SIGMA,
        n_steps=80,
    )


def _noisy(exp, theta, seed, replicates=4):
    rng = np.random.default_rng(seed)
    y = exp.predict(theta)
    return {k: v + SIGMA * rng.standard_normal(replicates) for k, v in y.items()}


def test_true_model_with_correct_errors_is_adequate() -> None:
    exp = _consecutive()
    fit = exp.estimate(_noisy(exp, {"k1": 0.8, "k2": 0.3}, seed=1))
    rep = identification_report(fit)
    assert rep.dof == 48 - 2
    assert rep.adequate and rep.all_significant
    assert 0.5 < rep.reduced_chi2 < 1.6
    for name, true in (("k1", 0.8), ("k2", 0.3)):
        assert rep[name].ci_lower < true < rep[name].ci_upper


def test_wrong_model_fails_adequacy() -> None:
    """Data with a B -> A back-reaction fitted by the irreversible model."""
    truth = ode_experiment(
        lambda t, x, p, u: {
            "A": -p["k1"] * x["A"] + p["kr"] * x["B"],
            "B": p["k1"] * x["A"] - p["k2"] * x["B"] - p["kr"] * x["B"],
        },
        states={"A": 1.0, "B": 0.0},
        parameters={"k1": 0.8, "k2": 0.3, "kr": 0.2},
        measured=["A", "B"],
        sample_times=[0.5, 1.0, 2.0, 4.0, 6.0, 8.0],
        measurement_error=SIGMA,
        n_steps=80,
    )
    data = _noisy(truth, {"k1": 0.8, "k2": 0.3, "kr": 0.2}, seed=2)
    rep = identification_report(_consecutive().estimate(data))
    assert rep.adequate is False and rep.reduced_chi2 > 5
    assert any("lack of fit" in w for w in rep.warnings)


def test_invisible_parameter_is_not_significant() -> None:
    """Only the product a*b enters the model: the pair is perfectly correlated."""
    exp = ode_experiment(
        lambda t, x, p, u: {"A": -p["a"] * p["b"] * x["A"]},
        states={"A": 1.0},
        parameters={"a": (1.0, 0.01, 100.0), "b": (0.5, 0.01, 100.0)},
        measured=["A"],
        sample_times=[0.5, 1.0, 2.0, 4.0],
        measurement_error=SIGMA,
    )
    fit = exp.estimate(_noisy(exp, {"a": 1.0, "b": 0.5}, seed=3))
    rep = identification_report(fit)
    assert rep.insignificant == ["a", "b"]
    ((p, q, rho),) = rep.high_correlations
    assert (p, q) == ("a", "b") and rho == pytest.approx(-1.0, abs=1e-3)
