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
    assert rep.high_correlations == ()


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
    # No t-distribution with 0 dof: the intervals use the normal quantile (the
    # declared errors), not an arbitrary t(1 dof) (+-12.7 se at alpha = 0.05).
    z = stats.norm.ppf(0.975)
    assert rep.t_ref == pytest.approx(z)
    assert rep["a"].ci_lower == pytest.approx(2.0 - z * 0.1)
    assert rep["a"].ci_upper == pytest.approx(2.0 + z * 0.1)
    assert any("no residual" in w and "normal quantile" in w for w in rep.warnings)


def test_negative_dof_uses_normal_quantile() -> None:
    rep = identification_report(_result(n_observations=1, objective=0.0), alpha=0.1)
    assert rep.dof == -1
    assert rep.t_ref == pytest.approx(stats.norm.ppf(0.95))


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


def test_invisible_parameter_is_not_identifiable() -> None:
    """Only the product a*b enters the model: the FIM has rank 1.

    The verdict must come from the FIM's rank, not from the covariance, whose
    diagonal for a singular FIM depends on how (and on which BLAS) it was
    inverted: on macOS arm64 ``inv`` gave negative variances, so a test on the
    correlation alone failed there.
    """
    exp = ode_experiment(
        lambda t, x, p, u: {"A": -p["a"] * p["b"] * x["A"]},
        states={"A": 1.0},
        parameters={"a": (1.0, 0.01, 100.0), "b": (0.5, 0.01, 100.0)},
        measured=["A"],
        sample_times=[0.5, 1.0, 2.0, 4.0],
        measurement_error=SIGMA,
    )
    rep = identification_report(exp.estimate(_noisy(exp, {"a": 1.0, "b": 0.5}, seed=3)))
    assert rep.identifiable is False and rep.fim_rank == 1
    assert rep.unidentifiable == ("a", "b")
    assert rep.insignificant == ["a", "b"] and not rep.all_significant
    assert any("rank 1" in w and "diagnose_identifiability" in w for w in rep.warnings)


def _product_fim():
    """The review's reproducer: y = exp(-a b t), FIM eigenvalues [-4e-14, 1.7e4]."""
    t = np.array([0.5, 1.0, 2.0, 4.0])
    a, b = 1.0, 0.5
    y = np.exp(-a * b * t)
    J = np.column_stack([-b * t * y, -a * t * y]) / SIGMA
    return J.T @ J


@pytest.mark.parametrize(
    "cov",
    [
        np.linalg.pinv(_product_fim()),  # the base estimator: finite, *small* errors
        np.array([[-1.1e11, 5.5e10], [5.5e10, -2.8e10]]),  # inv() on macOS arm64
        np.array([[1.8e11, -9.2e10], [-9.2e10, 4.6e10]]),  # inv() on Linux
    ],
    ids=["pinv", "inv-negative", "inv-positive"],
)
def test_singular_fim_verdict_does_not_depend_on_the_inverse(cov) -> None:
    res = _result(
        parameters={"a": 1.0, "b": 0.5},
        covariance=cov,
        fim=_product_fim(),
        objective=14.0,
        n_observations=16,
    )
    rep = identification_report(res)
    assert rep.identifiable is False and rep.fim_rank == 1
    assert not rep["a"].significant and not rep["b"].significant
    assert not rep["a"].identifiable and np.isnan(rep["a"].std_error)
    assert "not identifiable" in rep.summary()


def test_rank_check_is_unit_independent() -> None:
    """A well-determined pair at very different scales is not 'singular'."""
    fim = np.diag([1e-12, 1e12])  # se: 1e6 on theta=1e7, 1e-6 on theta=1e-5
    res = _result(
        parameters={"a": 1e7, "b": 1e-5},
        covariance=np.linalg.inv(fim),
        fim=fim,
        objective=10.0,
    )
    rep = identification_report(res)
    assert rep.identifiable is True and rep.fim_rank == 2


def _abc():
    return ode_experiment(
        lambda t, x, p, u: {
            "A": -p["k1"] * x["A"],
            "B": p["k1"] * x["A"] - p["k2"] * x["B"],
        },
        states={"A": 1.0, "B": 0.0},
        parameters={"k1": 0.8, "k2": (0.5, 0.5, 10.0)},  # k2's lower bound above the truth
        measured=["A", "B"],
        sample_times=[0.5, 1.0, 2.0, 4.0, 6.0, 8.0],
        measurement_error=SIGMA,
        n_steps=80,
    )


def test_ode_fit_marks_fixed_parameters() -> None:
    exp = _consecutive()
    fit = exp.estimate(_noisy(exp, {"k1": 0.8, "k2": 0.3}, seed=4), fixed_parameters={"k2": 0.3})
    assert fit.active_bounds == {"k2": "fixed"}
    assert np.isnan(fit.covariance[1]).all() and np.isfinite(fit.covariance[0, 0])
    rep = identification_report(fit)
    assert rep.dof == 48 - 1
    assert rep["k2"].on_bound == "fixed" and not rep["k2"].significant
    assert rep["k1"].significant


def test_ode_fit_marks_parameter_on_bound() -> None:
    truth = _consecutive()
    fit = _abc().estimate(_noisy(truth, {"k1": 0.8, "k2": 0.3}, seed=5))
    assert fit.parameters["k2"] == pytest.approx(0.5)
    assert fit.active_bounds == {"k2": "lower"}
    rep = identification_report(fit)
    assert rep["k2"].on_bound == "lower" and not rep["k2"].significant
    assert any("on a bound" in w for w in rep.warnings)


def test_campaign_fit_marks_fixed_parameters() -> None:
    from discopt.doe.runs import campaign_experiment

    exp = ode_experiment(
        lambda t, x, p, u: {"A": -p["k"] * x["A"], "B": p["k"] * x["A"] - p["j"] * x["B"]},
        states={"A": "A0", "B": 0.0},
        parameters={"k": 0.8, "j": 0.3},
        measured=["A", "B"],
        sample_times=[1.0, 3.0],
        design_inputs={"A0": (0.1, 5.0)},
        measurement_error=SIGMA,
    )
    runs = [{"A0": 1.0}, {"A0": 2.0}]
    camp = campaign_experiment(exp, runs)
    data = {k: v for k, v in camp.predict({"k": 0.8, "j": 0.3}).items()}
    fit = camp.estimate(data, fixed_parameters={"j": 0.3})
    assert fit.active_bounds == {"j": "fixed"}
    assert identification_report(fit)["j"].on_bound == "fixed"


def test_degenerate_inputs() -> None:
    nan_obj = identification_report(_result(objective=float("nan")))
    assert nan_obj.adequate is None and any("not a finite number" in w for w in nan_obj.warnings)
    assert not any("lack of fit" in w for w in nan_obj.warnings)

    no_dof = identification_report(_result(n_observations=1, objective=0.0))
    assert not no_dof.all_significant and no_dof.insignificant == ["a", "b"]

    zero = identification_report(_result(covariance=np.array([[0.0, 0.0], [0.0, 0.0016]])))
    assert not zero["a"].significant and any("zero variance" in w for w in zero.warnings)

    with pytest.raises(ValueError, match="shape"):
        identification_report(_result(covariance=np.eye(3)))
    with pytest.raises(ValueError, match="shape"):
        identification_report(_result(covariance=np.float64(1.0)))
    with pytest.raises(ValueError, match="mapping"):
        identification_report(_result(parameters=np.array([2.0, 0.05])))


def test_correlation_clipped_and_report_immutable() -> None:
    cov = np.array([[1.0, 1.0000001], [1.0000001, 1.0]])
    rep = identification_report(_result(covariance=cov))
    assert np.nanmax(np.abs(rep.correlation)) <= 1.0
    assert isinstance(rep.warnings, tuple) and isinstance(rep.parameters, tuple)
    with pytest.raises(ValueError):
        rep.correlation[0, 1] = 0.0


# --- second review: one Jacobi-scaled rank test for the verdict and the inverse ---


def _linear_fit(X, theta, sigma=SIGMA, seed=0, active_bounds=None):
    """A weighted linear least-squares fit, as an EstimationResult-like object."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    y = X @ np.asarray(theta, dtype=float) + sigma * rng.standard_normal(X.shape[0])
    names = [f"p{i}" for i in range(X.shape[1])]
    J = X / sigma
    F = J.T @ J
    th, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = (y - X @ th) / sigma
    return SimpleNamespace(
        parameters=dict(zip(names, th)),
        parameter_names=names,
        covariance=np.linalg.pinv(F),
        fim=F,
        objective=float(r @ r),
        n_observations=X.shape[0],
        active_bounds=active_bounds or {},
    )


def test_unit_spread_of_1e8_is_not_singular() -> None:
    """Review item A: the same model with k2 written as 3e7 * 1e-8 (cond(F) ~ 3e16).

    The old free_covariance used np.linalg.matrix_rank (absolute tolerance),
    called it rank 1 and gave k2 a pseudo-inverse standard error of ~1e-12
    (t ~ 1e19). Both parameterizations must give the same relative precision.
    """

    def make(scale, k2):
        return ode_experiment(
            lambda t, x, p, u: {
                "A": -p["k1"] * x["A"],
                "B": p["k1"] * x["A"] - scale * p["k2"] * x["B"],
            },
            states={"A": 1.0, "B": 0.0},
            parameters={"k1": 0.3, "k2": k2},
            measured=["A", "B"],
            sample_times=[0.5, 1.0, 2.0, 4.0, 6.0, 8.0],
            measurement_error=SIGMA,
            n_steps=80,
        )

    plain, scaled = make(1.0, 0.3), make(1e-8, 3e7)
    data = _noisy(plain, {"k1": 0.3, "k2": 0.3}, seed=6)
    r_plain = identification_report(plain.estimate(data))
    fit_scaled = scaled.estimate(data)
    assert np.linalg.cond(fit_scaled.fim) > 1e15
    r_scaled = identification_report(fit_scaled)
    assert r_scaled.identifiable and r_scaled.fim_rank == 2
    for name in ("k1", "k2"):
        assert r_scaled[name].relative_precision == pytest.approx(
            r_plain[name].relative_precision, rel=1e-3
        )
        assert r_scaled[name].t_value == pytest.approx(r_plain[name].t_value, rel=1e-3)
    # The fit's own covariance agrees (it is built by the same helper).
    se_fit = np.sqrt(fit_scaled.covariance[1, 1])
    assert se_fit == pytest.approx(r_scaled["k2"].std_error, rel=1e-6)
    assert se_fit / 3e7 == pytest.approx(r_plain["k2"].std_error / 0.3, rel=1e-3)


def test_estimate_near_zero_is_not_significant_not_unidentifiable() -> None:
    """Review item B: the verdict must not depend on the estimate's value."""
    x = np.linspace(0.1, 1.0, 12)
    X = np.column_stack([x, x**2])
    for b in (0.0, 1e-9, 1e-5):
        rep = identification_report(_linear_fit(X, [1.0, b], seed=1))
        assert rep.identifiable and rep.fim_rank == 2 and rep.unidentifiable == ()
        assert np.isfinite(rep["p1"].std_error)


def test_whole_null_combination_flagged_at_different_magnitudes() -> None:
    """Review item B: y = (a + b) x + c x^2 with a = 1, b = 1e-3: a and b both."""
    x = np.linspace(0.1, 1.0, 12)
    X = np.column_stack([x, x, x**2])
    for b in (1e-3, 5e-3, 1.0):
        rep = identification_report(_linear_fit(X, [1.0, b, 0.5], seed=2))
        assert rep.fim_rank == 2 and rep.unidentifiable == ("p0", "p1")
        assert rep["p2"].identifiable and rep["p2"].significant
        assert rep.dof == 12 - 2  # effective dof: n - rank
        # Correlations of unidentifiable parameters are pseudo-inverse artifacts.
        assert all("p0" not in c and "p1" not in c for c in rep.high_correlations)
        assert np.isnan(rep.correlation[0, 2]) and np.isnan(rep.correlation[0, 1])


def test_fim_inverse_matches_inv_when_well_posed() -> None:
    from discopt.doe._estimation import fim_inverse

    rng = np.random.default_rng(0)
    J = rng.standard_normal((20, 4)) * np.array([1e-4, 1.0, 1e4, 1e8])
    F = J.T @ J
    out = fim_inverse(F)
    assert out.rank == 4
    np.testing.assert_allclose(out.covariance, np.linalg.inv(F), rtol=1e-6)
    sub = fim_inverse(F, [True, False, True, True])
    assert np.isnan(sub.covariance[1]).all() and sub.rank == 3


def test_objective_none() -> None:
    rep = identification_report(_result(objective=None))
    assert rep.adequate is None and any("not a finite number" in w for w in rep.warnings)
