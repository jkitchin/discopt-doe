"""Regression tests for adversarial findings in discrimination / optimize / surrogate /
exploration (sequential area)."""

from __future__ import annotations

import os
import warnings

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.estimate import Experiment, ExperimentModel

from discopt.doe import (
    DiscriminationCriterion,
    discriminate_design,
    evaluate_discrimination_criterion,
)


class _Power(Experiment):
    """y = a * x**k with measurement error sigma."""

    def __init__(self, k: int, sigma: float = 0.5):
        self.k, self.sigma = k, sigma

    def create_model(self, **kw):
        m = dm.Model(f"pow{self.k}")
        a = m.continuous("a", lb=0.1, ub=5.0)
        x = m.continuous("x", lb=0.0, ub=2.0)
        y = a * x if self.k == 1 else a * x * x
        return ExperimentModel(m, {"a": a}, {"x": x}, {"y": y}, {"y": self.sigma})


LIN_QUAD = {"lin": _Power(1, 5.0), "quad": _Power(2, 5.0)}
PE = {"lin": {"a": 1.0}, "quad": {"a": 1.0}}


# ── 1. Buzzi-Ferraris must not reward agreement ─────────────────────────


@pytest.mark.parametrize("prior", [None, {"lin": np.array([[0.2]]), "quad": np.array([[0.68]])}])
def test_bf_picks_where_models_disagree(prior):
    """y=a·x vs y=a·x²: the models agree at x=0 (both 0) and differ most at x=2."""
    at0 = evaluate_discrimination_criterion(
        LIN_QUAD, PE, {"x": 0.0}, criterion=DiscriminationCriterion.BF, prior_fims=prior
    )
    at2 = evaluate_discrimination_criterion(
        LIN_QUAD, PE, {"x": 2.0}, criterion=DiscriminationCriterion.BF, prior_fims=prior
    )
    assert at0 == pytest.approx(0.0, abs=1e-12)
    assert at2 > at0
    r = discriminate_design(
        LIN_QUAD,
        PE,
        {"x": (0.0, 2.0)},
        criterion=DiscriminationCriterion.BF,
        prior_fims=prior,
        seed=0,
    )
    assert r.design["x"] == pytest.approx(2.0, abs=1e-3)


def test_identical_models_score_zero_for_every_criterion():
    exps = {"a": _Power(1, 0.05), "b": _Power(1, 0.05)}
    pe = {"a": {"a": 1.0}, "b": {"a": 1.0}}
    prior = {"a": np.array([[4.0]]), "b": np.array([[4.0]])}
    for crit in (
        DiscriminationCriterion.HR,
        DiscriminationCriterion.BF,
        DiscriminationCriterion.BH,
        DiscriminationCriterion.MI,
    ):
        for pf in (None, prior):
            v = evaluate_discrimination_criterion(
                exps, pe, {"x": 1.5}, criterion=crit, prior_fims=pf, seed=0
            )
            assert v == pytest.approx(0.0, abs=1e-9), (crit, pf)


def test_prediction_covariance_is_prior_based_and_reported():
    """V comes from the prior FIM; without one it is 0, never the run's own FIM."""
    r = discriminate_design(LIN_QUAD, PE, {"x": (0.0, 2.0)}, seed=0)
    for V in r.prediction_covariances.values():
        np.testing.assert_array_equal(V, np.zeros((1, 1)))
    assert any("prior_fims" in w for w in r.warnings)

    prior = {"lin": np.array([[0.2]]), "quad": np.array([[0.68]])}
    r = discriminate_design(LIN_QUAD, PE, {"x": (0.0, 2.0)}, prior_fims=prior, seed=0)
    x = r.design["x"]
    assert r.prediction_covariances["lin"][0, 0] == pytest.approx(x**2 / 0.2)
    assert r.prediction_covariances["quad"][0, 0] == pytest.approx(x**4 / 0.68)
    assert not any("prior_fims" in w for w in r.warnings)


def test_bf_warns_when_no_run_can_discriminate():
    """BF's rule: discrimination needs max T > number of responses."""
    r = discriminate_design(
        LIN_QUAD, PE, {"x": (0.0, 2.0)}, criterion=DiscriminationCriterion.BF, seed=0
    )
    assert any("does not exceed the number of responses" in w for w in r.warnings)
    sharp = {"lin": _Power(1, 0.05), "quad": _Power(2, 0.05)}
    r = discriminate_design(sharp, PE, {"x": (0.0, 2.0)}, criterion=DiscriminationCriterion.BF)
    assert not any("does not exceed" in w for w in r.warnings)


def test_mi_is_within_its_bounds_and_zero_priors_are_quiet():
    sharp = {"lin": _Power(1, 0.05), "quad": _Power(2, 0.05)}
    mi = evaluate_discrimination_criterion(
        sharp, PE, {"x": 2.0}, criterion=DiscriminationCriterion.MI, seed=0
    )
    assert 0.0 <= mi <= np.log(2) + 1e-12
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for crit in (DiscriminationCriterion.MI, DiscriminationCriterion.JR):
            v = evaluate_discrimination_criterion(
                sharp, PE, {"x": 2.0}, criterion=crit, model_priors={"lin": 1, "quad": 0}, seed=0
            )
            assert v == pytest.approx(0.0, abs=1e-8)


# ── 3. sequential_discrimination must not fit new designs as replicates ──


def _quad_truth(seed=0):
    rng = np.random.default_rng(seed)

    def run(d):
        return {"y": float(d["x"] ** 2 + 0.05 * rng.normal())}

    return run


SHARP = {"lin": _Power(1, 0.05), "quad": _Power(2, 0.05)}
GUESS = {"lin": {"a": 1.0}, "quad": {"a": 1.0}}


def test_sequential_discrimination_warns_on_response_keyed_replicates():
    from discopt.doe import sequential_discrimination

    with pytest.warns(UserWarning, match="fitted as replicates"):
        sequential_discrimination(
            SHARP,
            {"y": np.array([1.0])},
            {"x": (0.0, 2.0)},
            n_rounds=2,
            run_experiment=_quad_truth(),
            initial_guesses=GUESS,
            seed=0,
            n_starts=3,
            stop_when_dominant=0.999,
        )


def test_sequential_discrimination_runs_attach_the_design():
    from discopt.doe import sequential_discrimination

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        rounds = sequential_discrimination(
            SHARP,
            None,
            {"x": (0.0, 2.0)},
            initial_runs=[{"x": 1.0, "y": 1.0}],
            n_rounds=4,
            run_experiment=_quad_truth(),
            initial_guesses=GUESS,
            seed=0,
            n_starts=3,
            stop_when_dominant=0.999,
        )
    last = rounds[-1]
    assert last.selection.weights["quad"] > 0.99
    assert last.estimation_results["quad"].parameters["a"] == pytest.approx(1.0, abs=0.05)
    # the round's fit is on the runs before this round's experiment
    assert len(last.runs) == len(rounds)
    assert rounds[0].runs == [{"x": 1.0, "y": 1.0}]


def test_sequential_discrimination_rejects_both_data_forms():
    from discopt.doe import sequential_discrimination

    with pytest.raises(ValueError, match="not both"):
        sequential_discrimination(
            SHARP, {"y": 1.0}, {"x": (0.0, 2.0)}, initial_runs=[{"x": 1.0, "y": 1.0}]
        )


# ── 2. feasibility weighting must not depend on a response offset ────────


def _feas_workbook(tmp_path, offset):
    from openpyxl import load_workbook

    from discopt.doe.workbook import InputSpec, Workbook

    path = tmp_path / f"w{offset}.xlsx"
    Workbook.create(
        path,
        template=None,
        template_args={},
        input_specs=[InputSpec("x", -5.0, 5.0)],
        criterion="custom",
        measurement_error=0.05,
        seed=0,
        response_name="y",
    )
    wb = Workbook.open(path)
    xs = [-4, -2, 0, 1.5, 2.5, 4.5]
    ids = wb.append_runs(0, [{"x": float(x)} for x in xs])
    wb.save()
    book = load_workbook(path)
    sh = book["runs"]
    col = [c.value for c in sh[1]].index("y") + 1
    for i, x in enumerate(xs, start=2):
        if x != 4.5:
            sh.cell(row=i, column=col, value=float(-((x - 2) ** 2) + offset))
    book.save(path)
    return path, ids[-1]


@pytest.mark.parametrize(
    "criterion,acq", [("maximize", "ucb"), ("minimize", "lcb"), ("maximize", "steepest_ascent")]
)
def test_feasibility_pick_is_offset_invariant(tmp_path, criterion, acq):
    pytest.importorskip("sklearn")
    from discopt.doe import optimize_round

    cands = np.linspace(-5, 5, 101).reshape(-1, 1)
    picks = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for off in (0.0, 100.0, -100.0):
            path, bad = _feas_workbook(tmp_path, off)
            r = optimize_round(
                path,
                criterion=criterion,
                acquisition=acq,
                candidates=cands,
                infeasible_runs=[bad],
                seed=0,
            )
            picks.append(r.next_designs[0]["x"])
    assert picks[0] == pytest.approx(picks[1]) == pytest.approx(picks[2])


# ── 4. response-surface latent σ excludes the observation noise ───────────


def test_response_surface_latent_std_excludes_noise():
    pytest.importorskip("sklearn")
    from discopt.doe.surrogate import coerce_surrogate

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (400, 1))
    y = 1 + 2 * X[:, 0] - X[:, 0] ** 2 + 0.5 * rng.normal(size=400)
    s = coerce_surrogate("response-surface")
    s.fit(X, y)
    Xt = np.array([[0.0], [0.5]])
    br = s.estimator[-1]
    phi = s.estimator[:-1].transform(Xt) - br.X_offset_
    exact = np.sqrt(np.einsum("ij,jk,ik->i", phi, br.sigma_, phi))
    _, latent = s.predict_latent(Xt)
    _, total = s.predict(Xt)
    np.testing.assert_allclose(latent, exact, rtol=1e-6)
    assert np.all(latent < 0.2 * total)


# ── 5. gp preset fits the same way whatever the input units ───────────────


@pytest.mark.parametrize("scale", [1000.0, 1e-2])
def test_gp_preset_is_scale_equivariant(scale):
    pytest.importorskip("sklearn")
    from discopt.doe.surrogate import gp_surrogate

    def f(u):
        return np.sin(u / 0.3)

    X = np.linspace(0, 1, 8).reshape(-1, 1)
    Xt = np.linspace(0, 1, 101).reshape(-1, 1)
    y = f(X[:, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = gp_surrogate().fit(X / X.std(), y)
        s = gp_surrogate().fit(X * scale, y)
    mu_ref, sd_ref = ref.predict_latent(Xt / X.std())
    mu, sd = s.predict_latent(Xt * scale)
    np.testing.assert_allclose(mu, mu_ref, atol=1e-4)
    np.testing.assert_allclose(sd, sd_ref, atol=1e-4)
    assert np.sqrt(np.mean((mu - f(Xt[:, 0])) ** 2)) < 0.05


def test_expected_improvement_is_non_negative_and_quiet():
    """EI is >= 0 by definition; the erf-based CDF cancelled to -2e-16 in the tail,
    and a tiny σ overflowed z*z (RuntimeWarning)."""
    from discopt.doe.acquisition import expected_improvement

    class _S:
        def __init__(self, mu, sd):
            self.mu, self.sd = np.asarray(mu, float), np.asarray(sd, float)

        def predict(self, X):
            return self.mu, self.sd

    mu = np.linspace(-40, 0, 4001)
    ei = expected_improvement(_S(mu, np.ones_like(mu)), mu[:, None], y_best=0.0, direction=1)
    assert np.all(ei >= 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ei = expected_improvement(
            _S([2.0, 0.0], [1e-300, 1e-300]), np.zeros((2, 1)), y_best=1.0, direction=1
        )
    np.testing.assert_allclose(ei, [1.0, 0.0])


# ── 6. exploration: non-finite criterion values are never "best" ──────────


class _Lin2(Experiment):
    """y = a + b x: two parameters, so one run never identifies both."""

    def create_model(self, **kw):
        m = dm.Model("lin2")
        a = m.continuous("a", lb=-5, ub=5.0)
        b = m.continuous("b", lb=-5, ub=5.0)
        x = m.continuous("x", lb=0.0, ub=2.0)
        return ExperimentModel(m, {"a": a, "b": b}, {"x": x}, {"y": a + b * x}, {"y": 0.5})


def test_best_point_refuses_when_fim_is_singular_everywhere():
    from discopt.doe import explore_design_space

    with pytest.warns(UserWarning, match="singular at every grid point"):
        r = explore_design_space(_Lin2(), {"a": 0.0, "b": 1.0}, {"x": np.linspace(0, 2, 9)})
    for crit in r.metrics:
        with pytest.raises(ValueError, match="singular"):
            r.best_point(crit)
    # with prior information the grid is informative again
    r = explore_design_space(
        _Lin2(), {"a": 0.0, "b": 1.0}, {"x": np.linspace(0, 2, 9)}, prior_fim=np.diag([4.0, 0.0])
    )
    assert r.best_point("log_det_fim")["x"] == pytest.approx(2.0)


def test_best_point_treats_non_finite_as_worst():
    from discopt.doe.exploration import ExplorationResult

    grid = {"x": np.array([1.0, 2.0, 3.0])}
    res = ExplorationResult(
        grid=grid,
        metrics={
            "log_det_fim": np.array([-np.inf, 1.0, 0.5]),
            "condition_number": np.array([1e17, 3.0, 2.0]),
        },
        design_names=["x"],
    )
    assert res.best_point("log_det_fim")["x"] == 2.0
    assert res.best_point("condition_number")["x"] == 3.0


# ── 2b. model_based_optimize_round's pool folds in failures the same way ──


def test_model_based_pool_pick_is_offset_invariant():
    from discopt.doe.acquisition import expected_improvement, upper_confidence_bound
    from discopt.doe.model_based import _Pool

    X = np.linspace(0, 1, 5).reshape(-1, 1)
    p_feasible = np.array([0.9, 0.6, 0.52, 0.3, 0.1])
    ucb = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    picks = []
    for off in (0.0, 100.0, -100.0):
        pool = _Pool(X, ["x"], None, p_feasible, 1)
        picks.append(pool.pick(ucb + off, lambda: ucb, upper_confidence_bound))
    # The likely failures (P < 0.5) are dropped; the best of the rest wins, whatever the offset.
    assert picks == [2, 2, 2]
    # EI is weighted by P(feasible): 1.5 * 0.9 beats 2.0 * 0.52.
    pool = _Pool(X, ["x"], None, p_feasible, 1)
    ei = np.array([1.5, 0.1, 2.0, 4.0, 5.0])
    assert pool.pick(ei, lambda: ucb, expected_improvement) == 0
    # Everything likely to fail: take the most likely to work.
    pool = _Pool(X, ["x"], None, np.array([0.1, 0.4, 0.2, 0.3, 0.05]), 1)
    assert pool.pick(ucb, lambda: ucb, upper_confidence_bound) == 1
