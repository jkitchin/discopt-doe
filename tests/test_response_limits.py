"""What the confidence of a ``ResponseLimit`` covers, and limits along a run (issue #102)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from discopt.doe import (
    HardToChange,
    ResponseLimit,
    constraints_from_spec,
    constraints_to_spec,
    parse_constraint,
)
from discopt.doe.constraints import (
    N_TIMES,
    ResponsePredictor,
    compile_constraints,
    covariance_factor,
    linear_prediction,
)
from scipy.stats import chi2, norm

BOX = {"A": (0.0, 10.0)}
COV = np.array([[0.04, -0.01], [-0.01, 0.02]])
SIGMA = 0.5


def _predictor(noise=SIGMA, n_parameters=2):
    """y = 1 + 2 A, with uncertain intercept and slope."""
    factor = covariance_factor(COV)

    def evaluate(design, need_std):
        row = np.array([1.0, design["A"]])
        return [{"y": linear_prediction(1 + 2 * design["A"], row, factor)}]

    return ResponsePredictor(["y"], evaluate, noise=[{"y": noise}], n_parameters=n_parameters)


def _largest(z, noise=0.0, limit=9.0):
    """The largest A within the limit, on a fine grid."""
    A = np.linspace(0, 10, 200_001)
    var = COV[0, 0] + 2 * COV[0, 1] * A + COV[1, 1] * A**2 + noise**2
    return A[1 + 2 * A + z * np.sqrt(var) <= limit].max()


def _edge(compiled):
    A = np.linspace(0, 10, 100_001)
    return A[compiled.mask(A[:, None])].max()


ALL = [
    ResponseLimit("y", upper=9, confidence=0.95, whole_batch=True),
    ResponseLimit("y", 1, 9, confidence=0.9, measured=True, name="spec"),
    ResponseLimit("y", upper=9, confidence=0.9, whole_batch=True, measured=True),
    ResponseLimit("y", upper=9, throughout=True),
    ResponseLimit("y", upper=9, confidence=0.99, whole_batch=True, throughout=True),
]


@pytest.mark.parametrize("c", ALL, ids=str)
def test_round_trip_as_data_and_as_text(c):
    assert constraints_from_spec(json.loads(json.dumps(constraints_to_spec(c)))) == [c]
    assert parse_constraint(str(c), responses=["y"]) == c


def test_options_that_say_nothing_are_refused():
    for option in ("whole_batch", "measured"):
        with pytest.raises(ValueError, match="give confidence too"):
            ResponseLimit("y", upper=1, **{option: True})
    with pytest.raises(ValueError, match="only at the sampling times"):
        ResponseLimit("y", upper=1, confidence=0.9, measured=True, throughout=True)


def test_margins():
    one = ResponseLimit("y", upper=9, confidence=0.95)
    assert one.margin_for(6, 2) == (pytest.approx(norm.ppf(0.95)), "one statement")
    batch = ResponseLimit("y", upper=9, confidence=0.95, whole_batch=True)
    assert batch.margin_for(1, 2)[1] == "one statement"
    assert batch.margin_for(4, 2) == (pytest.approx(norm.isf(0.05 / 4)), "Bonferroni")
    # With many runs the bound for all settings at once is the smaller one.
    assert batch.margin_for(100, 2) == (pytest.approx(np.sqrt(chi2.ppf(0.95, 2))), "Scheffe")
    assert batch.margin_for(100)[1] == "Bonferroni"
    two_sided = ResponseLimit("y", 1, 9, confidence=0.95, whole_batch=True)
    assert two_sided.margin_for(4)[0] == pytest.approx(norm.isf(0.05 / 8))
    noisy = ResponseLimit("y", upper=9, confidence=0.95, whole_batch=True, measured=True)
    assert noisy.margin_for(100, 2)[1] == "Bonferroni"
    along = ResponseLimit("y", upper=9, confidence=0.95, throughout=True)
    assert along.margin_for(1)[0] == pytest.approx(norm.isf(0.05 / N_TIMES))


def test_the_margin_of_a_batch_survives_every_way_to_take_it_apart():
    c = compile_constraints(ALL[0], BOX, n_runs=4, predictor=_predictor())
    expected = _largest(norm.isf(0.05 / 4))
    for same in (c, c.per_run(), c.next_run([{"A": 1.0}], 3), c.relaxed()):
        assert _edge(same) == pytest.approx(expected, abs=3e-4)
    # The search may work on one run while the confidence is for all of them.
    single = compile_constraints(ALL[0], BOX, n_runs=1, batch_size=4, predictor=_predictor())
    assert _edge(single) == pytest.approx(expected, abs=3e-4)


def test_measured_adds_the_noise_and_the_error_of_a_setup():
    limit = ResponseLimit("y", upper=9, confidence=0.95, measured=True)
    z = norm.ppf(0.95)
    c = compile_constraints(limit, BOX, n_runs=2, predictor=_predictor())
    assert _edge(c) == pytest.approx(_largest(z, SIGMA), abs=3e-4)
    hard = HardToChange("A", setups=2, variance_ratio=3.0)
    c = compile_constraints([limit, hard], BOX, n_runs=2, predictor=_predictor(), batch_rules=True)
    assert _edge(c) == pytest.approx(_largest(z, 2 * SIGMA), abs=3e-4)


@pytest.mark.parametrize("measured", [False, True])
def test_the_probability_for_the_batch_against_simulation(measured):
    limit = ResponseLimit("y", 0, 9, confidence=0.9, whole_batch=True, measured=measured)
    X = np.array([[0.5], [3.0], [3.4]])
    c = compile_constraints(limit, BOX, n_runs=3, predictor=_predictor())
    got = c.predictor.joint_probability(limit, X, ["A"], 1.0 if measured else 0.0)
    rng = np.random.default_rng(1)
    theta = rng.multivariate_normal([1, 2], COV, 200_000)
    y = theta @ np.column_stack([np.ones(3), X[:, 0]]).T
    if measured:
        y = y + SIGMA * rng.standard_normal(y.shape)
    assert got == pytest.approx(np.mean(np.all((y >= 0) & (y <= 9), axis=1)), abs=0.03)


def test_the_batch_margin_keeps_its_promise():
    limit = ALL[0]
    c = compile_constraints(limit, BOX, n_runs=5, predictor=_predictor())
    runs = [{"A": a} for a in (0.0, 1.0, *[_edge(c)] * 3)]
    assert c.batch_ok(runs)
    line = c.batch_report(runs)[0]
    assert "Bonferroni" in line or "Scheffe" in line
    assert c.predictor.joint_probability(limit, [[r["A"]] for r in runs], ["A"]) >= 0.95
    # One confidence per run is weaker, and the report says how much is left.
    each = compile_constraints(
        ResponseLimit("y", upper=9, confidence=0.95), BOX, n_runs=5, predictor=_predictor()
    )
    assert "a confidence for each run" in each.batch_report(runs)[0]


def test_throughout_needs_a_model_in_time():
    with pytest.raises(ValueError, match="ODEExperiment"):
        compile_constraints(ALL[3], BOX, predictor=_predictor())


# -- in the designs -----------------------------------------------------------

pytest.importorskip("discopt.estimate")
jax = pytest.importorskip("jax")

from discopt.doe import (  # noqa: E402
    batch_optimal_experiment,
    optimal_experiment,
    robust_optimal_experiment,
)
from discopt.doe.dynamic import ode_experiment  # noqa: E402

THETA = {"a": 1.0, "b": 2.0}
PRIOR = np.linalg.inv(COV)


def _line():
    import discopt.modeling as dm
    from discopt.estimate import Experiment, ExperimentModel

    class Line(Experiment):
        def create_model(self, **kwargs):
            m = dm.Model("line")
            a, b = (m.continuous(p, lb=-100, ub=100) for p in "ab")
            A = m.continuous("A", lb=0, ub=10)
            return ExperimentModel(m, {"a": a, "b": b}, {"A": A}, {"y": a + b * A}, {"y": SIGMA})

    return Line()


@pytest.mark.parametrize("strategy", ["greedy", "joint", "penalized"])
def test_whole_batch_in_a_batch_design(strategy):
    res = batch_optimal_experiment(
        _line(),
        THETA,
        BOX,
        4,
        prior_fim=PRIOR,
        strategy=strategy,
        n_starts=4,
        constraints=ALL[0],
    )
    edge = _largest(norm.isf(0.05 / 4))
    assert max(d["A"] for d in res.designs) == pytest.approx(edge, abs=1e-3)
    assert any("Bonferroni" in line for line in res.batch_constraints)


def test_measured_in_a_design():
    limit = ResponseLimit("y", upper=9, confidence=0.95, measured=True)
    res = optimal_experiment(_line(), THETA, BOX, prior_fim=PRIOR, constraints=limit)
    assert res.design["A"] == pytest.approx(_largest(norm.ppf(0.95), SIGMA), abs=1e-3)


def _intermediate(times=("t1",), **kw):
    """A -> B -> C, with B measured: it rises to a peak, then falls."""
    base = dict(
        states={"A": "c0", "B": 0.0},
        parameters={"k1": 1.0, "k2": 0.5},
        measured=["B"],
        sample_times=list(times),
        design_inputs={"t1": (4.0, 8.0), "c0": (0.5, 4.0)},
        measurement_error=0.02,
    )
    base.update(kw)
    return ode_experiment(
        lambda t, x, p, u: {"A": -p["k1"] * x["A"], "B": p["k1"] * x["A"] - p["k2"] * x["B"]},
        **base,
    )


K = {"k1": 1.0, "k2": 0.5}
KBOX = {"t1": (4.0, 8.0), "c0": (0.5, 4.0)}


def _B(t, c0, k1=1.0, k2=0.5):
    return c0 * k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))


def test_the_path_of_a_run_against_the_exact_solution():
    exp = _intermediate()
    assert set(exp.path_names) == {"A", "B"}
    t, values, slopes = exp.path(K, {"t1": 5.0, "c0": 2.0})
    assert len(t) == N_TIMES and t[0] == 0 and t[-1] == pytest.approx(5.0)
    np.testing.assert_allclose(values["B"], _B(t, 2.0), atol=1e-6)
    np.testing.assert_allclose(values["A"], 2 * np.exp(-t), atol=1e-6)
    h = 1e-5
    by_k1 = (_B(t, 2.0, 1 + h) - _B(t, 2.0, 1 - h)) / (2 * h)
    np.testing.assert_allclose(slopes["B"][:, 0], by_k1, atol=1e-5)


def test_the_path_follows_a_changed_experiment():
    first = _intermediate(times=[1.0, 3.0], design_inputs={"c0": (0.5, 4.0)})
    t, values, _ = first.path(K, {"c0": 1.0}, 11)
    assert t[-1] == 3.0 and values["B"].shape == (11,)
    np.testing.assert_allclose(values["B"], _B(t, 1.0), atol=1e-6)


@pytest.mark.parametrize("confidence", [None, 0.95])
def test_a_limit_throughout_the_run_holds_at_the_peak(confidence):
    # Sampled after the peak, B looks harmless.
    exp, prior = _intermediate(), np.diag([400.0, 900.0])
    peak_time = np.log(2.0) / 0.5
    peak = _B(peak_time, 1.0)
    at_samples = optimal_experiment(
        exp, K, KBOX, prior_fim=prior, constraints=ResponseLimit("B@t1", upper=0.8)
    )
    assert at_samples.design["c0"] * peak > 0.9
    limit = ResponseLimit("B", upper=0.8, confidence=confidence, throughout=True)
    res = optimal_experiment(exp, K, KBOX, prior_fim=prior, constraints=limit)
    highest = res.design["c0"] * peak
    if confidence is None:
        assert highest == pytest.approx(0.8, abs=1e-3)
    else:
        assert highest < 0.8 - 0.01
        draws = np.random.default_rng(0).normal([1, 0.5], [1 / 20, 1 / 30], (4000, 2))
        t = np.linspace(0, res.design["t1"], 400)[:, None]
        ok = _B(t, res.design["c0"], *draws.T).max(axis=0) <= 0.8
        assert ok.mean() >= 0.94


def test_a_state_that_is_not_measured_can_be_limited():
    limit = ResponseLimit("A", upper=1.5, throughout=True)
    res = optimal_experiment(_intermediate(), K, KBOX, constraints=limit)
    assert res.design["c0"] == pytest.approx(1.5, abs=1e-3)
    with pytest.raises(ValueError, match=r"unknown response 'Z'.*along a run"):
        optimal_experiment(
            _intermediate(), K, KBOX, constraints=ResponseLimit("Z", 0, 1, throughout=True)
        )


def test_robust_design_uses_the_spread_of_its_samples():
    limit = ResponseLimit("y", upper=9, confidence=0.95, measured=True)
    draws = np.random.default_rng(0).multivariate_normal([1, 2], COV, 40)
    samples = [{"a": a, "b": b} for a, b in draws]
    res = robust_optimal_experiment(
        _line(), samples, BOX, prior_fim=PRIOR, constraints=limit, n_starts=3
    )
    assert res.designs[0]["A"] == pytest.approx(_largest(norm.ppf(0.95), SIGMA), abs=0.15)


def test_a_certificate_says_how_it_treats_a_batch_confidence():
    from discopt.doe import Target, certify_design

    both = Target.parameters(["a", "b"])
    result = certify_design(_line(), THETA, [{"A": 0.0}, {"A": 3.0}], both, design_bounds=BOX)
    assert "single run" not in result.approximate.region_note
    result = certify_design(
        _line(),
        THETA,
        [{"A": 0.0}, {"A": 3.0}],
        both,
        design_bounds=BOX,
        prior_fim=PRIOR,
        constraints=ALL[0],
    )
    assert "margin of a single run" in result.approximate.region_note
