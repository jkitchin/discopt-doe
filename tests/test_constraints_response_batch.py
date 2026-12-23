"""``ResponseLimit``, batch-wide limits, and constraints as data (issue #97)."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest
from discopt.doe import (
    Limit,
    NotTogether,
    ResponseLimit,
    constraints_from_spec,
    constraints_to_spec,
    parse_constraint,
)
from discopt.doe.constraints import ResponsePredictor, compile_constraints
from scipy.stats import norm

BOX = {"A": (0.0, 10.0), "B": (0.0, 10.0)}

# -- the objects, as data and as text -----------------------------------------


def test_response_limit_checks_its_arguments():
    for bad in ({}, {"lower": 2, "upper": 1}, {"lower": 1, "upper": 1}):
        with pytest.raises(ValueError):
            ResponseLimit("y", **bad)
    for confidence in (0.2, 1.0, 95):
        with pytest.raises(ValueError, match="confidence"):
            ResponseLimit("y", lower=1, confidence=confidence)
    with pytest.raises(ValueError, match="over"):
        Limit("A", upper=1, over="week")


ALL = [
    Limit("3*A + 12*B", upper=50, name="cost"),
    Limit("3*(A + B)", 1, 400, over="batch"),
    Limit("A + B", 1, 1),
    ResponseLimit("viscosity", lower=200, confidence=0.95),
    ResponseLimit("viscosity", 1, 2, name="flow"),
    NotTogether("A", "B"),
    NotTogether("A", "B", "C", tol=0.1, name="safety"),
]


@pytest.mark.parametrize("c", ALL, ids=str)
def test_round_trip_as_data_and_as_text(c):
    assert constraints_from_spec(json.loads(json.dumps(constraints_to_spec(c)))) == [c]
    assert parse_constraint(str(c), responses=["viscosity"]) == c


@pytest.mark.parametrize(
    "text, expected",
    [
        ("50 >= 3*A", Limit("3*A", upper=50)),
        ("A/B > 1e-3", Limit("A/B", lower=1e-3)),
        ("5 >= A >= -1.5", Limit("A", -1.5, 5)),
        ("A + B == 1", Limit("A + B", 1, 1)),
        ("10 >= 3*(A + B)", Limit("3*(A + B)", upper=10)),
        ("A <= 4 (batch)", Limit("A", upper=4, over="batch")),
        ("y >= 2 (confidence 95%)", ResponseLimit("y", lower=2, confidence=0.95)),
        ("Not together A and B", NotTogether("A", "B")),
    ],
)
def test_text_forms(text, expected):
    assert parse_constraint(text) == expected


@pytest.mark.parametrize(
    "text",
    ["A", "A <= B", "1 <= A >= 2", "A <= ", "not together: A", "A <= 1 <= 2", "A <= 1 (tol 0.1)"],
)
def test_text_that_cannot_be_read_says_so(text):
    with pytest.raises(ValueError, match="cannot read the constraint"):
        parse_constraint(text)


def test_a_factor_is_not_mistaken_for_a_response():
    assert parse_constraint("A <= 1", responses=["A"], factors=["A"]) == Limit("A", upper=1)
    with pytest.raises(ValueError, match="needs a response"):
        parse_constraint("A <= 1 (confidence 0.9)", factors=["A"])


def test_spec_errors():
    for bad in ([{"kind": "x"}], [{"kind": "limit", "expr": "A"}], [{"kind": "limit"}], ["A"]):
        with pytest.raises(ValueError):
            constraints_from_spec(bad)
    assert constraints_from_spec(None) == [] == constraints_to_spec(None)


# -- compiled ------------------------------------------------------------------


def test_next_run_leaves_enough_for_the_others():
    rule = Limit("A + B", upper=12, over="batch")
    c = compile_constraints(rule, BOX, n_runs=3)
    assert list(c.mask([[4, 0], [4.1, 0]])) == [True, False]
    # 1 used, 11 left for two runs.
    then = c.next_run([{"A": 1, "B": 0}], 2)
    assert list(then.mask([[5.5, 0], [5.6, 0]])) == [True, False]
    assert c.batch_ok([{"A": 10, "B": 0}, {"A": 2, "B": 0}, {"A": 0, "B": 0}])
    assert not c.batch_ok([{"A": 10, "B": 0}, {"A": 2.1, "B": 0}, {"A": 0, "B": 0}])
    assert c.active({"A": 4, "B": 0}) == []
    assert "total 12" in c.batch_report([{"A": 10, "B": 0}, {"A": 2, "B": 0}])[0]


def test_batch_limit_too_small_for_the_batch_is_reported():
    box = {"A": (2.0, 10.0)}
    compile_constraints(Limit("A", upper=10, over="batch"), box, n_runs=5)
    with pytest.raises(ValueError, match=r"A <= 10 \(total over the batch\).*evenly"):
        compile_constraints(Limit("A", upper=10, over="batch"), box, n_runs=6)


def test_every_model_must_satisfy_a_response_limit():
    models = [
        lambda d, s: {"y": (d["A"], 0.0)},
        lambda d, s: {"y": (2 * d["A"], 0.0), "z": (0.0, 0.0)},
    ]
    p = ResponsePredictor(["y", "z"], lambda d, s: [m(d, s) for m in models])
    c = compile_constraints(ResponseLimit("y", 1, 8), BOX, predictor=p)
    assert list(c.mask([[0.9, 0], [1, 0], [4, 0], [4.1, 0]])) == [False, True, True, False]
    with pytest.raises(ValueError, match="unknown response 'w'"):
        compile_constraints(ResponseLimit("w", 1), BOX, predictor=p)
    with pytest.raises(ValueError, match="no model that predicts"):
        compile_constraints(ResponseLimit("y", 1), BOX)


# -- model-based designs ---------------------------------------------------------

estimate = pytest.importorskip("discopt.estimate")
pytest.importorskip("jax")

from discopt.doe import (  # noqa: E402
    batch_optimal_experiment,
    optimal_experiment,
    SymbolicModel,
)


def _model(expression, parameters, inputs, sigma=0.1):
    """An experiment whose one response is ``expression``."""
    import discopt.modeling as dm

    class Exp(estimate.Experiment):
        def create_model(self, **kwargs):
            m = dm.Model("m")
            ps = {p: m.continuous(p, lb=-100, ub=100) for p in parameters}
            ds = {d: m.continuous(d, lb=lo, ub=hi) for d, (lo, hi) in inputs.items()}
            y = eval(expression, {"exp": dm.exp}, {**ps, **ds})  # noqa: S307 - test text
            return estimate.ExperimentModel(m, ps, ds, {"y": y}, {"y": sigma})

    return Exp()


THETA = {"a": 1.0, "b": 2.0}
PRIOR = np.array([[40.0, 5.0], [5.0, 10.0]])


def _line():
    return _model("a + b*A", ("a", "b"), {"A": (0.0, 10.0)})


def test_response_limit_without_confidence_acts_on_the_prediction():
    res = optimal_experiment(
        _line(),
        THETA,
        {"A": (0.0, 10.0)},
        prior_fim=PRIOR,
        constraints=ResponseLimit("y", upper=9.0),
    )
    assert res.design["A"] == pytest.approx(4.0, abs=1e-4)  # 1 + 2*4 = 9
    assert res.active_constraints == ["y <= 9"]


def _largest_allowed(prior, z):
    A = np.linspace(0, 10, 200001)
    J = np.stack([np.ones_like(A), A])
    se = np.sqrt(np.einsum("ik,ij,jk->k", J, np.linalg.inv(prior), J))
    return A[1 + 2 * A + z * se <= 9.0].max()


@pytest.mark.parametrize("scale_parameters", [False, True])
def test_confidence_uses_the_parameter_uncertainty(scale_parameters):
    res = optimal_experiment(
        _line(),
        THETA,
        {"A": (0.0, 10.0)},
        prior_fim=PRIOR,
        scale_parameters=scale_parameters,
        constraints=ResponseLimit("y", upper=9.0, confidence=0.95),
    )
    assert res.design["A"] == pytest.approx(_largest_allowed(PRIOR, norm.ppf(0.95)), abs=1e-3)


def test_confidence_in_a_batch_uses_the_data_so_far_not_the_planned_runs():
    # The greedy strategy adds each planned run to the prior. That information
    # does not exist yet, so the second run gets no smaller margin.
    limit = ResponseLimit("y", upper=9.0, confidence=0.95)
    best = _largest_allowed(PRIOR, norm.ppf(0.95))
    for strategy in ("greedy", "joint", "penalized"):
        res = batch_optimal_experiment(
            _line(),
            THETA,
            {"A": (0.0, 10.0)},
            3,
            prior_fim=PRIOR,
            strategy=strategy,
            n_starts=6,
            constraints=limit,
        )
        assert max(d["A"] for d in res.designs) == pytest.approx(best, abs=1e-3), strategy


def test_confidence_needs_a_regular_prior():
    limit = ResponseLimit("y", upper=9.0, confidence=0.95)
    for prior, match in [(None, "pass prior_fim"), (np.diag([1.0, 0.0]), "singular")]:
        with pytest.raises(ValueError, match=match):
            optimal_experiment(
                _line(), THETA, {"A": (0.0, 10.0)}, prior_fim=prior, constraints=limit
            )


@pytest.mark.parametrize("strategy", ["greedy", "joint", "penalized"])
def test_batch_budget_against_brute_force(strategy):
    # Three runs of a straight line, at most 12 in total: the best split is
    # unequal (0, 2, 10), which an even share of 4 per run cannot reach.
    box = {"A": (0.0, 10.0)}
    rule = Limit("A", upper=12, over="batch", name="stock")
    res = batch_optimal_experiment(
        _line(), THETA, box, 3, strategy=strategy, n_starts=8, constraints=rule
    )
    total = sum(d["A"] for d in res.designs)
    assert total <= 12 * (1 + 2e-6)
    assert res.batch_constraints and "stock" in res.summary()
    grid = np.linspace(0, 10, 41)
    best = max(
        np.log(np.linalg.det(sum(np.outer((1, a), (1, a)) for a in run) / 0.01))
        for run in itertools.combinations_with_replacement(grid, 3)
        if sum(run) <= 12 and len(set(run)) > 1
    )
    if strategy == "penalized":  # one pass, no redistribution
        assert res.criterion_value < best + 1e-6
    else:
        assert res.criterion_value >= best - 1e-6


def test_batch_limit_with_either_or_and_lower_side():
    exp = _model("a*A + b*B", ("a", "b"), BOX)
    rules = [NotTogether("A", "B"), Limit("3*A + 12*B", 30, 60, over="batch")]
    for strategy in ("greedy", "joint", "penalized"):
        res = batch_optimal_experiment(
            exp, THETA, BOX, 3, strategy=strategy, n_starts=6, constraints=rules
        )
        assert all(d["A"] == 0 or d["B"] == 0 for d in res.designs)
        total = sum(3 * d["A"] + 12 * d["B"] for d in res.designs)
        assert 30 - 1e-3 <= total <= 60 + 1e-3


def test_single_run_takes_a_batch_limit_as_its_own():
    res = optimal_experiment(
        _line(),
        THETA,
        {"A": (0.0, 10.0)},
        prior_fim=PRIOR,
        constraints=Limit("A", upper=3, over="batch"),
    )
    assert res.design["A"] == pytest.approx(3.0, abs=1e-5)


@pytest.mark.parametrize("criterion", ["average_variance", "max_variance"])
def test_region_criteria_with_a_response_limit(criterion):
    res = batch_optimal_experiment(
        _line(),
        THETA,
        {"A": (0.0, 10.0)},
        2,
        criterion=criterion,
        n_starts=6,
        constraints=[ResponseLimit("y", upper=9.0), Limit("A", upper=6, over="batch")],
    )
    assert max(d["A"] for d in res.designs) <= 4 + 1e-4


def test_sequential_loop_predicts_at_each_new_estimate():
    from discopt.doe import sequential_doe

    model = SymbolicModel("a + b*A", ("a", "b"), ("A",), measurement_error=0.1)
    seen = []

    def run(design):
        seen.append(design["A"])
        return {"y": 1.0 + 2.0 * design["A"]}

    rows = [{"A": a, "y": 1.0 + 2.0 * a} for a in (0.0, 1.0, 2.0)]
    sequential_doe(
        model,
        None,
        {"a": 3.0, "b": 1.0},
        {"A": (0.0, 10.0)},
        initial_runs=rows,
        n_rounds=2,
        run_experiment=run,
        constraints=[ResponseLimit("y", upper=9.0, confidence=0.99)],
    )
    # Near the true limit of 4, inside it, and closer once more is known.
    assert 3.0 < seen[0] < seen[1] < 4.0


def test_a_batch_under_rules_is_checked_for_integration_error():
    import warnings

    from discopt.doe import HardToChange, batch_optimal_experiment
    from discopt.doe.dynamic import ode_experiment

    e = ode_experiment(
        lambda t, x, p, u: {"A": -p["k"] * u["T"] * x["A"]},
        states={"A": 2.0},
        parameters={"k": 0.5},
        measured=["A"],
        sample_times=[2.0],
        design_inputs={"T": (0.1, 150.0)},
        measurement_error=0.01,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        batch_optimal_experiment(
            e, {"k": 0.5}, {"T": (0.1, 150.0)}, 2, constraints=HardToChange("T", setups=1)
        )
    # Once, for the batch returned, not for the starts tried on the way.
    assert [("unreliable" in str(x.message)) for x in w if "n_steps" in str(x.message)] == [True]
