"""Stepped and listed values in the design searches (issue #99)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from discopt.doe import AbsentOr, Limit, NotTogether, Steps, parse_constraint
from discopt.doe.constraints import (
    compile_constraints,
    constraints_from_spec,
    constraints_to_spec,
)
from discopt.doe.linear_design import linear_batch_design, linear_optimal_design

BOX = {"T": (22.0, 93.0), "n": (0.0, 6.0)}
LINEAR = dict(parameter_names=["b0", "b1", "b2"], input_names=["T", "n"], design_bounds=BOX)


def _on(value, values):
    return np.min(np.abs(np.asarray(values, dtype=float) - value)) < 1e-9


# ── the rule itself ──────────────────────────────────────────────


def test_which_values_are_allowed():
    assert list(Steps("T", 5).within(22, 41)) == [25, 30, 35, 40]
    assert list(Steps("T", 5, start=22).within(22, 41)) == [22, 27, 32, 37]
    assert list(Steps("V", values=[20, 2, 5]).within(0, 10)) == [2, 5]
    assert list(Steps("x", 0.1).within(0, 0.35)) == [0, 0.1, 0.2, 0.3]
    c = compile_constraints(Steps("T", 5), BOX)
    np.testing.assert_array_equal(c.mask(np.array([[25, 1], [26, 1], [90, 0.3]])), [1, 0, 1])
    # The box is narrowed to the values inside it.
    assert c.branches[0]["T"] == (25.0, 90.0)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Steps("T"),
        lambda: Steps("T", 0),
        lambda: Steps("T", 5, values=[1, 2]),
        lambda: Steps("T", values=[]),
        lambda: Steps("T", float("nan")),
    ],
)
def test_wrong_steps_are_refused(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize(
    "text, rule",
    [
        ("T in steps of 5", Steps("T", 5)),
        ("T in steps of 5 from 22", Steps("T", 5, start=22)),
        ("n whole number", Steps("n", 1)),
        ("n one of: 2, 5, 20", Steps("n", values=[2, 5, 20])),
        ("n in {1, 2, 5}", Steps("n", values=[1, 2, 5])),
    ],
)
def test_text_and_stored_form_round_trip(text, rule):
    read = parse_constraint(text, ["y"], ["T", "n"])
    assert read == rule
    assert parse_constraint(str(rule), ["y"], ["T", "n"]) == rule
    assert constraints_from_spec(constraints_to_spec([rule])) == [rule]


def test_no_allowed_setting_is_an_error_that_says_so():
    with pytest.raises(ValueError, match="T"):
        compile_constraints(Steps("T", 100, start=5), BOX)
    # Between the steps there are runs that satisfy the limit; at them there are none.
    rules = [Steps("T", 10), Limit("T", lower=41, upper=49)]
    with pytest.raises(ValueError, match="allowed values"):
        compile_constraints(rules, BOX)


def test_two_lists_on_one_factor_leave_what_both_allow():
    c = compile_constraints([Steps("T", 10), Steps("T", 15)], BOX)
    X = c.sample(50, lambda b, n: np.random.default_rng(0).uniform(b[:, 0], b[:, 1], (n, len(b))))
    assert set(X[:, 0]) <= {30.0, 60.0, 90.0}


def test_absent_stays_possible_when_the_list_has_no_zero():
    rules = [AbsentOr("n", 2, 6), Steps("n", values=[2.5, 5])]
    c = compile_constraints(rules, BOX)
    X = np.array([[30, 0], [30, 2.5], [30, 5], [30, 3]])
    np.testing.assert_array_equal(c.mask(X), [1, 1, 1, 0])


# ── linear designs against every possible design ─────────────────


def _best(f, runs, k, prior=0.0):
    """The best D-value of ``k`` of ``runs`` by trying them all."""
    F = np.array([f(x) for x in runs])
    best = -np.inf
    for which in itertools.combinations_with_replacement(range(len(runs)), k):
        M = F[list(which)].T @ F[list(which)] + prior
        sign, value = np.linalg.slogdet(M)
        if sign > 0:
            best = max(best, value)
    return best


def test_linear_batch_matches_trying_every_design():
    box = {"T": (0.0, 10.0), "n": (0.0, 4.0)}
    rules = [Steps("T", 2.5), Steps("n", 1), Limit("T + 3*n", upper=14)]
    r = linear_batch_design(
        "linear", 4, parameter_names=["b0", "b1", "b2"], input_names=["T", "n"],
        design_bounds=box, constraints=rules, n_starts=6, seed=0,
    )  # fmt: skip
    runs = [(t, n) for t in np.arange(0, 11, 2.5) for n in range(5) if t + 3 * n <= 14]
    got = np.array([[1, d["T"], d["n"]] for d in r.designs])
    assert all(_on(d["T"], np.arange(0, 11, 2.5)) and _on(d["n"], range(5)) for d in r.designs)
    assert (got[:, 1] + 3 * got[:, 2] <= 14 + 1e-6).all()
    best = _best(lambda x: [1, *x], runs, 4)
    assert np.linalg.slogdet(got.T @ got)[1] >= best - 1e-6
    assert len(r.active_constraints) == 4


def test_one_run_at_a_time():
    r = linear_optimal_design(
        "linear", prior_fim=np.diag([1.0, 1e-4, 1e-2]), constraints=[Steps("T", 5)], **LINEAR
    )
    assert _on(r.design["T"], np.arange(25, 91, 5))


def test_a_step_keeps_the_batch_limit():
    rules = [Steps("n", 1), Steps("T", 10), Limit("n", upper=8, over="batch")]
    r = linear_batch_design("linear", 5, constraints=rules, n_starts=4, seed=1, **LINEAR)
    n = [d["n"] for d in r.designs]
    assert all(_on(v, range(7)) for v in n) and sum(n) <= 8


def test_too_small_a_batch_limit_is_an_error():
    rules = [Steps("n", values=[2, 4]), Limit("n", upper=5, over="batch")]
    with pytest.raises(ValueError):
        linear_batch_design("linear", 5, constraints=rules, n_starts=2, seed=1, **LINEAR)


def test_steps_with_a_mixture_and_a_combination_rule():
    names = ["A", "B", "C"]
    rules = [
        Limit("A + B + C", lower=1, upper=1),
        Steps("A", 0.05),
        Steps("B", 0.1),
        NotTogether("A", "B"),
        Limit("A - 2*C", upper=0),
    ]
    r = linear_batch_design(
        "linear", 4, parameter_names=["b0", "b1", "b2", "b3"], input_names=names,
        design_bounds={n: (0.0, 1.0) for n in names}, constraints=rules,
        n_starts=4, seed=0, prior_fim=np.eye(4) * 1e-3,
    )  # fmt: skip
    for d in r.designs:
        assert sum(d.values()) == pytest.approx(1, abs=1e-6)
        assert _on(d["A"], np.arange(21) * 0.05) and _on(d["B"], np.arange(11) * 0.1)
        assert min(d["A"], d["B"]) == 0


def test_a_continuous_factor_is_adjusted_to_the_step():
    # T = 41.3 would be best: with T held at a step the other factor takes up the slack.
    rules = [Steps("T", 10), Limit("T + 10*n", upper=93)]
    r = linear_batch_design("linear", 3, constraints=rules, n_starts=4, seed=0, **LINEAR)
    runs = [(t, n) for t in range(30, 91, 10) for n in np.linspace(0, min(6, 9.3 - t / 10), 9)]
    got = np.array([[1, d["T"], d["n"]] for d in r.designs])
    assert all(_on(t, np.arange(30, 91, 10)) for t in got[:, 1])
    best = _best(lambda x: [1, *x], runs, 3)
    assert np.linalg.slogdet(got.T @ got)[1] >= best - 1e-4


# ── model-based searches ─────────────────────────────────────────

pytest.importorskip("discopt.estimate")

from discopt.doe import (  # noqa: E402
    SymbolicModel,
    Target,
    batch_optimal_experiment,
    certify_design,
    discriminate_design,
    optimal_experiment,
    robust_optimal_experiment,
    symbolic_experiment,
)

from discopt.doe.certificate import default_candidates  # noqa: E402

THETA = {"v": 2.0, "k": 1.5, "b": 1.0}
AB = {"A": (0.0, 10.0), "B": (0.0, 10.0)}
LISTED = [0.5, 1, 3, 9]
RULES = [Steps("A", values=LISTED), Steps("B", 2.5), Limit("A + B", upper=12)]


def _experiment(source="v*A/(k + A) + b*B", names=("v", "k", "b")):
    return symbolic_experiment(
        SymbolicModel(
            source=source, parameter_names=names, input_names=("A", "B"), measurement_error=0.1
        )
    )


def _allowed(designs):
    for d in designs:
        assert _on(d["A"], LISTED) and _on(d["B"], np.arange(5) * 2.5), d
        assert d["A"] + d["B"] <= 12 + 1e-6


def _row(x, k=1.5):
    a, b = x
    return np.array([a / (k + a), -2 * a / (k + a) ** 2, b]) / 0.1


RUNS = [(a, b) for a in LISTED for b in np.arange(5) * 2.5 if a + b <= 12]


@pytest.mark.parametrize("strategy", ["greedy", "joint", "penalized"])
def test_batches(strategy):
    more = {"min_distance": 0.2} if strategy == "penalized" else {}
    r = batch_optimal_experiment(
        _experiment(), THETA, AB, 3, strategy=strategy, n_starts=4, seed=1,
        constraints=RULES, **more,
    )  # fmt: skip
    _allowed(r.designs)
    J = np.array([_row((d["A"], d["B"])) for d in r.designs])
    value = np.linalg.slogdet(J.T @ J)[1]
    assert r.criterion_value == pytest.approx(value, rel=1e-4)
    np.testing.assert_allclose(r.joint_fim, J.T @ J, rtol=1e-4, atol=1e-6)
    if strategy == "penalized":
        X = np.array([[d["A"], d["B"]] for d in r.designs]) / 10
        gaps = [np.linalg.norm(a - b) for a, b in itertools.combinations(X, 2)]
        assert min(gaps) >= 0.2 - 1e-6
    else:
        assert value >= _best(_row, RUNS, 3) - (1e-6 if strategy == "joint" else 0.3)


def test_single_run():
    r = optimal_experiment(
        _experiment(), THETA, AB, prior_fim=np.eye(3), n_starts=4, seed=1, constraints=RULES
    )
    _allowed([r.design])
    best = max(np.linalg.slogdet(np.eye(3) + np.outer(_row(x), _row(x)))[1] for x in RUNS)
    assert r.criterion_value == pytest.approx(best, rel=1e-6)


@pytest.mark.parametrize("robust", ["expected", "maximin"])
def test_robust(robust):
    samples = [THETA, {"v": 2.0, "k": 4.0, "b": 1.0}]
    r = robust_optimal_experiment(
        _experiment(), samples, AB, robust=robust, n_experiments=3, n_starts=2, seed=1,
        constraints=RULES,
    )  # fmt: skip
    _allowed(r.designs)


def test_certificate_only_considers_allowed_runs():
    batch = batch_optimal_experiment(
        _experiment(), THETA, AB, 3, strategy="joint", n_starts=4, seed=1, constraints=RULES
    )
    target = Target.parameters(["v", "k", "b"])
    cert = certify_design(
        _experiment(), THETA, batch.designs, target, design_bounds=AB, constraints=RULES
    )
    assert 0.5 < cert.efficiency_lower_bound <= 1 + 1e-6
    _allowed(default_candidates(AB, constraints=RULES))


def test_discrimination():
    models = {
        "line": _experiment("p*A + q*B", ("p", "q")),
        "hill": _experiment("p*A/(3 + A) + q*B", ("p", "q")),
    }
    theta = {"line": {"p": 0.2, "q": 1.0}, "hill": {"p": 2.0, "q": 1.0}}
    r = discriminate_design(
        models, theta, AB, prior_fims={m: np.eye(2) for m in models}, n_starts=4, seed=1,
        constraints=RULES,
    )  # fmt: skip
    _allowed([r.design])


# ── workbook ─────────────────────────────────────────────────────


@pytest.mark.parametrize("command", ["extend", "optimize"])
def test_the_workbook_keeps_the_steps(tmp_path, command):
    from discopt.doe.cli import (
        ExtendParams,
        NewParams,
        OptimizeParams,
        do_extend,
        do_new,
        do_optimize,
    )
    from discopt.doe.workbook import Workbook

    path = tmp_path / "s.xlsx"
    do_new(
        NewParams(
            output=path, n=5, inputs=[("A", 0.0, 10.0), ("B", 0.0, 10.0)], response_name="y",
            criterion="determinant", seed=0, n_starts=4, measurement_error=0.1,
            template="linear" if command == "extend" else "optimize",
            constraints=["A one of: 0.5, 1, 3, 9", "B in steps of 2.5", "A + B <= 12"],
        )
    )  # fmt: skip
    wb = Workbook.open(path)
    rng = np.random.default_rng(0)
    wb.record_responses(
        {int(r["run_id"]): r["A"] + 2 * r["B"] + rng.normal(0, 0.1) for r in wb.pending_runs()}
    )
    wb.save()
    if command == "extend":
        do_extend(ExtendParams(workbook=path, n=2, n_starts=4))
    else:
        pytest.importorskip("sklearn")
        do_optimize(OptimizeParams(workbook=path, batch_size=2))
    runs = Workbook.open(path).all_runs()
    assert len(runs) == 7
    _allowed(runs)
