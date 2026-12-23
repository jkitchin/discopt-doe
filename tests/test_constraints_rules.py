"""Absent-or-in-range, counts, if-then and campaign budgets (issue #98)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from discopt.doe import (
    AbsentOr,
    IfThen,
    Limit,
    NotTogether,
    PresentCount,
    after_runs,
    parse_constraint,
)
from discopt.doe.constraints import (
    MAX_SEARCHED,
    compile_constraints,
    constraints_from_spec,
    constraints_to_spec,
)
from discopt.doe.linear_design import linear_batch_design

EIGHT = list("ABCDEFGH")
BOX8 = {n: (0.0, 20.0) for n in EIGHT}
BOX = {"T": (20.0, 120.0), "p": (1.0, 5.0)}


def _ok(rules, box, X):
    return compile_constraints(rules, box).mask(np.atleast_2d(np.asarray(X, dtype=float)))


def test_absent_or_in_range():
    rule = AbsentOr("A", 5, 20)
    assert list(_ok(rule, {"A": (0, 20)}, [[0], [1], [4.9], [5], [20]])) == [1, 0, 0, 1, 1]
    # With a tolerance a trace still counts as absent.
    loose = AbsentOr("A", 5, tol=0.1)
    assert list(_ok(loose, {"A": (0, 20)}, [[0.1], [0.2], [5]])) == [True, False, True]
    c = compile_constraints(rule, {"A": (0, 20)})
    assert sorted(b["A"] for b in c.branches) == [(0.0, 0.0), (5.0, 20.0)]
    # A box that starts above zero contradicts the rule, which is worth saying.
    with pytest.raises(ValueError, match="can never be absent"):
        compile_constraints(rule, {"A": (6, 20)})


@pytest.mark.parametrize(
    "kwargs, allowed",
    [
        ({"at_most": 2}, {0, 1, 2}),
        ({"exactly": 2}, {2}),
        ({"at_least": 3}, {3, 4}),
        ({"at_least": 1, "at_most": 3}, {1, 2, 3}),
    ],
)
def test_counts_agree_with_counting(kwargs, allowed):
    names = EIGHT[:4]
    rule = PresentCount(*names, present_from=1.0, **kwargs)
    c = compile_constraints(rule, {n: BOX8[n] for n in names})
    X = np.array(list(itertools.product([0.0, 1.0, 20.0], repeat=4)))
    np.testing.assert_array_equal(c.mask(X), [int((x > 0).sum()) in allowed for x in X])
    rng = np.random.default_rng(3)
    drawn = c.sample(200, lambda b, n: rng.uniform(b[:, 0], b[:, 1], (n, len(b))))
    assert len(drawn) >= 200 and c.mask(drawn).all()


def test_present_needs_a_threshold_when_the_rule_requires_it():
    box = {n: (0.0, 1.0) for n in "AB"}
    with pytest.raises(ValueError, match="present_from"):
        compile_constraints(PresentCount("A", "B", exactly=1), box)
    # AbsentOr says how much counts, so no second threshold is needed; B cannot be absent.
    rules = [PresentCount("A", "B", exactly=1), AbsentOr("A", 0.2)]
    c = compile_constraints(rules, {"A": (0.0, 1.0), "B": (0.3, 1.0)})
    assert c.branches == [{"A": (0.0, 0.0), "B": (0.3, 1.0)}]


def test_if_then_on_factors_and_on_expressions():
    both = IfThen("A present", "B present", present_from=0.5)
    X = [[0, 0], [0, 1], [1, 1], [1, 0], [1, 0.4]]
    assert list(_ok(both, {"A": (0, 1), "B": (0, 1)}, X)) == [1, 1, 1, 0, 0]
    hot = IfThen("T > 80", "p >= 2")
    assert list(_ok(hot, BOX, [[60, 1], [80, 1], [90, 1], [90, 2], [120, 5]])) == [1, 1, 0, 1, 1]


def test_wrong_rules_are_refused():
    for bad in (
        lambda: AbsentOr("A", 20, 5),
        lambda: PresentCount("A", "B"),
        lambda: PresentCount("A", "B", at_most=3, exactly=1),
        lambda: PresentCount("A", "B", at_least=3),
        lambda: Limit("A", lower=1, over="campaign"),
    ):
        with pytest.raises(ValueError):
            bad()


@pytest.mark.parametrize(
    "text",
    [
        "A absent or 5 <= A <= 20",
        "at most 3 of: A, B, C, D",
        "exactly 2 of: A, B, C (present: from 1)",
        "if A present then B present (present: from 1)",
        "if T > 80 then p >= 2",
        "3*A + B <= 100 (campaign)",
    ],
)
def test_text_and_stored_form_round_trip(text):
    names = [*EIGHT, "T", "p"]
    rule = parse_constraint(text, ["y"], names)
    assert parse_constraint(str(rule), ["y"], names) == rule
    assert constraints_from_spec(constraints_to_spec([rule])) == [rule]


def test_a_combination_that_cannot_hold_names_the_rules():
    with pytest.raises(ValueError, match="exactly 2 of: A, B .*not together: A, B"):
        compile_constraints(
            [PresentCount("A", "B", at_least=2, present_from=1), NotTogether("A", "B")],
            {"A": (0, 5), "B": (0, 5)},
        )


def _linear(n, rules, names, box, **kw):
    r = linear_batch_design(
        "linear",
        n,
        parameter_names=["b0", *(f"b_{x}" for x in names)],
        input_names=names,
        design_bounds=box,
        n_starts=4,
        constraints=rules,
        **kw,
    )
    X = np.array([[d[x] for x in names] for d in r.designs])
    assert compile_constraints(rules, box, n_runs=n).per_run().mask(X).all()
    return X


def test_many_combinations_are_searched_from_a_good_start():
    """At most 3 of 8 additives: 56 combinations, too many to search each of them."""
    rules = [PresentCount(*EIGHT, at_most=3)]
    assert len(compile_constraints(rules, BOX8).branches) == 56 > MAX_SEARCHED
    X = _linear(12, rules, EIGHT, BOX8)
    assert np.all((X > 0).sum(axis=1) <= 3)

    # Reference: row exchange over every full-strength recipe of up to 3 additives.
    subsets = [s for k in range(4) for s in itertools.combinations(range(8), k)]
    pool = np.array([[1.0, *(20.0 * (i in s) for i in range(8))] for s in subsets])

    def score(F):
        return np.linalg.slogdet(F.T @ F + 1e-9 * np.eye(9))[1]

    rng, best = np.random.default_rng(0), -np.inf
    for _ in range(4):
        pick = list(rng.integers(0, len(pool), 12))
        before = -np.inf
        while score(pool[pick]) > before + 1e-9:
            before = score(pool[pick])
            for i in range(12):
                others = [*pick[:i], *pick[i + 1 :]]
                pick[i] = max(range(len(pool)), key=lambda j: score(pool[[*others, j]]))
        best = max(best, score(pool[pick]))
    # Within 5 % in D-efficiency (9 parameters).
    assert score(np.column_stack([np.ones(12), X])) >= best + 9 * np.log(0.95)


def test_absent_or_in_range_in_a_linear_design():
    names, box = ["A", "B"], {"A": (0.0, 20.0), "B": (0.0, 20.0)}
    # Within the limit a full-strength run has room for "a little" of the other; the rule forbids it.
    rules = [AbsentOr("A", 5), AbsentOr("B", 5), Limit("A + B", upper=22)]
    X = _linear(4, rules, names, box)
    assert not np.any((X > 0) & (X < 5 - 1e-6))


def test_a_campaign_limit_counts_earlier_runs():
    budget = Limit("3*A + B", upper=100, over="campaign")
    left = after_runs([budget, NotTogether("A", "B")], [{"A": 10.0, "B": 0.0}, {"A": 0, "B": 30.0}])
    assert left[0].upper == pytest.approx(40) and left[0].over == "batch"
    assert left[1] == NotTogether("A", "B")
    assert after_runs(left, [{"A": 10.0, "B": 0.0}]) == left  # not taken off twice
    X = _linear(4, left, ["A", "B"], {"A": (0.0, 20.0), "B": (0.0, 20.0)})
    assert (3 * X[:, 0] + X[:, 1]).sum() <= 40 + 1e-3
    with pytest.raises(ValueError, match="no value"):
        after_runs(budget, [{"A": None, "B": 1.0}])
    with pytest.raises(ValueError):  # overspent
        compile_constraints(after_runs(budget, [{"A": 40.0, "B": 0.0}]), BOX8, n_runs=2)


# -- the nonlinear searches ---------------------------------------------------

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

THETA = {"v": 2.0, "k": 1.5, "b": 1.0}
AB = {"A": (0.0, 10.0), "B": (0.0, 10.0)}
RULES = [
    AbsentOr("A", 2, 8),
    IfThen("A present", "B present", present_from=1),
    IfThen("B > 6", "A <= 3"),
    PresentCount("A", "B", at_least=1, present_from=1),
]


def _experiment(source="v*A/(k + A) + b*B", names=("v", "k", "b")):
    model = SymbolicModel(
        source=source, parameter_names=names, input_names=("A", "B"), measurement_error=0.1
    )
    return symbolic_experiment(model)


def _allowed(designs, rules=RULES, box=AB):
    X = np.array([[d[n] for n in box] for d in designs])
    assert compile_constraints(rules, box).mask(X).all(), designs
    return X


def _log_det(X):
    A, B = X[:, 0], X[:, 1]
    J = np.column_stack([A / (1.5 + A), -2 * A / (1.5 + A) ** 2, B]) / 0.1
    return np.linalg.slogdet(J.T @ J + 1e-9 * np.eye(3))[1]


def _best_of_grid():
    """The best 3 runs by exchange over a grid of allowed runs."""
    grid = np.linspace(0, 10, 41)
    pool = np.array([(a, b) for a in grid for b in grid])
    pool = pool[compile_constraints(RULES, AB).mask(pool)]
    rng, best = np.random.default_rng(0), -np.inf
    for _ in range(4):
        X, before = pool[rng.integers(0, len(pool), 3)], -np.inf
        while _log_det(X) > before + 1e-9:
            before = _log_det(X)
            for i in range(3):
                rest = np.delete(X, i, 0)
                scores = [_log_det(np.vstack([rest, p])) for p in pool]
                X = np.vstack([rest, pool[int(np.argmax(scores))]])
        best = max(best, _log_det(X))
    return best


@pytest.mark.parametrize("strategy", ["greedy", "joint", "penalized"])
def test_model_based_batches(strategy):
    r = batch_optimal_experiment(
        _experiment(), THETA, AB, 3, strategy=strategy, n_starts=4, seed=1, constraints=RULES
    )
    X = _allowed(r.designs)
    if strategy == "joint":
        assert _log_det(X) >= _best_of_grid() - 0.05


def test_single_robust_and_certified_designs():
    one = optimal_experiment(
        _experiment(), THETA, AB, prior_fim=np.eye(3), n_starts=4, seed=1, constraints=RULES
    )
    _allowed([one.design])
    robust = robust_optimal_experiment(
        _experiment(),
        [THETA, {"v": 2.0, "k": 3.0, "b": 1.0}],
        AB,
        n_experiments=3,
        n_starts=2,
        seed=1,
        constraints=RULES,
    )
    _allowed(robust.designs)
    batch = batch_optimal_experiment(
        _experiment(), THETA, AB, 3, strategy="joint", n_starts=4, seed=1, constraints=RULES
    )
    target = Target.parameters(["v", "b"])
    cert = certify_design(
        _experiment(), THETA, batch.designs, target, design_bounds=AB, constraints=RULES
    )
    assert 0.3 < cert.efficiency_lower_bound <= 1 + 1e-6


def test_discrimination_keeps_the_rules():
    models = {
        "line": _experiment("p*A + q*B", ("p", "q")),
        "hill": _experiment("p*A/(3 + A) + q*B", ("p", "q")),
    }
    theta = {"line": {"p": 0.2, "q": 1.0}, "hill": {"p": 2.0, "q": 1.0}}
    r = discriminate_design(
        models,
        theta,
        AB,
        prior_fims={m: np.eye(2) for m in models},
        n_starts=4,
        seed=1,
        constraints=RULES,
    )
    _allowed([r.design])
