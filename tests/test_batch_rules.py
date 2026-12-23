"""Rules on the runs together: the rules, their text, and the search under them."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest
from discopt.doe.batch_rules import (
    CleanAfter,
    DistinctRecipes,
    HardToChange,
    MaxChange,
    MinDistance,
    Required,
)
from discopt.doe.constraints import (
    Limit,
    NotTogether,
    Steps,
    compile_constraints,
    constraints_from_spec,
    constraints_to_spec,
    parse_constraint,
    rename_in_spec,
)
from discopt.doe.linear_design import (
    basis_parameter_names,
    evaluate_criterion,
    linear_batch_design,
    linear_optimal_design,
)
from discopt.doe.setups import grouped_information

UNIT = {"A": (-1.0, 1.0), "B": (-1.0, 1.0)}


def _design(n, constraints, *, bounds=None, template="quadratic", **kwargs):
    bounds = bounds or UNIT
    names = list(bounds)
    kwargs.setdefault("n_starts", 4)
    return linear_batch_design(
        "response-surface-2d" if template == "quadratic" else template,
        n,
        parameter_names=basis_parameter_names(template, len(names)),
        input_names=names,
        design_bounds=bounds,
        constraints=constraints,
        **kwargs,
    )


def _matrix(result):
    return np.array([list(d.values()) for d in result.designs])


# -- the rules as data --------------------------------------------------------------

RULES = [
    HardToChange("T", setups=3),
    HardToChange("T", "P", runs_per_setup=4, variance_ratio=2.5, name="furnace"),
    HardToChange("T", setups=3, runs_per_setup=4, variance_ratio=0.0),
    DistinctRecipes(at_most=4),
    DistinctRecipes(replicates=2, name="error"),
    MaxChange("T", 12.5),
    CleanAfter("dye", at_most=1),
    CleanAfter("dye", "oil", at_most=2, tol=0.01, name="wash"),
    MinDistance(0.1),
    Required({"T": 300, "P": -1.5}, times=2),
    Required({"T": 300, "P": 1}, name="control"),
]


@pytest.mark.parametrize("rule", RULES, ids=str)
def test_a_rule_survives_text_and_storage(rule):
    assert parse_constraint(str(rule)) == rule
    stored = json.loads(json.dumps(constraints_to_spec([rule])))
    assert constraints_from_spec(stored) == [rule]


@pytest.mark.parametrize(
    "text, rule",
    [
        ("T is hard to change: 3 setups", HardToChange("T", setups=3)),
        ("T hard to change, at most 3 setups", HardToChange("T", setups=3)),
        (
            "T, P are hard to change: 4 runs per setup and variance ratio 2",
            HardToChange("T", "P", runs_per_setup=4, variance_ratio=2),
        ),
        ("at most 4 different recipes", DistinctRecipes(at_most=4)),
        ("at least 1 replicate", DistinctRecipes(replicates=1)),
        ("T changes at most 10", MaxChange("T", 10)),
        ("clean after dye at most once", CleanAfter("dye", at_most=1)),
        ("runs at least .2 apart", MinDistance(0.2)),
        ("include T=300, P=1", Required({"T": 300, "P": 1})),
        ("control: include 2 at T=300 and P=1", Required({"T": 300, "P": 1}, 2, "control")),
    ],
)
def test_other_ways_to_write_a_rule(text, rule):
    assert parse_constraint(text) == rule


@pytest.mark.parametrize("text", ["T hard to change: 3 ovens", "include 2 at T=hot"])
def test_a_rule_that_cannot_be_read_says_how_to_write_it(text):
    with pytest.raises(ValueError, match="write '"):
        parse_constraint(text)


def test_renamed_factors_are_renamed_in_the_rules():
    spec = constraints_to_spec([HardToChange("T", setups=2), Required({"T": 1.0, "P": 2.0})])
    hard, required = constraints_from_spec(rename_in_spec(spec, {"T": "temp"}))
    assert hard.factors == ("temp",)
    assert dict(required.settings) == {"temp": 1.0, "P": 2.0}


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda: HardToChange("T"), "needs setups"),
        (lambda: HardToChange(setups=2), "one or more different factors"),
        (lambda: HardToChange("T", setups=2.5), "whole number"),
        (lambda: HardToChange("T", setups=2, variance_ratio=-1), "variance ratio"),
        (lambda: DistinctRecipes(), "at_most or replicates"),
        (lambda: DistinctRecipes(at_most=2, replicates=2), "at_most or replicates"),
        (lambda: MaxChange("T", 0), "above 0"),
        (lambda: MinDistance(0), "above 0"),
        (lambda: Required({}), "finite value"),
    ],
)
def test_wrong_arguments_are_refused(make, message):
    with pytest.raises(ValueError, match=message):
        make()


@pytest.mark.parametrize(
    "rules, message",
    [
        ([HardToChange("C", setups=2)], "unknown factor"),
        ([HardToChange("A", setups=2, runs_per_setup=2)], "room for 4 runs, not 6"),
        ([HardToChange("A", setups=2), HardToChange("B", setups=2)], "only one HardToChange"),
        ([Required({"A": 1})], r"give a value for \['B'\]"),
        ([Required({"A": 1, "B": 3})], "outside its bounds"),
        ([Required({"A": 1, "B": 1}, times=7)], "take 7 runs, and the batch has 6"),
        ([DistinctRecipes(replicates=6)], "needs more than 6 runs"),
    ],
)
def test_rules_that_do_not_fit_the_problem_are_refused(rules, message):
    with pytest.raises(ValueError, match=message):
        _design(6, rules)


def test_a_search_for_single_runs_refuses_the_rules():
    names = basis_parameter_names("linear", 2)
    with pytest.raises(ValueError, match="one at a time.*linear_batch_design"):
        linear_optimal_design(
            "linear",
            parameter_names=names,
            input_names=["A", "B"],
            design_bounds=UNIT,
            constraints=[HardToChange("A", setups=2)],
            prior_fim=np.eye(3),
        )
    allowed = compile_constraints([MinDistance(0.1)], UNIT, n_runs=2, batch_rules=True)
    with pytest.raises(ValueError, match="one at a time"):
        compile_constraints(allowed, UNIT)
    assert compile_constraints(allowed, UNIT, batch_rules=True) is allowed


# -- each rule is kept, and the design is good ----------------------------------------


def _basis(X):
    a, b = X.T
    return np.column_stack([np.ones(len(X)), a, b, a * b])


def _log_det(M):
    sign, value = np.linalg.slogdet(M)
    return value if sign > 0 else -np.inf


LEVELS = [-1.0, 0.0, 1.0]
GRID = [Steps("A", values=LEVELS), Steps("B", values=LEVELS)]


@pytest.mark.parametrize("ratio", [0.0, 1.0, 10.0])
def test_hard_to_change_design_is_the_best_of_all(ratio):
    """Against every way to put 6 runs in 3 setups on a 3 x 3 grid."""
    hard = HardToChange("A", setups=3, runs_per_setup=2, variance_ratio=ratio)
    names = ["b0", "b1", "b2", "b12"]
    from discopt.doe.linear_design import batch_design_from_basis

    r = batch_design_from_basis(
        lambda x: np.array([1.0, x[0], x[1], x[0] * x[1]]),
        6,
        parameter_names=names,
        input_names=["A", "B"],
        design_bounds=UNIT,
        constraints=[hard, *GRID],
        n_starts=4,
    )
    setups = [
        (a, b, c) for a in LEVELS for b, c in itertools.combinations_with_replacement(LEVELS, 2)
    ]
    best = -np.inf
    for three in itertools.combinations_with_replacement(setups, 3):
        X = np.array([row for a, b, c in three for row in ((a, b), (a, c))])
        best = max(best, _log_det(grouped_information(_basis(X), [0, 0, 1, 1, 2, 2], ratio)))
    assert r.criterion_value == pytest.approx(best, abs=1e-6)
    found = _log_det(grouped_information(_basis(_matrix(r)), r.setups, ratio))
    assert found == pytest.approx(r.criterion_value, abs=1e-6)


@pytest.mark.parametrize(
    "rule, ok",
    [
        (DistinctRecipes(at_most=4), lambda X: len(np.unique(X, axis=0)) <= 4),
        (DistinctRecipes(replicates=1), lambda X: len(np.unique(X, axis=0)) <= 4),
        (MinDistance(0.5), lambda X: min(map(_apart, itertools.combinations(X, 2))) >= 0.5),
        (Required({"A": 0, "B": 0}, 2), lambda X: np.sum(np.all(X == 0, axis=1)) >= 2),
    ],
    ids=str,
)
def test_batch_rules_give_the_best_of_all(rule, ok):
    """Against every multiset of 5 runs on a 3 x 3 grid."""
    from discopt.doe.linear_design import batch_design_from_basis

    r = batch_design_from_basis(
        lambda x: np.array([1.0, x[0], x[1], x[0] * x[1]]),
        5,
        parameter_names=["b0", "b1", "b2", "b12"],
        input_names=["A", "B"],
        design_bounds=UNIT,
        constraints=[rule, *GRID],
        n_starts=4,
    )
    points = [np.array(p) for p in itertools.product(LEVELS, LEVELS)]
    best = -np.inf
    for five in itertools.combinations_with_replacement(points, 5):
        X = np.array(five)
        if ok(X):
            best = max(best, _log_det(_basis(X).T @ _basis(X)))
    assert ok(_matrix(r))
    assert np.isfinite(r.criterion_value) == np.isfinite(best)
    if np.isfinite(best):
        assert r.criterion_value == pytest.approx(best, abs=1e-6)


def _apart(pair):
    return np.linalg.norm((pair[0] - pair[1]) / 2.0)


def test_setups_share_one_setting_and_the_result_says_so():
    r = _design(12, [HardToChange("A", setups=3, runs_per_setup=5)])
    X, setups = _matrix(r), np.array(r.setups)
    assert set(setups) == {1, 2, 3} and np.bincount(setups).max() <= 5
    assert np.all(np.diff(setups) >= 0)  # each setup in one piece
    assert all(len(set(X[setups == g, 0])) == 1 for g in (1, 2, 3))
    text = " ".join(r.batch_constraints)
    assert "efficiency if the variance ratio is not 1" in text
    assert "a fit has to assume the ratio" in text
    shared = grouped_information(_rows(X), r.setups, 1.0)
    np.testing.assert_allclose(r.joint_fim, shared, atol=1e-8)
    assert r.criterion_value < evaluate_criterion(_rows(X).T @ _rows(X), "determinant")


def _rows(X):
    a, b = X.T
    return np.column_stack([np.ones(len(X)), a, b, a**2, b**2, a * b])


def test_several_factors_in_one_setup_and_plates_without_an_error():
    r = _design(9, [HardToChange("A", "B", runs_per_setup=3, variance_ratio=0)], template="linear")
    X = _matrix(r)
    assert len(set(r.setups)) == 3 and len(np.unique(X, axis=0)) <= 3
    assert not any("efficiency" in t for t in r.batch_constraints)


def test_setups_follow_the_limits_on_a_run():
    bounds = {"A": (0.0, 1.0), "B": (0.0, 1.0), "C": (0.0, 1.0)}
    r = _design(
        9,
        [HardToChange("A", setups=3), Limit("A + B + C", lower=1, upper=1), NotTogether("B", "C")],
        bounds=bounds,
        template="linear",
        n_starts=2,
    )
    X = _matrix(r)
    np.testing.assert_allclose(X.sum(axis=1), 1.0, atol=1e-6)
    assert np.all((X[:, 1] == 0) | (X[:, 2] == 0))
    for g in set(r.setups):
        assert np.ptp(X[np.array(r.setups) == g, 0]) == 0


def test_order_rules_hold_in_the_order_of_the_runs():
    r = _design(10, [MaxChange("A", 0.5), CleanAfter("B", at_most=1, tol=0.0)])
    X = _matrix(r)
    assert np.abs(np.diff(X[:, 0])).max() <= 0.5 + 1e-6
    present = X[:, 1] > 0
    assert np.sum(present[:-1] & ~present[1:]) <= 1
    assert any("do not randomize" in t for t in r.batch_constraints)


def test_the_order_goes_against_a_drift_where_it_can():
    # With room for any order, a drift hardly touches the effects.
    r = _design(8, [MaxChange("A", 2.0)], template="linear")
    a, b = _matrix(r).T
    t = np.linspace(-1, 1, 8)
    assert abs(np.corrcoef(a, t)[0, 1]) < 0.2 and abs(np.corrcoef(b, t)[0, 1]) < 0.2


def test_continuous_runs_are_moved_apart_without_losing_much():
    free = _design(9, None)
    apart = _design(9, [MinDistance(0.3)])
    X = _matrix(apart)
    assert min(map(_apart, itertools.combinations(X, 2))) >= 0.3 - 1e-6
    assert free.criterion_value - 2.0 < apart.criterion_value <= free.criterion_value + 1e-6


def test_required_runs_may_break_a_limit_on_a_run_and_count_in_a_total():
    r = _design(
        8,
        [
            Required({"A": 1, "B": 1}, times=2),
            Limit("A + B", upper=1),
            Limit("A", upper=1.0, over="batch"),
        ],
        template="linear",
    )
    X = _matrix(r)
    at = np.all(X == 1.0, axis=1)
    assert at.sum() == 2
    assert np.all(X[~at].sum(axis=1) <= 1 + 1e-6)
    assert X[:, 0].sum() <= 1.0 + 1e-5


def test_required_runs_in_the_setups_of_a_hard_factor():
    r = _design(
        6,
        [Required({"A": 0.3, "B": 0.1}, times=2), HardToChange("A", setups=3)],
        template="linear",
    )
    X, setups = _matrix(r), np.array(r.setups)
    at = np.all(X == [0.3, 0.1], axis=1)
    assert at.sum() == 2
    assert all(len(set(X[setups == g, 0])) == 1 for g in set(setups))


def test_a_batch_of_required_runs_only():
    r = _design(2, [Required({"A": 1, "B": 1}, 2)], template="linear", prior_fim=np.eye(3))
    np.testing.assert_array_equal(_matrix(r), np.ones((2, 2)))


def test_rules_that_cannot_hold_together_are_reported():
    with pytest.raises(ValueError, match="found no batch of 6 runs that satisfies"):
        _design(6, [MinDistance(1.2)])
    with pytest.raises(ValueError, match="found no batch"):
        _design(
            4,
            [Required({"A": 1, "B": 1}), Required({"A": -1, "B": 1}), HardToChange("A", setups=1)],
        )


@pytest.mark.parametrize("criterion", ["trace", "min_eigenvalue", "average_prediction_variance"])
def test_the_other_criteria(criterion):
    hard = [HardToChange("A", setups=4)]
    r = _design(12, hard, criterion=criterion)
    d = _design(12, hard)
    region = None
    if criterion.startswith("average"):
        from discopt.doe.linear_design import design_region

        region = design_region(lambda x: _rows(x[None, :])[0], ["A", "B"], bounds=UNIT)
    ours = evaluate_criterion(r.joint_fim, criterion, region=region)
    other = evaluate_criterion(d.joint_fim, criterion, region=region)
    assert ours >= other - 1e-6 if criterion == "min_eigenvalue" else ours <= other + 1e-6


def test_the_same_seed_gives_the_same_batch():
    rules = [HardToChange("A", setups=3), DistinctRecipes(at_most=5)]
    np.testing.assert_array_equal(_matrix(_design(8, rules)), _matrix(_design(8, rules)))
