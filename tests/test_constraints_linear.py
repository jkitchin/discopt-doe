"""``constraints=`` in the designs for linear templates (no discopt.estimate needed)."""

from __future__ import annotations

import numpy as np
import pytest
from discopt.doe import Limit, NotTogether, ResponseLimit
from discopt.doe.constraints import compile_constraints
from discopt.doe.linear_design import (
    basis_parameter_names,
    linear_batch_design,
    linear_optimal_design,
)

NAMES = ["A", "B"]
BOX = {"A": (0.0, 10.0), "B": (0.0, 10.0)}
SETUP = {
    "parameter_names": ["b0", "b_A", "b_B"],
    "input_names": NAMES,
    "design_bounds": BOX,
    "n_starts": 6,
}


def _rows(result):
    return np.array([[d[n] for n in NAMES] for d in result.designs])


def _batch(n=4, **kwargs):
    return linear_batch_design("linear", n, **{**SETUP, **kwargs})


def test_a_limit_moves_the_corner_to_where_it_crosses_the_box():
    X = _rows(_batch(constraints=Limit("A + B", upper=12)))
    assert np.all(X.sum(axis=1) <= 12 + 1e-5)
    # The D-optimal support is among the vertices of what is left of the box.
    vertices = np.array([[0, 0], [10, 0], [0, 10], [10, 2], [2, 10]])
    assert np.all(np.min(np.linalg.norm(X[:, None] - vertices, axis=2), axis=1) < 1e-3)


def test_matches_the_same_limit_given_as_a_function():
    ours = _batch(constraints=Limit("A + B", upper=12))
    theirs = _batch(inequality_constraints=[lambda d: 12 - d["A"] - d["B"]])
    assert ours.criterion_value == pytest.approx(theirs.criterion_value, abs=1e-3)


def test_not_together_leaves_exact_zeros():
    r = _batch(constraints=NotTogether("A", "B"))
    X = _rows(r)
    assert np.all(X.min(axis=1) == 0.0)
    assert X[:, 0].max() == pytest.approx(10) and X[:, 1].max() == pytest.approx(10)
    assert all("absent here" in a[0] for a in r.active_constraints)


@pytest.mark.parametrize("criterion", ["D", "A", "I"])
def test_a_batch_limit_is_spent_where_it_helps(criterion):
    limit = Limit("A + B", upper=24, over="batch")
    region = _grid() if criterion == "I" else None
    r = _batch(criterion=criterion, constraints=limit, region=region)
    X = _rows(r)
    assert X.sum() <= 24 + 1e-3
    assert X.sum(axis=1).max() > 8  # an even share of 24 over 4 runs would be 6
    even = _batch(criterion=criterion, constraints=Limit("A + B", upper=6), region=region)
    better = r.criterion_value > even.criterion_value
    assert better if criterion == "D" else r.criterion_value < even.criterion_value
    assert r.batch_constraints and "total" in r.batch_constraints[0]


def test_a_batch_limit_used_up_to_round_off_still_allows_a_run():
    box = {"A": (0.0, 10.0)}
    compiled = compile_constraints(Limit("A", upper=24, over="batch"), box, n_runs=4)
    spent = [{"A": 8.0}, {"A": 8.0}, {"A": 8.0 + 1e-9}]
    left = compiled.next_run(spent, 1)
    assert left.witnesses[0]["A"] == pytest.approx(0.0, abs=1e-4)
    with pytest.raises(ValueError, match="no run"):
        compiled.next_run([*spent[:2], {"A": 9.0}], 1)


def test_equality_and_single_run():
    prior = np.eye(3)
    r = linear_optimal_design("linear", prior_fim=prior, constraints=Limit("A + B", 5, 5), **SETUP)
    assert sum(r.design.values()) == pytest.approx(5, abs=1e-4)
    assert r.active_constraints == ["A + B = 5"]
    assert "Active constraints" in r.summary()


def test_the_default_region_leaves_out_what_is_not_allowed():
    both = [Limit("A + B", upper=6), NotTogether("A", "B")]
    limited = _batch(criterion="I", constraints=both)
    whole = _batch(criterion="I", constraints=both, region_bounds=BOX, region=_grid())
    assert np.all(_rows(limited).sum(axis=1) <= 6 + 1e-5)
    # The far corner (10, 10) is hard to predict, so averaging over it costs more.
    assert limited.criterion_value < whole.criterion_value


def _grid():
    return [{"A": a, "B": b} for a in range(0, 11, 2) for b in range(0, 11, 2)]


def test_second_order_model_with_a_limit():
    names = basis_parameter_names("quadratic", 2)
    r = linear_batch_design(
        "response-surface-2d",
        8,
        **{**SETUP, "parameter_names": names},
        constraints=Limit("3*A + 12*B", upper=50),
    )
    assert np.isfinite(r.criterion_value)
    assert np.all(_rows(r) @ [3, 12] <= 50 + 1e-3)


def test_conflicts_and_response_limits_are_refused():
    with pytest.raises(ValueError, match="no run within the design bounds"):
        _batch(constraints=[Limit("A + B", lower=15), NotTogether("A", "B")])
    with pytest.raises(ValueError, match="no model"):
        _batch(constraints=ResponseLimit("viscosity", lower=200))


def test_no_constraints_changes_nothing():
    a, b = _batch(), _batch(constraints=[])
    assert a.designs == b.designs and b.active_constraints is None
