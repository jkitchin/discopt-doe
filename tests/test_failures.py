"""Runs that fail, and designs that learn from them (issue #102)."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
from discopt.doe import AvoidFailures, constraints_from_spec, constraints_to_spec
from discopt.doe.constraints import compile_constraints
from discopt.doe.failures import constraints_after_failures, gave_result

BOX = {"A": (0.0, 10.0), "B": (0.0, 1.0)}
OK = [{"A": a, "B": b} for a in (0.0, 2.0, 4.0, 5.0) for b in (0.0, 1.0)]
BAD = [{"A": a, "B": b} for a in (8.0, 10.0) for b in (0.0, 1.0)]


def test_arguments():
    with pytest.raises(ValueError, match="at least one failed run"):
        AvoidFailures(OK, [])
    with pytest.raises(ValueError, match="between 0 and 1"):
        AvoidFailures(OK, BAD, at_least=1.0)
    with pytest.raises(ValueError, match="a list of runs"):
        AvoidFailures(OK, BAD[0])


def test_as_data():
    rule = AvoidFailures(OK, BAD, at_least=0.7, name="plugging")
    assert constraints_from_spec(json.loads(json.dumps(constraints_to_spec(rule)))) == [rule]
    pytest.importorskip("sklearn")
    compile_constraints(rule, BOX)
    assert pickle.loads(pickle.dumps(rule)) == rule


def test_learns_the_side_on_which_runs_fail():
    pytest.importorskip("sklearn")
    mask = compile_constraints(AvoidFailures(OK, BAD), BOX).mask
    assert mask([[d["A"], d["B"]] for d in OK]).all()
    assert not mask([[d["A"], d["B"]] for d in BAD]).any()
    assert not mask([[9.0, 0.5]])[0] and mask([[3.0, 0.5]])[0]
    allowed = [
        compile_constraints(AvoidFailures(OK, BAD, at_least=p), BOX)
        .mask(np.column_stack([np.linspace(0, 10, 500), np.full(500, 0.5)]))
        .sum()
        for p in (0.3, 0.5, 0.7)
    ]
    assert allowed[0] > allowed[1] > allowed[2] > 0


def test_without_a_success_only_the_neighborhood_is_left_out():
    c = compile_constraints(AvoidFailures((), BAD[:1]), BOX)
    assert list(c.mask([[8, 0], [8.4, 0], [8.6, 0], [8, 0.04], [8, 0.06]])) == [
        *[False, False, True, False, True]
    ]


def test_a_run_needs_every_factor():
    with pytest.raises(ValueError, match="needs a number for each of"):
        compile_constraints(AvoidFailures((), [{"A": 1.0}]), BOX)


def test_what_counts_as_a_result():
    for nothing in (None, {}, {"y": None}, {"y": np.nan}, {"y": [np.nan, np.nan]}):
        assert not gave_result(nothing)
    assert gave_result({"y": [np.nan, 1.0]}) and gave_result({"y": 0.0})
    # A note beside a missing response does not make it a result, a typo stays visible.
    assert not gave_result({"y": np.nan, "T_seen": 3.0}, ["y"])
    assert gave_result({"Y": 1.0}, ["y"])


def test_a_loop_goes_on_when_nothing_looks_safe():
    pytest.importorskip("sklearn")
    many = [{"A": a, "B": b} for a in np.linspace(0, 10, 6) for b in (0.0, 0.5, 1.0)]
    with pytest.warns(UserWarning, match="only the settings next to"):
        rules = constraints_after_failures([], many[:1], many[1:], BOX, 0.9)
    assert compile_constraints(rules, BOX).mask([[1.0, 0.25]])[0]
    assert constraints_after_failures([], OK, BAD, BOX, None) == []
    assert constraints_after_failures([], OK, [], BOX, 0.5) == []


# -- loops --------------------------------------------------------------------

pytest.importorskip("discopt.estimate")
pytest.importorskip("jax")

from discopt.doe import (  # noqa: E402
    SymbolicModel,
    batch_optimal_experiment,
    sequential_discrimination,
    sequential_doe,
)

LINE = SymbolicModel("a + b*A", ("a", "b"), ("A",), measurement_error=0.1)
ABOX = {"A": (0.0, 10.0)}
GUESS = {"a": 1.0, "b": 2.0}
ROWS = [{"A": a, "y": 1 + 2 * a} for a in (0.0, 1.0, 2.0, 4.0)]


def _rival(power):
    """``y = b * A**power``, with a response for every run made so far."""
    import discopt.modeling as dm
    from discopt.estimate import Experiment, ExperimentModel

    class Rival(Experiment):
        def __init__(self):
            self.made = {}

        def create_model(self, **kwargs):
            m = dm.Model("rival")
            b = m.continuous("b", lb=-100, ub=100)
            A = m.continuous("A", lb=0, ub=10)
            y = {k: b * a**power for k, a in self.made.items()} | {"next": b * A**power}
            return ExperimentModel(m, {"b": b}, {"A": A}, y, dict.fromkeys(y, 0.1))

    return Rival()


def _plugs_above(limit, answer, seen):
    def run(design):
        seen.append(design["A"])
        return answer if design["A"] > limit else {"y": 1 + 2 * design["A"]}

    return run


@pytest.mark.parametrize("strategy", ["greedy", "joint"])
def test_a_batch_design_stays_away(strategy):
    pytest.importorskip("sklearn")
    rule = AvoidFailures([{"A": a} for a in (0, 2, 4)], [{"A": 9.0}, {"A": 10.0}])
    res = batch_optimal_experiment(
        _rival(1), {"b": 2.0}, ABOX, 4, strategy=strategy, n_starts=4, constraints=rule
    )
    assert 4 < max(d["A"] for d in res.designs) < 8.5


@pytest.mark.parametrize("answer", [None, {}, {"y": float("nan")}])
def test_a_sequential_loop_learns_from_failed_runs(answer):
    pytest.importorskip("sklearn")
    seen: list[float] = []
    history = sequential_doe(
        LINE,
        None,
        GUESS,
        ABOX,
        initial_runs=ROWS,
        n_rounds=4,
        run_experiment=_plugs_above(6.0, answer, seen),
    )
    assert seen[0] == pytest.approx(10.0, abs=1e-3)
    assert history[0].failed == [{"A": pytest.approx(seen[0])}]
    assert all(a < 9.6 for a in seen[1:])
    n_failed = sum(len(h.failed) for h in history)
    assert n_failed == sum(a > 6 for a in seen) and n_failed < 4
    # The failed run is in no fit.
    assert history[-1].estimation.parameters["b"] == pytest.approx(2.0, abs=1e-3)


def test_failures_before_the_loop_and_failures_ignored():
    pytest.importorskip("sklearn")
    seen: list[float] = []
    common = dict(initial_runs=ROWS, n_rounds=1, run_experiment=_plugs_above(6.0, None, seen))
    before = [{"A": 8.0}, {"A": 10.0}]
    sequential_doe(LINE, None, GUESS, ABOX, failed_runs=before, **common)
    assert 3 < seen[0] < 8
    sequential_doe(LINE, None, GUESS, ABOX, failed_runs=before, avoid_failures=None, **common)
    assert seen[1] == pytest.approx(10.0, abs=1e-3)
    with pytest.raises(ValueError, match="failed_runs needs a value"):
        sequential_doe(LINE, None, GUESS, ABOX, failed_runs=[{"B": 1.0}], **common)
    with pytest.raises(ValueError, match="avoid_failures"):
        sequential_doe(LINE, None, GUESS, ABOX, avoid_failures=2, **common)


def test_a_batch_with_one_failure_keeps_the_other_runs():
    pytest.importorskip("sklearn")
    seen: list[float] = []
    history = sequential_doe(
        LINE,
        None,
        GUESS,
        ABOX,
        initial_runs=[{"A": a, "y": 1 + 2 * a} for a in (5.0, 5.5)],
        n_rounds=2,
        experiments_per_round=2,
        run_experiment=_plugs_above(6.0, None, seen),
    )
    assert len(seen) == 4
    first = history[0]
    assert len(first.failed) == 1 and len(first.data_collected["y"]) == 1


def test_discrimination_goes_on_after_a_failure():
    pytest.importorskip("sklearn")
    models = {"line": _rival(1), "parabola": _rival(2)}
    seen = []

    def run(design):
        seen.append(design["A"])
        if design["A"] > 6:
            return None
        key = f"run{len(seen)}"
        for m in models.values():
            m.made[key] = design["A"]
        return {key: 2 * design["A"]}

    for m in models.values():
        m.made |= {"r1": 1.0, "r2": 1.0}
    history = sequential_discrimination(
        models,
        initial_data={"r1": 2.0, "r2": 2.0},
        initial_guesses={"line": {"b": 1.0}, "parabola": {"b": 1.0}},
        design_bounds=ABOX,
        n_rounds=3,
        run_experiment=run,
        stop_when_dominant=1.0,
        seed=0,
    )
    failed = [h.failed for h in history]
    # The runs tell the two apart, so the loop may stop before the last round.
    assert failed[: len(seen)] == [a > 6 for a in seen] and failed[0]
    assert history[0].collected_data is None
    assert all(a < 9.6 for a in seen[1:])


def test_discrimination_over_runs_leaves_a_failed_one_out():
    pytest.importorskip("discopt.estimate")
    pytest.importorskip("sklearn")
    import discopt.modeling as dm
    from discopt.doe import sequential_discrimination
    from discopt.estimate import Experiment, ExperimentModel

    class Power(Experiment):
        def __init__(self, p):
            self.p = p

        def create_model(self, **kw):
            m = dm.Model(f"power{self.p}")
            b, A = m.continuous("b", lb=-20, ub=20), m.continuous("A", lb=0, ub=10)
            return ExperimentModel(m, {"b": b}, {"A": A}, {"y": b * (A / 5) ** self.p}, {"y": 3.0})

    start = [{"A": a, "y": a / 5} for a in (1.0, 2.0, 3.0, 4.0)]
    seen = []

    def run(design):
        seen.append(design["A"])
        return {} if design["A"] > 6 else {"y": design["A"] / 5}

    history = sequential_discrimination(
        {"line": Power(1), "parabola": Power(2)},
        None,
        ABOX,
        initial_runs=start,
        initial_guesses={"line": {"b": 1.0}, "parabola": {"b": 1.0}},
        n_rounds=3,
        run_experiment=run,
        stop_when_dominant=1.0,
        seed=0,
    )
    assert seen[0] > 6 and history[0].failed and history[0].collected_data is None
    assert history[1].runs == start  # the failed run is in no fit
    # The classifier has the initial runs to learn from, not only the failure.
    assert seen[1] < 9
    assert len(history[2].runs) == len(start) + (seen[1] <= 6)
