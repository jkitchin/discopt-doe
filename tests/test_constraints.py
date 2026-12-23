"""Declarative constraints: ``Limit`` and ``NotTogether`` (issue #97, phase 1)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from discopt.doe import Limit, NotTogether
from discopt.doe.constraints import compile_constraints

BOX = {"A": (0.0, 10.0), "B": (0.0, 10.0)}


RNG = np.random.default_rng(0)


def _uniform(box, k):
    return RNG.uniform(box[:, 0], box[:, 1], (k, len(box)))


# -- the objects --------------------------------------------------------------


def test_limit_checks_its_arguments():
    with pytest.raises(ValueError, match="needs lower"):
        Limit("A")
    with pytest.raises(ValueError, match="above upper"):
        Limit("A", lower=2, upper=1)
    with pytest.raises(ValueError, match="not finite"):
        Limit("A", upper=float("nan"))
    with pytest.raises(ValueError, match="expression"):
        Limit(lambda d: d["A"], upper=1)


def test_not_together_checks_its_arguments():
    for bad in [("A",), ("A", "A")]:
        with pytest.raises(ValueError, match="two or more different"):
            NotTogether(*bad)
    with pytest.raises(ValueError, match="tol"):
        NotTogether("A", "B", tol=-1)
    with pytest.raises(TypeError, match="factor names"):
        NotTogether(["A", "B"])


def test_labels_are_readable():
    assert str(Limit("3*A", upper=50, name="cost")) == "cost: 3*A <= 50"
    assert str(Limit("A + B", 1, 1)) == "A + B = 1"
    assert str(Limit("A", 1, 2)) == "1 <= A <= 2"
    assert str(NotTogether("A", "B")) == "not together: A, B"


def test_unknown_names_and_wrong_types_are_reported():
    with pytest.raises(ValueError, match=r"3\*C <= 1.*C"):
        compile_constraints([Limit("3*C", upper=1)], BOX)
    with pytest.raises(ValueError, match="'C'"):
        compile_constraints(NotTogether("A", "C"), BOX)
    with pytest.raises(ValueError, match="does not depend"):
        compile_constraints(Limit("A - A", upper=1), BOX)
    with pytest.raises(TypeError, match="inequality_constraints"):
        compile_constraints([lambda d: d["A"]], BOX)
    assert compile_constraints(None, BOX) is None
    assert compile_constraints([], BOX) is None


def test_undefined_expression_counts_as_violated():
    c = compile_constraints(Limit("log(A)", upper=5), BOX)
    assert list(c.mask(np.array([[0.0, 1.0], [1.0, 1.0]]))) == [False, True]
    assert c.inequality[0]({"A": 0.0, "B": 0.0}) == -1.0


def test_tolerance_is_relative_to_a_small_limit():
    # Over the box the expression spans 1e6, a million times the limit.
    c = compile_constraints(Limit("A", upper=1.0), {"A": (0.0, 1e6)})
    assert list(c.mask(np.array([[1.0], [1.001]]))) == [True, False]


def test_branches_of_three_factors_and_of_overlapping_rules():
    box = {n: (0.0, 1.0) for n in "ABC"}
    absent = lambda c: sorted("".join(n for n in b if b[n] == (0.0, 0.0)) for b in c.branches)  # noqa: E731
    assert absent(compile_constraints(NotTogether("A", "B", "C"), box)) == ["AB", "AC", "BC"]
    pairs = [NotTogether("A", "B"), NotTogether("B", "C")]
    # B absent, or both A and C absent; "A and B absent" is inside the first.
    assert absent(compile_constraints(pairs, box)) == ["AC", "B"]


def test_tolerance_and_negative_bounds():
    c = compile_constraints(NotTogether("A", "B", tol=0.1), {"A": (-1.0, 1.0), "B": (0.05, 1.0)})
    assert {"A": (-0.1, 0.1), "B": (0.05, 1.0)} in c.branches
    assert {"A": (-1.0, 1.0), "B": (0.05, 0.1)} in c.branches
    assert list(c.mask(np.array([[0.1, 1.0], [0.2, 1.0], [-1.0, 0.1]]))) == [True, False, True]


def test_a_factor_that_cannot_be_absent_leaves_one_branch():
    c = compile_constraints(NotTogether("A", "B"), {"A": (1.0, 2.0), "B": (0.0, 1.0)})
    assert c.branches == [{"A": (1.0, 2.0), "B": (0.0, 0.0)}]


def test_conflicts_name_only_the_constraints_involved():
    with pytest.raises(ValueError) as e:
        compile_constraints(
            [Limit("A", upper=9), Limit("A + B", lower=15), NotTogether("A", "B")], BOX
        )
    assert "A + B >= 15" in str(e.value) and "not together: A, B" in str(e.value)
    assert "A <= 9" not in str(e.value)
    with pytest.raises(ValueError, match=r"satisfies the constraint \[not together: A, B\]"):
        compile_constraints(NotTogether("A", "B"), {"A": (1, 2), "B": (1, 2)})
    with pytest.raises(ValueError, match=r"A >= 20"):
        compile_constraints([Limit("A", lower=20), Limit("B", upper=1)], BOX)


def test_a_branch_the_limits_rule_out_is_dropped():
    c = compile_constraints([NotTogether("A", "B"), Limit("A", lower=1)], BOX)
    assert c.branches == [{"A": (0.0, 10.0), "B": (0.0, 0.0)}]


def test_sample_satisfies_everything_and_covers_the_branches():
    c = compile_constraints([Limit("3*A + 12*B", upper=20), NotTogether("A", "B")], BOX)
    X = c.sample(200, _uniform)
    assert c.mask(X).all() and len(X) == 200
    assert np.sum(X[:, 0] == 0) == 100 and np.sum(X[:, 1] == 0) == 100


def test_sample_with_an_equality():
    box = {n: (0.0, 1.0) for n in "ABC"}
    c = compile_constraints([Limit("A + B + C", 1, 1), NotTogether("A", "B")], box)
    X = c.sample(40, _uniform)
    assert len(X) >= 20 and c.mask(X).all()
    np.testing.assert_allclose(X.sum(axis=1), 1.0, atol=1e-5)


# -- the design searches ------------------------------------------------------

estimate = pytest.importorskip("discopt.estimate")

from discopt.doe import (  # noqa: E402
    SymbolicModel,
    batch_optimal_experiment,
    experiment_region,
    optimal_experiment,
    symbolic_experiment,
)

SIGMA = 0.05
THETA = {"v": 2.0, "k": 1.5, "b": 1.0}
COST = Limit("3*A + 12*B", upper=20)
RULES = [COST, NotTogether("A", "B")]


def _experiment(source="v*A/(k + A) + b*B", names=("v", "k", "b"), inputs=("A", "B")):
    model = SymbolicModel(
        source=source, parameter_names=names, input_names=inputs, measurement_error=0.1
    )
    return symbolic_experiment(model)


def _check(designs, rules=RULES, box=BOX):
    X = np.array([[d[n] for n in box] for d in designs])
    assert compile_constraints(rules, box).mask(X).all(), designs


def _row(a, b):
    v, k = THETA["v"], THETA["k"]
    return np.array([a / (k + a), -v * a / (k + a) ** 2, b]) / 0.1


def _brute_force_batch(n):
    """Best log det over a grid of runs that use A only or B only."""
    runs = [(a, 0.0) for a in np.linspace(0, 20 / 3, 81)] + [(0.0, 5 / 3), (0.0, 1.0)]
    outer = [np.outer(_row(*r), _row(*r)) for r in runs]
    pairs = itertools.combinations_with_replacement(range(len(runs)), n)
    return max(np.linalg.slogdet(sum(outer[i] for i in p) + 1e-12 * np.eye(3))[1] for p in pairs)


@pytest.mark.parametrize("strategy", ["greedy", "joint", "penalized"])
def test_batch_uses_both_branches_and_matches_brute_force(strategy):
    res = batch_optimal_experiment(
        _experiment(), THETA, BOX, 3, strategy=strategy, n_starts=10, constraints=RULES
    )
    _check(res.designs)
    assert any(d["A"] > 0 for d in res.designs) and any(d["B"] > 0 for d in res.designs)
    assert all(d["A"] == 0 or d["B"] == 0 for d in res.designs)
    best = _brute_force_batch(3)
    assert res.criterion_value >= best - 1e-3
    assert len(res.active_constraints) == 3
    assert "absent here" in res.summary()


def test_single_run_takes_the_better_branch():
    exp = _experiment("a*A + b*B", ("a", "b"))
    theta = {"a": 1.0, "b": 1.0}
    for known, wanted in [("a", "B"), ("b", "A")]:
        prior = np.diag([1e4, 1.0] if known == "a" else [1.0, 1e4])
        res = optimal_experiment(
            exp, theta, BOX, prior_fim=prior, n_starts=8, constraints=NotTogether("A", "B")
        )
        assert res.design[wanted] == pytest.approx(10.0)
        assert res.design["A" if wanted == "B" else "B"] == 0.0


def test_tolerance_lets_the_absent_factor_reach_it():
    res = optimal_experiment(
        _experiment("a*A + b*B", ("a", "b")),
        {"a": 1.0, "b": 1.0},
        BOX,
        criterion="trace",
        prior_fim=np.eye(2),
        n_starts=8,
        constraints=NotTogether("A", "B", tol=0.5),
    )
    assert min(res.design.values()) <= 0.5 + 1e-9 < max(res.design.values())


class _TwoPoints(estimate.Experiment):
    """Michaelis-Menten rates at two concentrations in one run."""

    def create_model(self, **kwargs):
        import discopt.modeling as dm

        m = dm.Model("mm2")
        v, k = m.continuous("Vmax", lb=0.01, ub=100), m.continuous("Km", lb=0.01, ub=100)
        s = {n: m.continuous(n, lb=0.01, ub=5.0) for n in ("S1", "S2")}
        return estimate.ExperimentModel(
            model=m,
            unknown_parameters={"Vmax": v, "Km": k},
            design_inputs=s,
            responses={f"y{n}": v * x / (k + x) for n, x in s.items()},
            measurement_error={f"y{n}": SIGMA for n in s},
        )


def test_limit_matches_the_callable_and_brute_force():
    box = {"S1": (0.05, 5.0), "S2": (0.05, 5.0)}
    theta = {"Vmax": 2.0, "Km": 0.3}
    limit = optimal_experiment(
        _TwoPoints(), theta, box, n_starts=8, constraints=Limit("S1 + S2", upper=3)
    )
    func = optimal_experiment(
        _TwoPoints(),
        theta,
        box,
        n_starts=8,
        inequality_constraints=[lambda d: 3 - d["S1"] - d["S2"]],
    )
    assert limit.criterion_value == pytest.approx(func.criterion_value, abs=1e-5)
    assert sorted(limit.design.values()) == pytest.approx(sorted(func.design.values()), abs=2e-3)
    assert limit.active_constraints == ["S1 + S2 <= 3"]

    s1, s2 = np.meshgrid(*[np.linspace(0.05, 5.0, 991)] * 2)
    row = lambda s: (s / (0.3 + s) / SIGMA, -2.0 * s / (0.3 + s) ** 2 / SIGMA)  # noqa: E731
    (a, b), (c, d) = row(s1), row(s2)
    det = np.where(s1 + s2 <= 3 + 1e-9, (a * d - b * c) ** 2, 0.0)
    assert limit.criterion_value == pytest.approx(np.log(det.max()), abs=1e-3)


def test_constraints_combine_with_callables_and_scaling():
    res = optimal_experiment(
        _experiment(),
        THETA,
        BOX,
        prior_fim=np.eye(3),
        inequality_constraints=[lambda d: 4.0 - d["A"]],
        criterion="trace",
        scale_parameters=True,
        n_starts=8,
        constraints=RULES,
    )
    _check([res.design])
    assert res.design["A"] <= 4.0 + 1e-6


def test_projection_that_ignores_the_constraints_is_harmless():
    box = {n: (0.0, 1.0) for n in "ABC"}
    rules = [Limit("A + B + C", 1, 1), Limit("A", upper=0.4), NotTogether("A", "B")]

    def to_sum(d):
        total = sum(d.values())
        return {n: v / total for n, v in d.items()}

    exp = _experiment("a*A + b*B + c*C", ("a", "b", "c"), ("A", "B", "C"))
    for strategy in ("greedy", "joint", "penalized"):
        res = batch_optimal_experiment(
            exp,
            {"a": 1.0, "b": 1.0, "c": 1.0},
            box,
            3,
            strategy=strategy,
            n_starts=6,
            feasible_projection=to_sum,
            constraints=rules,
        )
        _check(res.designs, rules, box)
        assert np.isfinite(res.criterion_value)


def test_conflict_with_a_callable_names_the_constraints():
    with pytest.raises(RuntimeError, match=r"3\*A \+ 12\*B <= 20"):
        optimal_experiment(
            _experiment(),
            THETA,
            BOX,
            prior_fim=np.eye(3),
            inequality_constraints=[lambda d: d["A"] - 9.0],
            n_starts=5,
            constraints=RULES,
        )


def test_infeasible_constraints_stop_every_search():
    rules = [Limit("A + B", lower=15), NotTogether("A", "B")]
    for call in (
        lambda: optimal_experiment(_experiment(), THETA, BOX, constraints=rules),
        lambda: batch_optimal_experiment(_experiment(), THETA, BOX, 3, constraints=rules),
    ):
        with pytest.raises(ValueError, match=r"A \+ B >= 15.*not together"):
            call()


def test_a_branch_where_the_model_is_undefined_is_skipped_with_a_warning():
    exp = _experiment("a*log(A) + b*B", ("a", "b"))
    with pytest.warns(UserWarning, match="was skipped"):
        res = optimal_experiment(
            exp,
            {"a": 1.0, "b": 1.0},
            {"A": (0.0, 5.0), "B": (0.0, 5.0)},
            prior_fim=np.eye(2),
            n_starts=8,
            constraints=NotTogether("A", "B"),
        )
    assert res.design["B"] == 0.0 and res.design["A"] > 0


@pytest.mark.parametrize("criterion", ["i_optimal", "max_variance"])
def test_prediction_region_holds_only_allowed_runs(criterion):
    exp = _experiment()
    region = experiment_region(exp, THETA, bounds=BOX, n_points=60, constraints=RULES)
    _check([dict(zip(BOX, x)) for x in region.points])
    from discopt.doe import DesignCriterion

    crit = DesignCriterion.I_OPTIMAL if criterion == "i_optimal" else DesignCriterion.G_OPTIMAL
    res = batch_optimal_experiment(
        exp, THETA, BOX, 3, criterion=crit, n_starts=6, n_prediction_points=60, constraints=RULES
    )
    _check(res.designs)
    same = batch_optimal_experiment(
        exp, THETA, BOX, 3, criterion=crit, n_starts=6, prediction_region=region, constraints=RULES
    )
    assert np.isfinite(res.criterion_value) and np.isfinite(same.criterion_value)


def test_penalized_batch_respects_callable_constraints():
    # The scan used to ignore them, so an infeasible point could be returned.
    res = batch_optimal_experiment(
        _experiment(),
        THETA,
        BOX,
        4,
        strategy="penalized",
        n_starts=8,
        local_refine=False,
        inequality_constraints=[lambda d: 2.0 - d["A"] - d["B"]],
    )
    assert all(d["A"] + d["B"] <= 2.0 + 1e-6 for d in res.designs)


def test_joint_batch_without_refinement_respects_callable_constraints():
    res = batch_optimal_experiment(
        _experiment(),
        THETA,
        BOX,
        3,
        strategy="joint",
        n_starts=5,
        local_refine=False,
        inequality_constraints=[lambda d: 2.0 - d["A"] - d["B"]],
    )
    assert all(d["A"] + d["B"] <= 2.0 + 1e-6 for d in res.designs)


def test_an_input_fixed_by_its_bounds_stays_fixed():
    res = optimal_experiment(
        _experiment(),
        THETA,
        {"A": (0.0, 10.0), "B": (1.0, 1.0)},
        prior_fim=np.eye(3),
        criterion="min_eigenvalue",
        inequality_constraints=[lambda d: 5.0 - d["A"] - d["B"]],
        n_starts=6,
    )
    assert res.design["B"] == 1.0


# -- the loops ----------------------------------------------------------------


def _truth(d):
    return THETA["v"] * d["A"] / (THETA["k"] + d["A"]) + THETA["b"] * d["B"]


@pytest.mark.parametrize("per_round", [1, 2])
def test_sequential_doe_runs_satisfy_the_constraints(per_round):
    from discopt.doe import sequential_doe

    model = SymbolicModel(
        source="v*A/(k + A) + b*B",
        parameter_names=("v", "k", "b"),
        input_names=("A", "B"),
        measurement_error=0.1,
    )
    start = [{"A": 1.0, "B": 0.0}, {"A": 6.0, "B": 0.0}, {"A": 0.0, "B": 1.0}, {"A": 3.0, "B": 1.0}]
    seen = []

    def run(design):
        seen.append(dict(design))
        return {"y": _truth(design)}

    history = sequential_doe(
        model,
        None,
        dict(THETA),
        BOX,
        initial_runs=[{**d, "y": _truth(d)} for d in start],
        n_rounds=2,
        experiments_per_round=per_round,
        run_experiment=run,
        constraints=RULES,
    )
    assert len(history) == 2
    for r in history:
        designs = r.design.designs if per_round > 1 else [r.design.design]
        _check(designs)
    if seen:
        _check(seen)


def _workbook(tmp_path, categorical=None):
    from discopt.doe.workbook import InputSpec, Workbook

    path = tmp_path / "opt.xlsx"
    Workbook.create(
        path,
        template=None,
        template_args={},
        input_specs=[InputSpec(n, 0.0, 10.0) for n in [*BOX, *filter(None, [categorical])]],
        criterion="custom",
        measurement_error=0.05,
        seed=0,
        response_name="y",
    )
    wb = Workbook.open(path)
    rng = np.random.default_rng(1)
    designs = [{"A": float(a), "B": float(b)} for a, b in rng.uniform(0, 10, (6, 2))]
    if categorical:
        designs = [{**d, categorical: "xy"[i % 2]} for i, d in enumerate(designs)]
    ids = dict(zip(wb.append_runs(0, designs), designs))
    sheet = wb._wb["runs"]
    column = [c.value for c in sheet[1]].index("y") + 1
    for row in sheet.iter_rows(min_row=2):
        d = ids[row[0].value]
        sheet.cell(row=row[0].row, column=column, value=d["A"] + d["B"])
    wb.save()
    return Workbook.open(path)


@pytest.mark.parametrize("sampler", ["sobol", "uniform"])
def test_optimize_round_proposes_allowed_runs(tmp_path, sampler):
    pytest.importorskip("sklearn")
    from discopt.doe import optimize_round

    # More A + B is better, so the unconstrained choice breaks both rules.
    res = optimize_round(
        _workbook(tmp_path),
        batch_size=3,
        seed=0,
        n_candidates=256,
        candidate_sampler=sampler,
        constraints=RULES,
    )
    assert len(res.next_designs) == 3
    _check([{n: d[n] for n in BOX} for d in res.next_designs])
    assert all(d["A"] == 0 or d["B"] == 0 for d in res.next_designs)


def test_optimize_round_filters_supplied_candidates(tmp_path):
    pytest.importorskip("sklearn")
    from discopt.doe import optimize_round

    wb = _workbook(tmp_path)
    pool = [{"A": 9.0, "B": 9.0}, {"A": 2.0, "B": 0.0}, {"A": 0.0, "B": 1.0}]
    with pytest.raises(ValueError, match="none of the 1 candidates.*not together"):
        optimize_round(wb, batch_size=1, candidates=pool[:1], constraints=RULES)
    res = optimize_round(wb, batch_size=1, candidates=pool, constraints=RULES, seed=0)
    _check([{n: d[n] for n in BOX} for d in res.next_designs])


def test_optimize_round_with_a_categorical_factor(tmp_path):
    pytest.importorskip("sklearn")
    from discopt.doe import optimize_round

    wb = _workbook(tmp_path, "cat")
    levels = {"cat": ["x", "y"]}
    with pytest.raises(ValueError, match=r"continuous inputs, not to \['cat'\]"):
        optimize_round(wb, categorical=levels, constraints=NotTogether("A", "cat"))
    res = optimize_round(wb, batch_size=2, categorical=levels, constraints=RULES, seed=0)
    _check([{n: d[n] for n in BOX} for d in res.next_designs])
    assert all(d["cat"] in ("x", "y") for d in res.next_designs)
