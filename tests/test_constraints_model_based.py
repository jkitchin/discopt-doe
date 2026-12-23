"""Constraints in ``model_based_optimize_round`` (issue #97)."""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("openpyxl")

from discopt.doe import (  # noqa: E402
    Limit,
    NotTogether,
    ResponseLimit,
    model_based_optimize_round,
)
from discopt.doe.workbook import InputSpec, ResponseSpec, Workbook  # noqa: E402
from discopt.estimate import Experiment, ExperimentModel  # noqa: E402

BOX = {"A": (0.0, 10.0), "B": (0.0, 10.0)}
TRUE = {"a": 1.0, "b": 1.0, "v0": 100.0, "c": 8.0}
GUESS = {"a": 0.5, "b": 0.5, "v0": 80.0, "c": 5.0}
START = [(1, 1), (9, 2), (2, 8), (8, 9), (5, 5), (0, 4), (4, 0)]


class _Model(Experiment):
    """y is largest at (10, 10); visc >= 60 allows only 8 A <= 40, so A <= 5."""

    def __init__(self, with_z=False):
        self.with_z = with_z

    def create_model(self, a=0.5, b=0.5, v0=80.0, c=5.0):
        m = dm.Model("two")
        p = {n: m.continuous(n, lb=0.0, ub=500.0) for n in TRUE}
        x = {n: m.continuous(n, lb=lo, ub=hi) for n, (lo, hi) in BOX.items()}
        responses = {
            "y": p["a"] * x["A"] + p["b"] * x["B"],
            "visc": p["v0"] - p["c"] * x["A"],
        }
        if self.with_z:
            responses["z"] = p["b"] * x["B"] - p["a"] * x["A"]
        sigma = {"y": 0.05, "visc": 0.5, "z": 0.05}
        return ExperimentModel(
            model=m,
            unknown_parameters=p,
            design_inputs=x,
            responses=responses,
            measurement_error={n: sigma[n] for n in responses},
        )


def _truth(d):
    return {
        "y": TRUE["a"] * d["A"] + TRUE["b"] * d["B"],
        "visc": TRUE["v0"] - TRUE["c"] * d["A"],
    }


def _campaign(tmp_path, start=START, blank=()):
    """``blank``: (row, column) cells left empty, or a column name for all of it."""
    path = tmp_path / "campaign.xlsx"
    Workbook.create(
        path,
        template=None,
        template_args={},
        input_specs=[InputSpec(n, *b) for n, b in BOX.items()],
        criterion="custom",
        measurement_error=0.05,
        seed=0,
        response_name="y",
        responses=[ResponseSpec("y", 0.05), ResponseSpec("visc", 0.5)],
        param_initial_guess=GUESS,
    )
    wb = Workbook.open(path)
    wb.append_runs(0, [{"A": float(a), "B": float(b)} for a, b in start])
    sheet = wb._wb["runs"]
    header = [c.value for c in sheet[1]]
    for i, row in enumerate(sheet.iter_rows(min_row=2)):
        d = {n: row[header.index(n)].value for n in BOX}
        for name, value in _truth(d).items():
            if name not in blank and (i, name) not in blank:
                row[header.index(name)].value = value
    wb.save()
    return path


def _round(path, **kwargs):
    return model_based_optimize_round(path, experiment=_Model(), seed=0, **kwargs)


def test_without_constraints_the_corner_wins(tmp_path):
    r = _round(_campaign(tmp_path))
    assert r.next_designs[0]["A"] > 9.5
    assert r.next_designs[0]["B"] > 9.5


def test_limits_on_the_settings_hold_in_the_batch(tmp_path):
    r = _round(_campaign(tmp_path), batch_size=3, constraints=Limit("3*A + 12*B", upper=50))
    cost = [3 * d["A"] + 12 * d["B"] for d in r.next_designs]
    assert max(cost) <= 50 * (1 + 1e-6)
    # y = A + B: A is four times cheaper, so A = 10 and B = 20/12.
    assert r.next_designs[0]["A"] > 9.0


def test_not_together_proposes_exact_zeros(tmp_path):
    r = _round(_campaign(tmp_path), batch_size=4, constraints=[NotTogether("A", "B")])
    assert all(d["A"] == 0.0 or d["B"] == 0.0 for d in r.next_designs)
    assert max(r.next_designs[0].values()) > 9.5


def test_a_response_limit_uses_the_fitted_model(tmp_path):
    r = _round(_campaign(tmp_path), constraints=ResponseLimit("visc", lower=60))
    pick = r.next_designs[0]
    assert 4.5 < pick["A"] <= 5.0 + 0.02
    assert pick["B"] > 9.5
    # visc's own parameters come from its column: y alone says nothing about them.
    assert r.parameters["v0"] == pytest.approx(100.0, abs=0.01)
    assert r.parameters["c"] == pytest.approx(8.0, abs=0.01)
    # (8, 9) has the largest y, but a viscosity of 36.
    assert (r.incumbent_x["A"], r.incumbent_x["B"]) == (2.0, 8.0)


def test_confidence_keeps_away_from_the_limit(tmp_path):
    grid = [(a, 10.0) for a in np.linspace(4.5, 5.2, 141)]
    limit = {"response": "visc", "lower": 60}
    plain = _round(_campaign(tmp_path), candidates=grid, constraints=ResponseLimit(**limit))
    sure = _round(
        _campaign(tmp_path),
        candidates=grid,
        constraints=ResponseLimit(**limit, confidence=0.99),
    )
    a = np.array([[1.0, -x] for x, _ in START]) / 0.5
    x = np.array([1.0, -sure.next_designs[0]["A"]])
    se = float(np.sqrt(x @ np.linalg.inv(a.T @ a) @ x))
    assert plain.next_designs[0]["A"] == pytest.approx(5.0, abs=0.006)
    # 8 A = 40 - 2.326 se, on a grid of 0.005
    assert sure.next_designs[0]["A"] == pytest.approx(5.0 - 2.3263 * se / 8.0, abs=0.006)


def test_a_partly_measured_column_is_used_where_it_is_filled_in(tmp_path):
    path = _campaign(tmp_path, blank={(0, "visc"), (2, "visc")})
    r = _round(path, constraints=ResponseLimit("visc", lower=60))
    assert r.parameters["c"] == pytest.approx(8.0, abs=0.01)
    assert r.next_designs[0]["A"] <= 5.02
    # Run 3 has no measured viscosity; the model says 84.
    assert (r.incumbent_x["A"], r.incumbent_x["B"]) == (2.0, 8.0)


def test_no_run_meets_the_limit_yet(tmp_path):
    path = _campaign(tmp_path, start=[(7, 1), (9, 2), (8, 8), (10, 5), (6, 0)])
    r = _round(path, constraints=ResponseLimit("visc", lower=60))
    assert r.incumbent_x is None and r.incumbent_y is None
    assert r.next_designs[0]["A"] <= 5.02
    assert r.next_designs[0]["B"] > 9.5


def test_a_batch_limit_covers_the_new_runs(tmp_path):
    r = _round(_campaign(tmp_path), batch_size=4, constraints=Limit("A", upper=8, over="batch"))
    total = sum(d["A"] for d in r.next_designs)
    assert len(r.next_designs) == 4
    assert 7.0 < total <= 8.0 * (1 + 1e-6)


def test_supplied_candidates_are_filtered_and_the_batch_shortened(tmp_path):
    grid = [{"A": a, "B": 1.0} for a in (1.0, 2.0, 9.0)]
    with pytest.warns(UserWarning, match="shortened"):
        r = _round(
            _campaign(tmp_path), batch_size=3, candidates=grid, constraints=Limit("A", upper=5)
        )
    assert sorted(d["A"] for d in r.next_designs) == [1.0, 2.0]
    with pytest.raises(ValueError, match="none of the 3 candidates"):
        _round(_campaign(tmp_path), candidates=grid, constraints=Limit("A", upper=0.5))


def test_several_objectives(tmp_path):
    r = _round(
        _campaign(tmp_path),
        batch_size=3,
        objectives={"y": "maximize", "visc": "maximize"},
        constraints=[ResponseLimit("visc", lower=60), Limit("B", upper=6)],
    )
    assert all(d["A"] <= 5.02 and d["B"] <= 6 for d in r.next_designs)
    assert all(p["visc"] >= 60 for p in r.pareto_front)
    assert min(p["visc"] for p in r.predicted_front) >= 60 - 1e-3


def test_a_limited_response_that_is_not_an_objective(tmp_path):
    path = _campaign(tmp_path)
    wb = Workbook.open(path)
    sheet = wb._wb["runs"]
    header = [c.value for c in sheet[1]]
    sheet.cell(1, len(header) + 1).value = "z"
    for row in range(2, sheet.max_row + 1):
        a, b = (sheet.cell(row, header.index(n) + 1).value for n in "AB")
        sheet.cell(row, len(header) + 1).value = b - a
    wb.save()
    r = model_based_optimize_round(
        path,
        experiment=_Model(with_z=True),
        seed=0,
        batch_size=4,
        objectives={"y": "maximize", "z": "minimize"},
        constraints=ResponseLimit("visc", lower=60),
    )
    assert all(d["A"] <= 5.02 for d in r.next_designs)
    assert r.parameters["c"] == pytest.approx(8.0, abs=0.01)
    assert set(r.predicted_front[0]) == {"A", "B", "y", "z", "y_se", "z_se"}


def test_failed_runs_are_avoided_and_left_out_of_the_fit(tmp_path):
    pytest.importorskip("sklearn")
    # y wants the corner (10, 10), where three runs failed.
    start = [*START, (10, 10), (9, 10), (10, 9)]
    path = _campaign(tmp_path, start=start, blank={(7, "y"), (8, "y"), (9, "y")})
    r = _round(path, infeasible_runs=[8, 9, 10])
    assert r.n_completed == 7
    assert r.feasibility[0] > 0.3
    pick = r.next_designs[0]
    assert min(np.hypot(pick["A"] - a, pick["B"] - b) for a, b in start[7:]) > 0.5


def test_mistakes_are_named(tmp_path):
    path = _campaign(tmp_path)
    with pytest.raises(ValueError, match="unknown response 'viscosity'"):
        _round(path, constraints=ResponseLimit("viscosity", lower=60))
    with pytest.raises(ValueError, match=r"satisfies these together|satisfies the constraint"):
        _round(path, constraints=ResponseLimit("visc", lower=200))
    assert len(Workbook.open(path).all_runs()) == len(START)
