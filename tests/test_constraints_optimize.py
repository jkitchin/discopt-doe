"""Limits on measured outcomes and batch totals in ``optimize_round`` (issue #97)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("openpyxl")

from discopt.doe import Limit, NotTogether, ResponseLimit, optimize_round  # noqa: E402
from discopt.doe.workbook import InputSpec, ResponseSpec, Workbook  # noqa: E402

BOX = {"A": (0.0, 10.0), "B": (0.0, 10.0)}
LIMIT = ResponseLimit("visc", lower=40.0)
START = [(1, 1), (9, 2), (2, 8), (8, 9), (5, 5), (0, 4), (4, 0)]


def _truth(d):
    # Largest y with visc >= 40 is 12.5, at A = 2.5, B = 10; without it, 20.
    return {"y": d["A"] + d["B"], "visc": 100.0 - 8.0 * d["A"] - 4.0 * d["B"]}


def _campaign(tmp_path, start=START, blank=()):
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
    )
    wb = Workbook.open(path)
    wb.append_runs(0, [{"A": float(a), "B": float(b)} for a, b in start])
    wb.save()
    _measure(path, blank)
    return path


def _measure(path, blank=()):
    wb = Workbook.open(path)
    sheet = wb._wb["runs"]
    header = [c.value for c in sheet[1]]
    for row in sheet.iter_rows(min_row=2):
        d = {n: row[header.index(n)].value for n in BOX}
        for name, value in _truth(d).items():
            if name not in blank:
                row[header.index(name)].value = value
    wb.save()


def test_the_limit_keeps_the_search_where_it_is_met(tmp_path):
    path = _campaign(tmp_path)
    for k in range(4):
        res = optimize_round(path, constraints=LIMIT, n_candidates=512, seed=k)
        _measure(path)
    best = optimize_round(path, constraints=LIMIT, n_candidates=512, seed=9)
    assert _truth(best.incumbent_x)["visc"] >= 40
    assert 11.0 < best.incumbent_y <= 12.5 + 1e-6
    assert len(res.limit_probability) == 1 and 0 < res.limit_probability[0] <= 1


def test_confidence_is_a_floor_on_the_probability(tmp_path):
    path = _campaign(tmp_path)
    safe = ResponseLimit("visc", lower=40.0, confidence=0.95)
    res = optimize_round(path, constraints=safe, batch_size=4, n_candidates=512, seed=0)
    assert min(res.limit_probability) >= 0.95
    # Signed scores are screened, not multiplied.
    res = optimize_round(
        path,
        constraints=safe,
        batch_size=2,
        acquisition="confidence_bound",
        n_candidates=512,
        seed=0,
    )
    assert min(res.limit_probability) >= 0.95


def test_no_run_met_the_limit_yet(tmp_path):
    path = _campaign(tmp_path, [(9, 9), (8, 6), (9, 5), (7, 9), (6, 7)])
    res = optimize_round(path, constraints=LIMIT, batch_size=3, n_candidates=512, seed=0)
    assert res.incumbent_x is None and res.incumbent_y is None
    first = res.next_designs[0]
    assert _truth(first)["visc"] >= 40
    points = np.array([[d["A"], d["B"]] for d in res.next_designs])
    gaps = [np.linalg.norm(points[i] - points[j]) for i in range(3) for j in range(i)]
    assert min(gaps) > 0.5


def test_confidence_no_candidate_reaches(tmp_path):
    path = _campaign(tmp_path)
    impossible = ResponseLimit("visc", lower=500.0, confidence=0.99)
    with pytest.warns(UserWarning, match="requested confidence"):
        res = optimize_round(path, constraints=impossible, n_candidates=128, seed=0)
    assert len(res.next_designs) == 1


def test_column_errors(tmp_path):
    path = _campaign(tmp_path, blank=["visc"])
    with pytest.raises(ValueError, match="no run has a measured 'visc'"):
        optimize_round(path, constraints=LIMIT)
    with pytest.raises(ValueError, match="'gloss', which is not a column"):
        optimize_round(path, constraints=ResponseLimit("gloss", upper=1))


def test_runs_without_the_response_still_teach_the_limit(tmp_path):
    path = _campaign(tmp_path)
    wb = Workbook.open(path)
    sheet = wb._wb["runs"]
    header = [c.value for c in sheet[1]]
    sheet.cell(row=2, column=header.index("y") + 1).value = None
    wb.save()
    res = optimize_round(path, constraints=LIMIT, n_candidates=128, seed=0)
    assert res.n_completed == len(START) - 1


def test_several_objectives(tmp_path):
    path = _campaign(tmp_path)
    kwargs = dict(objectives={"y": "maximize", "A": "minimize"}, n_candidates=256, seed=0)
    res = optimize_round(path, constraints=LIMIT, batch_size=2, **kwargs)
    assert res.pareto_front and all(_truth(r)["visc"] >= 40 for r in res.pareto_front)
    assert len(res.scalarization_weights) == 2


def test_batch_limit_over_a_sampled_pool(tmp_path):
    path = _campaign(tmp_path)
    stock = Limit("A + B", upper=12, over="batch")
    res = optimize_round(path, constraints=[stock, LIMIT], batch_size=3, n_candidates=512, seed=0)
    assert len(res.next_designs) == 3
    assert sum(d["A"] + d["B"] for d in res.next_designs) <= 12 * (1 + 1e-5)


def test_batch_limit_over_supplied_candidates(tmp_path):
    path = _campaign(tmp_path)
    pool = [{"A": a, "B": 0.5} for a in (3.0, 6.0, 7.0)]
    stock = Limit("A", upper=10, over="batch")
    # No even split (5 each) uses two of them, but 7 + 3 or 6 + 3 fits.
    res = optimize_round(path, candidates=pool, constraints=stock, batch_size=2, seed=0)
    assert sum(d["A"] for d in res.next_designs) <= 10
    assert len(res.next_designs) == 2
    with pytest.warns(UserWarning, match="fits the batch limits"):
        res = optimize_round(
            path,
            candidates=[{"A": 6.0, "B": 1.5}, {"A": 7.0, "B": 1.5}],
            constraints=[stock, NotTogether("A", "B", tol=9.0)],
            batch_size=2,
            seed=0,
        )
    assert len(res.next_designs) <= 1


def test_nothing_changes_without_constraints(tmp_path):
    a = optimize_round(_campaign(tmp_path), n_candidates=128, seed=3)
    b = optimize_round(_campaign(tmp_path), n_candidates=128, seed=3, constraints=[])
    assert a.next_designs == b.next_designs
    assert a.limit_probability is None


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*noise.*")
        warnings.filterwarnings("ignore", category=FutureWarning)
        yield


def test_a_run_that_breaks_a_limit_on_the_settings_is_no_incumbent(tmp_path):
    # (8, 9) has the largest y; of the runs with A + B <= 9 the best is y = 8 at (4, 4).
    path = _campaign(tmp_path, start=[(1, 1), (8, 9), (4, 4), (0, 4), (4, 0), (9, 2)])
    r = optimize_round(path, constraints=Limit("A + B", upper=9), seed=0)
    assert (r.incumbent_x, r.incumbent_y) == ({"A": 4.0, "B": 4.0}, 8.0)
    pick = r.next_designs[0]
    assert 8.0 < pick["A"] + pick["B"] <= 9.0 + 1e-5


@pytest.mark.parametrize("criterion", ["maximize", "minimize"])
def test_no_earlier_run_satisfies_the_limit(tmp_path, criterion):
    path = _campaign(tmp_path, start=[(9, 2), (8, 9), (5, 5), (10, 6), (6, 8)])
    r = optimize_round(path, criterion=criterion, constraints=Limit("A + B", upper=9), seed=0)
    assert r.incumbent_x is None
    pick = r.next_designs[0]
    assert pick["A"] + pick["B"] <= 9.0 + 1e-5


def test_the_limited_response_is_modelled_like_the_objective(tmp_path, monkeypatch):
    import discopt.doe.optimize as module

    made = []
    build = module.coerce_surrogate
    monkeypatch.setattr(
        module, "coerce_surrogate", lambda *a, **k: made.append(build(*a, **k)) or made[-1]
    )
    optimize_round(_campaign(tmp_path), constraints=LIMIT, n_candidates=32, seed=0)
    assert len(made) >= 2
    # Both see the encoder's standardized inputs, so neither rescales them again.
    assert not any(s.relative_length_scales for s in made)


@pytest.mark.parametrize("seed", range(4))
def test_no_run_is_proposed_that_probably_breaks_the_limit(tmp_path, seed):
    # Expected improvement times P(limit met) alone prefers a large improvement
    # with a small chance of being allowed.
    path = _campaign(tmp_path)
    for k in range(3):
        res = optimize_round(path, constraints=LIMIT, batch_size=2, n_candidates=512, seed=seed + k)
        assert min(res.limit_probability) >= 0.5
        _measure(path)
