"""Descriptors for categorical factors, and not proposing a finished run again.

The failures worth guarding against are quiet ones: a descriptor table that does
not line up with the levels, levels the surrogate cannot tell apart, descriptors
that are useless and drag the search below plain one-hot, and a finite candidate
pool on which the optimizer keeps asking for the run it already has.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt.doe.optimize import _InputEncoder, optimize_round
from discopt.doe.workbook import InputSpec, Workbook

pytest.importorskip("openpyxl")

LEVELS = ["A", "B", "C", "D"]
TABLE = {"A": [1.0, 10.0], "B": [2.0, 30.0], "C": [3.0, 20.0], "D": [4.0, 40.0]}


def _encoder(table, levels=None, **kwargs):
    categorical = None if levels is None else {"cat": levels}
    return _InputEncoder(["cat"], categorical, True, {"cat": table}, **kwargs)


def _features(table, levels=None, **kwargs):
    encoder = _encoder(table, levels, **kwargs)
    rows = [{"cat": level} for level in encoder.categorical["cat"]]
    return encoder.fit(rows).encode(rows)


def _mean_sq_distance(F):
    return float(np.mean(np.sum((F[:, None] - F[None]) ** 2, axis=-1)))


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def test_similar_levels_are_closer_and_every_level_keeps_its_own_column() -> None:
    F = _features({"A": [0.0], "B": [1.0], "C": [10.0]})
    assert F.shape == (3, 4)  # one descriptor + three indicators
    np.testing.assert_array_equal(F[:, 1:], np.eye(3))
    assert np.linalg.norm(F[0] - F[1]) < np.linalg.norm(F[0] - F[2])


def test_without_level_effects_only_descriptors_remain() -> None:
    F = _features(TABLE, level_effects=False)
    assert F.shape == (4, 2)
    np.testing.assert_allclose(F.mean(axis=0), 0.0, atol=1e-12)


def test_the_number_and_units_of_descriptors_do_not_change_a_factors_weight() -> None:
    rng = np.random.default_rng(0)
    few = {level: rng.normal(size=1) for level in LEVELS}
    many = {level: rng.normal(size=12) * 1e4 for level in LEVELS}
    d_few = _mean_sq_distance(_features(few, level_effects=False))
    d_many = _mean_sq_distance(_features(many, level_effects=False))
    assert d_few == pytest.approx(2.0)
    assert d_many == pytest.approx(2.0)


def test_rows_follow_the_levels_not_the_table_order() -> None:
    shuffled = {k: TABLE[k] for k in ("C", "A", "D", "B")}
    np.testing.assert_allclose(_features(shuffled, LEVELS), _features(TABLE, LEVELS))


def test_named_descriptors_match_positional_whatever_their_order() -> None:
    named = {
        "A": {"x": 1.0, "y": 10.0},
        "B": {"y": 30.0, "x": 2.0},
        "C": {"x": 3.0, "y": 20.0},
        "D": {"y": 40.0, "x": 4.0},
    }
    np.testing.assert_allclose(_features(named), _features(TABLE))


def test_a_constant_descriptor_is_ignored() -> None:
    table = {k: [*v, 7.0] for k, v in TABLE.items()}
    np.testing.assert_allclose(_features(table), _features(TABLE))
    # Nothing but constants leaves plain one-hot, not a division by zero.
    np.testing.assert_array_equal(_features({k: [7.0] for k in LEVELS}), np.eye(4))


def test_numeric_levels_survive_excel_turning_5_into_5_point_0() -> None:
    encoder = _encoder({5: [1.0], 10: [2.0]}).fit([{"cat": 5}])
    np.testing.assert_array_equal(encoder.encode([{"cat": 5}]), encoder.encode([{"cat": 5.0}]))


@pytest.mark.parametrize(
    ("table", "match"),
    [
        ({"A": [1.0], "B": [2.0], "C": [3.0]}, "missing \\['D'\\]"),
        ({**TABLE, "E": [5.0, 1.0]}, "not a level \\['E'\\]"),
        ({**TABLE, "D": [4.0]}, "same number of descriptors"),
        ({**TABLE, "D": [4.0, float("nan")]}, "missing or non-finite"),
        ({**TABLE, "D": {"x": 4.0, "y": 1.0}}, "all as mappings or all as sequences"),
        ({k: {"x": 1.0} if k != "D" else {"z": 1.0} for k in LEVELS}, "same descriptors"),
    ],
)
def test_a_table_that_does_not_fit_the_levels_is_refused(table, match) -> None:
    with pytest.raises(ValueError, match=match):
        _encoder(table, LEVELS)


def test_indistinguishable_levels_need_level_effects() -> None:
    """Otherwise the GP reads them as replicates and calls their gap noise."""
    table = {**TABLE, "D": TABLE["C"]}
    assert _features(table).shape == (4, 6)
    with pytest.raises(ValueError, match="identical descriptors"):
        _encoder(table, level_effects=False)


def test_descriptors_for_an_unknown_factor_are_refused() -> None:
    with pytest.raises(ValueError, match="are not inputs"):
        _InputEncoder(["x"], None, True, {"cat": TABLE})


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


class _NearestSurrogate:
    """Predicts the nearest run's response: enough to drive a round without sklearn."""

    _is_discopt_surrogate = True

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict(self, X):
        d = np.linalg.norm(X[:, None] - self.X[None], axis=-1)
        return self.y[np.argmin(d, axis=1)], np.ones(len(X))


def _workbook(tmp_path, inputs):
    path = tmp_path / "w.xlsx"
    Workbook.create(
        path,
        template=None,
        template_args={},
        input_specs=[InputSpec(n, 0.0, 1.0) for n in inputs],
        criterion="custom",
        measurement_error=0.1,
        seed=0,
        response_name="y",
    )
    return Workbook.open(path)


def _record(wb, designs, values):
    """Append runs with their responses (None leaves a run pending)."""
    ids = wb.append_runs(wb.next_batch_index(), designs)
    _measure(wb, ids, values)
    return ids


def _measure(wb, ids, values):
    sheet = wb._wb["runs"]
    column = [c.value for c in sheet[1]].index("y") + 1
    by_id = dict(zip(ids, values))
    for row in sheet.iter_rows(min_row=2):
        if row[0].value in by_id:
            sheet.cell(row=row[0].row, column=column, value=by_id[row[0].value])
    wb.save()


def _round(wb, **kwargs):
    kwargs.setdefault("surrogate", _NearestSurrogate())
    return optimize_round(wb, acquisition="steepest_ascent", seed=0, **kwargs)


def test_a_finished_failed_or_pending_run_is_not_proposed_again(tmp_path) -> None:
    pytest.importorskip("sklearn")  # the failed run trains a classifier
    wb = _workbook(tmp_path, ["cat"])
    ids = _record(wb, [{"cat": c} for c in "ABC"], [9.0, None, 1.0])
    result = _round(wb, categorical={"cat": LEVELS}, infeasible_runs=[ids[2]])
    assert result.next_designs == [{"cat": "D"}]


def test_repeats_are_available_on_request(tmp_path) -> None:
    wb = _workbook(tmp_path, ["cat"])
    _record(wb, [{"cat": "A"}, {"cat": "B"}], [9.0, 1.0])
    kwargs = {"categorical": {"cat": ["A", "B"]}}
    assert _round(wb, allow_repeats=True, **kwargs).next_designs == [{"cat": "A"}]


def test_a_batch_shortens_then_stops_when_the_pool_runs_out(tmp_path) -> None:
    wb = _workbook(tmp_path, ["cat"])
    _record(wb, [{"cat": "A"}, {"cat": "B"}], [9.0, 1.0])
    with pytest.warns(UserWarning, match="only 2 candidate"):
        result = _round(wb, batch_size=5, categorical={"cat": LEVELS})
    assert sorted(d["cat"] for d in result.next_designs) == ["C", "D"]
    with pytest.raises(ValueError, match="already in the workbook"):
        _round(wb, categorical={"cat": LEVELS})


def test_explicit_continuous_candidates_are_matched_after_an_excel_round_trip(tmp_path) -> None:
    wb = _workbook(tmp_path, ["x", "cat"])
    grid = [{"x": x, "cat": c} for x in (0.1 + 0.2, 1.0 / 3.0) for c in "AB"]
    _record(wb, grid[:3], [1.0, 2.0, 3.0])
    reopened = Workbook.open(wb.path)
    result = _round(reopened, candidates=grid, categorical={"cat": ["A", "B"]})
    assert result.next_designs == [grid[3]]


def test_a_batch_never_repeats_itself_when_every_candidate_looks_infeasible(
    tmp_path, monkeypatch
) -> None:
    """All scores at -inf used to send argmax back to the first row each time."""
    from discopt.doe import optimize

    monkeypatch.setattr(
        optimize, "_feasibility_probability", lambda X, Xf, cand, seed: np.zeros(len(cand))
    )
    wb = _workbook(tmp_path, ["cat"])
    ids = _record(wb, [{"cat": "A"}, {"cat": "B"}], [9.0, None])
    result = _round(wb, batch_size=2, categorical={"cat": LEVELS}, infeasible_runs=[ids[1]])
    assert sorted(d["cat"] for d in result.next_designs) == ["C", "D"]


def test_descriptors_point_the_first_round_at_the_right_untried_level(tmp_path) -> None:
    """One-hot cannot rank levels nobody has tried; descriptors can."""
    pytest.importorskip("sklearn")
    levels = [f"L{i}" for i in (3, 0, 6, 1, 5, 2, 4, 7)]  # order carries no hint
    table = {level: [float(level[1:])] for level in levels}
    wb = _workbook(tmp_path, ["cat"])
    tried = ["L0", "L1", "L2", "L3", "L4"]
    _record(wb, [{"cat": c} for c in tried], [float(c[1:]) for c in tried])
    result = _round(wb, surrogate="gp", descriptors={"cat": table})
    assert result.next_designs[0]["cat"] in {"L5", "L6", "L7"}
    assert result.incumbent_x == {"cat": "L4"}


@pytest.mark.slow
def test_descriptors_help_when_good_and_do_no_great_harm_when_useless(tmp_path) -> None:
    """Runs to the optimum of a 10x10 slope: informative < one-hot, random not much worse."""
    pytest.importorskip("sklearn")
    n = 10
    names = [f"{i}" for i in range(n)]
    levels = {f: [f"{f}{i}" for i in names] for f in "ab"}

    def runs_to_optimum(seed, table):
        rng = np.random.default_rng(seed)
        where = tmp_path / f"{seed}-{len(list(tmp_path.iterdir()))}"
        where.mkdir()
        wb = _workbook(where, ["a", "b"])
        start = [divmod(int(i), n) for i in rng.choice(n * n, 4, replace=False)]
        designs = [{"a": f"a{i}", "b": f"b{j}"} for i, j in start]
        count, new_run_ids = 0, []
        while True:
            values = [float(int(d["a"][1:]) + int(d["b"][1:])) for d in designs]
            if count == 0:
                _record(wb, designs, values)
            else:
                _measure(wb, new_run_ids, values)
            count += len(designs)
            if min(values) == 0.0:
                return count
            descriptors = None
            if table is not None:
                descriptors = {f: {f"{f}{i}": [table[int(i)]] for i in names} for f in "ab"}
            result = optimize_round(
                wb, criterion="minimize", seed=seed, categorical=levels, descriptors=descriptors
            )
            designs, new_run_ids = result.next_designs, result.new_run_ids

    useless = np.random.default_rng(99).permutation(n).astype(float)
    seeds = range(5)
    onehot = np.mean([runs_to_optimum(s, None) for s in seeds])
    good = np.mean([runs_to_optimum(s, np.arange(n, dtype=float)) for s in seeds])
    bad = np.mean([runs_to_optimum(s, useless) for s in seeds])
    assert good < 0.75 * onehot
    assert bad < 2.0 * onehot
