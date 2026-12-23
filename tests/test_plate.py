"""Well-plate layouts and the position-adjusted analysis."""

from __future__ import annotations

import csv
import warnings
from collections import Counter

import numpy as np
import pytest

from discopt.doe import (
    anova_report,
    blocked_factorial_design,
    candidate_exchange_design,
    full_factorial_design,
    plate_analysis,
    plate_layout,
    split_plot_anova,
    z_prime,
)
from discopt.doe.plate import PlateLayout, _balance, _expand_wells

EIGHT = [{"trt": t} for t in "abcdefgh"]


def _field(layout: PlateLayout, edge: float = -1.5, slope: float = 1.0) -> np.ndarray:
    """Row effects, a column gradient and a plate offset, additive by construction."""
    out = []
    for r in layout.rows:
        p, i, j = layout._index(r)
        end = i in (0, layout.shape[0] - 1)
        out.append(edge * end + slope * j / (layout.shape[1] - 1) + 0.7 * p)
    return np.array(out)


def _with(layout: PlateLayout, y, name: str = "y") -> PlateLayout:
    values: dict[int, dict[str, float]] = {p: {} for p in range(1, layout.n_plates + 1)}
    for r, v in zip(layout.rows, y):
        values[r["plate"]][r["well"]] = float(v)
    return layout.with_response(values, name)


# ---------------------------------------------------------------- wells


def test_well_names():
    shape = (8, 12)
    assert _expand_wells("A1:B2", shape) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert _expand_wells("H", shape) == [(7, c) for c in range(12)]
    assert _expand_wells("12", shape) == [(r, 11) for r in range(8)]
    assert _expand_wells("a01, A1", shape) == [(0, 0)]
    assert len(_expand_wells("edge", shape)) == 36
    assert len(_expand_wells("edge", (16, 24))) == 76
    assert _expand_wells("AF48", (32, 48)) == [(31, 47)]
    for bad in ("I1", "A13", "A0", "?"):
        with pytest.raises(ValueError):
            _expand_wells(bad, shape)


# ---------------------------------------------------------------- layout


@pytest.mark.parametrize("wells", [96, 384])
@pytest.mark.parametrize("balance", [True, False])
def test_every_run_is_placed_once(wells, balance):
    runs = [{"a": i % 7, "b": i / 10} for i in range(130)]
    lay = plate_layout(
        runs, wells=wells, replicates=2, controls={"blank": 5, "ref": ["C3"]},
        exclude="A", balance=balance, seed=3,
    )  # fmt: skip
    samples = [r for r in lay.rows if r["role"] == "sample"]
    assert Counter(r["run"] for r in samples) == dict.fromkeys(range(130), 2)
    assert all({k: r[k] for k in ("a", "b")} == runs[r["run"]] for r in samples)
    assert len({(r["plate"], r["well"]) for r in lay.rows}) == len(lay.rows)
    assert not any(r["row"] == "A" for r in lay.rows)
    for p in range(1, lay.n_plates + 1):
        here = Counter(r["role"] for r in lay.rows if r["plate"] == p)
        assert (here["blank"], here["ref"]) == (5, 1)
    assert all(r["well"] == "C3" for r in lay.rows if r["role"] == "ref")
    used = len(lay.rows) + len(lay.empty_wells) + lay.n_plates * len(lay.excluded)
    assert used == lay.n_plates * wells


def test_empty_wells_go_to_the_edge_first():
    lay = plate_layout(EIGHT, replicates=8, seed=0)  # 64 runs, 60 interior wells
    edge = {f"{chr(65 + r)}{c + 1}" for r, c in _expand_wells("edge", (8, 12))}
    assert sum(r["well"] in edge for r in lay.rows) == 4
    assert all(w in edge for _, w in lay.empty_wells)


def test_replicates_are_spread_evenly():
    """12 replicates of 8 conditions: once per column, and 1 or 2 per row, is the optimum."""
    lay = plate_layout(EIGHT, replicates=12, seed=1)
    rows = Counter((r["condition"], r["row"]) for r in lay.rows)
    assert set(rows.values()) <= {1, 2}
    columns = Counter((r["condition"], r["column"]) for r in lay.rows)
    assert np.mean(np.array(list(columns.values())) == 1) > 0.9
    rand = plate_layout(EIGHT, replicates=12, balance=False, seed=1)
    assert lay.efficiency() > 0.97 > rand.efficiency()
    assert lay.position_r2()["trt"] < 0.03


def test_unreplicated_factors_are_decorrelated_from_position():
    runs = full_factorial_design({"a": range(8), "b": range(6), "c": ["x", "y"]}, seed=0)
    lay = plate_layout(runs, seed=0)
    assert lay.factors == ("a", "b", "c")
    assert max(lay.position_r2().values()) < 0.01
    assert lay.efficiency() is None


def test_efficiency_matches_the_variance_of_the_fit():
    lay = plate_layout(EIGHT, replicates=12, balance=False, seed=5)
    fit = plate_analysis(_with(lay, np.random.default_rng(0).normal(size=96)))
    var = np.mean(
        [
            (fit.difference(a, b)["se"] / fit.sigma) ** 2
            for a in range(1, 9)
            for b in range(1, a)
        ]
    )  # fmt: skip
    assert lay.efficiency() == pytest.approx((2 / 12) / var)


def test_several_plates_share_the_conditions():
    lay = plate_layout(EIGHT, replicates=24, n_plates=3, controls={"blank": 4}, seed=2)
    counts = Counter((r["plate"], r["condition"]) for r in lay.rows if r["role"] == "sample")
    assert set(counts.values()) == {8}
    one_each = plate_layout([{"a": i} for i in range(90)], replicates=4, n_plates=4, seed=0)
    per = Counter((r["plate"], r["condition"]) for r in one_each.rows)
    assert set(per.values()) == {1}
    # A condition does not sit in the same column on every plate.
    columns: dict[int, set] = {}
    for r in one_each.rows:
        columns.setdefault(r["condition"], set()).add(r["column"])
    assert min(len(c) for c in columns.values()) >= 3


def test_balance_criterion_is_what_it_says():
    """The incremental swap updates agree with the criterion computed from scratch."""
    rng = np.random.default_rng(0)
    t = np.repeat(np.arange(6), 8)
    w = rng.random(6)
    F = rng.normal(size=(48, 3))
    F -= F.mean(axis=0)
    r, c = np.divmod(np.arange(48), 8)
    order, score = _balance(t, w, F, [r, c], np.zeros(48, int), rng)
    assert sorted(order) == list(range(48))

    def direct(o):
        return sum(
            (np.sum(t[o][g == k][:, None] == np.arange(6), axis=0) ** 2 @ w
             + (F[o][g == k].sum(axis=0) ** 2).sum()) / np.sum(g == k)
            for g in (r, c) for k in np.unique(g)
        )  # fmt: skip

    assert score == pytest.approx(direct(order))
    for i in range(48):  # and no swap improves the result
        for j in range(i):
            o = order.copy()
            o[[i, j]] = o[[j, i]]
            assert direct(o) > score - 1e-8


def test_design_inputs():
    runs = [{"a": 0.0}, {"a": 1.0}]
    ex = candidate_exchange_design(
        runs, 12, basis=lambda r: np.array([1.0, r["a"]]), criterion="D", seed=0
    )
    lay = plate_layout(ex, wells=24, seed=0)
    assert Counter(r["a"] for r in lay.rows) == {0.0: 6, 1.0: 6}
    assert {r["condition"] for r in lay.rows} == {1, 2}
    assert len({r["condition"] for r in plate_layout([{"a": 0.1 + 0.2}, {"a": 0.3}]).rows}) == 1
    # numpy values become plain ones, so the layout can be saved
    assert type(plate_layout([{"a": np.float64(1)}]).rows[0]["a"]) is float


def test_plate_by_and_blocks():
    runs = full_factorial_design({"T": [30, 37], "dose": range(6)}, replicates=8, seed=0)
    lay = plate_layout(runs, plate_by="T", n_plates=4, seed=0)
    per_plate = {p: {r["T"] for r in lay.rows if r["plate"] == p} for p in range(1, 5)}
    assert all(len(s) == 1 for s in per_plate.values())
    assert Counter(s.pop() for s in per_plate.values()) == {30: 2, 37: 2}
    with pytest.warns(UserWarning, match="one plate at some settings"):
        plate_layout(runs, plate_by="T", seed=0)
    blocked = blocked_factorial_design(
        {f: (-1, 1) for f in "ABCD"}, n_blocks=2, replicates=1, seed=0
    )
    with pytest.warns(UserWarning, match="plate_by='block'"):
        plate_layout(blocked, wells=24, seed=0)
    lay = plate_layout(blocked, wells=24, plate_by="block", seed=0)
    assert lay.n_plates == 2
    assert all(len({r["block"] for r in lay.rows if r["plate"] == p}) == 1 for p in (1, 2))


def test_layout_errors():
    with pytest.raises(ValueError, match="wells must be one of"):
        plate_layout(EIGHT, wells=100)
    with pytest.raises(ValueError, match="need at least 2 plates"):
        plate_layout(EIGHT, replicates=13, n_plates=1)
    with pytest.raises(ValueError, match="used by the plate layout"):
        plate_layout([{"column": 1}])
    with pytest.raises(ValueError, match="is excluded"):
        plate_layout(EIGHT, controls={"blank": ["A1"]}, exclude="edge")
    with pytest.raises(ValueError, match="is given to"):
        plate_layout(EIGHT, controls={"x": ["A1"], "y": "1"})
    with pytest.raises(ValueError, match="no well for the samples"):
        plate_layout(EIGHT, controls={"blank": 96})
    with pytest.raises(ValueError, match="leaves plates without samples"):
        plate_layout(EIGHT, n_plates=9)
    with pytest.raises(TypeError, match="mapping"):
        plate_layout(np.ones((3, 2)))
    with pytest.raises(ValueError, match="not in the design"):
        plate_layout(EIGHT, plate_by="T")


# ---------------------------------------------------------------- in and out


def test_readings_and_files(tmp_path):
    lay = plate_layout(EIGHT, wells=24, replicates=2, controls={"blank": 2}, seed=0)
    grid = np.arange(24.0).reshape(4, 6)
    got = lay.with_response(grid, "od")
    assert all(r["od"] == grid[lay._index(r)[1:]] for r in got.rows)
    assert "od" not in lay.rows[0]
    grid[lay._index(lay.rows[0])[1:]] = np.nan
    assert lay.with_response(grid).rows[0]["y"] is None
    with pytest.raises(ValueError, match="expected shape"):
        lay.with_response(np.ones((8, 12)))
    with pytest.raises(ValueError, match="plates 1 to 1"):
        lay.with_response(np.ones((2, 4, 6)))
    with pytest.raises(ValueError, match="already a column"):
        lay.with_response(grid, "trt")

    got.save(tmp_path / "plate.json")
    assert PlateLayout.load(tmp_path / "plate.json") == got
    got.to_csv(tmp_path / "plate.csv")
    with open(tmp_path / "plate.csv", newline="") as fh:
        table = list(csv.DictReader(fh))
    assert [r["well"] for r in table] == [r["well"] for r in lay.rows]

    text = lay.plate_map().splitlines()
    assert len(text) == 5 and text[1].startswith("A")
    assert sum(line.count("blank") for line in text) == 2
    assert (
        lay.grid("trt")[lay._index(lay.rows[0])[1]][lay._index(lay.rows[0])[2]]
        == (lay.rows[0]["trt"])
    )
    with pytest.raises(ValueError, match="plate must be"):
        lay.grid(plate=2)
    assert "1 plate(s) of 4 x 6" in lay.summary()


def test_worklist():
    runs = [{"A": 10.0, "B": 0.0}, {"A": 5.0, "B": 20.0}, {"A": 1.0, "B": 49.0}]
    lay = plate_layout(runs, wells=12, replicates=2, controls={"blank": 1}, seed=0)
    work = lay.worklist({"A": "stock 1", "B": "stock 2"}, fill="water", total=50, pad=True)
    assert Counter(w["source"] for w in work) == {"stock 1": 6, "stock 2": 4, "water": 4}
    totals: Counter = Counter()
    for w in work:
        totals[w["well"]] += w["volume"]
    assert len(totals) == 6 and all(v == pytest.approx(50) for v in totals.values())
    assert all(len(w["well"]) == 3 for w in work)
    with pytest.raises(ValueError, match="cannot be dispensed.*A 1 in plate 1"):
        lay.worklist(["A"], min_volume=2)
    with pytest.raises(ValueError, match="cannot be dispensed"):
        lay.worklist(["A", "B"], fill="water", total=20)
    with pytest.raises(ValueError, match="not factors"):
        lay.worklist(["C"])
    with pytest.raises(ValueError, match="total needs fill"):
        lay.worklist(["A"], total=5)


# ---------------------------------------------------------------- analysis


def test_additive_position_effects_are_removed_exactly():
    lay = plate_layout(EIGHT, replicates=22, n_plates=2, controls={"blank": 4}, seed=0)
    truth = {t: k**1.5 for k, t in enumerate("abcdefgh")}
    y = _field(lay) + [truth.get(r["trt"], 100.0) for r in lay.rows]
    fit = plate_analysis(_with(lay, y))
    assert fit.sigma < 1e-6 and fit.plates_removed
    for m in fit.means:
        d = fit.difference(m["label"], 1)["difference"]
        assert d == pytest.approx(truth[m["trt"]] - truth["a"], abs=1e-6)
        assert m["n"] == 22
    level: dict[str, set] = {}
    for r in fit.layout.rows:
        if r["role"] == "blank":
            assert r["y_corrected"] is None
        else:
            level.setdefault(r["trt"], set()).add(round(r["y_corrected"], 6))
    assert all(len(s) == 1 for s in level.values())


def test_matches_anova_report_without_position():
    lay = plate_layout(EIGHT, replicates=6, seed=0)
    y = np.random.default_rng(1).normal(size=48)
    data = _with(lay, y)
    fit = plate_analysis(data, position=())
    ref = anova_report(data.rows, "y", factors=["trt"])
    got = {e.source: e for e in fit.anova.rows}
    assert got["condition"].f == pytest.approx(ref.rows[0].f)
    assert got["condition"].p == pytest.approx(ref.rows[0].p)
    for m in fit.means:
        raw = [r["y"] for r in data.rows if r["trt"] == m["trt"]]
        assert m["mean"] == pytest.approx(np.mean(raw))


def test_plate_level_factor_matches_split_plot_anova():
    runs = [{"T": t, "x": x} for t in (0, 1) for x in (0, 1)]
    lay = plate_layout(runs, wells=24, replicates=24, plate_by="T", n_plates=6, seed=0)
    rng = np.random.default_rng(3)
    offset = rng.normal(size=6)
    y = [offset[r["plate"] - 1] + 0.4 * r["T"] + rng.normal() for r in lay.rows]
    data = _with(lay, y)
    fit = plate_analysis(data, position=())
    assert fit.plate_level_factors == ("T",)
    ref = split_plot_anova(
        data.rows,
        "y",
        whole_plot_factors=["T"],
        sub_plot_factors=["x"],
        whole_plot="plate",
        interactions=[("T", "x")],
    )
    want = {e.source: e for e in ref.rows}
    got = {e.source: e for e in fit.anova.rows}
    assert got["T"].p == pytest.approx(want["T"].p)
    assert got["Plate error"].df == 4
    assert got["condition"].p == pytest.approx(want["x"].p)
    assert got["condition x T"].p == pytest.approx(want["T:x"].p)
    assert [m["n_plates"] for m in fit.plate_means] == [3, 3]


def test_plate_level_factor_with_one_plate_each_is_not_tested():
    runs = [{"T": t, "x": x} for t in (0, 1) for x in range(4)]
    with pytest.warns(UserWarning, match="one plate at some settings"):
        lay = plate_layout(runs, wells=24, replicates=5, plate_by="T", seed=0)
    data = _with(lay, np.random.default_rng(0).normal(size=40))
    with pytest.warns(UserWarning, match="not tested"):
        fit = plate_analysis(data, position=())
    row = next(e for e in fit.anova.rows if e.source == "T")
    assert row.f is None and row.p is None


def test_polynomial_model_for_an_unreplicated_design():
    runs = full_factorial_design({"a": range(8), "b": range(6), "c": ["x", "y"]}, seed=0)
    lay = plate_layout(runs, seed=0)
    y = _field(lay) + np.array([2 * r["a"] + r["a"] * r["b"] for r in lay.rows], dtype=float)
    data = _with(lay, y)
    with pytest.raises(ValueError, match="model='linear'"):
        plate_analysis(data)
    fit = plate_analysis(data, model="quadratic")
    beta = {c["term"]: c["estimate"] for c in fit.coefficients}
    # a = 3.5 + 3.5 A, b = 2.5 + 2.5 B
    assert beta["a"] == pytest.approx(3.5 * (2 + 2.5))
    assert beta["a:b"] == pytest.approx(3.5 * 2.5)
    assert beta["a^2"] == pytest.approx(0, abs=1e-8)
    own = plate_analysis(data, model=lambda r: {"a": r["a"], "ab": r["a"] * r["b"]})
    assert [c["estimate"] for c in own.coefficients] == pytest.approx([2, 1])


def test_unlinked_plates_need_a_reference_control():
    # Each condition is on one plate only.
    lay = plate_layout(
        [{"a": i, "set": i // 10} for i in range(20)], factors=["a"], plate_by="set",
        wells=24, replicates=2, controls={"ref": 4}, seed=0,
    )  # fmt: skip
    shift = np.array([5.0 * (r["plate"] == 2) + (r["a"] or 0) for r in lay.rows])
    data = _with(lay, shift + np.random.default_rng(0).normal(scale=1e-6, size=len(shift)))
    with pytest.warns(UserWarning):
        fit = plate_analysis(data, position=())
    assert not fit.plates_removed
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        linked = plate_analysis(data, position=(), use_controls=["ref"])
    assert linked.plates_removed
    assert linked.difference(20, 1)["difference"] == pytest.approx(19, abs=1e-4)


def test_analysis_errors_and_missing_wells():
    lay = plate_layout(EIGHT, wells=24, replicates=3, seed=0)
    y = np.random.default_rng(0).normal(size=24)
    with pytest.raises(ValueError, match="no column 'y'"):
        plate_analysis(lay)
    y[0] = np.nan
    fit = plate_analysis(_with(lay, y), position="edge")
    assert fit.anova.n_obs == 23
    assert fit.layout.rows[0]["y_corrected"] is None
    with pytest.raises(ValueError, match="unknown position"):
        plate_analysis(_with(lay, y), position=("diagonal",))
    with pytest.raises(ValueError, match="not controls"):
        plate_analysis(_with(lay, y), use_controls=["ref"])
    assert "condition" in str(fit)


def test_false_positive_rates():
    """No real effect, strong position effects: 5% of the tests are significant."""
    rng = np.random.default_rng(0)
    lay = plate_layout(EIGHT, replicates=6, wells=48, seed=0)
    temp = plate_layout(
        [{"T": t, "x": x} for t in (0, 1) for x in range(3)],
        wells=24, replicates=16, plate_by="T", n_plates=4, seed=0,
    )  # fmt: skip
    field, n = _field(lay), 400
    hits = plates = 0
    for _ in range(n):
        fit = plate_analysis(_with(lay, field + rng.normal(size=48)))
        hits += next(e.p for e in fit.anova.rows if e.source == "condition") < 0.05
        offset = rng.normal(size=4)
        y = [offset[r["plate"] - 1] + rng.normal() for r in temp.rows]
        fit = plate_analysis(_with(temp, y), position=("edge",), per_plate=False)
        plates += next(e.p for e in fit.anova.rows if e.source == "T") < 0.05
    # 4 standard errors of a binomial proportion at 0.05 with n = 400
    assert abs(hits / n - 0.05) < 0.044
    assert abs(plates / n - 0.05) < 0.044


def test_z_prime():
    lay = plate_layout(EIGHT, wells=24, controls={"pos": 3, "neg": 3}, seed=0)
    values = {"pos": iter([9.0, 10, 11]), "neg": iter([-1.0, 0, 1])}
    y = [next(values[r["role"]]) if r["role"] in values else 5.0 for r in lay.rows]
    assert z_prime(_with(lay, y), positive="pos", negative="neg") == {1: pytest.approx(0.4)}
    with pytest.raises(ValueError, match="not a control"):
        z_prime(_with(lay, y), positive="pos", negative="blank")


# ---------------------------------------------------------------- placement options


def test_replicates_do_not_touch():
    lay = plate_layout(
        [{"t": i} for i in range(20)], replicates=4, controls={"neg": 8, "pos": 8}, seed=0
    )
    assert lay.neighbour_pairs() == 0
    loose = [
        plate_layout(EIGHT, replicates=12, balance=False, seed=s).neighbour_pairs()
        for s in range(5)
    ]
    assert plate_layout(EIGHT, replicates=12, seed=0).neighbour_pairs() <= 3 < min(loose)


def test_neighbour_pairs_counts_each_pair_once():
    rows = [
        {"plate": 1, "well": w, "row": w[0], "column": int(w[1]), "role": "sample",
         "condition": c, "run": 0, "a": c}
        for w, c in (("A1", 1), ("A2", 1), ("B1", 2), ("B2", 1), ("B3", 1))
    ]  # fmt: skip
    # A1-A2, A1-B2, A2-B2, A2-B3, B2-B3
    assert PlateLayout(rows, ("a",), (2, 3), 1).neighbour_pairs() == 5


def test_edge_rings_and_spread_empty_wells():
    lay = plate_layout(EIGHT, replicates=4, exclude="edge:2", seed=0)
    assert len(lay.excluded) == 96 - 4 * 8
    lay = plate_layout(EIGHT, replicates=9, empty="spread", seed=0)
    rows = Counter(w[0] for _, w in lay.empty_wells)
    assert len(rows) == 8 and set(rows.values()) <= {2, 3, 4}
    with pytest.raises(ValueError, match="empty must be"):
        plate_layout(EIGHT, empty="corner")


def test_keep_together():
    runs = [{"compound": c, "dose": d} for c in range(20) for d in (1, 3, 10, 30, 100, 300)]
    lay = plate_layout(runs, replicates=2, keep_together="compound", exclude="edge", seed=0)
    where: dict[tuple, Counter] = {}
    for r in lay.rows:
        where.setdefault((r["compound"], r["plate"]), Counter())[r["dose"]] += 1
    assert len(where) == 40 and lay.n_plates >= 4  # each copy of a curve is on its own plate
    assert all(c == dict.fromkeys((1, 3, 10, 30, 100, 300), 1) for c in where.values())

    lay = plate_layout(
        runs, replicates=2, keep_together="compound", spread_copies=False, exclude="edge", seed=0
    )
    assert all(len({r["plate"] for r in lay.rows if r["compound"] == c}) == 1 for c in range(20))
    with pytest.raises(ValueError, match="needs 12 wells"):
        plate_layout(runs, replicates=2, keep_together="compound", spread_copies=False, wells=6)
    with pytest.raises(ValueError, match="contradict"):
        plate_layout(runs, keep_together="compound", plate_by="dose")
    with pytest.raises(ValueError, match="cannot share"):
        plate_layout(runs, keep_together="compound", n_plates=1)


def test_surface_removes_a_bowl():
    lay = plate_layout(EIGHT, replicates=12, seed=0)
    y = []
    for r in lay.rows:
        _, i, j = lay._index(r)
        y.append(0.2 * (i - 3) ** 2 + 0.1 * (j - 5) ** 2 + 0.05 * i * j + (r["trt"] == "h"))
    fit = plate_analysis(_with(lay, y), position="surface")
    assert fit.sigma < 1e-6 and fit.df == 96 - 1 - 7 - 5
    assert fit.difference(8, 1)["difference"] == pytest.approx(1)


def test_comparisons_adjust_for_multiplicity():
    lay = plate_layout(EIGHT, replicates=6, controls={"ref": 6}, seed=0)
    y = np.random.default_rng(0).normal(size=54) + [2.0 * (r["trt"] == "c") for r in lay.rows]
    fit = plate_analysis(_with(lay, y), position=(), use_controls="ref")
    raw = [r["p"] for r in fit.comparisons("ref", adjust="none")]
    assert raw == sorted(raw) and len(raw) == 8
    holm = [r["p_adjusted"] for r in fit.comparisons("ref")]
    assert holm[0] == pytest.approx(min(1, 8 * raw[0]))
    assert holm == sorted(holm)
    from scipy.stats import false_discovery_control

    bh = [r["p_adjusted"] for r in fit.comparisons("ref", adjust="bh")]
    assert bh == pytest.approx(list(false_discovery_control(raw)))
    with pytest.raises(ValueError, match="adjust must be"):
        fit.comparisons("ref", adjust="tukey")


def test_worklist_from_stocks():
    runs = [{"drug": c} for c in (0.0, 0.001, 0.1, 10.0)]
    lay = plate_layout(runs, wells=24, controls={"pos": 1, "neg": 1}, seed=0)
    work = lay.worklist(
        stocks={"drug": [0.1, 1000]}, fill="buffer", total=100, min_volume=1,
        control_settings={"pos": {"drug": 100}, "neg": {}},
    )  # fmt: skip
    got = {}
    names = {r["well"]: r["drug"] if r["role"] == "sample" else r["role"] for r in lay.rows}
    for w in work:
        got.setdefault(names[w["well"]], {})[w["source"]] = pytest.approx(w["volume"])
    assert got[0.0] == got["neg"] == {"buffer": 100}
    assert got[0.001] == {"drug 0.1": 1, "buffer": 99}
    assert got[10.0] == {"drug 1000": 1, "buffer": 99}
    assert got["pos"] == {"drug 1000": 10, "buffer": 90}
    assert got[0.1] == {"drug 0.1": 100}
    with pytest.raises(ValueError, match="cannot be dispensed"):
        lay.worklist(stocks={"drug": 1000}, total=100, min_volume=1)
    with pytest.raises(ValueError, match="over the total"):
        lay.worklist(stocks={"drug": 5}, total=100)
    with pytest.raises(ValueError, match="need total"):
        lay.worklist(stocks={"drug": 5})


def test_plot():
    pytest.importorskip("matplotlib").use("Agg")
    lay = plate_layout(EIGHT, wells=24, replicates=2, seed=0)
    assert "plate 1" in lay.plot().get_title()
    assert lay.with_response(np.ones((4, 6))).plot("y").figure is not None


def test_refinement_is_optimal_under_swaps():
    from discopt.doe.plate import _neighbours, _orthonormal, _position_matrix, _refine

    n, rng = 24, np.random.default_rng(0)
    slots = [(0, (r, c)) for r in range(4) for c in range(6)]
    wells = [{"plate": 1, "row": "ABCD"[r], "column": c + 1} for _, (r, c) in slots]
    frame = PlateLayout([], ("t",), (4, 6), 1)
    makers = []
    for terms in (("row", "column"), ("surface",)):
        Q = _orthonormal(_position_matrix(frame, wells, terms, True)[0])
        makers.append(np.eye(n) - Q @ Q.T)
    treatment = np.repeat(np.arange(5), [8, 4, 4, 4, 4])
    near = _neighbours(slots)
    blocks = np.zeros(n, dtype=int)
    blocks[0] = -1
    start = rng.permutation(n)
    order, score = _refine(start, treatment, makers, blocks, rng, near, np.full(5, 0.4 / n))
    assert order[0] == start[0] and sorted(order) == list(range(n))

    def direct(order):
        t = treatment[order]
        T = np.eye(5)[t]
        var = [
            (1 / np.linalg.eigvalsh(T.T @ A @ T)[1:]).sum() for A in (np.eye(n) - 1 / n, *makers)
        ]
        touch = sum(t[i] == t[j] for i in range(n) for j in near[i] if 0 <= j < n) / 2
        return sum(var[1:]) / var[0] + 0.4 / n * touch

    assert score == pytest.approx(direct(order))
    for i in range(1, n):
        for j in range(i + 1, n):
            swapped = order.copy()
            swapped[[i, j]] = order[[j, i]]
            assert direct(swapped) >= score - 1e-8


def test_refinement_keeps_every_constraint():
    fixed = {"A1": "neg", "H12": "neg", "D6": "pos", "E7": "pos"}
    controls = {"neg": ["A1", "H12"], "pos": ["D6", "E7"]}
    lay = plate_layout(
        EIGHT, replicates=11, controls=controls, wells=96, exclude=["A2", "A3", "B1", "C1"], seed=0
    )
    at = {r["well"]: r["role"] for r in lay.rows}
    assert {w: at[w] for w in fixed} == fixed and not {"A2", "A3", "B1", "C1"} & set(at)
    assert Counter(r["trt"] for r in lay.rows if r["role"] == "sample") == dict.fromkeys(
        "abcdefgh", 11
    )
