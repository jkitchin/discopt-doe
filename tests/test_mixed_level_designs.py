"""Tests for generalized subset designs, orthogonal arrays and Taguchi analysis."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from discopt.doe import (
    anova_report,
    generalized_subset_design,
    generalized_subset_indices,
    is_orthogonal_array,
    orthogonal_array,
    orthogonal_array_catalog,
    orthogonal_array_design,
    signal_to_noise,
    taguchi_analysis,
    taguchi_design,
)


def _as_set(a: np.ndarray) -> set[tuple[int, ...]]:
    return {tuple(int(v) for v in r) for r in a}


# --------------------------------------------------------------------------
# Generalized subset designs
# --------------------------------------------------------------------------


def test_gsd_matches_published_examples():
    # The worked examples of pyDOE2/pyDOE3 ``gsd`` (Surowiec et al. 2017 algorithm).
    first = generalized_subset_indices([3, 4, 6], 4)[0]
    expected = [
        (0, 0, 0), (0, 0, 4), (0, 1, 1), (0, 1, 5), (0, 2, 2), (0, 3, 3),
        (1, 0, 1), (1, 0, 5), (1, 1, 2), (1, 2, 3), (1, 3, 0), (1, 3, 4),
        (2, 0, 2), (2, 1, 3), (2, 2, 0), (2, 2, 4), (2, 3, 1), (2, 3, 5),
    ]  # fmt: skip
    assert first.tolist() == [list(r) for r in expected]
    a, b = generalized_subset_indices([3, 4], 2)
    assert _as_set(a) == {(0, 0), (0, 2), (2, 0), (2, 2), (1, 1), (1, 3)}
    assert _as_set(b) == {(0, 1), (0, 3), (2, 1), (2, 3), (1, 0), (1, 2)}


@pytest.mark.parametrize(
    ("levels", "reduction"),
    [
        ([2, 2, 2], 2),
        ([3, 3, 3], 3),
        ([3, 4, 6], 4),
        ([2, 3, 4, 5], 2),
        ([5, 5], 5),
        ([4, 6, 3], 3),
    ],
)
def test_gsd_subsets_partition_the_full_factorial(levels, reduction):
    subsets = generalized_subset_indices(levels, reduction)
    assert len(subsets) == reduction
    full = set(itertools.product(*[range(n) for n in levels]))
    union: set[tuple[int, ...]] = set()
    for s in subsets:
        rows = _as_set(s)
        assert len(rows) == len(s)  # no duplicate runs
        assert not rows & union  # disjoint
        union |= rows
    assert union == full


def test_gsd_balanced_when_another_factor_divisible_by_reduction():
    # 4 and 6 are multiples of 2, so every level of every factor is equally frequent.
    for s in generalized_subset_indices([3, 4, 6], 2):
        assert len(s) == 36
        for j, n in enumerate([3, 4, 6]):
            counts = np.bincount(s[:, j], minlength=n)
            assert np.all(counts == len(s) // n)


def test_gsd_two_level_reduction_two_is_the_half_fraction():
    # For two-level factors and reduction 2 a GSD is a regular 2^(k-1) fraction.
    a, b = generalized_subset_indices([2, 2, 2], 2)
    coded = 2 * a - 1
    assert np.all(np.prod(coded, axis=1) == np.prod(coded, axis=1)[0])
    assert is_orthogonal_array(a)
    assert len(a) == len(b) == 4


def test_gsd_main_effects_estimable():
    s = generalized_subset_indices([3, 4, 6], 4)[0]
    cols = [np.ones(len(s))]
    for j, n in enumerate([3, 4, 6]):
        for lvl in range(1, n):
            cols.append((s[:, j] == lvl).astype(float))
    X = np.column_stack(cols)
    assert np.linalg.matrix_rank(X) == X.shape[1] == 1 + 2 + 3 + 5


def test_gsd_index_errors():
    with pytest.raises(ValueError, match="reduction too large"):
        generalized_subset_indices([2, 3], 5)
    with pytest.raises(ValueError, match="reduction"):
        generalized_subset_indices([3, 3], 1)
    with pytest.raises(ValueError, match="reduction"):
        generalized_subset_indices([3, 3], True)
    with pytest.raises(ValueError, match="at least 2 levels"):
        generalized_subset_indices([3, 1], 2)
    with pytest.raises(ValueError, match="at least 2 factors"):
        generalized_subset_indices([], 2)
    with pytest.raises(ValueError, match="at least 2 factors"):
        generalized_subset_indices([4], 2)


def test_gsd_design_maps_levels_and_randomizes():
    levels = {"cat": ["A", "B", "C"], "solvent": ["w", "x", "y", "z"], "T": [300, 350]}
    d = generalized_subset_design(levels, 2, seed=3)
    assert len(d) == 12
    assert d.reduction == 2 and d.subsets == (0,)
    assert d.factors == ("cat", "solvent", "T")
    assert sorted(r["run_order"] for r in d.rows) == list(range(12))
    assert "block" not in d.rows[0]
    for f, lv in levels.items():
        assert {r[f] for r in d.rows} == set(lv)
    # Same rows as the index form.
    idx = generalized_subset_indices([3, 4, 2], 2)[0]
    want = {(levels["cat"][i], levels["solvent"][j], levels["T"][k]) for i, j, k in idx}
    assert {(r["cat"], r["solvent"], r["T"]) for r in d.rows} == want
    again = generalized_subset_design(levels, 2, seed=3)
    assert again.rows == d.rows


def test_gsd_design_several_subsets_are_blocks():
    levels = {"A": [1, 2, 3], "B": ["p", "q", "r"], "C": [0.1, 0.2, 0.3]}
    d = generalized_subset_design(levels, 3, subset=[2, 0], replicates=2, seed=1)
    assert len(d) == 2 * 2 * 9
    assert d.subsets == (2, 0)
    assert sorted(r["run_order"] for r in d.rows) == list(range(len(d)))
    # Blocks run in the order requested: all of subset 2 first.
    blocks = [r["block"] for r in d.rows]
    assert blocks == [2] * 18 + [0] * 18
    assert {r["replicate"] for r in d.rows} == {0, 1}
    full = generalized_subset_design(levels, 3, subset=[0, 1, 2])
    assert len({(r["A"], r["B"], r["C"]) for r in full.rows}) == 27


def test_gsd_design_errors():
    lv = {"A": [1, 2, 3], "B": [1, 2]}
    with pytest.raises(ValueError, match="subset must be in"):
        generalized_subset_design(lv, 2, subset=2)
    with pytest.raises(ValueError, match="distinct"):
        generalized_subset_design(lv, 2, subset=[0, 0])
    with pytest.raises(ValueError, match="at least one subset"):
        generalized_subset_design(lv, 2, subset=[])
    with pytest.raises(ValueError, match="replicates"):
        generalized_subset_design(lv, 2, replicates=0)
    with pytest.raises(ValueError, match="distinct"):
        generalized_subset_design({"A": [1, 1], "B": [1, 2]}, 2)
    with pytest.raises(ValueError, match="at least 2 factors"):
        generalized_subset_design({"A": [1, 2, 3, 4]}, 2)
    with pytest.raises(ValueError, match="integer"):
        generalized_subset_design(lv, 2, replicates=2.5)
    with pytest.raises(ValueError, match="hold only 1 run"):
        generalized_subset_design({"a": [0, 1], "b": [0, 1]}, 3, subset=1)


# --------------------------------------------------------------------------
# Orthogonal arrays
# --------------------------------------------------------------------------


@pytest.mark.parametrize("info", orthogonal_array_catalog(), ids=str)
def test_catalogued_arrays_are_strength_two(info):
    A = orthogonal_array(info.name)
    assert A.shape == (info.runs, len(info.levels))
    assert [len(np.unique(A[:, j])) for j in range(A.shape[1])] == list(info.levels)
    assert A.min() == 0
    assert is_orthogonal_array(A, 2)
    if info.generators is not None:
        assert len(info.generators) == A.shape[1]


def test_catalogue_contents_and_order():
    names = [i.name for i in orthogonal_array_catalog()]
    for n in ["L4", "L8", "L9", "L12", "L16", "L16b", "L18", "L25", "L27", "L32", "L81"]:
        assert n in names
    runs = [i.runs for i in orthogonal_array_catalog()]
    assert runs == sorted(runs)
    sig = {i.name: i.signature for i in orthogonal_array_catalog()}
    assert sig["L18"] == "2^1 3^7"
    assert sig["L16b"] == "4^5"
    assert sig["L27"] == "3^13"


def _table(text: str) -> np.ndarray:
    return np.array([[int(c) for c in row] for row in text.split()]) - 1


def test_standard_taguchi_column_numbering():
    L8 = _table("1111111 1112222 1221122 1222211 2121212 2122121 2211221 2212112")
    assert np.array_equal(orthogonal_array("L8"), L8)
    L9 = _table("1111 1222 1333 2123 2231 2312 3132 3213 3321")
    assert np.array_equal(orthogonal_array("l9"), L9)  # case-insensitive
    info = {i.name: i for i in orthogonal_array_catalog()}
    assert info["L8"].generators == ("A", "B", "AB", "C", "AC", "BC", "ABC")
    # L8 column 3 is the A x B interaction column, column 7 is A x B x C.
    c = 2 * orthogonal_array("L8") - 1
    assert np.array_equal(-c[:, 0] * c[:, 1], c[:, 2])
    assert np.array_equal(c[:, 0] * c[:, 1] * c[:, 3], c[:, 6])
    # L27 column 5 is the third basic factor; columns 8 and 11 hold B x C.
    L27 = orthogonal_array("L27")
    assert info["L27"].generators[4] == "C"
    assert info["L27"].generators[7] == "BC" and info["L27"].generators[10] == "B^2C"
    assert np.array_equal(L27[:, 7], (L27[:, 1] + L27[:, 4]) % 3)


def test_is_orthogonal_array_negative_and_strength():
    full = np.array(list(itertools.product(range(2), repeat=3)))
    assert is_orthogonal_array(full, 3)
    assert not is_orthogonal_array(orthogonal_array("L8"), 3)
    assert not is_orthogonal_array([[0, 0], [0, 1], [1, 1]])
    assert not is_orthogonal_array(full, 4)
    with pytest.raises(ValueError):
        is_orthogonal_array(np.zeros(3))
    with pytest.raises(ValueError):
        is_orthogonal_array(full, 0)


def test_unknown_array_name():
    with pytest.raises(ValueError, match="unknown orthogonal array"):
        orthogonal_array("L7")


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        ([2, 2, 2], "L4"),
        ([2] * 5, "L8"),
        ([3] * 4, "L9"),
        ([2] * 8, "L12"),
        ([4, 4, 4], "L16b"),
        ([2, 3, 3, 3], "L18"),
        ([3] * 5, "L18"),
        ([5, 5, 5], "L25"),
        ([3] * 9, "L27"),
    ],
)
def test_orthogonal_array_design_picks_smallest(sizes, expected):
    levels = {f"x{i}": list(range(s)) for i, s in enumerate(sizes)}
    d = orthogonal_array_design(levels, seed=0)
    assert d.array == expected


def test_default_assignment_prefers_basic_then_high_order_columns():
    d3 = orthogonal_array_design({f: (-1, 1) for f in "ABC"}, array="L8")
    assert d3.columns == (1, 2, 4)
    assert len({(r["A"], r["B"], r["C"]) for r in d3.rows}) == 8  # full factorial
    d4 = orthogonal_array_design({f: (-1, 1) for f in "ABCD"}, array="L8")
    assert d4.columns == (1, 2, 4, 7)
    for r in d4.rows:  # D = ABC: the resolution IV half fraction
        assert r["D"] == r["A"] * r["B"] * r["C"]


def test_orthogonal_array_design_levels_columns_and_replicates():
    levels = {"cat": ["a", "b"], "T": [300, 320, 340], "P": [1.0, 2.0, 3.0]}
    d = orthogonal_array_design(levels, array="L18", columns={"cat": 1, "T": 2, "P": 5}, seed=2)
    assert d.columns == (1, 2, 5)
    assert len(d) == 18
    L18 = orthogonal_array("L18")
    want = sorted(
        (levels["cat"][a], levels["T"][b], levels["P"][c]) for a, b, c in L18[:, [0, 1, 4]]
    )
    assert sorted((r["cat"], r["T"], r["P"]) for r in d.rows) == want
    seq = orthogonal_array_design(levels, array="L18", columns=[1, 2, 5], replicates=2, seed=2)
    assert len(seq) == 36 and {r["replicate"] for r in seq.rows} == {0, 1}
    assert sorted(r["run_order"] for r in seq.rows) == list(range(36))


def test_orthogonal_array_design_errors():
    two = {f: (0, 1) for f in "ABC"}
    with pytest.raises(ValueError, match="cannot hold"):
        orthogonal_array_design({f: (0, 1, 2) for f in "ABCDE"}, array="L9")
    with pytest.raises(ValueError, match="only 2"):
        orthogonal_array_design({"A": (0, 1, 2), "B": (0, 1)}, array="L18", columns=[1, 2])
    with pytest.raises(ValueError, match="needs array"):
        orthogonal_array_design(two, columns=[1, 2, 3])
    with pytest.raises(ValueError, match="only 2"):
        orthogonal_array_design({"A": (0, 1, 2), "B": (0, 1, 2)}, array="L18", columns=[1, 3])
    with pytest.raises(ValueError, match="cannot hold"):
        orthogonal_array_design({f: (0, 1) for f in "ABCD"}, array="L4")
    with pytest.raises(ValueError, match="1-based"):
        orthogonal_array_design(two, array="L8", columns=[0, 1, 2])
    with pytest.raises(ValueError, match="own column"):
        orthogonal_array_design(two, array="L8", columns=[1, 1, 2])
    with pytest.raises(ValueError, match="need 3 columns"):
        orthogonal_array_design(two, array="L8", columns=[1, 2])
    with pytest.raises(ValueError, match="missing"):
        orthogonal_array_design(two, array="L8", columns={"A": 1, "B": 2})
    with pytest.raises(ValueError, match="unknown factor"):
        orthogonal_array_design(two, array="L8", columns={"A": 1, "B": 2, "C": 3, "Z": 4})
    with pytest.raises(ValueError, match="no catalogued"):
        orthogonal_array_design({f"x{i}": range(6) for i in range(9)})
    with pytest.raises(ValueError, match="replicates"):
        orthogonal_array_design(two, replicates=0)


def test_anova_recovers_additive_effects_on_l18():
    """Main effects are orthogonal: ANOVA on an additive response leaves no residual."""
    levels = {"M": ["a", "b"], **{f"F{i}": [0, 1, 2] for i in range(5)}}
    d = orthogonal_array_design(levels, seed=4)
    assert d.array == "L18"
    effects = {
        "M": {"a": -1.0, "b": 1.0},
        "F0": {0: -2.0, 1: 0.0, 2: 2.0},
        "F3": {0: 1.5, 1: -3.0, 2: 1.5},
    }
    rows = []
    for r in d.rows:
        y = 10.0 + sum(e[r[f]] for f, e in effects.items())
        rows.append({**r, "y": y})
    table = anova_report(rows, "y", factors=list(levels))
    ss = {e.source: e.ss for e in table.rows}
    assert ss["M"] == pytest.approx(18 * 1.0)
    assert ss["F0"] == pytest.approx(6 * (4 + 0 + 4))
    assert ss["F3"] == pytest.approx(6 * (2.25 + 9 + 2.25))
    for f in ["F1", "F2", "F4"]:
        assert ss[f] == pytest.approx(0.0, abs=1e-9)


# --------------------------------------------------------------------------
# Taguchi
# --------------------------------------------------------------------------


def test_signal_to_noise_formulas():
    y = [2.0, 4.0]
    assert signal_to_noise(y, "smaller") == pytest.approx(-10 * math.log10((4 + 16) / 2))
    assert signal_to_noise(y, "larger") == pytest.approx(-10 * math.log10((0.25 + 0.0625) / 2))
    assert signal_to_noise(y, "nominal") == pytest.approx(10 * math.log10(9 / 2))
    assert signal_to_noise(y, "nominal_variance") == pytest.approx(-10 * math.log10(2))
    assert signal_to_noise([0.0, 0.0], "smaller") == math.inf
    with pytest.raises(ValueError, match="kind"):
        signal_to_noise(y, "biggest")
    with pytest.raises(ValueError, match="positive"):
        signal_to_noise([0.0, 1.0], "larger")
    with pytest.raises(ValueError, match="positive"):
        signal_to_noise([-5.0, -6.0, -7.0], "larger")
    with pytest.raises(ValueError, match="positive"):
        signal_to_noise([-5.0, 6.0], "larger")
    with pytest.raises(ValueError, match="at least 2"):
        signal_to_noise([1.0], "nominal")
    with pytest.raises(ValueError, match="non-zero mean"):
        signal_to_noise([-1.0, 1.0], "nominal")
    with pytest.raises(ValueError, match="finite"):
        signal_to_noise([1.0, math.nan], "smaller")
    with pytest.raises(ValueError, match="at least one"):
        signal_to_noise([], "smaller")


def test_taguchi_design_crosses_inner_and_outer():
    control = {f"C{i}": [1, 2, 3] for i in range(4)}
    noise = {"N1": ["lo", "hi"], "N2": ["lo", "hi"], "N3": ["lo", "hi"]}
    d = taguchi_design(control, noise, seed=0)
    assert d.inner.array == "L9" and d.outer is not None and d.outer.array == "L4"
    assert len(d) == 9 * 4
    assert d.control_factors == ("C0", "C1", "C2", "C3")
    assert d.noise_factors == ("N1", "N2", "N3")
    assert d.factors == d.control_factors + d.noise_factors
    assert sorted(r["run_order"] for r in d.rows) == list(range(36))
    settings: dict[tuple, int] = {}
    for r in d.rows:
        key = tuple(r[f] for f in d.control_factors)
        settings[key] = settings.get(key, 0) + 1
    assert len(settings) == 9 and set(settings.values()) == {4}

    plain = taguchi_design(control, replicates=3, inner="L9", seed=0)
    assert plain.outer is None and plain.noise_factors == ()
    assert len(plain) == 27


def test_taguchi_design_errors():
    with pytest.raises(ValueError, match="both control and noise"):
        taguchi_design({"A": [1, 2]}, {"A": [1, 2]})
    with pytest.raises(ValueError, match="no noise"):
        taguchi_design({"A": [1, 2], "B": [1, 2]}, outer="L4")
    with pytest.raises(ValueError, match="reserved"):
        taguchi_design({"replicate": [1, 2]})
    with pytest.raises(ValueError, match="replicates"):
        taguchi_design({"A": [1, 2]}, replicates=0)
    # One response per control setting could never be analysed (the CLI refuses
    # it too); the same design with replicates or noise factors is fine.
    for noise in (None, {}):
        with pytest.raises(ValueError, match="noise factors or replicates >= 2"):
            taguchi_design({"A": [1, 2], "B": [1, 2]}, noise)
    assert len(taguchi_design({"A": [1, 2], "B": [1, 2]}, replicates=2)) == 8


def _robust_rows(design, seed=0):
    """Response whose noise sensitivity is set by C0; C1 shifts the mean only."""
    rng = np.random.default_rng(seed)
    sens = {1: 3.0, 2: 1.0, 3: 0.2}  # C0 = 3 is the robust level
    shift = {1: 0.0, 2: 5.0, 3: 10.0}
    rows = []
    for r in design.rows:
        n = 1.0 if r["N1"] == "hi" else -1.0
        y = 50.0 + shift[r["C1"]] + sens[r["C0"]] * n + 0.01 * rng.standard_normal()
        rows.append({**r, "y": y})
    return rows


def test_taguchi_analysis_finds_robust_levels():
    control = {f"C{i}": [1, 2, 3] for i in range(4)}
    d = taguchi_design(control, {"N1": ["lo", "hi"], "N2": ["lo", "hi"]}, seed=1)
    rows = _robust_rows(d)
    res = taguchi_analysis(rows, "y", factors=d.control_factors, kind="nominal_variance")
    assert len(res.runs) == 9
    assert all(run["n"] == 4 for run in res.runs)
    assert res.best_levels["C0"] == 3
    assert res.rank["C0"] == 1
    # C1 moves the mean, not the spread.
    assert res.delta_mean["C1"] == pytest.approx(10.0, abs=0.05)
    assert res.delta_sn["C1"] < 0.25 * res.delta_sn["C0"]
    # Additive prediction at the best levels.
    manual = res.grand_sn + sum(
        res.level_sn[f][res.best_levels[f]] - res.grand_sn for f in res.factors
    )
    assert res.predict_sn() == pytest.approx(manual)
    assert res.predict_mean({"C0": 1, "C1": 3, "C2": 1, "C3": 1}) == pytest.approx(
        res.grand_mean
        + sum(
            res.level_mean[f][lv] - res.grand_mean
            for f, lv in {"C0": 1, "C1": 3, "C2": 1, "C3": 1}.items()
        )
    )
    text = res.summary()
    assert "Response table for S/N ratio" in text and "Rank" in text and "Best S/N" in text
    assert "C0: 1=1, 2=2, 3=3" in text  # numeric levels are sorted
    assert list(res.level_sn["C0"]) == [1, 2, 3]
    reordered = taguchi_analysis(
        rows, "y", factors=d.control_factors, kind="nominal_variance", levels={"C0": [3, 1, 2]}
    )
    assert list(reordered.level_sn["C0"]) == [3, 1, 2]
    assert reordered.level_sn["C0"] == pytest.approx(res.level_sn["C0"])
    with pytest.raises(ValueError, match="not in levels"):
        taguchi_analysis(
            rows, "y", factors=d.control_factors, kind="nominal_variance", levels={"C0": [1, 2]}
        )
    assert str(res) == text


def test_taguchi_analysis_larger_the_better_with_replicates():
    d = taguchi_design({"A": [1, 2], "B": [1, 2], "C": [1, 2]}, replicates=2, seed=0)
    rows = [{**r, "y": 10.0 + 5 * (r["A"] == 2) + 0.1 * r["replicate"]} for r in d.rows]
    rows.append({**rows[0], "y": None})  # missing responses are skipped
    res = taguchi_analysis(rows, "y", factors=["A", "B", "C"], kind="larger")
    assert res.best_levels["A"] == 2
    assert res.rank["A"] == 1
    assert all(run["n"] == 2 for run in res.runs)


def test_taguchi_analysis_errors():
    rows = [{"A": 1, "y": 1.0}, {"A": 1, "y": 1.5}, {"A": 2, "y": 2.0}, {"A": 2, "y": 2.5}]
    with pytest.raises(ValueError, match="kind"):
        taguchi_analysis(rows, "y", factors=["A"], kind="best")
    with pytest.raises(ValueError, match="at least one control"):
        taguchi_analysis(rows, "y", factors=[], kind="larger")
    with pytest.raises(ValueError, match="missing factor"):
        taguchi_analysis(rows, "y", factors=["B"], kind="larger")
    with pytest.raises(ValueError, match="at least 2 control"):
        taguchi_analysis(rows[:1], "y", factors=["A"], kind="larger")
    with pytest.raises(ValueError, match="not numeric"):
        taguchi_analysis([{"A": 1, "y": "x"}], "y", factors=["A"], kind="larger")
    with pytest.raises(ValueError, match="single response"):
        taguchi_analysis(rows[::2], "y", factors=["A"], kind="larger")
    with pytest.raises(ValueError, match="factors= .*or design="):
        taguchi_analysis(rows, "y", kind="larger")
    with pytest.raises(ValueError, match="infinite"):
        taguchi_analysis(
            [{"A": 1, "y": 1.0}, {"A": 1, "y": 1.0}, {"A": 2, "y": 1.0}, {"A": 2, "y": 2.0}],
            "y",
            factors=["A"],
            kind="nominal",
        )
    res = taguchi_analysis(rows, "y", factors=["A"], kind="larger")
    with pytest.raises(ValueError, match="missing factor"):
        res.predict_sn({})
    with pytest.raises(ValueError, match="not in the design"):
        res.predict_sn({"A": 7})
    with pytest.raises(ValueError, match="not control factors"):
        res.predict_sn({"A": 1, "noise": "x"})
    assert res.predict_sn({"A": "2"}) == res.predict_sn({"A": 2})  # spreadsheet strings
    with pytest.raises(ValueError, match="not in the design"):
        res.predict_sn({"A": "two"})


# --------------------------------------------------------------------------
# Review follow-ups (PR #71)
# --------------------------------------------------------------------------


def test_taguchi_design_is_reproducible_with_a_seed():
    control = {f"C{i}": [1, 2, 3] for i in range(4)}
    noise = {"N1": ["lo", "hi"], "N2": ["lo", "hi"]}
    a = taguchi_design(control, noise, seed=0)
    b = taguchi_design(control, noise, seed=0)
    assert a.rows == b.rows
    assert a.inner.rows == b.inner.rows and a.outer.rows == b.outer.rows
    assert taguchi_design(control, noise, seed=1).rows != a.rows
    # The sub-arrays are in standard (unrandomized) array order.
    L9 = orthogonal_array("L9")
    cols = [c - 1 for c in a.inner.columns]
    assert [r["run_order"] for r in a.inner.rows] == list(range(9))
    assert [[control[f].index(r[f]) for f in control] for r in a.inner.rows] == L9[:, cols].tolist()


def test_taguchi_design_validates_before_building():
    with pytest.raises(ValueError, match="outer_columns given but no noise"):
        taguchi_design({"A": [1, 2], "B": [1, 2]}, outer_columns=[1])
    # Bad outer array name is not reached: the missing noise is reported first.
    with pytest.raises(ValueError, match="no noise"):
        taguchi_design({"A": [1, 2]}, outer="L999")


def test_reserved_factor_names_are_rejected():
    with pytest.raises(ValueError, match="reserved"):
        orthogonal_array_design({"run_order": [1, 2], "B": [1, 2]})
    with pytest.raises(ValueError, match="reserved"):
        orthogonal_array_design({"replicate": [1, 2]})
    for name in ["block", "replicate", "run_order"]:
        with pytest.raises(ValueError, match="reserved"):
            generalized_subset_design({name: [1, 2, 3], "B": [1, 2, 3]}, 3)


def test_gsd_warns_when_a_subset_drops_levels():
    # [2, 3] / 3: subset 1 is (0,1), (1,2) -- level 0 of "b" missing.
    assert _as_set(generalized_subset_indices([2, 3], 3)[1]) == {(0, 1), (1, 2)}
    with pytest.warns(UserWarning, match="leave out levels"):
        d = generalized_subset_design({"a": [1, 2], "b": [1, 2, 3]}, 3, subset=1)
    assert len(d) == 2
    # Coverage is checked over all requested subsets together.
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("error")
        generalized_subset_design({"a": [1, 2], "b": [1, 2, 3]}, 3, subset=[0, 1, 2])
    # Every factor has >= reduction levels: no warning, every level present.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for s in range(3):
            generalized_subset_design({"a": [1, 2, 3], "b": list("wxyz")}, 3, subset=s)


@pytest.mark.parametrize("reduction", [2, 3, 4])
def test_gsd_keeps_every_level_when_levels_at_least_reduction(reduction):
    for lv in itertools.product(range(reduction, 7), repeat=2):
        for s in generalized_subset_indices(lv, reduction):
            for j, n in enumerate(lv):
                assert set(s[:, j].tolist()) == set(range(n))


# --------------------------------------------------------------------------
# Second review (PR #71): dummy levels, merged columns, analysis guards
# --------------------------------------------------------------------------


def _proportional(rows, factors):
    """Every pair of factors has proportional frequencies n_ij N = n_i n_j."""
    N = len(rows)
    for a, b in itertools.combinations(factors, 2):
        na = {u: sum(r[a] == u for r in rows) for u in {r[a] for r in rows}}
        nb = {v: sum(r[b] == v for r in rows) for v in {r[b] for r in rows}}
        for u in na:
            for v in nb:
                nuv = sum(r[a] == u and r[b] == v for r in rows)
                if nuv * N != na[u] * nb[v]:
                    return False
    return True


def test_dummy_levels_two_squared_three_cubed_fits_l18():
    levels = {"a": ["x", "y"], "b": [1, 2], "c": [1, 2, 3], "d": [1, 2, 3], "e": [1, 2, 3]}
    d = orthogonal_array_design(levels, seed=0)
    assert d.array == "L18"
    assert d.assignment.count("dummy") == 1 and d.assignment.count("column") == 4
    dummy = d.factors[d.assignment.index("dummy")]
    counts = [sum(r[dummy] == v for r in d.rows) for v in levels[dummy]]
    assert counts == [12, 6]  # the first level is the duplicated one
    assert _proportional(d.rows, d.factors)
    # Main effects stay orthogonal: an additive response leaves no residual.
    eff = {"a": {"x": 0, "y": 2}, "b": {1: -1, 2: 1}, "c": {1: 0, 2: 1, 3: 3}}
    rows = [{**r, "y": sum(e[r[f]] for f, e in eff.items())} for r in d.rows]
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("error")  # proportional frequencies: no imbalance warning
        table = anova_report(rows, "y", factors=list(levels))
    assert not table.balanced and table.proportional
    assert "unbalanced" not in table.summary()
    # Order-independent: reversing the factors gives the same SS.
    rev = anova_report(rows, "y", factors=list(levels)[::-1])
    assert {e.source: e.ss for e in rev.rows} == pytest.approx({e.source: e.ss for e in table.rows})
    ss = {e.source: e.ss for e in table.rows}
    assert ss["d"] == pytest.approx(0, abs=1e-9) and ss["e"] == pytest.approx(0, abs=1e-9)
    assert ss["Residual"] == pytest.approx(0, abs=1e-9)


def test_exact_fit_is_preferred_over_dummy():
    # [2, 3, 3, 3] fits L18 exactly; L9 with a dummy column would be smaller,
    # but an exact array keeps every level equally replicated.
    d = orthogonal_array_design({"a": [0, 1], **{f"x{i}": [0, 1, 2] for i in range(3)}})
    assert d.array == "L18" and set(d.assignment) == {"column"}


def test_merged_four_level_column_in_l8():
    levels = {"cat": ["A", "B", "C", "D"], "p": [0, 1], "q": [0, 1], "r": [0, 1], "s": [0, 1]}
    d = orthogonal_array_design(levels, seed=1)
    assert d.array == "L8"
    assert d.columns[0] == (1, 2, 3) and d.assignment[0] == "merged"
    assert [sum(r["cat"] == c for r in d.rows) for c in "ABCD"] == [2, 2, 2, 2]
    import numpy as _np

    codes = _np.array(
        [[levels[f].index(r[f]) for f in levels] for r in d.rows]
    )  # all five columns strength 2
    assert is_orthogonal_array(codes)
    # Saturating L8 by hand puts factors on interaction columns: allowed, with a warning.
    with pytest.warns(UserWarning, match="cat x p interaction"):
        explicit = orthogonal_array_design(
            levels, array="L8", columns={"cat": (1, 2, 3), "p": 4, "q": 5, "r": 6, "s": 7}
        )
    assert explicit.columns == ((1, 2, 3), 4, 5, 6, 7)
    with pytest.raises(ValueError, match="not \\(a, b, a x b\\)"):
        orthogonal_array_design(levels, array="L8", columns=[(1, 2, 4), 3, 5, 6, 7])
    with pytest.raises(ValueError, match="hold 4 levels"):
        orthogonal_array_design({"a": [1, 2, 3], "b": [0, 1]}, array="L8", columns=[(1, 2, 3), 4])
    with pytest.raises(ValueError, match="two-level array"):
        orthogonal_array_design({"a": [1, 2, 3, 4]}, array="L16b", columns=[(1, 2, 3)])


def test_six_level_factor_points_to_gsd():
    with pytest.warns(UserWarning, match="full_factorial_design"):
        d = orthogonal_array_design({"a": list(range(6)), "b": [0, 1]})
    assert d.array == "L49" and d.assignment[0] == "dummy"  # dummy on a 7-level column
    with pytest.raises(ValueError, match="generalized_subset_design"):
        orthogonal_array_design({f"x{i}": list(range(6)) for i in range(9)})


def test_replicates_must_be_integer():
    with pytest.raises(ValueError, match="integer"):
        orthogonal_array_design({"a": [0, 1], "b": [0, 1]}, replicates=2.5)
    with pytest.raises(ValueError, match="integer"):
        taguchi_design({"a": [0, 1], "b": [0, 1]}, replicates=2.5)


def _crossed(seed=0):
    tg = taguchi_design(
        {"temp": [150, 170, 190], "speed": [1, 2, 3]},
        {"hum": ["dry", "wet"], "lot": ["a", "b"]},
        seed=seed,
    )
    rows = [
        {**r, "y": 10 + r["speed"] + (1.0 if r["hum"] == "wet" else -1.0) * r["temp"] / 150}
        for r in tg.rows
    ]
    return tg, rows


def test_noise_factors_passed_as_control_factors_are_caught():
    tg, rows = _crossed()
    # Without the design the analysis cannot know which are noise factors,
    # but every setting has a single response, which is caught.
    with pytest.raises(ValueError, match="single response"):
        taguchi_analysis(rows, "y", factors=tg.factors, kind="larger")
    # With the design, a partial mistake is caught too.
    with pytest.raises(ValueError, match="noise factors"):
        taguchi_analysis(rows, "y", factors=["temp", "hum"], kind="larger", design=tg)
    res = taguchi_analysis(rows, "y", kind="larger", design=tg)
    assert res.factors == tg.control_factors
    assert list(res.level_sn["temp"]) == [150, 170, 190]


def test_missing_and_short_settings_warn():
    tg, rows = _crossed()
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("error")
        taguchi_analysis(rows, "y", kind="larger", design=tg)  # complete: silent
    failed = {"temp": 170, "speed": 3}
    partial = [r for r in rows if not all(r[f] == v for f, v in failed.items())]
    with pytest.warns(UserWarning, match="missing") as rec:
        taguchi_analysis(partial, "y", kind="larger", design=tg)
    assert "'temp': 170, 'speed': 3" in str(rec[0].message)
    with pytest.warns(UserWarning, match="missing"):
        taguchi_analysis(partial, "y", factors=tg.control_factors, kind="larger")
    short = rows[1:]  # one setting has 3 responses instead of 4
    with pytest.warns(UserWarning, match="unequal numbers of responses"):
        taguchi_analysis(short, "y", kind="larger", design=tg)


def test_dummy_level_inner_array_is_not_flagged_unbalanced():
    tg = taguchi_design(
        {"a": [0, 1], "b": [0, 1], **{f"c{i}": [0, 1, 2] for i in range(3)}}, replicates=2, seed=0
    )
    assert tg.inner.array == "L18" and "dummy" in tg.inner.assignment
    rows = [{**r, "y": 5 + r["c0"] + 0.1 * r["replicate"]} for r in tg.rows]
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("error")
        taguchi_analysis(rows, "y", factors=tg.control_factors, kind="larger")


@pytest.mark.parametrize(("sizes", "array"), [([3, 4], "L16b"), ([5, 2], "L25"), ([6, 2], "L49")])
def test_warns_when_array_exceeds_full_factorial(sizes, array):
    levels = {f"x{i}": list(range(n)) for i, n in enumerate(sizes)}
    with pytest.warns(UserWarning, match=f"{array}, has .* more than the"):
        d = orthogonal_array_design(levels)
    assert d.array == array


def test_no_warning_when_array_is_smaller_or_explicit():
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("error")
        orthogonal_array_design({f"x{i}": [0, 1] for i in range(3)})  # L4 < 8
        orthogonal_array_design({"a": [0, 1, 2], "b": [0, 1, 2]})  # L9 == full factorial
        # An explicitly requested array is the caller's choice.
        orthogonal_array_design({"a": [0, 1, 2], "b": [0, 1, 2, 3]}, array="L16b")


def test_taguchi_uses_the_full_factorial_when_it_is_smaller():
    """One 2-level noise factor: a 2-run outer array, not L4 (which would double
    the runs and warn about being larger than the full factorial)."""
    import warnings

    control = {"T": [50, 65, 80], "P": [1, 2, 3]}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = taguchi_design(control, {"lot": ["L1", "L2"]}, seed=0)
    assert d.inner.array == "L9" and d.outer.array == "full"
    assert len(d) == 18 and [r["lot"] for r in d.outer.rows] == ["L1", "L2"]
    # Three 2-level noise factors still use L4 (4 runs < 8).
    assert taguchi_design(control, {f"N{i}": [0, 1] for i in range(3)}).outer.array == "L4"
    # Asked for explicitly, on either side; an explicit array is honoured.
    full = taguchi_design(control, {"lot": ["L1", "L2"]}, inner="full")
    assert full.inner.array == "full" and len(full.inner.rows) == 9
    assert len(taguchi_design(control, {"lot": ["a", "b"]}, outer="L4")) == 36
    with pytest.raises(ValueError, match="full factorial"):
        taguchi_design(control, {"lot": ["a", "b"]}, outer="full", outer_columns=[1])


def test_taguchi_full_factorial_fallback_is_bounded():
    """The full-factorial fallback applies only when an array fits and the full
    factorial is smaller. When no array fits, the catalogue error stands instead
    of enumerating 13**3 (or 2**70) combinations; an explicit "full" is capped."""
    with pytest.raises(ValueError, match="no catalogued orthogonal array"):
        taguchi_design({k: range(13) for k in "abc"}, {"N": ["lo", "hi"]})
    with pytest.raises(ValueError, match="no catalogued orthogonal array"):
        taguchi_design({f"x{i}": [0, 1] for i in range(70)}, {"N": ["lo", "hi"]})
    with pytest.raises(ValueError, match="more than 100000; name an orthogonal array"):
        taguchi_design({f"x{i}": [0, 1] for i in range(20)}, {"N": [0, 1]}, inner="full")


# --------------------------------------------------------------------------
# Explicit columns on an interaction column
# --------------------------------------------------------------------------


def test_explicit_columns_on_an_interaction_column_warn():
    """L8 column 3 is the 1 x 2 interaction: C's main effect is aliased with A x B."""
    lv = {f: [0, 1] for f in "ABC"}
    with pytest.warns(UserWarning, match=r"C \(column 3\) is on the A x B interaction") as rec:
        d = orthogonal_array_design(lv, array="L8", columns=[1, 2, 3])
    assert d.columns == (1, 2, 3)  # still allowed: valid Taguchi practice
    assert len([w for w in rec if "interaction" in str(w.message)]) == 1  # reported once
    # Three-level arrays too (L9 column 3 is part of 1 x 2).
    with pytest.warns(UserWarning, match="A x B interaction"):
        orthogonal_array_design({f: [0, 1, 2] for f in "ABC"}, array="L9", columns=[1, 2, 3])
    # A merged four-level factor counts as one factor on its three columns.
    with pytest.warns(UserWarning, match=r"C \(column 5\) is on the M x B interaction"):
        orthogonal_array_design(
            {"M": [0, 1, 2, 3], "B": [0, 1], "C": [0, 1]}, array="L8", columns=[(1, 2, 3), 4, 5]
        )
    # Taguchi inner arrays go through the same check.
    with pytest.warns(UserWarning, match="A x B interaction"):
        taguchi_design(lv, {"N": [0, 1]}, inner="L8", inner_columns=[1, 2, 3])


def test_clean_or_automatic_column_assignments_do_not_warn():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # 1, 2, 4 are independent: a full factorial in L8.
        orthogonal_array_design({f: [0, 1] for f in "ABC"}, array="L8", columns=[1, 2, 4])
        # The automatic assignment is deliberate, saturated arrays included.
        for k in range(3, 8):
            orthogonal_array_design({f: [0, 1] for f in "ABCDEFG"[:k]}, array="L8")
        # Nonregular arrays (no generators) are not checked.
        orthogonal_array_design({f: [0, 1] for f in "ABC"}, array="L12", columns=[1, 2, 3])
