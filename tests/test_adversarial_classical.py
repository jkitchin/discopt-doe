"""Regression tests for adversarial findings in the classical/screening analysis."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

from discopt.doe import (
    anova_report,
    box_behnken_design,
    central_composite_design,
    effects_estimates,
    factorial_2level_design,
    fractional_factorial_design,
    level_means,
    prediction_variance,
)
from discopt.doe._columns import parse_flag
from discopt.doe.linear_design import basis_parameter_names
from discopt.doe.rsm import canonical_analysis, stationary_point_ci


def _ols(rows, cols, y="y"):
    X = np.array([[1.0, *[float(r[c]) for c in cols]] for r in rows])
    yv = np.array([r[y] for r in rows])
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    df = len(yv) - X.shape[1]
    s2 = resid @ resid / df
    se = np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
    return dict(zip(cols, 2 * beta[1:])), dict(zip(cols, 2 * se[1:])), df


def test_effects_on_unbalanced_data_match_ols():
    rng = np.random.default_rng(0)
    rows = [
        dict(A=a, B=b, C=c, y=10 * a + rng.normal(0, 0.5))
        for a, b, c in itertools.product((-1, 1), repeat=3)
        for _ in range(2)
    ]
    rows = [r for r in rows if not (r["A"] == r["B"] == r["C"] == 1)]
    eff = {e["factor"]: e for e in effects_estimates(rows, "y")}
    ref, se, df = _ols(rows, ["A", "B", "C"])
    for f in "ABC":
        assert eff[f]["effect"] == pytest.approx(ref[f], abs=1e-10)
        assert eff[f]["se"] == pytest.approx(se[f], rel=1e-10)
        assert eff[f]["df"] == df
    assert eff["B"]["p"] > 0.5  # inert B is no longer "significant"


def test_effects_on_balanced_data_are_still_mean_differences():
    rng = np.random.default_rng(3)
    d = factorial_2level_design({"A": (-1, 1), "B": (-1, 1)}, replicates=2, seed=0)
    rows = [dict(r, y=2 * r["A"] + rng.normal()) for r in d.rows]
    eff = {e["factor"]: e["effect"] for e in effects_estimates(rows, "y", factors=["A", "B"])}
    y = np.array([r["y"] for r in rows])
    a = np.array([r["A"] for r in rows])
    assert eff["A"] == pytest.approx(y[a > 0].mean() - y[a < 0].mean())


def test_declared_levels_absent_from_data_raise():
    d = factorial_2level_design({"T": (80, 120), "P": (1, 2)}, replicates=2, seed=1)
    rows = [dict(r, y=0.1 * r["T"] + r["P"]) for r in d.rows]
    with pytest.raises(ValueError, match="'T'.*never occur"):
        effects_estimates(rows, "y", levels={"T": (-1, 1), "P": (1, 2)})


def test_string_numeric_levels_sort_numerically():
    d = factorial_2level_design({"T": (80, 120), "t": (5, 10)}, replicates=2, seed=3)
    rng = np.random.default_rng(0)
    rows = [dict(r, y=0.1 * r["T"] + rng.normal(0, 0.1)) for r in d.rows]
    srows = [{k: str(v) for k, v in r.items()} for r in rows]
    a = {e["factor"]: e["effect"] for e in effects_estimates(rows, "y")}
    b = {e["factor"]: e["effect"] for e in effects_estimates(srows, "y")}
    assert b["T"] == pytest.approx(a["T"]) and a["T"] > 0
    # a single text cell no longer splits a level in two in anova_report
    mixed = [dict(r) for r in rows]
    mixed[0]["T"] = str(mixed[0]["T"])
    t = anova_report(mixed, "y", factors=["T", "t"])
    assert next(r for r in t.rows if r.source == "T").df == 1


@pytest.mark.parametrize(
    "value,expected",
    [
        ("False", False),
        ("true", True),
        ("0", False),
        ("1", True),
        ("no", False),
        ("YES", True),
        (np.bool_(True), True),
        (0, False),
        (1.0, True),
        (None, False),
        ("", False),
    ],
)
def test_parse_flag(value, expected):
    assert parse_flag(value) is expected


def test_parse_flag_rejects_text():
    with pytest.raises(ValueError, match="is_center"):
        parse_flag("maybe")


def test_is_center_read_back_as_text():
    rng = np.random.default_rng(0)
    d = factorial_2level_design({"A": (10, 20), "B": (1, 3), "C": (0, 4)}, center_points=4, seed=1)
    rows = [
        dict(r, y=5 + 2 * (r["A"] - 15) / 5 + 5 * r["is_center"] + rng.normal(0, 0.3))
        for r in d.rows
    ]
    back = [dict(r, is_center=str(r["is_center"])) for r in rows]
    t1 = anova_report(rows, "y", factors=["A", "B", "C"])
    t2 = anova_report(back, "y", factors=["A", "B", "C"])
    assert [r.ss for r in t1.rows] == pytest.approx([r.ss for r in t2.rows])
    e1 = {e["factor"]: e["se"] for e in effects_estimates(rows, "y", factors=list("ABC"))}
    e2 = {e["factor"]: e["se"] for e in effects_estimates(back, "y", factors=list("ABC"))}
    assert e1 == pytest.approx(e2)


def test_aliased_effects_raise():
    rng = np.random.default_rng(0)
    d = fractional_factorial_design(
        {"A": (-1, 1), "B": (-1, 1), "C": (-1, 1)}, generators=["C=AB"], replicates=3, seed=0
    )
    rows = [dict(r, y=3 * r["C"] + rng.normal(0, 0.5)) for r in d.rows]
    with pytest.raises(ValueError, match="C = A:B"):
        effects_estimates(rows, "y", interactions=[("A", "B")])


def test_ccd_block_is_bookkeeping_and_axial_points_warn():
    rng = np.random.default_rng(2)
    d = central_composite_design({"T": (50, 90), "P": (1, 5)}, seed=0)
    rows = [dict(r, y=r["T"] / 10 + r["P"] + rng.normal()) for r in d.rows]
    with pytest.warns(UserWarning, match="neither its low/high"):
        eff = effects_estimates(rows, "y", factors=["T", "P"])
    assert {e["factor"] for e in eff} == {"T", "P"}
    # inferred factors: a 5-level column cannot be a 2-level factor
    with pytest.raises(ValueError, match="factors="):
        effects_estimates(rows, "y")
    with pytest.raises(ValueError, match="response-surface"):
        anova_report(rows, "y")


def test_varying_block_is_not_inferred_as_a_factor():
    from discopt.doe import fold_over, plackett_burman_design

    rng = np.random.default_rng(0)
    d = fold_over(
        plackett_burman_design({chr(65 + i): (-1, 1) for i in range(7)}, n_runs=8, seed=0),
        seed=1,
    )
    rows = [dict(r, y=3 * r["A"] + rng.normal()) for r in d.rows]
    with pytest.warns(UserWarning, match="blocks=\\['block'\\]"):
        eff = effects_estimates(rows, "y")
    assert "block" not in {e["factor"] for e in eff}


def test_extra_response_column_is_not_taken_as_a_factor():
    rng = np.random.default_rng(1)
    d = factorial_2level_design({"A": (-1, 1), "B": (-1, 1), "C": (-1, 1)}, replicates=2, seed=0)
    rows = [dict(r, y=5 * r["A"] + rng.normal(), purity=90 + rng.normal()) for r in d.rows]
    with pytest.raises(ValueError, match="'purity'.*factors="):
        effects_estimates(rows, "y")
    assert len(effects_estimates(rows, "y", factors=list("ABC"))) == 3


def test_level_means_skips_center_points():
    rng = np.random.default_rng(0)
    d = factorial_2level_design({"A": (10, 20), "B": (1, 3)}, center_points=3, seed=1)
    rows = [dict(r, y=r["A"] + rng.normal()) for r in d.rows]
    t = level_means(rows, "y")
    assert t.n_center_excluded == 3
    assert t["A"].levels == (10, 20)
    assert "centre-point" in t.summary()


def test_canonical_analysis_natural_units():
    c, h = np.array([70.0, 3.0]), np.array([20.0, 2.0])
    B = np.diag(-1 / h**2)
    b = 2 * c / h**2
    b0 = 10 - np.sum(c**2 / h**2)
    with pytest.warns(UserWarning, match="half_range"):
        assert canonical_analysis(b0=b0, b=b, B=B).nature == "ridge"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ca = canonical_analysis(b0=b0, b=b, B=B, half_range=h)
    assert ca.nature == "maximum"
    assert ca.stationary_point == pytest.approx(c)
    # coded fits are unchanged
    assert canonical_analysis(b0=10, b=[0, 0], B=np.diag([-1.0, -1.0])).nature == "maximum"


def test_ridge_that_is_strictly_a_saddle_says_so():
    ca = canonical_analysis(b0=0, b=[0, 0], B=np.diag([1.0, -0.04]))
    assert ca.nature == "ridge" and ca.strict_nature == "saddle"
    assert "saddle" in ca.summary()


def test_box_behnken_default_runs_match_docstring():
    f = {n: (0, 1) for n in "abcde"}
    assert len(box_behnken_design(f, seed=0)) == 43
    assert len(box_behnken_design(f, center_points=6, seed=0)) == 46
    assert "43" in box_behnken_design.__doc__


def test_prediction_variance_infers_numpy_columns_and_skips_split_plot_keys():
    from discopt.doe import split_plot_design

    pts = [{"x1": 1.0, "x2": 1.0}]
    d_np = [{"x1": np.int64(a), "x2": b} for a, b in itertools.product([-1, 1], [-1.0, 1.0])]
    assert prediction_variance(d_np, pts, template="linear") == pytest.approx([0.75])
    sp = split_plot_design({"A": (-1, 1)}, {"B": (-1, 1)}, whole_plot_replicates=2)
    auto = prediction_variance(sp.rows, [{"A": 1, "B": 1}], template="linear")
    named = prediction_variance(
        sp.rows, [{"A": 1, "B": 1}], template="linear", input_names=["A", "B"]
    )
    assert auto == pytest.approx(named)


def test_colon_in_factor_name_with_interactions_raises():
    rows = [
        {"A:B": a, "A": b, "B": c, "y": float(a + b)}
        for a, b, c in itertools.product((-1, 1), repeat=3)
    ]
    with pytest.raises(ValueError, match="':'"):
        effects_estimates(rows, "y", interactions=[("A", "B")])
    with pytest.raises(ValueError, match="':'"):
        anova_report(rows, "y", interactions=[("A", "B")])


def test_quadratic_names_refuse_duplicates():
    assert len(set(basis_parameter_names("quadratic", 10))) == len(
        basis_parameter_names("quadratic", 10)
    )
    with pytest.raises(ValueError, match="duplicate"):
        basis_parameter_names("quadratic", 11)


def test_stationary_point_ci_rejects_zero_dof():
    names = basis_parameter_names("quadratic", 2)
    coef = dict(zip(names, [1.0, 0.1, 0.2, -1.0, -1.0, 0.1]))
    with pytest.raises(ValueError, match="dof"):
        stationary_point_ci(coef, np.eye(6) * 0.01, dof=0)


# ─────────────────────────────────────────────────────────────────────
# A value standing for "not recorded" must not become a level
# ─────────────────────────────────────────────────────────────────────


def _two_level_rows():
    rng = np.random.default_rng(3)
    return [
        {"A": a, "B": b, "y": float(2 * a - b + rng.normal(0, 0.3))}
        for a in (-1, 1)
        for b in (-1, 1)
        for _ in range(3)
    ]


@pytest.mark.parametrize("blank", [float("nan"), float("inf"), float("-inf"), None, "", "  "])
@pytest.mark.parametrize("analyse", [anova_report, level_means])
def test_a_blank_factor_cell_is_not_a_level(blank, analyse):
    """It used to become one, changing every F and p in the table.

    Each unrecorded value became a level of its own holding a single run. Three of
    them turned a two-level factor into a five-level one (NaN compares unequal even
    to itself, so no two blanks shared a level) and its F from 199 to 62, with
    nothing in the output naming the cause: only the usual "unbalanced" note. The
    response column was refused for exactly these values all along.
    """
    rows = [dict(r) for r in _two_level_rows()]
    for i in (0, 3, 7):
        rows[i]["A"] = blank
    with pytest.raises(ValueError, match="cannot be a level|missing or blank"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            analyse(rows, "y", factors=["A", "B"])


def test_the_refusal_names_the_row_and_the_factor():
    rows = [dict(r) for r in _two_level_rows()]
    rows[4]["B"] = float("nan")
    with pytest.raises(ValueError, match=r"row 5: 'B' is nan"):
        anova_report(rows, "y", factors=["A", "B"])


@pytest.mark.parametrize("analyse", [anova_report, level_means])
def test_level_means_and_anova_agree_about_what_a_level_is(analyse):
    """The two used to disagree: one silently added a level, the other raised a bare
    StopIteration out of its level lookup, on the same rows."""
    rows = [dict(r) for r in _two_level_rows()]
    rows[0]["A"] = float("nan")
    with pytest.raises(ValueError):
        analyse(rows, "y", factors=["A", "B"])


def test_text_levels_and_clean_data_still_analyse():
    rows = [dict(r) for r in _two_level_rows()]
    table = anova_report(rows, "y", factors=["A", "B"])
    effect_a = next(r for r in table.rows if r.source == "A")
    assert effect_a.df == 1  # two levels, as recorded
    assert effect_a.p is not None and effect_a.p < 1e-4
    for i in range(len(rows)):
        rows[i]["A"] = "low" if rows[i]["A"] < 0 else "high"
    named = anova_report(rows, "y", factors=["A", "B"])
    assert next(r for r in named.rows if r.source == "A").df == 1
    assert level_means(rows, "y", factors=["A", "B"]) is not None


def test_alias_structure_takes_the_packages_own_design_objects():
    """It used to take only FactorialDesign.

    Every other design object carries its runs in ``rows`` but is not itself a
    sequence, so ``alias_structure(full_factorial_design(...))`` -- the obvious
    call -- died with a bare ``TypeError: 'GeneralFactorialDesign' object is not
    iterable``, while passing ``design.rows`` worked.
    """
    from discopt.doe import alias_structure, full_factorial_design, plackett_burman_design

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = full_factorial_design({"A": (-1, 1), "B": (-1, 1), "C": (-1, 1)})
        pb = plackett_burman_design({f"x{i + 1}": (-1, 1) for i in range(7)})
    from_object = alias_structure(full)
    from_rows = alias_structure(full.rows, ["A", "B", "C"])
    assert from_object.labels == from_rows.labels
    np.testing.assert_allclose(from_object.correlation, from_rows.correlation)
    assert from_object.words == ()  # a full factorial aliases nothing
    assert alias_structure(pb).resolution == 3
