"""Tests for the closed-form classical designs."""

from __future__ import annotations

from pathlib import Path

import math
import sys

import numpy as np
import pytest

from discopt.doe.classical import (
    ClassicalDesign,
    add_doehlert_factor,
    box_behnken_design,
    central_composite_design,
    doehlert_coded,
    doehlert_design,
    latin_hypercube_design,
    shift_doehlert,
)

BOX_3 = {"x": (0.0, 10.0), "y": (0.0, 10.0), "z": (0.0, 10.0)}


def coded(design: ClassicalDesign) -> np.ndarray:
    """Design points mapped back to coded units, where the box is [-1, 1]."""
    lbs = np.array([b[0] for b in design.bounds])
    ubs = np.array([b[1] for b in design.bounds])
    return (design.to_matrix() - (lbs + ubs) / 2.0) / ((ubs - lbs) / 2.0)


def center_mask(design: ClassicalDesign) -> np.ndarray:
    return np.array([bool(r["is_center"]) for r in design.rows])


# ─────────────────────────── shared behaviour ───────────────────────────


def _all_designs():
    return [
        latin_hypercube_design(BOX_3, 12, seed=0),
        central_composite_design(BOX_3, seed=0),
        box_behnken_design(BOX_3, seed=0),
        doehlert_design(BOX_3, seed=0),
    ]


@pytest.mark.parametrize("design", _all_designs())
def test_run_order_is_a_permutation(design: ClassicalDesign) -> None:
    orders = [r["run_order"] for r in design.rows]
    assert sorted(orders) == list(range(len(design)))


@pytest.mark.parametrize("design", _all_designs())
def test_design_rows_drop_bookkeeping_keys(design: ClassicalDesign) -> None:
    """design_rows() yields only operating conditions, ready for the workbook."""
    for row in design.design_rows():
        assert set(row) == set(design.factors)
        assert all(isinstance(v, float) for v in row.values())


@pytest.mark.parametrize("design", _all_designs())
def test_to_matrix_shape(design: ClassicalDesign) -> None:
    assert design.to_matrix().shape == (len(design), len(design.factors))


@pytest.mark.parametrize(
    "generator",
    [latin_hypercube_design, central_composite_design, box_behnken_design, doehlert_design],
)
def test_rejects_empty_factors(generator) -> None:
    with pytest.raises(ValueError, match="at least one factor"):
        generator({}, 4) if generator is latin_hypercube_design else generator({})


@pytest.mark.parametrize(
    "bounds, match",
    [
        ((5.0, 5.0), "upper bound must exceed"),
        ((10.0, 0.0), "upper bound must exceed"),
        ((0.0, float("inf")), "must be finite"),
    ],
)
def test_rejects_degenerate_bounds(bounds, match) -> None:
    factors = {"x": bounds, "y": (0.0, 1.0), "z": (0.0, 1.0)}
    with pytest.raises(ValueError, match=match):
        box_behnken_design(factors)


# ────────────────────────── Latin hypercube ──────────────────────────


def test_lhs_run_count_and_bounds() -> None:
    d = latin_hypercube_design({"T": (300.0, 400.0), "P": (1.0, 5.0)}, 8, seed=0)
    assert len(d) == 8
    m = d.to_matrix()
    assert ((m[:, 0] >= 300.0) & (m[:, 0] <= 400.0)).all()
    assert ((m[:, 1] >= 1.0) & (m[:, 1] <= 5.0)).all()
    assert not center_mask(d).any()


@pytest.mark.parametrize("optimize", [True, False])
def test_lhs_puts_exactly_one_point_per_stratum(optimize: bool) -> None:
    """The defining property: n strata per factor, one point in each."""
    n = 16
    d = latin_hypercube_design({"a": (0.0, 1.0), "b": (-5.0, 5.0)}, n, optimize=optimize, seed=3)
    m = d.to_matrix()
    for j, (lb, ub) in enumerate(d.bounds):
        idx = np.floor((m[:, j] - lb) / (ub - lb) * n).astype(int)
        idx = np.clip(idx, 0, n - 1)  # a point exactly on ub lands in the last stratum
        assert sorted(idx) == list(range(n)), f"factor {j} strata not uniquely occupied"


def test_lhs_is_reproducible_and_seed_sensitive() -> None:
    a = latin_hypercube_design(BOX_3, 10, seed=7).to_matrix()
    b = latin_hypercube_design(BOX_3, 10, seed=7).to_matrix()
    c = latin_hypercube_design(BOX_3, 10, seed=8).to_matrix()
    np.testing.assert_allclose(a, b)
    assert not np.allclose(a, c)


def test_lhs_rejects_too_few_samples() -> None:
    with pytest.raises(ValueError, match="n_samples must be >= 2"):
        latin_hypercube_design(BOX_3, 1)


def test_lhs_falls_back_without_scipy_qmc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without scipy.stats.qmc the pure-numpy stratified path still holds."""
    import scipy.stats

    monkeypatch.delattr(scipy.stats, "qmc", raising=False)
    monkeypatch.setitem(sys.modules, "scipy.stats.qmc", None)

    n = 12
    d = latin_hypercube_design({"a": (0.0, 1.0), "b": (0.0, 1.0)}, n, seed=5)
    assert len(d) == n
    m = d.to_matrix()
    assert ((m >= 0.0) & (m <= 1.0)).all()
    for j in range(2):
        idx = np.clip(np.floor(m[:, j] * n).astype(int), 0, n - 1)
        assert sorted(idx) == list(range(n))


# ──────────────────────── central composite ────────────────────────


@pytest.mark.parametrize("k", [2, 3, 4])
def test_ccd_run_count_and_blocks(k: int) -> None:
    factors = {f"x{i}": (0.0, 10.0) for i in range(k)}
    d = central_composite_design(factors, center_points=4, seed=0)
    assert len(d) == 2**k + 2 * k + 4

    blocks = [r["block"] for r in d.rows]
    assert blocks.count("factorial") == 2**k
    assert blocks.count("axial") == 2 * k
    assert blocks.count("center") == 4
    assert center_mask(d).sum() == 4


def test_ccd_default_keeps_every_run_within_bounds() -> None:
    """The axial points define the range, so nothing escapes the user's box."""
    d = central_composite_design({"a": (0.0, 10.0), "b": (0.0, 10.0)}, seed=1)
    m = d.to_matrix()
    assert m.min() == 0.0 and m.max() == 10.0


def test_ccd_textbook_scaling_pushes_axial_points_outside() -> None:
    """within_bounds=False means lb/ub are the ±1 corners, not the extremes."""
    d = central_composite_design({"a": (0.0, 10.0), "b": (0.0, 10.0)}, within_bounds=False, seed=1)
    m = d.to_matrix()
    alpha = 2 ** (2 / 4)
    assert m.min() == pytest.approx(5.0 - 5.0 * alpha)
    assert m.max() == pytest.approx(5.0 + 5.0 * alpha)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_ccd_rotatable_alpha_is_the_fourth_root_of_the_factorial_count(k: int) -> None:
    """Rotatability fixes the axial distance at ``(2**k)**0.25``.

    Note this is *not* the same as putting the axial points on the sphere
    through the factorial corners (radius ``sqrt(k)``); the two coincide only
    at k=2. Rotatability is a statement about prediction variance being a
    function of distance from the centre, not about a common radius.
    """
    factors = {f"x{i}": (0.0, 10.0) for i in range(k)}
    d = central_composite_design(factors, alpha="rotatable", within_bounds=False, seed=0)
    c = coded(d)
    axial = c[[r["block"] == "axial" for r in d.rows]]
    assert np.abs(axial).max(axis=1) == pytest.approx((2**k) ** 0.25)


def test_ccd_face_centred_puts_axials_on_the_faces() -> None:
    d = central_composite_design(BOX_3, alpha="face", seed=0)
    c = coded(d)
    axial = c[[r["block"] == "axial" for r in d.rows]]
    # One coordinate at ±1, the rest at the centre.
    assert np.allclose(np.abs(axial).max(axis=1), 1.0)
    assert np.allclose(np.abs(axial).sum(axis=1), 1.0)


def test_ccd_face_scaling_is_convention_independent() -> None:
    """At alpha=1 the two `within_bounds` conventions coincide."""
    a = central_composite_design(BOX_3, alpha="face", within_bounds=True, seed=0)
    b = central_composite_design(BOX_3, alpha="face", within_bounds=False, seed=0)
    np.testing.assert_allclose(a.to_matrix(), b.to_matrix())


def test_ccd_accepts_explicit_alpha() -> None:
    d = central_composite_design(BOX_3, alpha=1.5, within_bounds=False, seed=0)
    c = coded(d)
    axial = c[[r["block"] == "axial" for r in d.rows]]
    assert np.allclose(np.abs(axial).max(axis=1), 1.5)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"alpha": "spherical"}, "alpha must be"),
        ({"alpha": -1.0}, "positive finite"),
        ({"center_points": 0}, "center_points must be >= 1"),
    ],
)
def test_ccd_rejects_bad_options(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        central_composite_design(BOX_3, **kwargs)


@pytest.mark.parametrize("k", [1, 7])
def test_ccd_rejects_unsupported_factor_counts(k: int) -> None:
    factors = {f"x{i}": (0.0, 1.0) for i in range(k)}
    with pytest.raises(ValueError, match="2 to 6 factors"):
        central_composite_design(factors)


# ───────────────────────────── Box-Behnken ─────────────────────────────


@pytest.mark.parametrize("k, center_points, expected", [(3, 3, 15), (4, 3, 27), (5, 6, 46)])
def test_bbd_matches_published_run_counts(k: int, center_points: int, expected: int) -> None:
    factors = {f"x{i}": (0.0, 10.0) for i in range(k)}
    d = box_behnken_design(factors, center_points=center_points, seed=0)
    assert len(d) == expected
    assert center_mask(d).sum() == center_points


def test_bbd_visits_no_corner() -> None:
    """The defining property: no run sets every factor to an extreme."""
    d = box_behnken_design(BOX_3, seed=0)
    c = coded(d)
    assert not np.any(np.all(np.abs(c) == 1.0, axis=1))


def test_bbd_points_are_edge_midpoints() -> None:
    """Each non-centre run has exactly two factors at ±1 and the rest centred."""
    d = box_behnken_design(BOX_3, seed=0)
    c = coded(d)[~center_mask(d)]
    assert np.all(np.count_nonzero(np.abs(c) == 1.0, axis=1) == 2)
    assert np.all(np.count_nonzero(c == 0.0, axis=1) == 1)


def test_bbd_points_lie_on_a_common_sphere() -> None:
    """Every non-centre run is the same coded distance from the centre."""
    d = box_behnken_design(BOX_3, seed=0)
    radii = np.linalg.norm(coded(d)[~center_mask(d)], axis=1)
    assert np.allclose(radii, np.sqrt(2.0))


def test_bbd_stays_within_bounds() -> None:
    d = box_behnken_design({"a": (300.0, 400.0), "b": (1.0, 5.0), "c": (-2.0, 2.0)}, seed=0)
    m = d.to_matrix()
    for j, (lb, ub) in enumerate(d.bounds):
        assert m[:, j].min() >= lb and m[:, j].max() <= ub


@pytest.mark.parametrize("k", [2, 6])
def test_bbd_rejects_unsupported_factor_counts(k: int) -> None:
    """Six factors would silently build a non-standard all-pairs design."""
    factors = {f"x{i}": (0.0, 1.0) for i in range(k)}
    with pytest.raises(ValueError, match="3 to 5 factors"):
        box_behnken_design(factors)


def test_bbd_rejects_zero_center_points() -> None:
    with pytest.raises(ValueError, match="center_points must be >= 1"):
        box_behnken_design(BOX_3, center_points=0)


# ─────────────────────────────── Doehlert ───────────────────────────────


@pytest.mark.parametrize("k", range(2, 11))
def test_doehlert_run_count(k: int) -> None:
    factors = {f"x{i}": (0.0, 1.0) for i in range(k)}
    d = doehlert_design(factors, center_points=2, seed=0)
    assert len(d) == k * k + k + 2
    assert int(center_mask(d).sum()) == 2


def test_doehlert_two_factors_is_the_published_hexagon() -> None:
    """Doehlert (1970), k=2: a regular hexagon of unit radius."""
    h = math.sqrt(3) / 2
    expected = {(1.0, 0.0), (-1.0, 0.0), (0.5, h), (-0.5, h), (0.5, -h), (-0.5, -h)}
    got = {tuple(round(v, 12) for v in row) for row in doehlert_coded(2)}
    assert got == {tuple(round(v, 12) for v in row) for row in expected}


def test_doehlert_three_factors_matches_the_published_table() -> None:
    """The standard 3-factor table's level sets (Doehlert 1970; Ferreira et al. 2004)."""
    c = doehlert_coded(3)
    levels = [sorted({round(v, 3) for v in c[:, j]} | {0.0}) for j in range(3)]
    assert levels[0] == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert levels[1] == [-0.866, -0.577, -0.289, 0.0, 0.289, 0.577, 0.866]
    assert levels[2] == [-0.816, 0.0, 0.816]


@pytest.mark.parametrize("k", range(2, 8))
def test_doehlert_level_counts(k: int) -> None:
    """Counting the centre: 5 levels, then 7 for each middle factor, then 3."""
    c = np.vstack([doehlert_coded(k), np.zeros(k)])
    counts = [len(np.unique(np.round(c[:, j], 10))) for j in range(k)]
    assert counts == [5] + [7] * (k - 2) + [3]


@pytest.mark.parametrize("k", range(2, 8))
def test_doehlert_points_form_a_uniform_shell(k: int) -> None:
    """All on the unit sphere, and every point's nearest neighbour is at distance 1."""
    c = doehlert_coded(k)
    assert np.allclose(np.linalg.norm(c, axis=1), 1.0)
    dist = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    assert np.allclose(dist.min(axis=1), 1.0)
    # No duplicate points, and the shell is symmetric through the centre.
    assert len({tuple(np.round(r, 10)) for r in c}) == k * k + k
    assert np.allclose(np.sort(-c, axis=0), np.sort(c, axis=0))


def test_doehlert_each_factor_spans_its_bounds() -> None:
    factors = {"T": (300.0, 400.0), "P": (1.0, 5.0), "F": (0.1, 2.0)}
    m = doehlert_design(factors, seed=0).to_matrix()
    assert np.allclose(m.min(axis=0), [300.0, 1.0, 0.1])
    assert np.allclose(m.max(axis=0), [400.0, 5.0, 2.0])
    assert np.allclose(m[center_mask(doehlert_design(factors, seed=0))], [350.0, 3.0, 1.05])


@pytest.mark.parametrize("k", range(2, 7))
def test_doehlert_supports_a_full_quadratic(k: int) -> None:
    """The quadratic model matrix has full column rank."""
    from discopt.doe.linear_design import basis_parameter_names

    x = doehlert_coded(k)
    x = np.vstack([x, np.zeros(k)])
    cols = [np.ones(len(x))] + [x[:, i] for i in range(k)] + [x[:, i] ** 2 for i in range(k)]
    cols += [x[:, i] * x[:, j] for i in range(k) for j in range(i + 1, k)]
    model = np.column_stack(cols)
    assert model.shape[1] == len(basis_parameter_names("quadratic", k))
    assert np.linalg.matrix_rank(model) == model.shape[1]


@pytest.mark.parametrize("k, why", [(1, "One factor needs no"), (11, "Beyond 10")])
def test_doehlert_rejects_unsupported_factor_counts(k: int, why: str) -> None:
    factors = {f"x{i}": (0.0, 1.0) for i in range(k)}
    with pytest.raises(ValueError, match=f"2 to 10 factors, got {k}. {why}"):
        doehlert_design(factors)


def test_doehlert_rejects_zero_center_points() -> None:
    with pytest.raises(ValueError, match="center_points must be >= 1"):
        doehlert_design(BOX_3, center_points=0)


def test_doehlert_is_reproducible() -> None:
    a = doehlert_design(BOX_3, seed=3)
    b = doehlert_design(BOX_3, seed=3)
    assert a.rows == b.rows
    assert a.kind == "doehlert"


# ──────────────────────────── shift_doehlert ────────────────────────────

HEX = {"T": (300.0, 400.0), "P": (1.0, 5.0)}


def _shell_rows(design: ClassicalDesign) -> list[dict]:
    return [r for r in design.rows if not r["is_center"]]


def test_shift_hexagon_needs_three_new_runs() -> None:
    """The textbook case: one step of a 2-factor design reuses 4 points."""
    d = doehlert_design(HEX, center_points=1, seed=0)
    s = shift_doehlert(d, {"T": 400.0, "P": 3.0}, center_points=1, seed=0)
    assert len(s.new_runs) == 3
    assert {tuple(r.values()) for r in s.reused_runs} == {
        (350.0, 3.0),
        (375.0, 1.0),
        (375.0, 5.0),
        (400.0, 3.0),
    }
    assert {tuple(r.values()) for r in s.new_runs} == {(450.0, 3.0), (425.0, 1.0), (425.0, 5.0)}
    assert s.offset == {"T": pytest.approx(50.0), "P": pytest.approx(0.0)}
    assert s.design.bounds == ((350.0, 450.0), (1.0, 5.0))


@pytest.mark.parametrize("k", range(2, 7))
def test_shift_one_step_reuses_two_k_points_in_any_direction(k: int) -> None:
    factors = {f"x{i}": (0.0, 1.0) for i in range(k)}
    d = doehlert_design(factors, center_points=1, seed=0)
    old = {tuple(np.round(r, 9)) for r in d.to_matrix()}
    for row in _shell_rows(d):
        s = shift_doehlert(d, row, center_points=1)
        assert len(s.reused_runs) == 2 * k
        assert len(s.new_runs) == k * k + k + 1 - 2 * k
        # Reused runs really were run; new runs really were not.
        assert all(tuple(np.round(list(r.values()), 9)) in old for r in s.reused_runs)
        assert not any(tuple(np.round(list(r.values()), 9)) in old for r in s.new_runs)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_shifted_design_is_the_same_doehlert_translated(k: int) -> None:
    factors = {f"x{i}": (0.0, 10.0) for i in range(k)}
    d = doehlert_design(factors, center_points=1, seed=0)
    s = shift_doehlert(d, _shell_rows(d)[-1], center_points=1)
    fresh = doehlert_design(dict(zip(d.factors, s.design.bounds)), center_points=1)
    as_set = lambda m: sorted(tuple(np.round(r, 9)) for r in m)  # noqa: E731
    assert as_set(s.design.to_matrix()) == as_set(fresh.to_matrix())


def test_shift_counts_a_reused_centre_as_one_replicate() -> None:
    d = doehlert_design(HEX, center_points=1, seed=0)
    s = shift_doehlert(d, {"T": 400.0, "P": 3.0}, center_points=3, seed=0)
    centres = [r for r in s.design.rows if r["is_center"]]
    assert [r["reused"] for r in centres].count(True) == 1
    assert len(s.new_runs) == 3 + 2


def test_shift_run_order_covers_only_new_runs() -> None:
    d = doehlert_design(BOX_3, seed=0)
    s = shift_doehlert(d, _shell_rows(d)[0], seed=5)
    orders = [r["run_order"] for r in s.design.rows]
    n_new = len(s.new_runs)
    assert orders[:n_new] == list(range(n_new))
    assert all(o is None for o in orders[n_new:])
    assert s.new_runs == [{n: r[n] for n in d.factors} for r in s.design.rows[:n_new]]


def test_shift_can_be_chained() -> None:
    d = doehlert_design(HEX, center_points=1, seed=0)
    s1 = shift_doehlert(d, {"T": 400.0, "P": 3.0}, center_points=1)
    s2 = shift_doehlert(s1.design, {"T": 450.0, "P": 3.0}, center_points=1)
    assert len(s2.new_runs) == 3
    assert s2.design.bounds == ((400.0, 500.0), (1.0, 5.0))


def test_shift_two_steps_is_allowed_but_shares_less() -> None:
    d = doehlert_design(HEX, center_points=1, seed=0)
    s = shift_doehlert(d, {"T": 450.0, "P": 3.0}, center_points=1)
    assert len(s.reused_runs) == 1  # only the old (T=400) run lands on the new shell


def test_shift_rejects_points_off_the_lattice() -> None:
    d = doehlert_design(HEX, seed=0)
    with pytest.raises(ValueError, match="not a point of the design's lattice"):
        shift_doehlert(d, {"T": 390.0, "P": 3.0})


def test_shift_rejects_the_current_centre_and_bad_input() -> None:
    d = doehlert_design(HEX, seed=0)
    with pytest.raises(ValueError, match="nothing to shift"):
        shift_doehlert(d, {"T": 350.0, "P": 3.0})
    with pytest.raises(ValueError, match="missing factor"):
        shift_doehlert(d, {"T": 400.0})
    with pytest.raises(ValueError, match="center_points must be >= 1"):
        shift_doehlert(d, {"T": 400.0, "P": 3.0}, center_points=0)
    with pytest.raises(ValueError, match="needs a Doehlert design"):
        shift_doehlert(box_behnken_design(BOX_3), {"x": 5.0, "y": 5.0, "z": 5.0})


def test_shift_enforces_limits_on_new_runs_only() -> None:
    d = doehlert_design(HEX, center_points=1, seed=0)
    with pytest.raises(ValueError, match="T=450"):
        shift_doehlert(d, {"T": 400.0, "P": 3.0}, limits={"T": (300.0, 420.0)})
    # A limit that only the reused runs touch is fine.
    shift_doehlert(d, {"T": 400.0, "P": 3.0}, limits={"T": (350.0, 450.0)})


def test_shift_reports_the_source_row_of_each_reused_run() -> None:
    d = doehlert_design(BOX_3, seed=0)
    s = shift_doehlert(d, _shell_rows(d)[0], seed=0)
    for row in s.design.rows:
        if row["reused"]:
            src = d.rows[row["source"]]
            assert all(src[n] == pytest.approx(row[n]) for n in d.factors)
        else:
            assert row["source"] is None


def test_shift_carries_every_replicate_of_a_shared_point() -> None:
    """Replicates of a point the new design keeps are all carried, once each.

    s1 has three centre runs at T=400. Shifting back makes T=400 a shell
    point; all three measured runs stay (review of #75: replicates were
    dropped), and no previous row is used twice.
    """
    d = doehlert_design(HEX, center_points=3, seed=0)
    s1 = shift_doehlert(d, {"T": 400.0, "P": 3.0}, center_points=3)
    back = shift_doehlert(s1.design, {"T": 350.0, "P": 3.0}, center_points=3)
    at_400 = [r for r in back.design.rows if r["T"] == 400.0 and r["P"] == 3.0]
    assert len(at_400) == 3 and all(r["reused"] for r in at_400)
    sources = [r["source"] for r in back.design.rows if r["source"] is not None]
    assert len(sources) == len(set(sources))
    # Runs of s1 that are not points of the shifted-back design are reported.
    kept = set(sources)
    assert back.left_out == [i for i in range(len(s1.design)) if i not in kept]


def test_shift_keeps_all_old_centre_replicates_when_fewer_are_requested() -> None:
    d = doehlert_design(HEX, center_points=3, seed=0)
    s = shift_doehlert(d, {"T": 400.0, "P": 3.0}, center_points=1)
    at_old_centre = [r for r in s.design.rows if (r["T"], r["P"]) == (350.0, 3.0)]
    assert len(at_old_centre) == 3 and all(r["reused"] for r in at_old_centre)


def test_add_factor_keeps_every_centre_replicate() -> None:
    """Review of #75: center_points=1 dropped two measured centre runs."""
    d = doehlert_design(HEX, center_points=3, seed=0)
    a = add_doehlert_factor(d, "F", (0.0, 2.0), center_points=1)
    assert len(a.reused_runs) == len(d) == 9
    assert sum(r["is_center"] for r in a.design.rows) == 3
    assert a.left_out == []


def test_shift_rejects_a_non_finite_centre() -> None:
    d = doehlert_design(HEX, seed=0)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="must be finite"):
            shift_doehlert(d, {"T": bad, "P": 3.0})
    with pytest.raises(ValueError, match="must be numbers"):
        shift_doehlert(d, {"T": "hot", "P": 3.0})


def _rounded(design: ClassicalDesign, places: int) -> ClassicalDesign:
    rows = [
        {**{n: round(float(r[n]), places) for n in design.factors}, "is_center": r["is_center"]}
        for r in design.rows
    ]
    return ClassicalDesign(design.kind, design.factors, design.bounds, rows)


def test_shift_matches_values_rounded_in_a_spreadsheet() -> None:
    """Review of #75: P = 1.67 for 1.6667 lost its reuse."""
    d = doehlert_design({"T": (300.0, 400.0), "P": (1.0, 5.0), "F": (0.0, 2.0)}, seed=0)
    exact = [shift_doehlert(d, r, center_points=1) for r in _shell_rows(d)]
    rounded = _rounded(d, 2)
    for row, want in zip(_shell_rows(rounded), exact):
        got = shift_doehlert(rounded, row, center_points=1)
        assert len(got.reused_runs) == len(want.reused_runs)
        assert got.center == pytest.approx(want.center)


def test_shift_snaps_a_typed_centre_but_not_a_different_point() -> None:
    d = doehlert_design({"T": (300.0, 400.0), "P": (1.0, 5.0), "F": (0.0, 2.0)}, seed=0)
    # (350, 4.3333, 0) is a run of this design, typed as it shows in Excel.
    s = shift_doehlert(d, {"T": 350.0, "P": 4.33, "F": 0.0}, center_points=1)
    assert s.center["P"] == pytest.approx(4.0 + 1.0 / 3.0)
    # 2k = 6 shared points, plus the two extra replicates of the old centre.
    assert len(s.reused_runs) == 8
    with pytest.raises(ValueError, match="not a point of the design's lattice"):
        shift_doehlert(d, {"T": 380.0, "P": 3.0, "F": 1.0})


@pytest.mark.parametrize("k", range(2, 11))
def test_two_decimal_rounding_is_absorbed_on_a_unit_range(k) -> None:
    """Re-review of #75: with a 5% window, 0..1 factors rounded to 2 dp stopped
    matching from k = 6. A quarter step still absorbs it at k = 10."""
    d = doehlert_design({f"x{i}": (0.0, 1.0) for i in range(k)}, center_points=1, seed=0)
    rounded = _rounded(d, 2)
    if k < 10:  # a 10-factor design cannot take another factor
        a = add_doehlert_factor(rounded, "z", (0.0, 1.0), center_points=1)
        assert len(a.reused_runs) == len(d) and not a.left_out
    for row in _shell_rows(rounded)[:3]:
        exact = shift_doehlert(d, {n: _exact(d, row)[n] for n in d.factors}, center_points=1)
        got = shift_doehlert(rounded, row, center_points=1)
        assert len(got.reused_runs) == len(exact.reused_runs) == 2 * k
        assert got.center == pytest.approx(exact.center)


def _exact(design: ClassicalDesign, rounded_row: dict) -> dict:
    """The run of ``design`` that ``rounded_row`` is a 2-dp copy of."""
    return next(
        r
        for r in design.rows
        if all(abs(r[n] - rounded_row[n]) <= 0.005 + 1e-12 for n in design.factors)
    )


def test_reused_rows_hold_lattice_coordinates_and_name_their_source() -> None:
    """Review of #79: a run made a little off its point is listed at the point."""
    d = doehlert_design(HEX, center_points=1, seed=0)
    rows = [dict(r) for r in d.rows]
    i = next(j for j, r in enumerate(rows) if (r["T"], r["P"]) == (375.0, 1.0))
    rows[i]["T"] = 381.0  # 0.24 of the 25 K step
    off = ClassicalDesign(d.kind, d.factors, d.bounds, rows)
    s = shift_doehlert(off, {"T": 400.0, "P": 3.0}, center_points=1)
    (row,) = [r for r in s.design.rows if r["source"] == i]
    assert row["reused"] and row["T"] == pytest.approx(375.0)
    assert off.rows[row["source"]]["T"] == 381.0


def test_add_factor_matches_rounded_values() -> None:
    d = doehlert_design({"T": (300.0, 400.0), "P": (1.0, 5.0), "F": (0.0, 2.0)}, seed=0)
    a = add_doehlert_factor(_rounded(d, 2), "S", (10.0, 30.0), center_points=3)
    assert len(a.reused_runs) == len(d)
    assert len(a.new_runs) == 8


def test_limits_must_be_ordered() -> None:
    d = doehlert_design(HEX, seed=0)
    with pytest.raises(ValueError, match="finite lo < hi"):
        shift_doehlert(d, {"T": 400.0, "P": 3.0}, limits={"T": (420.0, 300.0)})


def test_shift_rejects_limits_on_unknown_factors() -> None:
    d = doehlert_design(HEX, seed=0)
    with pytest.raises(ValueError, match="unknown factor"):
        shift_doehlert(d, {"T": 400.0, "P": 3.0}, limits={"Q": (0.0, 1.0)})


# ────────────────────────── add_doehlert_factor ──────────────────────────


@pytest.mark.parametrize("k", range(2, 10))
def test_add_factor_reuses_every_run_and_adds_two_k_plus_two(k: int) -> None:
    factors = {f"x{i}": (0.0, 1.0) for i in range(k)}
    d = doehlert_design(factors, center_points=3, seed=0)
    a = add_doehlert_factor(d, "new", (10.0, 20.0), center_points=3, seed=0)
    assert len(a.reused_runs) == len(d)
    assert len(a.new_runs) == 2 * (k + 1)
    assert a.design.factors == (*d.factors, "new")
    assert all(r["new"] == 15.0 for r in a.reused_runs)
    assert sorted({r["source"] for r in a.design.rows if r["reused"]}) == list(range(len(d)))


@pytest.mark.parametrize("k", [2, 3, 4])
def test_add_factor_gives_the_same_design_as_building_it_fresh(k: int) -> None:
    factors = {f"x{i}": (0.0, 10.0) for i in range(k)}
    d = doehlert_design(factors, center_points=1, seed=0)
    a = add_doehlert_factor(d, "z", (-1.0, 1.0), center_points=1)
    fresh = doehlert_design({**factors, "z": (-1.0, 1.0)}, center_points=1)
    as_set = lambda m: sorted(tuple(np.round(r, 9)) for r in m)  # noqa: E731
    assert as_set(a.design.to_matrix()) == as_set(fresh.to_matrix())
    assert a.design.bounds == fresh.bounds
    assert a.offset == {n: 0.0 for n in a.design.factors}


def test_add_factor_new_factor_has_three_levels_on_its_bounds() -> None:
    d = doehlert_design(HEX, center_points=1, seed=0)
    a = add_doehlert_factor(d, "F", (0.1, 2.0), center_points=1, seed=0)
    assert sorted({r["F"] for r in a.design.rows}) == [0.1, 1.05, 2.0]


def test_add_factor_after_a_shift() -> None:
    d = doehlert_design(HEX, center_points=1, seed=0)
    s = shift_doehlert(d, {"T": 400.0, "P": 3.0}, center_points=1)
    a = add_doehlert_factor(s.design, "F", (0.0, 1.0), center_points=1)
    assert len(a.reused_runs) == len(s.design)
    assert a.design.bounds[0] == (350.0, 450.0)


def test_add_factor_extra_centre_replicates_are_new_runs() -> None:
    d = doehlert_design(HEX, center_points=1, seed=0)
    a = add_doehlert_factor(d, "F", (0.0, 1.0), center_points=3)
    centres = [r for r in a.design.rows if r["is_center"]]
    assert [r["reused"] for r in centres].count(True) == 1
    assert len(a.new_runs) == 6 + 2


def test_add_factor_rejects_bad_input() -> None:
    d = doehlert_design(HEX, seed=0)
    with pytest.raises(ValueError, match="already in the design"):
        add_doehlert_factor(d, "T", (0.0, 1.0))
    with pytest.raises(ValueError, match="upper bound must exceed"):
        add_doehlert_factor(d, "F", (1.0, 1.0))
    with pytest.raises(ValueError, match="needs a Doehlert design"):
        add_doehlert_factor(box_behnken_design(BOX_3), "F", (0.0, 1.0))
    ten = doehlert_design({f"x{i}": (0.0, 1.0) for i in range(10)}, seed=0)
    with pytest.raises(ValueError, match="would make 11"):
        add_doehlert_factor(ten, "F", (0.0, 1.0))


def test_add_factor_enforces_limits() -> None:
    d = doehlert_design(HEX, center_points=1, seed=0)
    with pytest.raises(ValueError, match="F=2"):
        add_doehlert_factor(d, "F", (0.0, 2.0), limits={"F": (0.0, 1.5)})


# ─────────────────────── CLI / workbook integration ───────────────────────


class TestClassicalWorkbooks:
    """The design → fill → fit loop the browser app drives, via the pure API."""

    @staticmethod
    def _new(tmp_path, template, inputs, **kw):
        from discopt.doe.cli import NewParams, do_new

        return do_new(
            NewParams(
                output=tmp_path / f"{template}.xlsx",
                n=kw.pop("n", 8),
                inputs=inputs,
                response_name="resp",
                measurement_error=1.0,
                criterion="determinant",
                seed=0,
                n_starts=1,
                template=template,
                **kw,
            )
        )

    def test_box_behnken_workbook_has_the_published_run_count(self, tmp_path) -> None:
        out = self._new(
            tmp_path,
            "box-behnken",
            [("T", 300.0, 400.0), ("P", 1.0, 5.0), ("F", 0.1, 2.0)],
            basis="quadratic",
        )
        assert len(out["new_run_ids"]) == 15
        assert out["criterion"] == "classical"
        assert out["parameter_names"] == [
            "b0",
            "b1",
            "b2",
            "b3",
            "b11",
            "b22",
            "b33",
            "b12",
            "b13",
            "b23",
        ]

    def test_doehlert_workbook_has_k_squared_plus_k_plus_centre_runs(self, tmp_path) -> None:
        out = self._new(
            tmp_path,
            "doehlert",
            [("T", 300.0, 400.0), ("P", 1.0, 5.0)],
            basis="quadratic",
        )
        assert len(out["new_run_ids"]) == 2 * 2 + 2 + 3
        assert out["criterion"] == "classical"
        assert out["n_parameters"] == 6

    def test_central_composite_supports_more_factors_than_the_rsm_templates(self, tmp_path) -> None:
        """k=4 has no response-surface-Nd template, but the quadratic basis covers it."""
        out = self._new(
            tmp_path,
            "central-composite",
            [(n, 0.0, 1.0) for n in ("a", "b", "c", "d")],
            basis="quadratic",
        )
        assert len(out["new_run_ids"]) == 2**4 + 2 * 4 + 4
        assert out["n_parameters"] == 15  # 1 + 4 main + 4 square + 6 cross

    @pytest.mark.parametrize("template", ["box-behnken", "doehlert"])
    def test_fit_recovers_a_known_quadratic(self, tmp_path, template) -> None:
        """Both designs support a full 3-factor quadratic: a noise-free fit is exact."""
        import openpyxl

        from discopt.doe.cli import do_fit

        truth = {
            "b0": 5.0,
            "b1": 0.02,
            "b2": -0.5,
            "b3": 1.5,
            "b11": -1e-4,
            "b22": 0.1,
            "b33": -0.3,
            "b12": 1e-3,
            "b13": 2e-3,
            "b23": -0.05,
        }

        def predict(T, P, F):
            return (
                truth["b0"]
                + truth["b1"] * T
                + truth["b2"] * P
                + truth["b3"] * F
                + truth["b11"] * T * T
                + truth["b22"] * P * P
                + truth["b33"] * F * F
                + truth["b12"] * T * P
                + truth["b13"] * T * F
                + truth["b23"] * P * F
            )

        out = self._new(
            tmp_path,
            template,
            [("T", 300.0, 400.0), ("P", 1.0, 5.0), ("F", 0.1, 2.0)],
            basis="quadratic",
        )
        path = out["workbook_path"]

        book = openpyxl.load_workbook(path)
        sheet = book["runs"]
        headers = [c.value for c in sheet[1]]
        resp_col = headers.index("resp") + 1
        for row in sheet.iter_rows(min_row=2):
            values = dict(zip(headers, [c.value for c in row]))
            if values.get("run_id") is None:
                continue
            row[resp_col - 1].value = predict(values["T"], values["P"], values["F"])
        book.save(path)

        fitted = do_fit({"workbook": path})
        estimates = {p["name"]: p["estimate"] for p in fitted["parameters"]}
        for name, expected in truth.items():
            assert estimates[name] == pytest.approx(expected, rel=1e-6, abs=1e-9)
        assert fitted["objective"] < 1e-18
        # `extend` has no meaning for a closed-form design, so don't suggest it.
        assert "anova" in fitted["next_command"]

    def test_extend_augments_through_the_regression_basis(self, tmp_path) -> None:
        # There is no Experiment to rebuild for a classical design, but `extend`
        # no longer needs one: it augments through the recorded basis. (The
        # detailed checks live in test_doe_cli_followups.py.)
        from discopt.doe.cli import ExtendParams, do_extend

        out = self._new(
            tmp_path, "central-composite", [("a", 0.0, 1.0), ("b", 0.0, 1.0)], basis="quadratic"
        )
        ext = do_extend(ExtendParams(workbook=Path(out["workbook_path"]), n=2, n_starts=1))
        assert len(ext["designs"]) == 2
        assert ext["precision_gain"] > 1.0

    def test_rebuild_experiment_still_explains_the_classical_case(self, tmp_path) -> None:
        from discopt.doe.workbook import Workbook

        out = self._new(
            tmp_path, "central-composite", [("a", 0.0, 1.0), ("b", 0.0, 1.0)], basis="quadratic"
        )
        with pytest.raises(ValueError, match="classical design template"):
            Workbook.open(Path(out["workbook_path"])).rebuild_experiment()

    def test_latin_hypercube_defaults_to_a_linear_basis(self, tmp_path) -> None:
        out = self._new(
            tmp_path, "latin-hypercube", [("x", 0.0, 10.0), ("z", 0.0, 10.0)], n=12, basis="linear"
        )
        assert len(out["new_run_ids"]) == 12
        assert out["parameter_names"] == ["b0", "b1", "b2"]

    def test_generator_validation_surfaces_as_a_cli_error(self, tmp_path) -> None:
        from discopt.doe.cli import DoEError

        with pytest.raises(DoEError, match="3 to 5 factors"):
            self._new(tmp_path, "box-behnken", [("a", 0.0, 1.0), ("b", 0.0, 1.0)])
