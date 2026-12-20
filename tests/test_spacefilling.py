"""Tests for maximin Latin hypercubes, quasi-random designs and space-filling metrics."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from discopt.doe.classical import latin_hypercube_design
from discopt.doe.spacefilling import quasi_random_design, space_filling_metrics

FACTORS = {f"x{i}": (0.0, 1.0) for i in range(4)}


def _is_latin(u: np.ndarray) -> bool:
    n = u.shape[0]
    return all(
        sorted(np.floor(u[:, j] * n).astype(int)) == list(range(n)) for j in range(u.shape[1])
    )


def test_maximin_lhs_is_latin_and_spreads_runs_further_apart() -> None:
    plain, maximin = [], []
    for seed in range(10):
        d0 = latin_hypercube_design(FACTORS, 30, optimize=False, seed=seed)
        d1 = latin_hypercube_design(FACTORS, 30, optimize="maximin", seed=seed)
        assert _is_latin(d1.to_unit_matrix())
        plain.append(d0.metrics()["min_distance"])
        maximin.append(d1.metrics()["min_distance"])
    assert np.mean(maximin) > 1.5 * np.mean(plain)


def test_maximin_is_reproducible() -> None:
    a = latin_hypercube_design(FACTORS, 20, optimize="maximin", seed=4).to_matrix()
    b = latin_hypercube_design(FACTORS, 20, optimize="maximin", seed=4).to_matrix()
    np.testing.assert_array_equal(a, b)


def test_optimize_true_still_means_discrepancy() -> None:
    a = latin_hypercube_design(FACTORS, 16, optimize=True, seed=1).to_matrix()
    b = latin_hypercube_design(FACTORS, 16, optimize="discrepancy", seed=1).to_matrix()
    np.testing.assert_array_equal(a, b)


def test_bad_optimize_value_is_rejected() -> None:
    with pytest.raises(ValueError, match="optimize"):
        latin_hypercube_design(FACTORS, 8, optimize="best")


def test_unit_matrix_scales_by_bounds() -> None:
    d = latin_hypercube_design({"T": (300.0, 400.0), "P": (1.0, 5.0)}, 10, seed=0)
    u = d.to_unit_matrix()
    np.testing.assert_allclose(u[:, 0], (d.to_matrix()[:, 0] - 300.0) / 100.0)
    assert u.min() >= 0.0 and u.max() <= 1.0


def test_metrics_match_hand_computation() -> None:
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.5]])
    m = space_filling_metrics(x)
    assert m["min_distance"] == pytest.approx(0.5)
    assert m["mean_min_distance"] == pytest.approx((0.5 + 1.0 + 0.5) / 3)
    d = np.array([1.0, 0.5, np.hypot(1.0, 0.5)])
    assert m["phi_p"] == pytest.approx(np.sum(d**-15.0) ** (1 / 15.0))
    assert m["max_projection_gap"] == pytest.approx([1.0, 0.5])
    from scipy.stats import qmc

    assert m["centered_discrepancy"] == pytest.approx(qmc.discrepancy(x, method="CD"))


def test_metrics_scale_raw_matrices_and_name_design_factors() -> None:
    raw = np.array([[300.0, 1.0], [400.0, 5.0]])
    m = space_filling_metrics(raw, bounds=[(300.0, 400.0), (1.0, 5.0)])
    assert m["min_distance"] == pytest.approx(np.sqrt(2.0))
    d = latin_hypercube_design({"T": (300.0, 400.0), "P": (1.0, 5.0)}, 8, seed=0)
    assert set(d.metrics()["max_projection_gap"]) == {"T", "P"}


def test_discrepancy_is_nan_outside_the_unit_cube() -> None:
    m = space_filling_metrics(np.array([[-0.5, 0.2], [0.4, 0.9]]))
    assert np.isnan(m["centered_discrepancy"])


def test_sobol_power_of_two_is_balanced() -> None:
    d = quasi_random_design(FACTORS, 64, method="sobol", seed=0)
    assert d.kind == "sobol" and len(d) == 64
    u = d.to_unit_matrix()
    # A (t, m, s)-net: each factor's projection has one point per 1/64 interval.
    for j in range(u.shape[1]):
        assert sorted(np.floor(u[:, j] * 64).astype(int)) == list(range(64))


def test_sobol_non_power_of_two_warns_and_halton_does_not() -> None:
    with pytest.warns(UserWarning, match="powers of two"):
        quasi_random_design(FACTORS, 50, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = quasi_random_design(FACTORS, 50, method="halton", seed=0)
    assert d.kind == "halton" and len(d) == 50


def test_quasi_random_respects_bounds_and_method_names() -> None:
    d = quasi_random_design({"T": (300.0, 400.0)}, 16, seed=2)
    x = d.to_matrix()
    assert x.min() >= 300.0 and x.max() <= 400.0
    with pytest.raises(ValueError, match="method"):
        quasi_random_design(FACTORS, 8, method="grid")


def test_metrics_warn_on_natural_units_without_bounds() -> None:
    from discopt.doe import space_filling_metrics

    with pytest.warns(UserWarning, match="bounds"):
        space_filling_metrics([[300.0, 1.0], [400.0, 5.0], [350.0, 3.0]])
    m = space_filling_metrics(
        [[300.0, 1.0], [400.0, 5.0], [350.0, 3.0]], bounds=[(300.0, 400.0), (1.0, 5.0)]
    )
    assert m["min_distance"] == pytest.approx(np.sqrt(0.5))


# ──────────────────────────────────────────────────────────────────
# MaxPro
# ──────────────────────────────────────────────────────────────────


def test_maxpro_criterion_matches_hand_computation() -> None:
    from discopt.doe import maxpro_criterion

    x = np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 0.25]])
    pairs = [(0.5, 1.0), (1.0, 0.25), (0.5, 0.75)]
    mean = np.mean([1.0 / (a * a * b * b) for a, b in pairs])
    assert maxpro_criterion(x) == pytest.approx(mean ** (1 / 2))
    # The metric dict carries the same number.
    assert space_filling_metrics(x)["maxpro"] == pytest.approx(maxpro_criterion(x))


def test_maxpro_criterion_is_infinite_when_runs_share_a_value() -> None:
    from discopt.doe import maxpro_criterion

    # A 2x2 factorial: every pair agrees in one factor.
    assert maxpro_criterion([[0, 0], [0, 1], [1, 0], [1, 1]]) == np.inf
    assert maxpro_criterion([[300.0, 1.0], [400.0, 5.0]], bounds=[(300, 400), (1, 5)]) > 0


def test_maxpro_criterion_refuses_raw_units_and_nan_like_the_discrepancy() -> None:
    from discopt.doe import design_discrepancy, maxpro_criterion

    for score in (maxpro_criterion, design_discrepancy):
        # Only the error, which says to pass bounds: a warning that the
        # scores "assume unit-cube coordinates" would contradict it.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="cube.*bounds="):
                score([[2.0, 3.0], [5.0, 7.0]])
        with pytest.raises(ValueError, match="finite"):
            score([[0.1, np.nan], [0.5, 0.7]])


def test_maxpro_latin_design_is_a_midpoint_latin_hypercube() -> None:
    from discopt.doe import maxpro_design

    d = maxpro_design(FACTORS, 12, latin=True, seed=0)
    u = d.to_unit_matrix()
    assert d.kind == "maxpro" and len(d) == 12
    assert _is_latin(u)
    for j in range(u.shape[1]):
        np.testing.assert_allclose(np.sort(u[:, j]), (np.arange(12) + 0.5) / 12)


def test_maxpro_beats_plain_and_maximin_latin_hypercubes_on_its_criterion() -> None:
    from discopt.doe import maxpro_criterion, maxpro_design

    plain, maximin, mp = [], [], []
    for seed in range(4):
        plain.append(
            maxpro_criterion(latin_hypercube_design(FACTORS, 16, optimize=False, seed=seed))
        )
        maximin.append(
            maxpro_criterion(latin_hypercube_design(FACTORS, 16, optimize="maximin", seed=seed))
        )
        mp.append(maxpro_criterion(maxpro_design(FACTORS, 16, latin=True, seed=seed)))
    assert np.mean(mp) < 0.6 * np.mean(plain)
    assert np.mean(mp) < np.mean(maximin)


def test_maxpro_spreads_runs_in_two_factor_projections() -> None:
    """The point of MaxPro: runs stay apart in every pair of factors, not just overall."""
    import itertools

    from discopt.doe import maxpro_design

    def projected_min_distance(u: np.ndarray) -> float:
        vals = []
        for a, b in itertools.combinations(range(u.shape[1]), 2):
            m = space_filling_metrics(u[:, [a, b]])
            vals.append(m["min_distance"])
        return float(np.mean(vals))

    f5 = {f"x{i}": (0.0, 1.0) for i in range(5)}
    maximin = [
        projected_min_distance(
            latin_hypercube_design(f5, 20, optimize="maximin", seed=s).to_unit_matrix()
        )
        for s in range(3)
    ]
    mp = [projected_min_distance(maxpro_design(f5, 20, seed=s).to_unit_matrix()) for s in range(3)]
    assert np.mean(mp) > 1.2 * np.mean(maximin)


def test_continuous_maxpro_improves_on_the_latin_version() -> None:
    from discopt.doe import maxpro_criterion, maxpro_design

    for seed in range(3):
        latin = maxpro_design(FACTORS, 15, latin=True, seed=seed)
        free = maxpro_design(FACTORS, 15, seed=seed)
        assert maxpro_criterion(free) < maxpro_criterion(latin)
        u = free.to_unit_matrix()
        assert u.min() >= 0.0 and u.max() <= 1.0


def test_maxpro_respects_bounds_is_reproducible_and_validates() -> None:
    from discopt.doe import maxpro_design

    f = {"T": (300.0, 400.0), "P": (1.0, 5.0), "F": (0.1, 2.0)}
    a = maxpro_design(f, 10, seed=3)
    b = maxpro_design(f, 10, seed=3)
    np.testing.assert_array_equal(a.to_matrix(), b.to_matrix())
    x = a.to_matrix()
    assert np.all(x >= [300.0, 1.0, 0.1]) and np.all(x <= [400.0, 5.0, 2.0])
    assert not any(r["is_center"] for r in a.rows)
    with pytest.raises(ValueError, match="n must be"):
        maxpro_design(f, 1)
    with pytest.raises(ValueError, match="n_starts"):
        maxpro_design(f, 5, n_starts=0)
    with pytest.raises(ValueError, match="polish_iter"):
        maxpro_design(f, 5, polish_iter=-1)


def test_maxpro_with_one_factor_polishes_to_the_ends_unless_latin() -> None:
    from discopt.doe import maxpro_criterion, maxpro_design

    latin = maxpro_design({"T": (0.0, 1.0)}, 5, latin=True, seed=0)
    np.testing.assert_allclose(np.sort(latin.to_unit_matrix()[:, 0]), [0.1, 0.3, 0.5, 0.7, 0.9])
    free = maxpro_design({"T": (0.0, 1.0)}, 5, seed=0)
    u = np.sort(free.to_unit_matrix()[:, 0])
    assert u[0] == pytest.approx(0.0, abs=1e-6) and u[-1] == pytest.approx(1.0, abs=1e-6)
    assert maxpro_criterion(free) < maxpro_criterion(latin)


def test_maxpro_polish_can_be_capped_and_is_skipped_by_default_for_large_n() -> None:
    from discopt.doe import maxpro_design
    from discopt.doe.spacefilling import _MAXPRO_POLISH_AUTO_MAX_N

    f2 = {"a": (0.0, 1.0), "b": (0.0, 1.0)}
    latin = maxpro_design(f2, 12, latin=True, seed=2).to_matrix()
    # polish_iter=0 stops at the annealed Latin design.
    np.testing.assert_array_equal(maxpro_design(f2, 12, polish_iter=0, seed=2).to_matrix(), latin)
    n = _MAXPRO_POLISH_AUTO_MAX_N + 1
    with pytest.warns(UserWarning, match="skipping the continuous MaxPro polish"):
        big = maxpro_design(f2, n, n_starts=1, seed=0)
    np.testing.assert_array_equal(
        big.to_matrix(), maxpro_design(f2, n, latin=True, n_starts=1, seed=0).to_matrix()
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        maxpro_design(f2, n, latin=True, n_starts=1, seed=0)


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (lambda m, u: m(FACTORS, 5.7), ValueError, "whole number"),
        (lambda m, u: m(FACTORS, True), TypeError, "integer"),
        (lambda m, u: m(FACTORS, "8"), TypeError, "integer"),
        (lambda m, u: u(FACTORS, 4, levels=2.9), ValueError, "whole number"),
        (lambda m, u: u(FACTORS, 8, n_iter=-5), ValueError, "n_iter"),
        (lambda m, u: u(FACTORS, 8.0 + 0.5), ValueError, "whole number"),
    ],
)
def test_counts_are_not_silently_coerced(call, error, match) -> None:
    from discopt.doe import maxpro_design, uniform_design

    with pytest.raises(error, match=match):
        call(maxpro_design, uniform_design)


def test_whole_number_floats_and_numpy_ints_are_accepted() -> None:
    from discopt.doe import maxpro_design, uniform_design

    assert len(maxpro_design(FACTORS, 6.0, seed=0)) == 6
    assert len(uniform_design(FACTORS, np.int64(8), levels=np.int64(4), seed=0)) == 8


def test_latin_hypercube_maxpro_option_is_the_latin_maxpro_design() -> None:
    from discopt.doe import maxpro_design

    a = latin_hypercube_design(FACTORS, 10, optimize="maxpro", seed=5)
    b = maxpro_design(FACTORS, 10, latin=True, seed=5)
    assert a.kind == "latin-hypercube"
    np.testing.assert_array_equal(a.to_matrix(), b.to_matrix())


# ──────────────────────────────────────────────────────────────────
# Discrepancies and uniform designs
# ──────────────────────────────────────────────────────────────────

_SCIPY_CODES = {"centered": "CD", "wrap-around": "WD", "mixture": "MD"}


@pytest.mark.parametrize("method", sorted(_SCIPY_CODES))
def test_design_discrepancy_matches_scipy(method: str) -> None:
    from scipy.stats import qmc

    from discopt.doe import design_discrepancy

    x = np.random.default_rng(0).random((11, 3))
    assert design_discrepancy(x, method=method) == pytest.approx(
        qmc.discrepancy(x, method=_SCIPY_CODES[method])
    )


def test_design_discrepancy_scales_and_validates() -> None:
    from discopt.doe import design_discrepancy

    raw = [[300.0, 1.0], [350.0, 3.0], [400.0, 5.0]]
    unit = [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]
    assert design_discrepancy(raw, bounds=[(300, 400), (1, 5)]) == pytest.approx(
        design_discrepancy(unit)
    )
    assert design_discrepancy(unit, method="CD") == design_discrepancy(unit)
    with pytest.raises(ValueError, match="discrepancy must be"):
        design_discrepancy(unit, method="star")
    with pytest.raises(ValueError, match="unit cube"):
        design_discrepancy([[-0.5, 0.2], [0.4, 0.9]])


@pytest.mark.parametrize("method", sorted(_SCIPY_CODES))
def test_incremental_discrepancy_tracks_swaps_exactly(method: str) -> None:
    """The O(n) swap update used by the uniform-design search equals a recomputation."""
    from scipy.stats import qmc

    from discopt.doe.spacefilling import _Discrepancy

    rng = np.random.default_rng(1)
    d = _Discrepancy(rng.random((9, 4)), method)
    assert d.value == pytest.approx(qmc.discrepancy(d.x, method=_SCIPY_CODES[method]))
    for _ in range(40):
        a, b = rng.choice(9, 2, replace=False)
        j = int(rng.integers(4))
        before = d.value
        delta, state = d.swap_delta(a, b, j)
        d.apply(a, b, j, state)
        assert d.value - before == pytest.approx(delta, abs=1e-12)
        assert d.value == pytest.approx(
            qmc.discrepancy(d.x, method=_SCIPY_CODES[method]), abs=1e-12
        )


def _is_balanced(u: np.ndarray, q: int) -> bool:
    expected = (2 * np.arange(q) + 1) / (2 * q)
    n = u.shape[0]
    for j in range(u.shape[1]):
        vals, counts = np.unique(np.round(u[:, j], 12), return_counts=True)
        if not np.allclose(vals, expected) or not np.all(counts == n // q):
            return False
    return True


@pytest.mark.parametrize(("n", "q"), [(12, 12), (12, 4), (20, 5), (9, 3)])
def test_uniform_design_is_u_type(n: int, q: int) -> None:
    from discopt.doe import uniform_design

    d = uniform_design(FACTORS, n, levels=q, seed=0)
    assert d.kind == "uniform" and len(d) == n
    assert _is_balanced(d.to_unit_matrix(), q)


def test_uniform_design_levels_sit_at_interval_centres_in_natural_units() -> None:
    from discopt.doe import uniform_design

    d = uniform_design({"T": (300.0, 400.0), "P": (1.0, 5.0)}, 8, levels=4, seed=0)
    assert sorted({r["T"] for r in d.rows}) == [312.5, 337.5, 362.5, 387.5]
    assert sorted({r["P"] for r in d.rows}) == [1.5, 2.5, 3.5, 4.5]


def test_uniform_design_finds_the_exhaustive_optimum_on_a_small_case() -> None:
    import itertools

    from discopt.doe import design_discrepancy, uniform_design

    q, n = 4, 8
    levels = (2 * np.arange(q) + 1) / (2 * q)
    first = np.repeat(np.arange(q), n // q)
    best = min(
        design_discrepancy(levels[np.column_stack([first, np.array(p)])])
        for p in set(itertools.permutations(first))
    )
    for seed in range(3):
        d = uniform_design({"a": (0.0, 1.0), "b": (0.0, 1.0)}, n, levels=q, seed=seed)
        assert design_discrepancy(d) == pytest.approx(best)


@pytest.mark.parametrize("method", sorted(_SCIPY_CODES))
def test_uniform_design_beats_random_balanced_designs(method: str) -> None:
    from discopt.doe import design_discrepancy, uniform_design

    f3 = {f"x{i}": (0.0, 1.0) for i in range(3)}
    rng = np.random.default_rng(7)
    for n, q in [(12, 12), (12, 4)]:
        levels = (2 * np.arange(q) + 1) / (2 * q)
        base = np.repeat(np.arange(q), n // q)
        random_best = min(
            design_discrepancy(
                levels[np.column_stack([rng.permutation(base) for _ in range(3)])], method=method
            )
            for _ in range(30)
        )
        ud = design_discrepancy(
            uniform_design(f3, n, levels=q, discrepancy=method, seed=0), method=method
        )
        assert ud < random_best


def test_uniform_design_is_more_uniform_than_an_optimized_latin_hypercube() -> None:
    from discopt.doe import design_discrepancy, uniform_design

    f3 = {f"x{i}": (0.0, 1.0) for i in range(3)}
    lhs = np.mean([design_discrepancy(latin_hypercube_design(f3, 16, seed=s)) for s in range(5)])
    assert design_discrepancy(uniform_design(f3, 16, seed=0)) < lhs


def test_uniform_design_search_improves_on_its_start_and_is_reproducible() -> None:
    from discopt.doe import design_discrepancy, uniform_design

    f3 = {f"x{i}": (0.0, 1.0) for i in range(3)}
    start = uniform_design(f3, 12, levels=4, n_iter=0, seed=0)
    searched = uniform_design(f3, 12, levels=4, seed=0)
    assert _is_balanced(start.to_unit_matrix(), 4)
    assert design_discrepancy(searched) < design_discrepancy(start)
    np.testing.assert_array_equal(
        searched.to_matrix(), uniform_design(f3, 12, levels=4, seed=0).to_matrix()
    )


def test_uniform_design_one_factor_and_validation() -> None:
    from discopt.doe import uniform_design

    one = uniform_design({"T": (0.0, 1.0)}, 5, seed=0).to_unit_matrix()[:, 0]
    np.testing.assert_allclose(np.sort(one), [0.1, 0.3, 0.5, 0.7, 0.9])
    with pytest.raises(ValueError, match="divide"):
        uniform_design(FACTORS, 10, levels=4)
    with pytest.raises(ValueError, match="levels must be >= 2"):
        uniform_design(FACTORS, 10, levels=1)
    with pytest.raises(ValueError, match="n must be"):
        uniform_design(FACTORS, 1)
    with pytest.raises(ValueError, match="discrepancy must be"):
        uniform_design(FACTORS, 8, discrepancy="star")
