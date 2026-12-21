"""Tests for E(s^2)-optimal two-level supersaturated designs."""

from __future__ import annotations

import numpy as np
import pytest

import discopt.doe as doe
from discopt.doe.supersaturated import (
    _lin_half_fraction,
    supersaturated_design,
    supersaturated_matrix,
    supersaturated_metrics,
)


@pytest.mark.parametrize("n, k", [(6, 10), (8, 14), (12, 22)])
def test_lin_sizes_attain_the_lower_bound(n, k):
    m = supersaturated_metrics(supersaturated_matrix(n, k, seed=0))
    assert m.balanced
    assert m.efficiency == pytest.approx(1.0)


def test_lin_half_fraction_is_balanced_with_no_full_aliasing():
    L = _lin_half_fraction(12)
    assert L.shape == (12, 22)
    m = supersaturated_metrics(L)
    assert m.balanced and m.max_abs_s < 12


def test_regular_hadamard_is_not_used_as_warm_start():
    assert _lin_half_fraction(8) is None  # 16 is a power of two -> regular


@pytest.mark.parametrize("n, k", [(10, 30), (16, 30), (12, 40)])
def test_exchange_is_balanced_near_bound_and_never_fully_aliased(n, k):
    m = supersaturated_metrics(supersaturated_matrix(n, k, seed=1))
    assert m.balanced
    assert m.max_abs_s < n
    assert m.efficiency > 0.9


def test_reproducible_with_seed():
    a = supersaturated_matrix(10, 20, seed=3)
    b = supersaturated_matrix(10, 20, seed=3)
    np.testing.assert_array_equal(a, b)


def test_design_object_maps_levels_and_randomizes():
    factors = {f"x{i}": ("lo", "hi") for i in range(14)}
    d = supersaturated_design(factors, 8, seed=0)
    assert len(d) == 8
    assert sorted(r["run_order"] for r in d.rows) == list(range(8))
    assert {r["x0"] for r in d.rows} == {"lo", "hi"}
    assert supersaturated_metrics(d).efficiency == pytest.approx(1.0)


@pytest.mark.parametrize(
    "n, k, msg",
    [
        (7, 10, "even"),
        (4, 6, "even and >= 6"),  # 4 runs hold only 3 distinct balanced columns
        (6, 11, "at most 10 distinct"),
        (12, 8, "n_factors >= n_runs"),
    ],
)
def test_invalid_sizes(n, k, msg):
    with pytest.raises(ValueError, match=msg):
        supersaturated_matrix(n, k)


def test_public_exports():
    assert doe.supersaturated_design is supersaturated_design
    assert "supersaturated_metrics" in dir(doe)


# --------------------------------------------------------------------------
# lasso_screening


def _simulate(design, coefs, sigma=0.5, seed=0):
    rng = np.random.default_rng(seed)
    for r in design.rows:
        r["y"] = 10 + sum(c * r[f] for f, c in coefs.items()) + rng.normal(0, sigma)
    return design


def test_lasso_recovers_sparse_active_set():
    d = supersaturated_design({f"x{i}": (-1, 1) for i in range(22)}, 12, seed=0)
    _simulate(d, {"x2": 3.0, "x7": -2.5, "x15": 2.0})
    res = doe.lasso_screening(d, "y")
    # Every real factor is found; at this noise level an inert one may come
    # along (about 0.01 per inert factor in simulations).
    assert {"x2", "x7", "x15"} <= set(res.active)
    assert len(res.active) <= 4
    by = {e["factor"]: e for e in res.effects}
    # effect = high mean - low mean = 2 * coefficient; the refit is unshrunken
    assert by["x2"]["effect"] == pytest.approx(6.0, abs=1.0)
    assert by["x7"]["effect"] == pytest.approx(-5.0, abs=1.0)
    assert abs(by["x2"]["lasso_effect"]) < abs(by["x2"]["effect"])
    assert res.active[0] == "x2"  # sorted by |effect|
    assert res.selection == "aicc"
    assert np.all(np.diff(res.alphas) < 0)
    np.testing.assert_allclose(res.path[0], 0.0)  # alpha_max zeroes everything


def test_lasso_matches_soft_thresholding_on_orthogonal_columns():
    from discopt.doe.screening_designs import plackett_burman_design

    d = plackett_burman_design({f"x{i}": (-1, 1) for i in range(11)}, seed=0)
    rng = np.random.default_rng(1)
    for r in d.rows:
        r["y"] = 2 * r["x0"] - r["x3"] + rng.normal(0, 0.3)
    alpha = 0.4
    res = doe.lasso_screening(d, "y", alpha=alpha)
    X = np.array([[r[f] for f in d.factors] for r in d.rows], float)
    y = np.array([r["y"] for r in d.rows])
    ols = X.T @ (y - y.mean()) / len(y)
    soft = np.sign(ols) * np.maximum(np.abs(ols) - alpha, 0)
    np.testing.assert_allclose(res.path[0], 2 * soft, atol=1e-8)
    assert res.selection == "fixed"


def test_rows_and_categorical_levels_match_design_input():
    names = [f"f{i}" for i in range(10)]
    d = supersaturated_design({n: ("A", "B") for n in names}, 6, seed=0)
    for r in d.rows:
        r["y"] = 4.0 * (r["f1"] == "B") + 0.01 * r["run_order"]
    via_design = doe.lasso_screening(d, "y")
    via_rows = doe.lasso_screening(d.rows, "y", names, {n: ("A", "B") for n in names})
    assert via_design.active == via_rows.active == ("f1",)
    assert via_design.effects[0]["effect"] == pytest.approx(4.0, abs=0.2)
    np.testing.assert_allclose(via_design.predict(d.rows), [r["y"] for r in d.rows], atol=0.2)


def test_selection_options_and_max_active():
    d = supersaturated_design({f"x{i}": (-1, 1) for i in range(22)}, 12, seed=0)
    _simulate(d, {"x2": 3.0, "x7": -2.5, "x15": 2.0}, seed=2)
    assert len(doe.lasso_screening(d, "y", max_active=2).active) <= 2
    for sel in ("bic", "ebic"):
        res = doe.lasso_screening(d, "y", selection=sel)
        assert res.selection == sel
        assert {"x2", "x7"} <= set(res.active)


def test_pruning_removes_spurious_factors_without_losing_real_ones():
    """One strong factor: AICc alone over-selects; pruning keeps exactly it."""
    d = supersaturated_design({f"x{i}": (-1, 1) for i in range(22)}, 12, seed=0)
    raw_extra = pruned_extra = 0
    for seed in range(20):
        _simulate(d, {"x5": 4.0}, sigma=1.5, seed=seed)
        raw = doe.lasso_screening(d, "y", prune=None)
        pruned = doe.lasso_screening(d, "y")
        assert "x5" in raw.active and "x5" in pruned.active
        assert set(pruned.active) | set(pruned.dropped) == set(raw.active)
        raw_extra += len(raw.active) - 1
        pruned_extra += len(pruned.active) - 1
    assert raw.dropped == ()
    assert 2 * pruned_extra < raw_extra


def test_path_stops_past_twice_max_active():
    d = supersaturated_design({f"x{i}": (-1, 1) for i in range(22)}, 12, seed=0)
    _simulate(d, {"x2": 3.0}, seed=0)
    res = doe.lasso_screening(d, "y", max_active=3)
    assert len(res.alphas) == res.path.shape[0] == len(res.criterion)
    assert np.count_nonzero(res.path[-2]) <= 6


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        ({"selection": "cv"}, "selection"),
        ({"alpha": -1.0}, "alpha"),
        ({"max_active": 0}, "max_active"),
        ({"prune": 1.5}, "prune"),
    ],
)
def test_lasso_invalid_arguments(kwargs, msg):
    d = _simulate(supersaturated_design({f"x{i}": (-1, 1) for i in range(10)}, 6, seed=0), {})
    with pytest.raises(ValueError, match=msg):
        doe.lasso_screening(d, "y", **kwargs)


def test_unknown_level_is_rejected():
    rows = [
        {"a": "lo", "b": 1, "y": 1.0},
        {"a": "hi", "b": -1, "y": 2.0},
        {"a": "mid", "b": 1, "y": 3},
    ]
    with pytest.raises(ValueError, match="neither level"):
        doe.lasso_screening(rows, "y", levels={"a": ("lo", "hi")})


# --------------------------------------------------------------------------
# review follow-ups


def _matrix_rows(X, y):
    names = [f"x{j}" for j in range(X.shape[1])]
    rows = [
        {**{f: int(X[i, j]) for j, f in enumerate(names)}, "y": float(y[i])} for i in range(len(y))
    ]
    return rows, names, {f: (-1, 1) for f in names}


@pytest.mark.parametrize(
    "n, k, coefs, jitter",
    [
        (6, 10, {0: 3.0}, 0.0),
        (12, 20, {0: 3.0, 4: -2.0}, 0.0),
        (12, 20, {0: 3.0}, 1e-9),
    ],
)
def test_noiseless_response_finds_the_exact_model(n, k, coefs, jitter):
    X = supersaturated_matrix(n, k, seed=0)
    y = 10 + sum(c * X[:, j] for j, c in coefs.items()) + jitter * np.arange(n)
    rows, names, levels = _matrix_rows(X, y)
    for search in ("subsets", "path"):
        res = doe.lasso_screening(rows, "y", names, levels, search=search)
        assert set(res.active) == {names[j] for j in coefs}, search
    by = {e["factor"]: e for e in res.effects}
    for j, c in coefs.items():
        assert by[names[j]]["effect"] == pytest.approx(2 * c, abs=1e-6)
        assert by[names[j]]["p"] < 1e-6


def test_subset_search_finds_factors_the_path_hides():
    # Effects of 10 noise SDs: on this path an inert factor enters ahead of
    # the real ones and the true triple never appears at a scorable size.
    X = supersaturated_matrix(12, 20, seed=0)
    rng = np.random.default_rng(12)
    act = sorted(rng.choice(20, 3, replace=False))
    b = np.zeros(20)
    b[act] = 10 * rng.choice([-1, 1], 3)
    y = 10 + X @ b + rng.normal(size=12)
    rows, names, levels = _matrix_rows(X, y)
    truth = {names[j] for j in act}
    assert not truth <= set(doe.lasso_screening(rows, "y", names, levels, search="path").active)
    assert set(doe.lasso_screening(rows, "y", names, levels).active) == truth


def test_lasso_rejects_unusable_data():
    X = supersaturated_matrix(12, 20, seed=0)
    rows, names, levels = _matrix_rows(X, X[:, 0] * 3.0)
    with pytest.raises(ValueError, match="need at least 5 runs"):
        doe.lasso_screening(rows[:4], "y", names, levels)  # default max_active 1
    with pytest.raises(ValueError, match="need at least 8 runs"):
        doe.lasso_screening(rows[:7], "y", names, levels, max_active=4)
    for bad in (None, float("nan"), "n/a"):
        broken = [dict(r) for r in rows]
        broken[3]["y"] = bad
        with pytest.raises(ValueError, match="run 4 has no numeric 'y'"):
            doe.lasso_screening(broken, "y", names, levels)
    noisy, *_ = _matrix_rows(X, np.random.default_rng(0).normal(size=12))
    with pytest.raises(ValueError, match="use a larger alpha"):
        doe.lasso_screening(noisy[:6], "y", names, levels, alpha=1e-6)
    with pytest.raises(ValueError, match="search must be"):
        doe.lasso_screening(rows, "y", names, levels, search="all")


@pytest.mark.parametrize(
    "n, k, bound",
    [
        (6, 6, 4.0),  # n = 2 mod 4: every |s| >= 2
        (6, 7, 4.0),
        (6, 10, 4.0),
        (8, 8, 48 / 28),  # n = 0 mod 4: sum s^2 a multiple of 16
        (12, 22, 1584 / 231),  # Lin: attains the plain bound
    ],
)
def test_lower_bound_respects_the_values_s_can_take(n, k, bound):
    m = supersaturated_metrics(supersaturated_matrix(n, k, seed=0))
    assert m.lower_bound == pytest.approx(bound)
    assert m.efficiency <= 1.0 + 1e-12
    if n % 4 == 2:
        assert m.efficiency == pytest.approx(1.0)  # every |s| = 2 is optimal


@pytest.mark.parametrize("n, k", [(14, 26), (16, 30), (22, 42), (24, 46)])
def test_paley_lin_starts_attain_the_bound(n, k):
    m = supersaturated_metrics(supersaturated_matrix(n, k, seed=0))
    assert m.balanced and m.max_abs_s < n
    assert m.efficiency == pytest.approx(1.0)


@pytest.mark.parametrize("n, k", [(8, 22), (8, 35), (10, 60), (12, 100)])
def test_large_k_avoids_full_aliasing_up_to_the_limit(n, k):
    m = supersaturated_metrics(supersaturated_matrix(n, k, seed=0))
    assert m.balanced and m.max_abs_s < n


@pytest.mark.slow
def test_pure_noise_rarely_reports_a_factor():
    # With nothing active, the default (subset search, pruning at 0.01 / k)
    # should report a factor in only a few percent of experiments.
    X = supersaturated_matrix(12, 22, seed=0)
    rng = np.random.default_rng(0)
    reported = 0
    for _ in range(100):
        rows, names, levels = _matrix_rows(X, 10 + rng.normal(size=12))
        res = doe.lasso_screening(rows, "y", names, levels)
        reported += bool(res.active)
        assert res.prune == pytest.approx(0.01 / 22)
    assert reported <= 10


def test_default_prune_depends_on_the_search():
    X = supersaturated_matrix(12, 20, seed=0)
    rows, names, levels = _matrix_rows(X, 10 + 3 * X[:, 0])
    assert doe.lasso_screening(rows, "y", names, levels).prune == pytest.approx(0.01 / 20)
    assert doe.lasso_screening(rows, "y", names, levels, search="path").prune == 0.01
    assert doe.lasso_screening(rows, "y", names, levels, prune=None).prune is None
    with pytest.raises(ValueError, match="'auto'"):
        doe.lasso_screening(rows, "y", names, levels, prune="strict")


def test_noiseless_recovery_near_max_active():
    # Every set is scored when they all fit in the budget, so a factor that
    # enters the path late is still found.
    X = supersaturated_matrix(12, 20, seed=0)
    rng = np.random.default_rng(1)
    for _ in range(20):
        act = sorted(rng.choice(20, 4, replace=False))
        y = 10 + X[:, act] @ (rng.choice([-1, 1], 4) * rng.uniform(1, 3, 4))
        rows, names, levels = _matrix_rows(X, y)
        assert set(doe.lasso_screening(rows, "y", names, levels).active) == {names[j] for j in act}


def test_effects_estimates_warns_that_lenth_is_invalid_on_a_supersaturated_design():
    # Issue 90: Lenth's PSE assumes orthogonal contrasts; in a supersaturated
    # design inert factors correlated with active ones get small p-values.
    names = [chr(65 + i) for i in range(22)]
    s = supersaturated_design({n: (-1, 1) for n in names}, 12, seed=8)
    rng = np.random.default_rng(12)
    rows = [dict(r, y=10 + 5 * r["B"] + 4 * r["H"] - 3 * r["Q"] + rng.normal()) for r in s.rows]
    with pytest.warns(UserWarning, match="supersaturated.*lasso_screening"):
        eff = doe.effects_estimates(rows, "y", names)
    assert {e["method"] for e in eff} == {"lenth"}


def test_effects_estimates_on_a_saturated_orthogonal_design_does_not_warn():
    import warnings

    names = [f"x{i}" for i in range(11)]
    d = doe.plackett_burman_design({n: (-1, 1) for n in names}, n_runs=12, seed=0)
    rng = np.random.default_rng(0)
    rows = [dict(r, y=r["x0"] + rng.normal()) for r in d.rows]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        eff = doe.effects_estimates(rows, "y", names)
    assert eff[0]["method"] == "lenth"


def _five_active_pb_rows():
    names = [f"x{i}" for i in range(11)]
    d = doe.plackett_burman_design({n: (-1, 1) for n in names}, n_runs=12, seed=0)
    rng = np.random.default_rng(0)
    rows = [
        dict(r, y=3 * (r["x0"] + r["x1"] - r["x2"] + r["x3"] + r["x4"]) + rng.normal(0, 0.1))
        for r in d.rows
    ]
    return rows, names


def test_lasso_warns_when_more_factors_than_max_active_are_active():
    # Issue 89: five strong factors against the default cap of 12 // 3 = 4 gave
    # an empty result with no warning.
    rows, names = _five_active_pb_rows()
    with pytest.warns(UserWarning, match="max_active=5"):
        res = doe.lasso_screening(rows, "y", names)
    assert res.active == ()
    res = doe.lasso_screening(rows, "y", names, max_active=5)
    assert set(res.active) == {"x0", "x1", "x2", "x3", "x4"}


def test_lasso_cap_probe_is_quiet_under_pure_noise():
    import warnings

    names = [f"F{i}" for i in range(22)]
    s = supersaturated_design({n: (-1, 1) for n in names}, 12, seed=1)
    rng = np.random.default_rng(0)
    for _ in range(20):
        rows = [dict(r, y=rng.normal()) for r in s.rows]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            doe.lasso_screening(rows, "y", names)
        assert not any("cap lifted" in str(w.message) for w in caught)


def test_lasso_warns_when_pruning_removes_every_selected_factor():
    # Review of the issue 89 fix: an empty result with a non-empty `dropped`
    # must say so in Python too, not only in the CLI.
    rows, names = _five_active_pb_rows()
    with pytest.warns(UserWarning, match="pruning at p > .* removed all of them"):
        res = doe.lasso_screening(rows, "y", names, max_active=5, prune=1e-30)
    assert res.active == () and len(res.dropped) == 5
