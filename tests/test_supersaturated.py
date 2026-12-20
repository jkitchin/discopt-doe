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
    assert set(res.active) == {"x2", "x7", "x15"}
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
