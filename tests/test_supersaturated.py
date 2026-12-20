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
    [(7, 10, "even"), (2, 10, "even"), (12, 8, "n_factors >= n_runs")],
)
def test_invalid_sizes(n, k, msg):
    with pytest.raises(ValueError, match=msg):
        supersaturated_matrix(n, k)


def test_public_exports():
    assert doe.supersaturated_design is supersaturated_design
    assert "supersaturated_metrics" in dir(doe)
