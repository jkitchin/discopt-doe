"""Runs that share a setup share an error: information, whitening and the variance ratio."""

from __future__ import annotations

import numpy as np
import pytest
from discopt.doe.setups import (
    choose_ratio,
    grouped_information,
    per_response,
    reml_ratio,
    satterthwaite_dof,
    setup_dof,
    whiten,
)
from scipy import stats

SETUPS = [1, 1, 2, 2, 2, "c", "c"]


def _X(n=7, p=3, seed=0):
    return np.random.default_rng(seed).normal(size=(n, p))


def _V(setups, ratio):
    s = np.array([str(v) for v in setups])
    return np.eye(len(s)) + ratio * (s[:, None] == s[None, :])


@pytest.mark.parametrize("ratio", [0.0, 0.3, 5.0])
def test_information_and_whitening_use_the_covariance(ratio):
    X = _X()
    full = X.T @ np.linalg.inv(_V(SETUPS, ratio)) @ X
    np.testing.assert_allclose(grouped_information(X, SETUPS, ratio), full, atol=1e-12)
    W = whiten(X, SETUPS, ratio)
    np.testing.assert_allclose(W.T @ W, full, atol=1e-12)


def test_each_response_has_its_own_setup_error():
    J = np.random.default_rng(1).normal(size=(7, 2, 3))
    apart = sum(grouped_information(J[:, k], SETUPS, 2.0) for k in range(2))
    np.testing.assert_allclose(grouped_information(J, SETUPS, 2.0), apart)
    W = whiten(J.reshape(-1, 3), per_response(SETUPS, 2), 2.0)
    np.testing.assert_allclose(W.T @ W, apart)


def test_degrees_of_freedom_of_a_split_plot():
    # 8 setups of 2 runs: a whole-plot factor h, a within-setup factor e.
    setups = np.repeat(np.arange(8), 2)
    h = np.repeat([-1.0, 1.0] * 4, 2)
    e = np.tile([-1.0, 1.0], 8)
    X = np.column_stack([np.ones(16), h, e, h * e])
    assert setup_dof(X, setups) == (6, 6)
    # The textbook answer, for any ratio in a balanced design.
    np.testing.assert_allclose(satterthwaite_dof(X, setups, 1.5), [6, 6, 6, 6], rtol=1e-6)


def test_reml_equals_the_anova_estimate_of_a_balanced_design():
    rng = np.random.default_rng(3)
    setups = np.repeat(np.arange(10), 4)
    y = 2.0 * rng.normal(size=10)[setups] + rng.normal(size=40)
    means = y.reshape(10, 4).mean(axis=1)
    within = np.sum((y - means[setups]) ** 2) / 30
    between = 4 * np.var(means, ddof=1)
    ratio = reml_ratio(np.ones((40, 1)), y, setups)
    assert ratio == pytest.approx((between / within - 1) / 4, rel=1e-3)


def test_the_ratio_is_estimated_only_when_the_setups_can_tell():
    rng = np.random.default_rng(4)
    setups = np.repeat(np.arange(3), 4)
    X = np.column_stack([np.ones(12), np.repeat([-1.0, 0.0, 1.0], 4)])
    y = rng.normal(size=12)
    few = choose_ratio(X, y, setups, assumed=0.7)
    assert (few.value, few.source) == (0.7, "assumed")
    assert "1 degrees of freedom" in few.note
    assert choose_ratio(X, y, setups, given=2).source == "given"
    assert choose_ratio(X, y, setups, given="estimate").source == "estimated"
    many = np.repeat(np.arange(6), 2)
    assert choose_ratio(X, y, many).source == "estimated"
    with pytest.raises(ValueError, match="too few to estimate"):
        choose_ratio(X, y, np.arange(12), given="estimate")
    with pytest.raises(ValueError, match="variance ratio must be"):
        choose_ratio(X, y, setups, given=-1.0)


def test_intervals_cover_the_truth_and_independent_errors_do_not():
    rng = np.random.default_rng(5)
    setups = np.repeat(np.arange(8), 3)
    h = np.repeat(np.linspace(-1, 1, 8), 3)
    X = np.column_stack([np.ones(24), h, np.tile([-1.0, 0.0, 1.0], 8)])
    grouped = plain = 0
    n_sim = 400
    for _ in range(n_sim):
        y = 1.5 * rng.normal(size=8)[setups] + rng.normal(size=24)
        for use_setups in (True, False):
            ratio = choose_ratio(X, y, setups).value if use_setups else 0.0
            Xw, yw = whiten(X, setups, ratio), whiten(y, setups, ratio)
            C = np.linalg.inv(Xw.T @ Xw)
            b = C @ Xw.T @ yw
            s2 = np.sum((yw - Xw @ b) ** 2) / 21
            dof = satterthwaite_dof(X, setups, ratio)[1] if use_setups else 21
            inside = abs(b[1]) <= stats.t.ppf(0.975, dof) * np.sqrt(s2 * C[1, 1])
            if use_setups:
                grouped += inside
            else:
                plain += inside
    assert grouped / n_sim > 0.92
    assert plain / n_sim < 0.85


def test_the_note_says_what_is_missing():
    from discopt.doe.setups import choose_ratio

    # Eight setups, but the slope within them takes up every difference inside a setup.
    x = np.r_[np.zeros(8), 1.0]
    X = np.column_stack([np.ones(9), x])
    choice = choose_ratio(X, np.zeros(9), [0, 1, 2, 3, 4, 5, 6, 7, 7])
    assert (
        choice.source == "assumed" and "no degrees of freedom to judge the run error" in choice.note
    )
    choice = choose_ratio(X[:4], np.zeros(4), [0, 0, 1, 1])
    assert "2 setups leave" in choice.note
