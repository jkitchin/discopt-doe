"""Regression tests for adversarially found bugs in screening designs, orthogonal
arrays, model selection and robust-design efficiencies."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import itertools
import math
import warnings

import numpy as np
import pytest
from discopt.doe import (
    model_selection,
    orthogonal_array_design,
    plackett_burman_design,
    signal_to_noise,
    taguchi_analysis,
    taguchi_design,
)
from discopt.estimate import EstimationResult


def _matrix(design):
    return np.array([[float(r[f]) for f in design.factors] for r in design.rows])


def _resolution(X):
    """Length of the shortest word: smallest set of columns whose product is constant."""
    n, k = X.shape
    for length in range(1, k + 1):
        for cols in itertools.combinations(range(k), length):
            if abs(np.prod(X[:, list(cols)], axis=1).sum()) == n:
                return length
    return math.inf


def _wlp(cols, k):
    """Word-length pattern (A3, A4, ...) of a regular fraction given its bit patterns."""
    counts = [0] * (k + 1)
    for r in range(1, k + 1):
        for sub in itertools.combinations(cols, r):
            x = 0
            for c in sub:
                x ^= c
            if x == 0:
                counts[r] += 1
    return tuple(counts[3:])


# Maximum resolution of a regular 2^(k-p) fraction in n runs.
_MAX_RES = {
    (8, 3): math.inf,
    (8, 4): 4,
    (8, 5): 3,
    (16, 4): math.inf,
    (16, 5): 5,
    (16, 6): 4,
    (16, 7): 4,
    (16, 8): 4,
    (16, 9): 3,
    (32, 5): math.inf,
    (32, 6): 6,
    (32, 7): 4,
    (32, 8): 4,
}


# --------------------------------------------------------------------------
# 1. Plackett-Burman with a power of two must not put a factor on A x B
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("n", "k"), sorted(_MAX_RES))
def test_pb_power_of_two_has_maximum_resolution(n, k):
    f = {chr(65 + i): (-1, 1) for i in range(k)}
    X = _matrix(plackett_burman_design(f, n_runs=n, seed=0))
    assert _resolution(X) == _MAX_RES[(n, k)]
    if k < n.bit_length():  # k <= log2(n): a replicated full factorial
        assert len({tuple(x) for x in X}) == 2**k


def test_pb_three_factors_in_eight_runs_is_a_full_factorial():
    X = _matrix(plackett_burman_design({"A": (0, 1), "B": (0, 1), "C": (0, 1)}, n_runs=8, seed=0))
    assert len({tuple(x) for x in X}) == 8  # was 4 distinct runs with C = AB


def test_pb_nonregular_sizes_unchanged():
    from discopt.doe.screening_designs import _pb_matrix

    f = {chr(65 + i): (-1, 1) for i in range(5)}
    X = _matrix(plackett_burman_design(f, n_runs=12, seed=0))
    H = _pb_matrix(12)[:, :5]
    assert sorted(map(tuple, X)) == sorted(map(tuple, H.astype(float)))


@pytest.mark.parametrize("k", range(5, 16))
def test_sixteen_run_columns_are_minimum_aberration(k):
    from discopt.doe.screening_designs import _regular_two_level_columns

    cols = _regular_two_level_columns(4, k)
    got = _wlp(cols, k)
    best = min(
        _wlp((1, 2, 4, 8) + gens, k)
        for gens in itertools.combinations([c for c in range(1, 16) if c & (c - 1)], k - 4)
    )
    assert got == best


@pytest.mark.parametrize("m", [3, 4, 5, 6])
def test_regular_columns_maximum_resolution_class(m):
    from discopt.doe.screening_designs import _regular_two_level_columns

    n = 2**m
    for k in range(m + 1, n):
        cols = _regular_two_level_columns(m, k)
        assert len(set(cols)) == k and all(1 <= c < n for c in cols)
        s = set(cols)
        has3 = any((a ^ b) in s for a, b in itertools.combinations(cols, 2))
        # Resolution IV is attainable exactly when k <= n/2.
        assert has3 == (k > n // 2), (m, k)


# --------------------------------------------------------------------------
# 3. Orthogonal-array default assignment: maximum resolution for 2-level arrays
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("array", "k"),
    [("L8", 4), ("L16", 5), ("L16", 6), ("L16", 7), ("L16", 8), ("L32", 7), ("L32", 8)],
)
def test_orthogonal_array_default_assignment_maximum_resolution(array, k):
    n = int(array[1:])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = orthogonal_array_design({f"F{i}": [-1, 1] for i in range(k)}, array=array, seed=0)
    assert _resolution(_matrix(d)) == _MAX_RES[(n, k)]


# --------------------------------------------------------------------------
# 2. AICc with n - p - 1 <= 0 must not fall back to AIC
# --------------------------------------------------------------------------


def _fit(p, objective, n):
    names = [f"t{i}" for i in range(p)]
    return EstimationResult(
        parameters={k: 0.0 for k in names},
        covariance=np.eye(p),
        fim=np.eye(p),
        objective=objective,
        solve_result=None,
        parameter_names=names,
        n_observations=n,
    )


def test_aicc_undefined_model_cannot_win():
    fits = {"small": _fit(2, 6.0, 6), "big": _fit(5, 0.5, 6)}
    with pytest.warns(UserWarning, match="'big'.*AICc is undefined"):
        r = model_selection(fits, method="aicc")
    assert r.best_model == "small"
    assert r.scores["big"] == math.inf
    assert r.weights is None
    assert any("big" in w for w in r.warnings)


def test_aicc_all_undefined_raises():
    fits = {"a": _fit(5, 1.0, 6), "b": _fit(6, 0.5, 6)}
    with pytest.raises(ValueError, match="undefined for every candidate"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_selection(fits, method="aicc")


# --------------------------------------------------------------------------
# 4. design_efficiencies with singular information matrices
# --------------------------------------------------------------------------


def _decay():
    import discopt.modeling as dm
    from discopt.estimate import Experiment, ExperimentModel

    class Decay2(Experiment):
        def create_model(self, **kw):
            m = dm.Model("d2")
            a = m.continuous("a", lb=0.1, ub=10)
            k = m.continuous("k", lb=0.01, ub=5)
            t = m.continuous("t", lb=0.1, ub=20)
            return ExperimentModel(
                m, {"a": a, "k": k}, {"t": t}, {"y": a * dm.exp(-k * t)}, {"y": 0.05}
            )

    return Decay2()


SAMPLES = [{"a": 5.0, "k": 0.5}, {"a": 5.0, "k": 1.0}]
GOOD = [{"t": 0.5}, {"t": 3.0}]
SINGLE = [{"t": 2.0}]


def test_design_efficiencies_singular_reference_raises():
    from discopt.doe.robust import design_efficiencies

    with pytest.raises(ValueError, match="reference is singular"):
        design_efficiencies(_decay(), GOOD, SAMPLES, reference_designs=[SINGLE, SINGLE])
    with pytest.raises(ValueError, match="reference is singular"):
        design_efficiencies(_decay(), SINGLE, SAMPLES, reference_designs=[SINGLE, SINGLE])


def test_design_efficiencies_singular_design_is_zero():
    from discopt.doe.robust import design_efficiencies

    eff = design_efficiencies(_decay(), SINGLE, SAMPLES, reference_designs=[GOOD, GOOD])
    assert np.all(eff == 0.0)
    eff = design_efficiencies(_decay(), GOOD, SAMPLES, reference_designs=[GOOD, GOOD])
    assert eff == pytest.approx([1.0, 1.0])


# --------------------------------------------------------------------------
# 5. taguchi_analysis with a subset of control factors
# --------------------------------------------------------------------------


def _taguchi_rows():
    rng = np.random.default_rng(0)
    d = taguchi_design(
        {"A": [1, 2, 3], "B": [1, 2, 3], "C": [1, 2, 3], "D": [1, 2, 3]},
        {"N1": [0, 1], "N2": [0, 1]},
        seed=0,
    )
    rows = [dict(r) for r in d.rows]
    for r in rows:
        r["y"] = 10 + 2 * r["A"] + (r["B"] - 2) * r["N1"] * 3 + rng.normal(0, 0.1)
    return d, rows


def test_taguchi_subset_factors_keeps_per_run_sn():
    d, rows = _taguchi_rows()
    full = taguchi_analysis(rows, "y", kind="nominal", design=d)
    sub = taguchi_analysis(rows, "y", kind="nominal", factors=["B"], design=d)
    assert sub.factors == ("B",)
    assert sub.level_sn["B"] == pytest.approx(full.level_sn["B"])
    assert sub.level_mean["B"] == pytest.approx(full.level_mean["B"])
    assert len(sub.runs) == 9 and all(r["n"] == 4 for r in sub.runs)
    assert sub.best_levels == {"B": 2}
    assert sub.predict_sn({"B": 2}) == pytest.approx(
        full.grand_sn + full.level_sn["B"][2] - full.grand_sn
    )


def test_taguchi_unknown_factor_with_design_raises():
    d, rows = _taguchi_rows()
    with pytest.raises(ValueError, match="not control factors"):
        taguchi_analysis(rows, "y", kind="nominal", factors=["Z"], design=d)


def test_smaller_the_better_warns_on_negative():
    with pytest.warns(UserWarning, match="negative responses"):
        assert signal_to_noise([-10.0, -10.0], "smaller") == pytest.approx(-20.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        signal_to_noise([1.0, 2.0], "smaller")


def test_lenth_pse_undefined_when_most_effects_are_exactly_zero():
    import math
    import warnings as _w

    from discopt.doe.screening import lenth_pse

    with _w.catch_warnings(record=True) as rec:
        _w.simplefilter("always")
        res = lenth_pse([0.0, 0.0, 0.0, 0.0, 1.0, 5.0])
    assert math.isnan(res.pse) and math.isnan(res.margin_of_error)
    assert any("undefined" in str(w.message) for w in rec)
    # ordinary inputs are unchanged
    assert lenth_pse([0.1, -0.2, 0.15, 3.0, -0.05, 0.12]).pse > 0
