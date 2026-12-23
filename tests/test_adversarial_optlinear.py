"""Regression tests for adversarial findings in the linear optimal-design path.

Covers ``linear_design`` (constraints, E/ME, σ-invariance, regions, input
validation), ``exchange`` (saturated A/I swaps, scale-free tolerances,
efficiency on singular designs), ``restricted`` (partial confounding) and
``mixture.extreme_vertices_design`` (duplicate points).
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

from discopt.doe.exchange import candidate_exchange_design, relative_efficiency
from discopt.doe.linear_design import (
    InfeasibleDesignError,
    _basis_evaluator,
    design_region,
    evaluate_criterion,
    linear_batch_design,
    linear_optimal_design,
)
from discopt.doe.mixture import extreme_vertices_design
from discopt.doe.restricted import blocked_factorial_design

AB = ["a", "b"]
BOX2 = {"a": (-1.0, 1.0), "b": (-1.0, 1.0)}
LIN2 = ["b0", "b1", "b2"]
RS2 = ["b0", "b1", "b2", "b11", "b22", "b12"]


# --------------------------------------------------------------------------
# 1-2. Constraints: returned runs are feasible; infeasible constraints raise
# --------------------------------------------------------------------------


def _two_disks(d):
    return max(
        0.04 - (d["a"] - 0.8) ** 2 - (d["b"] - 0.8) ** 2,
        0.04 - (d["a"] + 0.8) ** 2 - (d["b"] + 0.8) ** 2,
    )


@pytest.mark.parametrize("criterion", ["D", "I"])
def test_constrained_batch_returns_only_feasible_runs(criterion):
    # seed 0 used to return the run (0.332, 1.0), with h = -0.219, and report
    # a better criterion because of it.
    r = linear_batch_design(
        "response-surface-2d",
        8,
        parameter_names=RS2,
        input_names=AB,
        design_bounds=BOX2,
        criterion=criterion,
        inequality_constraints=[_two_disks],
        seed=0,
        n_starts=5,
    )
    assert min(_two_disks(d) for d in r.designs) >= -1e-6


def test_annulus_constraint_feasible():
    cons = [
        lambda d: d["a"] ** 2 + d["b"] ** 2 - 0.64,
        lambda d: 0.81 - d["a"] ** 2 - d["b"] ** 2,
    ]
    r = linear_batch_design(
        "response-surface-2d",
        8,
        parameter_names=RS2,
        input_names=AB,
        design_bounds=BOX2,
        inequality_constraints=cons,
        seed=0,
        n_starts=5,
    )
    assert min(min(c(d) for c in cons) for d in r.designs) >= -1e-6


def test_infeasible_equality_constraint_raises():
    # a² + b² = 4 has no solution in [-1, 1]²; this returned the 2² factorial.
    with pytest.raises(ValueError, match="constraint"):
        linear_batch_design(
            "linear",
            4,
            parameter_names=LIN2,
            input_names=AB,
            design_bounds=BOX2,
            equality_constraints=[lambda d: d["a"] ** 2 + d["b"] ** 2 - 4.0],
        )


def test_infeasible_inequality_constraint_raises_and_is_runtime_error_too():
    with pytest.raises(InfeasibleDesignError) as info:
        linear_batch_design(
            "linear",
            4,
            parameter_names=LIN2,
            input_names=AB,
            design_bounds=BOX2,
            inequality_constraints=[lambda d: d["a"] ** 2 + d["b"] ** 2 - 2.5],
        )
    # Backward compatible with callers that caught the old RuntimeError.
    assert isinstance(info.value, RuntimeError)
    with pytest.raises(InfeasibleDesignError):
        linear_optimal_design(
            "linear",
            parameter_names=LIN2,
            input_names=AB,
            design_bounds=BOX2,
            prior_fim=np.eye(3),
            inequality_constraints=[lambda d: -3.0 - d["a"] - d["b"]],
        )


# --------------------------------------------------------------------------
# 3. E and ME recover the orthogonal (factorial) optimum
# --------------------------------------------------------------------------


@pytest.mark.parametrize("k,n", [(2, 4), (3, 8), (4, 8)])
def test_e_and_me_optimal_reach_factorial_optimum(k, n):
    names = [f"x{i}" for i in range(k)]
    pn = ["b0"] + [f"b{i + 1}" for i in range(k)]
    box = {x: (-1.0, 1.0) for x in names}
    rE = linear_batch_design(
        "linear", n, parameter_names=pn, input_names=names, design_bounds=box, criterion="E"
    )
    rME = linear_batch_design(
        "linear", n, parameter_names=pn, input_names=names, design_bounds=box, criterion="ME"
    )
    # X'X = N I is optimal: λ_min = N, condition number 1 (was 5.18 and 1.03 for k=4).
    assert rE.criterion_value == pytest.approx(n, rel=1e-6)
    assert rME.criterion_value == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------------------
# 4. Saturated A/I exchange moves
# --------------------------------------------------------------------------


def _brute_best(Fc, n, crit, reg):
    best = np.inf
    for c in itertools.combinations(range(len(Fc)), n):
        M = Fc[list(c)].T @ Fc[list(c)]
        v = evaluate_criterion(M, crit, region=reg)
        if np.isfinite(v):
            best = min(best, v)
    return best


@pytest.mark.parametrize("crit", ["A", "I"])
def test_saturated_exchange_reaches_brute_force_optimum(crit):
    from discopt.doe.linear_design import DesignRegion

    grid = np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)))
    Fc = np.array([[1, a, b, a * a, b * b, a * b] for a, b in grid])
    reg = DesignRegion(Fc, np.full(9, 1 / 9), Fc, np.zeros((9, 0)), np.zeros((9, 0)), "points")
    r = candidate_exchange_design(
        grid,
        6,
        template="response-surface-2d",
        input_names=AB,
        criterion=crit,
        allow_repeats=False,
        seed=0,
    )
    # Was 5.5 (A) and 1.5 (I): with n = p every Sherman-Morrison swap is
    # singular, and the start was returned.
    assert r.criterion_value == pytest.approx(_brute_best(Fc, 6, crit, reg), rel=1e-9)


def test_saturated_exchange_moves_from_start():
    grid = np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=3)))
    values = [
        candidate_exchange_design(
            grid,
            10,
            template="response-surface-3d",
            input_names=["a", "b", "c"],
            criterion="A",
            n_starts=1,
            seed=seed,
        ).criterion_value
        for seed in range(10)
    ]
    # Which local optimum one start reaches depends on ties, so on the platform:
    # judge several. Single starts used to stay put (median A = 16); now the
    # median is 4.3, and the best beats the D-optimal saturated design (4.58).
    assert np.median(values) < 5.5
    assert min(values) < 4.6


# --------------------------------------------------------------------------
# 5. Results do not depend on σ (it only rescales the criterion)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("crit", ["A", "I"])
def test_exchange_is_sigma_invariant(crit):
    grid = np.array(list(itertools.product(np.linspace(-1, 1, 5), repeat=2)))
    vals = []
    for s in (1.0, 1e-6):
        r = candidate_exchange_design(
            grid,
            9,
            template="response-surface-2d",
            input_names=AB,
            criterion=crit,
            measurement_error=s,
            seed=0,
        )
        vals.append(evaluate_criterion(r.model_rows.T @ r.model_rows, "A"))
    # σ = 1e-6 gave trace 7.88 against 2.14.
    assert vals[1] == pytest.approx(vals[0], rel=1e-6)


@pytest.mark.slow
def test_batch_i_optimal_is_sigma_invariant():
    reg = design_region(_basis_evaluator("response-surface-2d", {}, RS2, AB), AB, bounds=BOX2)
    vals = []
    for s in (1.0, 1e-4):
        r = linear_batch_design(
            "response-surface-2d",
            9,
            parameter_names=RS2,
            input_names=AB,
            design_bounds=BOX2,
            criterion="I",
            measurement_error=s,
        )
        vals.append(reg.average_variance(r.joint_fim * s * s))
    # σ = 1e-4 gave an 11 % worse design.
    assert vals[1] == pytest.approx(vals[0], rel=1e-3)


# --------------------------------------------------------------------------
# 6. Sobol regions: corners do not bias the averaging weights
# --------------------------------------------------------------------------


@pytest.mark.parametrize("k", [5, 10])
def test_sobol_region_moment_matrix_unbiased(k):
    names = [f"x{i}" for i in range(k)]
    pn = ["b0"] + [f"b{i + 1}" for i in range(k)]
    reg = design_region(
        _basis_evaluator("linear", {}, pn, names), names, bounds={n: (-1.0, 1.0) for n in names}
    )
    W = reg.moment_matrix
    # Was 0.4667 for k = 10 (corners weighted like Sobol points).
    np.testing.assert_allclose(np.diag(W)[1:], 1.0 / 3.0, rtol=2e-3)
    N = 2**k
    i_fact = evaluate_criterion(N * np.eye(k + 1), "I", region=reg) * N
    assert i_fact == pytest.approx(1.0 + k / 3.0, rel=2e-3)
    # The corners are still on the grid for the maximum (G).
    assert np.any(np.all(np.abs(reg.grid_points) == 1.0, axis=1))


# --------------------------------------------------------------------------
# 7. Input validation
# --------------------------------------------------------------------------


def test_parameter_names_must_match_template():
    with pytest.raises(ValueError, match="4 model terms per run, but 3 parameter_names"):
        linear_batch_design(
            "polynomial-1d",
            5,
            parameter_names=["b0", "b1", "b2"],
            input_names=["x"],
            design_bounds={"x": (-1.0, 1.0)},
            template_args={"degree": 3},
        )
    with pytest.raises(ValueError, match="10 model terms"):
        linear_batch_design(
            "response-surface-2d",
            12,
            parameter_names=RS2,
            input_names=["a", "b", "c"],
            design_bounds={k: (-1.0, 1.0) for k in "abc"},
        )


@pytest.mark.parametrize("sigma", [0.0, -1.0, float("nan")])
def test_measurement_error_must_be_positive(sigma):
    with pytest.raises(ValueError, match="measurement_error"):
        linear_batch_design(
            "linear",
            4,
            parameter_names=LIN2,
            input_names=AB,
            design_bounds=BOX2,
            measurement_error=sigma,
        )
    with pytest.raises(ValueError, match="measurement_error"):
        candidate_exchange_design(
            np.array(list(itertools.product([-1.0, 1.0], repeat=2))),
            4,
            template="linear",
            input_names=AB,
            measurement_error=sigma,
        )


def test_n_experiments_must_be_whole():
    with pytest.raises(ValueError, match="whole number"):
        linear_batch_design("linear", 4.7, parameter_names=LIN2, input_names=AB, design_bounds=BOX2)
    r = linear_batch_design("linear", 4.0, parameter_names=LIN2, input_names=AB, design_bounds=BOX2)
    assert r.n_experiments == 4


def test_too_few_runs_warns():
    with pytest.warns(UserWarning, match="cannot estimate the 3 parameters"):
        linear_batch_design("linear", 2, parameter_names=LIN2, input_names=AB, design_bounds=BOX2)


def test_relative_efficiency_singular_raises_value_error():
    fact = np.array(list(itertools.product([-1.0, 1.0], repeat=2)))
    line = np.array([[-1.0, -1.0], [1.0, 1.0], [0.0, 0.0], [0.5, 0.5]])
    kw = dict(template="linear", input_names=AB, region_bounds=BOX2)
    for crit in ["D", "A", "I", "G"]:
        with pytest.raises(ValueError, match="singular"):
            relative_efficiency(line, fact, criterion=crit, **kw)
    with pytest.raises(ValueError, match="template="):
        relative_efficiency([{"a": 1.0, "b": 1.0}] * 4, fact)


# --------------------------------------------------------------------------
# Minor: partial confounding, extreme vertices
# --------------------------------------------------------------------------


@pytest.mark.parametrize("k,nb", [(3, 4), (4, 8)])
def test_partial_confounding_warns_when_impossible(k, nb):
    names = "ABCD"[:k]
    with pytest.warns(UserWarning, match="every one of the 3 replicates"):
        blocked_factorial_design(
            {n: (-1, 1) for n in names},
            n_blocks=nb,
            replicates=3,
            partial_confounding=True,
            seed=0,
        )


def test_partial_confounding_avoids_common_words_when_possible():
    # 5 factors in 8 blocks: two replicates must share a word (two 3-dim
    # subspaces of a 5-dim space meet), three need not. The greedy choice used to
    # leave C:D:E confounded in all three.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = blocked_factorial_design(
            {n: (-1, 1) for n in "ABCDE"},
            n_blocks=8,
            replicates=3,
            partial_confounding=True,
            seed=0,
        )
    common = set(d.confounded_effects[0]).intersection(*map(set, d.confounded_effects[1:]))
    assert not common


def test_partial_confounding_no_warning_when_achievable():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        blocked_factorial_design(
            {n: (-1, 1) for n in "ABCD"},
            n_blocks=4,
            replicates=3,
            partial_confounding=True,
            seed=0,
        )


def test_extreme_vertices_design_has_no_duplicates():
    fixed = extreme_vertices_design({"a": (0, 1), "b": (0, 1), "c": (0.3, 0.3)})
    assert [r["point_type"] for r in fixed] == ["vertex", "vertex", "centroid"]
    single = extreme_vertices_design({"a": (0.2, 1), "b": (0.3, 1), "c": (0.5, 1)})
    assert len(single) == 1 and single[0]["point_type"] == "vertex"
    full = extreme_vertices_design({k: (0, 1) for k in "abcd"}, face_dimensions=(1, 2))
    assert len(full) == 4 + 6 + 4 + 1
