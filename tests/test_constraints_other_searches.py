"""Constraints given as data in the robust, trade-off, exchange and certified designs (#97)."""

from __future__ import annotations

import numpy as np
import pytest
from discopt.doe import (
    Limit,
    NotTogether,
    ResponseLimit,
    Target,
    approximate_targeted_design,
    candidate_exchange_design,
    certify_design,
    design_tradeoff,
    robust_optimal_experiment,
)

from discopt.doe.certificate import default_candidates

pytest.importorskip("jax")

import discopt.modeling as dm  # noqa: E402
from discopt.estimate import Experiment, ExperimentModel  # noqa: E402

BOX = {"A": (0.0, 10.0), "B": (0.0, 10.0)}
P = {"a": 1.0, "b": 2.0, "k": 0.1}
SAMPLES = [{**P, "b": b, "k": k} for b, k in ((1.6, 0.07), (2.0, 0.1), (2.4, 0.15))]


class _Saturating(Experiment):
    """``y = a + b A exp(-k A) (1 + 0.1 B)``."""

    def create_model(self, **kw):
        m = dm.Model("m")
        a, b, k = (m.continuous(n, lb=-50, ub=50) for n in ("a", "b", "k"))
        A, B = (m.continuous(n, lb=0, ub=10) for n in ("A", "B"))
        return ExperimentModel(
            model=m,
            unknown_parameters={"a": a, "b": b, "k": k},
            design_inputs={"A": A, "B": B},
            responses={"y": a + b * A * dm.exp(-k * A) * (1 + 0.1 * B)},
            measurement_error={"y": 0.1},
        )


# -- robust -------------------------------------------------------------------


@pytest.mark.parametrize("robust", ["expected", "maximin"])
def test_robust_design_satisfies_every_kind_of_constraint(robust):
    r = robust_optimal_experiment(
        _Saturating(),
        SAMPLES,
        BOX,
        robust=robust,
        n_experiments=3,
        n_starts=2,
        constraints=[
            Limit("A + B", upper=8),
            NotTogether("A", "B"),
            Limit("A", upper=12, over="batch"),
        ],
    )
    for d in r.designs:
        assert min(d["A"], d["B"]) == 0.0
        assert d["A"] + d["B"] <= 8 + 1e-4
    assert sum(d["A"] for d in r.designs) <= 12 + 1e-4
    assert "not together" in r.summary() and "total" in r.summary()
    assert np.isfinite(r.criterion_value)


def test_robust_response_limit_uses_the_spread_of_the_samples():
    def means_and_spread(d):
        y = [
            s["a"] + s["b"] * d["A"] * np.exp(-s["k"] * d["A"]) * (1 + 0.1 * d["B"])
            for s in SAMPLES
        ]
        return np.mean(y), np.std(y, ddof=1)

    kw = dict(n_experiments=3, n_starts=2)
    plain = robust_optimal_experiment(
        _Saturating(), SAMPLES, BOX, constraints=ResponseLimit("y", upper=9), **kw
    )
    sure = robust_optimal_experiment(
        _Saturating(), SAMPLES, BOX, constraints=ResponseLimit("y", upper=9, confidence=0.95), **kw
    )
    assert all(means_and_spread(d)[0] <= 9 + 1e-3 for d in plain.designs)
    assert all(m + 1.6448 * s <= 9 + 1e-3 for m, s in map(means_and_spread, sure.designs))
    assert plain.criterion_value > sure.criterion_value
    with pytest.raises(ValueError, match="at least two param_samples"):
        robust_optimal_experiment(
            _Saturating(),
            SAMPLES[:1],
            BOX,
            constraints=ResponseLimit("y", upper=9, confidence=0.95),
            **kw,
        )


# -- trade-off ----------------------------------------------------------------


def test_tradeoff_keeps_the_constraints_at_every_level():
    front = design_tradeoff(
        _Saturating(),
        P,
        BOX,
        tradeoff=lambda d: d["A"] + 2 * d["B"],
        tradeoff_name="cost",
        n_levels=3,
        prior_fim=np.eye(3),
        n_starts=4,
        constraints=[Limit("A + B", lower=4), NotTogether("A", "B")],
    )
    assert len(front.points) >= 3
    for p in front.points:
        assert min(p.design["A"], p.design["B"]) == 0.0
        assert p.design["A"] + p.design["B"] >= 4 - 1e-4
        # Below a cost of 4 nothing is allowed, so the sweep must not ask for it.
        assert p.level >= 4 - 1e-6


# -- exchange -----------------------------------------------------------------

GRID = [{"A": float(a), "B": float(b), "kind": k} for k in "xy" for a in range(6) for b in range(6)]


def _basis(c):
    return np.array([1.0, c["A"], c["B"], float(c["kind"] == "y")])


@pytest.mark.parametrize("criterion", ["D", "I", "G"])
def test_exchange_leaves_out_what_is_not_allowed(criterion):
    limits = [Limit("A + B", upper=5), NotTogether("A", "B")]
    r = candidate_exchange_design(GRID, 6, basis=_basis, criterion=criterion, constraints=limits)
    assert [GRID[i] for i in r.indices] == r.designs
    assert all(min(d["A"], d["B"]) == 0 for d in r.designs)
    kept = [c for c in GRID if min(c["A"], c["B"]) == 0]
    same = candidate_exchange_design(kept, 6, basis=_basis, criterion=criterion)
    assert r.criterion_value == pytest.approx(same.criterion_value)
    rows = np.array([_basis(c) for c in GRID])
    by_rows = candidate_exchange_design(
        GRID, 6, model_rows=rows, criterion=criterion, constraints=limits
    )
    assert by_rows.indices == r.indices


@pytest.mark.parametrize("allow_repeats", [True, False])
def test_exchange_stays_within_a_budget(allow_repeats):
    kw = dict(basis=_basis, allow_repeats=allow_repeats)
    free = candidate_exchange_design(GRID, 6, **kw)
    assert sum(d["A"] + d["B"] for d in free.designs) > 20
    r = candidate_exchange_design(GRID, 6, constraints=Limit("A + B", upper=20, over="batch"), **kw)
    total = sum(d["A"] + d["B"] for d in r.designs)
    assert total <= 20
    assert f"total {total:g}" in r.batch_constraints[0]
    assert allow_repeats or len(set(r.indices)) == 6
    # Better than what an even share of the budget allows.
    even = candidate_exchange_design(GRID, 6, constraints=Limit("A + B", upper=20 / 6), **kw)
    assert r.criterion_value > even.criterion_value
    exact = candidate_exchange_design(GRID, 6, constraints=Limit("A", 7, 7, over="batch"), **kw)
    assert sum(d["A"] for d in exact.designs) == 7


def test_exchange_says_what_is_wrong():
    with pytest.raises(ValueError, match="no candidate satisfies.*A = 0.5"):
        candidate_exchange_design(GRID, 6, basis=_basis, constraints=Limit("A", 0.5, 0.5))
    with pytest.raises(ValueError, match="kind"):
        candidate_exchange_design(GRID, 6, basis=_basis, constraints=Limit("kind", upper=1))
    with pytest.raises(ValueError, match="input_names"):
        candidate_exchange_design(np.eye(3), 2, basis=lambda c: c, constraints=Limit("A", upper=1))
    with pytest.raises(ValueError, match="together satisfy"):
        candidate_exchange_design(
            GRID, 6, basis=_basis, constraints=Limit("A", 7.5, 7.5, over="batch")
        )


# -- certificates -------------------------------------------------------------


@pytest.mark.parametrize(
    "limits",
    [
        [Limit("A + B", upper=6)],
        [Limit("A + B", 6, 6)],
        [NotTogether("A", "B")],
        [NotTogether("A", "B", tol=0.5), Limit("A", upper=7)],
    ],
    ids=str,
)
def test_default_candidates_are_allowed(limits):
    from discopt.doe.constraints import compile_constraints

    found = default_candidates(BOX, constraints=limits)
    X = np.array([[c["A"], c["B"]] for c in found])
    assert len(X) > 30
    assert compile_constraints(limits, BOX).mask(X).all()


def test_certificate_compares_with_the_best_allowed_design():
    target = Target.parameters(["b", "k"])
    limits = [Limit("A + B", upper=6), NotTogether("A", "B")]
    kw = dict(design_bounds=BOX, n_candidates=121)
    free = approximate_targeted_design(_Saturating(), P, target, **kw)
    a = approximate_targeted_design(_Saturating(), P, target, constraints=limits, **kw)
    assert a.value > free.value
    for c in a.candidates:
        assert min(c["A"], c["B"]) == 0.0 and c["A"] + c["B"] <= 6 + 1e-4
    # Half the weight on the peak of A exp(-k A), the rest at its two ends.
    runs = [{"A": 2.56, "B": 0.0}] * 3 + [{"A": 0.0, "B": 3.0}] * 2 + [{"A": 6.0, "B": 0.0}]
    cert = certify_design(_Saturating(), P, runs, target, constraints=limits, **kw)
    assert 0.8 < cert.efficiency_lower_bound <= 1 + 1e-9
    loose = certify_design(_Saturating(), P, runs, target, **kw)
    assert loose.efficiency_lower_bound < cert.efficiency_lower_bound
    with pytest.raises(ValueError, match="does not satisfy its constraints: not together"):
        certify_design(
            _Saturating(), P, [*runs, {"A": 1.0, "B": 1.0}], target, constraints=limits, **kw
        )
    noted = certify_design(
        _Saturating(),
        P,
        runs,
        target,
        constraints=[*limits, Limit("A", upper=30, over="batch")],
        **kw,
    )
    assert "conservative" in noted.approximate.summary()
    assert noted.optimum_lower_bound == pytest.approx(cert.optimum_lower_bound, rel=1e-3)
