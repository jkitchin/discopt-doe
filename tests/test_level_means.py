"""discopt.doe.level_means: main-effect response tables, plain or least-squares adjusted."""

from __future__ import annotations

import doctest
import json

import numpy as np
import pytest
from discopt.doe import (
    LevelMeansTable,
    full_factorial_design,
    generalized_subset_design,
    level_means,
    orthogonal_array_design,
)
from discopt.doe import anova as anova_mod

LEVELS = {"cat": ["A", "B", "C"], "solv": ["w", "x", "y", "z"], "T": [50.0, 80.0]}


def _with_y(design, fn):
    return [{**r, "y": fn(r)} for r in design.rows]


def test_gsd_level_means_are_adjusted():
    """y depends on `cat` alone. Plain solvent means in this GSD are confounded with
    `cat`; the least-squares adjusted means are flat."""
    gsd = generalized_subset_design(LEVELS, 3, seed=0)
    rows = _with_y(gsd, lambda r: {"A": 0.0, "B": 10.0, "C": 20.0}[r["cat"]])
    plain = {s: np.mean([r["y"] for r in rows if r["solv"] == s]) for s in LEVELS["solv"]}
    assert np.ptp(list(plain.values())) > 1.0  # the confounding is real
    t = level_means(rows, "y", factors=list(LEVELS), levels=LEVELS)
    assert isinstance(t, LevelMeansTable) and t.kind == "adjusted"
    assert t["solv"].means == pytest.approx([10.0] * 4)
    assert t["cat"].as_dict() == pytest.approx({"A": 0.0, "B": 10.0, "C": 20.0})
    assert t["cat"].rank == 1 and t["solv"].delta == pytest.approx(0.0, abs=1e-9)
    assert sum(t["solv"].counts) == len(rows)
    assert "Least-squares (adjusted) mean" in t.summary()
    json.dumps(t.to_records())


def test_orthogonal_designs_give_plain_means():
    full = full_factorial_design(LEVELS, seed=0)
    rows = _with_y(full, lambda r: r["T"] + {"w": 1.0, "x": 2.0, "y": 3.0, "z": 4.0}[r["solv"]])
    t = level_means(rows, "y", factors=list(LEVELS))
    assert t.kind == "marginal"
    assert t["T"].levels == (50.0, 80.0)  # numeric levels sorted without levels=
    assert t["T"].means == pytest.approx([52.5, 82.5])
    assert [e.factor for e in t.factors] == list(LEVELS)
    oa = orthogonal_array_design({f: [1, 2, 3] for f in "ABC"}, array="L9", seed=0)
    t = level_means(_with_y(oa, lambda r: 2 * r["A"]), "y")  # factors auto-detected
    assert t.kind == "marginal" and [e.factor for e in t.factors] == ["A", "B", "C"]
    assert t["A"].means == pytest.approx([2.0, 4.0, 6.0])
    assert "A            1: 2, 2: 4, 3: 6" in t.summary()


def test_dummy_levels_give_least_squares_means():
    # Issue 91: proportional but unequal frequencies (a dummy level) make every
    # plain mean of a factor carry the same offset; the LS means do not.
    with pytest.warns(UserWarning, match="more than the 12-run full factorial"):
        oa = orthogonal_array_design({"A": ["a1", "a2", "a3", "a4"], "T": [60, 80, 100]}, seed=0)
    effect = {60: -5.0, 80: 1.0, 100: 4.0}
    rows = [dict(r, y=60 + effect[r["T"]]) for r in oa.rows]
    t = level_means(rows, "y", levels={"A": ["a1", "a2", "a3", "a4"]})
    assert t.kind == "adjusted"
    assert t["A"].means == pytest.approx([60.0] * 4)
    assert t["T"].as_dict() == pytest.approx({60: 55.0, 80: 61.0, 100: 64.0})
    assert t["T"].rank == 1


def test_single_factor_with_unequal_counts_stays_marginal():
    rows = [{"A": a, "y": y} for a, y in [(1, 1.0), (1, 3.0), (2, 5.0)]]
    t = level_means(rows, "y")
    assert t.kind == "marginal"
    assert t["A"].means == pytest.approx([2.0, 5.0])


def test_errors():
    rows = [{"A": 1, "B": 1, "y": 1.0}, {"A": 2, "B": 2, "y": 2.0}]
    with pytest.raises(ValueError, match="cannot separate"):
        level_means(rows, "y")  # A and B fully confounded
    with pytest.raises(ValueError, match="not numeric"):
        level_means([{"A": 1, "y": "n/a"}, {"A": 2, "y": 1.0}], "y")
    with pytest.raises(ValueError, match="missing or blank"):
        level_means([{"A": 1, "y": None}, {"A": 2, "y": 1.0}], "y")


def test_docstring_example():
    finder = doctest.DocTestFinder()
    runner = doctest.DocTestRunner()
    for t in finder.find(anova_mod.level_means, "level_means", globs=vars(anova_mod)):
        runner.run(t)
    assert runner.failures == 0 and runner.tries > 0
