"""``seed=`` means the same thing to every design generator.

Every generator used to pass ``seed`` straight to ``random.Random``, which
refuses numpy integers and generators, so ``seed=np.int64(3)`` (what
``rng.integers`` returns) or ``seed=np.random.default_rng(0)`` failed deep
inside with a ``TypeError`` that named neither the argument nor the function.
"""

from __future__ import annotations

import numpy as np
import pytest

from discopt.doe import (
    classical,
    fractional,
    latin,
    orthogonal,
    restricted,
    screening,
    screening_designs,
)
from discopt.doe import spacefilling, supersaturated
from discopt.doe._seed import normalize_seed

BOX2 = {"T": (300.0, 400.0), "P": (1.0, 5.0)}
BOX3 = {"T": (300.0, 400.0), "P": (1.0, 5.0), "F": (0.1, 2.0)}
TWO = {"A": (-1, 1), "B": (-1, 1), "C": (-1, 1)}
SEVEN = {f"x{i}": (-1, 1) for i in range(7)}
LEVELS = {"A": ["a1", "a2", "a3"], "B": ["b1", "b2", "b3"], "C": ["c1", "c2", "c3"]}


def _doehlert():
    return classical.doehlert_design(BOX2, seed=0)


def _off_center_run(design):
    """A run of the design other than its centre: a valid new centre."""
    row = next(r for r in design.rows if not r["is_center"])
    return {name: row[name] for name in design.factors}


def _pb():
    return screening_designs.plackett_burman_design(TWO, seed=0)


# One minimal call per public generator; `seed` is filled in by the tests.
GENERATORS = {
    "latin_hypercube_design": lambda s: classical.latin_hypercube_design(BOX2, 6, seed=s),
    "central_composite_design": lambda s: classical.central_composite_design(BOX2, seed=s),
    "box_behnken_design": lambda s: classical.box_behnken_design(BOX3, seed=s),
    "doehlert_design": lambda s: classical.doehlert_design(BOX2, seed=s),
    "add_doehlert_factor": lambda s: classical.add_doehlert_factor(
        _doehlert(), "F", (0.1, 2.0), seed=s
    ),
    "shift_doehlert": lambda s: classical.shift_doehlert(
        _doehlert(), _off_center_run(_doehlert()), seed=s
    ),
    "quasi_random_design": lambda s: spacefilling.quasi_random_design(BOX2, 8, seed=s),
    "maxpro_design": lambda s: spacefilling.maxpro_design(BOX2, 6, n_starts=1, seed=s),
    "uniform_design": lambda s: spacefilling.uniform_design(BOX2, 6, n_iter=200, seed=s),
    "fractional_factorial_design": lambda s: fractional.fractional_factorial_design(
        {k: (-1, 1) for k in "ABCD"}, n_runs=8, seed=s
    ),
    "latin_square": lambda s: latin.latin_square(4, seed=s),
    "graeco_latin_square": lambda s: latin.graeco_latin_square(4, seed=s),
    "hyper_graeco_latin_square": lambda s: latin.hyper_graeco_latin_square(5, seed=s),
    "latin_square_design": lambda s: latin.latin_square_design(LEVELS, seed=s),
    "orthogonal_array_design": lambda s: orthogonal.orthogonal_array_design(LEVELS, seed=s),
    "taguchi_design": lambda s: orthogonal.taguchi_design(LEVELS, seed=s),
    "blocked_factorial_design": lambda s: restricted.blocked_factorial_design(
        TWO, n_blocks=2, seed=s
    ),
    "split_plot_design": lambda s: restricted.split_plot_design(
        {"A": (-1, 1)}, {"B": (-1, 1)}, seed=s
    ),
    "factorial_2level_design": lambda s: screening.factorial_2level_design(TWO, seed=s),
    "definitive_screening_design": lambda s: screening_designs.definitive_screening_design(
        BOX3, seed=s
    ),
    "fold_over": lambda s: screening_designs.fold_over(_pb(), seed=s),
    "full_factorial_design": lambda s: screening_designs.full_factorial_design(LEVELS, seed=s),
    "generalized_subset_design": lambda s: screening_designs.generalized_subset_design(
        LEVELS, 3, seed=s
    ),
    "plackett_burman_design": lambda s: screening_designs.plackett_burman_design(TWO, seed=s),
    "supersaturated_design": lambda s: supersaturated.supersaturated_design(SEVEN, 6, seed=s),
    "supersaturated_matrix": lambda s: supersaturated.supersaturated_matrix(6, 7, seed=s),
}


def test_every_generator_with_a_seed_is_covered() -> None:
    """A new generator that takes `seed` must be added here (and normalize it)."""
    import ast
    import inspect

    found = set()
    for mod in (
        classical,
        fractional,
        latin,
        orthogonal,
        restricted,
        screening,
        screening_designs,
        spacefilling,
        supersaturated,
    ):
        found |= _seeded_public_functions(mod, ast, inspect)
    assert found == set(GENERATORS)


def _seeded_public_functions(mod, ast, inspect) -> set[str]:
    tree = ast.parse(inspect.getsource(mod))
    out = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            args = [a.arg for a in node.args.args + node.args.kwonlyargs]
            if "seed" in args:
                out.add(node.name)
    return out


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_numpy_integer_seed_matches_the_python_int(name: str) -> None:
    make = GENERATORS[name]
    assert repr(make(np.int64(3))) == repr(make(3))
    assert repr(make(np.uint32(3))) == repr(make(3))


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_generator_seed_is_accepted_and_reproducible(name: str) -> None:
    make = GENERATORS[name]
    a = make(np.random.default_rng(7))
    b = make(np.random.default_rng(7))
    assert repr(a) == repr(b)


@pytest.mark.parametrize("bad", [True, 3.0, "3", [3]])
def test_other_seed_types_are_refused_by_name(bad) -> None:
    with pytest.raises(TypeError, match="seed must be an integer, a numpy Generator or None"):
        classical.latin_hypercube_design(BOX2, 6, seed=bad)
    with pytest.raises(TypeError, match="seed must be"):
        latin.latin_square(4, seed=bad)


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_negative_seed_is_refused_by_name(name: str) -> None:
    # numpy refuses a negative seed and random.Random takes one, so without the
    # check its meaning would depend on the generator.
    with pytest.raises(ValueError, match="seed must be non-negative, got -3"):
        GENERATORS[name](-3)


def test_seed_annotation_and_docstring_say_what_is_accepted() -> None:
    """`help()` and type checkers must see the Generator option, not ``int``."""
    import inspect

    from discopt.doe._seed import SeedLike

    for name in GENERATORS:
        fn = _find(name)
        assert inspect.signature(fn).parameters["seed"].annotation in ("SeedLike", SeedLike), name
        assert "numpy.random.Generator" in (fn.__doc__ or ""), name


def _find(name: str):
    for mod in (
        classical,
        fractional,
        latin,
        orthogonal,
        restricted,
        screening,
        screening_designs,
        spacefilling,
        supersaturated,
    ):
        if hasattr(mod, name):
            return getattr(mod, name)
    raise LookupError(name)


def test_normalize_seed() -> None:
    assert normalize_seed(None) is None
    assert normalize_seed(5) == 5 and type(normalize_seed(np.int16(5))) is int
    rng = np.random.default_rng(0)
    first, second = normalize_seed(rng), normalize_seed(rng)
    assert first != second  # a generator advances, like any other use of it
    assert normalize_seed(np.random.default_rng(0)) == first
    assert 0 <= first < 2**63
    assert normalize_seed(0) == 0
    with pytest.raises(ValueError, match="non-negative"):
        normalize_seed(np.int64(-1))
