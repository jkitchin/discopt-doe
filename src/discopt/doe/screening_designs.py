"""Screening designs beyond the regular two-level factorial.

* :func:`plackett_burman_design` -- two-level designs in run counts that are
  multiples of four (12, 20, 24 ...), filling the gaps between the powers of
  two of regular fractions (Plackett & Burman 1946). Main effects are
  orthogonal; two-factor interactions are *partially* aliased with many main
  effects instead of completely aliased with one.
* :func:`definitive_screening_design` -- three-level designs of ``2m + 1``
  runs built from a conference matrix (Jones & Nachtsheim 2011; Xiao, Lin &
  Bai 2012). Main effects are orthogonal to each other *and* to every
  two-factor interaction and pure quadratic, and each factor has a centre
  level, so curvature is visible.
* :func:`fold_over` -- the mirror-image follow-up that breaks the aliasing of
  main effects with two-factor interactions in a resolution III design (or,
  folding one factor, de-aliases that factor and its interactions).
* :func:`full_factorial_design` -- every combination of any number of levels
  per factor (a general, mixed-level factorial).
* :func:`generalized_subset_design` -- a balanced fraction of that mixed-level
  factorial, split into ``reduction`` complementary subsets (Surowiec et al.
  2017); :func:`generalized_subset_indices` gives the raw level indices.
* :func:`conference_matrix` -- the Paley construction used by the DSD.

Every design is randomized: rows carry ``run_order`` (0-based, shuffled) like
the other generators in this package, so :func:`~discopt.doe.effects_estimates`,
:func:`~discopt.doe.anova_report` and :func:`~discopt.doe.aliasing.alias_structure`
apply unchanged.
"""

from __future__ import annotations

import functools
import itertools
import random
import warnings
from dataclasses import dataclass
from typing import Mapping, Sequence, cast

import numpy as np

from discopt.doe.screening import (
    FactorialDesign,
    _check_center_points_possible,
    center_point_rows,
)

from discopt.doe._seed import SeedLike, normalize_seed

# First rows of the cyclic Plackett-Burman designs (Plackett & Burman 1946).
# The design is the N - 1 cyclic shifts of the row plus a row of minus signs.
_PB_GENERATORS: dict[int, str] = {
    12: "++-+++---+-",
    20: "++--++++-+-+----++-",
    24: "+++++-+-++--++--+-+----",
}


@dataclass(frozen=True)
class GeneralFactorialDesign:
    """A randomized full factorial with any number of levels per factor.

    Attributes
    ----------
    factors : tuple of str
        Factor names in input order.
    levels : tuple of tuple
        The levels of each factor, in input order.
    rows : list of dict
        One dict per run: every factor's level plus ``replicate`` (0-based)
        and ``run_order`` (0-based, shuffled).
    """

    factors: tuple[str, ...]
    levels: tuple[tuple[object, ...], ...]
    rows: list[dict[str, object]]

    def __len__(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class GeneralizedSubsetDesign(GeneralFactorialDesign):
    """A generalized subset design: a balanced fraction of a mixed-level factorial.

    Attributes
    ----------
    factors, levels, rows
        As for :class:`GeneralFactorialDesign`. When more than one subset is
        requested every row also carries ``block`` (the subset index), since
        complementary subsets are usually run at different times.
    reduction : int
        The reduction factor: each subset holds about ``1/reduction`` of the
        full factorial.
    subsets : tuple of int
        Which of the ``reduction`` complementary subsets the rows come from.
    """

    reduction: int
    subsets: tuple[int, ...]


def plackett_burman_design(
    factors: Mapping[str, tuple[object, object]],
    *,
    n_runs: int | None = None,
    center_points: int = 0,
    replicates: int = 1,
    seed: SeedLike = None,
) -> FactorialDesign:
    """Build a randomized Plackett-Burman screening design.

    Parameters
    ----------
    factors : mapping name -> (low, high)
        Two levels per factor, numeric or categorical.
    n_runs : int, optional
        Number of runs (excluding centre points): 4, 8, 12, 16, 20, 24 or 32.
        Must exceed the number of factors. Defaults to the smallest that does.
        Powers of two use a Sylvester Hadamard matrix (a regular fraction);
        12, 20 and 24 use the cyclic Plackett-Burman generators, which are
        nonregular.
    center_points : int, default 0
        Centre runs added per replicate; with categorical factors, at each
        combination of their levels (see :func:`factorial_2level_design`).
    replicates : int, default 1
        Number of replications of the whole design.
    seed : int or numpy.random.Generator, optional
        Reproducible randomization seed.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    FactorialDesign
        ``k`` columns of the ``n_runs``-run design; unused columns are left out
        (they remain available as error or "dummy" contrasts). For 12, 20 and
        24 runs these are the first ``k`` cyclic columns. For a power of two
        the columns form the maximum-resolution (minimum-aberration where the
        standard tables apply) regular fraction: basic columns first, so
        ``k <= log2(n_runs)`` factors give a replicated full factorial, then
        generators such as ``D = ABC`` in 8 runs (resolution IV) or
        ``E = ABCD`` in 16 (resolution V). Earlier versions took the first
        ``k`` Sylvester columns, which put the third factor on the ``A x B``
        interaction column.
    """
    seed = normalize_seed(seed)
    names, lows, highs, numeric = _two_level_factors(factors, center_points)
    k = len(names)
    supported = sorted(set(_PB_GENERATORS) | {4, 8, 16, 32})
    if n_runs is None:
        fits = [n for n in supported if n > k]
        if not fits:
            raise ValueError(f"Plackett-Burman designs here support up to 31 factors, got {k}")
        n_runs = fits[0]
    if n_runs not in supported:
        raise ValueError(f"n_runs must be one of {supported}, got {n_runs}")
    if n_runs <= k:
        raise ValueError(f"n_runs ({n_runs}) must exceed the number of factors ({k})")
    H = _pb_matrix(n_runs)
    if n_runs not in _PB_GENERATORS:  # Sylvester: pick a maximum-resolution regular fraction
        m = n_runs.bit_length() - 1
        H = H[:, [c - 1 for c in _regular_two_level_columns(m, k)]]
    else:
        H = H[:, :k]
    return _two_level_from_matrix(names, lows, highs, H, center_points, replicates, seed)


def conference_matrix(order: int) -> np.ndarray:
    """A conference matrix of the given even order, by the Paley construction.

    A conference matrix ``C`` has a zero diagonal, ``+-1`` elsewhere, and
    ``C.T @ C = (order - 1) I``. Paley's construction needs ``order - 1`` to be
    a prime power; primes and 9 are supported here (orders 4, 6, 8, 10, 12, 14,
    18, 20, 24, ...). For ``order - 1 = 3 (mod 4)`` the result is
    antisymmetric, otherwise symmetric.
    """
    q = order - 1
    if order < 2 or order % 2:
        raise ValueError(f"conference matrix order must be even and >= 2, got {order}")
    if order == 2:
        return np.array([[0, 1], [1, 0]])
    chi = _quadratic_character(q)
    Q = np.array([[chi(j, i) for j in range(q)] for i in range(q)], dtype=int)
    C = np.zeros((order, order), dtype=int)
    C[0, 1:] = 1
    C[1:, 0] = -1 if q % 4 == 3 else 1
    C[1:, 1:] = Q
    return C


def definitive_screening_design(
    factors: Mapping[str, tuple[float, float]],
    *,
    fake_factors: int = 0,
    center_points: int = 1,
    seed: SeedLike = None,
) -> FactorialDesign:
    """Build a randomized definitive screening design (DSD).

    The design is a conference matrix ``C`` of order ``m``, its fold-over
    ``-C``, and centre runs: ``2m + center_points`` runs in all, each factor at
    three levels (Jones & Nachtsheim 2011). ``m`` is the number of factors
    rounded up to an even order that has a conference matrix; surplus columns
    are dropped, which is also how an odd number of factors is handled.

    Parameters
    ----------
    factors : mapping name -> (low, high)
        Numeric factors; the middle level is the midpoint.
    fake_factors : int, default 0
        Extra (unused) columns to build in. Each pair adds four runs and more
        degrees of freedom for error, the recommended way to strengthen a
        DSD's ability to fit interactions and quadratics.
    center_points : int, default 1
        Number of all-centre runs (at least 1 for the standard design).
    seed : int or numpy.random.Generator, optional
        Reproducible randomization seed.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    FactorialDesign
        Rows hold low, middle or high values; the all-middle runs are flagged
        ``is_center``. ``low``/``high`` give the extremes.
    """
    seed = normalize_seed(seed)
    names, lows, highs, numeric = _two_level_factors(factors, 0)
    if not all(numeric):
        bad = [n for n, ok in zip(names, numeric) if not ok]
        raise ValueError(f"definitive screening designs need numeric factors; got {bad}")
    if fake_factors < 0:
        raise ValueError(f"fake_factors must be >= 0, got {fake_factors}")
    if center_points < 0:
        raise ValueError(f"center_points must be >= 0, got {center_points}")
    k = len(names)
    m = max(4, k + fake_factors)
    m += m % 2
    while not _has_paley(m):
        m += 2
    C = conference_matrix(m)[:, :k]
    D = np.vstack([C, -C])
    return _two_level_from_matrix(
        names, lows, highs, D.astype(float), center_points, 1, seed, three_level=True
    )


def fold_over(
    design: FactorialDesign,
    *,
    factor: str | None = None,
    seed: SeedLike = None,
) -> FactorialDesign:
    """Append the mirror image of a two-level (or three-level) design.

    With ``factor=None`` every factor's sign is reversed in the new runs (the
    full fold-over): in a resolution III design this de-aliases every main
    effect from every two-factor interaction, giving resolution IV. With a
    factor name only that factor is reversed, which clears that factor's main
    effect and all its two-factor interactions.

    The original runs are kept in their order; the new runs follow in a fresh
    random order. Every row gets a ``block`` column (0 original, 1 fold-over),
    since the two halves are usually run at different times and a block term
    absorbs any shift between them. Centre runs are not duplicated.

    ``seed`` is a non-negative integer, or a ``numpy.random.Generator`` from which one integer is
    drawn (so two calls with one generator give two different results).
    """
    seed = normalize_seed(seed)
    if factor is not None and factor not in design.factors:
        raise ValueError(f"unknown factor {factor!r}; known: {list(design.factors)}")
    swap = {
        f: (lo, hi)
        for f, lo, hi in zip(design.factors, design.low, design.high)
        if factor is None or f == factor
    }
    rows = [dict(r, block=0) for r in design.rows]
    new_rows: list[dict[str, object]] = []
    for r in design.rows:
        if r.get("is_center"):
            continue
        new = dict(r, block=1)
        for f, (lo, hi) in swap.items():
            if r[f] == lo:
                new[f] = hi
            elif r[f] == hi:
                new[f] = lo
        new_rows.append(new)
    start = len(rows)
    order = list(range(len(new_rows)))
    random.Random(seed).shuffle(order)
    for new_idx, original_idx in enumerate(order):
        new_rows[original_idx]["run_order"] = start + new_idx
    new_rows.sort(key=lambda d: cast(int, d["run_order"]))
    return FactorialDesign(
        factors=design.factors, low=design.low, high=design.high, rows=rows + new_rows
    )


def full_factorial_design(
    levels: Mapping[str, Sequence[object]],
    *,
    replicates: int = 1,
    seed: SeedLike = None,
) -> GeneralFactorialDesign:
    """Every combination of the given levels: a general (mixed-level) factorial.

    Parameters
    ----------
    levels : mapping name -> sequence of levels
        Two or more distinct levels per factor, numeric or categorical, e.g.
        ``{"catalyst": ["A", "B", "C"], "T": [300, 350]}`` (6 runs).
    replicates : int, default 1
        Number of replications of the whole design.
    seed : int or numpy.random.Generator, optional
        Reproducible randomization seed.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.
    """
    seed = normalize_seed(seed)
    if not levels:
        raise ValueError("at least one factor required")
    if replicates < 1:
        raise ValueError(f"replicates must be >= 1, got {replicates}")
    names = tuple(levels.keys())
    lv: list[tuple[object, ...]] = []
    for n in names:
        vals = tuple(levels[n])
        if len(vals) < 2:
            raise ValueError(f"factor {n!r}: need at least 2 levels, got {len(vals)}")
        if len(set(vals)) != len(vals):
            raise ValueError(f"factor {n!r}: levels must be distinct")
        lv.append(vals)
    n_cells = int(np.prod([len(v) for v in lv]))
    if n_cells * replicates > 100_000:
        raise ValueError(f"design would have {n_cells * replicates} runs; too large")
    rows: list[dict[str, object]] = []
    for r in range(replicates):
        for combo in itertools.product(*lv):
            row: dict[str, object] = dict(zip(names, combo))
            row["replicate"] = r
            rows.append(row)
    _randomize(rows, seed)
    return GeneralFactorialDesign(factors=names, levels=tuple(lv), rows=rows)


def generalized_subset_indices(n_levels: Sequence[int], reduction: int) -> list[np.ndarray]:
    """All ``reduction`` complementary generalized subsets, as level indices.

    This is the generalized subset design (GSD) of Surowiec et al. (2017), the
    multi-level analogue of a regular fractional factorial. The levels
    ``0 .. L-1`` of each factor are dealt round-robin into ``reduction``
    partitions (level ``l`` goes to partition ``l mod reduction``), and the
    partitions are combined across factors by a cyclic orthogonal array. The
    result is equivalent to this closed form: subset ``i`` holds every run ``x``
    of the full factorial whose partition labels ``p_f = x_f mod reduction``
    satisfy

    .. math::

        p_{k} - \\sum_{f<k} p_f \\equiv i \\pmod{\\text{reduction}},

    with ``k`` the last factor. It reproduces ``pyDOE3.gsd`` run for run.

    Properties:

    * The subsets are disjoint and together are exactly the full factorial, so
      running them one after another builds up to the full design (as
      fold-overs do for two-level fractions).
    * Each subset has about ``prod(n_levels) / reduction`` runs.
    * Every level of every factor appears in every subset when each factor
      has at least ``reduction`` levels. A factor with fewer levels than
      ``reduction`` can be missing levels from a subset (for example
      ``generalized_subset_indices([2, 2], 3)``); that factor's main effect is
      then not estimable from the subset alone.
    * A factor's levels appear equally often whenever some *other* factor's
      number of levels is a multiple of ``reduction``; otherwise the counts
      differ by a little.

    Parameters
    ----------
    n_levels : sequence of int
        Number of levels of each factor (each >= 2); at least two factors.
    reduction : int
        Reduction factor, >= 2. Larger values give smaller subsets.

    Returns
    -------
    list of ndarray
        ``reduction`` integer arrays of shape ``(n_runs_i, len(n_levels))``,
        rows in lexicographic order.

    Raises
    ------
    ValueError
        If any subset would be empty ("reduction too large compared to factor
        levels"), or the inputs are invalid.
    """
    n_levels = [int(n) for n in n_levels]
    if len(n_levels) < 2:
        raise ValueError(
            "a generalized subset design needs at least 2 factors (with one factor each "
            f"subset is just a subset of its levels), got {len(n_levels)}"
        )
    if any(n < 2 for n in n_levels):
        raise ValueError(f"every factor needs at least 2 levels, got {n_levels}")
    if isinstance(reduction, bool) or int(reduction) != reduction or reduction < 2:
        raise ValueError(f"reduction must be an integer >= 2, got {reduction!r}")
    reduction = int(reduction)
    n_cells = int(np.prod(n_levels))
    if n_cells > 1_000_000:
        raise ValueError(f"full factorial has {n_cells} runs; too large")
    full = np.array(list(itertools.product(*[range(n) for n in n_levels])), dtype=int)
    labels = full % reduction
    contrast = (labels[:, -1] - labels[:, :-1].sum(axis=1)) % reduction
    subsets = [full[contrast == i] for i in range(reduction)]
    if any(len(s) == 0 for s in subsets):
        raise ValueError(
            f"reduction too large compared to factor levels: with levels {n_levels} "
            f"some of the {reduction} subsets would be empty"
        )
    return subsets


def generalized_subset_design(
    levels: Mapping[str, Sequence[object]],
    reduction: int,
    *,
    subset: int | Sequence[int] = 0,
    replicates: int = 1,
    seed: SeedLike = None,
) -> GeneralizedSubsetDesign:
    """A generalized subset design (GSD): a fraction of a mixed-level factorial.

    Regular fractional factorials need every factor at two (or a prime number
    of) levels. A GSD (Surowiec et al. 2017) fractions *any* mixed-level
    factorial -- three catalysts, four solvents and two temperatures, say --
    by a factor ``reduction``, while keeping every level of every factor in
    the design in near-equal numbers. The full factorial splits into
    ``reduction`` complementary subsets; run one, and if the results call for
    it, run another to fill in the gaps (see
    :func:`generalized_subset_indices` for the construction).

    Every level of every factor is kept when each factor has at least
    ``reduction`` levels. Otherwise a subset can drop levels, and a
    ``UserWarning`` names them (checked over all the requested subsets
    together). A selection of fewer than two runs raises.

    A GSD is not orthogonal in general, and which effects it can separate
    depends on the levels and the reduction. Check what a model needs with
    :func:`~discopt.doe.anova_report` or the information matrix before relying
    on interactions; main effects are what it is designed for.

    Parameters
    ----------
    levels : mapping name -> sequence of levels
        Two or more distinct levels per factor, numeric or categorical, as for
        :func:`full_factorial_design`.
    reduction : int
        Reduction factor, >= 2: each subset holds about ``1/reduction`` of the
        full factorial.
    subset : int or sequence of int, default 0
        Which complementary subset(s) to return, each in ``0 .. reduction-1``.
        With more than one, the rows carry ``block`` (the subset index) and the
        blocks are randomized separately, in the order given.
    replicates : int, default 1
        Number of replications of the selected runs.
    seed : int or numpy.random.Generator, optional
        Reproducible randomization seed.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    GeneralizedSubsetDesign
        Rows hold the factor levels, ``replicate`` and ``run_order``
        (plus ``block`` for several subsets).

    Examples
    --------
    >>> d = generalized_subset_design(
    ...     {"cat": ["A", "B", "C"], "solvent": ["w", "x", "y", "z"], "T": [300, 350]},
    ...     reduction=2,
    ... )
    >>> len(d)  # half of the 24-run full factorial
    12
    """
    seed = normalize_seed(seed)
    if len(levels) < 2:
        raise ValueError(f"a generalized subset design needs at least 2 factors, got {len(levels)}")
    if (
        isinstance(replicates, bool)
        or not isinstance(replicates, (int, np.integer))
        or replicates < 1
    ):
        raise ValueError(f"replicates must be an integer >= 1, got {replicates!r}")
    names = tuple(levels.keys())
    reserved = sorted({"replicate", "run_order", "block"} & set(names))
    if reserved:
        raise ValueError(f"factor names {reserved} are reserved for design bookkeeping columns")
    lv: list[tuple[object, ...]] = []
    for n in names:
        vals = tuple(levels[n])
        if len(vals) < 2:
            raise ValueError(f"factor {n!r}: need at least 2 levels, got {len(vals)}")
        if len(set(vals)) != len(vals):
            raise ValueError(f"factor {n!r}: levels must be distinct")
        lv.append(vals)
    all_subsets = generalized_subset_indices([len(v) for v in lv], reduction)
    chosen: tuple[int, ...] = (
        (subset,) if isinstance(subset, (int, np.integer)) else tuple(subset)  # type: ignore[arg-type]
    )
    if not chosen:
        raise ValueError("subset must name at least one subset")
    for s in chosen:
        if isinstance(s, bool) or int(s) != s or not 0 <= s < reduction:
            raise ValueError(f"subset must be in 0..{reduction - 1}, got {s!r}")
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"subsets must be distinct, got {list(chosen)}")
    chosen = tuple(int(s) for s in chosen)
    picked = np.vstack([all_subsets[s] for s in chosen])
    if len(picked) < 2:
        raise ValueError(
            f"subset(s) {list(chosen)} of reduction {reduction} hold only {len(picked)} run; "
            "use a smaller reduction or more subsets"
        )
    dropped = {
        n: [lv[i][j] for j in range(len(lv[i])) if j not in set(picked[:, i].tolist())]
        for i, n in enumerate(names)
    }
    dropped = {n: d for n, d in dropped.items() if d}
    if dropped:
        warnings.warn(
            f"generalized subset(s) {list(chosen)} (reduction {reduction}) leave out levels "
            f"{dropped}: those main effects cannot be estimated from these runs alone. Every "
            "level is kept when each factor has at least `reduction` levels; use a smaller "
            "reduction or add subsets.",
            UserWarning,
            stacklevel=2,
        )
    multi = len(chosen) > 1
    rows: list[dict[str, object]] = []
    for block_idx, s in enumerate(chosen):
        block: list[dict[str, object]] = []
        for r in range(replicates):
            for idx in all_subsets[s]:
                row: dict[str, object] = {n: lv[i][int(idx[i])] for i, n in enumerate(names)}
                row["replicate"] = r
                if multi:
                    row["block"] = s
                block.append(row)
        _randomize(block, None if seed is None else seed + block_idx)
        for row in block:
            row["run_order"] = cast(int, row["run_order"]) + len(rows)
        rows.extend(block)
    return GeneralizedSubsetDesign(
        factors=names, levels=tuple(lv), rows=rows, reduction=int(reduction), subsets=chosen
    )


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


# Minimum-aberration generators of regular 2^(k-p) fractions in 2^m runs, as
# bit patterns over the basic columns (bit i = basic factor i; 7 = ABC), found
# by exhaustive search over word-length patterns (ties broken toward
# higher-weight generators). Keys are (m, k); the basic columns 1, 2, 4, ...
# always come first. Agrees with Chen, Sun & Wu (1993) / Montgomery Table 8.14.
_MA_GENERATORS: dict[tuple[int, int], tuple[int, ...]] = {
    (2, 3): (3,),
    (3, 4): (7,),
    (3, 5): (7, 3),
    (3, 6): (7, 3, 5),
    (3, 7): (7, 3, 5, 6),
    (4, 5): (15,),
    (4, 6): (7, 11),
    (4, 7): (7, 11, 13),
    (4, 8): (7, 11, 13, 14),
    (4, 9): (15, 7, 11, 13, 14),
    (4, 10): (15, 7, 11, 13, 14, 3),
    (4, 11): (15, 7, 11, 13, 14, 3, 5),
    (4, 12): (15, 7, 11, 13, 14, 3, 5, 9),
    (4, 13): (15, 7, 11, 13, 14, 3, 5, 6, 9),
    (4, 14): (15, 7, 11, 13, 14, 3, 5, 6, 9, 10),
    (4, 15): (15, 7, 11, 13, 14, 3, 5, 6, 9, 10, 12),
    (5, 6): (31,),
    (5, 7): (15, 23),
    (5, 8): (15, 23, 27),
    (5, 9): (15, 23, 27, 29),
    (5, 10): (15, 23, 27, 29, 30),
    (5, 11): (31, 7, 11, 13, 19, 21),
    (6, 7): (63,),
    (6, 8): (31, 39),
    (6, 9): (31, 47, 51),
}


def _popcount(x: int) -> int:
    return bin(x).count("1")


@functools.lru_cache(maxsize=None)
def _regular_two_level_columns(m: int, k: int) -> tuple[int, ...]:
    """Bit patterns (``1 .. 2**m - 1``) of ``k`` columns of a ``2**m``-run array.

    Pattern ``c`` is the Sylvester / Yates-order column whose entry in run
    ``r`` is ``(-1) ** popcount(r & c)``. The choice has maximum resolution:
    the basic columns for ``k <= m``; the tabulated minimum-aberration
    fraction where available; otherwise, while ``k <= 2**(m-1)``, odd-weight
    columns only (no word of length 3, so resolution IV, which is the maximum
    there), added greedily to keep the fewest length-4 words; beyond that every
    odd-weight column plus even-weight columns chosen greedily to keep the
    fewest length-3 then length-4 words (resolution III is then the maximum).
    """
    n = 2**m
    if not 1 <= k < n:
        raise ValueError(f"need 1 <= k < {n} columns in a {n}-run array, got {k}")
    basics = tuple(1 << i for i in range(m))
    if k <= m:
        return basics[:k]
    if (m, k) in _MA_GENERATORS:
        return basics + _MA_GENERATORS[(m, k)]
    chosen = list(basics)
    if k > n // 2:
        chosen += sorted(
            (c for c in range(1, n) if _popcount(c) % 2 and c not in basics),
            key=lambda c: (-_popcount(c), c),
        )
    pool = [c for c in range(1, n) if c not in chosen and (k > n // 2 or _popcount(c) % 2)]
    pool.sort(key=lambda c: (-_popcount(c), c))
    while len(chosen) < k:
        have = set(chosen)
        pairs = [a ^ b for a, b in itertools.combinations(chosen, 2)]

        def cost(c: int) -> tuple[int, int]:
            # New words through column c: length 3 (c = a b), length 4 (c = a b d).
            return (pairs.count(c), sum(1 for x in pairs if (x ^ c) in have))

        best = min(pool, key=cost)
        pool.remove(best)
        chosen.append(best)
    return tuple(chosen)


def _pb_matrix(n: int) -> np.ndarray:
    """``n x (n-1)`` two-level design with orthogonal, balanced columns."""
    if n in _PB_GENERATORS:
        g = np.array([1 if c == "+" else -1 for c in _PB_GENERATORS[n]])
        rows = [np.roll(g, i) for i in range(n - 1)] + [-np.ones(n - 1, dtype=int)]
        return np.array(rows)
    H = np.array([[1]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H[:, 1:]  # drop the all-ones column


def _is_prime(q: int) -> bool:
    return q >= 2 and all(q % d for d in range(2, int(q**0.5) + 1))


def _has_paley(order: int) -> bool:
    q = order - 1
    return order == 2 or _is_prime(q) or q == 9


def _quadratic_character(q: int):
    """``chi(a, b)`` = quadratic character of ``a - b`` in GF(q), q prime or 9."""
    if _is_prime(q):
        squares = {(i * i) % q for i in range(1, q)}

        def chi_p(a: int, b: int) -> int:
            d = (a - b) % q
            return 0 if d == 0 else (1 if d in squares else -1)

        return chi_p
    if q == 9:
        # GF(9) = GF(3)[i] / (i^2 + 1); element e <-> (e // 3) + (e % 3) i.
        def mul(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
            return ((x[0] * y[0] - x[1] * y[1]) % 3, (x[0] * y[1] + x[1] * y[0]) % 3)

        elems = [(e // 3, e % 3) for e in range(9)]
        squares9 = {mul(x, x) for x in elems if x != (0, 0)}

        def chi_9(a: int, b: int) -> int:
            d = ((a // 3 - b // 3) % 3, (a % 3 - b % 3) % 3)
            return 0 if d == (0, 0) else (1 if d in squares9 else -1)

        return chi_9
    raise ValueError(f"no Paley conference matrix for order {q + 1}")


def _two_level_factors(
    factors: Mapping[str, tuple[object, object]], center_points: int
) -> tuple[tuple[str, ...], list[object], list[object], list[bool]]:
    if not factors:
        raise ValueError("at least one factor required")
    if center_points < 0:
        raise ValueError(f"center_points must be >= 0, got {center_points}")
    names = tuple(factors.keys())
    lows: list[object] = []
    highs: list[object] = []
    numeric: list[bool] = []
    for n in names:
        lo, hi = factors[n]
        if lo == hi:
            raise ValueError(f"factor {n!r}: low and high levels must differ")
        lows.append(lo)
        highs.append(hi)
        numeric.append(_is_numeric(lo) and _is_numeric(hi))
    _check_center_points_possible(names, numeric, center_points)
    return names, lows, highs, numeric


def _two_level_from_matrix(
    names: tuple[str, ...],
    lows: list[object],
    highs: list[object],
    M: np.ndarray,
    center_points: int,
    replicates: int,
    seed: int | None,
    *,
    three_level: bool = False,
) -> FactorialDesign:
    if replicates < 1:
        raise ValueError(f"replicates must be >= 1, got {replicates}")
    k = len(names)

    def mid(i: int) -> float:
        return (float(cast(float, lows[i])) + float(cast(float, highs[i]))) / 2.0

    rows: list[dict[str, object]] = []
    for r in range(replicates):
        for code in M:
            row: dict[str, object] = {}
            for i in range(k):
                c = code[i]
                row[names[i]] = highs[i] if c > 0 else (lows[i] if c < 0 else mid(i))
            row["replicate"] = r
            row["is_center"] = bool(three_level and np.all(code == 0))
            rows.append(row)
        for cp in center_point_rows(names, lows, highs, center_points):
            cp["replicate"] = r
            rows.append(cp)
    _randomize(rows, seed)
    return FactorialDesign(factors=names, low=tuple(lows), high=tuple(highs), rows=rows)


def _randomize(rows: list[dict[str, object]], seed: int | None) -> None:
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    for new_idx, original_idx in enumerate(order):
        rows[original_idx]["run_order"] = new_idx
    rows.sort(key=lambda d: cast(int, d["run_order"]))


def _is_numeric(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


__all__ = [
    "GeneralFactorialDesign",
    "GeneralizedSubsetDesign",
    "conference_matrix",
    "definitive_screening_design",
    "fold_over",
    "full_factorial_design",
    "generalized_subset_design",
    "generalized_subset_indices",
    "plackett_burman_design",
]
