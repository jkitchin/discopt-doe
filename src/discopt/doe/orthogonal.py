"""Orthogonal arrays and Taguchi robust-parameter designs.

An **orthogonal array** of strength 2, written :math:`L_N(s_1^{k_1} s_2^{k_2}\\cdots)`,
has :math:`N` runs and columns whose levels appear equally often, and *every
pair* of columns shows every combination of levels equally often. Assigning one
factor per column gives a main-effects design in which each main effect is
estimated independently of the others (Hedayat, Sloane & Stufken 1999).

* :func:`orthogonal_array` returns a catalogued array by its Taguchi name
  (``"L8"``, ``"L9"``, ``"L18"`` ...); :func:`orthogonal_array_catalog` lists
  them. :func:`is_orthogonal_array` checks the defining property.
* :func:`orthogonal_array_design` assigns named factors and their levels to the
  columns of an array and randomizes the runs, like the other generators here.
* :func:`taguchi_design` crosses an *inner* (control-factor) array with an
  *outer* (noise-factor) array, Taguchi's product array for robust design.
* :func:`signal_to_noise` and :func:`taguchi_analysis` reduce the replicated or
  noise-crossed responses to signal-to-noise ratios and the response table of
  level means, deltas, ranks and the best level of each control factor.

Construction
------------
The symmetric arrays :math:`L_{s^n}(s^{(s^n-1)/(s-1)})` (L4, L8, L16, L32, L64,
L9, L27, L81, L16b, L64b, L25, L49) are the Rao-Hamming arrays over the Galois
field GF(:math:`s`): the rows are every vector :math:`u \\in GF(s)^n`, the
columns every non-zero vector :math:`v` up to scalar multiples, and the entry is
:math:`u \\cdot v`. Columns follow Taguchi's standard numbering for the
two-level arrays and L9/L27 (column 3 of L8 is the A x B interaction column,
column 7 is A x B x C, and so on); every array records the defining contrast of
each column in :attr:`OrthogonalArrayInfo.generators`, so interaction columns
can be located without linear graphs (Rao 1947). L12 is the 12-run
Plackett-Burman array (Plackett & Burman 1946) and L18 (:math:`2^1 3^7`) is
Taguchi's mixed-level table (Taguchi 1987; Phadke 1989).

Levels are coded ``0 .. s-1`` in the raw arrays (Taguchi tables print ``1 .. s``).
"""

from __future__ import annotations

import functools
import itertools
import math
import random
import warnings
from dataclasses import dataclass, field
from typing import Mapping, Sequence, cast

import numpy as np

from discopt.doe.latin import _find_irreducible, _prime_power
from discopt.doe.screening_designs import (
    GeneralFactorialDesign,
    _pb_matrix,
    _regular_two_level_columns,
)
from discopt.doe._seed import SeedLike, normalize_seed
from discopt.doe.anova import _format_level

# Rao-Hamming arrays: name -> (s, n). Runs s**n, (s**n - 1)/(s - 1) columns.
_RAO_HAMMING: dict[str, tuple[int, int]] = {
    "L4": (2, 2),
    "L8": (2, 3),
    "L16": (2, 4),
    "L32": (2, 5),
    "L64": (2, 6),
    "L9": (3, 2),
    "L27": (3, 3),
    "L81": (3, 4),
    "L16b": (4, 2),
    "L64b": (4, 3),
    "L25": (5, 2),
    "L49": (7, 2),
}

# Taguchi's L18 (2^1 x 3^7), printed 1-based as in the standard tables
# (Taguchi 1987; Phadke 1989). Its strength 2 is checked in the tests.
_L18 = """
1 1 1 1 1 1 1 1
1 1 2 2 2 2 2 2
1 1 3 3 3 3 3 3
1 2 1 1 2 2 3 3
1 2 2 2 3 3 1 1
1 2 3 3 1 1 2 2
1 3 1 2 1 3 2 3
1 3 2 3 2 1 3 1
1 3 3 1 3 2 1 2
2 1 1 3 3 2 2 1
2 1 2 1 1 3 3 2
2 1 3 2 2 1 1 3
2 2 1 2 3 1 3 2
2 2 2 3 1 2 1 3
2 2 3 1 2 3 2 1
2 3 1 3 2 3 1 2
2 3 2 1 3 1 2 3
2 3 3 2 1 2 3 1
"""

_SN_KINDS = ("larger", "smaller", "nominal", "nominal_variance")

# Columns every design row carries; a factor with one of these names would be
# silently overwritten.
_RESERVED = frozenset({"replicate", "run_order"})


# --------------------------------------------------------------------------
# Catalogue
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OrthogonalArrayInfo:
    """Description of a catalogued orthogonal array.

    Attributes
    ----------
    name : str
        Taguchi name, e.g. ``"L18"``.
    runs : int
        Number of rows.
    levels : tuple of int
        Number of levels of each column, in column order.
    strength : int
        Every ``strength`` columns contain each level combination equally
        often (2 for every catalogued array).
    generators : tuple of str or None
        For the Rao-Hamming arrays, the defining contrast of each column in
        terms of the basic columns ``A, B, C, ...`` (``"AB"`` is ``A + B``,
        ``"A^2B"`` is ``2A + B`` over GF(s)). ``None`` for L12 and L18, which
        are nonregular.
    """

    name: str
    runs: int
    levels: tuple[int, ...]
    strength: int = 2
    generators: tuple[str, ...] | None = None

    @property
    def signature(self) -> str:
        """Level signature such as ``"2^1 3^7"``."""
        counts: dict[int, int] = {}
        for s in self.levels:
            counts[s] = counts.get(s, 0) + 1
        return " ".join(f"{s}^{c}" for s, c in sorted(counts.items()))

    def __str__(self) -> str:
        return f"{self.name}({self.signature})"


def orthogonal_array_catalog() -> list[OrthogonalArrayInfo]:
    """Every catalogued orthogonal array, smallest first.

    Returns
    -------
    list of OrthogonalArrayInfo
        Sorted by number of runs, then by name.
    """
    infos = [_info(name) for name in [*_RAO_HAMMING, "L12", "L18"]]
    return sorted(infos, key=lambda i: (i.runs, i.name))


def orthogonal_array(name: str) -> np.ndarray:
    """A catalogued orthogonal array by its Taguchi name.

    Parameters
    ----------
    name : str
        One of ``L4, L8, L9, L12, L16, L16b, L18, L25, L27, L32, L49, L64,
        L64b, L81`` (case-insensitive). ``L16b`` is :math:`4^5` and ``L64b``
        is :math:`4^{21}`.

    Returns
    -------
    ndarray of int, shape (runs, columns)
        Levels coded ``0 .. s-1``. Rows are in standard (unrandomized) order.
    """
    key = _canonical_name(name)
    if key in _RAO_HAMMING:
        return _rao_hamming(*_RAO_HAMMING[key])[0].copy()
    if key == "L12":
        A = (_pb_matrix(12) > 0).astype(int)
        # Standard order: the all-low run first.
        return np.vstack([A[-1:], A[:-1]])
    if key == "L18":
        return np.array([[int(c) for c in line.split()] for line in _L18.strip().splitlines()]) - 1
    raise AssertionError(key)  # pragma: no cover - _canonical_name guards this


def is_orthogonal_array(array: np.ndarray | Sequence[Sequence[int]], strength: int = 2) -> bool:
    """Whether every ``strength`` columns show each level combination equally often.

    Parameters
    ----------
    array : array-like, shape (runs, columns)
        Any symbols; each column's levels are its distinct values.
    strength : int, default 2
        The strength to check (1 means every column is balanced).
    """
    A = np.asarray(array)
    if A.ndim != 2 or A.shape[0] == 0:
        raise ValueError("array must be a non-empty 2-D array")
    if strength < 1:
        raise ValueError(f"strength must be >= 1, got {strength}")
    n, k = A.shape
    if strength > k:
        return False
    codes = [np.unique(A[:, j], return_inverse=True) for j in range(k)]
    for cols in itertools.combinations(range(k), strength):
        sizes = [len(codes[j][0]) for j in cols]
        cells = math.prod(sizes)
        if n % cells:
            return False
        flat = np.zeros(n, dtype=np.int64)
        for j in cols:
            flat = flat * len(codes[j][0]) + codes[j][1].ravel()
        counts = np.bincount(flat, minlength=cells)
        if not np.all(counts == n // cells):
            return False
    return True


# --------------------------------------------------------------------------
# Designs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OrthogonalArrayDesign(GeneralFactorialDesign):
    """Named factors assigned to the columns of an orthogonal array.

    Attributes
    ----------
    factors, levels, rows
        As for :class:`~discopt.doe.GeneralFactorialDesign`; rows carry each
        factor's level, ``replicate`` and ``run_order``.
    array : str
        Name of the array used.
    columns : tuple
        The **1-based** column (Taguchi numbering) each factor sits in, or a
        tuple of three columns ``(a, b, a x b)`` for a four-level factor
        merged from a two-level array.
    assignment : tuple of str
        How each factor was placed: ``"column"`` (a column with exactly its
        number of levels), ``"dummy"`` (a column with more levels than the
        factor, some factor levels repeated) or ``"merged"``.
    """

    array: str
    columns: tuple[int | tuple[int, int, int], ...]
    assignment: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaguchiDesign(GeneralFactorialDesign):
    """A Taguchi product (crossed) array: inner control array x outer noise array.

    Attributes
    ----------
    factors, levels, rows
        All factors, control first then noise. Every row holds one control
        setting (an inner-array run) at one noise setting (an outer-array
        run), plus ``replicate`` and ``run_order``.
    control_factors, noise_factors : tuple of str
        The two groups of factors. Pass ``control_factors`` to
        :func:`taguchi_analysis`.
    inner, outer : OrthogonalArrayDesign or None
        The two arrays before crossing, in **standard (unrandomized) array
        order**: their ``run_order`` is the array row index, not the order in
        which runs are made (that is ``rows[i]["run_order"]``). ``outer`` is
        ``None`` without noise factors, when the repeats are plain replicates.
    """

    control_factors: tuple[str, ...]
    noise_factors: tuple[str, ...]
    inner: OrthogonalArrayDesign
    outer: OrthogonalArrayDesign | None = None


def orthogonal_array_design(
    levels: Mapping[str, Sequence[object]],
    *,
    array: str | None = None,
    columns: Mapping[str, int] | Sequence[int] | None = None,
    replicates: int = 1,
    seed: SeedLike = None,
) -> OrthogonalArrayDesign:
    """Assign factors to the columns of an orthogonal array.

    Every main effect is estimable and orthogonal to every other; interactions
    are aliased with main effects or with each other, so this is a
    main-effects design. Put a factor whose interaction matters on a column
    whose interaction column (see :attr:`OrthogonalArrayInfo.generators`) is
    left empty, or check the result with
    :func:`~discopt.doe.aliasing.alias_structure` for two-level arrays.

    Parameters
    ----------
    levels : mapping name -> sequence of levels
        The levels of each factor, numeric or categorical.
    array : str, optional
        Taguchi name of the array (see :func:`orthogonal_array_catalog`).
        Defaults to the smallest catalogued array in which every factor has a
        column with exactly its number of levels. If no array fits that way,
        the two classical Taguchi techniques below are used, choosing the
        array that needs the fewest dummy-level factors, then the fewest runs
        (two 2-level and three 3-level factors go in L18, one 4-level and
        four 2-level factors in L8).
    columns : mapping name -> column, or sequence of columns, optional
        Needs ``array``. The **1-based** column of each factor, as numbered in
        Taguchi's tables, or a tuple ``(a, b, c)`` of three columns of a
        two-level array to merge into a four-level factor. By default, for
        two-level factors in a two-level array (L4, L8, L16, L32, L64), the
        columns form the maximum-resolution regular fraction
        (minimum-aberration where the standard tables apply): three factors in
        L8 make a full factorial, four a resolution IV half fraction, five in
        L16 resolution V, six to eight in L16 and seven to sixteen in L32
        resolution IV. Otherwise the basic (independent) columns are filled
        first and then the highest-order interaction columns. An explicit assignment that puts a factor on the interaction
        column of two other assigned factors (``columns=[1, 2, 3]`` in L8:
        column 3 is 1 x 2) is allowed, as in Taguchi practice, but raises a
        ``UserWarning`` naming the aliased interaction (regular arrays only).
    replicates : int, default 1
        Number of replications of the whole array.
    seed : int or numpy.random.Generator, optional
        Reproducible randomization seed.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    OrthogonalArrayDesign

    Notes
    -----
    Two classical techniques fit factors whose level counts no array matches
    exactly (Phadke 1989):

    * **Dummy levels.** An ``s``-level factor goes on a column with ``t > s``
      levels, and column level ``j`` becomes factor level ``j mod s``: the
      first levels are run more often. List first the level you want the most
      precision on (often the current setting). Each pair of columns then has
      *proportional* rather than equal frequencies, which still keeps the
      main effects orthogonal; :func:`is_orthogonal_array` is ``False`` on
      such a design, as the level counts are unequal.
    * **Column merging.** Three columns ``a, b`` and their interaction column
      ``a x b`` of a two-level array carry one four-level factor,
      level ``2 a + b``. All three columns are used up. This is how L8 holds a
      4-level factor and four 2-level ones.

    :attr:`OrthogonalArrayDesign.assignment` records which technique, if
    any, each factor needed. Some combinations have no economical array
    here: a 6-level factor, for example, needs L49. When the automatically
    chosen array has more runs than the full factorial, a ``UserWarning``
    suggests :func:`~discopt.doe.full_factorial_design` or
    :func:`~discopt.doe.generalized_subset_design` instead.
    """
    seed = normalize_seed(seed)
    return _build_oa_design(levels, array, columns, replicates, seed, randomize=True)


def _build_oa_design(
    levels: Mapping[str, Sequence[object]],
    array: str | None,
    columns: Mapping[str, int] | Sequence[int] | None,
    replicates: int,
    seed: int | None,
    *,
    randomize: bool,
    stacklevel: int = 3,
) -> OrthogonalArrayDesign:
    names, lv = _validate_levels(levels)
    replicates = _check_replicates(replicates)
    sizes = [len(v) for v in lv]
    if array is not None:
        info = _info(array)
        slots = _assign_columns(names, sizes, info, columns)
        if columns is not None:
            # Only a user's own assignment: the automatic one fills the basic
            # columns and then the highest-order interactions on purpose (a
            # resolution IV fraction while it can), and saturating an array is
            # then the documented main-effects trade-off.
            _warn_interaction_columns(names, slots, info, stacklevel=stacklevel + 1)
    elif columns is not None:
        raise ValueError("columns= needs array= (column numbers refer to a specific array)")
    else:
        info, slots = _smallest_array(sizes)
        n_full = math.prod(sizes)
        if info.runs > n_full:
            warnings.warn(
                f"the smallest suitable orthogonal array, {info.name}, has {info.runs} runs, "
                f"more than the {n_full}-run full factorial of these levels. Use "
                "full_factorial_design instead, or generalized_subset_design for a "
                "smaller fraction.",
                UserWarning,
                stacklevel=3,
            )
    A = orthogonal_array(info.name)
    idx = np.column_stack([_slot_levels(A, slot, s) for slot, s in zip(slots, sizes)])
    rows: list[dict[str, object]] = []
    for r in range(replicates):
        for code in idx:
            row: dict[str, object] = {n: lv[i][int(code[i])] for i, n in enumerate(names)}
            row["replicate"] = r
            rows.append(row)
    if randomize:
        _randomize(rows, seed)
    else:
        for i, row in enumerate(rows):
            row["run_order"] = i
    return OrthogonalArrayDesign(
        factors=names,
        levels=tuple(lv),
        rows=rows,
        array=info.name,
        columns=tuple(
            c[0] + 1 if len(c) == 1 else cast(tuple[int, int, int], tuple(j + 1 for j in c))
            for c in slots
        ),
        assignment=tuple(
            "merged" if len(c) > 1 else ("column" if info.levels[c[0]] == s else "dummy")
            for c, s in zip(slots, sizes)
        ),
    )


def taguchi_design(
    control: Mapping[str, Sequence[object]],
    noise: Mapping[str, Sequence[object]] | None = None,
    *,
    inner: str | None = None,
    outer: str | None = None,
    inner_columns: Mapping[str, int] | Sequence[int] | None = None,
    outer_columns: Mapping[str, int] | Sequence[int] | None = None,
    replicates: int = 1,
    seed: SeedLike = None,
) -> TaguchiDesign:
    """A Taguchi robust-parameter design: control array crossed with noise array.

    The control factors are the settings you will choose; the noise factors
    are conditions you can vary in the experiment but not in production (raw
    material lot, ambient humidity, operator). Every control run (a row of the
    *inner* array) is tested at every noise run (a row of the *outer* array),
    so each control setting gets a spread of responses from which
    :func:`taguchi_analysis` computes a signal-to-noise ratio: the settings
    with the best S/N are the ones least sensitive to the noise
    (Taguchi 1987; Phadke 1989).

    Parameters
    ----------
    control : mapping name -> sequence of levels
        Control factors and their levels.
    noise : mapping name -> sequence of levels, optional
        Noise factors. Without them each control run is repeated
        ``replicates`` times (which must then be at least 2) and the S/N
        reflects plain replication error.
    inner, outer : str, optional
        Taguchi names of the inner and outer arrays, or ``"full"`` for the
        full factorial of those factors. By default the smallest array that
        fits (see :func:`orthogonal_array_design`), or the full factorial when
        that has fewer runs: one two-level noise factor gives a 2-run outer
        array, not L4. The array used is ``inner.array`` / ``outer.array``
        (``"full"`` for a full factorial).
    inner_columns, outer_columns : optional
        **1-based** column assignments, as in :func:`orthogonal_array_design`.
    replicates : int, default 1
        Repeats of every (control, noise) cell. Without noise factors this is
        the number of measurements per control run, and must be at least 2
        for a nominal-the-best S/N.
    seed : int or numpy.random.Generator, optional
        Reproducible randomization seed. The whole product array is
        randomized; restrict the order yourself if the noise conditions are
        hard to change.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    TaguchiDesign
    """
    seed = normalize_seed(seed)
    replicates = _check_replicates(replicates)
    if outer is not None and not noise:
        raise ValueError("outer array given but no noise factors")
    if outer_columns is not None and not noise:
        raise ValueError("outer_columns given but no noise factors")
    clash = set(control) & set(noise or {})
    if clash:
        raise ValueError(f"factor(s) {sorted(clash)} are both control and noise factors")
    # The arrays are crossed in their standard (unrandomized) order, so the
    # product array, and with it the seeded randomization below, is reproducible.
    inner_d = _taguchi_array(control, inner, inner_columns)
    if not noise and replicates < 2:
        # taguchi_analysis could never analyse it: one response per setting.
        raise ValueError(
            "taguchi_design needs noise factors or replicates >= 2: the S/N ratio needs "
            "repeated responses at each control setting"
        )
    outer_d = _taguchi_array(noise, outer, outer_columns) if noise else None

    def strip(d: OrthogonalArrayDesign) -> list[dict[str, object]]:
        return [{f: r[f] for f in d.factors} for r in d.rows]

    inner_rows = strip(inner_d)
    outer_rows = strip(outer_d) if outer_d else [{}]
    rows: list[dict[str, object]] = []
    for rep in range(replicates):
        for ir in inner_rows:
            for orow in outer_rows:
                rows.append({**ir, **orow, "replicate": rep})
    _randomize(rows, seed)
    noise_names = outer_d.factors if outer_d else ()
    return TaguchiDesign(
        factors=inner_d.factors + noise_names,
        levels=inner_d.levels + (outer_d.levels if outer_d else ()),
        rows=rows,
        control_factors=inner_d.factors,
        noise_factors=noise_names,
        inner=inner_d,
        outer=outer_d,
    )


def _taguchi_array(
    levels: Mapping[str, Sequence[object]],
    name: str | None,
    columns: Mapping[str, int] | Sequence[int] | None,
) -> OrthogonalArrayDesign:
    """One side of a product array, in standard (unrandomized) order.

    ``name="full"`` asks for the full factorial. With no name and no column
    assignment, the full factorial is also used when it is smaller than the
    smallest catalogued array that fits, since crossing an oversized array
    multiplies the waste by the other array's size.
    """
    names, lv = _validate_levels(levels)
    n_full = math.prod(len(v) for v in lv)
    if name is not None and name.strip().lower() in ("full", "full factorial"):
        if columns is not None:
            raise ValueError("column assignments do not apply to a full factorial")
        if n_full > _MAX_FULL_FACTORIAL:
            raise ValueError(
                f"a full factorial of {', '.join(names)} has {n_full} runs, more than "
                f"{_MAX_FULL_FACTORIAL}; name an orthogonal array instead"
            )
        return _full_factorial_array(names, lv)
    if name is None and columns is None:
        # Only when an array fits and the full factorial is smaller than it.
        # When no array fits, _smallest_array's error (which points to
        # generalized_subset_design) is the right answer: the full factorial
        # can be astronomically large (2**70 rows for 70 two-level factors).
        info, _ = _smallest_array([len(v) for v in lv])
        if n_full < info.runs:
            return _full_factorial_array(names, lv)
    return _build_oa_design(levels, name, columns, 1, None, randomize=False, stacklevel=4)


# An explicit "full" side of a product array is refused above this many runs,
# rather than enumerated until memory runs out.
_MAX_FULL_FACTORIAL = 100_000


def _full_factorial_array(
    names: tuple[str, ...], lv: list[tuple[object, ...]]
) -> OrthogonalArrayDesign:
    rows: list[dict[str, object]] = []
    for i, combo in enumerate(itertools.product(*lv)):
        rows.append({**dict(zip(names, combo)), "replicate": 0, "run_order": i})
    return OrthogonalArrayDesign(
        factors=names,
        levels=tuple(lv),
        rows=rows,
        array="full",
        columns=tuple(range(1, len(names) + 1)),
        assignment=("column",) * len(names),
    )


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def signal_to_noise(y: Sequence[float] | np.ndarray, kind: str) -> float:
    """Taguchi's signal-to-noise ratio of repeated responses, in decibels.

    Larger is always better, whatever the goal for the response itself.

    Parameters
    ----------
    y : sequence of float
        The responses observed for one control setting (across noise
        conditions and/or replicates).
    kind : {"larger", "smaller", "nominal", "nominal_variance"}
        * ``"larger"`` (larger-the-better): :math:`-10\\log_{10}\\overline{1/y^2}`.
          Defined for positive responses only; zero or negative values raise
          (shift or transform the response first).
        * ``"smaller"`` (smaller-the-better): :math:`-10\\log_{10}\\overline{y^2}`.
          The ideal is 0, so this assumes nonnegative responses (or a signed
          deviation from 0); negative values warn, since ``-10`` scores as
          badly as ``+10``.
        * ``"nominal"`` (nominal-the-best, Taguchi's type I):
          :math:`10\\log_{10}(\\bar y^2/s^2)`, with :math:`s^2` the sample
          variance (``ddof=1``), for a response put on target by a scaling
          (adjustment) factor (Taguchi 1987). Some texts subtract the bias
          :math:`s^2/n` from :math:`\\bar y^2` (Phadke 1989), which subtracts
          :math:`1/n` inside the logarithm; the two agree closely whenever
          :math:`\\bar y^2/s^2 \\gg 1/n`. Needs two or more non-identical
          values.
        * ``"nominal_variance"``: :math:`-10\\log_{10} s^2`, nominal-the-best
          when the mean is adjusted by shifting, or can be zero or negative.
    """
    if kind not in _SN_KINDS:
        raise ValueError(f"kind must be one of {_SN_KINDS}, got {kind!r}")
    arr = np.asarray(y, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("at least one response value is required")
    if not np.all(np.isfinite(arr)):
        raise ValueError("responses must be finite")
    if kind == "smaller":
        if np.any(arr < 0):
            warnings.warn(
                "smaller-the-better S/N measures the distance of y from 0 (mean of y^2), "
                f"so negative responses {arr[arr < 0].tolist()[:5]} count as badly as "
                "positive ones of the same size. That is right for a signed deviation "
                "whose ideal is 0; if more negative is better, use kind='larger' on a "
                "positive transform of -y instead.",
                UserWarning,
                stacklevel=2,
            )
        msd = float(np.mean(arr**2))
        return math.inf if msd == 0 else -10.0 * math.log10(msd)
    if kind == "larger":
        if np.any(arr <= 0):
            raise ValueError(
                "larger-the-better S/N is defined for positive responses only; got "
                f"{arr[arr <= 0].tolist()}. Shift or transform the response first."
            )
        return -10.0 * math.log10(float(np.mean(1.0 / arr**2)))
    if arr.size < 2:
        raise ValueError(f"{kind!r} S/N needs at least 2 responses per control setting")
    var = float(np.var(arr, ddof=1))
    if var == 0:
        return math.inf
    if kind == "nominal_variance":
        return -10.0 * math.log10(var)
    mean = float(np.mean(arr))
    if mean == 0:
        raise ValueError("nominal-the-best S/N needs a non-zero mean; use 'nominal_variance'")
    return 10.0 * math.log10(mean**2 / var)


@dataclass
class TaguchiAnalysis:
    """Result of :func:`taguchi_analysis`.

    Attributes
    ----------
    response : str
    kind : str
        The S/N type used.
    factors : tuple of str
        The control factors analysed.
    runs : list of dict
        One entry per control setting (inner-array run): the levels of every
        control factor, ``n`` (number of
        responses), ``mean``, ``std`` and ``sn``.
    level_sn, level_mean : dict factor -> dict level -> float
        Average S/N and average response at each level of each factor (the
        two Taguchi response tables).
    delta_sn, delta_mean : dict factor -> float
        Range (max - min) of the level averages.
    rank : dict factor -> int
        1 for the factor with the largest S/N delta.
    best_levels : dict factor -> level
        The level with the highest average S/N.
    grand_sn, grand_mean : float
        Averages over all control runs.
    """

    response: str
    kind: str
    factors: tuple[str, ...]
    runs: list[dict[str, object]]
    level_sn: dict[str, dict[object, float]]
    level_mean: dict[str, dict[object, float]]
    delta_sn: dict[str, float]
    delta_mean: dict[str, float]
    rank: dict[str, int]
    best_levels: dict[str, object]
    grand_sn: float
    grand_mean: float
    _orders: dict[str, list[object]] = field(default_factory=dict, repr=False)

    def predict_sn(self, settings: Mapping[str, object] | None = None) -> float:
        """Additive (main-effects) prediction of the S/N at ``settings``.

        :math:`\\hat\\eta = \\bar\\eta + \\sum_f (\\bar\\eta_{f,\\ell_f} - \\bar\\eta)`.
        Defaults to :attr:`best_levels`. A confirmation run at the predicted
        best setting checks the additivity this assumes.
        """
        return self._predict(self.level_sn, self.grand_sn, settings)

    def predict_mean(self, settings: Mapping[str, object] | None = None) -> float:
        """Additive prediction of the mean response at ``settings``.

        Levels are matched exactly, or by numeric value when given as strings
        (``"150"`` matches ``150``), as happens when they are read back from a
        spreadsheet.
        """
        return self._predict(self.level_mean, self.grand_mean, settings)

    def _predict(
        self,
        table: dict[str, dict[object, float]],
        grand: float,
        settings: Mapping[str, object] | None,
    ) -> float:
        settings = self.best_levels if settings is None else settings
        missing = [f for f in self.factors if f not in settings]
        if missing:
            raise ValueError(f"settings missing factor(s) {missing}")
        unknown = [f for f in settings if f not in self.factors]
        if unknown:
            raise ValueError(
                f"settings name factor(s) {unknown} that are not control factors "
                f"{list(self.factors)}"
            )
        total = grand
        for f in self.factors:
            lvl = _match_level(table[f], settings[f])
            if lvl is _NO_MATCH:
                raise ValueError(
                    f"factor {f!r}: level {settings[f]!r} was not in the design "
                    f"(levels: {list(table[f])})"
                )
            total += table[f][lvl] - grand
        return total

    def summary(self) -> str:
        """The S/N and mean response tables, with deltas, ranks and best levels."""
        out: list[str] = []
        for title, table, delta in (
            (f"Response table for S/N ratio ({self.kind})", self.level_sn, self.delta_sn),
            (f"Response table for mean of {self.response!r}", self.level_mean, self.delta_mean),
        ):
            n_lv = max(len(table[f]) for f in self.factors)
            width = max(10, *(len(f) for f in self.factors)) + 2
            out.append(title)
            out.append("Level".ljust(8) + "".join(f.rjust(width) for f in self.factors))
            for i in range(n_lv):
                cells = []
                for f in self.factors:
                    order = self._orders[f]
                    cells.append(
                        f"{table[f][order[i]]:.4g}".rjust(width) if i < len(order) else " " * width
                    )
                out.append(f"{i + 1}".ljust(8) + "".join(cells))
            out.append(
                "Delta".ljust(8) + "".join(f"{delta[f]:.4g}".rjust(width) for f in self.factors)
            )
            if table is self.level_sn:
                out.append(
                    "Rank".ljust(8) + "".join(str(self.rank[f]).rjust(width) for f in self.factors)
                )
            out.append("")
        out.append("Levels:")
        for f in self.factors:
            legend = ", ".join(
                f"{i + 1}={_format_level(lv)}" for i, lv in enumerate(self._orders[f])
            )
            out.append(f"  {f}: {legend}")
        best = ", ".join(f"{f}={_format_level(self.best_levels[f])}" for f in self.factors)
        out.append(f"Best S/N levels: {best}")
        out.append(
            f"Predicted S/N there: {self.predict_sn():.4g} dB (grand mean {self.grand_sn:.4g})"
        )
        return "\n".join(out)

    def __str__(self) -> str:
        return self.summary()


def taguchi_analysis(
    rows: Sequence[Mapping[str, object]],
    response: str,
    *,
    kind: str,
    factors: Sequence[str] | None = None,
    levels: Mapping[str, Sequence[object]] | None = None,
    design: TaguchiDesign | None = None,
) -> TaguchiAnalysis:
    """Signal-to-noise analysis of a Taguchi (or any replicated) design.

    Rows are grouped by their control-factor setting; each group's responses
    (across the outer array and/or replicates) give one S/N ratio and one
    mean. Averaging those per factor level gives Taguchi's response tables.
    Rows whose response is missing or ``None`` are skipped.

    Parameters
    ----------
    rows : sequence of dict-like
        Completed runs, e.g. ``TaguchiDesign.rows`` with the response filled in.
    response : str
        Response column.
    kind : {"larger", "smaller", "nominal", "nominal_variance"}
        S/N type; see :func:`signal_to_noise`.
    factors : sequence of str, optional
        Control factors to report (``TaguchiDesign.control_factors``).
        Noise factors must *not* be included: they are what the S/N averages
        over. Defaults to ``design.control_factors``; required without
        ``design``. With ``design``, the S/N is always computed per inner-array
        run (all of the design's control factors fixed) and ``factors`` only
        selects which factors' response tables are shown, so a subset such as
        ``factors=["B"]`` does not pool the other control factors' variation
        into the "noise". Without ``design`` the rows are grouped by
        ``factors`` alone, so list every control factor.
    levels : mapping name -> sequence of levels, optional
        The order in which to list each factor's levels in the response
        tables. Defaults to the design's level order when ``design`` is
        given; otherwise numeric levels are sorted and other levels keep the
        order they first appear in ``rows``.
    design : TaguchiDesign, optional
        The design the rows came from. Recommended: it supplies ``factors``
        and ``levels``, rejects noise factors passed as control factors, and
        names exactly which control settings have no responses.

    Raises
    ------
    ValueError
        If every control setting has a single response (usually a sign that
        noise factors were included in ``factors``), or ``factors`` includes a
        noise factor of ``design``.

    Warns
    -----
    UserWarning
        If control settings are missing (a failed run), which makes the level
        averages unbalanced and partly confounded with other factors, or if
        settings have different numbers of responses, so their S/N ratios
        differ in precision.

    Returns
    -------
    TaguchiAnalysis
    """
    if kind not in _SN_KINDS:
        raise ValueError(f"kind must be one of {_SN_KINDS}, got {kind!r}")
    if factors is None:
        if design is None:
            raise ValueError("pass factors= (the control factors) or design=")
        factors = design.control_factors
    factors = tuple(factors)
    if not factors:
        raise ValueError("at least one control factor required")
    # The S/N is always computed per inner-array run (every control factor
    # fixed); ``factors`` only selects which response tables are reported.
    group_by = factors
    if design is not None:
        noisy = [f for f in factors if f in design.noise_factors]
        if noisy:
            raise ValueError(
                f"{noisy} are noise factors of the design; the S/N averages over them. "
                f"Use factors={list(design.control_factors)}"
            )
        unknown = [f for f in factors if f not in design.control_factors]
        if unknown:
            raise ValueError(
                f"{unknown} are not control factors of the design "
                f"(control factors: {list(design.control_factors)})"
            )
        group_by = tuple(design.control_factors)
        if levels is None:
            levels = dict(zip(design.factors, design.levels))
    pos = [group_by.index(f) for f in factors]
    groups: dict[tuple[object, ...], list[float]] = {}
    for r in rows:
        missing = [f for f in group_by if f not in r]
        if missing:
            raise ValueError(f"row is missing factor column(s) {missing}")
        val = r.get(response)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        try:
            y = float(cast(float, val))
        except (TypeError, ValueError) as e:
            raise ValueError(f"response value {val!r} is not numeric") from e
        groups.setdefault(tuple(r[f] for f in group_by), []).append(y)
    if len(groups) < 2:
        raise ValueError("need responses for at least 2 control settings")
    if all(len(ys) == 1 for ys in groups.values()):
        raise ValueError(
            "every control setting has a single response, so no S/N ratio measures any "
            "spread. Check that factors= lists only the control factors (noise factors "
            "are what the S/N averages over), or add replicates."
        )
    _warn_unbalanced(groups, group_by, design)

    runs: list[dict[str, object]] = []
    for key, ys in groups.items():
        arr = np.asarray(ys)
        run: dict[str, object] = dict(zip(group_by, key))
        run.update(
            n=len(ys),
            mean=float(arr.mean()),
            std=float(arr.std(ddof=1)) if len(ys) > 1 else math.nan,
            sn=signal_to_noise(arr, kind),
        )
        runs.append(run)
    sn = np.array([cast(float, r["sn"]) for r in runs])
    if not np.all(np.isfinite(sn)):
        raise ValueError(
            "a control setting has an infinite S/N (zero spread or all-zero responses); "
            "the response tables would be meaningless"
        )
    means = np.array([cast(float, r["mean"]) for r in runs])

    orders: dict[str, list[object]] = {}
    level_sn: dict[str, dict[object, float]] = {}
    level_mean: dict[str, dict[object, float]] = {}
    for i, f in zip(pos, factors):
        seen: list[object] = []
        for key in groups:
            if key[i] not in seen:
                seen.append(key[i])
        if levels is not None and f in levels:
            given = list(levels[f])
            extra = [v for v in seen if v not in given]
            if extra:
                raise ValueError(f"factor {f!r}: levels {extra} are not in levels[{f!r}]")
            order = [v for v in given if v in seen]
        elif all(_is_number(v) for v in seen):
            order = sorted(seen, key=lambda v: float(cast(float, v)))
        else:
            order = seen
        orders[f] = order
        col = [key[i] for key in groups]
        level_sn[f] = {lv: float(sn[[c == lv for c in col]].mean()) for lv in order}
        level_mean[f] = {lv: float(means[[c == lv for c in col]].mean()) for lv in order}
    delta_sn = {f: max(level_sn[f].values()) - min(level_sn[f].values()) for f in factors}
    delta_mean = {f: max(level_mean[f].values()) - min(level_mean[f].values()) for f in factors}
    by_delta = sorted(factors, key=lambda f: (-delta_sn[f], factors.index(f)))
    rank = {f: i + 1 for i, f in enumerate(by_delta)}
    best = {f: max(orders[f], key=lambda lv: level_sn[f][lv]) for f in factors}
    return TaguchiAnalysis(
        response=response,
        kind=kind,
        factors=factors,
        runs=runs,
        level_sn=level_sn,
        level_mean=level_mean,
        delta_sn=delta_sn,
        delta_mean=delta_mean,
        rank=rank,
        best_levels=best,
        grand_sn=float(sn.mean()),
        grand_mean=float(means.mean()),
        _orders=orders,
    )


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


_NO_MATCH = object()


def _match_level(table: Mapping[object, float], lvl: object) -> object:
    """``lvl`` itself if a level of ``table``, else a numeric match of a string."""
    try:
        if lvl in table:
            return lvl
    except TypeError:  # unhashable
        return _NO_MATCH
    if isinstance(lvl, str):
        try:
            x = float(lvl)
        except ValueError:
            return _NO_MATCH
        hits = [k for k in table if _is_number(k) and float(cast(float, k)) == x]
        if len(hits) == 1:
            return hits[0]
    return _NO_MATCH


def _warn_unbalanced(
    groups: Mapping[tuple[object, ...], list[float]],
    factors: tuple[str, ...],
    design: TaguchiDesign | None,
) -> None:
    keys = list(groups)
    missing: list[dict[str, object]] = []
    unbalanced = False
    if design is not None:
        expected = {tuple(r[f] for f in factors) for r in design.inner.rows}
        missing = [dict(zip(factors, k)) for k in sorted(expected - set(keys), key=repr)]
    else:
        # A complete orthogonal array (dummy levels included) has proportional
        # frequencies for every pair of factors: n_ij * N == n_i * n_j.
        N = len(keys)
        for a, b in itertools.combinations(range(len(factors)), 2):
            na: dict[object, int] = {}
            nb: dict[object, int] = {}
            nab: dict[tuple[object, object], int] = {}
            for k in keys:
                na[k[a]] = na.get(k[a], 0) + 1
                nb[k[b]] = nb.get(k[b], 0) + 1
                nab[(k[a], k[b])] = nab.get((k[a], k[b]), 0) + 1
            if any(nab.get((u, v), 0) * N != na[u] * nb[v] for u in na for v in nb):
                unbalanced = True
                break
    if missing or unbalanced:
        warnings.warn(
            "control settings are missing (failed or unrecorded runs), so the level "
            "averages are unbalanced and partly confounded with other factors"
            + (f": {missing}" if design is not None else "; pass design= to name them"),
            UserWarning,
            stacklevel=3,
        )
    counts = {k: len(v) for k, v in groups.items()}
    if len(set(counts.values())) > 1:
        full = max(counts.values())
        short = [{**dict(zip(factors, k)), "n": n} for k, n in counts.items() if n < full]
        warnings.warn(
            f"control settings have unequal numbers of responses (most have {full}); "
            f"their S/N ratios differ in precision. Short settings: {short}",
            UserWarning,
            stacklevel=3,
        )


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _canonical_name(name: str) -> str:
    known = {k.lower(): k for k in [*_RAO_HAMMING, "L12", "L18"]}
    key = str(name).strip().lower()
    if key not in known:
        raise ValueError(f"unknown orthogonal array {name!r}; known: {sorted(known.values())}")
    return known[key]


def _info(name: str) -> OrthogonalArrayInfo:
    key = _canonical_name(name)
    if key in _RAO_HAMMING:
        s, n = _RAO_HAMMING[key]
        A, gens = _rao_hamming(s, n)
        return OrthogonalArrayInfo(key, A.shape[0], (s,) * A.shape[1], 2, gens)
    if key == "L12":
        return OrthogonalArrayInfo(key, 12, (2,) * 11)
    return OrthogonalArrayInfo(key, 18, (2,) + (3,) * 7)


@functools.lru_cache(maxsize=None)
def _gf(q: int) -> tuple[np.ndarray, np.ndarray]:
    """Addition and multiplication tables of GF(q), elements coded 0..q-1."""
    pp = _prime_power(q)
    if pp is None or pp[1] > 3:
        raise ValueError(f"GF({q}) is not supported")
    p, m = pp
    if m == 1:
        e = np.arange(q)
        return (e[:, None] + e[None, :]) % q, (e[:, None] * e[None, :]) % q
    irr = _find_irreducible(p, m)
    digits = [[(x // p**i) % p for i in range(m)] for x in range(q)]

    def to_int(c: list[int]) -> int:
        return sum((c[i] % p) * p**i for i in range(m))

    add = np.array([[to_int([a + b for a, b in zip(da, db)]) for db in digits] for da in digits])
    mul = np.zeros((q, q), dtype=int)
    for x, dx in enumerate(digits):
        for y, dy in enumerate(digits):
            prod = [0] * (2 * m)
            for i in range(m):
                for j in range(m):
                    prod[i + j] = (prod[i + j] + dx[i] * dy[j]) % p
            for d in range(2 * m - 1, m - 1, -1):  # reduce mod the irreducible
                c = prod[d]
                if c:
                    prod[d] = 0
                    for i in range(m):
                        prod[d - m + i] = (prod[d - m + i] - c * irr[i]) % p
            mul[x, y] = to_int(prod[:m])
    return add, mul


@functools.lru_cache(maxsize=None)
def _rao_hamming(s: int, n: int) -> tuple[np.ndarray, tuple[str, ...]]:
    """Rao-Hamming OA(s^n, (s^n-1)/(s-1), s, 2) in Taguchi column order.

    Rows: every u in GF(s)^n, lexicographic with the first basic factor most
    significant. Columns: v with its last non-zero coordinate equal to 1,
    grouped by that coordinate (the basic factor introduced) and, within a
    group, the lower coordinates counted with the first factor fastest --
    Yates order for s = 2, and Taguchi's L9/L27 order for s = 3.
    """
    add, mul = _gf(s)
    vs: list[tuple[int, ...]] = []
    for h in range(n):
        for t in range(s**h):
            v = [(t // s**i) % s for i in range(h)] + [1] + [0] * (n - h - 1)
            vs.append(tuple(v))
    us = list(itertools.product(range(s), repeat=n))
    A = np.zeros((len(us), len(vs)), dtype=int)
    for r, u in enumerate(us):
        for c, v in enumerate(vs):
            acc = 0
            for ui, vi in zip(u, v):
                acc = int(add[acc, mul[ui, vi]])
            A[r, c] = acc
    letters = "ABCDEFGH"
    gens = tuple(
        "".join(letters[i] + (f"^{c}" if c > 1 else "") for i, c in enumerate(v) if c) for v in vs
    )
    return A, gens


def _validate_levels(
    levels: Mapping[str, Sequence[object]],
) -> tuple[tuple[str, ...], list[tuple[object, ...]]]:
    if not levels:
        raise ValueError("at least one factor required")
    names = tuple(levels.keys())
    bad = sorted(_RESERVED & set(names))
    if bad:
        raise ValueError(f"factor names {bad} are reserved for design bookkeeping columns")
    lv: list[tuple[object, ...]] = []
    for n in names:
        vals = tuple(levels[n])
        if len(vals) < 2:
            raise ValueError(f"factor {n!r}: need at least 2 levels, got {len(vals)}")
        if len(set(vals)) != len(vals):
            raise ValueError(f"factor {n!r}: levels must be distinct")
        lv.append(vals)
    return names, lv


_Slot = tuple[int, ...]  # 0-based columns: one column, or (a, b, a x b) merged


def _is_two_level_rh(info: OrthogonalArrayInfo) -> bool:
    return info.generators is not None and set(info.levels) == {2}


def _interaction_col(i: int, j: int) -> int:
    """0-based column of the a x b interaction in a two-level Rao-Hamming array.

    Two-level columns are in Yates order: column ``c`` (0-based) is the
    contrast whose bit pattern is ``c + 1``, so the product of two columns is
    the XOR of their patterns.
    """
    return ((i + 1) ^ (j + 1)) - 1


def _slot_levels(A: np.ndarray, slot: _Slot, s: int) -> np.ndarray:
    """Factor level index (0..s-1) of every run for one assignment slot."""
    if len(slot) == 3:
        return 2 * A[:, slot[0]] + A[:, slot[1]]
    return A[:, slot[0]] % s


def _plan(
    sizes: Sequence[int], info: OrthogonalArrayInfo, *, exact_only: bool
) -> list[_Slot] | None:
    """Automatic column assignment, or ``None`` if the factors do not fit.

    Exact-level columns are used first (merges first, which need the basic
    columns of a two-level array); then dummy-level columns, the fewest
    surplus levels first.
    """
    order = _default_order(info, sizes)
    free = list(order)
    slots: list[_Slot | None] = [None] * len(sizes)
    k = len(sizes)
    # Merged four-level factors (two-level arrays only).
    if not exact_only and _is_two_level_rh(info):
        basics = [j for j in order if info.generators is not None and len(info.generators[j]) == 1]
        for f in range(k):
            if sizes[f] != 4:
                continue
            pair = next(
                (
                    (a, b)
                    for a, b in itertools.combinations(basics, 2)
                    if a in free and b in free and _interaction_col(a, b) in free
                ),
                None,
            )
            if pair is None:
                return None
            a, b = pair
            for j in (a, b, _interaction_col(a, b)):
                free.remove(j)
            slots[f] = (a, b, _interaction_col(a, b))
    # Exact columns.
    for f in range(k):
        if slots[f] is not None:
            continue
        j = next((j for j in free if info.levels[j] == sizes[f]), None)
        if j is not None:
            free.remove(j)
            slots[f] = (j,)
    if exact_only:
        return None if any(sl is None for sl in slots) else cast(list[_Slot], slots)
    # Dummy-level columns, largest factors first so they get the scarce columns.
    for f in sorted((f for f in range(k) if slots[f] is None), key=lambda f: -sizes[f]):
        cands = [j for j in free if info.levels[j] > sizes[f]]
        if not cands:
            return None
        j = min(cands, key=lambda j: (info.levels[j], free.index(j)))
        free.remove(j)
        slots[f] = (j,)
    return cast(list[_Slot], slots)


def _smallest_array(sizes: Sequence[int]) -> tuple[OrthogonalArrayInfo, list[_Slot]]:
    catalog = orthogonal_array_catalog()
    for info in catalog:  # smallest exact fit
        plan = _plan(sizes, info, exact_only=True)
        if plan is not None:
            return info, plan
    # Otherwise: fewest dummy-level factors (each is unequally replicated),
    # then fewest runs. Merged columns cost nothing.
    best: tuple[tuple[int, int], OrthogonalArrayInfo, list[_Slot]] | None = None
    for info in catalog:
        plan = _plan(sizes, info, exact_only=False)
        if plan is None:
            continue
        n_dummy = sum(len(sl) == 1 and info.levels[sl[0]] != s for sl, s in zip(plan, sizes))
        key = (n_dummy, info.runs)
        if best is None or key < best[0]:
            best = (key, info, plan)
    if best is not None:
        return best[1], best[2]
    counts = ", ".join(f"{sizes.count(s)} factor(s) at {s} levels" for s in sorted(set(sizes)))
    raise ValueError(
        f"no catalogued orthogonal array holds {counts}, even with dummy levels or merged "
        "columns. Use generalized_subset_design for an arbitrary mixed-level fraction. "
        "Catalogued: " + ", ".join(str(i) for i in catalog)
    )


def _default_order(info: OrthogonalArrayInfo, sizes: Sequence[int] = ()) -> list[int]:
    """Column preference for the automatic assignment.

    For ``k`` two-level factors in a two-level Rao-Hamming array (L4 ... L64),
    the first ``k`` columns are the maximum-resolution regular fraction
    (minimum aberration where tabulated; see
    :func:`~discopt.doe.screening_designs._regular_two_level_columns`).
    Otherwise: basic columns, then highest-order interactions first.
    """
    if info.generators is None:
        return list(range(len(info.levels)))
    if _is_two_level_rh(info) and sizes and all(s == 2 for s in sizes):
        k = len(sizes)
        if k < len(info.levels):
            m = info.runs.bit_length() - 1
            first = [c - 1 for c in _regular_two_level_columns(m, k)]
            return first + [j for j in range(len(info.levels)) if j not in first]

    def weight(g: str) -> int:
        return sum(ch.isalpha() for ch in g)

    idx = list(range(len(info.levels)))
    basic = [j for j in idx if weight(info.generators[j]) == 1]
    rest = sorted(
        (j for j in idx if j not in basic), key=lambda j: (-weight(info.generators[j]), j)
    )
    return basic + rest


def _assign_columns(
    names: tuple[str, ...],
    sizes: Sequence[int],
    info: OrthogonalArrayInfo,
    columns: Mapping[str, object] | Sequence[object] | None,
) -> list[_Slot]:
    k = len(info.levels)
    if columns is None:
        plan = _plan(sizes, info, exact_only=True) or _plan(sizes, info, exact_only=False)
        if plan is None:
            raise ValueError(
                f"{info} cannot hold factors with levels {list(sizes)}, even with dummy levels "
                "or merged columns"
            )
        return plan
    if isinstance(columns, Mapping):
        unknown = set(columns) - set(names)
        if unknown:
            raise ValueError(f"columns names unknown factor(s) {sorted(unknown)}")
        missing = [n for n in names if n not in columns]
        if missing:
            raise ValueError(f"columns is missing factor(s) {missing}")
        given = [columns[n] for n in names]
    else:
        given = list(columns)
        if len(given) != len(names):
            raise ValueError(f"need {len(names)} columns, got {len(given)}")

    def col(n: str, c: object) -> int:
        if isinstance(c, bool) or not isinstance(c, (int, np.integer)) or not 1 <= c <= k:
            raise ValueError(f"factor {n!r}: column must be in 1..{k} (1-based), got {c!r}")
        return int(c) - 1

    out: list[_Slot] = []
    for n, s, c in zip(names, sizes, given):
        if isinstance(c, (tuple, list)):
            if len(c) != 3 or not _is_two_level_rh(info):
                raise ValueError(
                    f"factor {n!r}: a merged column is three columns (a, b, a x b) of a "
                    f"two-level array, got {c!r} for {info.name}"
                )
            a, b, ab = (col(n, x) for x in c)
            if len({a, b, ab}) != 3 or _interaction_col(a, b) != ab:
                raise ValueError(
                    f"factor {n!r}: columns {tuple(c)} are not (a, b, a x b) in {info.name}"
                )
            if s != 4:
                raise ValueError(f"factor {n!r}: merged columns hold 4 levels, factor has {s}")
            out.append((a, b, ab))
            continue
        j = col(n, c)
        if info.levels[j] < s:
            raise ValueError(
                f"factor {n!r} has {s} levels but column {c} of {info.name} has "
                f"only {info.levels[j]}"
            )
        out.append((j,))
    used = [j for slot in out for j in slot]
    if len(set(used)) != len(used):
        raise ValueError(f"each factor needs its own column(s), got {given}")
    return out


def _interaction_aliases(
    names: Sequence[str], slots: Sequence[_Slot], info: OrthogonalArrayInfo
) -> list[tuple[str, str, str]]:
    """``(h, f, g)`` for every factor ``h`` on an interaction column of ``f`` and ``g``.

    Only for the regular (Rao-Hamming) arrays, whose interactions are
    themselves columns (:attr:`OrthogonalArrayInfo.generators`). Factor ``h``
    sits on part of the ``f x g`` interaction exactly when its column is a
    function of the columns of ``f`` and ``g``: each ``(f, g)`` level pair
    then fixes ``h``'s level, so ``h``'s main effect is aliased with (part
    of) that interaction. A merged four-level factor is taken as its
    ``2 a + b`` code.
    """
    if info.generators is None or len(slots) < 3:
        return []
    A = orthogonal_array(info.name)
    codes = [2 * A[:, sl[0]] + A[:, sl[1]] if len(sl) == 3 else A[:, sl[0]] for sl in slots]
    out: list[tuple[str, str, str]] = []
    seen: set[frozenset[int]] = set()
    for fi, gi in itertools.combinations(range(len(slots)), 2):
        pairs = codes[fi] * (int(codes[gi].max()) + 1) + codes[gi]
        for hi in range(len(slots)):
            # A x B on C's column usually means A x C on B's too: report it once.
            if hi in (fi, gi) or frozenset((fi, gi, hi)) in seen:
                continue
            determined = all(len(np.unique(codes[hi][pairs == p])) == 1 for p in np.unique(pairs))
            if determined:
                seen.add(frozenset((fi, gi, hi)))
                out.append((names[hi], names[fi], names[gi]))
    return out


def _warn_interaction_columns(
    names: Sequence[str], slots: Sequence[_Slot], info: OrthogonalArrayInfo, *, stacklevel: int
) -> None:
    aliases = _interaction_aliases(names, slots, info)
    if not aliases:
        return

    def where(n: str) -> str:
        sl = slots[list(names).index(n)]
        return f"column {sl[0] + 1}" if len(sl) == 1 else f"columns {tuple(j + 1 for j in sl)}"

    parts = "; ".join(f"{h} ({where(h)}) is on the {f} x {g} interaction" for h, f, g in aliases)
    warnings.warn(
        f"in {info.name}, {parts}: each such main effect is aliased with that interaction, "
        "so it is estimated cleanly only if the interaction is negligible. That is standard "
        "Taguchi practice, but if the interaction may matter, put the factor on a column "
        "that is not the interaction of two assigned columns (see "
        "orthogonal_array_catalog() generators), or let columns= default.",
        UserWarning,
        stacklevel=stacklevel,
    )


def _check_replicates(replicates: object) -> int:
    if (
        isinstance(replicates, bool)
        or not isinstance(replicates, (int, np.integer))
        or replicates < 1
    ):
        raise ValueError(f"replicates must be an integer >= 1, got {replicates!r}")
    return int(replicates)


def _randomize(rows: list[dict[str, object]], seed: int | None) -> None:
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    for new_idx, original_idx in enumerate(order):
        rows[original_idx]["run_order"] = new_idx
    rows.sort(key=lambda d: cast(int, d["run_order"]))


__all__ = [
    "OrthogonalArrayDesign",
    "OrthogonalArrayInfo",
    "TaguchiAnalysis",
    "TaguchiDesign",
    "is_orthogonal_array",
    "orthogonal_array",
    "orthogonal_array_catalog",
    "orthogonal_array_design",
    "signal_to_noise",
    "taguchi_analysis",
    "taguchi_design",
]
