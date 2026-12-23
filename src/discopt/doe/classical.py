"""Classical space-filling and response-surface designs.

These are the *closed-form* designs: the run list follows from the factor
count and a handful of options, with no model, no Fisher information, and no
optimizer in the loop. That makes them the counterpart to the FIM-optimal
designs in :mod:`discopt.doe.design` — you reach for these when you want a
standard, defensible design without committing to a parametric model first,
and for those you reach for :func:`~discopt.doe.design.optimal_experiment`.

Four families live here:

Latin hypercube
    :func:`latin_hypercube_design` — stratified random sampling that puts
    exactly one point in each of ``n`` equal-probability strata per factor.
    The general-purpose space-filling design for computer experiments,
    surrogate fitting, and any situation where you want good coverage of a
    continuous box without assuming a model form. It can be improved for
    low centred discrepancy, for maximin distance or for the MaxPro criterion;
    quasi-random (Sobol, Halton), MaxPro and uniform designs and the metrics
    that compare them all live in :mod:`discopt.doe.spacefilling`.

Central composite
    :func:`central_composite_design` — the workhorse for fitting a full
    quadratic response surface: a 2-level factorial core (estimates main
    effects and two-factor interactions), axial points (estimate pure
    quadratic curvature), and replicated centre points (estimate pure error
    and check lack of fit).

Box-Behnken
    :func:`box_behnken_design` — a quadratic design that never visits a corner
    of the design box. Every point sits at the midpoint of an edge, so no run
    combines the extreme level of *every* factor at once, which matters when
    corners are expensive, unsafe, or physically unreachable. All points lie
    on a common sphere, and the designs are rotatable or near-rotatable
    depending on the factor count.

Doehlert
    :func:`doehlert_design` — a uniform shell design: ``k**2 + k`` points
    spread evenly over a sphere, every point equidistant from its nearest
    neighbours, plus the centre. It fits a quadratic surface in close to the
    minimum number of runs, gives the factors different numbers of levels
    (so the hard-to-vary factor can get only three), and its regular lattice
    lets a later design reuse runs when the region moves or a factor is added.

Dependency note
---------------
This module is deliberately numpy-and-scipy only: no jax, no base ``discopt``.
It is one of the modules that must keep working in a WebAssembly build where
neither can be installed (see ``tests/test_import_hygiene.py``). The one scipy
call — ``scipy.stats.qmc`` for the Latin hypercube — degrades to a pure-numpy
implementation when unavailable, matching the fallback the ``optimize``
template already uses.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from discopt.doe._seed import SeedLike, normalize_seed

# Latin hypercube stratification and the CCD/Box-Behnken coded levels are all
# exact in floating point except for the scaling multiply; points that should
# land exactly on a bound are snapped within this tolerance so a design never
# trips a downstream `lb <= x <= ub` check by one ulp.
_BOUND_TOL = 1e-12


@dataclass(frozen=True)
class ClassicalDesign:
    """A closed-form design over a continuous factor box.

    Attributes
    ----------
    kind : str
        Which generator produced this design: ``"latin-hypercube"``,
        ``"central-composite"``, ``"box-behnken"``, ``"doehlert"``, ``"sobol"``,
        ``"halton"``, ``"maxpro"`` or ``"uniform"``.
    factors : tuple of str
        Factor names, in input order.
    bounds : tuple of (float, float)
        ``(lb, ub)`` per factor, matching ``factors``.
    rows : list of dict
        One dict per run: every factor name mapped to its natural-unit
        value, plus ``run_order`` (0-based, randomized) and ``is_center``
        (True for centre-point runs). Central-composite rows additionally
        carry ``block``, one of ``"factorial"``, ``"axial"``, or
        ``"center"``.
    """

    kind: str
    factors: tuple[str, ...]
    bounds: tuple[tuple[float, float], ...]
    rows: list[dict[str, object]]

    def __len__(self) -> int:
        return len(self.rows)

    def to_matrix(self) -> np.ndarray:
        """Return the runs as an ``(n_runs, n_factors)`` float array."""
        return np.array(
            [[float(r[name]) for name in self.factors] for r in self.rows],
            dtype=np.float64,
        )

    def to_unit_matrix(self) -> np.ndarray:
        """Return the runs scaled to the unit cube, ``(x - lb) / (ub - lb)``.

        Space-filling metrics are defined on ``[0, 1]^k``, so this is the
        matrix to compare designs on. Runs a textbook-scaled central composite
        design places outside the bounds map outside ``[0, 1]``.
        """
        lbs = np.array([lo for lo, _ in self.bounds], dtype=np.float64)
        ubs = np.array([hi for _, hi in self.bounds], dtype=np.float64)
        return (self.to_matrix() - lbs) / (ubs - lbs)

    def metrics(self, p: float = 15.0) -> dict[str, object]:
        """Space-filling metrics of this design on the unit cube.

        See :func:`discopt.doe.spacefilling.space_filling_metrics`.
        """
        from discopt.doe.spacefilling import space_filling_metrics

        return space_filling_metrics(self, p=p)

    def design_rows(self) -> list[dict[str, float]]:
        """Return factor-only dicts, ready for ``Workbook.append_runs``.

        Drops the bookkeeping keys (``run_order``, ``is_center``, ``block``)
        that describe the design rather than the operating conditions.
        """
        return [{name: float(r[name]) for name in self.factors} for r in self.rows]


def _validate_factors(
    factors: Mapping[str, tuple[float, float]],
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """Split a factor mapping into names, lower bounds, and upper bounds."""
    if not factors:
        raise ValueError("at least one factor required")
    names = tuple(factors.keys())
    lbs: list[float] = []
    ubs: list[float] = []
    for name in names:
        pair = factors[name]
        if len(pair) != 2:
            raise ValueError(f"factor {name!r}: expected (lb, ub), got {pair!r}")
        lb, ub = (float(pair[0]), float(pair[1]))
        if not math.isfinite(lb) or not math.isfinite(ub):
            raise ValueError(f"factor {name!r}: bounds must be finite, got ({lb}, {ub})")
        if not ub > lb:
            raise ValueError(f"factor {name!r}: upper bound must exceed lower bound ({lb}, {ub})")
        lbs.append(lb)
        ubs.append(ub)
    return names, np.array(lbs, dtype=np.float64), np.array(ubs, dtype=np.float64)


def _finalize(
    kind: str,
    names: tuple[str, ...],
    lbs: np.ndarray,
    ubs: np.ndarray,
    values: np.ndarray,
    *,
    is_center: Sequence[bool],
    blocks: Sequence[str] | None = None,
    seed: int | None,
) -> ClassicalDesign:
    """Snap to bounds, randomize run order, and assemble the design."""
    # Snap only what round-off pushed a hair past a bound. A hard clip here
    # would silently fold the deliberate excursions of a textbook-scaled CCD
    # (within_bounds=False) back onto the bounds, turning a rotatable design
    # into a face-centred one without saying so.
    values = np.where(np.abs(values - lbs) <= _BOUND_TOL, lbs, values)
    values = np.where(np.abs(values - ubs) <= _BOUND_TOL, ubs, values)

    rows: list[dict[str, object]] = []
    for i, point in enumerate(values):
        row: dict[str, object] = {names[j]: float(point[j]) for j in range(len(names))}
        row["is_center"] = bool(is_center[i])
        if blocks is not None:
            row["block"] = blocks[i]
        rows.append(row)

    # Randomize execution order so uncontrolled drift (ambient temperature,
    # catalyst ageing, operator fatigue) cannot alias onto a factor.
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    for new_idx, original_idx in enumerate(order):
        rows[original_idx]["run_order"] = new_idx
    rows.sort(key=lambda d: d["run_order"])  # type: ignore[arg-type,return-value]

    return ClassicalDesign(
        kind=kind,
        factors=names,
        bounds=tuple((float(lo), float(hi)) for lo, hi in zip(lbs, ubs)),
        rows=rows,
    )


def _resolve_lhs_optimize(optimize: bool | str | None) -> str:
    """Map ``optimize`` onto ``"plain"``, ``"cd"``, ``"maximin"`` or ``"maxpro"``."""
    if optimize is True:
        return "cd"
    if optimize is False or optimize is None:
        return "plain"
    if isinstance(optimize, str):
        key = optimize.strip().lower()
        if key in ("discrepancy", "cd", "random-cd"):
            return "cd"
        if key in ("maximin", "maxpro"):
            return key
        if key in ("none", "plain"):
            return "plain"
    raise ValueError(
        f"optimize must be True, False, 'discrepancy', 'maximin' or 'maxpro'; got {optimize!r}"
    )


def _lhs_unit_samples(k: int, n: int, seed: int | None, optimize: bool | str) -> np.ndarray:
    """Return ``(n, k)`` Latin hypercube samples on the unit cube.

    Prefers ``scipy.stats.qmc.LatinHypercube``; falls back to an explicit
    stratified permutation when scipy is built without ``qmc`` — the same
    degradation the ``optimize`` template applies to its Sobol seeding.
    """
    mode = _resolve_lhs_optimize(optimize)
    if mode == "maxpro":
        from discopt.doe.spacefilling import _maxpro_unit

        return _maxpro_unit(k, n, latin=True, seed=seed)
    try:
        from scipy.stats import qmc
    except ImportError:
        rng = np.random.default_rng(seed)
        # One point per stratum per dimension, independently permuted.
        strata = np.tile(np.arange(n, dtype=np.float64), (k, 1))
        for dim in range(k):
            rng.shuffle(strata[dim])
        unit = ((strata + rng.random((k, n))) / n).T
        return _maximin_swaps(unit, seed) if mode == "maximin" else unit

    sampler = qmc.LatinHypercube(
        d=k,
        seed=seed,
        # "random-cd" iteratively lowers centred discrepancy, giving noticeably
        # better coverage than a plain permutation at these sample sizes.
        **({"optimization": "random-cd"} if mode == "cd" else {}),
    )
    unit = sampler.random(n)
    return _maximin_swaps(unit, seed) if mode == "maximin" else unit


# Exponent of the Morris-Mitchell phi_p criterion. Large enough that phi_p is
# driven by the closest pairs (it tends to 1 / min distance as p grows), small
# enough that d ** -p stays far from overflow for any sensible design.
_PHI_P = 15.0


def _maximin_swaps(unit: np.ndarray, seed: int | None) -> np.ndarray:
    """Improve a Latin hypercube for maximin distance by column swaps.

    Morris & Mitchell (1995): exchange two runs' values in one column, which
    keeps every column a permutation of its strata (the design stays Latin),
    and accept by simulated annealing on
    ``phi_p = (sum_{i<j} d_ij^-p)^(1/p)``, a smooth surrogate for the minimum
    pairwise distance. Only the two swapped rows' distances change, so each
    step costs ``O(n k)``. The best design seen is returned.
    """
    x = np.array(unit, dtype=np.float64, copy=True)
    n, k = x.shape
    if n < 3 or k < 1:
        return x
    rng = np.random.default_rng(None if seed is None else seed + 7919)
    p = _PHI_P

    diff = x[:, None, :] - x[None, :, :]
    dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    np.fill_diagonal(dist, np.inf)
    inv = dist**-p  # zeros on the diagonal
    total = float(np.sum(np.triu(inv, 1)))

    best_x, best_total = x.copy(), total
    n_iter = int(min(20000, max(2000, 60 * n)))
    # Start hot enough to accept a typical uphill step about half the time,
    # then cool geometrically to (effectively) greedy by the end.
    temp = 0.05 * total
    cool = (1e-4) ** (1.0 / n_iter)
    others = np.arange(n)
    for _ in range(n_iter):
        a, b = rng.choice(n, 2, replace=False)
        j = int(rng.integers(k))
        xa, xb = x[a].copy(), x[b].copy()
        xa[j], xb[j] = xb[j], xa[j]
        mask = (others != a) & (others != b)
        da = np.sqrt(np.sum((x[mask] - xa) ** 2, axis=1))
        db = np.sqrt(np.sum((x[mask] - xb) ** 2, axis=1))
        new_a, new_b = da**-p, db**-p
        delta = float(np.sum(new_a) + np.sum(new_b) - np.sum(inv[a, mask]) - np.sum(inv[b, mask]))
        if delta <= 0.0 or rng.random() < math.exp(-delta / max(temp, 1e-300)):
            x[a], x[b] = xa, xb
            inv[a, mask] = inv[mask, a] = new_a
            inv[b, mask] = inv[mask, b] = new_b
            total += delta
            if total < best_total:
                best_total, best_x = total, x.copy()
        temp *= cool
    return best_x


def latin_hypercube_design(
    factors: Mapping[str, tuple[float, float]],
    n_samples: int,
    *,
    optimize: bool | str = True,
    seed: SeedLike = None,
) -> ClassicalDesign:
    """Build a Latin hypercube design over a continuous factor box.

    Each factor's range is divided into ``n_samples`` equal-width strata and
    exactly one run is placed in each, so every factor is sampled evenly no
    matter how many factors there are. Unlike a full factorial, the run count
    is chosen by you rather than dictated by the factor count — which is what
    makes it practical past three or four factors.

    Parameters
    ----------
    factors : mapping name -> (lb, ub)
        Continuous range per factor. All factors must be numeric; use
        :func:`~discopt.doe.screening.factorial_2level_design` for
        categorical levels.
    n_samples : int
        Number of runs. Must be at least 2. A common rule of thumb for
        surrogate fitting is ``10 * n_factors``.
    optimize : bool or {"discrepancy", "maximin", "maxpro"}, default True
        How to improve on a plain stratified permutation:

        * ``True`` or ``"discrepancy"`` — minimize centred discrepancy
          (``scipy.stats.qmc`` "random-cd"): even coverage of the box and of
          its low-dimensional projections.
        * ``"maximin"`` — maximize the distance between the closest runs
          (Morris & Mitchell 1995 column-exchange annealing on ``phi_p``):
          no two runs nearly duplicate each other.
        * ``"maxpro"`` — minimize the maximum projection criterion (Joseph,
          Gul & Ba 2015): runs stay apart in every subset of the factors,
          not just the full space. Runs sit at the stratum midpoints. Same as
          :func:`~discopt.doe.spacefilling.maxpro_design` with ``latin=True``.
        * ``False`` — plain stratified permutation.

        Every option keeps the Latin property (one run per stratum per
        factor). Compare the results with :meth:`ClassicalDesign.metrics`.
    seed : int or numpy.random.Generator, optional
        Reproducible sampling and run-order seed.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    ClassicalDesign
        ``kind="latin-hypercube"``. No run is a centre point.

    Examples
    --------
    >>> d = latin_hypercube_design({"T": (300.0, 400.0), "P": (1.0, 5.0)}, 8, seed=0)
    >>> len(d)
    8
    """
    seed = normalize_seed(seed)
    names, lbs, ubs = _validate_factors(factors)
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}")
    _resolve_lhs_optimize(optimize)  # validate before any sampling

    unit = _lhs_unit_samples(len(names), int(n_samples), seed, optimize)
    values = lbs + unit * (ubs - lbs)
    return _finalize(
        "latin-hypercube",
        names,
        lbs,
        ubs,
        values,
        is_center=[False] * len(values),
        seed=seed,
    )


def _resolve_alpha(alpha: float | str, k: int) -> float:
    """Resolve the axial distance in coded units."""
    if isinstance(alpha, str):
        if alpha == "rotatable":
            # Constant prediction variance at equal distance from the centre.
            return float(2 ** (k / 4))
        if alpha == "face":
            return 1.0
        raise ValueError(f"alpha must be a float, 'rotatable', or 'face', got {alpha!r}")
    a = float(alpha)
    if not math.isfinite(a) or a <= 0:
        raise ValueError(f"alpha must be a positive finite number, got {alpha!r}")
    return a


def central_composite_design(
    factors: Mapping[str, tuple[float, float]],
    *,
    alpha: float | str = "rotatable",
    center_points: int = 4,
    within_bounds: bool = True,
    seed: SeedLike = None,
) -> ClassicalDesign:
    """Build a central composite design for a quadratic response surface.

    The design is three blocks: a ``2**k`` factorial core at the coded corners
    ``(±1, ..., ±1)``, ``2k`` axial ("star") points at ``±alpha`` along each
    axis with the others at centre, and ``center_points`` replicates of the
    centre. The factorial core estimates main effects and interactions, the
    axial points make the pure quadratic terms estimable, and the replicated
    centre gives a model-free estimate of pure error.

    Parameters
    ----------
    factors : mapping name -> (lb, ub)
        Continuous range per factor, 2 to 6 factors.
    alpha : float or {"rotatable", "face"}, default "rotatable"
        Axial distance in coded units. ``"rotatable"`` uses ``2**(k/4)``,
        giving constant prediction variance at equal distance from the
        centre. ``"face"`` uses 1.0, placing the axial points on the faces of
        the cube (a face-centred design, or CCF) — the right choice when a
        factor cannot be pushed past its ±1 level at all.
    center_points : int, default 4
        Replicates at the centre. Must be at least 1 for a quadratic model to
        have a pure-error estimate.
    within_bounds : bool, default True
        Keep every run inside ``(lb, ub)``. The coded design is scaled so the
        axial points land exactly on the bounds and the factorial corners sit
        inside them. Set False for the textbook convention, where ``lb``/``ub``
        are the ±1 factorial levels and the axial points fall *outside* the
        stated range — only do this when the factor really can be driven past
        the bounds you gave. Has no effect when ``alpha`` is ``"face"``,
        since the two conventions coincide at ``alpha=1``.
    seed : int or numpy.random.Generator, optional
        Run-order randomization seed.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    ClassicalDesign
        ``kind="central-composite"``. Rows carry ``block`` set to
        ``"factorial"``, ``"axial"``, or ``"center"``.

    Notes
    -----
    Total runs are ``2**k + 2k + center_points``. Beyond six factors the
    factorial core dominates (2**7 = 128 runs); use a fractional core or an
    optimal design instead.
    """
    seed = normalize_seed(seed)
    names, lbs, ubs = _validate_factors(factors)
    k = len(names)
    if not 2 <= k <= 6:
        raise ValueError(f"central composite designs support 2 to 6 factors, got {k}")
    if center_points < 1:
        raise ValueError(f"center_points must be >= 1, got {center_points}")

    a = _resolve_alpha(alpha, k)

    coded: list[list[float]] = []
    blocks: list[str] = []
    is_center: list[bool] = []

    for corner in itertools.product((-1.0, 1.0), repeat=k):
        coded.append(list(corner))
        blocks.append("factorial")
        is_center.append(False)

    for axis in range(k):
        for sign in (-a, a):
            point = [0.0] * k
            point[axis] = sign
            coded.append(point)
            blocks.append("axial")
            is_center.append(False)

    for _ in range(center_points):
        coded.append([0.0] * k)
        blocks.append("center")
        is_center.append(True)

    coded_arr = np.array(coded, dtype=np.float64)

    # Map coded units to natural units. The divisor decides which coded level
    # the user's bounds refer to: the axial extreme (default) or the factorial
    # corner (textbook).
    mid = (lbs + ubs) / 2.0
    half = (ubs - lbs) / 2.0
    values = mid + coded_arr * (half / a if within_bounds else half)

    return _finalize(
        "central-composite",
        names,
        lbs,
        ubs,
        values,
        is_center=is_center,
        blocks=blocks,
        seed=seed,
    )


def box_behnken_design(
    factors: Mapping[str, tuple[float, float]],
    *,
    center_points: int = 3,
    seed: SeedLike = None,
) -> ClassicalDesign:
    """Build a Box-Behnken design for a quadratic response surface.

    For every pair of factors, all four ``(±1, ±1)`` combinations are run with
    the remaining factors held at their centre. Every point therefore lies at
    the midpoint of an edge of the design cube and no run sits at a corner —
    the property that makes this the design of choice when combining the
    extreme level of every factor at once is expensive, unsafe, or impossible.

    Parameters
    ----------
    factors : mapping name -> (lb, ub)
        Continuous range per factor, 3 to 5 factors. A quadratic surface in
        fewer than 3 factors is better served by
        :func:`central_composite_design`.
    center_points : int, default 3
        Replicates at the centre, for the pure-error estimate.
    seed : int or numpy.random.Generator, optional
        Run-order randomization seed.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    ClassicalDesign
        ``kind="box-behnken"``. Every run lies within ``(lb, ub)``.

    Notes
    -----
    Total runs are ``4 * C(k, 2) + center_points``: 12, 24 and 40 edge-midpoint
    runs for k=3, 4 and 5, plus the centre points. With the default
    ``center_points=3`` that is 15, 27 and 43 runs; the published k=5 design
    (46 runs) uses 6 centre points, so pass ``center_points=6`` to match it.
    Six or more factors are rejected: the published designs there are built from a balanced incomplete block design
    rather than all pairs, so the all-pairs construction used here would
    silently produce a larger, non-standard design.
    """
    seed = normalize_seed(seed)
    names, lbs, ubs = _validate_factors(factors)
    k = len(names)
    if not 3 <= k <= 5:
        raise ValueError(
            f"Box-Behnken designs support 3 to 5 factors, got {k}. Use "
            "central_composite_design for 2 factors, or an optimal design "
            "(discopt.doe.design.optimal_experiment) beyond 5."
        )
    if center_points < 1:
        raise ValueError(f"center_points must be >= 1, got {center_points}")

    coded: list[list[float]] = []
    is_center: list[bool] = []

    for i, j in itertools.combinations(range(k), 2):
        for si, sj in itertools.product((-1.0, 1.0), repeat=2):
            point = [0.0] * k
            point[i] = si
            point[j] = sj
            coded.append(point)
            is_center.append(False)

    for _ in range(center_points):
        coded.append([0.0] * k)
        is_center.append(True)

    coded_arr = np.array(coded, dtype=np.float64)
    mid = (lbs + ubs) / 2.0
    half = (ubs - lbs) / 2.0
    values = mid + coded_arr * half

    return _finalize(
        "box-behnken",
        names,
        lbs,
        ubs,
        values,
        is_center=is_center,
        seed=seed,
    )


def _doehlert_simplex(k: int) -> np.ndarray:
    """Vertices of a regular unit-edge simplex in ``k`` dimensions, one at the origin.

    Built one vertex at a time: vertex ``i`` sits above the centroid of the
    ``i`` vertices before it, at height ``sqrt((i + 1) / (2 i))`` along the new
    axis, which keeps every edge at length 1. This is Doehlert's orientation,
    and it is what gives the published level counts (5, 7, ..., 7, 3).
    """
    verts = np.zeros((k + 1, k), dtype=np.float64)
    for i in range(1, k + 1):
        verts[i, : i - 1] = verts[:i, : i - 1].mean(axis=0)
        verts[i, i - 1] = math.sqrt((i + 1) / (2.0 * i))
    return verts


def doehlert_coded(k: int) -> np.ndarray:
    """Return the ``k**2 + k`` non-centre points of a Doehlert design, coded.

    The points are every pairwise difference ``v_i - v_j`` (``i != j``) of a
    regular unit-edge simplex (Doehlert 1970), so they lie on the unit sphere
    and each is at distance 1 from its nearest neighbours. Rows are sorted
    lexicographically, which reproduces the order-independent content of the
    published tables: for ``k = 2`` the hexagon ``(±1, 0)``, ``(±0.5, ±0.866)``.

    Counting the centre, factor ``0`` takes 5 levels, the last factor 3, and
    every factor between them 7.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    verts = _doehlert_simplex(k)
    pts = [verts[i] - verts[j] for i in range(k + 1) for j in range(k + 1) if i != j]
    arr = np.array(pts, dtype=np.float64)
    # Exact zeros, so a level count does not depend on round-off.
    arr[np.abs(arr) < 1e-14] = 0.0
    order = np.lexsort(arr.T[::-1])
    return arr[order]


def doehlert_design(
    factors: Mapping[str, tuple[float, float]],
    *,
    center_points: int = 3,
    seed: SeedLike = None,
) -> ClassicalDesign:
    """Build a Doehlert (uniform shell) design for a quadratic response surface.

    The ``k**2 + k`` non-centre runs are spread evenly over a sphere: every
    run is the same distance from its nearest neighbours, so the region is
    covered uniformly. With two factors this is a regular hexagon around the
    centre; with three, a cuboctahedron.

    Parameters
    ----------
    factors : mapping name -> (lb, ub)
        Continuous range per factor, 2 to 10 factors. **Order matters**: the
        first factor gets 5 levels, the last gets 3, and every factor between
        them gets 7. Put the factor you most want resolved in the middle and
        the one that is hardest or costliest to change last.
    center_points : int, default 3
        Replicates at the centre. One is part of the design itself; more give
        a pure-error estimate.
    seed : int or numpy.random.Generator, optional
        Run-order randomization seed.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    ClassicalDesign
        ``kind="doehlert"``. Every run lies within ``(lb, ub)``, and each
        factor's extreme coded levels land exactly on its bounds.

    Notes
    -----
    Total runs are ``k**2 + k + center_points``: 9 for k=2, 15 for k=3 and 23
    for k=4 at the default 3 centre points. A full quadratic has
    ``(k + 1)(k + 2) / 2`` coefficients, so for 2 to 4 factors this needs as
    few runs as a central composite or Box-Behnken design, or fewer.

    Each factor is scaled to its bounds separately (the usual convention:
    factor ``j``'s largest coded level ``c_j`` maps to ``ub``), so the sphere
    becomes an ellipsoid in natural units. The design is not orthogonal, and
    beyond two factors it is not rotatable; what it offers instead is uniform
    coverage and a lattice that can be shifted or extended reusing old runs.

    References
    ----------
    Doehlert, D. H. (1970). Uniform shell designs. *Journal of the Royal
    Statistical Society, Series C*, 19(3), 231–239.

    Doehlert, D. H., & Klee, V. L. (1972). Experimental designs through level
    reduction of the d-dimensional cuboctahedron. *Discrete Mathematics*, 2(4),
    309–334. doi:10.1016/0012-365X(72)90011-8 (the 5/7/3 level structure).

    Examples
    --------
    >>> d = doehlert_design({"T": (300.0, 400.0), "P": (1.0, 5.0)}, center_points=1)
    >>> len(d)
    7
    """
    seed = normalize_seed(seed)
    names, lbs, ubs = _validate_factors(factors)
    k = len(names)
    if k < 2:
        raise ValueError(
            f"Doehlert designs support 2 to 10 factors, got {k}. One factor needs no "
            "special design: three or more levels along its range fit a quadratic."
        )
    if k > 10:
        raise ValueError(
            f"Doehlert designs support 2 to 10 factors, got {k}. Beyond 10 the "
            "k**2 + k runs grow faster than the quadratic needs; use an optimal "
            "design (discopt.doe.design.optimal_experiment)."
        )
    if center_points < 1:
        raise ValueError(f"center_points must be >= 1, got {center_points}")

    shell = doehlert_coded(k)
    coded = np.vstack([shell, np.zeros((center_points, k), dtype=np.float64)])
    is_center = [False] * len(shell) + [True] * center_points

    # Scale each factor by its own largest coded level so both extremes hit
    # the bounds (the shell is symmetric, so max == -min).
    extent = np.max(np.abs(shell), axis=0)
    mid = (lbs + ubs) / 2.0
    half = (ubs - lbs) / 2.0
    values = mid + coded / extent * half

    return _finalize(
        "doehlert",
        names,
        lbs,
        ubs,
        values,
        is_center=is_center,
        seed=seed,
    )


@dataclass(frozen=True)
class DoehlertUpdate:
    """A Doehlert design moved or enlarged, with the runs it can reuse.

    Returned by :func:`shift_doehlert` and :func:`add_doehlert_factor`.

    Attributes
    ----------
    design : ClassicalDesign
        The complete new design, ``kind="doehlert"``. Every row carries
        ``reused`` (True when the point was already run) and ``source``, the
        index into the previous design's ``rows`` of the run it reuses, or
        None. Reused rows have ``run_order`` None and come last; the new runs
        are numbered from 0 in randomized order. The design can be shifted or
        enlarged again.
    new_runs : list of dict
        Factor-only dicts for the runs still to do, in run order, ready for
        ``Workbook.append_runs``.
    reused_runs : list of dict
        Factor-only dicts for the runs the previous design already did. Like
        every row of ``design``, they hold lattice coordinates, not the values
        the runs were made at (see :func:`shift_doehlert`).
    offset : dict
        How far the centre moved, per factor, in natural units. All zeros for
        :func:`add_doehlert_factor`.
    center : dict
        The new design's centre, per factor, in natural units. For
        :func:`shift_doehlert` this is ``new_center`` snapped onto the lattice.
    left_out : list of int
        Indices into the previous design's ``rows`` of the runs that are not a
        point of the new design, so are not carried. Empty for
        :func:`add_doehlert_factor` (unless a previous run was off the
        lattice); for a shift, the runs the move leaves behind.
    """

    design: ClassicalDesign
    new_runs: list[dict[str, float]]
    reused_runs: list[dict[str, float]]
    offset: dict[str, float]
    center: dict[str, float] = field(default_factory=dict)
    left_out: list[int] = field(default_factory=list)


def _doehlert_frame(design: ClassicalDesign) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(mid, half, extent)``: natural = mid + coded / extent * half."""
    k = len(design.factors)
    lbs = np.array([lo for lo, _ in design.bounds], dtype=np.float64)
    ubs = np.array([hi for _, hi in design.bounds], dtype=np.float64)
    extent = np.max(np.abs(doehlert_coded(k)), axis=0)
    return (lbs + ubs) / 2.0, (ubs - lbs) / 2.0, extent


def _check_doehlert(design: ClassicalDesign, center_points: int, caller: str) -> None:
    if design.kind != "doehlert":
        raise ValueError(f"{caller} needs a Doehlert design, got kind={design.kind!r}")
    if center_points < 1:
        raise ValueError(f"center_points must be >= 1, got {center_points}")


# Runs match a lattice point, and a requested centre snaps onto one, when every
# coordinate is within this fraction of that factor's lattice step. The step is
# the smallest gap between two levels of the factor, and every lattice
# coordinate is a whole number of steps, so any window under half a step can
# never confuse two lattice points. A quarter step leaves room for values
# rounded in a spreadsheet (1.67 for 1.6667): to 2 decimals, a factor on 0..1
# is still matched with 10 factors, where its step is 1/20.
_LATTICE_TOL = 0.25


def _doehlert_tolerance(k: int) -> np.ndarray:
    """Per-factor matching tolerance in coded units for a ``k``-factor lattice.

    Every coded coordinate of factor ``j`` on the lattice is an integer
    multiple of the smallest non-zero ``|v_i[j]|`` over the simplex vertices,
    so that is the factor's level step.
    """
    verts = np.abs(_doehlert_simplex(k))
    steps = np.array(
        [np.min(col[col > 1e-12]) for col in verts.T],
        dtype=np.float64,
    )
    return _LATTICE_TOL * steps


def _assemble_update(
    names: tuple[str, ...],
    coded: np.ndarray,
    is_center: Sequence[bool],
    previous: np.ndarray,
    mid: np.ndarray,
    half: np.ndarray,
    extent: np.ndarray,
    offset: np.ndarray,
    lbs: np.ndarray,
    ubs: np.ndarray,
    tol: np.ndarray,
    *,
    limits: Mapping[str, tuple[float, float]] | None,
    seed: int | None,
) -> DoehlertUpdate:
    """Match the new coded points against the previous runs and build the result.

    ``coded`` and ``previous`` are in the same coded frame (the new design's
    frame before the shift). A previous run matches a point when every
    coordinate is within ``tol``. Each previous run is used once. Previous
    runs left over that still match a point of the new design (replicates,
    usually of the centre) are carried too, as extra rows: a measured run is
    never dropped while it is part of the new design.
    """
    k = len(names)
    if limits:
        unknown = sorted(set(limits) - set(names))
        if unknown:
            raise ValueError(f"limits name unknown factor(s) {unknown}")
        for name, pair in limits.items():
            lo, hi = (float(pair[0]), float(pair[1]))
            if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
                raise ValueError(f"limits for {name!r}: need finite lo < hi, got ({lo}, {hi})")

    def matches(a: np.ndarray, b: np.ndarray) -> bool:
        return bool(np.all(np.abs(a - b) <= tol))

    unused = list(range(len(previous)))
    sources: list[int | None] = []
    for point in coded:
        hit = next((idx for idx in unused if matches(previous[idx], point)), None)
        if hit is not None:
            unused.remove(hit)
        sources.append(hit)

    extra_points: list[np.ndarray] = []
    extra_center: list[bool] = []
    for idx in list(unused):
        twin = next((i for i, point in enumerate(coded) if matches(previous[idx], point)), None)
        if twin is not None:
            extra_points.append(coded[twin])
            extra_center.append(bool(is_center[twin]))
            sources.append(idx)
            unused.remove(idx)
    if extra_points:
        coded = np.vstack([coded, np.array(extra_points)])
        is_center = [*is_center, *extra_center]

    values = mid + coded / extent * half
    # From the bounds, not mid +- half, so an unshifted factor keeps its
    # bounds bit for bit.
    new_lbs = lbs + offset
    new_ubs = ubs + offset
    values = np.where(np.abs(values - new_lbs) <= _BOUND_TOL, new_lbs, values)
    values = np.where(np.abs(values - new_ubs) <= _BOUND_TOL, new_ubs, values)

    if limits:
        bad = []
        for j, name in enumerate(names):
            if name not in limits:
                continue
            lo, hi = (float(limits[name][0]), float(limits[name][1]))
            for i, v in enumerate(values[:, j]):
                if sources[i] is None and not lo - _BOUND_TOL <= v <= hi + _BOUND_TOL:
                    bad.append(f"{name}={v:g} (limits {lo:g}..{hi:g})")
        if bad:
            raise ValueError("the new design leaves the limits: " + ", ".join(sorted(set(bad))))

    rows: list[dict[str, object]] = []
    for i, point in enumerate(values):
        row: dict[str, object] = {names[j]: float(point[j]) for j in range(k)}
        row["is_center"] = bool(is_center[i])
        row["reused"] = sources[i] is not None
        row["source"] = sources[i]
        row["run_order"] = None
        rows.append(row)

    fresh = [i for i, src in enumerate(sources) if src is None]
    order = list(range(len(fresh)))
    random.Random(seed).shuffle(order)
    for new_idx, pos in enumerate(order):
        rows[fresh[pos]]["run_order"] = new_idx
    rows.sort(key=lambda d: (d["run_order"] is None, d["run_order"] or 0))  # type: ignore[operator]

    design = ClassicalDesign(
        kind="doehlert",
        factors=names,
        bounds=tuple((float(lo), float(hi)) for lo, hi in zip(new_lbs, new_ubs)),
        rows=rows,
    )
    factor_only = [{n: float(r[n]) for n in names} for r in rows]  # type: ignore[arg-type]
    return DoehlertUpdate(
        design=design,
        new_runs=[f for f, r in zip(factor_only, rows) if not r["reused"]],
        reused_runs=[f for f, r in zip(factor_only, rows) if r["reused"]],
        offset={n: float(offset[j]) for j, n in enumerate(names)},
        center={n: float(mid[j] + offset[j]) for j, n in enumerate(names)},
        left_out=sorted(unused),
    )


def shift_doehlert(
    design: ClassicalDesign,
    new_center: Mapping[str, object],
    *,
    center_points: int = 3,
    limits: Mapping[str, tuple[float, float]] | None = None,
    seed: SeedLike = None,
) -> DoehlertUpdate:
    """Move a Doehlert design to a new centre, reusing the runs that still fit.

    The points of a Doehlert design sit on a regular lattice, so when the
    centre moves to one of the design's own runs, the new design shares
    several points with the old one: the old centre, the new centre and the
    runs next to both. Those need not be run again. A one-step move reuses
    ``2k`` runs, which leaves 3 new runs for two factors and 7 for three
    (plus any extra centre replicates).

    The step sizes do not change: each factor keeps the coded-to-natural
    scaling of ``design``, so the new region is the old one translated, and
    some new runs fall outside the old bounds. That is the point of the move,
    but pass ``limits`` if a factor cannot go past some value.

    Previous runs are matched to the new design's points within a quarter of each
    factor's level step, so values rounded in a spreadsheet (1.67 for 1.6667)
    still count as done. Every previous run that is a point of the new design
    is carried, replicates included; the rest are listed in ``left_out``.

    A reused row holds the lattice point, not the settings the run was made
    at, which may differ by up to that quarter step: a run done at T = 305 on
    a 25 K step is listed at T = 300. Its ``source`` names the previous row.
    To fit a model, use the measured settings from that row (the workbook
    commands copy them), not the lattice coordinates.

    Parameters
    ----------
    design : ClassicalDesign
        A design from :func:`doehlert_design`, or the ``.design`` of an
        earlier :func:`shift_doehlert` or :func:`add_doehlert_factor`. Its
        rows are taken to be the runs already done.
    new_center : mapping name -> value
        The new centre, in natural units. Usually the best run of ``design``,
        and a design row can be passed as it is: keys that are not factors are
        ignored. It must be a point of the design's lattice, which every run
        of the design is. A point two or more steps away is allowed, but then
        few or no runs are shared.
    center_points : int, default 3
        Centre replicates in the new design, at least. Centre runs already done
        count towards them, and all of them are carried even when there are
        more than this: a measured replicate is never dropped.
    limits : mapping name -> (lo, hi), optional
        Hard limits per factor. A ``ValueError`` names every new run that
        falls outside them. Factors not listed are unlimited.
    seed : int or numpy.random.Generator, optional
        Run-order randomization seed for the new runs.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    DoehlertUpdate

    References
    ----------
    Ferreira, S. L. C., dos Santos, W. N. L., Quintella, C. M., Neto, B. B., &
    Bosque-Sendra, J. M. (2004). Doehlert matrix: a chemometric tool for
    analytical chemistry -- review. *Talanta*, 63(4), 1061–1067.
    doi:10.1016/j.talanta.2004.01.015 (displacing the design and adding
    factors).

    Doehlert, D. H., & Klee, V. L. (1972). Experimental designs through level
    reduction of the d-dimensional cuboctahedron. *Discrete Mathematics*, 2(4),
    309–334. doi:10.1016/0012-365X(72)90011-8.

    Examples
    --------
    >>> d = doehlert_design({"T": (300.0, 400.0), "P": (1.0, 5.0)}, center_points=1)
    >>> s = shift_doehlert(d, {"T": 400.0, "P": 3.0}, center_points=1)
    >>> len(s.new_runs), len(s.reused_runs)
    (3, 4)
    """
    seed = normalize_seed(seed)
    _check_doehlert(design, center_points, "shift_doehlert")
    names = design.factors
    k = len(names)
    missing = [n for n in names if n not in new_center]
    if missing:
        raise ValueError(f"new_center is missing factor(s) {missing}")

    mid, half, extent = _doehlert_frame(design)
    try:
        target = np.array([float(new_center[n]) for n in names], dtype=np.float64)  # type: ignore[arg-type]
    except (TypeError, ValueError) as e:
        raise ValueError(f"new_center values must be numbers ({e})") from e
    bad = [n for n, v in zip(names, target) if not math.isfinite(v)]
    if bad:
        raise ValueError(f"new_center must be finite; got {dict(zip(names, target.tolist()))}")
    shift = (target - mid) / half * extent  # coded, in the old frame

    # The lattice is spanned by the simplex vertices v_1..v_k (v_0 is the
    # origin, and every shell point is a difference of two vertices). Snap to
    # the nearest lattice point when the request is within a small fraction of
    # a level step of it: values rounded in a spreadsheet still count.
    tol = _doehlert_tolerance(k)
    basis = _doehlert_simplex(k)[1:]
    coef = np.linalg.solve(basis.T, shift)
    snapped = np.round(coef) @ basis
    if np.any(np.abs(snapped - shift) > tol):
        raise ValueError(
            "new_center is not a point of the design's lattice; pick one of the "
            "design's runs (usually the best one)"
        )
    shift = snapped
    if np.allclose(shift, 0.0, atol=1e-9):
        raise ValueError("new_center is the current centre; there is nothing to shift")

    shell = doehlert_coded(k) + shift
    coded = np.vstack([shell, np.tile(shift, (center_points, 1))])
    is_center = [False] * len(shell) + [True] * center_points
    previous = (design.to_matrix() - mid) / half * extent
    return _assemble_update(
        names,
        coded,
        is_center,
        previous,
        mid,
        half,
        extent,
        shift / extent * half,
        np.array([lo for lo, _ in design.bounds], dtype=np.float64),
        np.array([hi for _, hi in design.bounds], dtype=np.float64),
        tol,
        limits=limits,
        seed=seed,
    )


def add_doehlert_factor(
    design: ClassicalDesign,
    name: str,
    bounds: tuple[float, float],
    *,
    center_points: int = 3,
    limits: Mapping[str, tuple[float, float]] | None = None,
    seed: SeedLike = None,
) -> DoehlertUpdate:
    """Add a factor to a Doehlert design, reusing every run already done.

    A ``k``-factor Doehlert design is the slice of the ``(k + 1)``-factor
    design where the new factor sits at its centre, so all the old runs stay
    in the new design and only ``2(k + 1)`` new runs are needed (plus any
    extra centre replicates): 6 to go from two factors to three, 8 from three
    to four.

    The old runs must have been made with the new factor held at the midpoint
    of ``bounds``. The new factor becomes the last one and gets 3 levels; the
    factor that was last goes from 3 levels to 7. The old factors keep their
    step sizes. Previous runs are matched as in :func:`shift_doehlert`, so
    every replicate is carried, and reused rows hold lattice coordinates: fit
    a model with the measured settings from each row's ``source``.

    Parameters
    ----------
    design : ClassicalDesign
        A design from :func:`doehlert_design`, or the ``.design`` of an
        earlier :func:`shift_doehlert` or :func:`add_doehlert_factor`. Its
        rows are taken to be the runs already done.
    name : str
        The new factor's name. Must differ from the existing factors.
    bounds : (float, float)
        The new factor's range. Its midpoint must be the value the old runs
        were made at.
    center_points : int, default 3
        Centre replicates in the new design, at least. Centre runs already done
        count towards them, and all of them are carried even when there are
        more than this: a measured replicate is never dropped.
    limits : mapping name -> (lo, hi), optional
        Hard limits per factor, checked on the new runs only.
    seed : int or numpy.random.Generator, optional
        Run-order randomization seed for the new runs.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    DoehlertUpdate
        ``offset`` is all zeros.

    References
    ----------
    Ferreira, S. L. C., dos Santos, W. N. L., Quintella, C. M., Neto, B. B., &
    Bosque-Sendra, J. M. (2004). Doehlert matrix: a chemometric tool for
    analytical chemistry -- review. *Talanta*, 63(4), 1061–1067.
    doi:10.1016/j.talanta.2004.01.015 (displacing the design and adding
    factors).

    Doehlert, D. H., & Klee, V. L. (1972). Experimental designs through level
    reduction of the d-dimensional cuboctahedron. *Discrete Mathematics*, 2(4),
    309–334. doi:10.1016/0012-365X(72)90011-8.

    Examples
    --------
    >>> d = doehlert_design({"T": (300.0, 400.0), "P": (1.0, 5.0)}, center_points=1)
    >>> a = add_doehlert_factor(d, "F", (0.1, 2.0), center_points=1)
    >>> len(a.new_runs), len(a.reused_runs)
    (6, 7)
    """
    seed = normalize_seed(seed)
    _check_doehlert(design, center_points, "add_doehlert_factor")
    names = design.factors
    k = len(names)
    if name in names:
        raise ValueError(f"factor {name!r} is already in the design")
    if k + 1 > 10:
        raise ValueError("Doehlert designs support 2 to 10 factors; this would make 11")
    new_names, new_lb, new_ub = _validate_factors({name: bounds})
    del new_names

    mid, half, extent = _doehlert_frame(design)
    full_mid = np.append(mid, (new_lb[0] + new_ub[0]) / 2.0)
    full_half = np.append(half, (new_ub[0] - new_lb[0]) / 2.0)
    full_extent = np.max(np.abs(doehlert_coded(k + 1)), axis=0)
    # The old factors' extents do not change when a factor is added.
    if not np.allclose(full_extent[:k], extent):  # pragma: no cover - a construction invariant
        raise AssertionError("Doehlert factor extents changed on adding a factor")

    shell = doehlert_coded(k + 1)
    coded = np.vstack([shell, np.zeros((center_points, k + 1), dtype=np.float64)])
    is_center = [False] * len(shell) + [True] * center_points
    previous_old = (design.to_matrix() - mid) / half * extent
    previous = np.hstack([previous_old, np.zeros((len(previous_old), 1))])
    return _assemble_update(
        (*names, name),
        coded,
        is_center,
        previous,
        full_mid,
        full_half,
        full_extent,
        np.zeros(k + 1),
        np.array([lo for lo, _ in design.bounds] + [new_lb[0]], dtype=np.float64),
        np.array([hi for _, hi in design.bounds] + [new_ub[0]], dtype=np.float64),
        _doehlert_tolerance(k + 1),
        limits=limits,
        seed=seed,
    )


__all__ = [
    "ClassicalDesign",
    "DoehlertUpdate",
    "add_doehlert_factor",
    "box_behnken_design",
    "central_composite_design",
    "doehlert_coded",
    "doehlert_design",
    "latin_hypercube_design",
    "shift_doehlert",
]
