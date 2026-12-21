"""Space-filling designs and the metrics that compare them.

A space-filling design is judged by geometry alone, before any model is fitted,
so it needs numbers to be judged by. :func:`space_filling_metrics` reports the
standard ones on the unit cube:

* **minimum distance**: the closest pair of runs (maximin designs make this
  large, so that no two runs nearly duplicate each other);
* **mean nearest-neighbour distance**, the typical spacing;
* **phi_p** (Morris & Mitchell 1995), a smooth surrogate for the minimum
  distance that also counts the second-closest pairs and beyond (smaller is
  better);
* **centred L2 discrepancy** (Hickernell 1998), the deviation from a uniform
  spread over the box and over all its lower-dimensional projections
  (smaller is better);
* **maximum projection gap** per factor, the widest empty interval in each
  one-dimensional projection, edges included, which shows whether a factor
  that turns out to matter on its own was sampled evenly;
* the **MaxPro criterion** (Joseph, Gul & Ba 2015), which penalizes pairs of
  runs that nearly agree in *any* factor, so it measures spread in every
  projection at once (smaller is better; infinite when two runs share a value).

Three generators live here:

* :func:`quasi_random_design` builds scrambled Sobol and Halton designs, the
  low-discrepancy sequences that are the usual alternative to a Latin
  hypercube, and the only ones here that can be extended run by run;
* :func:`maxpro_design` builds maximum projection designs, Latin or
  continuous;
* :func:`uniform_design` builds Fang-Wang uniform designs: ``n`` runs on a grid
  of a few levels per factor with minimum centred, wrap-around or mixture
  discrepancy (:func:`design_discrepancy`).

Latin hypercubes themselves, plain, discrepancy-optimized, maximin or MaxPro,
are :func:`discopt.doe.classical.latin_hypercube_design`.

numpy and scipy only, so it works in the browser build as well.
"""

from __future__ import annotations

import math
import numbers
import warnings
from typing import Mapping, Sequence

import numpy as np

from discopt.doe.classical import ClassicalDesign, _finalize, _validate_factors
from discopt.doe._seed import SeedLike, normalize_seed


def _unit_matrix(
    design: ClassicalDesign | np.ndarray | Sequence[Sequence[float]],
    bounds: Sequence[tuple[float, float]] | None,
    *,
    warn: bool = True,
) -> tuple[np.ndarray, tuple[str, ...] | None]:
    """Scale a design to the unit cube.

    ``warn=False`` is for callers that refuse a matrix outside the cube
    themselves: the warning would only precede, and contradict, their error.
    """
    if isinstance(design, ClassicalDesign):
        return design.to_unit_matrix(), design.factors
    x = np.atleast_2d(np.asarray(design, dtype=np.float64))
    if bounds is not None:
        b = np.asarray(bounds, dtype=np.float64)
        if b.shape != (x.shape[1], 2):
            raise ValueError(f"bounds must have shape ({x.shape[1]}, 2), got {b.shape}")
        if np.any(b[:, 1] <= b[:, 0]):
            raise ValueError("every upper bound must exceed its lower bound")
        x = (x - b[:, 0]) / (b[:, 1] - b[:, 0])
    elif warn and (np.any(x < -1e-9) or np.any(x > 1 + 1e-9)):
        # Distances in natural units mix incommensurate scales (kelvin next to
        # bar) and are not the unit-cube metrics this function reports.
        import warnings

        warnings.warn(
            "design matrix has values outside [0, 1] and no bounds were given; the "
            "metrics assume unit-cube coordinates. Pass bounds=[(lb, ub), ...] to "
            "scale a matrix in natural units.",
            stacklevel=3,
        )
    return x, None


def _count(name: str, value: object, *, minimum: int) -> int:
    """An integer argument, refusing booleans, fractions and values below ``minimum``.

    ``int(5.7)`` would quietly build 5 runs and ``int(True)`` one, so a value
    that is not exactly an integer is an error rather than a guess.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        as_int = int(value)
    except (OverflowError, ValueError) as e:  # inf, nan
        raise ValueError(f"{name} must be a whole number, got {value!r}") from e
    if as_int != value:
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    if as_int < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {as_int}")
    return as_int


def space_filling_metrics(
    design: ClassicalDesign | np.ndarray | Sequence[Sequence[float]],
    bounds: Sequence[tuple[float, float]] | None = None,
    *,
    p: float = 15.0,
) -> dict[str, object]:
    """Geometric quality of a design on the unit cube.

    Parameters
    ----------
    design : ClassicalDesign or array_like, shape (n_runs, n_factors)
        A design, or a run matrix. A :class:`ClassicalDesign` is scaled to the
        unit cube with its own bounds.
    bounds : sequence of (lb, ub), optional
        Factor ranges for scaling a raw matrix to the unit cube. Omit it when
        the matrix is already on ``[0, 1]``.
    p : float, default 15
        Exponent of the Morris-Mitchell criterion.

    Returns
    -------
    dict
        ``min_distance`` and ``mean_min_distance`` (larger is better);
        ``phi_p`` and ``centered_discrepancy`` (smaller is better);
        ``max_projection_gap`` (per factor, a dict when factor names are
        known, otherwise a list); ``maxpro`` (:func:`maxpro_criterion`,
        smaller is better, ``inf`` when two runs share a factor value);
        ``n_runs`` and ``n_factors``.
        ``centered_discrepancy`` is NaN when a run lies outside the unit cube
        (e.g. a circumscribed central composite design), where it is undefined.

    Examples
    --------
    >>> m = space_filling_metrics([[0.0, 0.0], [1.0, 1.0]])
    >>> round(m["min_distance"], 4)
    1.4142
    """
    x, names = _unit_matrix(design, bounds)
    n, k = x.shape
    if n < 2:
        raise ValueError("space-filling metrics need at least 2 runs")

    diff = x[:, None, :] - x[None, :, :]
    dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    np.fill_diagonal(dist, np.inf)
    nearest = dist.min(axis=1)
    pair = dist[np.triu_indices(n, 1)]
    with np.errstate(divide="ignore", over="ignore"):
        phi = float(np.sum(pair ** (-float(p))) ** (1.0 / float(p)))

    inside = bool(np.all((x >= -1e-12) & (x <= 1 + 1e-12)))
    if inside:
        from scipy.stats import qmc

        cd = float(qmc.discrepancy(np.clip(x, 0.0, 1.0), method="CD"))
    else:
        cd = math.nan

    gaps = []
    for j in range(k):
        col = np.concatenate([[0.0], np.sort(np.clip(x[:, j], 0.0, 1.0)), [1.0]])
        gaps.append(float(np.max(np.diff(col))))

    return {
        "n_runs": int(n),
        "n_factors": int(k),
        "min_distance": float(nearest.min()),
        "mean_min_distance": float(nearest.mean()),
        "phi_p": phi,
        "centered_discrepancy": cd,
        "max_projection_gap": dict(zip(names, gaps)) if names is not None else gaps,
        "maxpro": _maxpro_value(x),
    }


def quasi_random_design(
    factors: Mapping[str, tuple[float, float]],
    n: int,
    *,
    method: str = "sobol",
    scramble: bool = True,
    seed: SeedLike = None,
) -> ClassicalDesign:
    """Build a scrambled Sobol or Halton design over a continuous box.

    Quasi-random (low-discrepancy) sequences are deterministic constructions
    that fill the box evenly as points are added, so a design can be extended
    later by taking the next points of the same sequence. Scrambling
    randomizes them while keeping the low discrepancy.

    Parameters
    ----------
    factors : mapping name -> (lb, ub)
        Continuous range per factor.
    n : int
        Number of runs (at least 2). A Sobol sequence is balanced only at
        powers of two; other sizes work but draw a warning.
    method : {"sobol", "halton"}, default "sobol"
    scramble : bool, default True
        Randomize the sequence (Owen scrambling for Sobol, permutations for
        Halton). An unscrambled Sobol sequence starts at the origin corner.
    seed : int or numpy.random.Generator, optional
        Reproducible scrambling and run order.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    ClassicalDesign
        ``kind`` is ``"sobol"`` or ``"halton"``.
    """
    seed = normalize_seed(seed)
    from scipy.stats import qmc

    names, lbs, ubs = _validate_factors(factors)
    n = _count("n", n, minimum=2)
    key = method.strip().lower()
    k = len(names)
    if key == "sobol":
        sampler = qmc.Sobol(d=k, scramble=scramble, seed=seed)
        m = int(round(math.log2(n)))
        if 2**m == n:
            unit = sampler.random_base2(m)
        else:
            warnings.warn(
                f"a Sobol design is balanced only at powers of two; n={n} is not one "
                f"(nearest: {2 ** max(1, m)}). The points are still low-discrepancy.",
                UserWarning,
                stacklevel=2,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                unit = sampler.random(n)
    elif key == "halton":
        unit = qmc.Halton(d=k, scramble=scramble, seed=seed).random(n)
    else:
        raise ValueError(f"method must be 'sobol' or 'halton', got {method!r}")

    values = lbs + unit * (ubs - lbs)
    return _finalize(key, names, lbs, ubs, values, is_center=[False] * n, seed=seed)


# ──────────────────────────────────────────────────────────────────
# MaxPro (maximum projection) designs
# ──────────────────────────────────────────────────────────────────


def _require_unit_cube(x: np.ndarray, what: str) -> None:
    """Refuse non-finite values and runs outside ``[0, 1]^k``.

    Both the MaxPro criterion and the discrepancies are defined on the unit
    cube: scoring a raw matrix in natural units would silently depend on the
    units (kelvin next to bar).
    """
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{what} needs finite values; the design contains NaN or inf")
    if np.any(x < -1e-12) or np.any(x > 1 + 1e-12):
        raise ValueError(
            f"{what} is defined only for runs inside the unit cube; pass "
            "bounds=[(lb, ub), ...] to scale a matrix in natural units"
        )


def _maxpro_log_terms(x: np.ndarray) -> np.ndarray:
    """``L_ij = -2 sum_l log|x_il - x_jl|`` for every pair (``+inf`` on ties and the diagonal)."""
    n, k = x.shape
    logs = np.zeros((n, n))
    with np.errstate(divide="ignore"):
        for col in range(k):  # one factor at a time: O(n^2) memory, not O(n^2 k)
            logs -= 2.0 * np.log(np.abs(x[:, col, None] - x[None, :, col]))
    np.fill_diagonal(logs, -np.inf)
    return logs


def maxpro_criterion(
    design: ClassicalDesign | np.ndarray | Sequence[Sequence[float]],
    bounds: Sequence[tuple[float, float]] | None = None,
) -> float:
    """The maximum projection criterion of a design on the unit cube.

    Joseph, Gul & Ba (2015):

    .. math::

        \\psi(D) = \\Bigl(\\binom{n}{2}^{-1} \\sum_{i<j}
                   \\prod_{l=1}^{k} \\frac{1}{(x_{il} - x_{jl})^2}\\Bigr)^{1/k}

    Smaller is better. Every pair of runs pays a penalty that blows up when
    they nearly agree in *any single* factor, so a small value means the runs
    are well spread in every projection onto a subset of the factors, not only
    in the full space. Two runs that share a value of one factor make it
    infinite, which is why factorial and central composite designs score
    ``inf``.

    Parameters
    ----------
    design : ClassicalDesign or array_like, shape (n_runs, n_factors)
    bounds : sequence of (lb, ub), optional
        Factor ranges for scaling a raw matrix to the unit cube.

    Examples
    --------
    >>> round(maxpro_criterion([[0.0, 0.0], [0.5, 1.0]]), 4)
    2.0
    """
    x, _ = _unit_matrix(design, bounds, warn=False)
    if x.shape[0] < 2:
        raise ValueError("the MaxPro criterion needs at least 2 runs")
    _require_unit_cube(x, "the MaxPro criterion")
    return _maxpro_value(x)


def _maxpro_value(x: np.ndarray) -> float:
    """:func:`maxpro_criterion` of a unit-cube matrix with at least 2 rows."""
    n, k = x.shape
    logs = _maxpro_log_terms(x)[np.triu_indices(n, 1)]
    if np.any(np.isinf(logs)):
        return math.inf
    shift = float(logs.max())
    log_mean = shift + math.log(float(np.sum(np.exp(logs - shift)))) - math.log(n * (n - 1) / 2)
    return float(math.exp(log_mean / k))


def _maxpro_swaps(unit: np.ndarray, rng: np.random.Generator, n_iter: int) -> np.ndarray:
    """Improve a Latin hypercube for the MaxPro criterion by column swaps.

    Swapping two runs' values within one column keeps the design Latin. Only
    the two swapped rows' pair terms change, and each changes by a known
    ratio, so a step costs ``O(n)``. Acceptance is simulated annealing on
    the log of the criterion sum, which ranges over many orders of magnitude.
    """
    x = np.array(unit, dtype=np.float64, copy=True)
    n, k = x.shape
    if n < 3:
        return x
    logs = _maxpro_log_terms(x)
    # Work with terms scaled by a common factor: only ratios matter, and this
    # keeps the largest term at 1 so nothing overflows however many factors.
    shift = float(np.max(logs[np.isfinite(logs)]))
    t = np.exp(logs - shift)  # zeros on the diagonal
    total = float(np.sum(np.triu(t, 1)))
    best_x, best_total = x.copy(), total

    temp = 0.5
    cool = (1e-3) ** (1.0 / max(n_iter, 1))
    others = np.arange(n)
    for it in range(n_iter):
        a, b = rng.choice(n, 2, replace=False)
        j = int(rng.integers(k))
        va, vb = x[a, j], x[b, j]
        mask = (others != a) & (others != b)
        col = x[mask, j]
        # Row a takes value vb and row b takes va in column j.
        ra = ((va - col) / (vb - col)) ** 2
        rb = ((vb - col) / (va - col)) ** 2
        new_a = t[a, mask] * ra
        new_b = t[b, mask] * rb
        new_total = total + float(np.sum(new_a - t[a, mask]) + np.sum(new_b - t[b, mask]))
        if new_total <= 0.0:  # round-off on a degenerate design
            continue
        d_log = math.log(new_total) - math.log(total)
        if d_log <= 0.0 or rng.random() < math.exp(-d_log / max(temp, 1e-300)):
            x[a, j], x[b, j] = vb, va
            t[a, mask] = t[mask, a] = new_a
            t[b, mask] = t[mask, b] = new_b
            total = new_total
            if total < best_total:
                best_total, best_x = total, x.copy()
        temp *= cool
        if it % 2000 == 1999:  # shed accumulated round-off
            total = float(np.sum(np.triu(t, 1)))
    return best_x


_MAXPRO_GAP_FLOOR = 1e-9
# Default L-BFGS-B iterations of the continuous polish, and the largest design
# it runs on by default: each evaluation costs O(n^2 k), so at a few hundred
# runs the polish dominates (about 12 s at n = 500, k = 5) and, in the browser
# build, blocks the page.
_MAXPRO_POLISH_ITER = 500
_MAXPRO_POLISH_AUTO_MAX_N = 200


def _maxpro_continuous(unit: np.ndarray, maxiter: int = 500) -> np.ndarray:
    """Polish a design by gradient descent on the log MaxPro criterion.

    The objective is ``log sum_{i<j} exp(L_ij)`` with
    ``L_ij = -2 sum_l log|x_il - x_jl|``; its gradient with respect to
    ``x_il`` is ``-2 sum_j w_ij / (x_il - x_jl)`` with softmax weights
    ``w_ij``. Runs are free to leave their Latin strata, which lowers the
    criterion further (Joseph, Gul & Ba 2015, Section 3).
    """
    from scipy.optimize import minimize

    n, k = unit.shape

    def fun(flat: np.ndarray) -> tuple[float, np.ndarray]:
        # Column by column, so memory stays O(n^2) however many factors.
        x = flat.reshape(n, k)
        logs = np.zeros((n, n))
        signed = []
        for col in range(k):
            diff = x[:, col, None] - x[None, :, col]
            # Floor the gaps: a trial step that makes two runs tie in a factor
            # then costs a large but finite penalty with a gradient that pushes
            # them apart, where an infinite one would stall the line search.
            gap = np.maximum(np.abs(diff), _MAXPRO_GAP_FLOOR)
            logs -= 2.0 * np.log(gap)
            signed.append(np.copysign(gap, diff))
        np.fill_diagonal(logs, -np.inf)
        shift = float(logs.max())
        w = np.exp(logs - shift)  # symmetric, zero diagonal
        s = float(w.sum()) / 2.0
        grad = np.empty((n, k))
        for col in range(k):
            grad[:, col] = -2.0 * np.einsum("ij,ij->i", w, 1.0 / signed[col]) / s
        return shift + math.log(s), grad.ravel()

    start = np.asarray(unit, dtype=np.float64)
    res = minimize(
        fun,
        start.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 1.0)] * (n * k),
        options={"maxiter": int(maxiter)},
    )
    out = np.clip(res.x.reshape(n, k), 0.0, 1.0)
    # Keep the start if the polish did not help (it never should hurt).
    if _maxpro_value(out) <= _maxpro_value(start):
        return out
    return start


def _maxpro_unit(
    k: int,
    n: int,
    *,
    latin: bool,
    seed: int | None,
    n_starts: int = 3,
    polish_iter: int = _MAXPRO_POLISH_ITER,
) -> np.ndarray:
    """MaxPro design on the unit cube: best of ``n_starts`` annealed Latin hypercubes."""
    rng = np.random.default_rng(seed)
    n_iter = int(min(30000, max(3000, 100 * n)))
    best, best_val = None, math.inf
    for _ in range(max(1, int(n_starts))):
        # Midpoint Latin hypercube: no two runs ever share a level, so every
        # MaxPro term starts finite, and ties can never appear by swapping.
        start = np.column_stack([(rng.permutation(n) + 0.5) / n for _ in range(k)])
        cand = _maxpro_swaps(start, rng, n_iter) if k > 1 else start
        val = _maxpro_value(cand)
        if val < best_val:
            best, best_val = cand, val
    assert best is not None
    if not latin and polish_iter > 0:
        best = _maxpro_continuous(best, maxiter=polish_iter)
    return best


def maxpro_design(
    factors: Mapping[str, tuple[float, float]],
    n: int,
    *,
    latin: bool = False,
    n_starts: int = 3,
    polish_iter: int | None = None,
    seed: SeedLike = None,
) -> ClassicalDesign:
    """Build a maximum projection (MaxPro) design over a continuous box.

    A maximin design spreads runs out in the full ``k``-dimensional space, but
    two runs can be far apart overall and still share nearly the same value of
    one factor. If only that factor turns out to matter, which is common, the
    design has wasted a run. MaxPro (Joseph, Gul & Ba 2015) minimizes
    :func:`maxpro_criterion`, whose penalty for a pair of runs blows up as they
    approach each other in *any* projection, so the design stays space-filling
    in every subset of the factors. It suits Gaussian-process surrogates whose
    length scales will turn out to differ by factor.

    Parameters
    ----------
    factors : mapping name -> (lb, ub)
        Continuous range per factor.
    n : int
        Number of runs (at least 2).
    latin : bool, default False
        Keep the design a Latin hypercube (one run in each of ``n`` equal
        strata per factor, at the stratum midpoints): the MaxPro Latin
        hypercube of the paper, optimized by column-swap annealing. With
        ``False`` the best Latin hypercube is then polished by continuous
        optimization, which lowers the criterion further and moves runs toward
        the edges of the box (with one factor, the runs spread to both ends of
        its range).
    n_starts : int, default 3
        Independent annealing runs; the best is kept.
    polish_iter : int, optional
        L-BFGS-B iterations of the continuous polish (ignored with
        ``latin=True``; ``0`` skips the polish). Each iteration costs
        ``O(n^2 k)`` time and ``O(n^2)`` memory. By default the polish runs
        for up to 500 iterations when ``n <= 200`` and is skipped above that,
        with a warning, since it then dominates the cost (seconds to minutes
        at several hundred runs). Pass a value to run it anyway.
    seed : int or numpy.random.Generator, optional
        Reproducible construction and run order.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    ClassicalDesign
        ``kind="maxpro"``. No run is a centre point.

    Examples
    --------
    >>> d = maxpro_design({"T": (300.0, 400.0), "P": (1.0, 5.0)}, 8, seed=0)
    >>> len(d), d.kind
    (8, 'maxpro')
    """
    seed = normalize_seed(seed)
    names, lbs, ubs = _validate_factors(factors)
    n = _count("n", n, minimum=2)
    n_starts = _count("n_starts", n_starts, minimum=1)
    if polish_iter is None:
        iters = _MAXPRO_POLISH_ITER
        if not latin and n > _MAXPRO_POLISH_AUTO_MAX_N:
            warnings.warn(
                f"skipping the continuous MaxPro polish for n={n} > "
                f"{_MAXPRO_POLISH_AUTO_MAX_N}, where it is slow (O(n^2 k) per "
                "iteration); the design is the annealed MaxPro Latin hypercube. Pass "
                "polish_iter=... to polish anyway, or latin=True to silence this.",
                UserWarning,
                stacklevel=2,
            )
            iters = 0
    else:
        iters = _count("polish_iter", polish_iter, minimum=0)
    unit = _maxpro_unit(
        len(names), n, latin=bool(latin), seed=seed, n_starts=n_starts, polish_iter=iters
    )
    values = lbs + unit * (ubs - lbs)
    return _finalize("maxpro", names, lbs, ubs, values, is_center=[False] * n, seed=seed)


# ──────────────────────────────────────────────────────────────────
# Uniform designs
# ──────────────────────────────────────────────────────────────────

# Discrepancies a uniform design can minimize, by public name -> scipy code.
_DISCREPANCIES = {
    "centered": "CD",
    "wrap-around": "WD",
    "mixture": "MD",
}
_DISCREPANCY_ALIASES = {
    "centered": "centered",
    "centred": "centered",
    "cd": "centered",
    "wrap-around": "wrap-around",
    "wraparound": "wrap-around",
    "wd": "wrap-around",
    "mixture": "mixture",
    "md": "mixture",
}


def _resolve_discrepancy(name: str) -> str:
    key = str(name).strip().lower()
    if key not in _DISCREPANCY_ALIASES:
        raise ValueError(f"discrepancy must be one of {sorted(_DISCREPANCIES)}, got {name!r}")
    return _DISCREPANCY_ALIASES[key]


def design_discrepancy(
    design: ClassicalDesign | np.ndarray | Sequence[Sequence[float]],
    bounds: Sequence[tuple[float, float]] | None = None,
    *,
    method: str = "centered",
) -> float:
    """Squared L2 discrepancy of a design on the unit cube (smaller is more uniform).

    Parameters
    ----------
    design : ClassicalDesign or array_like, shape (n_runs, n_factors)
    bounds : sequence of (lb, ub), optional
        Factor ranges for scaling a raw matrix to the unit cube.
    method : {"centered", "wrap-around", "mixture"}, default "centered"
        * ``"centered"`` (Hickernell 1998): invariant to reflecting any factor
          about its midpoint, and it measures uniformity of every projection.
        * ``"wrap-around"`` (Hickernell 1998): treats the cube as a torus, so
          the edges are not special; invariant to shifting a factor
          cyclically.
        * ``"mixture"`` (Zhou, Fang & Ning 2013): combines the two and avoids
          known blind spots of each; the current recommendation for uniform
          designs.

    Returns
    -------
    float
        The value of ``scipy.stats.qmc.discrepancy`` for the method.
    """
    from scipy.stats import qmc

    key = _resolve_discrepancy(method)
    x, _ = _unit_matrix(design, bounds, warn=False)
    _require_unit_cube(x, "discrepancy")
    return float(qmc.discrepancy(np.clip(x, 0.0, 1.0), method=_DISCREPANCIES[key]))


def _kernels(key: str):
    """``(const, g1, g2)`` with ``D^2 = const - 2/n sum_i prod g1 + 1/n^2 sum_ij prod g2``."""
    if key == "centered":

        def g1(x):
            a = np.abs(x - 0.5)
            return 1.0 + 0.5 * a - 0.5 * a * a

        def g2(x, y):
            return 1.0 + 0.5 * np.abs(x - 0.5) + 0.5 * np.abs(y - 0.5) - 0.5 * np.abs(x - y)

        return 13.0 / 12.0, g1, g2
    if key == "wrap-around":

        def g2(x, y):
            d = np.abs(x - y)
            return 1.5 - d * (1.0 - d)

        return -4.0 / 3.0, None, g2

    def g1(x):  # mixture
        a = np.abs(x - 0.5)
        return 5.0 / 3.0 - 0.25 * a - 0.25 * a * a

    def g2(x, y):
        d = np.abs(x - y)
        return 15.0 / 8.0 - 0.25 * np.abs(x - 0.5) - 0.25 * np.abs(y - 0.5) - 0.75 * d + 0.5 * d * d

    return 19.0 / 12.0, g1, g2


class _Discrepancy:
    """A squared discrepancy with ``O(n)`` updates under a within-column swap.

    Jin, Chen & Sudjianto (2005): every L2 discrepancy here is a constant, a
    sum over runs of a product over factors, and a sum over pairs of runs of a
    product over factors. Swapping two values within one column changes only
    the two swapped rows' products, each by a known ratio, and leaves the
    product between those two rows unchanged.
    """

    def __init__(self, x: np.ndarray, key: str) -> None:
        self.x = np.array(x, dtype=np.float64, copy=True)
        n, k = self.x.shape
        self.n = n
        const, self.g1, self.g2 = _kernels(key)
        self.const = const**k if key != "wrap-around" else -((4.0 / 3.0) ** k)
        self.p1 = np.prod(self.g1(self.x), axis=1) if self.g1 is not None else np.zeros(n)
        self.p2 = np.prod(self.g2(self.x[:, None, :], self.x[None, :, :]), axis=2)
        self.s1 = float(self.p1.sum())
        self.s2 = float(self.p2.sum())

    @property
    def value(self) -> float:
        return self.const - 2.0 / self.n * self.s1 + self.s2 / self.n**2

    def swap_delta(self, a: int, b: int, j: int):
        """Change in ``value`` if rows ``a`` and ``b`` swap their column-``j`` values."""
        x, g2 = self.x, self.g2
        va, vb = x[a, j], x[b, j]
        if self.g1 is not None:
            ga, gb = self.g1(va), self.g1(vb)
            p1a, p1b = self.p1[a] * gb / ga, self.p1[b] * ga / gb
            ds1 = p1a + p1b - self.p1[a] - self.p1[b]
        else:
            p1a = p1b = 0.0
            ds1 = 0.0
        col = x[:, j]
        row_a = self.p2[a] * g2(vb, col) / g2(va, col)
        row_b = self.p2[b] * g2(va, col) / g2(vb, col)
        # Diagonal terms: g2(v, v) changes with v; the (a, b) term does not.
        row_a[a] = self.p2[a, a] * g2(vb, vb) / g2(va, va)
        row_b[b] = self.p2[b, b] * g2(va, va) / g2(vb, vb)
        row_a[b] = self.p2[a, b]
        row_b[a] = self.p2[b, a]
        off_a = np.sum(row_a) - row_a[a] - row_a[b]
        off_b = np.sum(row_b) - row_b[b] - row_b[a]
        old_off_a = np.sum(self.p2[a]) - self.p2[a, a] - self.p2[a, b]
        old_off_b = np.sum(self.p2[b]) - self.p2[b, b] - self.p2[b, a]
        ds2 = (
            2.0 * (off_a - old_off_a + off_b - old_off_b)
            + (row_a[a] - self.p2[a, a])
            + (row_b[b] - self.p2[b, b])
        )
        delta = -2.0 / self.n * ds1 + ds2 / self.n**2
        return float(delta), (p1a, p1b, row_a, row_b, ds1, ds2)

    def apply(self, a: int, b: int, j: int, state) -> None:
        p1a, p1b, row_a, row_b, ds1, ds2 = state
        self.x[a, j], self.x[b, j] = self.x[b, j], self.x[a, j]
        if self.g1 is not None:
            self.p1[a], self.p1[b] = p1a, p1b
        self.p2[a, :] = row_a
        self.p2[:, a] = row_a
        self.p2[b, :] = row_b
        self.p2[:, b] = row_b
        self.s1 += ds1
        self.s2 += ds2

    def refresh(self) -> None:
        self.s1 = float(self.p1.sum())
        self.s2 = float(self.p2.sum())


def _discrepancy_value(x: np.ndarray, key: str) -> float:
    return _Discrepancy(x, key).value


def _glp_candidates(n: int, q: int, k: int, limit: int = 60) -> list[np.ndarray]:
    """Good-lattice-point U-type designs ``U(n; q^k)`` as level indices ``0..q-1``.

    Power generators (Fang & Wang 1994): ``h = (1, a, a^2, ..., a^{k-1}) mod m``
    for ``a`` coprime to ``m``, rows ``i * h mod m``. With ``m = n`` the zero
    residue of the last row maps to ``n``; with ``m = n + 1`` (the
    leave-one-out variant, often better) row ``n + 1`` is dropped. Either way
    each column is a permutation of ``1..n``. For ``q < n`` the ``n`` levels
    are collapsed onto ``q`` in blocks of ``n / q``, which keeps every column
    balanced.
    """
    out: list[np.ndarray] = []
    rows = np.arange(1, n + 1)
    for m in (n, n + 1):
        if m < 3:
            continue
        gens = [a for a in range(2, m) if math.gcd(a, m) == 1]
        if len(gens) > limit:
            idx = np.linspace(0, len(gens) - 1, limit).round().astype(int)
            gens = [gens[i] for i in sorted(set(idx))]
        for a in gens:
            h = [pow(a, p, m) for p in range(k)]
            if len(set(h)) < k:
                continue
            lev = (np.outer(rows, h) % m).astype(np.int64)
            if m == n:
                lev[lev == 0] = n
            # lev holds 1..n in each column; collapse onto 0..q-1.
            out.append((lev - 1) // (n // q))
    return out


def _uniform_unit(
    k: int, n: int, q: int, key: str, seed: int | None, n_iter: int | None
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    levels = (2.0 * np.arange(q) + 1.0) / (2.0 * q)
    reps = n // q

    candidates = _glp_candidates(n, q, k) if k > 1 else []
    for _ in range(3):  # random balanced starts, so there is always a candidate
        base = np.repeat(np.arange(q), reps)
        candidates.append(np.column_stack([rng.permutation(base) for _ in range(k)]))
    scored = sorted(candidates, key=lambda c: _discrepancy_value(levels[c], key))
    start = levels[scored[0]]
    if k == 1 or q == 1:
        return start

    # Threshold-accepting search over within-column swaps (Fang, Lin, Winker &
    # Zhang 2000): a swap keeps every column balanced, so the design stays
    # U-type, and its effect on the discrepancy costs O(n).
    disc = _Discrepancy(start, key)
    best_x, best_val = disc.x.copy(), disc.value
    iters = int(n_iter) if n_iter is not None else int(min(30000, max(3000, 150 * n)))
    if iters <= 0:
        return best_x
    # Thresholds shrink geometrically from a small fraction of the start value.
    tau = 0.02 * abs(best_val)
    shrink = (1e-3) ** (1.0 / iters)
    for it in range(iters):
        a, b = rng.choice(n, 2, replace=False)
        j = int(rng.integers(k))
        if disc.x[a, j] == disc.x[b, j]:
            tau *= shrink
            continue
        delta, state = disc.swap_delta(a, b, j)
        if delta <= tau:
            disc.apply(a, b, j, state)
            if disc.value < best_val:
                best_val, best_x = disc.value, disc.x.copy()
        tau *= shrink
        if it % 2000 == 1999:
            disc.refresh()
    return best_x


def uniform_design(
    factors: Mapping[str, tuple[float, float]],
    n: int,
    *,
    levels: int | None = None,
    discrepancy: str = "centered",
    n_iter: int | None = None,
    seed: SeedLike = None,
) -> ClassicalDesign:
    """Build a uniform design: ``n`` runs on a ``levels``-level grid with minimum discrepancy.

    Fang and Wang's uniform design chooses a *U-type* design, in which every
    factor takes each of ``levels`` equally spaced values equally often, so
    that its points are spread over the box as evenly as possible, measured by
    an L2 discrepancy (:func:`design_discrepancy`). It is the deterministic,
    fixed-``n`` counterpart of a low-discrepancy sequence, and suits
    experiments where each factor can only be set to a handful of values but
    you still want even coverage without assuming a model. Levels sit at the
    centres of ``levels`` equal intervals, ``(2l - 1) / (2 levels)`` on the
    unit scale, as in the published uniform-design tables.

    Construction: good-lattice-point designs with power generators (including
    the leave-one-out variant) and a few random balanced designs are scored,
    and the best is improved by threshold accepting over within-column swaps,
    which keep it U-type.

    Parameters
    ----------
    factors : mapping name -> (lb, ub)
        Continuous range per factor.
    n : int
        Number of runs (at least 2).
    levels : int, optional
        Levels per factor, at least 2 and a divisor of ``n`` so every level is
        used equally often. Defaults to ``n`` (every run at its own level of
        each factor, like a Latin hypercube).
    discrepancy : {"centered", "wrap-around", "mixture"}, default "centered"
        The uniformity measure to minimize; see :func:`design_discrepancy`.
    n_iter : int, optional
        Swap proposals in the local search (default ``150 n``, between 3000
        and 30000; ``0`` returns the best lattice or random start). Each costs
        ``O(n)``, and scoring the lattice starts costs ``O(n^2 k)`` each, so the
        whole construction takes about a second at a few hundred runs and
        several seconds at a few thousand.
    seed : int or numpy.random.Generator, optional
        Reproducible construction and run order.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    ClassicalDesign
        ``kind="uniform"``. No run is a centre point.

    Examples
    --------
    >>> d = uniform_design({"T": (300.0, 400.0), "P": (1.0, 5.0)}, 12, levels=4, seed=0)
    >>> sorted({r["T"] for r in d.rows})
    [312.5, 337.5, 362.5, 387.5]
    """
    seed = normalize_seed(seed)
    names, lbs, ubs = _validate_factors(factors)
    n = _count("n", n, minimum=2)
    q = n if levels is None else _count("levels", levels, minimum=2)
    if n_iter is not None:
        n_iter = _count("n_iter", n_iter, minimum=0)
    if n % q != 0:
        raise ValueError(
            f"levels must divide n so each level is used equally often; {q} does not divide {n}"
        )
    key = _resolve_discrepancy(discrepancy)
    unit = _uniform_unit(len(names), n, q, key, seed, n_iter)
    values = lbs + unit * (ubs - lbs)
    return _finalize("uniform", names, lbs, ubs, values, is_center=[False] * n, seed=seed)


__all__ = [
    "design_discrepancy",
    "maxpro_criterion",
    "maxpro_design",
    "quasi_random_design",
    "space_filling_metrics",
    "uniform_design",
]
