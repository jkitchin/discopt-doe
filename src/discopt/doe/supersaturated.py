"""Two-level supersaturated screening designs (fewer runs than factors).

A supersaturated design has ``n`` runs for ``k >= n`` two-level factors, so
its main-effect columns cannot all be orthogonal. The classic way to choose
one is **E(s^2)-optimality** (Booth & Cox 1962): with the coded matrix
``X`` (entries +/-1, ``n x k``) and ``s_ij = x_i' x_j``, minimize

    E(s^2) = sum_{i<j} s_ij^2 / C(k, 2)

over designs whose columns are balanced (``n/2`` runs at each level), so the
columns are as close to orthogonal as possible on average.

:func:`supersaturated_design` builds one in two stages:

1. **Warm start (Lin 1993).** Take a Hadamard matrix of order ``2n``, keep
   the ``n`` rows where one "branching" column is +1, and drop that column.
   The Hadamard matrix must be nonregular (here a cyclic Plackett-Burman
   design of 12, 20 or 24 runs). This gives ``2n - 2`` balanced columns in
   ``n`` runs. When ``k`` is at most that, the first ``k`` columns are the
   starting design.
   Otherwise the start is random and balanced.
2. **Balanced coordinate exchange.** For each column in turn, try every swap
   of a +1 entry with a -1 entry (which keeps the column balanced) and apply
   the swap that lowers ``sum s_ij^2`` most. Change in ``s_cj`` from swapping
   rows ``a`` (+1 -> -1) and ``b`` (-1 -> +1) of column ``c`` is
   ``2 (x_bj - x_aj)``, so every swap is scored in one vectorized step.
   Repeat until no swap helps; keep the best of several random restarts.

:func:`supersaturated_metrics` reports E(s^2), ``max |s_ij|``, and the
lower bound for balanced designs (Nguyen 1996; Tang & Wu 1997),

    E(s^2) >= n^2 (k - n + 1) / ((k - 1)(n - 1)),

so ``efficiency = bound / E(s^2)`` (1.0 means provably E(s^2)-optimal).

Analysis note: least squares cannot fit all ``k`` main effects from ``n < k
+ 1`` runs. Analyse with a sparsity-assuming method (forward selection, the
Lasso, or the Dantzig selector) and confirm the factors that look active
with a small follow-up design.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from discopt.doe.screening import FactorialDesign
from discopt.doe.screening_designs import (
    _PB_GENERATORS,
    _pb_matrix,
    _two_level_factors,
    _two_level_from_matrix,
)


@dataclass(frozen=True)
class SupersaturatedMetrics:
    """Quality of a two-level supersaturated design.

    Attributes
    ----------
    n_runs, n_factors : int
    e_s2 : float
        Mean of ``s_ij^2`` over all column pairs.
    max_abs_s : int
        Largest ``|s_ij|``; ``n_runs`` means two columns are fully aliased.
    lower_bound : float
        E(s^2) lower bound for balanced designs with this ``n`` and ``k``.
    efficiency : float
        ``lower_bound / e_s2`` (1.0 if ``e_s2`` is 0).
    balanced : bool
        Whether every column has equal numbers of +1 and -1.
    """

    n_runs: int
    n_factors: int
    e_s2: float
    max_abs_s: int
    lower_bound: float
    efficiency: float
    balanced: bool


def supersaturated_design(
    factors: Mapping[str, tuple[object, object]],
    n_runs: int,
    *,
    restarts: int = 20,
    max_sweeps: int = 100,
    seed: int | None = None,
) -> FactorialDesign:
    """Build a randomized E(s^2)-optimal two-level supersaturated design.

    Parameters
    ----------
    factors : mapping name -> (low, high)
        Two levels per factor, numeric or categorical.
    n_runs : int
        Number of runs: even, at least 4, and at most ``len(factors)``.
    restarts : int, default 20
        Random restarts of the exchange (the Lin warm start, when available,
        is always tried in addition).
    max_sweeps : int, default 100
        Cap on passes over all columns per restart.
    seed : int, optional
        Seed for the restarts and the run-order randomization.

    Returns
    -------
    FactorialDesign
        Works with :func:`~discopt.doe.effects_estimates`, but see the module
        notes: use a sparsity-assuming analysis, not full least squares.
    """
    names, lows, highs, _ = _two_level_factors(factors, 0)
    X = supersaturated_matrix(
        n_runs, len(names), restarts=restarts, max_sweeps=max_sweeps, seed=seed
    )
    return _two_level_from_matrix(names, lows, highs, X, 0, 1, seed)


def supersaturated_matrix(
    n_runs: int,
    n_factors: int,
    *,
    restarts: int = 20,
    max_sweeps: int = 100,
    seed: int | None = None,
) -> np.ndarray:
    """Coded ``n_runs x n_factors`` (+/-1) E(s^2)-optimal balanced matrix."""
    n, k = n_runs, n_factors
    if n < 4 or n % 2:
        raise ValueError(f"n_runs must be even and >= 4, got {n}")
    if k < n:
        raise ValueError(
            f"a supersaturated design needs n_factors >= n_runs ({n}), got {k}; "
            "use plackett_burman_design for fewer factors"
        )
    if restarts < 0 or max_sweeps < 1:
        raise ValueError("restarts must be >= 0 and max_sweeps >= 1")

    rng = np.random.default_rng(seed)
    starts: list[np.ndarray] = []
    lin = _lin_half_fraction(n)
    if lin is not None and k <= lin.shape[1]:
        starts.append(lin[:, :k].copy())
    starts += [_random_balanced(n, k, rng) for _ in range(restarts)]
    if not starts:
        starts.append(_random_balanced(n, k, rng))

    best, best_key = None, None
    for X0 in starts:
        X = _exchange(X0, max_sweeps)
        S = X.T @ X
        np.fill_diagonal(S, 0)
        max_s = int(np.abs(S).max())
        key = (max_s == n, float((S**2).sum()), max_s)  # never prefer full aliasing
        if best_key is None or key < best_key:
            best, best_key = X, key
    assert best is not None
    if best_key is not None and best_key[0]:
        raise ValueError(
            f"could not avoid fully aliased columns with {k} factors in {n} runs; "
            "add runs or drop factors"
        )
    return best


def supersaturated_metrics(design: Any) -> SupersaturatedMetrics:
    """E(s^2), max |s_ij| and efficiency of a design or a coded +/-1 matrix."""
    if isinstance(design, FactorialDesign):
        X = np.array(
            [
                [1 if r[f] == hi else -1 for f, hi in zip(design.factors, design.high)]
                for r in design.rows
                if not r.get("is_center", False)
            ]
        )
    else:
        X = np.asarray(design)
    n, k = X.shape
    if k < 2:
        raise ValueError("need at least two columns")
    S = X.T @ X
    iu = np.triu_indices(k, 1)
    s = S[iu]
    e_s2 = float((s**2).mean())
    bound = n**2 * (k - n + 1) / ((k - 1) * (n - 1)) if k >= n else 0.0
    return SupersaturatedMetrics(
        n_runs=n,
        n_factors=k,
        e_s2=e_s2,
        max_abs_s=int(np.abs(s).max()),
        lower_bound=float(bound),
        efficiency=1.0 if e_s2 == 0 else float(bound / e_s2),
        balanced=bool(np.all(X.sum(axis=0) == 0)),
    )


# --------------------------------------------------------------------------
# internals


def _lin_half_fraction(n: int) -> np.ndarray | None:
    """Lin (1993): rows of a nonregular 2n-run Plackett-Burman design where
    column 0 is +1. Sylvester (power-of-two) matrices are not used: half of a
    regular fraction has fully aliased column pairs."""
    if 2 * n not in _PB_GENERATORS:
        return None
    H = _pb_matrix(2 * n)
    return H[H[:, 0] == 1][:, 1:].astype(int)


def _random_balanced(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    col = np.array([1] * (n // 2) + [-1] * (n // 2))
    return np.column_stack([rng.permutation(col) for _ in range(k)])


def _exchange(X: np.ndarray, max_sweeps: int) -> np.ndarray:
    """Balanced coordinate exchange minimizing sum_{i<j} s_ij^2."""
    X = X.astype(int).copy()
    n, k = X.shape
    for _ in range(max_sweeps):
        improved = False
        for c in range(k):
            others = np.delete(np.arange(k), c)
            D = X[:, others]  # n x (k-1)
            s = X[:, c] @ D  # current s_cj
            plus = np.flatnonzero(X[:, c] == 1)
            minus = np.flatnonzero(X[:, c] == -1)
            # new s for swap (a in plus, b in minus): s + 2 (D[b] - D[a])
            new = s[None, None, :] + 2 * (D[minus][None, :, :] - D[plus][:, None, :])
            gain = (s**2).sum() - (new**2).sum(axis=2)
            a, b = np.unravel_index(np.argmax(gain), gain.shape)
            if gain[a, b] > 0:
                X[plus[a], c], X[minus[b], c] = -1, 1
                improved = True
        if not improved:
            break
    return X


__all__ = [
    "SupersaturatedMetrics",
    "supersaturated_design",
    "supersaturated_matrix",
    "supersaturated_metrics",
]
