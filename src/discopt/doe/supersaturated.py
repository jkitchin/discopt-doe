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

Analysis: least squares cannot fit all ``k`` main effects from ``n < k + 1``
runs. :func:`lasso_screening` fits the Lasso (Tibshirani 1996) along its
regularization path, picks the active set that minimizes AICc (Hurvich & Tsai
1989), BIC or EBIC (Chen & Chen 2008) among sets of at most ``n // 3``
factors, prunes it by backward elimination, and refits the survivors by least
squares to report unshrunken effects. Marley & Woods (2010) found that
screening of this kind works only while about ``n / 3`` or fewer factors are
active. Confirm the factors that look active with a small follow-up design.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, lgamma
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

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
    center_points: int = 0,
    replicates: int = 1,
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
        Number of runs per replicate (before centre points): even, at least 6,
        and at most ``len(factors)``. Also at most ``C(n, n/2) / 2`` factors
        fit in ``n`` runs (10 in 6 runs, 35 in 8) before two must coincide.
    center_points : int, default 0
        Centre runs added per replicate (needs a numeric factor), as for
        :func:`~discopt.doe.plackett_burman_design`. They give a pure-error
        estimate and a curvature check without changing the main-effect columns.
    replicates : int, default 1
        Number of replications of the whole design.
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
    names, lows, highs, _ = _two_level_factors(factors, center_points)
    X = supersaturated_matrix(
        n_runs, len(names), restarts=restarts, max_sweeps=max_sweeps, seed=seed
    )
    return _two_level_from_matrix(names, lows, highs, X, center_points, replicates, seed)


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
    if n < 6 or n % 2:
        # 4 runs hold only 3 distinct balanced columns, fewer than the 4 factors a
        # supersaturated design would need, so 6 is the smallest that works.
        raise ValueError(f"n_runs must be even and >= 6, got {n}")
    if k < n:
        raise ValueError(
            f"a supersaturated design needs n_factors >= n_runs ({n}), got {k}; "
            "use plackett_burman_design for fewer factors"
        )
    distinct = comb(n, n // 2) // 2  # balanced columns, counting x and -x once
    if k > distinct:
        raise ValueError(
            f"{n} runs hold at most {distinct} distinct balanced factor columns, so "
            f"{k} factors would leave some fully aliased; use more runs"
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
    """E(s^2), max |s_ij| and efficiency of a design or a coded +/-1 matrix.

    For a design object, centre runs and replicates after the first are left
    out: the metrics describe one copy of the two-level design.
    """
    if isinstance(design, FactorialDesign):
        X = np.array(
            [
                [1 if r[f] == hi else -1 for f, hi in zip(design.factors, design.high)]
                for r in design.rows
                if not r.get("is_center", False) and not r.get("replicate", 0)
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


@dataclass(frozen=True)
class LassoScreeningResult:
    """Lasso analysis of a supersaturated (or any two-level) screening design.

    Effects are on the usual two-level scale, ``mean(y | HIGH) - mean(y | LOW)``,
    that is twice the coded regression coefficient, as in
    :func:`~discopt.doe.effects_estimates`.

    Attributes
    ----------
    factors : tuple of str
        Factor names, the column order of ``path``.
    alphas : ndarray
        Penalties of the path, decreasing. The path stops once more than
        ``2 * max_active`` factors are in, since larger sets are never chosen.
    path : ndarray, shape (len(alphas), len(factors))
        Lasso effects (shrunken) at each penalty.
    criterion : ndarray
        AICc, BIC or EBIC of the least-squares refit at each penalty; ``nan``
        where the active set was too large to score.
    selection : str
        ``"aicc"``, ``"bic"``, ``"ebic"``, or ``"fixed"`` (a user-given ``alpha``).
    alpha : float
        The chosen penalty.
    active : tuple of str
        Factors kept, largest refit effect first.
    dropped : tuple of str
        Factors the Lasso chose at ``alpha`` that pruning then removed.
    effects : list of dict
        Least-squares refit on ``active``: ``factor``, ``effect``, ``se``,
        ``t``, ``p``, ``df``, ``low``, ``high``, ``lasso_effect``. The ``p``
        values ignore the selection step, so they are optimistic: read them as
        a ranking, not a test.
    intercept : float
        Intercept of the refit (the mean response for a balanced design).
    sigma : float
        Residual standard deviation of the refit (``nan`` with no residual df).
    """

    factors: tuple[str, ...]
    alphas: np.ndarray
    path: np.ndarray
    criterion: np.ndarray
    selection: str
    alpha: float
    active: tuple[str, ...]
    dropped: tuple[str, ...]
    effects: list[dict[str, Any]]
    intercept: float
    sigma: float

    def predict(self, rows: Sequence[Mapping[str, object]]) -> np.ndarray:
        """Predict the response from the refit model (factors as coded here)."""
        levels = {e["factor"]: (e["low"], e["high"]) for e in self.effects}
        X = _coded_matrix(rows, self.active, levels)
        b = np.array([e["effect"] / 2.0 for e in self.effects])
        return self.intercept + (X @ b if len(b) else np.zeros(len(rows)))


def lasso_screening(
    rows: Any,
    response: str,
    factors: Sequence[str] | None = None,
    levels: Mapping[str, tuple[object, object]] | None = None,
    *,
    selection: str = "aicc",
    prune: float | None = 0.01,
    max_active: int | None = None,
    alpha: float | None = None,
    n_alphas: int = 100,
) -> LassoScreeningResult:
    """Pick the active factors of a supersaturated design with the Lasso.

    Three steps:

    1. Fit the Lasso path, minimizing
       ``(1/2n)||y - b0 - X b||^2 + alpha ||b||_1`` on the coded factors for
       log-spaced penalties ``alpha``.
    2. At each penalty, refit the active set by least squares and score it
       with ``selection``. Sets larger than ``max_active`` are not scored. Keep
       the best-scoring set.
    3. With ``prune``, drop the factor with the largest refit p-value while it
       exceeds ``prune``, refitting each time (backward elimination).

    In simulations of 12- and 20-run designs with effects of 2-7 noise SDs,
    the AICc step alone found nearly every active factor but added about one
    to three inert ones per experiment. Pruning at the default 0.01 cut those
    two- to five-fold; the cost was some power once three or more factors
    were active. A stricter level such as
    ``0.05 / k`` (Bonferroni) leaves almost no false positives, but once a real
    factor is missed its effect inflates the residual and real factors start
    to be pruned too. Pass ``prune=None`` when missing a factor is costlier
    than carrying an extra one into the follow-up experiment.

    Parameters
    ----------
    rows : list of dict, or FactorialDesign
        The runs with the measured ``response`` filled in. A design object
        (e.g. from :func:`supersaturated_design`) supplies ``factors`` and
        ``levels`` too.
    response : str
        Key of the measured response in each row.
    factors : sequence of str, optional
        Factors to screen. Defaults to the design's factors, or to every key
        but ``response`` and the bookkeeping columns.
    levels : mapping name -> (low, high), optional
        Orientation of each factor (HIGH codes as +1). Defaults to the design's
        levels, else the sorted min/max of the observed values.
    selection : {"aicc", "bic", "ebic"}, default "aicc"
        Criterion for choosing the penalty: AICc (Hurvich & Tsai 1989), BIC, or
        the extended BIC of Chen & Chen (2008), which also charges for the
        number of candidate sets of each size.
    prune : float or None, default 0.01
        p-value above which a selected factor is dropped in the
        backward-elimination step; ``None`` skips the step.
    max_active : int, optional
        Largest active set considered. Defaults to ``max(1, n // 3)``.
    alpha : float, optional
        Use this penalty instead of choosing one (``prune`` still applies).
    n_alphas : int, default 100
        Penalties on the path, log-spaced down to 1e-3 of the smallest penalty
        that zeroes every effect.

    Returns
    -------
    LassoScreeningResult
    """
    if isinstance(rows, FactorialDesign):
        design = rows
        factors = design.factors if factors is None else factors
        if levels is None:
            levels = dict(zip(design.factors, zip(design.low, design.high)))
        rows = design.rows
    rows = list(rows)
    if not rows:
        raise ValueError("no runs")
    if selection not in ("aicc", "bic", "ebic"):
        raise ValueError(f"selection must be 'aicc', 'bic' or 'ebic', got {selection!r}")
    if prune is not None and not 0 < prune < 1:
        raise ValueError(f"prune must be in (0, 1) or None, got {prune}")
    if factors is None:
        skip = {response, "replicate", "run_order", "is_center", "block"}
        factors = [k for k in rows[0] if k not in skip]
    factors = tuple(factors)
    lv = _resolve_levels(rows, factors, levels)
    X = _coded_matrix(rows, factors, lv)
    y = np.array([float(r[response]) for r in rows])  # type: ignore[arg-type]
    n, k = X.shape
    if max_active is None:
        max_active = max(1, n // 3)
    if max_active < 1:
        raise ValueError(f"max_active must be >= 1, got {max_active}")

    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    alpha_max = float(np.abs(Xc.T @ yc).max()) / n
    if alpha is not None:
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        alphas = np.array([float(alpha)])
    elif alpha_max == 0:
        alphas = np.array([0.0])
    else:
        alphas = alpha_max * np.logspace(0, -3, n_alphas)
    coefs = _lasso_path(Xc, yc, alphas, stop=2 * max_active)
    alphas = alphas[: len(coefs)]

    crit = np.full(len(alphas), np.nan)
    for i, b in enumerate(coefs):
        idx = np.flatnonzero(b)
        if len(idx) <= max_active:
            crit[i] = _information_criterion(X[:, idx], y, selection, k)
    if alpha is not None:
        best, sel = 0, "fixed"
    elif np.all(np.isnan(crit)):
        raise ValueError("no active set on the path is small enough to score")
    else:
        best, sel = int(np.nanargmin(crit)), selection

    chosen = np.flatnonzero(coefs[best])
    idx = _prune(X, y, chosen, prune) if prune is not None else chosen
    effects, intercept, sigma = _refit(X, y, idx)
    for e, j in zip(effects, idx):
        f = factors[j]
        e.update(factor=f, low=lv[f][0], high=lv[f][1], lasso_effect=float(2 * coefs[best][j]))
    effects.sort(key=lambda e: -abs(e["effect"]))
    return LassoScreeningResult(
        factors=factors,
        alphas=alphas,
        path=2 * coefs,
        criterion=crit,
        selection=sel,
        alpha=float(alphas[best]),
        active=tuple(e["factor"] for e in effects),
        dropped=tuple(factors[j] for j in chosen if j not in set(idx.tolist())),
        effects=effects,
        intercept=intercept,
        sigma=sigma,
    )


# --------------------------------------------------------------------------
# internals


def _resolve_levels(
    rows: list[Mapping[str, object]],
    factors: Sequence[str],
    levels: Mapping[str, tuple[object, object]] | None,
) -> dict[str, tuple[object, object]]:
    out: dict[str, tuple[object, object]] = {}
    for f in factors:
        if levels and f in levels:
            out[f] = levels[f]
            continue
        vals: list[Any] = []
        for r in rows:
            if r[f] not in vals:
                vals.append(r[f])
        if len(vals) < 2:
            raise ValueError(f"factor {f!r} takes a single value; it cannot be screened")
        try:
            vals = sorted(vals)
        except TypeError:
            pass
        out[f] = (vals[0], vals[-1])
    return out


def _coded_matrix(
    rows: Sequence[Mapping[str, object]],
    factors: Sequence[str],
    levels: Mapping[str, tuple[object, object]],
) -> np.ndarray:
    """+1 at HIGH, -1 at LOW, linear in between for numeric factors."""
    X = np.zeros((len(rows), len(factors)))
    for j, f in enumerate(factors):
        lo, hi = levels[f]
        for i, r in enumerate(rows):
            v = r[f]
            if v == hi:
                X[i, j] = 1.0
            elif v == lo:
                X[i, j] = -1.0
            elif all(isinstance(u, (int, float)) and not isinstance(u, bool) for u in (v, lo, hi)):
                X[i, j] = 2.0 * (float(v) - float(lo)) / (float(hi) - float(lo)) - 1.0  # type: ignore[arg-type]
            else:
                raise ValueError(f"factor {f!r}: value {v!r} is neither level {lo!r} nor {hi!r}")
    return X


def _lasso_path(
    Xc: np.ndarray,
    yc: np.ndarray,
    alphas: np.ndarray,
    *,
    stop: int | None = None,
    tol: float = 1e-9,
    max_iter: int = 10_000,
) -> np.ndarray:
    """Coordinate descent for (1/2n)||yc - Xc b||^2 + alpha ||b||_1, warm-started.

    Works on the Gram matrix (``k x k``), so each update is O(k). Stops early,
    returning the rows computed so far, once more than ``stop`` coefficients
    are nonzero: the near-saturated end of the path is slow and never chosen.
    """
    n, k = Xc.shape
    G = Xc.T @ Xc / n
    d = np.diag(G).copy()
    g = Xc.T @ yc / n  # correlation of each column with the current residual
    b = np.zeros(k)
    out = np.zeros((len(alphas), k))
    scale = max(float(np.abs(g).max()), 1e-300)
    for i, a in enumerate(alphas):
        for _ in range(max_iter):
            delta = 0.0
            for j in range(k):
                if d[j] == 0:
                    continue
                rho = g[j] + d[j] * b[j]
                new = (rho - a if rho > a else (rho + a if rho < -a else 0.0)) / d[j]
                step = new - b[j]
                if step != 0.0:
                    g -= G[:, j] * step
                    b[j] = new
                    delta = max(delta, abs(step))
            if delta <= tol * scale:
                break
        out[i] = b
        if stop is not None and np.count_nonzero(b) > stop:
            return out[: i + 1]
    return out


def _information_criterion(Xa: np.ndarray, y: np.ndarray, kind: str, k: int) -> float:
    n = len(y)
    m = Xa.shape[1]
    p = m + 1  # + intercept
    if n - p - 2 < 1:
        return np.nan
    A = np.column_stack([np.ones(n), Xa])
    resid = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    rss = float(resid @ resid)
    if rss <= 1e-12 * max(float(((y - y.mean()) ** 2).sum()), 1e-300):
        return np.nan  # an exact fit says nothing about which set is right
    fit = n * np.log(rss / n)
    if kind == "aicc":
        return fit + n * (n + p) / (n - p - 2)
    bic = fit + p * np.log(n)
    if kind == "bic":
        return bic
    return bic + 2.0 * (lgamma(k + 1) - lgamma(m + 1) - lgamma(k - m + 1))  # EBIC, gamma = 1


def _prune(X: np.ndarray, y: np.ndarray, idx: np.ndarray, level: float) -> np.ndarray:
    """Backward elimination: drop the largest refit p-value while it exceeds level."""
    keep = list(idx)
    while keep:
        effects, _, _ = _refit(X, y, np.array(keep))
        p = np.array([e["p"] for e in effects])
        if not np.all(np.isfinite(p)):
            break  # no residual df to judge by
        worst = int(np.argmax(p))
        if p[worst] <= level:
            break
        keep.pop(worst)
    return np.array(keep, dtype=int)


def _refit(
    X: np.ndarray, y: np.ndarray, idx: np.ndarray
) -> tuple[list[dict[str, Any]], float, float]:
    n = len(y)
    A = np.column_stack([np.ones(n), X[:, idx]])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    df = n - A.shape[1]
    sigma = float(np.sqrt(resid @ resid / df)) if df > 0 else float("nan")
    cov = sigma**2 * np.linalg.pinv(A.T @ A) if df > 0 else None
    effects = []
    for m in range(len(idx)):
        eff = 2.0 * float(coef[m + 1])
        se = 2.0 * float(np.sqrt(cov[m + 1, m + 1])) if cov is not None else float("nan")
        t = eff / se if se and np.isfinite(se) and se > 0 else float("nan")
        p = float(2 * stats.t.sf(abs(t), df)) if np.isfinite(t) else float("nan")
        effects.append({"effect": eff, "se": se, "t": t, "p": p, "df": df})
    return effects, float(coef[0]), sigma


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
    "LassoScreeningResult",
    "SupersaturatedMetrics",
    "lasso_screening",
    "supersaturated_design",
    "supersaturated_matrix",
    "supersaturated_metrics",
]
