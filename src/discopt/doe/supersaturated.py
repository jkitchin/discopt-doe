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
   The Hadamard matrix must be nonregular: a cyclic Plackett-Burman design
   of 12, 20 or 24 runs, or a Paley-I matrix of order ``2n`` (``2n - 1`` a
   prime or 27), which covers about half the even ``n`` up to 100 (6, 10,
   12, 14, 16, 22, 24, 30, 34, 36, ...) but not 8, 18 or 20. This gives
   ``2n - 2`` balanced columns in ``n`` runs. When ``k`` is at most that, the
   first ``k`` columns are the starting design.
   Otherwise the start is random and balanced.
2. **Balanced coordinate exchange**, the columnwise-pairwise moves of Li &
   Wu (1997). For each column in turn, try every swap of a +1 entry with a -1
   entry (which keeps the column balanced) and apply the swap that lowers
   ``sum s_ij^2`` most, a fully aliased pair (``|s_ij| = n``) counting as
   worse than any other. Change in ``s_cj`` from swapping rows ``a``
   (+1 -> -1) and ``b`` (-1 -> +1) of column ``c`` is ``2 (x_bj - x_aj)``, so
   every swap is scored in one vectorized step. Repeat until no swap helps;
   keep the best of several random restarts. Near the ``C(n, n/2) / 2``
   limit on distinct columns, where this can still leave an aliased pair, the
   design is instead chosen column by column from all distinct balanced
   columns.

:func:`supersaturated_metrics` reports E(s^2), ``max |s_ij|``, and a lower
bound for balanced designs: that of Nguyen (1996) and Tang & Wu (1997),

    E(s^2) >= n^2 (k - n + 1) / ((k - 1)(n - 1)),

with ``sum s_ij^2`` rounded up to a value it can take (each ``s_ij`` is
0 mod 4 when ``n`` is, and 2 mod 4 otherwise, so ``E(s^2) >= 4`` when ``n``
is 2 mod 4; Bulutoglu & Cheng 2004). ``efficiency = bound / E(s^2)``: 1.0
proves the design E(s^2)-optimal, but the bound is not always attainable, so
a value below 1 does not prove a better design exists (for 8 factors in 8
runs the best possible is 0.75).

Analysis: least squares cannot fit all ``k`` main effects from ``n < k + 1``
runs. :func:`lasso_screening` fits the Lasso (Tibshirani 1996) along its
regularization path, picks the active set that minimizes AICc (Hurvich & Tsai
1989), BIC or EBIC (Chen & Chen 2008) among sets of at most ``n // 3``
factors, prunes it by backward elimination, and refits the survivors by least
squares to report unshrunken effects. Marley & Woods (2010) found that
screening of this kind works only while about ``n / 3`` or fewer factors are
active; our own simulations (the *Supersaturated Designs* notebook) suggest
sizing the design for about ``n / 4``. Confirm the factors that look active
with a small follow-up design.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import ceil, comb, lgamma
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from discopt.doe._seed import SeedLike, normalize_seed
from discopt.doe.screening import FactorialDesign
from discopt.doe.screening_designs import (
    _PB_GENERATORS,
    _is_prime,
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
        E(s^2) lower bound for balanced designs with this ``n`` and ``k``
        (Nguyen / Tang & Wu, rounded up to a value ``sum s^2`` can take). Not
        always attainable.
    efficiency : float
        ``lower_bound / e_s2`` (1.0 if ``e_s2`` is 0). 1.0 proves optimality;
        below 1 the design may still be optimal.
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
    seed: SeedLike = None,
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
    seed : int or numpy.random.Generator, optional
        Seed for the restarts and the run-order randomization.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    FactorialDesign
        Works with :func:`~discopt.doe.effects_estimates`, but see the module
        notes: use a sparsity-assuming analysis, not full least squares.
    """
    seed = normalize_seed(seed)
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
    seed: SeedLike = None,
) -> np.ndarray:
    """Coded ``n_runs x n_factors`` (+/-1) E(s^2)-optimal balanced matrix.

    ``seed`` is as in :func:`supersaturated_design`: an integer, or a
    ``numpy.random.Generator`` from which one integer is drawn. Must be
    non-negative.
    """
    seed = normalize_seed(seed)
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
    if best_key is not None and best_key[0] and distinct <= _MAX_CANDIDATE_COLUMNS:
        best = _column_exchange(n, k, rng, max_sweeps)
        S = best.T @ best
        np.fill_diagonal(S, 0)
        best_key = (int(np.abs(S).max()) == n, 0.0, 0)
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
    bound = _e_s2_lower_bound(n, k)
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
        AICc, BIC or EBIC of the least-squares refit of the active set at each
        penalty; ``nan`` where the set was too large to score. The subset
        search may choose a set that is not on the path, so its score can be
        lower than every entry here.
    selection : str
        ``"aicc"``, ``"bic"``, ``"ebic"``, or ``"fixed"`` (a user-given ``alpha``).
    alpha : float
        The penalty at which ``lasso_effect`` is read: the first on the path
        whose active set holds every selected factor, else the best-scoring
        one on the path.
    active : tuple of str
        Factors kept, largest refit effect first.
    dropped : tuple of str
        Factors selected in step 2 that pruning then removed.
    effects : list of dict
        Least-squares refit on ``active``: ``factor``, ``effect``, ``se``,
        ``t``, ``p``, ``df``, ``low``, ``high``, ``lasso_effect``. The ``p``
        values ignore the selection step, so they are optimistic: read them as
        a ranking, not a test. ``lasso_effect`` is the shrunken effect at
        ``alpha``; a factor that has only just entered there shows a value
        near zero, however large its refit ``effect``.
    intercept : float
        Intercept of the refit (the mean response for a balanced design).
    sigma : float
        Residual standard deviation of the refit (``nan`` with no residual df).
    prune : float or None
        The pruning level used (``None``: no pruning).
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
    prune: float | None = None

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
    prune: float | str | None = "auto",
    max_active: int | None = None,
    alpha: float | None = None,
    n_alphas: int = 100,
    search: str = "subsets",
) -> LassoScreeningResult:
    """Pick the active factors of a supersaturated design with the Lasso.

    Three steps:

    1. Fit the Lasso path, minimizing
       ``(1/2n)||y - b0 - X b||^2 + alpha ||b||_1`` on the coded factors for
       log-spaced penalties ``alpha``.
    2. Score candidate sets of at most ``max_active`` factors with
       ``selection``, each refit by least squares, and keep the best. With
       ``search="subsets"`` (the default) the candidates are every such set of
       factors, when there are at most 20 000 of them (6195 for 20 factors and
       ``max_active=4``); otherwise every such set drawn from the factors in
       the order they enter the path, as many as fit in that budget. With
       ``search="path"`` they are only the active sets along the path.
    3. With ``prune``, drop the factor with the largest refit p-value while it
       exceeds ``prune``, refitting each time (backward elimination).

    The subset search matters because the columns of a supersaturated design
    are correlated, so the Lasso path is not sign-consistent: an inert factor
    correlated with several active ones can enter first, and the true set may
    never appear on the path at a size that can be scored. Then the path alone
    misses real factors however large their effects.

    Searching many sets also finds chance fits, and their refit p-values are
    optimistic, so the subset search prunes at a Bonferroni level, ``0.01 / k``
    by default (``prune="auto"``; it is 0.01 for ``search="path"`` and a fixed
    ``alpha``). Simulations with effects of 4-7 noise SDs, the package's 12-run
    22-factor and 16-run 30-factor designs, 150-200 experiments each:

    ============  ==========================  ==========================
    active         12 runs: power / false+     16 runs: power / false+
    ============  ==========================  ==========================
    0 (noise)      -- / 0.07 (4% report any)   -- / 0.04 (3% report any)
    1              0.99 / 0.05                 --
    2              0.97 / 0.01                 1.00 / 0.04
    3              0.88 / 0.01                 --
    4              0.63 / 0.00                 0.94 / 0.01
    5              --                          0.81 / 0.00
    ============  ==========================  ==========================

    "false+" is inert factors reported per experiment. The old default (the
    path, pruned at 0.01) did worse on both counts: under pure noise it
    reported something in 34% (12 runs) and 51% (16 runs) of experiments, and
    its power with 4 active factors was 0.47 and 0.81. Pruning at ``0.05 / k``
    finds a few more factors at ``n / 3`` active (0.92 at 4 in 12 runs) but
    reports something under pure noise in 26% (12 runs) and 9% (16 runs) of
    experiments. Pass ``prune=None`` when missing a factor is costlier than
    carrying an extra one into the follow-up experiment.

    In 6 runs AICc's small-sample penalty is so steep (54 for two factors
    against 24 for one) that it almost never chooses two factors: expect to
    find one. ``selection="bic"`` is less strict there.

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
    prune : float, "auto" or None, default "auto"
        p-value above which a selected factor is dropped in the
        backward-elimination step; ``"auto"`` is ``0.01 / k`` with the subset
        search and 0.01 otherwise; ``None`` skips the step. The factors it
        removes are in ``dropped``. When it removes every selected factor a
        ``UserWarning`` says so: an empty ``active`` with a non-empty
        ``dropped`` means a model was selected and then pruned away, not that
        nothing is active. Under pure noise that is the usual outcome too, so
        the warning is a prompt to look, not a sign of a real effect.
    max_active : int, optional
        Largest active set considered. Defaults to ``max(1, n // 3)``. With
        more active factors than this, no allowed set fits and the selection
        can return none at all. When the selected set is empty or at the cap,
        the selection is repeated with the largest cap the runs allow (and
        the same pruning), and a ``UserWarning`` says when that finds a
        better, larger model. That cap is ``n - 4`` (AICc needs a residual):
        with about that many factors active (8 of 11 in a 12-run
        Plackett-Burman design) no model the runs can score fits, and the
        result can be empty with nothing dropped and no warning. An empty
        result never proves that nothing is active.
    alpha : float, optional
        Use this penalty instead of choosing one (``prune`` still applies).
    n_alphas : int, default 100
        Penalties on the path, log-spaced down to 1e-3 of the smallest penalty
        that zeroes every effect.
    search : {"subsets", "path"}, default "subsets"
        Which candidate sets step 2 scores (see above).

    A noiseless response (a deterministic simulator) is handled: a set that
    fits exactly scores best, and the smallest such set is chosen.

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
    if search not in ("subsets", "path"):
        raise ValueError(f"search must be 'subsets' or 'path', got {search!r}")
    if isinstance(prune, str) and prune != "auto":
        raise ValueError(f"prune must be a number in (0, 1), 'auto' or None, got {prune!r}")
    if prune is not None and not isinstance(prune, str) and not 0 < prune < 1:
        raise ValueError(f"prune must be in (0, 1), 'auto' or None, got {prune}")
    if factors is None:
        skip = {response, "replicate", "run_order", "is_center", "block"}
        factors = [k for k in rows[0] if k not in skip]
    factors = tuple(factors)
    lv = _resolve_levels(rows, factors, levels)
    X = _coded_matrix(rows, factors, lv)
    y = np.array([_response_value(r, response, i) for i, r in enumerate(rows)])
    n, k = X.shape
    if max_active is None:
        max_active = max(1, n // 3)
    if max_active < 1:
        raise ValueError(f"max_active must be >= 1, got {max_active}")
    if alpha is None and n < max_active + 4:
        # AICc needs n - p - 2 >= 1 with p = max_active + 1 (intercept).
        raise ValueError(
            f"need at least {max_active + 4} runs with a response to screen up to "
            f"{max_active} active factor(s), got {n}"
            + ("" if max_active == 1 else "; fill in more runs or lower max_active")
        )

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
        chosen = np.flatnonzero(coefs[0])
        if len(chosen) > n - 2:
            raise ValueError(
                f"alpha={alpha} keeps {len(chosen)} factors, more than the {n - 2} that "
                f"{n} runs can estimate with a residual; use a larger alpha"
            )
    elif np.all(np.isnan(crit)):
        raise ValueError("no active set on the path is small enough to score")
    else:
        best, sel = int(np.nanargmin(crit)), selection
        chosen = np.flatnonzero(coefs[best])
        if search == "subsets":
            chosen = _best_subset(X, y, coefs, max_active, selection, k, chosen, crit[best])
            # Report the Lasso effects at the first penalty whose active set
            # holds the chosen factors, if there is one.
            for i, b in enumerate(coefs):
                if np.all(b[chosen] != 0):
                    best = i
                    break

    if prune == "auto":
        prune = 0.01 / k if search == "subsets" and alpha is None else 0.01
    if alpha is None and len(chosen) in (0, max_active):
        _warn_if_cap_hides_a_better_model(
            rows, response, factors, lv, selection, prune, search, n_alphas, n, k, max_active
        )
    idx = _prune(X, y, chosen, prune) if prune is not None else chosen
    if len(chosen) and not len(idx):
        import warnings

        warnings.warn(
            f"{selection} selected {len(chosen)} factor(s) "
            f"({', '.join(factors[j] for j in chosen)}) and pruning at p > {prune:.3g} "
            "removed all of them, so none is reported. An empty result is not evidence "
            "that nothing is active; rerun with prune=None to see the selected model, "
            "and confirm with more runs. (Under pure noise this is also the usual "
            "outcome.)",
            UserWarning,
            stacklevel=2,
        )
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
        prune=None if prune is None else float(prune),
    )


# --------------------------------------------------------------------------
# internals


def _warn_if_cap_hides_a_better_model(
    rows: Sequence[Mapping[str, object]],
    response: str,
    factors: Sequence[str],
    lv: Mapping[str, tuple[object, object]],
    selection: str,
    prune: float | None,
    search: str,
    n_alphas: int,
    n: int,
    k: int,
    max_active: int,
) -> None:
    """Warn when a model larger than ``max_active`` scores better.

    The selected model is empty or at the cap. With more active factors than
    the cap, no set of at most ``max_active`` factors fits, and the criterion
    may then prefer the empty model: the screen reports nothing although the
    response varies far more than the noise. Re-run the selection with the
    largest cap the runs allow (AICc needs ``n - p - 2 >= 1``) and the same
    pruning, and warn when that keeps more factors than ``max_active``. The
    pruning keeps chance fits found by the wider search from triggering it.
    """
    import warnings

    wider = min(k, n - 4)
    if wider <= max_active:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        probe = lasso_screening(
            rows,
            response,
            factors,
            lv,
            selection=selection,
            prune=prune,
            max_active=wider,
            n_alphas=n_alphas,
            search=search,
        )
    if len(probe.active) > max_active:
        warnings.warn(
            f"the selection allowed at most max_active={max_active} factors; with the "
            f"cap lifted, {selection} prefers a model with {len(probe.active)} factors "
            f"({', '.join(probe.active)}; residual SD {probe.sigma:.3g}). More factors "
            f"than the cap appear to be active: rerun with max_active={len(probe.active)} "
            "or larger.",
            UserWarning,
            stacklevel=3,
        )


def _e_s2_lower_bound(n: int, k: int) -> float:
    """Lower bound on E(s^2) for ``k`` balanced columns in ``n`` runs.

    Starts from the Nguyen (1996) / Tang & Wu (1997) bound, from
    ``tr((X X')^2) >= (nk)^2 / (n - 1)``, and rounds the total ``sum s_ij^2`` up
    to a value it can take: for balanced columns every ``s_ij`` is 0 mod 4 when
    ``n`` is 0 mod 4 (so each ``s^2`` is a multiple of 16), and 2 mod 4 when
    ``n`` is 2 mod 4 (so each ``s^2`` is 4 mod 32, and ``E(s^2) >= 4``). This
    is the integrality argument of Bulutoglu & Cheng (2004) in its simplest
    form; their sharper bounds are not used, so the bound is not always
    attainable.
    """
    if k < 2:
        return 0.0
    pairs = k * (k - 1) // 2
    total = pairs * max(0.0, n**2 * (k - n + 1) / ((k - 1) * (n - 1)))
    eps = 1e-9 * max(total, 1.0)
    if n % 4 == 0:
        total = 16 * ceil(total / 16 - eps)
    elif n % 4 == 2:
        total = 4 * pairs + 32 * max(0, ceil((total - 4 * pairs) / 32 - eps))
    return float(total) / pairs


def _response_value(row: Mapping[str, object], response: str, i: int) -> float:
    v = row.get(response)
    try:
        y = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        y = float("nan")
    if not np.isfinite(y):
        raise ValueError(
            f"run {i + 1} has no numeric {response!r} ({v!r}); screen only the completed runs"
        )
    return y


def _best_subset(
    X: np.ndarray,
    y: np.ndarray,
    coefs: np.ndarray,
    max_active: int,
    selection: str,
    k: int,
    chosen: np.ndarray,
    score: float,
) -> np.ndarray:
    """Best-scoring set of at most ``max_active`` factors.

    Every factor is a candidate when all the sets fit in ``_MAX_SUBSETS``;
    otherwise the candidates are the factors in the order they enter the
    path, as many as the budget allows."""

    def n_sets(size: int) -> int:
        return sum(comb(size, m) for m in range(1, max_active + 1))

    if n_sets(X.shape[1]) <= _MAX_SUBSETS:
        pool = list(range(X.shape[1]))
    else:
        pool = []
        for b in coefs:
            for j in np.flatnonzero(b):
                if j not in pool:
                    if n_sets(len(pool) + 1) > _MAX_SUBSETS:
                        break
                    pool.append(int(j))
    best, best_score = np.sort(chosen), score
    for m in range(1, min(max_active, len(pool)) + 1):
        for subset in combinations(sorted(pool), m):
            idx = np.array(subset)
            sc = _information_criterion(X[:, idx], y, selection, k)
            if sc < best_score - 1e-9 * abs(best_score):
                best, best_score = idx, sc
    return best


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


_MAX_CANDIDATE_COLUMNS = 30_000  # enumerate distinct balanced columns up to this many
_EXACT_FIT = 1e-12  # RSS below this fraction of the total SS counts as an exact fit
_MAX_SUBSETS = 20_000  # most candidate sets the subset search scores


def _information_criterion(Xa: np.ndarray, y: np.ndarray, kind: str, k: int) -> float:
    n = len(y)
    m = Xa.shape[1]
    p = m + 1  # + intercept
    if n - p - 2 < 1:
        return np.nan
    A = np.column_stack([np.ones(n), Xa])
    resid = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    rss = float(resid @ resid)
    # Floor the RSS so that an exact (noiseless) fit scores as very good but
    # finite: among exact fits the penalty then prefers the smallest set.
    sst = float(((y - y.mean()) ** 2).sum())
    rss = max(rss, _EXACT_FIT * sst, 1e-300)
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
        if cov is not None and se == 0:  # exact fit
            t = float("inf") if eff else float("nan")
        else:
            t = eff / se if np.isfinite(se) and se > 0 else float("nan")
        p = float(2 * stats.t.sf(abs(t), df)) if np.isfinite(t) else float("nan")
        effects.append({"effect": eff, "se": se, "t": t, "p": p, "df": df})
    return effects, float(coef[0]), sigma


def _lin_half_fraction(n: int) -> np.ndarray | None:
    """Lin (1993): the rows of a nonregular 2n-run Hadamard design where one
    column is +1, without that column. Uses the cyclic Plackett-Burman
    generators (12, 20, 24 runs), else a Paley-I Hadamard matrix of order
    q + 1 = 2n (q = 2n - 1 a prime or 27; q is 3 mod 4 for every even n).
    Sylvester (power-of-two) matrices are not used: half of a regular
    fraction has fully aliased column pairs."""
    if 2 * n in _PB_GENERATORS:
        H = _pb_matrix(2 * n)
    else:
        H = _paley_design(2 * n - 1)
        if H is None:
            return None
    return H[H[:, 0] == 1][:, 1:].astype(int)


def _paley_design(q: int) -> np.ndarray | None:
    """``(q+1) x q`` balanced orthogonal two-level design from the Paley-I
    Hadamard matrix of order ``q + 1`` (Jacobsthal matrix of GF(q))."""
    if q % 4 != 3:
        return None
    if _is_prime(q):

        def diff_is_square(a: int, b: int) -> int:
            d = (a - b) % q
            return 0 if d == 0 else (1 if d in squares else -1)

        squares = {(i * i) % q for i in range(1, q)}
    elif q == 27:
        # GF(27) = GF(3)[x] / (x^3 + 2x + 1); element e <-> base-3 digits of e.
        def to_poly(e: int) -> tuple[int, int, int]:
            return (e % 3, e // 3 % 3, e // 9)

        def mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, int, int]:
            c = [0] * 5
            for i, ai in enumerate(a):
                for j, bj in enumerate(b):
                    c[i + j] += ai * bj
            for d in (4, 3):  # x^3 = x + 2 (mod 3)
                c[d - 2] += c[d]
                c[d - 3] += 2 * c[d]
                c[d] = 0
            return (c[0] % 3, c[1] % 3, c[2] % 3)

        sq27 = {mul(to_poly(e), to_poly(e)) for e in range(1, 27)}

        def diff_is_square(a: int, b: int) -> int:
            pa, pb = to_poly(a), to_poly(b)
            d = tuple((x - y) % 3 for x, y in zip(pa, pb))
            return 0 if d == (0, 0, 0) else (1 if d in sq27 else -1)

    else:
        return None
    Q = np.array([[diff_is_square(a, b) for b in range(q)] for a in range(q)])
    N = q + 1
    H = np.eye(N, dtype=int)
    H[0, 1:] += 1
    H[1:, 0] -= 1
    H[1:, 1:] += Q
    H[1:] *= -1  # make column 0 all +1
    return H[:, 1:]


def _column_exchange(n: int, k: int, rng: np.random.Generator, max_sweeps: int) -> np.ndarray:
    """Choose ``k`` distinct balanced columns minimizing sum s^2 by swapping
    one chosen column for an unused one at a time. Distinct columns (``x`` and
    ``-x`` counted once) are never fully aliased, so this works up to the
    C(n, n/2)/2 limit, where the coordinate exchange can get stuck."""
    cand = []
    for ones in combinations(range(1, n), n // 2 - 1):  # row 0 is always +1
        c = -np.ones(n, dtype=int)
        c[0] = 1
        c[list(ones)] = 1
        cand.append(c)
    C = np.array(cand).T  # n x M
    M = C.shape[1]
    chosen = list(rng.choice(M, size=k, replace=False))
    for _ in range(max_sweeps):
        improved = False
        for pos in range(k):
            others = chosen[:pos] + chosen[pos + 1 :]
            S = C.T @ C[:, others]  # M x (k-1)
            score = (S**2).sum(axis=1).astype(float)
            score[chosen] = np.inf  # already used (the current one included)
            u = int(np.argmin(score))
            current = float((S[chosen[pos]] ** 2).sum())
            if score[u] < current:
                chosen[pos] = u
                improved = True
        if not improved:
            break
    return C[:, chosen]


def _random_balanced(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    col = np.array([1] * (n // 2) + [-1] * (n // 2))
    return np.column_stack([rng.permutation(col) for _ in range(k)])


def _exchange(X: np.ndarray, max_sweeps: int) -> np.ndarray:
    """Balanced coordinate exchange (the columnwise-pairwise moves of Li & Wu
    1997) minimizing sum_{i<j} s_ij^2, with a fully aliased pair (|s| = n)
    costing more than any number of unaliased ones."""
    X = X.astype(int).copy()
    n, k = X.shape
    big = n * n * k  # > the largest possible sum of s^2 over one column's pairs

    def cost(v: np.ndarray) -> np.ndarray:
        return (v**2).sum(axis=-1) + big * (np.abs(v) == n).sum(axis=-1)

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
            gain = cost(s) - cost(new)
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
