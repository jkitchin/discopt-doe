"""Two-level factorial designs for factor screening.

When to use this template
-------------------------

You have a list of candidate factors (process knobs, ingredients,
operating modes, ...) and the question is **"does each one matter?"** —
not "what is the optimum" and not "what is the full response surface".
Screening designs deliberately probe each factor at only **two levels**
(LOW and HIGH) so a small number of runs can resolve which factors
have detectable effects on the response.

Use a 2-level factorial design when:

* You have **2 -- 7 candidate factors** and want to filter the "vital
  few" before investing in a quadratic response-surface or mechanistic
  model. Beyond ~7 factors, a fractional or Plackett-Burman design
  scales better, but the same diagnostic logic applies.
* Each factor has a sensible LOW and HIGH setting. For continuous
  factors these are usually the extremes of the safe operating range;
  for categorical factors they are the two values you actually want to
  compare (e.g. catalyst A vs B, supplier 1 vs 2).
* You can afford ``2**k`` runs at minimum (plus optional center points
  + replicates). For ``k = 3`` factors that's 8 runs; for ``k = 5``
  it's 32. If that's too many, consider a half-fraction (resolution V
  for k = 5: 16 runs) -- not yet implemented here; use the ``linear``
  template + ``discopt doe fit`` instead, which produces an
  exact-D-optimal design at the same factor count.

Avoid this template when:

* You already know all factors matter and want to **optimize**: use
  ``response-surface-2d`` / ``response-surface-3d`` for a full quadratic.
* You only have **one** factor: a one-way ANOVA via ``latin-square`` with
  k = 1 treatment is overkill -- a paired t-test on completed runs is
  enough, or just use the ``polynomial-1d`` template.
* Your factors are **proportions of a blend** summing to a constant:
  use the Scheffé mixture templates instead.

Center points and curvature
---------------------------

Adding ``center_points = c > 0`` inserts ``c`` runs at the midpoint of
every continuous factor. Center points serve two purposes:

1. **Curvature test**: comparing the average corner response to the
   average center response detects whether a planar (additive) model is
   adequate. If center response is far from the predicted plane, you
   know to escalate to a response-surface design.
2. **Pure-error estimate**: replicated center points give an unbiased
   estimate of σ that doesn't assume the linear model is correct.

A numeric factor's center is the midpoint of its two levels. A categorical
factor (e.g. ``catalyst: [A, B]``) has no midpoint, so the center points
are run at **each combination of the categorical levels**, with the numeric
factors at their midpoints: ``center_points=3`` with one categorical factor
gives 6 center runs, 3 with catalyst A and 3 with catalyst B. At least one
factor must be numeric.

Replication
-----------

``replicates = r`` repeats the whole 2**k corner set ``r`` times
(plus ``center_points`` per replicate). The randomization is fresh for
each replicate. Replication is necessary when you need a residual
degrees-of-freedom > 0 for the F-tests:

* With ``r = 1`` and no interactions, residual df = ``2**k - 1 - k``.
* Adding 2-way interactions consumes ``k * (k - 1) / 2`` more df.
* For ``k = 3`` and a full interactions model, residual df is 0 unless
  you add center points or replicates.

Analysis
--------

After filling in the response column, run::

    discopt doe anova WORKBOOK [--interaction A:B ...]

which reports Type-I sums of squares + F + p-value for each factor and
each requested interaction. The signed **effect estimate** for a
factor is ``mean(y | factor=HIGH) - mean(y | factor=LOW)`` in a balanced
design (twice the least-squares coefficient in general); that and
its standard error are returned by :func:`effects_estimates`. A Pareto
chart of ``|effect|`` is the standard visualization.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple, Sequence, cast

import numpy as np

from discopt.doe._columns import is_bookkeeping_column, parse_flag
from discopt.doe._seed import SeedLike, normalize_seed


@dataclass(frozen=True)
class FactorialDesign:
    """A randomized 2-level factorial design.

    Attributes
    ----------
    factors : tuple of str
        Factor names in input order.
    low : tuple
        LOW level of each factor (numeric or string).
    high : tuple
        HIGH level of each factor (numeric or string).
    rows : list of dict
        One dict per run with all factor values, plus ``replicate``
        (0-based), ``run_order`` (0-based, shuffled), and ``is_center``
        (True for center-point runs).
    """

    factors: tuple[str, ...]
    low: tuple[object, ...]
    high: tuple[object, ...]
    rows: list[dict[str, object]]

    def __len__(self) -> int:
        return len(self.rows)


def _check_center_points_possible(
    names: Sequence[str], numeric_flags: Sequence[bool], center_points: int
) -> None:
    """Raise when center points are requested but no factor has a midpoint."""
    if center_points > 0 and not any(numeric_flags):
        raise ValueError(
            "center points need at least one numeric factor: every factor here is "
            f"categorical ({list(names)}), and a categorical factor has no midpoint. "
            "Replicate the design (replicates > 1) to estimate pure error instead."
        )


def center_point_rows(
    names: Sequence[str],
    lows: Sequence[object],
    highs: Sequence[object],
    center_points: int,
) -> list[dict[str, object]]:
    """Center-point runs of a 2-level design, flagged ``is_center``.

    Numeric factors sit at the midpoint of (low, high). Categorical factors
    have no midpoint, so ``center_points`` runs are made at each combination
    of their levels -- ``center_points * 2**c`` runs for ``c`` categorical
    factors -- which keeps every categorical level balanced and lets the
    curvature test run within each one.
    """
    if center_points <= 0:
        return []
    numeric = [_is_numeric(lo) and _is_numeric(hi) for lo, hi in zip(lows, highs)]
    _check_center_points_possible(names, numeric, center_points)
    cat = [i for i, ok in enumerate(numeric) if not ok]
    out: list[dict[str, object]] = []
    for combo in itertools.product(*[(lows[i], highs[i]) for i in cat]):
        fixed = dict(zip(cat, combo))
        for _ in range(center_points):
            row: dict[str, object] = {
                n: fixed[i]
                if i in fixed
                else (float(cast(float, lows[i])) + float(cast(float, highs[i]))) / 2.0
                for i, n in enumerate(names)
            }
            row["is_center"] = True
            out.append(row)
    return out


def factorial_2level_design(
    factors: Mapping[str, tuple[object, object]],
    *,
    center_points: int = 0,
    replicates: int = 1,
    seed: SeedLike = None,
) -> FactorialDesign:
    """Build a randomized 2-level full factorial design.

    Parameters
    ----------
    factors : mapping name -> (low, high)
        Two levels per factor. Levels may be numeric (e.g.
        ``("temp", (80.0, 120.0))``) or categorical (e.g.
        ``("catalyst", ("A", "B"))``).
    center_points : int, default 0
        Number of center-point runs added **per replicate**. A numeric
        factor's center value is the midpoint of its (low, high) pair. A
        categorical factor has no midpoint, so with categorical factors
        the center points are run at **each combination of their levels**
        (``center_points * 2**c`` center runs for ``c`` categorical
        factors), with the numeric factors at their midpoints -- the usual
        practice (Montgomery, *Design and Analysis of Experiments*, §6.8).
        At least one factor must be numeric.
    replicates : int, default 1
        Number of independent replications of the whole 2**k + cp set.
    seed : int or numpy.random.Generator, optional
        Reproducible randomization seed.
        An integer, or a ``numpy.random.Generator`` from which one integer is drawn (so two calls
        with one generator give two different designs). Must be non-negative.

    Returns
    -------
    FactorialDesign
        Rows are tagged with ``replicate``, ``run_order``, and
        ``is_center``. Run order is shuffled across the whole experiment.
    """
    seed = normalize_seed(seed)
    if not factors:
        raise ValueError("at least one factor required")
    if replicates < 1:
        raise ValueError(f"replicates must be >= 1, got {replicates}")
    if center_points < 0:
        raise ValueError(f"center_points must be >= 0, got {center_points}")

    names = tuple(factors.keys())
    lows: list[object] = []
    highs: list[object] = []
    numeric_flags: list[bool] = []
    for n in names:
        lo, hi = factors[n]
        if lo == hi:
            raise ValueError(f"factor {n!r}: low and high levels must differ")
        lows.append(lo)
        highs.append(hi)
        numeric_flags.append(_is_numeric(lo) and _is_numeric(hi))

    _check_center_points_possible(names, numeric_flags, center_points)

    k = len(names)
    if k > 8:
        raise ValueError(f"2-level factorial supports up to 8 factors, got {k}")

    rng = random.Random(seed)
    rows: list[dict[str, object]] = []

    corner_codes = list(itertools.product((0, 1), repeat=k))  # 2**k corners
    for r in range(replicates):
        rep_rows: list[dict[str, object]] = []
        for code in corner_codes:
            row: dict[str, object] = {names[i]: highs[i] if code[i] else lows[i] for i in range(k)}
            row["replicate"] = r
            row["is_center"] = False
            rep_rows.append(row)
        for cp_row in center_point_rows(names, lows, highs, center_points):
            cp_row["replicate"] = r
            rep_rows.append(cp_row)
        rows.extend(rep_rows)

    order = list(range(len(rows)))
    rng.shuffle(order)
    for new_idx, original_idx in enumerate(order):
        rows[original_idx]["run_order"] = new_idx
    rows.sort(key=lambda d: cast(int, d["run_order"]))

    return FactorialDesign(
        factors=names,
        low=tuple(lows),
        high=tuple(highs),
        rows=rows,
    )


def _center_indicator(
    rows: Sequence[Mapping[str, object]], coded: Mapping[str, np.ndarray]
) -> np.ndarray | None:
    """0/1 column marking the center runs of a 2-level design, or ``None``.

    A center run is coded 0 on every numeric factor. A categorical factor has
    no center, so center runs keep its -1/+1 (they are made at each of its
    levels), which shows up as the same set of zero columns in every center
    run. The column is returned only when the design is otherwise 2-level
    (every other run at -1/+1 on every factor), so a three-level design such
    as a definitive screening design, whose middle level is part of the
    design rather than a curvature check, is left alone. Rows flagged
    ``is_center`` must be among the center runs.
    """
    if not coded:
        return None
    cols = np.column_stack(list(coded.values()))
    zeros = cols == 0.0
    at_center = zeros.any(axis=1)
    if not at_center.any() or at_center.all():
        return None
    if not np.all(np.abs(cols[~at_center]) == 1.0):
        return None
    if len(np.unique(zeros[at_center], axis=0)) != 1:
        return None
    flagged = np.array([parse_flag(r.get("is_center")) for r in rows], dtype=bool)
    if np.any(flagged & ~at_center):
        return None
    return at_center.astype(float)


def effects_estimates(
    rows: Sequence[Mapping[str, object]],
    response: str,
    factors: Sequence[str] | None = None,
    levels: Mapping[str, tuple[object, object]] | None = None,
    *,
    interactions: Sequence[tuple[str, ...]] | None = None,
    blocks: Sequence[str] | None = None,
) -> list[dict[str, object]]:
    """Signed effect estimates for a 2-level design.

    For each factor, returns the effect of moving it from LOW to HIGH, together
    with a standard error, t-statistic and two-sided p-value. With
    ``interactions`` (e.g. ``[("A", "B"), ("A", "B", "C")]``) the same is done
    for each product column.

    All requested effects are fitted simultaneously by least squares on the
    -1/+1 coded columns (the *joint* model), and each effect is twice its
    coefficient, with the standard error from the same fit. For an orthogonal,
    balanced design this is exactly ``mean(y | HIGH) - mean(y | LOW)``; when
    runs are missing or replication is unequal the plain difference of means
    would pick up the other factors' effects, which the joint fit removes. One
    effect's real size does not inflate another's standard error. In a 2-level
    design with center points the model also carries a one-df curvature term
    (center vs. corners), as :func:`discopt.doe.anova_report` does, so the
    center runs contribute pure error and a curved response does not inflate
    the standard errors. Effects left out of the model end up in the residual:
    if a real interaction is omitted, every standard error is inflated.

    If two requested effects are completely aliased (``C`` and ``A:B`` in a
    ``C = AB`` half fraction) the runs cannot separate them and a
    ``ValueError`` names the aliased pair. Runs at a level that is neither the
    factor's low, high nor their midpoint (the axial points of a central
    composite design) are coded 0 and contribute nothing to its effect; a
    ``UserWarning`` says so. With ``factors=None`` every column but the
    response and the bookkeeping columns is taken as a factor, so such a
    column (most often a second measured response) raises ``ValueError``
    asking for ``factors=`` instead.

    ``blocks`` names nuisance columns (e.g. ``["block"]`` of a blocked
    factorial, or ``["replicate"]`` run on different days) to fit alongside the
    effects, one df per extra level, as :func:`discopt.doe.anova_report` does
    when they are among its factors. Without it a real block-to-block shift
    lands in the residual and inflates every standard error. The ``block``
    column is bookkeeping and is never inferred as a factor; when it varies
    (and is not the point-type label of a central composite design) a warning
    suggests ``blocks=["block"]``.

    When the model leaves **no residual degrees of freedom** (an unreplicated
    design with every effect estimated) there is nothing to estimate sigma
    from, so the standard error falls back to Lenth's pseudo standard error
    (:func:`lenth_pse`), which borrows it from the smaller effects under
    effect sparsity. The ``method`` key says which was used. Lenth's method
    assumes orthogonal contrasts; when the effect columns are correlated (a
    supersaturated design, or interactions partially aliased with main effects)
    a ``UserWarning`` says the p-values are unreliable. Analyse a supersaturated
    design with :func:`discopt.doe.lasso_screening`.

    Effects left *out* of the model are another matter: in a design with
    partial aliasing (Plackett-Burman, definitive screening) an estimate also
    picks up a fraction of the omitted effects correlated with it; see
    :func:`discopt.doe.aliasing.alias_structure`. A supersaturated design has
    more effects than runs, so the joint fit is not identifiable and the plain
    contrasts are reported instead (with Lenth's method and a warning).

    ``levels`` fixes each factor's ``(low, high)`` orientation (e.g. from a
    :class:`FactorialDesign`'s ``low``/``high``). Without it the low/high are
    taken as the sorted min/max of the observed values (numerically when every
    value reads as a number, so the text ``"80"``/``"120"`` of a CSV file sorts
    as 80 < 120), which can flip an effect's sign for categorical
    (``("B", "A")``) or reversed-numeric (``(120, 80)``) levels -- pass
    ``levels`` to be safe. A declared level that never occurs in the data (a
    coded ``(-1, 1)`` given for natural-unit data) raises ``ValueError``.
    Levels match across types: ``80``, ``80.0`` and ``"80"`` are one level.
    With ``interactions`` a factor name may not contain ``:``, which labels
    interactions.

    Returns
    -------
    list of dict
        One entry per effect with keys ``factor`` (``"A:B"`` for an
        interaction), ``effect``, ``se``, ``t``, ``p``, ``low``, ``high``
        (``-1``/``+1`` for an interaction), ``method`` (``"residual"`` or
        ``"lenth"``) and ``df``, the degrees of freedom behind ``se``: the
        residual df, or Lenth's ``m/3`` for ``"lenth"``. Use it for the ``t``
        critical value of a confidence interval. Sorted by ``|effect|``
        descending.
    """
    from scipy import stats

    rows = list(rows)
    if not rows:
        raise ValueError("need at least one row")
    if response not in rows[0]:
        raise ValueError(f"response column {response!r} missing from rows")

    inferred = factors is None
    if factors is None:
        factors = [
            k
            for k in rows[0].keys()
            if k != response and not is_bookkeeping_column(k) and k not in set(blocks or ())
        ]
        if "block" not in (blocks or ()):
            from discopt.doe.anova import _warn_ignored_block

            _warn_ignored_block(rows, "effects_estimates", "pass blocks=['block']")
    factors = list(factors)
    for f in factors:
        if interactions and ":" in str(f):
            raise ValueError(
                f"factor name {f!r} contains ':', which labels interactions (A:B), so its "
                "effect could not be told from an interaction's; rename it"
            )
    blocks = list(blocks or ())
    for b in blocks:
        if b in factors:
            raise ValueError(f"{b!r} is listed both as a factor and as a block")
        if any(b not in r for r in rows):
            raise ValueError(f"block column {b!r} missing from some rows")

    y = []
    for r in rows:
        try:
            y.append(float(cast(float, r[response])))
        except (TypeError, ValueError) as e:
            raise ValueError(f"response value {r[response]!r} is not numeric") from e

    # Guard against non-finite / extreme responses (bare float ** 2 overflows).
    y_arr = np.asarray(y, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        if not np.all(np.isfinite(y_arr)) or not np.isfinite(float(np.sum(y_arr**2))):
            raise ValueError(
                "response column contains non-finite or extreme values (inf/nan, "
                "or magnitudes too large to form sums of squares); check the data"
            )

    n = len(y)

    # Determine each factor's (low, high). Prefer the caller-supplied
    # orientation; otherwise fall back to the sorted min/max of observed
    # values (numerically when every value reads as a number, so the text
    # "80"/"120" of a CSV file is not sorted as "120" < "80").
    levels_per_factor: dict[str, tuple[object, object]] = {}
    for f in factors:
        vals: list[Any] = []
        for r in rows:
            if not any(_same_level(r[f], v) for v in vals):
                vals.append(r[f])
        if len(vals) < 2:
            continue
        if levels and f in levels:
            lo, hi = levels[f]
            absent = [lv for lv in (lo, hi) if not any(_same_level(v, lv) for v in vals)]
            if absent:
                raise ValueError(
                    f"factor {f!r}: declared level(s) {absent} of levels={(lo, hi)!r} "
                    f"never occur in the data, whose values are {_preview(vals)}; "
                    "check the levels (natural units vs. coded -1/+1?)"
                )
        else:
            sorted_vals = _sorted_levels(vals)
            lo, hi = sorted_vals[0], sorted_vals[-1]
        levels_per_factor[f] = (lo, hi)

    # Coded column per factor: +1 at HIGH, -1 at LOW, 0 anywhere else (centre
    # points, the middle level of a definitive screening design).
    coded: dict[str, np.ndarray] = {
        f: np.array(
            [
                1.0 if _same_level(r[f], hi) else (-1.0 if _same_level(r[f], lo) else 0.0)
                for r in rows
            ]
        )
        for f, (lo, hi) in levels_per_factor.items()
    }
    _warn_off_level_runs(rows, levels_per_factor, inferred=inferred)

    # (label, column, low, high) for every effect to estimate.
    terms: list[tuple[str, np.ndarray, object, object]] = []
    for f, (lo, hi) in levels_per_factor.items():
        col = coded[f]
        if np.any(col > 0) and np.any(col < 0):
            terms.append((f, col, lo, hi))
    for inter in interactions or ():
        inter = tuple(inter)
        missing = [f for f in inter if f not in coded]
        if missing:
            raise ValueError(f"interaction {inter}: unknown or constant factor(s) {missing}")
        if len(set(inter)) != len(inter) or len(inter) < 2:
            raise ValueError(f"interaction {inter} needs at least two distinct factors")
        col = np.prod([coded[f] for f in inter], axis=0)
        if np.any(col > 0) and np.any(col < 0):
            terms.append((":".join(inter), col, -1, 1))

    # Joint least-squares model on the effect columns. Centre points of a
    # 2-level design sit at 0 on every column, so without a term of their own
    # any curvature lands in the residual and inflates every standard error --
    # the more centre runs, the worse. Give them a one-df curvature indicator,
    # as anova_report does, so they contribute pure error only.
    columns = [np.ones(n)] + [col for _, col, _, _ in terms]
    names = ["intercept"] + [label for label, _, _, _ in terms]
    center = _center_indicator(rows, coded)
    if center is not None:
        columns.append(center)
        names.append("curvature (centre points)")
    for b in blocks:
        block_levels: list[object] = []
        for r in rows:
            if r[b] not in block_levels:
                block_levels.append(r[b])
        for lvl in block_levels[1:]:
            columns.append(np.array([1.0 if r[b] == lvl else 0.0 for r in rows]))
            names.append(f"{b}={lvl!r}")
    X = np.column_stack(columns)
    rank = int(np.linalg.matrix_rank(X))
    df_resid = n - rank
    n_terms = len(terms)
    full_rank = rank == X.shape[1]
    if not full_rank:
        aliased = _aliased_term_pairs(terms)
        if aliased or X.shape[1] <= n:
            raise ValueError(_aliasing_message(X, names, aliased))

    if full_rank:
        # Each effect is twice its least-squares coefficient in the joint model
        # (one unit of the -1/+1 coding is half the low-to-high change), with
        # its standard error from (X'X)^-1. For an orthogonal, balanced design
        # this is exactly mean(y | +1) - mean(y | -1); with runs missing or
        # unequal replication the plain contrast would pick up the other
        # effects, which the joint fit adjusts for.
        coef, *_ = np.linalg.lstsq(X, y_arr, rcond=None)
        resid_ss = float(np.sum((y_arr - X @ coef) ** 2))
        xtx_inv_diag = np.diag(np.linalg.inv(X.T @ X))
        estimates = [2.0 * float(coef[1 + j]) for j in range(n_terms)]
        unit_var = [4.0 * float(xtx_inv_diag[1 + j]) for j in range(n_terms)]
    else:
        # More effect columns than runs (a supersaturated design): the joint
        # model is not identifiable, so fall back to plain contrasts.
        estimates = [float(y_arr[col > 0].mean() - y_arr[col < 0].mean()) for _, col, _, _ in terms]
        unit_var = [
            1.0 / int(np.sum(col < 0)) + 1.0 / int(np.sum(col > 0)) for _, col, _, _ in terms
        ]
        resid_ss = float("nan")
        if df_resid > 0:
            coef, *_ = np.linalg.lstsq(X, y_arr, rcond=None)
            resid_ss = float(np.sum((y_arr - X @ coef) ** 2))

    effects: list[dict[str, object]] = []
    if df_resid > 0:
        sigma2 = resid_ss / df_resid
        for (label, _col, lo, hi), effect, v in zip(terms, estimates, unit_var):
            se = math.sqrt(sigma2 * v)
            t = effect / se if se > 0 else float("nan")
            p = float(2.0 * stats.t.sf(abs(t), df_resid)) if math.isfinite(t) else float("nan")
            effects.append(
                {
                    "factor": label,
                    "effect": effect,
                    "se": se,
                    "t": t,
                    "p": p,
                    "low": lo,
                    "high": hi,
                    "method": "residual",
                    "df": df_resid,
                }
            )
    else:
        _warn_lenth_nonorthogonal([col for _, col, _, _ in terms], n)
        if len(estimates) >= 3:
            pse = lenth_pse(estimates).pse
            d = len(estimates) / 3.0
        else:
            pse, d = float("nan"), float("nan")
        for (label, _col, lo, hi), effect in zip(terms, estimates):
            if math.isfinite(pse) and pse > 0:
                t = effect / pse
                p = float(2.0 * stats.t.sf(abs(t), d))
            else:
                t = p = float("nan")
            effects.append(
                {
                    "factor": label,
                    "effect": effect,
                    "se": pse,
                    "t": t,
                    "p": p,
                    "low": lo,
                    "high": hi,
                    "method": "lenth",
                    "df": d,
                }
            )

    effects.sort(key=lambda d: abs(float(cast(float, d["effect"]))), reverse=True)
    return effects


def _as_number(v: object) -> float | None:
    """``v`` as a float when it is a number or numeric text, else ``None``."""
    if isinstance(v, (bool, np.bool_)):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    return None


def _same_level(a: object, b: object) -> bool:
    """Level equality that treats ``80``, ``80.0`` and the text ``"80"`` alike."""
    if a == b:
        return True
    fa, fb = _as_number(a), _as_number(b)
    if fa is None or fb is None:
        return False
    return fa == fb or abs(fa - fb) <= 1e-12 * max(1.0, abs(fa), abs(fb))


def _sorted_levels(vals: Sequence[object]) -> list[object]:
    """Observed levels sorted numerically if all read as numbers, else as given."""
    nums = [_as_number(v) for v in vals]
    if all(x is not None for x in nums):
        return [v for _, v in sorted(zip(cast(list[float], nums), vals), key=lambda p: p[0])]
    try:
        return sorted(vals)  # type: ignore[type-var]
    except TypeError:
        return list(vals)


def _preview(vals: Sequence[object], limit: int = 6) -> str:
    shown = ", ".join(repr(v) for v in vals[:limit])
    return f"[{shown}{', ...' if len(vals) > limit else ''}]"


def _warn_off_level_runs(
    rows: Sequence[Mapping[str, object]],
    levels_per_factor: Mapping[str, tuple[object, object]],
    *,
    inferred: bool = False,
) -> None:
    """Warn when runs sit at a level that is neither low, high nor their midpoint.

    Such runs (the axial and +-1 factorial points of a central composite
    design, a third level of a factor) are coded 0, so they add nothing to
    that factor's effect. The midpoint itself is the expected centre point.
    When the factors were inferred (``factors=None``) such a column is more
    likely not a factor at all -- a second measured response, a comment --
    so it raises instead, asking for ``factors=``.
    """
    import warnings

    for f, (lo, hi) in levels_per_factor.items():
        lo_f, hi_f = _as_number(lo), _as_number(hi)
        mid = None if lo_f is None or hi_f is None else (lo_f + hi_f) / 2.0
        off: list[object] = []
        n_off = 0
        for r in rows:
            v = r[f]
            if _same_level(v, lo) or _same_level(v, hi):
                continue
            if mid is not None and _same_level(v, mid):
                continue
            n_off += 1
            if not any(_same_level(v, o) for o in off):
                off.append(v)
        if n_off and inferred:
            raise ValueError(
                f"effects_estimates: column {f!r} was taken as a factor (factors=None) but "
                f"has {n_off} run(s) at level(s) {_preview(off)} besides its low/high "
                f"{(lo, hi)!r} and their midpoint; a 2-level factor cannot have them. If it "
                "is another response or a note, pass factors= naming the real factors; for "
                "a response-surface design fit a quadratic model (discopt.doe.rsm)"
            )
        if n_off:
            warnings.warn(
                f"effects_estimates: factor {f!r} has {n_off} run(s) at level(s) "
                f"{_preview(off)}, which are neither its low/high {(lo, hi)!r} nor their "
                "midpoint; they are coded 0 and contribute nothing to its effect. For a "
                "response-surface design (axial points) fit a quadratic model instead "
                "(discopt.doe.rsm), or pass levels= naming the two factorial levels",
                UserWarning,
                stacklevel=3,
            )


def _aliased_term_pairs(terms: Sequence[tuple[str, np.ndarray, object, object]]) -> list[str]:
    """Pairs of effect columns that are identical up to sign (complete aliasing)."""
    out = []
    for i in range(len(terms)):
        for j in range(i + 1, len(terms)):
            a, b = terms[i][1], terms[j][1]
            if np.array_equal(a, b):
                out.append(f"{terms[i][0]} = {terms[j][0]}")
            elif np.array_equal(a, -b):
                out.append(f"{terms[i][0]} = -{terms[j][0]}")
    return out


def _aliasing_message(X: np.ndarray, names: Sequence[str], aliased: Sequence[str]) -> str:
    if aliased:
        what = "these effects are completely aliased (their columns are identical): " + "; ".join(
            aliased
        )
    else:
        _u, sv, vt = np.linalg.svd(X)
        tol = sv.max() * max(X.shape) * np.finfo(float).eps
        null = vt[int(np.sum(sv > tol)) :]
        involved = [nm for j, nm in enumerate(names) if np.any(np.abs(null[:, j]) > 1e-8)]
        what = "these model columns are linearly dependent: " + ", ".join(involved)
    return (
        f"effects_estimates: the runs cannot separate every requested effect -- {what}. "
        "Drop one of each aliased set (see discopt.doe.alias_structure), or add the "
        "runs that de-alias them"
    )


def _warn_lenth_nonorthogonal(columns: Sequence[np.ndarray], n_runs: int) -> None:
    """Warn when Lenth's method is applied to correlated effect columns.

    Lenth's pseudo standard error assumes independent (orthogonal) contrasts.
    In a supersaturated design, or with interaction columns partially aliased
    with main effects, an inert factor's contrast picks up part of the active
    effects, so its small Lenth p-value is spurious.
    """
    import warnings

    if len(columns) < 2:
        return
    M = np.column_stack(columns)
    norms = np.linalg.norm(M, axis=0)
    norms[norms == 0] = 1.0
    corr = (M.T @ M) / np.outer(norms, norms)
    np.fill_diagonal(corr, 0.0)
    max_r = float(np.max(np.abs(corr)))
    if max_r <= 1e-8:
        return
    if len(columns) > n_runs - 1:
        what = (
            f"{len(columns)} effects from {n_runs} runs (more effects than the runs can "
            "estimate: a supersaturated design, or a saturated one with runs missing)"
        )
    else:
        what = f"{len(columns)} effects whose columns are not orthogonal"
    warnings.warn(
        f"effects_estimates fell back to Lenth's method on {what}; the largest "
        f"|correlation| between effect columns is {max_r:.2f}. Lenth's pseudo "
        "standard error assumes orthogonal contrasts, so inert factors correlated "
        "with active ones can get spuriously small p-values. If runs are missing, "
        "complete them; for a supersaturated design use discopt.doe.lasso_screening "
        "instead.",
        UserWarning,
        stacklevel=3,
    )


class LenthResult(NamedTuple):
    """Lenth's pseudo standard error and the margins of error built on it."""

    pse: float
    margin_of_error: float
    simultaneous_margin: float


def lenth_pse(effects: Sequence[float], *, alpha: float = 0.05) -> LenthResult:
    """Lenth's pseudo standard error for an unreplicated 2-level design.

    With every effect estimated there are no residual degrees of freedom. Under
    effect sparsity most effects are pure noise, so their typical size
    estimates the standard error of one effect (Lenth 1989):

    ``s0 = 1.5 * median|c|``, then ``PSE = 1.5 * median{|c| : |c| < 2.5 s0}``.

    Parameters
    ----------
    effects : sequence of float
        All ``m`` effect estimates (at least 3).
    alpha : float, default 0.05
        Two-sided level of the margins.

    Returns
    -------
    LenthResult
        ``(pse, margin_of_error, simultaneous_margin)``. The margin of error
        is ``t_{1-alpha/2, m/3} * PSE``, an individual 95 % interval
        half-width; the simultaneous margin uses
        ``gamma = (1 + (1 - alpha)**(1/m)) / 2`` in place of ``1 - alpha/2`` and
        controls the chance of *any* false alarm among the ``m`` effects.
    """
    from scipy import stats

    c = np.abs(np.asarray(list(effects), dtype=float))
    m = c.size
    if m < 3:
        raise ValueError(f"Lenth's method needs at least 3 effects, got {m}")
    if not np.all(np.isfinite(c)):
        raise ValueError("effects must be finite")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    s0 = 1.5 * float(np.median(c))
    trimmed = c[c < 2.5 * s0]
    pse = 1.5 * float(np.median(trimmed)) if trimmed.size else 0.0
    if not pse > 0.0:
        # More than half the effects are exactly zero (or all are): the median
        # carries no noise information, and a PSE of 0 would declare every
        # non-zero effect significant. Report "undefined" instead.
        import warnings

        warnings.warn(
            "Lenth's PSE is undefined: more than half of the effects are exactly zero, "
            "so their median says nothing about the noise. The PSE and margins are NaN; "
            "replicate runs to get an error estimate.",
            UserWarning,
            stacklevel=2,
        )
        nan = float("nan")
        return LenthResult(nan, nan, nan)
    d = m / 3.0
    me = float(stats.t.ppf(1.0 - alpha / 2.0, d)) * pse
    gamma = (1.0 + (1.0 - alpha) ** (1.0 / m)) / 2.0
    sme = float(stats.t.ppf(gamma, d)) * pse
    return LenthResult(pse, me, sme)


@dataclass(frozen=True)
class HalfNormalScores:
    """Coordinates for a half-normal plot of effects (Daniel 1959).

    ``abs_effects`` ascending, with the matching ``labels`` and the half-normal
    ``quantiles`` ``Phi^-1(0.5 + 0.5 (i - 0.5) / m)``. Inactive effects fall on
    a line through the origin; active ones stand off it to the upper right.
    """

    labels: tuple[str, ...]
    abs_effects: np.ndarray
    quantiles: np.ndarray


def half_normal_scores(
    effects: Sequence[float] | Mapping[str, float] | Sequence[Mapping[str, object]],
) -> HalfNormalScores:
    """Half-normal plotting positions for a set of effects.

    Accepts a plain sequence of numbers, a mapping ``label -> effect``, or the
    list returned by :func:`effects_estimates`. Returns data only; plot
    ``quantiles`` (x) against ``abs_effects`` (y) with any library.
    """
    from scipy import stats

    if isinstance(effects, Mapping):
        labels = [str(k) for k in effects]
        values = [float(v) for v in effects.values()]
    else:
        items = list(effects)
        if items and isinstance(items[0], Mapping):
            labels = [str(cast(Mapping[str, object], e)["factor"]) for e in items]
            values = [float(cast(float, cast(Mapping[str, object], e)["effect"])) for e in items]
        else:
            values = [float(cast(float, v)) for v in items]
            labels = [str(i) for i in range(len(values))]
    if not values:
        raise ValueError("need at least one effect")
    a = np.abs(np.asarray(values))
    order = np.argsort(a, kind="stable")
    m = a.size
    q = stats.norm.ppf(0.5 + 0.5 * (np.arange(1, m + 1) - 0.5) / m)
    return HalfNormalScores(
        labels=tuple(labels[i] for i in order), abs_effects=a[order], quantiles=q
    )


def _is_numeric(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


__all__ = [
    "FactorialDesign",
    "HalfNormalScores",
    "LenthResult",
    "effects_estimates",
    "factorial_2level_design",
    "half_normal_scores",
    "lenth_pse",
]
