"""ANOVA analysis for orthogonal (balanced) experimental designs.

Computes the orthogonal sum-of-squares decomposition for main effects and
optional interactions. The sums of squares are *sequential* (Type I): each
term's SS is the reduction in residual SS when it is added after the terms
before it, so they always add up to the total. When the factor columns are
mutually orthogonal (Latin-square family designs, full and fractional
factorials, randomized complete blocks, one-way layouts, orthogonal arrays,
including dummy-level assignments) each main effect's SS equals the classical
SS of its level means about the grand mean and does not depend on the order
of the factors; otherwise it does.

The standard decomposition for orthogonal balanced data is

    SS_total = sum_i SS_main_i + sum_(i,j) SS_interaction_ij + SS_residual

with degrees of freedom

    df_factor   = n_levels(factor) - 1
    df_interact = prod(n_levels(f) - 1 for f in factors)
    df_residual = N - 1 - sum(df_factors) - sum(df_interactions)

F-statistics and p-values are computed against the residual mean square
via the F-distribution survival function.

The sums of squares are computed by sequential least squares (Type I, in
the order: factors as listed, then interactions), which equals the classical
marginal decomposition above whenever the terms are orthogonal and stays
correct when they are not. Two failure modes are handled explicitly:

* **Aliasing.** If a term has fewer estimable degrees of freedom than its
  nominal count once the earlier terms are fitted (two fully confounded
  factors; an interaction in a Latin square, which is confounded with a
  block), no analysis can separate it from those terms, so the function
  raises rather than report an F-ratio for a term that is partly another.
* **Non-orthogonality.** If an interaction is only *partly* confounded with
  another term (e.g. day x catalyst in a Latin square replicated with a
  different randomization, with the operator block still in the model), the
  terms are estimable but not orthogonal. The table is then reported with a
  warning and ``balanced=False``: the SS are sequential and depend on term
  order. Per-factor balance and pairwise main-effect orthogonality do *not*
  detect this case, which is why the decomposition is not taken on trust.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence, cast

import numpy as np

from discopt.doe._columns import is_bookkeeping_column, parse_flag


@dataclass(frozen=True)
class AnovaEffect:
    """One row of the ANOVA table.

    Attributes
    ----------
    source : str
        Factor name, ``"A:B"`` for an interaction, or ``"Residual"`` /
        ``"Total"`` for the summary rows.
    ss : float
        Sum of squares.
    df : int
        Degrees of freedom.
    ms : float
        Mean square (``ss / df``). For ``Total`` this is undefined and
        returned as 0.0.
    f : float | None
        F-statistic against the residual MS (``None`` for residual/total).
    p : float | None
        Upper-tail (one-sided) p-value via ``scipy.stats.f.sf`` (``None``
        for residual/total).
    """

    source: str
    ss: float
    df: int
    ms: float
    f: float | None
    p: float | None


@dataclass(frozen=True)
class AnovaTable:
    """Result of :func:`anova_report`."""

    rows: list[AnovaEffect]
    response: str
    n_obs: int
    grand_mean: float
    balanced: bool
    #: Unequal level counts but proportional frequencies for every pair of
    #: factors (e.g. an orthogonal array with dummy levels): the main-effect
    #: sums of squares are then exact and do not depend on factor order.
    proportional: bool = False

    def summary(self) -> str:
        """Return a formatted, fixed-width ANOVA table."""
        header = f"{'Source':<20s} {'SS':>12s} {'df':>5s} {'MS':>12s} {'F':>9s} {'p':>10s}"
        lines = [header, "-" * len(header)]
        for r in self.rows:
            f_str = "      ---" if r.f is None else f"{r.f:9.3f}"
            p_str = "       ---" if r.p is None else f"{r.p:10.4g}"
            undefined = r.df == 0 or r.source == "Total"
            ms_str = "         ---" if undefined else f"{r.ms:12.4f}"
            lines.append(f"{r.source:<20s} {r.ss:12.4f} {r.df:5d} {ms_str} {f_str} {p_str}")
        if not self.balanced and not self.proportional:
            lines.append("")
            lines.append("Note: design is unbalanced; Type-I SS depend on factor order.")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _is_bookkeeping_column(name: str) -> bool:
    """Columns excluded from automatic factor detection.

    ``is_center`` marks center-point rows in factorial/fractional designs; if
    treated as a factor it perfectly confounds with the mid-level of every
    real factor and produces a wrong table. ``replicate``/``run_order`` are
    likewise bookkeeping, not factors, and so are ``block`` (the point type of
    a central composite design, or the block of a blocked factorial: name it
    in ``factors`` to model it) and the split-plot ``whole_plot`` /
    ``sub_replicate`` indices. ``effects_estimates`` and
    :mod:`discopt.doe.aliasing` exclude the same set, so the modules agree.
    """
    return is_bookkeeping_column(name)


_CCD_POINT_TYPES = {"factorial", "axial", "center"}


def _warn_ignored_block(rows: Sequence[Mapping[str, object]], func: str, how: str) -> None:
    """Warn when an inferred analysis leaves out a ``block`` column that varies.

    The point-type labels of a central composite design are pure bookkeeping
    and stay silent; real blocks (a blocked factorial) are worth modelling.
    """
    if not rows or "block" not in rows[0]:
        return
    values = {r.get("block") for r in rows}
    if len(values) < 2 or values <= _CCD_POINT_TYPES:
        return
    warnings.warn(
        f"{func}: the 'block' column was not treated as a factor (it is a design "
        f"bookkeeping column); {how} to remove the block-to-block shift from the residual",
        UserWarning,
        stacklevel=3,
    )


def anova_report(
    rows: Sequence[Mapping[str, object]],
    response: str,
    *,
    factors: Sequence[str] | None = None,
    interactions: Sequence[tuple[str, ...]] | None = None,
    include_replicate: bool = False,
) -> AnovaTable:
    """Compute an ANOVA table for a balanced design.

    Parameters
    ----------
    rows : sequence of dict-like
        Each row maps factor names + ``response`` -> value.
    response : str
        Column to analyze as the dependent variable.
    factors : sequence of str, optional
        Which columns to treat as factors. Defaults to every column
        except ``response`` and the bookkeeping columns
        (``replicate``, ``run_order``, ``is_center``, ``block``,
        ``whole_plot``, ``sub_replicate``, anything starting with ``_``). A
        ``block`` column that varies is left out with a warning: list it here
        to model the blocks.
    interactions : sequence of tuple of str, optional
        Interaction terms to include, e.g. ``[("A", "B"), ("A", "B", "C")]``.
        Each tuple lists the factor names involved.
    include_replicate : bool, default False
        If ``True`` and a ``replicate`` column is present, treat it as
        an additional blocking factor.

    Returns
    -------
    AnovaTable
        Rows for each main effect, each requested interaction, residual,
        and total.

    Raises
    ------
    ValueError
        If the response column is missing, contains non-numeric values,
        or if fewer than two rows are provided.
    """
    from scipy.stats import f as f_dist

    rows = list(rows)
    if len(rows) < 2:
        raise ValueError("ANOVA requires at least 2 observations")
    if response not in rows[0]:
        raise ValueError(f"response column {response!r} missing from rows")

    if factors is None:
        factors = [k for k in rows[0].keys() if k != response and not _is_bookkeeping_column(k)]
        _warn_ignored_block(rows, "anova_report", "list it in factors=")
    factors = list(factors)
    # ``replicate`` is a bookkeeping column, so automatic detection skips it and
    # a caller naming its factors has no reason to list it -- which is exactly
    # why the flag has to be honoured in both cases. Gating it on
    # ``factors is None`` made it silently inert for every caller that passed
    # ``factors=``, the common case, so a blocked analysis quietly came back
    # unblocked with the replicate variance left in the residual.
    if include_replicate and "replicate" in rows[0] and "replicate" not in factors:
        factors.append("replicate")
    if not factors:
        raise ValueError("no factor columns identified")
    if interactions:
        colon = [f for f in factors if ":" in str(f)]
        if colon:
            raise ValueError(
                f"factor name(s) {colon} contain ':', which labels interactions (A:B), so "
                "a main effect could not be told from an interaction in the table; rename them"
            )
    missing = sorted({c for c in [response, *factors] for r in rows if c not in r})
    if missing:
        raise ValueError(
            f"column(s) {missing} missing from some rows; every row must carry the "
            "response and every factor"
        )
    _check_factor_values(rows, factors)
    rows = _normalize_numeric_text(rows, factors)

    y = []
    for r in rows:
        try:
            y.append(float(cast(float, r[response])))
        except (TypeError, ValueError) as e:
            raise ValueError(f"response value {r[response]!r} is not numeric") from e

    # Reject non-finite or extreme response values up front: a bare Python-float
    # ``x ** 2`` raises OverflowError for |x| ~ 1e154+, so validate before the
    # sum-of-squares computations below rather than crashing on adversarial data.
    y_arr = np.asarray(y, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        if not np.all(np.isfinite(y_arr)) or not np.isfinite(float(np.sum(y_arr**2))):
            raise ValueError(
                "response column contains non-finite or extreme values (inf/nan, "
                "or magnitudes too large to form sums of squares); check the data"
            )

    n = len(y)
    grand_mean = sum(y) / n
    ss_total = sum((yi - grand_mean) ** 2 for yi in y)

    # Centre points of a 2-level design are not a third level of every factor:
    # they share one mid value on all numeric factors at once, so as a level
    # they would alias every factor's "centre" contrast with every other's.
    # The standard analysis codes each factor -1/+1 (centre = 0, one df) and
    # spends the centre runs on a one-df curvature term plus pure error.
    center = _center_rows(rows, factors)
    coded = _coded_columns(rows, factors, center) if center else {}
    check_rows = [r for i, r in enumerate(rows) if i not in center] if center else rows
    n_check = len(check_rows)

    level_lists: dict[str, list[object]] = {}
    for f in factors:
        seen: list[object] = []
        for r in check_rows:
            v = r[f]
            if v not in seen:
                seen.append(v)
        level_lists[f] = seen

    # Balance check.
    counts: dict[str, dict[object, int]] = {f: defaultdict(int) for f in factors}
    for r in check_rows:
        for f in factors:
            counts[f][r[f]] += 1
    balanced = True
    for f in factors:
        cs = set(counts[f].values())
        if len(cs) != 1:
            balanced = False
            break
    # Orthogonality check. The SS below are order-independent only
    # when the factor columns are mutually orthogonal, i.e. every pair of
    # factors has proportional cross-tabulation counts. Per-factor balance
    # alone does NOT guarantee this (fully aliased columns pass it), so verify
    # pairwise proportional frequencies. A single factor is trivially
    # orthogonal (no pairs), so this only fires for >= 2 factors.
    orthogonal = True
    factor_seq = list(factors)
    for i in range(len(factor_seq)):
        if not orthogonal:
            break
        for j in range(i + 1, len(factor_seq)):
            fi, fj = factor_seq[i], factor_seq[j]
            cross: dict[tuple[object, object], int] = defaultdict(int)
            for r in check_rows:
                cross[(r[fi], r[fj])] += 1
            for a in level_lists[fi]:
                for b in level_lists[fj]:
                    expected = counts[fi][a] * counts[fj][b] / n_check
                    if abs(cross.get((a, b), 0) - expected) > 1e-9:
                        orthogonal = False
                        break
                if not orthogonal:
                    break
            if not orthogonal:
                break
    # Unequal level counts with proportional frequencies (an orthogonal array
    # with dummy levels) still give exact, order-independent main-effect SS.
    proportional = not balanced and orthogonal and len(factor_seq) >= 2
    if not balanced and not proportional:
        warnings.warn(
            "ANOVA design is unbalanced; the sums of squares are sequential "
            "(Type I) and depend on the order of the factors",
            stacklevel=2,
        )
    if not orthogonal:
        warnings.warn(
            "ANOVA factors are not orthogonal (aliased or correlated "
            "columns); the sums of squares are sequential (Type I): they add "
            "up to the total, but each term is adjusted only for the terms "
            "listed before it, so they depend on the order of the factors",
            stacklevel=2,
        )

    # Sums of squares by sequential least squares (Type I, in the order
    # factors, then interactions). For an orthogonal design this equals the
    # classical marginal decomposition exactly. It stays correct when the terms
    # are not orthogonal -- e.g. a day x catalyst interaction in a replicated
    # Latin square is partly confounded with the operator block even though
    # every pair of *main* effects is orthogonal, which the pairwise check
    # above cannot see and which made the marginal decomposition silently wrong.
    terms: list[tuple[str, ...]] = [(f,) for f in factors]
    for inter in interactions or ():
        inter = tuple(inter)
        for fname in inter:
            if fname not in factors:
                raise ValueError(f"interaction {inter}: factor {fname!r} not in factors")
        terms.append(inter)
    if center:
        terms.append(("curvature",))

    y_vec = np.asarray(y, dtype=float)
    X = np.ones((n, 1))
    rss_prev = ss_total
    rank_prev = 1
    effect_rows: list[AnovaEffect] = []
    df_used = 0
    ss_explained = 0.0
    exact_orthogonal = True
    for term in terms:
        if term == ("curvature",) and center:
            nominal_df = 1
            block = np.array([[1.0 if i in center else 0.0] for i in range(n)])
        elif coded and all(f in coded for f in term):
            nominal_df = 1
            block = np.prod([coded[f] for f in term], axis=0).reshape(-1, 1)
        else:
            nominal_df = 1
            for f in term:
                nominal_df *= len(level_lists[f]) - 1
            cells: dict[tuple[object, ...], int] = {}
            keys = [tuple(r[f] for f in term) for r in rows]
            for k in keys:
                cells.setdefault(k, len(cells))
            block = np.zeros((n, len(cells)))
            for i, k in enumerate(keys):
                block[i, cells[k]] = 1.0
        X_new = np.hstack([X, block])
        rank_new = int(np.linalg.matrix_rank(X_new))
        df_term = rank_new - rank_prev
        if df_term < nominal_df:
            name = ":".join(term)
            raise ValueError(
                f"term {name!r} is aliased: it has {nominal_df} degrees of freedom but "
                f"only {df_term} are not already explained by the terms before it. If "
                "a requested term is aliased with others (for example an interaction "
                "in a Latin square, which is confounded with a block), no analysis can "
                "separate them: drop the term, or replicate the design and leave one "
                "block out of the model." + _rsm_hint(rows, factors)
            )
        coef, *_ = np.linalg.lstsq(X_new, y_vec, rcond=None)
        rss_new = float(np.sum((y_vec - X_new @ coef) ** 2))
        ss_term = max(rss_prev - rss_new, 0.0)
        if len(term) > 1 and exact_orthogonal and not center:
            # Compare with the marginal (cell-mean) decomposition an orthogonal
            # design would give; a mismatch means the order of terms matters.
            marginal = _marginal_ss(rows, y, grand_mean, term, level_lists)
            if abs(marginal - ss_term) > 1e-9 * max(1.0, ss_total):
                exact_orthogonal = False
        # A factor that is constant in the collected data contributes no
        # degrees of freedom; report the 0-df row (which __str__ renders as
        # "---") rather than dividing by zero.
        ms_term = ss_term / df_term if df_term > 0 else 0.0
        effect_rows.append(AnovaEffect(":".join(term), ss_term, df_term, ms_term, None, None))
        df_used += df_term
        ss_explained += ss_term
        X, rss_prev, rank_prev = X_new, rss_new, rank_new

    if not exact_orthogonal:
        balanced = False
        warnings.warn(
            "ANOVA terms are not mutually orthogonal (an interaction is partly "
            "confounded with another term); sums of squares are sequential "
            "(Type I) and depend on the order of the terms",
            stacklevel=2,
        )

    df_residual = n - 1 - df_used
    ss_residual = ss_total - ss_explained
    ss_residual = max(ss_residual, 0.0)
    if df_residual < 1:
        raise ValueError(
            f"no residual degrees of freedom (n={n}, df_used={df_used}); "
            "remove an effect or add replicates"
        )
    ms_residual = ss_residual / df_residual

    # Compute F and p now that we know the residual MS.
    final_rows: list[AnovaEffect] = []
    for eff in effect_rows:
        if eff.df == 0 or ms_residual <= 0:
            final_rows.append(eff)
            continue
        f_stat = eff.ms / ms_residual
        p = float(f_dist.sf(f_stat, eff.df, df_residual)) if f_stat > 0 else 1.0
        final_rows.append(AnovaEffect(eff.source, eff.ss, eff.df, eff.ms, f_stat, p))
    final_rows.append(AnovaEffect("Residual", ss_residual, df_residual, ms_residual, None, None))
    final_rows.append(AnovaEffect("Total", ss_total, n - 1, 0.0, None, None))

    return AnovaTable(
        rows=final_rows,
        response=response,
        n_obs=n,
        grand_mean=grand_mean,
        balanced=balanced,
        proportional=proportional,
    )


def _rsm_hint(rows: Sequence[Mapping[str, object]], factors: Sequence[str]) -> str:
    """A pointer to the RSM tools when numeric factors have 4+ levels (CCD axial runs)."""
    many = [
        f for f in factors if len({r[f] for r in rows}) >= 4 and all(_is_number(r[f]) for r in rows)
    ]
    if not many:
        return ""
    return (
        f" Factor(s) {many} are numeric with four or more levels, as in a central "
        "composite design: ANOVA treats every level as a separate category, which such "
        "designs cannot support; fit a response-surface model (discopt.doe.rsm) instead."
    )


def _normalize_numeric_text(
    rows: Sequence[Mapping[str, object]], factors: Sequence[str]
) -> list[Mapping[str, object]]:
    """Read numeric text levels (``"80"`` from a CSV) as numbers.

    A factor whose values all read as numbers but some arrive as text would
    otherwise split one level into two (``80`` and ``"80"``).
    """
    convert = [
        f
        for f in factors
        if any(isinstance(r.get(f), str) for r in rows)
        and all(r.get(f) is not None and _is_number(r.get(f)) for r in rows)
    ]
    if not convert:
        return list(rows)
    out: list[Mapping[str, object]] = []
    for r in rows:
        d = dict(r)
        for f in convert:
            d[f] = float(cast(float, d[f]))
        out.append(d)
    return out


def _is_number(v: object) -> bool:
    if isinstance(v, bool):
        return False
    try:
        float(cast(float, v))
    except (TypeError, ValueError):
        return False
    return True


def _center_rows(rows: Sequence[Mapping[str, object]], factors: Sequence[str]) -> set[int]:
    """Indices of centre-point runs of a 2-level design, or an empty set.

    A row is a centre point when it is flagged ``is_center`` (as
    :func:`factorial_2level_design` does), or -- for data without the flag --
    when every *centred* factor sits at the midpoint of its two other values
    (unflagged data with a level factor needs at least two centred factors).
    Not every factor has a centre: a categorical factor, or a block, keeps one
    of its two levels in a centre run (centre points are made at each
    categorical level, and in each block). So a factor qualifies either as
    centred (numeric, centre runs at the midpoint of its two levels) or as a
    level factor (centre runs at one of its two levels). At least one factor
    must be centred and every non-centre run must be 2-level in every factor;
    anything else is analyzed with ordinary levels.
    """
    design = [f for f in factors if f != "replicate"]
    if not design:
        return set()
    flagged = {i for i, r in enumerate(rows) if parse_flag(r.get("is_center"))}
    if flagged:
        candidates = flagged
    else:
        mids: dict[str, float] = {}
        for f in design:
            values = {r[f] for r in rows}
            if len(values) == 2:
                continue  # a level factor (block, categorical): no centre value
            if len(values) != 3 or not all(_is_number(v) for v in values):
                return set()
            lo, mid, hi = sorted(float(cast(float, v)) for v in values)
            if abs(mid - (lo + hi) / 2) > 1e-9 * max(1.0, abs(hi - lo)):
                return set()
            mids[f] = mid
        # With a level factor present, one centred factor is not enough to tell
        # centre runs from a genuine 3-level factor (a 2 x 3 factorial looks just
        # like one numeric factor with centre runs at each level of the other):
        # require two, so the 2-level check below can tell them apart, or the flag.
        if not mids or (len(mids) < 2 and len(mids) < len(design)):
            return set()
        candidates = {
            i
            for i, r in enumerate(rows)
            if all(abs(float(cast(float, r[f])) - m) <= 1e-12 for f, m in mids.items())
        }
    rest = [r for i, r in enumerate(rows) if i not in candidates]
    if not candidates or not rest:
        return set()
    n_centred = 0
    for f in design:
        levels = {r[f] for r in rest}
        if len(levels) != 2:
            return set()
        at_center = [rows[i][f] for i in candidates]
        if all(v in levels for v in at_center):
            continue  # level factor
        if not all(_is_number(v) for v in [*levels, *at_center]):
            return set()
        lo, hi = sorted(float(cast(float, v)) for v in levels)
        if any(abs(float(cast(float, v)) - (lo + hi) / 2) > 1e-9 * (hi - lo) for v in at_center):
            return set()
        n_centred += 1
    return candidates if n_centred else set()


def _coded_columns(
    rows: Sequence[Mapping[str, object]], factors: Sequence[str], center: set[int]
) -> dict[str, np.ndarray]:
    """-1/+1 coding of each 2-level factor.

    A centred factor puts the centre runs at 0. A level factor (categorical, or
    a block) has no centre, so its centre runs keep the -1/+1 of the level
    they were run at.
    """
    out: dict[str, np.ndarray] = {}
    for f in factors:
        if f == "replicate":
            continue
        seen: list[object] = []
        for i, r in enumerate(rows):
            if i not in center and r[f] not in seen:
                seen.append(r[f])
        if all(rows[i][f] in seen for i in center):
            out[f] = np.array([-1.0 if r[f] == seen[0] else 1.0 for r in rows])
        else:
            lo, hi = sorted(float(cast(float, v)) for v in seen)
            out[f] = np.array(
                [
                    0.0 if i in center else (-1.0 if float(cast(float, r[f])) == lo else 1.0)
                    for i, r in enumerate(rows)
                ]
            )
    return out


def _marginal_ss(
    rows: Sequence[Mapping[str, object]],
    y: list[float],
    grand_mean: float,
    term: tuple[str, ...],
    level_lists: dict[str, list[object]],
) -> float:
    """Classical (orthogonal-design) SS for ``term``: cell SS minus lower orders."""
    sums: dict[tuple[object, ...], list[float]] = defaultdict(lambda: [0.0, 0])
    for yi, r in zip(y, rows):
        acc = sums[tuple(r[f] for f in term)]
        acc[0] += yi
        acc[1] += 1
    ss_cells = sum(c * (t / c - grand_mean) ** 2 for t, c in sums.values())
    if len(term) == 1:
        return ss_cells
    return ss_cells - sum(
        _marginal_ss(rows, y, grand_mean, sub, level_lists) for sub in _proper_subsets(term)
    )


def _proper_subsets(inter: tuple[str, ...]) -> Iterable[tuple[str, ...]]:
    n = len(inter)
    for mask in range(1, 2**n - 1):
        yield tuple(inter[i] for i in range(n) if mask & (1 << i))


# --------------------------------------------------------------------------
# Level means (main-effect response tables)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FactorLevelMeans:
    """The mean response at each level of one factor; see :func:`level_means`.

    Attributes
    ----------
    factor : str
        Factor name.
    levels : tuple
        The factor's levels present in the data, in declared order.
    means : tuple of float
        The (marginal or least-squares adjusted) mean response at each level.
    counts : tuple of int
        Number of runs at each level.
    delta : float
        Range of the level means, ``max - min``: the size of the main effect.
    rank : int
        Rank of ``delta`` among the factors, 1 = largest.
    """

    factor: str
    levels: tuple[object, ...]
    means: tuple[float, ...]
    counts: tuple[int, ...]
    delta: float
    rank: int

    def as_dict(self) -> dict[object, float]:
        """``{level: mean}``."""
        return dict(zip(self.levels, self.means))


@dataclass(frozen=True)
class LevelMeansTable:
    """Result of :func:`level_means`: a main-effect response table.

    Attributes
    ----------
    response : str
        The response analysed.
    kind : {"marginal", "adjusted"}
        ``"marginal"``: plain level means, unconfounded because every pair of
        factors has proportional frequencies and every level is run equally
        often. ``"adjusted"``: least-squares (adjusted) means from the
        main-effects model, because plain means would mix in the other
        factors' effects (non-orthogonal runs, or unequal level counts such
        as the dummy levels of an orthogonal array).
    factors : tuple of FactorLevelMeans
        One entry per factor, in the order given.
    """

    response: str
    kind: str
    factors: tuple[FactorLevelMeans, ...]
    #: Centre-point runs of a 2-level design left out of the table (they sit at
    #: no level of any factor; their information is the curvature check).
    n_center_excluded: int = 0

    def __getitem__(self, factor: str) -> FactorLevelMeans:
        for e in self.factors:
            if e.factor == factor:
                return e
        raise KeyError(factor)

    def to_records(self) -> list[dict[str, object]]:
        """JSON-friendly form: ``[{"factor", "levels": [{"level", "mean", "n"}], ...}]``."""
        return [
            {
                "factor": e.factor,
                "levels": [
                    {"level": _jsonable(lvl), "mean": m, "n": n}
                    for lvl, m, n in zip(e.levels, e.means, e.counts)
                ],
                "delta": e.delta,
                "rank": e.rank,
            }
            for e in self.factors
        ]

    def summary(self) -> str:
        """The table as text, one factor per line."""
        what = "Least-squares (adjusted) mean" if self.kind == "adjusted" else "Mean"
        lines = [f"{what} of {self.response!r} at each factor level (main effects)"]
        for e in self.factors:
            cells = ", ".join(
                f"{_format_level(lvl, quote_text=False)}: {m:.4g}"
                for lvl, m in zip(e.levels, e.means)
            )
            lines.append(f"  {e.factor:<12s} {cells}   (delta {e.delta:.4g}, rank {e.rank})")
        if self.n_center_excluded:
            lines.append(
                f"Note: {self.n_center_excluded} centre-point run(s) excluded "
                "(they are at no factor level)."
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def level_means(
    rows: Sequence[Mapping[str, object]],
    response: str,
    *,
    factors: Sequence[str] | None = None,
    levels: Mapping[str, Sequence[object]] | None = None,
) -> LevelMeansTable:
    """Main-effect response table: the mean response at each level of each factor.

    The table that ranks factors in a mixed-level screen (a Taguchi response
    table for the mean). When every pair of factors has proportional
    frequencies and every factor's levels are run equally often (a full
    factorial, an orthogonal array without dummy levels), or there is only
    one factor, the plain level
    means are unconfounded, and they are returned (``kind="marginal"``).
    Otherwise a plain mean mixes in the other factors' effects. In most
    generalized subset designs (:func:`~discopt.doe.generalized_subset_design`)
    a level that happens to be run mostly with a good catalyst looks good.
    With dummy levels in an orthogonal array (proportional but unequal
    frequencies) every plain mean of a factor carries the same offset, the
    other factors' effects averaged with the unequal weights, so the deltas
    and ranks are right but the means are not. In both cases the table holds least-squares
    ("adjusted") means from the additive main-effects model
    ``y = mu + sum_f alpha_f[level] + e`` (sum-to-zero coding):
    ``mu + alpha_f[level]``, each level compared at the average of the other
    factors' levels (``kind="adjusted"``). These are the population marginal
    means, or LS-means, of Searle, Speed & Milliken (1980); for a balanced
    design they equal the plain means.

    Parameters
    ----------
    rows : sequence of dict-like
        Each row maps factor names and ``response`` to values, e.g.
        ``[{**r, "y": v} for r, v in zip(design.rows, y)]``.
    response : str
        The response column.
    factors : sequence of str, optional
        The factors. Defaults to every column except ``response`` and the
        bookkeeping columns, as in :func:`anova_report`.
    levels : mapping name -> sequence, optional
        The declared order of each factor's levels (e.g.
        ``dict(zip(design.factors, design.levels))``). Without it numeric
        levels are sorted and others listed in order of appearance. Levels
        with no run are left out.

    Centre-point runs of a 2-level design (flagged ``is_center``, or at the
    midpoint of every numeric factor, as :func:`anova_report` detects them)
    sit at no level of any factor, so they are left out of the table; the
    count is in ``n_center_excluded`` and noted in the summary.

    Returns
    -------
    LevelMeansTable

    Raises
    ------
    ValueError
        If a response is missing or not numeric, or the runs cannot separate
        every main effect (the main-effects model matrix is rank deficient).

    References
    ----------
    Searle, S. R., Speed, F. M., & Milliken, G. A. (1980). Population marginal
    means in the linear model: an alternative to least squares means. *The
    American Statistician* 34(4), 216-221. doi:10.1080/00031305.1980.10483031

    Examples
    --------
    >>> rows = [{"A": a, "B": b, "y": 2 * a + (b == "x")}
    ...         for a, b in [(1, "x"), (1, "x"), (2, "x"), (2, "y")]]
    >>> t = level_means(rows, "y")
    >>> t.kind
    'adjusted'
    >>> [round(m, 6) for m in t["A"].means]
    [2.5, 4.5]
    """
    rows = list(rows)
    if not rows:
        raise ValueError("level_means needs at least one row")
    if factors is None:
        factors = [k for k in rows[0].keys() if k != response and not _is_bookkeeping_column(k)]
    factors = list(factors)
    if not factors:
        raise ValueError("no factor columns identified")
    missing = sorted({c for c in [response, *factors] for r in rows if r.get(c) is None})
    if not missing:
        rows = _normalize_numeric_text(rows, factors)
        center = _center_rows(rows, factors)
        if center:
            rows = [r for i, r in enumerate(rows) if i not in center]
    else:
        center = set()
    if missing:
        raise ValueError(
            f"column(s) {missing} missing or blank in some rows; every row must carry the "
            "response and every factor"
        )
    _check_factor_values(rows, factors)
    y = []
    for r in rows:
        try:
            y.append(float(cast(float, r[response])))
        except (TypeError, ValueError) as e:
            raise ValueError(f"response value {r[response]!r} is not numeric") from e
    declared: dict[str, Sequence[object]] = dict(levels or {})
    for f in factors:
        if f not in declared:
            seen = [r[f] for r in rows]
            if all(_is_number(v) for v in seen):
                declared[f] = sorted(set(cast(list[float], seen)), key=float)
    table, kind = _level_means_table(rows, np.asarray(y), factors, declared)
    if table is None:
        raise ValueError("the runs cannot separate every main effect, so there are no level means")
    return LevelMeansTable(
        response=response,
        kind=cast(str, kind),
        factors=tuple(table),
        n_center_excluded=len(center),
    )


def _level_means_table(
    rows: Sequence[Mapping[str, object]],
    y: np.ndarray,
    factors: Sequence[str],
    declared: Mapping[str, Sequence[object]],
) -> tuple[list[FactorLevelMeans] | None, str | None]:
    """The work behind :func:`level_means`: ``(entries, kind)``, or ``(None, None)``."""
    lvls = {f: _factor_levels(rows, f, declared.get(f, ())) for f in factors}
    counts = {
        f: [sum(1 for r in rows if _same_level(r[f], lvl)) for lvl in lvls[f]] for f in factors
    }
    # Plain means equal the LS (population marginal) means only when the
    # design is orthogonal *and* every factor's levels are run equally often.
    # With proportional but unequal frequencies (dummy levels of an orthogonal
    # array) each plain mean is offset by the other factors' effects averaged
    # with the unequal weights: deltas and ranks survive, the means do not.
    # A single factor has no other factors to mix in: its plain means are exact.
    balanced = len(factors) < 2 or all(len(set(c)) <= 1 for c in counts.values())
    if balanced and _proportional_frequencies(rows, factors):
        kind = "marginal"
        means = {
            f: [
                float(np.mean([y[i] for i, r in enumerate(rows) if _same_level(r[f], lvl)]))
                for lvl in lvls[f]
            ]
            for f in factors
        }
    else:
        X, blocks = _effect_coded(rows, factors, declared)
        b, _res, rank, _sv = np.linalg.lstsq(X, y, rcond=None)
        if rank < X.shape[1]:
            return None, None
        kind = "adjusted"
        means = {}
        for f, _lv, sl in blocks:
            alpha = list(b[sl])
            alpha.append(-sum(alpha))
            means[f] = [float(b[0] + a) for a in alpha]
    deltas = {f: float(max(means[f]) - min(means[f])) for f in factors}
    order = sorted(factors, key=lambda f: -deltas[f])
    rank_of = {f: i for i, f in enumerate(order, start=1)}
    entries = [
        FactorLevelMeans(
            factor=f,
            levels=tuple(lvls[f]),
            means=tuple(means[f]),
            counts=tuple(counts[f]),
            delta=deltas[f],
            rank=rank_of[f],
        )
        for f in factors
    ]
    return entries, kind


def _same_level(a: object, b: object) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-12
    return str(a) == str(b)


def _check_factor_values(rows: Sequence[Mapping[str, object]], factors: Sequence[str]) -> None:
    """Refuse a factor value that cannot name a level.

    A level is what the table compares, so a value standing for "not recorded" must
    not become one. Each such value becomes a level of its own holding one run, which
    spends a degree of freedom and changes every F and p in the table: three blank
    cells turned a two-level factor into a five-level one and its F from 199 to 62.
    NaN is the worst of them, since it compares unequal even to itself, so two blank
    cells become two different levels. The response column is already refused for the
    same values, and the workbook reader refuses a value that is not one of the
    design's levels; this says the same for rows assembled by hand.
    """
    for f in factors:
        for i, r in enumerate(rows, start=1):
            v = r.get(f)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not np.isfinite(v):
                what = str(v)
            elif v is None or (isinstance(v, str) and not v.strip()):
                what = "blank"
            else:
                continue
            raise ValueError(
                f"row {i}: {f!r} is {what}, which cannot be a level of the factor. Enter the "
                "level the run was assigned, or leave the run out of the analysis."
            )


def _factor_levels(
    rows: Sequence[Mapping[str, object]], factor: str, declared: Sequence[object] = ()
) -> list[object]:
    """The levels of ``factor`` present in ``rows``, declared order first."""
    order: list[object] = []
    for v in [*declared, *(r[factor] for r in rows if r.get(factor) is not None)]:
        if not any(_same_level(v, o) for o in order):
            order.append(v)
    return [o for o in order if any(_same_level(r.get(factor), o) for r in rows)]


def _effect_coded(
    rows: Sequence[Mapping[str, object]],
    factors: Sequence[str],
    declared: Mapping[str, Sequence[object]] | None = None,
) -> tuple[np.ndarray, list[tuple[str, list[object], slice]]]:
    """Main-effects model matrix in effect (sum-to-zero) coding.

    Returns the matrix (intercept first) and, per factor, its levels and the
    slice of columns that code it: level ``j < k-1`` is the unit vector
    ``e_j`` and the last level is ``-1`` in every column.
    """
    declared = declared or {}
    cols: list[np.ndarray] = [np.ones(len(rows))]
    blocks: list[tuple[str, list[object], slice]] = []
    start = 1
    for f in factors:
        lv = _factor_levels(rows, f, declared.get(f, ()))
        k = len(lv)
        code = np.zeros((len(rows), max(k - 1, 0)))
        for i, r in enumerate(rows):
            j = next(j for j, o in enumerate(lv) if _same_level(r[f], o))
            if j < k - 1:
                code[i, j] = 1.0
            else:
                code[i, :] = -1.0
        cols.extend(code.T)
        blocks.append((f, lv, slice(start, start + k - 1)))
        start += k - 1
    return np.column_stack(cols), blocks


def _proportional_frequencies(rows: Sequence[Mapping[str, object]], factors: Sequence[str]) -> bool:
    """True when every pair of factors has n_ij = n_i n_j / n (main effects orthogonal)."""
    n = len(rows)
    for a_i, a in enumerate(factors):
        for b in factors[a_i + 1 :]:
            la, lb = _factor_levels(rows, a), _factor_levels(rows, b)
            for u in la:
                nu = sum(1 for r in rows if _same_level(r[a], u))
                for v in lb:
                    nv = sum(1 for r in rows if _same_level(r[b], v))
                    nuv = sum(1 for r in rows if _same_level(r[a], u) and _same_level(r[b], v))
                    if abs(nuv * n - nu * nv) > 1e-9:
                        return False
    return True


def _jsonable(v: object) -> object:
    if isinstance(v, (np.integer, np.floating)):
        return v.item()
    return v


def _format_level(v: object, *, quote_text: bool = True) -> str:
    """A factor level for printing: ``2`` not ``2.0``, ``1.5`` as is.

    Levels read back from a spreadsheet are floats even when typed as whole
    numbers, and ``2.0`` reads as a different setting from the ``2`` the user
    typed. Whole-number floats print as integers, other floats at full
    precision, and text with quotes (``quote_text``) or bare.
    """
    if isinstance(v, (bool, np.bool_)):
        return repr(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if f.is_integer() and abs(f) < 1e15:
            return str(int(f))
        return repr(f)
    return repr(v) if quote_text else str(v)


__all__ = [
    "AnovaEffect",
    "AnovaTable",
    "FactorLevelMeans",
    "LevelMeansTable",
    "anova_report",
    "level_means",
]
