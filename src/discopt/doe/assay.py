"""Plate readings: files in, normalization, assay quality and dose-response curves.

The companions of :mod:`discopt.doe.plate`, for what happens between the plate reader
and the statistics:

* :func:`read_plates` finds the plate-shaped tables in a reader's export.
* :func:`normalize_plates` puts plates on a common scale: percent of control, percent
  inhibition, z-scores, or the B-score, which removes row and column effects by median
  polish (Brideau et al. 2003).
* :func:`plate_quality` reports Z', its robust version, SSMD (Zhang 2007), signal to
  background and the coefficients of variation of the controls.
* :func:`dose_response` fits four-parameter logistic curves to many compounds at once,
  *together with* the position effects of the plates.

Normalize or adjust?
--------------------

Normalizing first and testing later treats the estimated plate effects as if they were
known. When a layout is balanced and conditions are replicated, prefer
:func:`~discopt.doe.plate_analysis`, which estimates both together. The B-score assumes
that most wells do nothing (a primary screen): in a plate full of active compounds the
median polish removes part of the signal.
"""

from __future__ import annotations

import csv
import math
import re
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from discopt.doe.plate import (
    SAMPLE,
    PlateLayout,
    _is_number,
    _RESERVED,
    _key,
    _number_by_first_use,
    _orthonormal,
    _position_matrix,
    _row_name,
)

__all__ = [
    "DoseResponse",
    "dose_response",
    "normalize_plates",
    "plate_quality",
    "read_plates",
]

_MAD = 1.4826  # median absolute deviation to standard deviation, for normal data


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def _cell(text: str) -> Any:
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return text


def read_plates(path: str | Path, *, sep: str | None = None) -> dict[str, list[list[Any]]]:
    """Read every plate-shaped table in a text file.

    A table is a line of column numbers 1, 2, 3, ... followed by lines that start with the
    row letters A, B, C, .... That covers :meth:`PlateLayout.to_plate_csv`, the format of the
    R package ``plater``, and most plate-reader exports; other lines are skipped.

    Parameters
    ----------
    path : str or Path
        A comma-, semicolon- or tab-separated file.
    sep : str, optional
        The separator; found from the file by default.

    Returns
    -------
    dict of str to grid
        Tables in file order, named by the cell left of the column numbers, or else by the
        last text line above the table, or else ``"plate 1"``, ``"plate 2"``, .... A repeated
        name gets ``" (2)"``. Numbers are floats, empty cells None, other cells text. For a
        numeric plate pass the grid to :meth:`PlateLayout.with_response`; for several,
        ``dict(enumerate(tables.values(), start=1))``.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    if sep is None:
        headers = [ln for ln in text.splitlines() if re.search(r"(?<!\d)1\W+2\W+3(?!\d)", ln)]
        sample = "\n".join(headers) or text
        sep = max(",;\t", key=sample.count)
    lines = [[c.strip() for c in row] for row in csv.reader(text.splitlines(), delimiter=sep)]
    out: dict[str, list[list[Any]]] = {}
    title = ""
    i = 0
    while i < len(lines):
        row = lines[i]
        start = next((k for k, c in enumerate(row) if c in ("1", "01", "1.0")), None)
        n = 0
        if start is not None and start > 0:
            while start + n < len(row) and _cell(row[start + n]) == n + 1:
                n += 1
        grid: list[list[Any]] = []
        if n >= 2 and start is not None:
            j = i + 1
            while j < len(lines):
                label = lines[j][start - 1] if len(lines[j]) >= start else ""
                if label.upper() != _row_name(len(grid)):
                    break
                cells = lines[j][start : start + n]
                grid.append([_cell(c) for c in cells + [""] * (n - len(cells))])
                j += 1
        if len(grid) >= 2:
            name = row[start - 1] if start else ""
            name = name if name and name != "<>" else title or f"plate {len(out) + 1}"
            unique, k = name, 2
            while unique in out:
                unique, k = f"{name} ({k})", k + 1
            out[unique] = grid
            title = ""
            i = j
            continue
        words = " ".join(c for c in row if c)
        title = words or title
        i += 1
    if not out:
        raise ValueError(
            f"no plate-shaped table in {path}: expected a line of column numbers 1, 2, 3, ... "
            "followed by lines starting with A, B, C, ..."
        )
    return out


# ---------------------------------------------------------------------------
# Normalization and quality
# ---------------------------------------------------------------------------


def _readings(layout: PlateLayout, response: str) -> np.ndarray:
    if not isinstance(layout, PlateLayout):
        raise TypeError("layout must be a PlateLayout, with readings from with_response()")
    if not any(response in r for r in layout.rows):
        raise ValueError(f"no column {response!r}; add the readings with layout.with_response(...)")
    values = [r.get(response) for r in layout.rows]
    return np.array([math.nan if v is None else float(v) for v in values])


def _control_wells(layout: PlateLayout, name: str | None, what: str, method: str) -> np.ndarray:
    if name is None:
        raise ValueError(f"method {method!r} needs {what}=, the name of a control")
    if name not in layout.controls:
        raise ValueError(f"{name!r} is not a control of this layout {list(layout.controls)}")
    return np.array([r["role"] == name for r in layout.rows])


def _median_polish(
    y: np.ndarray, row: np.ndarray, col: np.ndarray, tol: float = 1e-6
) -> tuple[float, dict[int, float], dict[int, float]]:
    """Tukey's median polish on the wells given: overall, row and column effects."""
    e = y.copy()
    rows, cols = {int(k): 0.0 for k in row}, {int(k): 0.0 for k in col}
    scale = float(np.abs(y - np.median(y)).sum()) or 1.0
    for _ in range(100):
        before = e.copy()
        for effects, index in ((rows, row), (cols, col)):
            for k in effects:
                m = float(np.median(e[index == k]))
                effects[k] += m
                e[index == k] -= m
        if np.abs(e - before).sum() < tol * scale:
            break
    r0, c0 = (float(np.median(list(x.values()))) for x in (rows, cols))
    return (
        r0 + c0,
        {k: v - r0 for k, v in rows.items()},
        {k: v - c0 for k, v in cols.items()},
    )


def normalize_plates(
    layout: PlateLayout,
    response: str = "y",
    *,
    method: str,
    positive: str | None = None,
    negative: str | None = None,
    name: str | None = None,
) -> PlateLayout:
    """Put the readings of each plate on a common scale.

    Parameters
    ----------
    layout : PlateLayout
        With readings in the column ``response``.
    method : str
        * ``"percent_control"``: 100 at the mean of the ``negative`` (untreated) control.
        * ``"percent_inhibition"``: 0 at the mean of the ``negative`` control and 100 at the
          mean of the ``positive`` (fully inhibited) control.
        * ``"zscore"``: distance from the mean of the plate's sample wells, in their SDs.
        * ``"robust_zscore"``: the same with the median and the scaled median absolute
          deviation, so that hits do not widen the scale.
        * ``"bscore"``: what is left after a median polish removes row and column effects,
          over its scaled median absolute deviation. For screens in which most wells do
          nothing. The effects are estimated on the sample wells.
    positive, negative : str, optional
        Names of the controls.
    name : str, optional
        Name of the new column; ``"<response>_<method>"`` by default.

    Returns
    -------
    PlateLayout
        A copy with the new column, None where there is no reading. A control well in a row
        or column without a sample has no B-score.
    """
    methods = ("percent_control", "percent_inhibition", "zscore", "robust_zscore", "bscore")
    if method not in methods:
        raise ValueError(f"method must be one of {methods}, got {method!r}")
    y = _readings(layout, response)
    ok = np.isfinite(y)
    sample = np.array([r["role"] == SAMPLE for r in layout.rows])
    neg = pos = sample
    if method.startswith("percent"):
        neg = _control_wells(layout, negative, "negative", method)
    if method == "percent_inhibition":
        pos = _control_wells(layout, positive, "positive", method)
    index = np.array([layout._index(r) for r in layout.rows])
    out = np.full(len(y), math.nan)

    def need(mask: np.ndarray, n: int, what: str, plate: int) -> np.ndarray:
        if np.count_nonzero(mask) < n:
            raise ValueError(f"plate {plate + 1} has fewer than {n} readings of {what}")
        return y[mask]

    for p in range(layout.n_plates):
        on = (index[:, 0] == p) & ok
        if method == "percent_control":
            low = float(need(on & neg, 1, f"{negative!r}", p).mean())
            shift, scale = 0.0, low / 100
        elif method == "percent_inhibition":
            shift = float(need(on & neg, 1, f"{negative!r}", p).mean())
            scale = (float(need(on & pos, 1, f"{positive!r}", p).mean()) - shift) / 100
        else:
            s = need(on & sample, 3, "samples", p)
            if method == "zscore":
                shift, scale = float(s.mean()), float(s.std(ddof=1))
            elif method == "robust_zscore":
                shift = float(np.median(s))
                scale = _MAD * float(np.median(np.abs(s - shift)))
            else:
                use = on & sample
                overall, rows, cols = _median_polish(s, index[use, 1], index[use, 2])
                effect = np.array(
                    [
                        overall + rows.get(int(i), math.nan) + cols.get(int(j), math.nan)
                        for _, i, j in index
                    ]
                )
                left = y - effect
                scale = _MAD * float(np.median(np.abs(left[use] - np.median(left[use]))))
                if not scale > 0:
                    raise ValueError(f"plate {p + 1}: the readings have no spread to scale by")
                out[on] = left[on] / scale
                continue
        if scale == 0:
            raise ValueError(f"plate {p + 1}: the readings have no spread to scale by")
        out[on] = (y[on] - shift) / scale
    column = name or f"{response}_{method}"
    if column in _RESERVED or column in layout.factors or column == response:
        what = (
            "holds the readings being normalized"
            if column == response
            else "is a factor of the design"
            if column in layout.factors
            else "is the layout's own"
        )
        raise ValueError(
            f"name={column!r} {what}; normalizing into it would replace what it holds, "
            "so choose another name"
        )
    return replace(
        layout,
        rows=[{**r, column: None if math.isnan(v) else float(v)} for r, v in zip(layout.rows, out)],
    )


def plate_quality(
    layout: PlateLayout, response: str = "y", *, positive: str, negative: str
) -> list[dict[str, float]]:
    """How well the two controls are separated on each plate.

    Returns
    -------
    list of dict
        One per plate, with

        * ``z_prime``: ``1 - 3 (s_pos + s_neg) / |mean_pos - mean_neg|``; above 0.5 is
          usually called an excellent assay.
        * ``robust_z_prime``: the same from medians and scaled MADs, for controls with
          outliers.
        * ``ssmd``: ``(mean_pos - mean_neg) / sqrt(s_pos^2 + s_neg^2)``, the strictly
          standardized mean difference. Its sign is the direction of the effect.
        * ``signal_to_background``: ``mean_pos / mean_neg``.
        * ``cv_positive``, ``cv_negative``: coefficients of variation, in percent.

        A ratio with a zero denominator is NaN.
    """
    y = _readings(layout, response)
    masks = [_control_wells(layout, n, "", "") for n in (positive, negative)]
    plate = np.array([r["plate"] for r in layout.rows])

    def ratio(a: float, b: float) -> float:
        return a / b if b != 0 else math.nan

    out = []
    for p in range(1, layout.n_plates + 1):
        a, b = (y[m & (plate == p) & np.isfinite(y)] for m in masks)
        if min(len(a), len(b)) < 2:
            raise ValueError(f"plate {p}: each control needs at least 2 readings in {response!r}")
        ma, mb, sa, sb = (float(v) for v in (a.mean(), b.mean(), a.std(ddof=1), b.std(ddof=1)))
        qa, qb = float(np.median(a)), float(np.median(b))
        ra, rb = (
            _MAD * float(np.median(np.abs(x - q))) for x, q in ((a, qa), (b, qb))
        )  # fmt: skip
        out.append(
            {
                "plate": p,
                "z_prime": 1 - ratio(3 * (sa + sb), abs(ma - mb)),
                "robust_z_prime": 1 - ratio(3 * (ra + rb), abs(qa - qb)),
                "ssmd": ratio(ma - mb, math.hypot(sa, sb)),
                "signal_to_background": ratio(ma, mb),
                "cv_positive": 100 * ratio(sa, abs(ma)),
                "cv_negative": 100 * ratio(sb, abs(mb)),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Dose-response
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DoseResponse:
    """Four-parameter logistic fits from :func:`dose_response`.

    Attributes
    ----------
    curves : list of dict
        One per group, in the order of the design, with the ``group`` settings and ``ec50``, ``ec50_low``,
        ``ec50_high`` (confidence limits, symmetric in the logarithm), ``log10_ec50``,
        ``se_log10_ec50``, ``hill``, ``bottom``, ``top``, ``n``, and ``note``: empty, or why the
        EC50 should not be trusted (outside the doses tested, or not determined).
        ``bottom`` is the response at dose zero and ``top`` that at a saturating dose, so an
        inhibitor has ``top < bottom`` and ``hill`` is always positive.
    sigma : float
        Residual standard deviation, common to all curves.
    df : int
    """

    curves: list[dict[str, Any]]
    sigma: float
    df: int
    dose: str
    group: tuple[str, ...]

    def predict(self, dose: Any, curve: int = 0) -> np.ndarray:
        """Response of ``curves[curve]`` at the given doses, without position effects."""
        c = self.curves[curve]
        s = _logistic(np.atleast_1d(np.asarray(dose, dtype=float)), c["log10_ec50"], c["hill"])
        return np.asarray(c["bottom"] + (c["top"] - c["bottom"]) * s)

    def summary(self) -> str:
        lines = [f"residual SD {self.sigma:.4g} ({self.df} df)"]
        for c in self.curves:
            label = ", ".join(f"{g}={c[g]}" for g in self.group) or "all"
            lines.append(
                f"{label}: EC50 {c['ec50']:.3g} [{c['ec50_low']:.3g}, {c['ec50_high']:.3g}], "
                f"hill {c['hill']:.2f}, {c['bottom']:.4g} to {c['top']:.4g}"
                + (f"  ({c['note']})" if c["note"] else "")
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _logistic(x: np.ndarray, log_ec50: Any, hill: Any) -> np.ndarray:
    """``x^h / (x^h + EC50^h)``; zero at dose zero."""
    with np.errstate(divide="ignore"):
        z = hill * (np.log10(x) - log_ec50) * math.log(10)
    return np.asarray(1 / (1 + np.exp(-np.clip(z, -500, 500))) * (x > 0))


def dose_response(
    layout: PlateLayout,
    response: str = "y",
    *,
    dose: str,
    group: str | Sequence[str] = (),
    position: Sequence[str] = ("surface",),
    per_plate: bool = True,
    shared: Sequence[str] = (),
    use_controls: Mapping[str, str] | None = None,
    confidence: float = 0.95,
) -> DoseResponse:
    """Fit a dose-response curve per compound, together with the position effects.

    The model is ``bottom + (top - bottom) x^h / (x^h + EC50^h)`` for each group, plus
    plate and position effects common to all groups, fitted in one nonlinear least-squares
    problem. The uncertainty of the position effects is thus part of the confidence limits
    of the EC50, which a correction made beforehand would leave out.

    Parameters
    ----------
    layout : PlateLayout
        With readings in the column ``response``.
    dose : str
        The factor that is the dose: zero or positive, in linear units.
    group : str or sequence of str, optional
        The factors that identify a curve, such as ``"compound"``.
    position : sequence of ``"row"``, ``"column"``, ``"edge"``, ``"surface"``
        Position effects, as in :func:`~discopt.doe.plate_analysis`. The default is a smooth
        quadratic surface; ``()`` keeps only a shift per plate.
    per_plate : bool, default True
        Give each plate its own position effects.
    shared : sequence of ``"bottom"``, ``"top"``, ``"hill"``, optional
        Parameters common to all curves. Sharing ``"bottom"`` is natural when dose zero is
        the same for every compound.
    use_controls : mapping control -> ``"bottom"`` or ``"top"``, optional
        Controls that measure an asymptote, e.g. ``{"dmso": "bottom", "kill": "top"}``. Needs
        that parameter in ``shared``. They also help to estimate the position effects.
    confidence : float, default 0.95

    Returns
    -------
    DoseResponse
    """
    from scipy.optimize import least_squares
    from scipy.stats import t as t_dist

    groups = (group,) if isinstance(group, str) else tuple(group)
    position = (position,) if isinstance(position, str) else tuple(position)
    if bad := [p for p in position if p not in ("row", "column", "edge", "surface")]:
        raise ValueError(f"unknown position term(s) {bad}")
    if bad := [c for c in (dose, *groups) if c not in layout.rows[0]]:
        raise ValueError(f"column(s) {bad} are not in the layout; it has {list(layout.rows[0])}")
    shared = (shared,) if isinstance(shared, str) else tuple(shared)
    if bad := [s for s in shared if s not in ("bottom", "top", "hill")]:
        raise ValueError(f"cannot share {bad}; choose from 'bottom', 'top', 'hill'")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
    anchors = dict(use_controls or {})
    for c, what in anchors.items():
        _control_wells(layout, c, "", "")
        if what not in ("bottom", "top") or what not in shared:
            raise ValueError(f"use_controls: {c!r} needs 'bottom' or 'top', named in shared=")

    every = _readings(layout, response)
    keep = [
        i
        for i, r in enumerate(layout.rows)
        if math.isfinite(every[i]) and (r["role"] == SAMPLE or r["role"] in anchors)
    ]
    rows = [layout.rows[i] for i in keep]
    y = every[keep]
    sample = np.array([r["role"] == SAMPLE for r in rows], dtype=bool)
    if not sample.any():
        raise ValueError(f"no sample well has a reading in {response!r}")
    if any(not _is_number(r[dose]) or r[dose] < 0 for r in rows if r["role"] == SAMPLE):
        raise ValueError(f"every {dose!r} must be a number >= 0, not its logarithm")
    x = np.array([float(r[dose]) if s else 0.0 for r, s in zip(rows, sample)])
    keys = [_key(r, groups) for r, s in zip(rows, sample) if s]
    g = np.zeros(len(rows), dtype=int)
    g[sample] = _number_by_first_use(keys)
    G = int(g.max()) + 1
    first = {int(k): next(r for r, j, s in zip(rows, g, sample) if s and j == k) for k in range(G)}
    for k in range(G):
        n_dose = len(set(x[sample & (g == k)]))
        need = 1 + sum(s not in shared for s in ("bottom", "top", "hill"))
        if n_dose < need or not np.any(x[sample & (g == k)] > 0):
            label = {f: first[k][f] for f in groups} or "the data"
            raise ValueError(f"{label} has {n_dose} dose(s); this curve needs at least {need}")

    # Position effects, as an orthonormal basis free of the overall mean.
    N = _position_matrix(layout, rows, position, per_plate)[0]
    N = _orthonormal(N - N.mean(axis=0)) * math.sqrt(len(y))

    # Parameters: log10 EC50 per curve, then hill, bottom, top (per curve or shared), then N.
    at = {}
    size = G
    for name in ("hill", "bottom", "top"):
        at[name] = np.full(G, size) if name in shared else size + np.arange(G)
        size += 1 if name in shared else G
    n_curve = size
    row_index = np.arange(len(y))
    on_bottom = np.array([anchors.get(r["role"]) == "bottom" for r in rows])
    on_top = np.array([anchors.get(r["role"]) == "top" for r in rows])
    if len(y) <= n_curve + N.shape[1]:
        raise ValueError(
            f"{len(y)} readings cannot determine {n_curve} curve and {N.shape[1]} position "
            "parameters; use fewer position terms or share curve parameters"
        )

    def parts(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = _logistic(x, q[g], np.exp(q[at["hill"][g]]))
        s = np.where(on_bottom, 0.0, np.where(on_top, 1.0, s))
        return s, q[at["bottom"][g]], q[at["top"][g]]

    def residual(q: np.ndarray) -> np.ndarray:
        s, bottom, top = parts(q)
        return np.asarray(bottom + (top - bottom) * s + N @ q[n_curve:] - y)

    def jacobian(q: np.ndarray) -> np.ndarray:
        s, bottom, top = parts(q)
        h = np.exp(q[at["hill"][g]])
        slope = (top - bottom) * s * (1 - s) * math.log(10)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.where(x > 0, np.log10(x) - q[g], 0.0)
        J = np.zeros((len(y), n_curve + N.shape[1]))
        J[row_index, g] = -h * slope * sample
        J[row_index, at["hill"][g]] = h * u * slope * sample
        J[row_index, at["bottom"][g]] = 1 - s
        J[row_index, at["top"][g]] = s
        J[:, n_curve:] = N
        return J

    # Start from the best of a grid of EC50s and slopes, the rest being linear. The
    # position effects are swept out first with a mean per group and dose.
    cell = np.array(_number_by_first_use(zip(g, x, sample, on_top)))
    base = np.hstack([np.eye(cell.max() + 1)[cell], N])
    fit = np.linalg.lstsq(base, y, rcond=None)[0]
    z = y - N @ fit[cell.max() + 1 :]
    positive = x[sample & (x > 0)]
    lo, hi = math.log10(positive.min()), math.log10(positive.max())
    q0 = np.zeros(n_curve + N.shape[1])
    q0[n_curve:] = fit[cell.max() + 1 :]
    hills = []
    ends: dict[str, list[float]] = {"bottom": [], "top": []}
    for k in range(G):
        use = sample & (g == k)
        best = (math.inf, lo, 1.0, 0.0, 0.0)
        for c in np.linspace(lo, hi, 25):
            for h in (0.5, 1.0, 2.0, 4.0):
                s = _logistic(x[use], c, h)
                A = np.column_stack([1 - s, s])
                coef, *_ = np.linalg.lstsq(A, z[use], rcond=None)
                rss = float(((z[use] - A @ coef) ** 2).sum())
                if rss < best[0] * (1 - 1e-9):
                    best = (rss, float(c), h, float(coef[0]), float(coef[1]))
        q0[k] = best[1]
        hills.append(math.log(best[2]))
        ends["bottom"].append(best[3])
        ends["top"].append(best[4])
    for name, start in (("hill", hills), ("bottom", ends["bottom"]), ("top", ends["top"])):
        q0[at[name]] = float(np.median(start)) if name in shared else start
    lower, upper = np.full(len(q0), -np.inf), np.full(len(q0), np.inf)
    lower[:G], upper[:G] = lo - 3, hi + 3
    lower[at["hill"]], upper[at["hill"]] = math.log(0.05), math.log(20)
    sol = least_squares(residual, q0, jac=jacobian, bounds=(lower, upper), x_scale="jac",
                        max_nfev=500)  # fmt: skip
    q = sol.x
    J = jacobian(q)
    df = len(y) - len(q)
    sigma = math.sqrt(float((sol.fun**2).sum()) / df)
    # Scale the columns first: a curve that is flat has columns near zero.
    norm = np.linalg.norm(J, axis=0)
    dead = norm < 1e-10 * norm.max()
    norm[dead] = 1.0
    U, sv, Vt = np.linalg.svd(J / norm, full_matrices=False)
    good = sv > 1e-8 * sv[0]
    cov_diag = ((Vt[good].T / sv[good]) ** 2).sum(axis=1) / norm**2
    loose = ((Vt[~good] ** 2).sum(axis=0) > 1e-6) | dead
    tq = float(t_dist.ppf(0.5 + confidence / 2, df))
    curves = []
    for k in range(G):
        se = math.inf if loose[k] else sigma * math.sqrt(float(cov_diag[k]))
        used = x[sample & (g == k)]
        a, b = math.log10(used[used > 0].min()), math.log10(used.max())
        note = ""
        if not se < 1:
            note = "EC50 not determined"
        elif not a <= q[k] <= b:
            note = "EC50 outside the doses tested"
        elif np.any((q[[k, at["hill"][k]]] <= lower[[k, at["hill"][k]]] + 1e-9)
                    | (q[[k, at["hill"][k]]] >= upper[[k, at["hill"][k]]] - 1e-9)):  # fmt: skip
            note = "slope at its limit"
        half = tq * se
        curves.append(
            {
                **{f: first[k][f] for f in groups},
                "ec50": 10.0 ** float(q[k]),
                "ec50_low": 10.0 ** float(q[k] - half) if half < 300 else 0.0,
                "ec50_high": 10.0 ** float(q[k] + half) if half < 300 else math.inf,
                "log10_ec50": float(q[k]),
                "se_log10_ec50": se,
                "hill": math.exp(float(q[at["hill"][k]])),
                "bottom": float(q[at["bottom"][k]]),
                "top": float(q[at["top"][k]]),
                "n": int(np.count_nonzero(sample & (g == k))),
                "note": note,
            }
        )
    curves = [curves[k] for k in sorted(range(G), key=lambda k: min(
        r["run"] for r, j, s in zip(rows, g, sample) if s and j == k))]  # fmt: skip
    if not sol.success:
        warnings.warn(f"the dose-response fit did not converge: {sol.message}", stacklevel=2)
    return DoseResponse(curves=curves, sigma=sigma, df=df, dose=dose, group=groups)
