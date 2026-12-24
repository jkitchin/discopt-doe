"""Well plates: put a design on 96- or 384-well plates, and analyse what comes back.

Every other design function in the package answers *which conditions to run*.
On a plate there is a second question, *which well each condition goes in*, and
it matters as much. Wells differ: the edge evaporates and warms first, a reader
or dispenser drifts across columns, and one plate never quite repeats another.
If a condition fills one row, its effect cannot be told from that row's.

:func:`plate_layout` takes any existing design and assigns its runs to wells.
Replicates of a condition are spread over plates, rows, columns and the edge,
and for factors (replicated or not) their settings are kept uncorrelated with
position. It searches by pairwise swaps from a random start, so each ``seed``
gives a different, similarly balanced layout. It handles controls (counts to
place, or fixed wells), excluded wells, replicate copies, several plates, and
factors that belong to a whole plate (``plate_by``).

:func:`plate_analysis` is the analysis that goes with it. It fits plate, row and
column effects together with the conditions (or a polynomial in the factors), so
that the position effects are removed instead of inflating the noise. A factor
set once per plate, such as an incubation temperature, is tested against the
variation *between plates*: 96 wells at one temperature are one replicate of
that temperature, not 96.

Why adjust as well as randomize
-------------------------------

Randomizing alone makes the comparison fair, but leaves the position effects in
the noise. Balancing alone makes it precise, but an analysis that ignores
position then reports a noise level that is too large. The two functions are
meant to be used together: analyse a balanced layout with its position terms.

Row and column effects cost degrees of freedom (18 on a full 96-well plate). When
few wells are used, drop them with ``position=()`` or keep only the ones that
matter, e.g. ``position=("edge",)``, or fit a smooth ``position=("surface",)``.

:meth:`PlateLayout.worklist` lists the transfers for a liquid handler, and
:func:`z_prime` scores an assay from its controls (Zhang, Chung & Oldenburg 1999).
"""

from __future__ import annotations

import csv
import json
import math
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from discopt.doe._seed import SeedLike, normalize_seed
from discopt.doe.anova import AnovaEffect, AnovaTable

__all__ = [
    "PlateAnalysis",
    "PlateLayout",
    "plate_analysis",
    "plate_layout",
    "z_prime",
]

PLATE_SHAPES: dict[int, tuple[int, int]] = {
    6: (2, 3),
    12: (3, 4),
    24: (4, 6),
    48: (6, 8),
    96: (8, 12),
    384: (16, 24),
    1536: (32, 48),
}

SAMPLE = "sample"
_RESERVED = ("plate", "well", "row", "column", "role", "condition", "run")
_BOOKKEEPING = {
    "replicate",
    "sub_replicate",
    "run_order",
    "is_center",
    "block",
    "whole_plot",
    "run_id",
    "batch",
    "measured_at",
}
_POSITION = ("row", "column", "edge", "surface")

# Cost of two touching wells with the same content, over the number of wells. One
# misplaced replicate costs the balance criterion a few tenths of the same unit.
_APART = 0.4
# Largest (conditions^2 x wells) for which the layout is refined on the exact variance.
_REFINE_LIMIT = 3e7

Well = tuple[int, int]


# ---------------------------------------------------------------------------
# Wells
# ---------------------------------------------------------------------------


def _row_name(r: int) -> str:
    return chr(65 + r) if r < 26 else chr(64 + r // 26) + chr(65 + r % 26)


def _row_index(name: str) -> int:
    n = 0
    for ch in name.upper():
        n = n * 26 + ord(ch) - 64
    return n - 1


def _well_name(w: Well, pad: bool = False) -> str:
    return f"{_row_name(w[0])}{w[1] + 1:02d}" if pad else f"{_row_name(w[0])}{w[1] + 1}"


def _edge_distance(w: Well, shape: tuple[int, int]) -> int:
    return min(w[0], w[1], shape[0] - 1 - w[0], shape[1] - 1 - w[1])


def _is_edge(w: Well, shape: tuple[int, int]) -> bool:
    return _edge_distance(w, shape) == 0


def _parse_well(text: str, shape: tuple[int, int]) -> Well:
    m = re.fullmatch(r"([A-Za-z]{1,2})0*([1-9]\d*)", text.strip())
    if not m:
        raise ValueError(f"cannot read well {text!r}; write it like 'A1' or 'H12'")
    w = (_row_index(m[1]), int(m[2]) - 1)
    if w[0] >= shape[0] or w[1] >= shape[1]:
        raise ValueError(f"well {text!r} is not on a {shape[0]} x {shape[1]} plate")
    return w


def _expand_wells(spec: str | Iterable[str], shape: tuple[int, int]) -> list[Well]:
    """Wells named by ``"A1"``, ``"A1:B12"``, ``"A"``, ``"12"``, ``"edge"`` or ``"edge:2"``."""
    items = [spec] if isinstance(spec, str) else list(spec)
    out: list[Well] = []
    for item in items:
        for part in str(item).split(","):
            p = part.strip()
            if ring := re.fullmatch(r"edge(?::([1-9]\d*))?", p.lower()):
                depth = int(ring[1] or 1)
                wells = [w for w in np.ndindex(*shape) if _edge_distance(w, shape) < depth]
            elif ":" in p:
                a, b = (_parse_well(q, shape) for q in p.split(":", 1))
                wells = [
                    (r, c)
                    for r in range(min(a[0], b[0]), max(a[0], b[0]) + 1)
                    for c in range(min(a[1], b[1]), max(a[1], b[1]) + 1)
                ]
            elif p.isdigit():
                # Checked here rather than through ``_parse_well(f"A{p}")``, which
                # used to report the synthesized name: a user who wrote '999' was
                # told about 'A999', and one who wrote 'abc' about 'abc1'.
                c = int(p) - 1
                if not 0 <= c < shape[1]:
                    raise ValueError(f"column {p!r} is not on a {shape[0]} x {shape[1]} plate")
                wells = [(r, c) for r in range(shape[0])]
            elif p.isalpha():
                if len(p) > 2:
                    raise ValueError(
                        f"cannot read {p!r}; a row is one or two letters ('A', 'AB'), "
                        "a well is a letter and a number ('A1', 'H12')"
                    )
                r = _row_index(p)
                if r >= shape[0]:
                    raise ValueError(f"row {p!r} is not on a {shape[0]} x {shape[1]} plate")
                wells = [(r, c) for c in range(shape[1])]
            else:
                wells = [_parse_well(p, shape)]
            out.extend((int(r), int(c)) for r, c in wells)
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------------------
# Reading a design
# ---------------------------------------------------------------------------


def _plain(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else v


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _design_rows(design: Any) -> list[dict[str, Any]]:
    """The runs of a design object, a result object, a DataFrame or a list of mappings."""
    source: Any = None
    for attr in ("rows", "designs", "next_designs"):
        value = getattr(design, attr, None)
        if isinstance(value, (list, tuple)):
            source = value
            break
    if source is None:
        if callable(getattr(design, "to_dict", None)) and hasattr(design, "columns"):
            source = design.to_dict("records")
        elif isinstance(design, Mapping) or isinstance(design, (str, bytes)):
            raise TypeError("design must hold several runs: pass a list of {factor: value} dicts")
        else:
            source = list(design)
    if not source:
        raise ValueError("the design has no runs")
    if not all(isinstance(r, Mapping) for r in source):
        raise TypeError(
            "every run must be a {factor: value} mapping; turn an array into a list of dicts first"
        )
    rows = [{str(k): _plain(v) for k, v in r.items()} for r in source]
    columns = set(rows[0])
    if any(set(r) != columns for r in rows):
        raise ValueError("every run must have the same columns")
    clash = [c for c in rows[0] if c in _RESERVED]
    if clash:
        raise ValueError(f"column name(s) {clash} are used by the plate layout; rename them")
    return rows


def _key(row: Mapping[str, Any], names: Sequence[str]) -> tuple[Any, ...]:
    """Hashable settings; floats are compared to 12 digits, so 0.1 + 0.2 is 0.3."""
    return tuple(float(f"{row[n]:.12g}") if _is_number(row[n]) else row[n] for n in names)


def _number_by_first_use(keys: Iterable[Any]) -> list[int]:
    seen: dict[Any, int] = {}
    return [seen.setdefault(k, len(seen)) for k in keys]


def _factor_columns(rows: Sequence[Mapping[str, Any]], name: str) -> tuple[list[str], np.ndarray]:
    """Coded column(s) of one factor: -1..1 for numbers, sum-to-zero for categories."""
    values = [r[name] for r in rows]
    if all(_is_number(v) for v in values):
        x = np.array(values, dtype=float)
        lo, hi = float(x.min()), float(x.max())
        if hi == lo:
            return [], np.zeros((len(rows), 0))
        return [name], ((x - (lo + hi) / 2) / ((hi - lo) / 2))[:, None]
    levels = list(dict.fromkeys(values))
    X = np.array([[float(v == lev) for lev in levels[:-1]] for v in values]).reshape(
        len(rows), len(levels) - 1
    )
    X[[i for i, v in enumerate(values) if v == levels[-1]]] = -1.0
    return [f"{name}[{lev}]" for lev in levels[:-1]], X


# ---------------------------------------------------------------------------
# Balancing by swaps
# ---------------------------------------------------------------------------


def _balance(
    treatment: np.ndarray,
    weight: np.ndarray,
    F: np.ndarray,
    groupings: Sequence[np.ndarray],
    blocks: np.ndarray,
    rng: np.random.Generator,
    near: np.ndarray | None = None,
    apart: np.ndarray | None = None,
    max_sweeps: int = 30,
) -> tuple[np.ndarray, float]:
    """Order the contents over the slots so that position explains little of them.

    The criterion is the sum of squares between the levels of each grouping (row,
    column, ...), over the weighted indicators of ``treatment`` and the columns of
    ``F``. ``apart`` adds a cost, per treatment, for each pair of neighbouring slots that
    hold it; ``near`` lists the neighbours of each slot, padded with -1. Contents are exchanged only between slots of one block. Returns the
    content of each slot and the criterion.
    """
    n = len(treatment)
    slots = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    order = np.arange(n)
    for s in slots:
        order[s] = rng.permutation(order[s])
    t, X = treatment[order], F[order]
    used = [np.unique(g, return_inverse=True)[1] for g in groupings]
    used = [g for g in used if g.max(initial=0) > 0]
    sizes = [np.bincount(g).astype(float) for g in used]
    counts = [np.zeros((len(m), len(weight))) for m in sizes]
    sums = [np.zeros((len(m), F.shape[1])) for m in sizes]
    for g, N, S in zip(used, counts, sums):
        np.add.at(N, (g, t), 1.0)
        np.add.at(S, g, X)
    touching = np.zeros((n + 1, len(weight)))  # neighbours of a slot, by treatment
    if near is not None and apart is not None:
        for i in range(n):
            touching[near[i], t[i]] += 1.0
        touching[-1] = 0.0
    for _ in range(max_sweeps):
        moved = False
        for s in slots:
            for i in rng.permutation(s):
                ti, tj = t[i], t[s]
                wi, wj = weight[ti], weight[tj]
                D = X[s] - X[i]
                d2 = np.einsum("ij,ij->i", D, D)
                gain = np.zeros(len(s))
                for g, m, N, S in zip(used, sizes, counts, sums):
                    a, b = g[i], g[s]
                    up = wj * (2 * N[a, tj] + 1) - wi * (2 * N[a, ti] - 1)
                    down = wi * (2 * N[b, ti] + 1) - wj * (2 * N[b, tj] - 1)
                    delta = np.where(ti == tj, 0.0, up / m[a] + down / m[b])
                    delta += (2 * D @ S[a] + d2) / m[a]
                    delta += (d2 - 2 * np.einsum("ij,ij->i", D, S[b])) / m[b]
                    gain += np.where(a == b, 0.0, delta)
                if near is not None and apart is not None:
                    adjacent = np.isin(s, near[i])
                    gain += np.where(
                        ti == tj,
                        0.0,
                        apart[ti] * (touching[s, ti] - adjacent - touching[i, ti])
                        + apart[tj] * (touching[i, tj] - adjacent - touching[s, tj]),
                    )
                k = int(np.argmin(gain))
                if gain[k] >= -1e-10:
                    continue
                j = s[k]
                for g, N, S in zip(used, counts, sums):
                    a, b = g[i], g[j]
                    N[a, t[i]] -= 1
                    N[b, t[i]] += 1
                    N[a, t[j]] += 1
                    N[b, t[j]] -= 1
                    S[a] += X[j] - X[i]
                    S[b] += X[i] - X[j]
                if near is not None:
                    for a, b in ((i, j), (j, i)):
                        touching[near[a], t[a]] -= 1.0
                        touching[near[a], t[b]] += 1.0
                    touching[-1] = 0.0
                for arr in (order, t, X):
                    arr[[i, j]] = arr[[j, i]]
                moved = True
        if not moved:
            break
    score = 0.0
    for m, N, S in zip(sizes, counts, sums):
        score += float(((N**2) @ weight / m).sum() + ((S**2).sum(axis=1) / m).sum())
    if near is not None and apart is not None:
        score += float(apart[t] @ touching[np.arange(n), t]) / 2
    return order, score


def _refine(
    order: np.ndarray,
    treatment: np.ndarray,
    residual_makers: Sequence[np.ndarray],
    blocks: np.ndarray,
    rng: np.random.Generator,
    near: np.ndarray | None,
    apart: np.ndarray | None,
    max_sweeps: int = 20,
) -> tuple[np.ndarray, float]:
    """Swap contents to minimize the variance of the differences between treatments.

    ``residual_makers`` are the projections that remove the position effects, one per
    position model; the criterion adds up the average variances they lead to, relative to
    the variance without position effects, and the cost ``apart`` of touching replicates.
    A swap changes the information matrix of a model by a matrix of rank two, so its effect
    on the trace of the inverse is known in closed form. Slots with a negative block stay.
    Returns the order unchanged, with an infinite criterion, if treatments are confounded.
    """
    t = treatment[order]
    v, n = int(treatment.max()) + 1, len(t)
    if v < 2:
        return order, math.inf
    T = np.eye(v)[t]
    r = T.sum(axis=0)
    plain = float((1 / np.linalg.eigvalsh(np.diag(r) - np.outer(r, r) / n)[1:]).sum())
    ones = np.full((v, v), n / v**2)

    def start(A: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        G = T.T @ A
        C = G @ T
        if np.linalg.eigvalsh((C + C.T) / 2)[1] < 1e-8:
            return None
        return G, np.linalg.inv(C + ones)

    order = order.copy()
    state = [start(A) for A in residual_makers]
    if any(x is None for x in state):
        return order, math.inf
    G = [x[0] for x in state if x is not None]
    M = [x[1] for x in state if x is not None]
    MG = [m @ g for m, g in zip(M, G)]
    MMG = [m @ x for m, x in zip(M, MG)]
    M2 = [m @ m for m in M]
    touching = np.zeros((n + 1, v))
    if near is not None and apart is not None:
        for i in range(n):
            touching[near[i], t[i]] += 1.0
        touching[-1] = 0.0
    slots = {int(b): np.flatnonzero(blocks == b) for b in np.unique(blocks) if b >= 0}
    for _ in range(max_sweeps):
        moved = False
        for i in rng.permutation(np.flatnonzero(blocks >= 0)):
            s = slots[int(blocks[i])]
            a, b = t[i], t[s]  # slot i goes from a to b
            gain = np.zeros(len(s))
            for A, g, m, mg, mmg, m2 in zip(residual_makers, G, M, MG, MMG, M2):
                step = A[i, i] + A[s, s] - 2 * A[i, s]
                dd = m[b, b] + m[a, a] - 2 * m[a, b]
                dg = mg[b, i] - mg[b, s] - mg[a, i] + mg[a, s]
                gg = g[:, i] @ mg[:, i] - 2 * g[:, i] @ mg[:, s]
                gg = gg + np.einsum("ij,ij->j", g[:, s], mg[:, s])
                dd2 = m2[b, b] + m2[a, a] - 2 * m2[a, b]
                dg2 = mmg[b, i] - mmg[b, s] - mmg[a, i] + mmg[a, s]
                gg2 = mg[:, i] @ mg[:, i] - 2 * mg[:, i] @ mg[:, s]
                gg2 = gg2 + np.einsum("ij,ij->j", mg[:, s], mg[:, s])
                k12, k22 = 1 + dg, gg - step
                det = dd * k22 - k12**2
                with np.errstate(divide="ignore", invalid="ignore"):
                    change = -(k22 * dd2 - 2 * k12 * dg2 + dd * gg2) / det
                gain += np.where(-det > 1e-9, change, math.inf) / plain
            if near is not None and apart is not None:
                adjacent = np.isin(s, near[i])
                gain += apart[a] * (touching[s, a] - adjacent - touching[i, a])
                gain += apart[b] * (touching[i, b] - adjacent - touching[s, b])
            gain[b == a] = 0.0
            k = int(np.argmin(gain))
            if gain[k] >= -1e-9:
                continue
            j, b = s[k], b[k]
            for q, A in enumerate(residual_makers):
                row = A[i] - A[j]
                # C + d g' + g d' + step d d', with d = e_b - e_a and g = G (e_i - e_j)
                step = row[i] - row[j]
                gij = G[q][:, i] - G[q][:, j]
                U = np.zeros((v, 2))
                U[b, 0], U[a, 0] = 1.0, -1.0
                U[:, 1] = gij
                MU = M[q] @ U
                K = np.array([[0.0, 1.0], [1.0, -step]]) + U.T @ MU
                M[q] = M[q] - MU @ np.linalg.solve(K, MU.T)
                M[q] = (M[q] + M[q].T) / 2
                G[q][b] += row
                G[q][a] -= row
                MG[q] = M[q] @ G[q]
                MMG[q] = M[q] @ MG[q]
                M2[q] = M[q] @ M[q]
            if near is not None:
                for x, y in ((i, j), (j, i)):
                    touching[near[x], t[x]] -= 1.0
                    touching[near[x], t[y]] += 1.0
                touching[-1] = 0.0
            order[[i, j]] = order[[j, i]]
            t[[i, j]] = t[[j, i]]
            moved = True
        if not moved:
            break
    score = sum(float(np.trace(m)) - v / n for m in M) / plain
    if near is not None and apart is not None:
        score += float(apart[t] @ touching[np.arange(n), t]) / 2
    return order, score


def _neighbours(slots: Sequence[tuple[int, Well]]) -> np.ndarray:
    """The up to 8 wells touching each slot on its plate, as indices padded with -1."""
    at = {slot: k for k, slot in enumerate(slots)}
    steps = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
    return np.array(
        [[at.get((p, (r + a, c + b)), -1) for a, b in steps] for p, (r, c) in slots], dtype=int
    ).reshape(len(slots), 8)


def _contents(
    rows: Sequence[Mapping[str, Any] | None], labels: Sequence[Any], factors: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(treatment, weight, F)`` for :func:`_balance`; ``None`` rows are controls.

    The replicated treatments together weigh as much as the factors together.
    """
    n = len(rows)
    treatment = np.array(_number_by_first_use(labels), dtype=int)
    r = np.bincount(treatment).astype(float)
    weight = np.where((r > 1) & (r < n), 1.0 / np.maximum(r * (1 - r / n), 1e-12), 0.0)
    weight /= max(1, np.count_nonzero(weight))
    sample = [i for i, row in enumerate(rows) if row is not None]
    parts = []
    for name in factors:
        X = _factor_columns([rows[i] for i in sample], name)[1]  # type: ignore[misc]
        X = X - X.mean(axis=0)
        ss = float((X**2).sum())
        if ss > 1e-12:
            full = np.zeros((n, X.shape[1]))
            full[sample] = X / math.sqrt(ss)
            parts.append(full)
    F = np.hstack(parts) / math.sqrt(len(parts)) if parts else np.zeros((n, 0))
    return treatment, weight, F


def _best_balance(starts: int, *args: Any) -> np.ndarray:
    return min((_balance(*args) for _ in range(starts)), key=lambda r: r[1])[0]


# ---------------------------------------------------------------------------
# The layout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlateLayout:
    """Runs assigned to wells, from :func:`plate_layout`.

    Attributes
    ----------
    rows : list of dict
        One dict per filled well, by plate and then along the rows: ``plate``
        (1-based), ``well`` (``"B7"``), ``row`` (``"B"``), ``column`` (``7``),
        ``role`` (``"sample"`` or the name of a control), ``condition`` (1-based;
        the same number for the same settings; None for controls), ``run`` (0-based
        index in the design; None for controls), and the design's own columns
        (None for controls).
    factors : tuple of str
        The factors whose settings make up a condition.
    shape : (int, int)
        Rows and columns of a plate.
    n_plates : int
    controls : tuple of str
        Names of the controls.
    excluded : tuple of str
        Wells kept out of use on every plate.
    plate_by : tuple of str
        Columns that are constant on each plate.
    """

    rows: list[dict[str, Any]]
    factors: tuple[str, ...]
    shape: tuple[int, int]
    n_plates: int
    controls: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    plate_by: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.rows)

    def _index(self, row: Mapping[str, Any]) -> tuple[int, int, int]:
        return int(row["plate"]) - 1, _row_index(row["row"]), int(row["column"]) - 1

    @property
    def empty_wells(self) -> list[tuple[int, str]]:
        """``(plate, well)`` for every usable well that was not needed."""
        taken = {self._index(r) for r in self.rows}
        out = set(_expand_wells(self.excluded, self.shape))
        return [
            (p + 1, _well_name((r, c)))
            for p, r, c in np.ndindex(self.n_plates, *self.shape)
            if (p, r, c) not in taken and (r, c) not in out
        ]

    def grid(self, column: str = "condition", plate: int = 1) -> list[list[Any]]:
        """One column of ``rows`` arranged like the plate, None where there is no value.

        With ``"condition"``, a control shows its name. A numeric column can go to
        ``matplotlib``'s ``imshow`` through ``numpy.array(grid, dtype=float)``.
        """
        self._check_plate(plate)
        if not any(column in r for r in self.rows):
            raise ValueError(f"no column {column!r}; choose from {list(self.rows[0])}")
        out: list[list[Any]] = [[None] * self.shape[1] for _ in range(self.shape[0])]
        for r in self.rows:
            p, i, j = self._index(r)
            if p == plate - 1:
                v = r.get(column)
                out[i][j] = r["role"] if column == "condition" and v is None else v
        return out

    def _check_plate(self, plate: int) -> None:
        if not 1 <= plate <= self.n_plates:
            raise ValueError(f"plate must be 1 to {self.n_plates}, got {plate}")

    def plate_map(self, column: str = "condition", plate: int = 1) -> str:
        """A text drawing of one plate; ``.`` is an empty well."""
        cells = [
            ["." if v is None else f"{v:.4g}" if isinstance(v, float) else str(v) for v in line]
            for line in self.grid(column, plate)
        ]
        head = [str(c + 1) for c in range(self.shape[1])]
        width = max(len(x) for line in [head, *cells] for x in line)
        lines = ["   " + " ".join(x.rjust(width) for x in head)]
        lines += [
            _row_name(i).ljust(2) + " " + " ".join(x.rjust(width) for x in line)
            for i, line in enumerate(cells)
        ]
        return "\n".join(lines)

    def position_r2(self) -> dict[str, float]:
        """Share of each factor's variation that plate, row and column explain.

        Zero means that the factor is orthogonal to position, so adjusting for
        position costs its estimate nothing; one means that they cannot be told
        apart (always so for a ``plate_by`` factor). A random layout gives about
        18/95 = 0.19 on a full 96-well plate.
        """
        rows = [r for r in self.rows if r["role"] == SAMPLE]
        Q = _orthonormal(_position_matrix(self, rows, ("row", "column"), True)[0])
        out = {}
        for name in self.factors:
            X = _factor_columns(rows, name)[1]
            X = X - X.mean(axis=0)
            ss = float((X**2).sum())
            out[name] = float(((Q.T @ X) ** 2).sum()) / ss if ss > 0 else 0.0
        return out

    def efficiency(self) -> float | None:
        """Precision kept when comparing conditions with position adjusted for.

        The average variance of a difference between two conditions (controls
        included) if there were no position effects to estimate, over the same with
        plate, row and column effects in the model, at equal noise. 1 is a perfect
        layout. None when some conditions cannot be compared after the adjustment,
        as for an unreplicated design, which needs a model in the factors.
        """
        labels = _number_by_first_use(
            r["role"] if r["condition"] is None else r["condition"] for r in self.rows
        )
        v = max(labels) + 1
        if v < 2:
            return None
        T = np.eye(v)[labels]
        traces = []
        P = _position_matrix(self, self.rows, ("row", "column"), True)[0]
        for N in (np.ones((len(self.rows), 1)), P):
            R = T - (Q := _orthonormal(N)) @ (Q.T @ T)
            eig = np.linalg.eigvalsh(R.T @ R)[1:]
            if eig[0] < 1e-8:
                return None
            traces.append(float((1 / eig).sum()))
        return traces[0] / traces[1]

    def summary(self) -> str:
        """What is on the plates, and how well it is balanced over them."""
        n_s = sum(r["role"] == SAMPLE for r in self.rows)
        n_c = len({r["condition"] for r in self.rows if r["role"] == SAMPLE})
        lines = [
            f"{self.n_plates} plate(s) of {self.shape[0]} x {self.shape[1]} wells: "
            f"{n_s} sample wells ({n_c} conditions), {len(self.rows) - n_s} control wells, "
            f"{len(self.empty_wells)} empty, {len(self.excluded)} excluded per plate"
        ]
        lines.append(f"touching wells with the same content: {self.neighbour_pairs()} pair(s)")
        eff = self.efficiency()
        if eff is not None:
            lines.append(f"efficiency after adjusting for plate, row and column: {eff:.3f}")
        lines.append("share of each factor explained by position (0 is best):")
        lines += [f"  {k}: {v:.3f}" for k, v in self.position_r2().items()]
        return "\n".join(lines)

    def with_response(self, values: Any, name: str = "y") -> "PlateLayout":
        """A copy with the readings added to every row as the column ``name``.

        ``values`` is what a plate reader exports: an array shaped like the plate
        (or ``(n_plates, rows, columns)``), a ``{well: value}`` mapping, or either of
        them per plate as ``{plate: ...}``. None and NaN are missing readings.
        """
        if name in _RESERVED or name in self.factors:
            raise ValueError(f"{name!r} is already a column of the layout; choose another name")
        by_plate: dict[int, Any]
        if isinstance(values, Mapping) and not all(isinstance(k, str) for k in values):
            by_plate = {int(k): v for k, v in values.items()}
        elif isinstance(values, Mapping):
            by_plate = {1: values}
        else:
            arr = np.array(values, dtype=float)
            by_plate = dict(enumerate([arr] if arr.ndim == 2 else list(arr), start=1))
        if set(by_plate) != set(range(1, self.n_plates + 1)):
            raise ValueError(f"need readings for plates 1 to {self.n_plates}, got {list(by_plate)}")
        lookup: dict[tuple[int, int, int], float] = {}
        for p, v in by_plate.items():
            if isinstance(v, Mapping):
                items = [(_parse_well(k, self.shape), x) for k, x in v.items()]
            else:
                arr = np.array(v, dtype=float)
                if arr.shape != self.shape:
                    raise ValueError(f"plate {p}: expected shape {self.shape}, got {arr.shape}")
                items = [((i, j), arr[i, j]) for i, j in np.ndindex(*self.shape)]
            for (i, j), x in items:
                if x is not None and not math.isnan(float(x)):
                    lookup[p - 1, i, j] = float(x)
        return replace(self, rows=[{**r, name: lookup.get(self._index(r))} for r in self.rows])

    def neighbour_pairs(self) -> int:
        """Pairs of touching wells (diagonals included) with the same condition or control."""
        at = {self._index(r): r["condition"] or r["role"] for r in self.rows}
        steps = ((0, 1), (1, -1), (1, 0), (1, 1))
        return sum(at.get((p, i + a, j + b)) == x for (p, i, j), x in at.items() for a, b in steps)

    def plot(self, column: str = "condition", plate: int = 1, ax: Any = None) -> Any:
        """Draw one column of a plate, as a heat map if it is numeric. Returns the axes."""
        import matplotlib.pyplot as plt

        grid = self.grid(column, plate)
        flat = [v for line in grid for v in line if v is not None]
        numeric = all(_is_number(v) for v in flat) and column not in ("condition", "run")
        if numeric:
            values = np.array(grid, dtype=float)
        else:
            order = {v: k for k, v in enumerate(sorted(set(flat), key=lambda v: (str(type(v)), v)))}
            values = np.array(
                [[math.nan if v is None else order[v] for v in line] for line in grid]
            )
        if ax is None:
            ax = plt.subplots(figsize=(0.45 * self.shape[1] + 1.5, 0.45 * self.shape[0] + 0.8))[1]
        im = ax.imshow(values, cmap="viridis" if numeric else "Pastel1", aspect="equal")
        if numeric:
            ax.figure.colorbar(im, ax=ax, label=column)
        elif self.shape[0] * self.shape[1] <= 384:
            for i, line in enumerate(grid):
                for j, v in enumerate(line):
                    if v is not None:
                        ax.text(j, i, str(v), ha="center", va="center", fontsize=7)
        ax.set_xticks(range(self.shape[1]), [str(c + 1) for c in range(self.shape[1])])
        ax.set_yticks(range(self.shape[0]), [_row_name(r) for r in range(self.shape[0])])
        ax.tick_params(length=0, labelsize=7, top=True, labeltop=True, bottom=False,
                       labelbottom=False)  # fmt: skip
        ax.set_title(f"{column}, plate {plate}")
        return ax

    def worklist(
        self,
        volumes: Sequence[str] | Mapping[str, str] = (),
        *,
        stocks: Mapping[str, float | Sequence[float]] | None = None,
        fill: str | None = None,
        total: float | None = None,
        min_volume: float = 0.0,
        control_settings: Mapping[str, Mapping[str, float]] | None = None,
        pad: bool = False,
    ) -> list[dict[str, Any]]:
        """The transfers that make up the wells, one per source and well.

        Parameters
        ----------
        volumes : sequence of str, or mapping factor -> source name
            The factors that are volumes. Their values are used as they are.
        stocks : mapping factor -> concentration(s), optional
            The factors that are final concentrations, with the concentration of their
            stock in the same unit: the volume is ``value * total / stock``. With several
            stocks of one factor, each well uses the most concentrated one whose volume
            can be dispensed, which leaves the most room for the rest.
        fill, total : str and float, optional
            The final volume, and the source that brings every well up to it.
        min_volume : float, default 0
            Smallest volume the instrument can dispense. A smaller transfer (other
            than zero) raises an error naming the wells.
        control_settings : mapping control -> {factor: value}, optional
            What the wells of a control contain, in the units of the factors (those not
            named are zero). Controls that are not listed get no transfers.
        pad : bool, default False
            Write wells as ``A01`` rather than ``A1``.

        Returns
        -------
        list of dict
            ``source``, ``plate``, ``well``, ``volume``, source by source and down the
            columns, as a multichannel head moves.
        """
        sources = dict(volumes) if isinstance(volumes, Mapping) else {v: v for v in volumes}
        levels = {
            f: sorted((float(c) for c in np.atleast_1d(np.asarray(v, dtype=float))), reverse=True)
            for f, v in (stocks or {}).items()
        }
        if both := [f for f in levels if f in sources]:
            raise ValueError(f"{both} cannot be both a volume and a concentration")
        if fill is not None and total is None:
            raise ValueError("fill needs total")
        if total is not None and fill is None and not levels:
            raise ValueError("total needs fill, or factors given as stocks")
        if levels and total is None:
            raise ValueError("stocks need total, the final volume of a well")
        if any(c <= 0 or not math.isfinite(c) for v in levels.values() for c in v):
            raise ValueError("stock concentrations must be positive")
        asked = [*sources, *levels]
        settings = {k: dict(v) for k, v in (control_settings or {}).items()}
        asked += [f for v in settings.values() for f in v if f not in asked]
        if unknown := [f for f in asked if f not in sources and f not in levels]:
            raise ValueError(f"control_settings names {unknown}, which has no volume or stock")
        if unknown := [f for f in asked if f not in self.factors]:
            raise ValueError(f"{unknown} are not factors of the layout {list(self.factors)}")
        if unknown := [c for c in settings if c not in self.controls]:
            raise ValueError(f"{unknown} are not controls of the layout {list(self.controls)}")
        if len(set(sources.values())) != len(sources) or fill in sources.values():
            raise ValueError("two transfers have the same source name")

        order: list[str] = list(sources.values())
        for f, conc in levels.items():
            order += [f"{f} {c:g}" if len(conc) > 1 else f for c in conc]
        if fill is not None:
            order.append(fill)
        found: dict[str, list[dict[str, Any]]] = {src: [] for src in order}
        if len(found) != len(order):
            raise ValueError("two transfers have the same source name")
        bad = []
        for r in sorted(self.rows, key=lambda r: (r["plate"], r["column"], self._index(r)[1])):
            if r["role"] != SAMPLE and r["role"] not in settings:
                continue
            value = r if r["role"] == SAMPLE else settings[r["role"]]
            parts = [(src, float(value.get(f, 0.0))) for f, src in sources.items()]
            for f, conc in levels.items():
                amounts = [float(value.get(f, 0.0)) * float(total or 0.0) / c for c in conc]
                k = next((k for k, v in enumerate(amounts) if v >= min_volume), len(conc) - 1)
                parts.append((f"{f} {conc[k]:g}" if len(conc) > 1 else f, amounts[k]))
            if total is not None:
                left = total - math.fsum(v for _, v in parts)
                left = 0.0 if abs(left) < 1e-9 * max(1.0, total) else left
                if fill is not None:
                    parts.append((fill, left))
                elif left < 0:
                    bad.append(f"{-left:g} over the total in plate {r['plate']} {r['well']}")
            for src, v in parts:
                if v < 0 or 0 < v < min_volume * (1 - 1e-9) or not math.isfinite(v):
                    bad.append(f"{src} {v:g} in plate {r['plate']} {r['well']}")
                elif v > 0:
                    well = _well_name(self._index(r)[1:], pad)
                    found[src].append(
                        {"source": src, "plate": r["plate"], "well": well, "volume": v}
                    )
        if bad:
            more = f" and {len(bad) - 5} more" if len(bad) > 5 else ""
            raise ValueError(
                f"volumes that cannot be dispensed (negative, or below min_volume={min_volume:g}): "
                f"{'; '.join(bad[:5])}{more}"
            )
        return [t for src in order for t in found[src]]

    def to_plate_csv(self, path: str | Path, columns: Sequence[str] = ("condition",)) -> None:
        """Write columns as plate-shaped tables, readable by :func:`~discopt.doe.read_plates`.

        One table per plate and column, headed ``column`` (or ``column plate 2``), with a
        blank line between them. For one plate, the R package ``plater`` reads the same file.
        """
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            for p in range(1, self.n_plates + 1):
                for column in columns:
                    if p > 1 or column != columns[0]:
                        writer.writerow([])
                    name = column if self.n_plates == 1 else f"{column} plate {p}"
                    writer.writerow([name, *range(1, self.shape[1] + 1)])
                    for i, line in enumerate(self.grid(column, p)):
                        writer.writerow([_row_name(i), *("" if v is None else v for v in line)])

    def to_csv(self, path: str | Path) -> None:
        """Write ``rows`` as a table, one line per filled well."""
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def save(self, path: str | Path) -> None:
        """Write the whole layout as JSON, to be read back with :meth:`load`."""
        data = {k: getattr(self, k) for k in self.__dataclass_fields__}
        Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PlateLayout":
        """Read a layout written by :meth:`save`, e.g. when the readings arrive."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: v if k == "rows" or not isinstance(v, list) else tuple(v)
                      for k, v in data.items()})  # fmt: skip


def plate_layout(
    design: Any,
    *,
    wells: int | tuple[int, int] = 96,
    replicates: int = 1,
    controls: Mapping[str, int | str | Sequence[str]] | None = None,
    exclude: str | Sequence[str] = (),
    n_plates: int | None = None,
    plate_by: str | Sequence[str] = (),
    keep_together: str | Sequence[str] = (),
    spread_copies: bool = True,
    empty: str = "edge",
    factors: Sequence[str] | None = None,
    balance: bool = True,
    separate: bool = True,
    seed: SeedLike = None,
) -> PlateLayout:
    """Assign the runs of a design to the wells of one or more plates.

    Parameters
    ----------
    design : design object, DataFrame or sequence of mappings
        Anything with ``rows``, ``designs`` or ``next_designs`` (the design and result
        objects of this package), or a list of ``{factor: value}`` dicts.
    wells : int or (rows, columns), default 96
        6, 12, 24, 48, 96, 384 or 1536, or the shape of another plate.
    replicates : int, default 1
        Wells per run of the design. Runs with equal settings count as
        replicates too.
    controls : mapping name -> count or wells, optional
        Control wells on *every* plate. A count (``{"blank": 8}``) is spread over the
        plate with the samples. Wells (``{"blank": ["A1", "H12"]}``, or ``"1"`` for
        column 1) are fixed; a control confined to one column shares that column's
        bias, so prefer a count unless the instrument needs fixed wells.
    exclude : str or sequence of str, optional
        Wells to leave empty on every plate: ``"edge"``, ``"edge:2"`` (the two outermost
        rings), ``"A1"``, a range ``"A1:B12"``, a row ``"A"`` or a column ``"12"``.
    n_plates : int, optional
        Plates to use; by default as few as possible. Wells are shared out evenly.
    plate_by : str or sequence of str, optional
        Columns that take one value per plate: a factor set for the whole plate (an
        incubation temperature), or the ``block`` of a blocked design. Ask for at
        least two plates per setting with ``n_plates``. With one, the effect of such
        a factor cannot be told from the difference between two plates.
    keep_together : str or sequence of str, optional
        Columns whose value must not be split over plates, e.g. ``"compound"`` to have
        every dose of a compound on one plate, so that no dose-response curve
        depends on the difference between plates.
    spread_copies : bool, default True
        With ``keep_together``: put the replicate copies of a set on different plates
        where possible. False keeps all copies of a set on one plate.
    empty : ``"edge"`` or ``"spread"``, default ``"edge"``
        Where wells that are not needed go: the edge first, or evenly over the plate.
    factors : sequence of str, optional
        The columns that define a condition. By default the design's factors, or every
        column that is not bookkeeping (``run_order``, ``replicate``, ``block``, ...).
    balance : bool, default True
        Balance conditions and factor settings over plates, rows, columns and the edge.
        False places everything completely at random (within ``plate_by`` and
        ``keep_together``).
    separate : bool, default True
        Also avoid touching wells (diagonals included) with the same condition or
        control, so that a local disturbance does not hit several replicates. It is a
        preference that is traded against balance, not a guarantee.
    seed : int or numpy.random.Generator, optional
        Reproducible layout. An integer, or a ``numpy.random.Generator`` from which one
        integer is drawn (so two calls with one generator give two different layouts).
        Must be non-negative.

    Returns
    -------
    PlateLayout

    Notes
    -----
    Balancing minimizes how much of the conditions and of the factors' main effects
    plate, row, column and edge can explain (the (M, S) idea for block designs). If the
    conditions can then be compared with each other, more swaps minimize the average variance
    of their differences, with rows and columns and with a smooth surface adjusted for. Wells
    of one plate are treated as interchangeable: the layout does not know that a
    dispenser fills a whole column at once.

    Examples
    --------
    >>> from discopt.doe import plate_layout
    >>> layout = plate_layout([{"dose": d} for d in (0, 1, 3, 10)], replicates=20,
    ...                       controls={"blank": 8}, seed=0)
    >>> len(layout), layout.n_plates, len(layout.empty_wells)
    (88, 1, 8)
    """
    seed = normalize_seed(seed)
    rng = np.random.default_rng(seed)
    if isinstance(wells, (int, np.integer)):
        if int(wells) not in PLATE_SHAPES:
            raise ValueError(
                f"wells must be one of {sorted(PLATE_SHAPES)} or a (rows, columns) pair, "
                f"got {wells}"
            )
        shape = PLATE_SHAPES[int(wells)]
    else:
        shape = (int(wells[0]), int(wells[1]))
        if min(shape) < 1 or shape[0] > 702:
            raise ValueError(f"a plate needs at least one row and column, got {shape}")
    if replicates < 1:
        raise ValueError(f"replicates must be >= 1, got {replicates}")

    runs = _design_rows(design)
    if factors is None:
        declared = getattr(design, "factors", None)
        if declared is None and hasattr(design, "whole_plot_factors"):
            declared = (*design.whole_plot_factors, *design.sub_plot_factors)
        factors = declared or [
            c for c in runs[0] if c not in _BOOKKEEPING and not c.startswith("_")
        ]
    factors = tuple(str(f) for f in factors)
    by = (plate_by,) if isinstance(plate_by, str) else tuple(plate_by)
    together = (keep_together,) if isinstance(keep_together, str) else tuple(keep_together)
    if empty not in ("edge", "spread"):
        raise ValueError(f"empty must be 'edge' or 'spread', got {empty!r}")
    missing = [c for c in (*factors, *by, *together) if c not in runs[0]]
    if missing:
        raise ValueError(f"column(s) {missing} are not in the design; it has {list(runs[0])}")
    if not factors:
        raise ValueError("the design has no factors")
    for attr, col in (("n_blocks", "block"), ("n_whole_plots", "whole_plot")):
        if hasattr(design, attr) and not by:
            warnings.warn(
                f"the design groups its runs by {col!r}, which this layout ignores; "
                f"pass plate_by={col!r} to give each group its own plate",
                stacklevel=2,
            )

    excluded = _expand_wells(exclude, shape)
    usable = [w for w in np.ndindex(*shape) if w not in set(excluded)]
    fixed: dict[Well, str] = {}
    placed: list[str] = []
    names = list(controls or {})
    for name, spec in (controls or {}).items():
        if name in (SAMPLE, ""):
            raise ValueError(f"a control cannot be called {name!r}")
        if isinstance(spec, (int, np.integer)):
            if spec < 1:
                raise ValueError(f"control {name!r}: the count must be >= 1, got {spec}")
            placed += [name] * int(spec)
            continue
        for w in _expand_wells(spec, shape):
            if w not in usable:
                raise ValueError(f"control {name!r}: well {_well_name(w)} is excluded")
            if w in fixed:
                raise ValueError(f"well {_well_name(w)} is given to {fixed[w]!r} and {name!r}")
            fixed[w] = name
    open_wells = [w for w in usable if w not in fixed]
    capacity = len(open_wells) - len(placed)
    if capacity < 1:
        raise ValueError("the controls and excluded wells leave no well for the samples")

    # Samples to plates.
    condition = _number_by_first_use(_key(r, factors) for r in runs)
    items = [i for i in range(len(runs)) for _ in range(replicates)]
    group = np.array(_number_by_first_use(_key(r, by) for r in runs))[items]
    units: list[tuple[Any, Any]] | None = None
    if together:
        copy_of: Counter[int] = Counter()
        units = []
        for i in items:
            units.append((_key(runs[i], together), copy_of[condition[i]] if spread_copies else 0))
            copy_of[condition[i]] += 1
        plate_group, slot_plate = _pack(units, group, capacity, n_plates, rng)
    else:
        plate_group = _plates_per_group(np.bincount(group), capacity, n_plates, by)
    P = len(plate_group)
    varied = [f for f in by if f in factors]
    if varied and np.any(np.bincount(plate_group) < 2) and group.max() > 0:
        warnings.warn(
            f"{varied} has only one plate at some settings, so its effect cannot be told from "
            "the difference between plates; use n_plates >= "
            f"{2 * (group.max() + 1)} for two plates per setting",
            stacklevel=2,
        )
    if units is None:
        plate_group = rng.permutation(plate_group)
        slot_plate = np.zeros(len(items), dtype=int)
        for g in range(group.max() + 1):
            plates = rng.permutation(np.flatnonzero(plate_group == g))
            slot_plate[group == g] = np.resize(plates, np.count_nonzero(group == g))
    item_rows = [runs[i] for i in items]
    free = [f for f in factors if f not in by]
    if units is not None:
        content = np.arange(len(items))
    elif balance and P > 1:
        problem = _contents(item_rows, [condition[i] for i in items], free)
        content = _best_balance(1, *problem, [slot_plate], group, rng)
    else:
        content = np.arange(len(items))
        for g in range(group.max() + 1):
            content[group == g] = rng.permutation(content[group == g])

    # Contents to wells. Each entry is a run index, or the name of a control.
    entries: list[int | str | None] = []  # None is a well left empty
    slots: list[tuple[int, Well]] = []
    for p in range(P):
        here: list[int | str | None] = [items[k] for k in content[slot_plate == p]] + list(placed)
        order_in = [open_wells[k] for k in rng.permutation(len(open_wells))]
        if empty == "edge":
            order_in.sort(key=lambda w: _is_edge(w, shape))  # interior first; ties stay random
        elif balance:
            here += [None] * (len(open_wells) - len(here))
        slots += [(p, w) for w in order_in[: len(here)]]
        entries += here
    s_plate = np.array([p for p, _ in slots])
    if balance:
        r = np.array([w[0] for _, w in slots])
        c = np.array([w[1] for _, w in slots])
        e = np.array([int(_is_edge(w, shape)) for _, w in slots])
        q = 2 * (2 * r >= shape[0]) + (2 * c >= shape[1])  # quarter of the plate
        groupings = [s_plate * 1000 + g for g in (r, c, e, q)]
        if P > 1:  # also over the plates together, so no condition keeps its well
            groupings += [r, c, e, q]
        problem = _contents(
            [runs[x] if isinstance(x, int) else None for x in entries],
            [condition[x] if isinstance(x, int) else ("role", x) for x in entries],
            free,
        )
        near = apart = None
        if separate:
            near = _neighbours(slots)
            apart = np.full(len(problem[1]), _APART / len(slots))
            if None in entries:  # empty wells may touch
                apart[problem[0][entries.index(None)]] = 0.0
        starts = 8 if len(slots) <= 200 else 2 if len(slots) <= 400 else 1
        found = [_balance(*problem, groupings, s_plate, rng, near, apart) for _ in range(starts)]
        filled = min(found, key=lambda x: x[1])[0]
        # Balance is a proxy. When the conditions can be compared at all, go on with the
        # variance of their differences itself. Controls in fixed wells take part, unmoved.
        v = len(problem[1]) + len(set(fixed.values()))
        if None not in entries and v**2 * len(slots) <= _REFINE_LIMIT:
            extra = [(p, w) for p in range(P) for w in fixed]
            role = {x: k for k, x in enumerate(dict.fromkeys(fixed.values()), len(problem[1]))}
            treatment = np.concatenate([problem[0], [role[fixed[w]] for _, w in extra]]).astype(int)
            every = [*slots, *extra]
            block = np.concatenate([s_plate, np.full(len(extra), -1)]).astype(int)
            wells_ = [{"plate": p + 1, "row": _row_name(a), "column": b + 1} for p, (a, b) in every]
            frame = PlateLayout([], factors, shape, P)
            makers = []
            models = [(("row", "column"), True), (("surface",), True)]
            if P > 1:  # also a pattern common to all plates, such as a bad dispenser channel
                models.append((("row", "column"), False))
            for terms, per_plate in models:
                Q = _orthonormal(_position_matrix(frame, wells_, terms, per_plate)[0])
                makers.append(np.eye(len(every)) - Q @ Q.T)
            if separate:
                near = _neighbours(every)
                apart = np.full(v, _APART / len(slots))
            tail = np.arange(len(slots), len(every))
            refined = [
                _refine(np.concatenate([o, tail]), treatment, makers, block, rng, near, apart)
                for o, _ in found
            ]
            best, value = min(refined, key=lambda x: x[1])
            if math.isfinite(value):
                filled = best[: len(slots)]
    else:
        filled = np.arange(len(slots))
        for p in range(P):
            filled[s_plate == p] = rng.permutation(filled[s_plate == p])
    where: dict[tuple[int, Well], int | str] = {
        slot: x for slot, k in zip(slots, filled) if (x := entries[k]) is not None
    }
    where.update({(p, w): name for p in range(P) for w, name in fixed.items()})

    rows = []
    for p, w in sorted(where):
        x = where[p, w]
        sample = isinstance(x, int)
        rows.append(
            {
                "plate": p + 1,
                "well": _well_name(w),
                "row": _row_name(w[0]),
                "column": int(w[1]) + 1,
                "role": SAMPLE if sample else x,
                "condition": condition[x] + 1 if isinstance(x, int) else None,
                "run": x if sample else None,
                **(runs[x] if isinstance(x, int) else dict.fromkeys(runs[0])),
            }
        )
    return PlateLayout(
        rows=rows,
        factors=factors,
        shape=shape,
        n_plates=P,
        controls=tuple(names),
        excluded=tuple(_well_name(w) for w in excluded),
        plate_by=by,
    )


def _plates_per_group(
    sizes: np.ndarray, capacity: int, n_plates: int | None, by: tuple[str, ...]
) -> np.ndarray:
    """The ``plate_by`` group of each plate: enough plates each, extras to the fullest."""
    need = np.ceil(sizes / capacity).astype(int)
    if n_plates is None:
        n_plates = int(need.sum())
    if n_plates < need.sum():
        split = f", keeping {list(by)} constant on each plate" if by else ""
        raise ValueError(
            f"{int(sizes.sum())} sample wells need at least {int(need.sum())} plates with "
            f"{capacity} free wells each{split}; got n_plates={n_plates}"
        )
    for _ in range(n_plates - int(need.sum())):
        need[int(np.argmax(sizes / need))] += 1
    if np.any(need > sizes):
        raise ValueError(f"n_plates={n_plates} leaves plates without samples")
    return np.repeat(np.arange(len(sizes)), need)


def _pack(
    units: Sequence[tuple[Any, Any]],
    group: np.ndarray,
    capacity: int,
    n_plates: int | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Whole ``(set, copy)`` units onto plates: ``(group of each plate, plate of each item)``.

    Largest unit first, onto the plate with the fewest copies of that set, then the
    emptiest. Plates are added until everything fits.
    """
    sizes = Counter(units)
    groups: dict[Any, set[int]] = {}
    for u, g in zip(units, group):
        groups.setdefault(u, set()).add(int(g))
    if any(len(g) > 1 for g in groups.values()):
        raise ValueError("keep_together and plate_by contradict each other: a set has several "
                         "plate_by settings")  # fmt: skip
    if max(sizes.values()) > capacity:
        raise ValueError(
            f"a keep_together set needs {max(sizes.values())} wells, and a plate has {capacity} free"
        )
    load = np.bincount(group)
    least = int(np.ceil(load / capacity).sum())
    for P in range(least, len(sizes) + 1) if n_plates is None else [n_plates]:
        if P < least or P > len(sizes):
            break
        plate_group = _plates_per_group(load, capacity, P, ())
        used = np.zeros(P, dtype=int)
        copies: Counter[tuple[Any, int]] = Counter()
        where: dict[Any, int] = {}
        todo = [list(sizes)[k] for k in rng.permutation(len(sizes))]
        for u in sorted(todo, key=lambda u: -sizes[u]):
            (g,) = groups[u]
            fits = [
                int(p)
                for p in rng.permutation(np.flatnonzero(plate_group == g))
                if used[p] + sizes[u] <= capacity
            ]
            if not fits:
                break
            p = min(fits, key=lambda p: (copies[u[0], p], used[p]))
            where[u] = p
            used[p] += sizes[u]
            copies[u[0], p] += 1
        if len(where) == len(sizes) and used.min() > 0:
            shuffle = rng.permutation(P)
            out = np.empty(P, dtype=int)
            out[shuffle] = plate_group
            return out, np.array([shuffle[where[u]] for u in units])
    raise ValueError(
        f"cannot share the keep_together sets over n_plates={n_plates} plates with {capacity} "
        "free wells each; use another n_plates"
    )


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _orthonormal(X: np.ndarray) -> np.ndarray:
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, s > 1e-9 * max(1.0, s.max(initial=0.0))]


def _position_matrix(
    layout: PlateLayout,
    rows: Sequence[Mapping[str, Any]],
    position: Sequence[str],
    per_plate: bool,
) -> tuple[np.ndarray, dict[str, slice]]:
    """Indicators of plate, then of each position term; overparameterized on purpose."""
    idx = np.array([layout._index(r) for r in rows])
    keys = {
        "plate": idx[:, 0],
        "row": idx[:, 1],
        "column": idx[:, 2],
        "edge": np.array([int(_is_edge((i, j), layout.shape)) for _, i, j in idx]),
    }
    blocks, where, at = [], {}, 0
    for term in ("plate", *position):
        if term == "surface":
            u = 2 * idx[:, 1] / max(layout.shape[0] - 1, 1) - 1
            v = 2 * idx[:, 2] / max(layout.shape[1] - 1, 1) - 1
            S = np.column_stack([u, v, u * u, v * v, u * v])
            if per_plate:
                S = np.hstack([S * (idx[:, 0] == p)[:, None] for p in np.unique(idx[:, 0])])
            blocks.append(S)
            where[term] = slice(at, at + S.shape[1])
            at += S.shape[1]
            continue
        k = keys[term] + (1000 * idx[:, 0] if per_plate and term != "plate" else 0)
        levels, codes = np.unique(k, return_inverse=True)
        blocks.append(np.eye(len(levels))[codes])
        where[term] = slice(at, at + len(levels))
        at += len(levels)
    return np.hstack(blocks), where


@dataclass(frozen=True)
class PlateAnalysis:
    """Result of :func:`plate_analysis`.

    Attributes
    ----------
    anova : AnovaTable
        Each term is adjusted for the others, so the sums of squares need not
        add up. With plate-level factors, those are tested against
        ``"Plate error"`` (both on the scale of plate means) and everything else
        against ``"Residual"``.
    means : list of dict
        With ``model="conditions"``: for each condition its ``label``, settings,
        ``n`` wells, position-adjusted ``mean`` and its ``se`` (NaN when it cannot be
        estimated apart from position).
    coefficients : list of dict
        With a model in the factors: ``term``, ``estimate``, ``se``, ``t``, ``p``. Numeric
        factors are coded to -1..1 over their range, categories sum to zero.
    plate_means : list of dict
        For each setting of the plate-level factors: ``n_plates``, ``mean``, and the
        ``se`` from the variation between plates.
    plate_level_factors : tuple of str
        Factors that are constant on every plate.
    sigma : float
        Well-to-well standard deviation, position effects removed.
    df : int
        Its degrees of freedom.
    layout : PlateLayout
        The layout with a column ``<response>_corrected``: the readings less the
        estimated position effects, and less the plate effects when
        ``plates_removed``. None for wells that were not in the fit. Use it for maps
        and plots; a later fit to it does not know that the position effects were
        estimated, and will be somewhat overconfident.
    plates_removed : bool
        False when the plates cannot be compared: they share no condition, or a
        factor changes with them.
    """

    anova: AnovaTable
    means: list[dict[str, Any]]
    coefficients: list[dict[str, Any]]
    plate_means: list[dict[str, Any]]
    plate_level_factors: tuple[str, ...]
    sigma: float
    df: int
    layout: PlateLayout
    plates_removed: bool
    _contrast: tuple[np.ndarray, np.ndarray, np.ndarray] | None = field(default=None, repr=False)

    def difference(self, a: Any, b: Any) -> dict[str, float]:
        """Adjusted mean of condition ``a`` minus ``b`` (their labels), with ``se``, ``t``, ``p``.

        The p-value is for this one comparison; correct for the number you make.
        """
        from scipy.stats import t as t_dist

        if self._contrast is None:
            raise ValueError("difference compares conditions; it needs model='conditions'")
        labels = [m["label"] for m in self.means]
        for x in (a, b):
            if x not in labels:
                raise ValueError(f"no condition {x!r}; choose from {labels}")
        L, beta, XtX_inv = self._contrast
        c = L[labels.index(a)] - L[labels.index(b)]
        estimate = float(c @ beta)
        se = self.sigma * math.sqrt(max(float(c @ XtX_inv @ c), 0.0))
        if any(math.isnan(self.means[labels.index(x)]["mean"]) for x in (a, b)):
            estimate = se = math.nan
        t = estimate / se if se > 0 else math.nan
        return {
            "difference": estimate,
            "se": se,
            "t": t,
            "p": float(2 * t_dist.sf(abs(t), self.df)),
        }

    def comparisons(self, reference: Any, *, adjust: str = "holm") -> list[dict[str, Any]]:
        """Every condition minus ``reference`` (a label), most significant first.

        ``p_adjusted`` corrects for the number of comparisons: ``"holm"`` controls the
        chance of any false hit, ``"bh"`` (Benjamini-Hochberg) the expected share of
        false hits, which suits a screen; ``"none"`` leaves ``p`` as it is.
        """
        if adjust not in ("holm", "bh", "none"):
            raise ValueError(f"adjust must be 'holm', 'bh' or 'none', got {adjust!r}")
        rows = [
            {"label": m["label"], **self.difference(m["label"], reference)}
            for m in self.means
            if m["label"] != reference
        ]
        rows.sort(key=lambda r: math.inf if math.isnan(r["p"]) else r["p"])
        p = np.array([r["p"] for r in rows if not math.isnan(r["p"])])
        k = len(p)
        if adjust == "holm":
            p = np.minimum(np.maximum.accumulate(p * np.arange(k, 0, -1)), 1.0)
        elif adjust == "bh":
            p = np.minimum.accumulate((p * k / np.arange(1, k + 1))[::-1])[::-1]
        for i, r in enumerate(rows):
            r["p_adjusted"] = float(p[i]) if i < k else math.nan
        return rows

    def summary(self) -> str:
        lines = [self.anova.summary(), "", f"well-to-well SD {self.sigma:.4g} ({self.df} df)"]
        for m in self.plate_means:
            settings = ", ".join(f"{k}={m[k]}" for k in self.plate_level_factors)
            lines.append(
                f"{settings}: mean {m['mean']:.4g}, se {m['se']:.3g} from {m['n_plates']} plate(s)"
            )
        for c in self.coefficients:
            lines.append(
                f"{c['term']:<20s} {c['estimate']:10.4g}  se {c['se']:.3g}  p {c['p']:.3g}"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _fit(X: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Residual sum of squares and rank."""
    Q = _orthonormal(X)
    e = y - Q @ (Q.T @ y)
    return float(e @ e), Q.shape[1]


def _model_columns(
    rows: Sequence[Mapping[str, Any]],
    factors: Sequence[str],
    model: str | Callable[[Mapping[str, Any]], Mapping[str, float]],
    plate_level: Sequence[str],
) -> tuple[list[str], np.ndarray]:
    """Named regressors of the factors, without those that are constant on each plate."""
    if callable(model):
        dicts = [model(r) for r in rows]
        names = list(dicts[0])
        return names, np.array([[float(d[k]) for k in names] for d in dicts])
    base = {f: _factor_columns(rows, f) for f in factors}
    names, cols = [], []
    for f in factors:
        if f not in plate_level:
            names += base[f][0]
            cols.append(base[f][1])
    if model == "quadratic":
        for i, f in enumerate(factors):
            numeric = all(_is_number(r[f]) for r in rows)
            if numeric and f not in plate_level and len({r[f] for r in rows}) > 2:
                names.append(f"{f}^2")
                cols.append(base[f][1] ** 2)
            for g in factors[i + 1 :]:
                if f in plate_level and g in plate_level:
                    continue
                for a, x in zip(base[f][0], base[f][1].T):
                    for b, z in zip(base[g][0], base[g][1].T):
                        names.append(f"{a}:{b}")
                        cols.append((x * z)[:, None])
    return names, np.hstack(cols) if cols else np.zeros((len(rows), 0))


def plate_analysis(
    layout: PlateLayout,
    response: str = "y",
    *,
    model: str | Callable[[Mapping[str, Any]], Mapping[str, float]] = "conditions",
    position: Sequence[str] = ("row", "column"),
    per_plate: bool = True,
    use_controls: Sequence[str] = (),
) -> PlateAnalysis:
    """Analyse plate readings with the position effects removed.

    Fits ``plate + row + column + conditions`` by least squares.

    Parameters
    ----------
    layout : PlateLayout
        With the readings added by :meth:`PlateLayout.with_response`. Wells without a
        reading are left out.
    response : str, default ``"y"``
        The column to analyse. Position effects are additive, so analyse a signal
        with a multiplicative bias on the log scale.
    model : ``"conditions"``, ``"linear"``, ``"quadratic"`` or callable
        ``"conditions"`` gives each condition its own mean, and needs replicated
        wells. For designs with few or no replicates use a polynomial in the factors
        (``"quadratic"`` includes the two-factor interactions), or a callable that
        maps a row to ``{term: value}`` (without a constant).
    position : sequence of ``"row"``, ``"column"``, ``"edge"``, ``"surface"``
        Position effects besides the plate itself, which is always included.
        ``"surface"`` is a quadratic surface over the plate: 5 degrees of freedom for a
        smooth gradient or bowl, where rows and columns take 18 on a 96-well plate.
    per_plate : bool, default True
        Give each plate its own position effects. False shares them over the plates,
        which saves degrees of freedom when the pattern comes from the instrument.
    use_controls : sequence of str, optional
        Controls to include as conditions of their own. A reference control on every
        plate links plates that share no sample condition. Leave out blanks: their
        noise is usually not that of the samples.

    Returns
    -------
    PlateAnalysis

    Notes
    -----
    A factor that is constant on each plate is confounded with the plates. It is
    tested on the adjusted plate means, with plates as the replicates, as in a
    split-plot design; its interactions with the other factors are tested within
    plates. This test is exact when all plates hold the same conditions in equal
    numbers, and approximate otherwise.
    """
    from scipy.stats import f as f_dist
    from scipy.stats import t as t_dist

    if not isinstance(layout, PlateLayout):
        raise TypeError("layout must be a PlateLayout, with readings from with_response()")
    if isinstance(model, str) and model not in ("conditions", "linear", "quadratic"):
        raise ValueError(
            f"model must be 'conditions', 'linear', 'quadratic' or callable: {model!r}"
        )
    position = (position,) if isinstance(position, str) else tuple(position)
    if bad := [p for p in position if p not in _POSITION]:
        raise ValueError(f"unknown position term(s) {bad}; choose from {_POSITION}")
    if isinstance(use_controls, str):
        use_controls = (use_controls,)
    if bad := [c for c in use_controls if c not in layout.controls]:
        raise ValueError(f"{bad} are not controls of this layout {list(layout.controls)}")
    if not any(response in r for r in layout.rows):
        raise ValueError(f"no column {response!r}; add the readings with layout.with_response(...)")

    keep = [
        i
        for i, r in enumerate(layout.rows)
        if r.get(response) is not None
        and math.isfinite(float(r[response]))
        and (r["role"] == SAMPLE or r["role"] in use_controls)
    ]
    # A plate without a single sample reading says nothing about the conditions.
    alive = {layout.rows[i]["plate"] for i in keep if layout.rows[i]["role"] == SAMPLE}
    keep = [i for i in keep if layout.rows[i]["plate"] in alive]
    rows = [layout.rows[i] for i in keep]
    is_sample = np.array([r["role"] == SAMPLE for r in rows], dtype=bool)
    if not is_sample.any():
        raise ValueError(f"no sample well has a reading in {response!r}")
    samples = [r for r in rows if r["role"] == SAMPLE]
    y = np.array([float(r[response]) for r in rows])
    n = len(y)
    plate = np.array([r["plate"] for r in rows])
    plates = np.unique(plate)

    plate_level = []
    for f in layout.factors:
        per = [{_key(r, [f]) for r in samples if r["plate"] == p} for p in plates]
        if all(len(s) <= 1 for s in per) and len(set().union(*per)) > 1:
            plate_level.append(f)
    within = [f for f in layout.factors if f not in plate_level]

    N, where = _position_matrix(layout, rows, position, per_plate)

    # `M` holds the terms that are free of plate-level factors where that is
    # possible; `M_full` adds, for the condition model, the interaction with them.
    if model == "conditions":
        names = within if plate_level else layout.factors
        labels = [
            ("sample", _key(r, names)) if s else ("control", r["role"])
            for r, s in zip(rows, is_sample)
        ]
        code = np.array(_number_by_first_use(labels))
        M = np.eye(code.max() + 1)[code]
        full = np.array(
            _number_by_first_use(
                _key(r, layout.factors) if s else r["role"] for r, s in zip(rows, is_sample)
            )
        )
        M_full = np.eye(full.max() + 1)[full]
        term_names: list[str] = []
    else:
        term_names, Ms = _model_columns(samples, layout.factors, model, plate_level)
        M = np.zeros((n, len(term_names) + len(use_controls)))
        M[np.ix_(is_sample, np.arange(len(term_names)))] = Ms
        for k, name in enumerate(use_controls):
            M[:, len(term_names) + k] = [r["role"] == name for r in rows]
        M_full = M

    X = np.hstack([N, M])
    rss, rank = _fit(np.hstack([N, M_full]), y)
    df = n - rank
    if df < 1:
        hint = (
            "use model='linear' or 'quadratic' if the design has few replicates, "
            if model == "conditions"
            else ""
        )
        raise ValueError(
            f"{n} readings leave no degrees of freedom after {rank} position and model terms; "
            f"{hint}drop position terms (position=()), or share them over plates (per_plate=False)"
        )
    ms = rss / df
    sigma = math.sqrt(ms)
    additive = _fit(X, y)

    effects: list[AnovaEffect] = []

    def test(name: str, small: tuple[float, int], big: tuple[float, int]) -> None:
        d = big[1] - small[1]
        ss = max(small[0] - big[0], 0.0)
        if d < 1:
            effects.append(AnovaEffect(name, 0.0, 0, 0.0, None, None))
            return
        F = ss / d / ms if ms > 0 else math.inf
        effects.append(AnovaEffect(name, ss, d, ss / d, F, float(f_dist.sf(F, d, df))))

    XtX_inv = np.linalg.pinv(X.T @ X, hermitian=True)
    beta = XtX_inv @ (X.T @ y)
    projector = XtX_inv @ (X.T @ X)

    def estimable(c: np.ndarray) -> bool:
        return bool(np.abs(c @ projector - c).max() < 1e-7)

    # Plates as the replicates of the plate-level factors.
    plate_means: list[dict[str, Any]] = []
    centre = X.mean(axis=0)
    centre[where["plate"]] = 0.0
    L_plate = np.tile(centre, (len(plates), 1))
    L_plate[:, where["plate"]] = np.eye(len(plates))
    if per_plate:  # a plate's own rows and columns, not those of the others
        for i, p in enumerate(plates):
            for term in position:
                L_plate[i, where[term]] = X[plate == p][:, where[term]].mean(axis=0)
    comparable = all(estimable(L_plate[i] - L_plate[0]) for i in range(1, len(plates)))
    if plate_level:
        first = [next(r for r in samples if r["plate"] == p) for p in plates]
        setting = np.array(_number_by_first_use(_key(r, plate_level) for r in first))
        g = int(setting.max()) + 1
        m = L_plate @ beta
        df_plate = len(plates) - g
        if not comparable:
            warnings.warn(
                f"{plate_level} changes from plate to plate and the plates share no other "
                "condition, so it is not tested",
                stacklevel=2,
            )
        else:
            group_mean = np.array([m[setting == k].mean() for k in range(g)])
            count = np.bincount(setting)
            ss_between = float((count * (group_mean - m.mean()) ** 2).sum())
            ss_error = float(((m - group_mean[setting]) ** 2).sum())
            name = " x ".join(plate_level)
            ms_error = ss_error / df_plate if df_plate else math.nan
            if df_plate:
                F = ss_between / (g - 1) / ms_error if ms_error > 0 else math.inf
                p = float(f_dist.sf(F, g - 1, df_plate))
                effects.append(AnovaEffect(name, ss_between, g - 1, ss_between / (g - 1), F, p))
            else:
                warnings.warn(
                    f"{plate_level} has one plate per setting, so its effect cannot be told from "
                    "the difference between plates; it is not tested",
                    stacklevel=2,
                )
                effects.append(
                    AnovaEffect(name, ss_between, g - 1, ss_between / (g - 1), None, None)
                )
            effects.append(
                AnovaEffect(
                    "Plate error", ss_error, df_plate, ms_error if df_plate else 0.0, None, None
                )
            )
            for k in range(g):
                r = first[int(np.flatnonzero(setting == k)[0])]
                plate_means.append(
                    {
                        **{f: r[f] for f in plate_level},
                        "n_plates": int(count[k]),
                        "mean": float(group_mean[k]),
                        "se": math.sqrt(ms_error / count[k]) if df_plate else math.nan,
                    }
                )
    elif len(plates) > 1:
        rest = np.hstack([np.ones((n, 1)), np.delete(X, np.r_[where["plate"]], axis=1)])
        if per_plate and position:
            # Per-plate rows contain the plate; sweep the plate out of them first.
            rest = rest.copy()
            for p in plates:
                rows_p = plate == p
                for term in position:
                    s = slice(where[term].start, where[term].stop)
                    block = X[np.ix_(rows_p, np.arange(X.shape[1])[s])]
                    off = 1 - len(plates)
                    rest[np.ix_(rows_p, np.arange(X.shape[1])[s] + off)] = block - block.mean(0)
        test("plate", _fit(rest, y), additive)

    for term in position:
        test(term, _fit(np.delete(X, np.r_[where[term]], axis=1), y), additive)
    if M.shape[1]:
        test("condition" if model == "conditions" else "model", _fit(N, y), additive)
    if model == "conditions" and plate_level:
        name = " x ".join(["condition", *plate_level])
        test(name, additive, (rss, rank))
    effects.append(AnovaEffect("Residual", rss, df, ms, None, None))

    # Adjusted means or coefficients.
    means: list[dict[str, Any]] = []
    coefficients: list[dict[str, Any]] = []
    contrast = None
    k0 = N.shape[1]
    if model == "conditions":
        L = np.zeros((M.shape[1], X.shape[1]))
        L[:, :k0] = N.mean(axis=0)
        L[:, k0:] = np.eye(M.shape[1])
        for k in range(M.shape[1]):
            i = int(np.flatnonzero(code == k)[0])
            r = rows[i]
            label = r["role"] if not is_sample[i] else k + 1 if plate_level else r["condition"]
            ok = estimable(L[k])
            means.append(
                {
                    "label": label,
                    **{f: r[f] for f in names},
                    "n": int(np.count_nonzero(code == k)),
                    "mean": float(L[k] @ beta) if ok else math.nan,
                    "se": sigma * math.sqrt(float(L[k] @ XtX_inv @ L[k])) if ok else math.nan,
                }
            )
        order = sorted(range(len(means)), key=lambda k: (isinstance(means[k]["label"], str),
                                                         str(means[k]["label"]).zfill(9)))  # fmt: skip
        means = [means[k] for k in order]
        contrast = (L[order], beta, XtX_inv)
        lost = sum(math.isnan(m["mean"]) for m in means)
        if lost:
            warnings.warn(
                f"{lost} of {len(means)} condition means cannot be separated from the plate and "
                "position effects (reported as nan); replicate conditions across plates, or pass "
                "a reference control that is on every plate in use_controls",
                stacklevel=2,
            )
    else:
        for k, name in enumerate([*term_names, *use_controls]):
            c = np.zeros(X.shape[1])
            c[k0 + k] = 1.0
            ok = estimable(c)
            b = float(beta[k0 + k]) if ok else math.nan
            se = sigma * math.sqrt(max(float(XtX_inv[k0 + k, k0 + k]), 0.0)) if ok else math.nan
            t = b / se if ok and se > 0 else math.nan
            coefficients.append(
                {"term": name, "estimate": b, "se": se, "t": t,
                 "p": float(2 * t_dist.sf(abs(t), df))}
            )  # fmt: skip
        if aliased := [c["term"] for c in coefficients if math.isnan(c["estimate"])]:
            warnings.warn(
                f"{aliased} cannot be estimated apart from the other terms (reported as nan)",
                stacklevel=2,
            )

    # Readings with the position effects taken out, each centred on its plate.
    shift = np.zeros(n)
    for term in position:
        shift += X[:, where[term]] @ beta[where[term]]
    removed = comparable and not plate_level and len(plates) > 1
    level = L_plate @ beta
    for i, p in enumerate(plates):
        on = plate == p
        shift[on] -= shift[on].mean()
        if removed:
            shift[on] += level[i] - float(np.average(level, weights=np.bincount(plate)[plates]))
    out = f"{response}_corrected"
    corrected = {i: float(v) for i, v in zip(keep, y - shift)}
    new_rows = [{**r, out: corrected.get(i)} for i, r in enumerate(layout.rows)]

    return PlateAnalysis(
        anova=AnovaTable(
            rows=effects, response=response, n_obs=n, grand_mean=float(y.mean()), balanced=True
        ),
        means=means,
        coefficients=coefficients,
        plate_means=plate_means,
        plate_level_factors=tuple(plate_level),
        sigma=sigma,
        df=df,
        layout=replace(layout, rows=new_rows),
        plates_removed=removed,
        _contrast=contrast,
    )


def z_prime(
    layout: PlateLayout, response: str = "y", *, positive: str, negative: str
) -> dict[int, float]:
    """Z'-factor of the assay on each plate, from two controls.

    ``1 - 3 (s_pos + s_neg) / |mean_pos - mean_neg|``: above 0.5 the two controls are
    well separated, below 0 their 3-SD bands overlap (Zhang, Chung & Oldenburg 1999).
    Each control needs at least two readings per plate.
    """
    out = {}
    for name in (positive, negative):
        if name not in layout.controls:
            raise ValueError(f"{name!r} is not a control of this layout {list(layout.controls)}")
    for p in range(1, layout.n_plates + 1):
        groups = [
            [
                float(r[response])
                for r in layout.rows
                if r["plate"] == p and r["role"] == name and r.get(response) is not None
            ]
            for name in (positive, negative)
        ]
        if min(len(g) for g in groups) < 2:
            raise ValueError(f"plate {p}: each control needs at least 2 readings in {response!r}")
        gap = abs(float(np.mean(groups[0]) - np.mean(groups[1])))
        spread = float(np.std(groups[0], ddof=1) + np.std(groups[1], ddof=1))
        out[p] = 1 - 3 * spread / gap if gap > 0 else -math.inf
    return out
