"""The ``discopt doe plate`` verbs: layout, worklist and analyze.

Each verb is a pure function over a parameter object that returns a plain dict, the way
the rest of :mod:`discopt.doe.cli` works, so the command line and any other front end
share one contract. The layout itself is the file that passes between them: ``layout``
writes it as JSON, and ``worklist`` and ``analyze`` read it back, which is what lets the
readings arrive days later and still be matched to the right wells.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    "PlateAnalyzeParams",
    "PlateCurvesParams",
    "PlateLayoutParams",
    "PlateWorklistParams",
    "do_plate_analyze",
    "do_plate_curves",
    "do_plate_layout",
    "do_plate_worklist",
]

_BOOKKEEPING = ("run_id", "batch", "run_order", "replicate", "status")


def _error(message: str) -> Exception:
    """A DoEError, imported late to keep this module free of cli's import cost."""
    from discopt.doe.cli import DoEError

    return DoEError(message)


def _number(text: Any) -> Any:
    """``text`` as a float when it reads as one, else unchanged."""
    if not isinstance(text, str):
        return text
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return float(stripped)
    except ValueError:
        return stripped


def _read_runs_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            raise _error(f"{path} is empty")
        names = [h.strip() for h in header]
        if repeated := sorted({h for h in names if h and names.count(h) > 1}):
            raise _error(f"{path} has more than one column called {', '.join(repeated)}")
        if not any(names):
            raise _error(f"{path} has no column names in its first line")
        rows = []
        for n, values in enumerate(reader, start=2):
            if not any(str(v).strip() for v in values):  # a blank line
                continue
            if len(values) != len(names):
                raise _error(
                    f"{path} line {n} has {len(values)} value(s) for {len(names)} column(s); "
                    "every row needs a value for every column"
                )
            rows.append({k: _number(v) for k, v in zip(names, values) if k})
    if not rows:
        raise _error(f"{path} has no runs")
    return rows


def _not_over_input(
    outputs: Mapping[str, Path | None],
    inputs: Mapping[str, Path | None],
    *,
    may_update: Mapping[str, str] | None = None,
) -> None:
    """Refuse an output path that is one of the command's own inputs, or another output.

    Writing the layout over the run list, or the worklist over the layout, destroys what
    the next step reads; the campaign workbook goes the same way. ``discopt doe reuse``
    refuses this for workbooks, and so do the plate verbs.

    ``may_update`` maps a flag to the one input it is allowed to write back to, for
    ``--save-layout``, whose whole point is to keep the readings and the corrected
    columns with the layout they belong to.
    """
    allowed = dict(may_update or {})
    seen: dict[Path, str] = {}
    for flag, path in outputs.items():
        if path is None:
            continue
        here = Path(path).expanduser().resolve()
        for name, source in inputs.items():
            if source is None or here != Path(source).expanduser().resolve():
                continue
            if allowed.get(flag) == name:
                break
            raise _error(f"{flag} would write over {name} ({path}); write to a new file")
        else:
            if (other := seen.get(here)) is not None:
                raise _error(
                    f"{flag} and {other} are the same file ({path}); write to separate files"
                )
            seen[here] = flag


def _read_runs_workbook(path: Path, which: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Runs from a campaign workbook, and what the workbook knows about them."""
    from discopt.doe.workbook import Workbook

    wb = Workbook.open(path)
    rows = {"pending": wb.pending_runs, "completed": wb.completed_runs, "all": wb.all_runs}[which]()
    if not rows:
        raise _error(
            f"{path} has no {which} runs"
            + ("; propose a batch first with `discopt doe optimize`" if which == "pending" else "")
        )
    return [dict(r) for r in rows], {
        "inputs": [s.name for s in wb.input_specs()],
        "responses": list(wb.response_names()),
    }


def _runs_from(source: Path, which: str) -> tuple[list[dict[str, Any]], list[str] | None]:
    """``(runs, the factor columns)``.

    The factors come back as None, which leaves them to :func:`~discopt.doe.plate_layout`:
    every column that is left defines the condition. A workbook's own extra columns are
    among them, because a run of the same settings with another compound is another
    condition, whatever the workbook calls the column. Bookkeeping and the responses are
    dropped first.
    """
    source = Path(source)
    if not source.exists():
        raise _error(f"no such file: {source}")
    if which not in ("pending", "completed", "all"):
        raise _error(f"runs must be 'pending', 'completed' or 'all', got {which!r}")
    if source.suffix.lower() in (".xlsx", ".xlsm"):
        rows, about = _read_runs_workbook(source, which)
        drop = {*_BOOKKEEPING, *about["responses"]}
        return [{k: v for k, v in r.items() if k not in drop} for r in rows], None
    return _read_runs_csv(source), None


def _controls(items: Sequence[str] | Mapping[str, Any] | None) -> dict[str, Any] | None:
    """``["blank:8", "pos:A1,H12"]`` as the mapping ``plate_layout`` takes."""
    if items is None or isinstance(items, Mapping):
        return dict(items) if items else None
    out: dict[str, Any] = {}
    for item in items:
        name, sep, rest = str(item).partition(":")
        name, rest = name.strip(), rest.strip()
        if not sep or not name or not rest:
            raise _error(f"a control is NAME:COUNT or NAME:WELL,WELL, got {item!r}")
        if rest.isdigit():
            out[name] = int(rest)
        else:
            out[name] = [w.strip() for w in rest.split(",") if w.strip()]
    return out or None


def _settings(items: Sequence[str] | Mapping[str, Any] | None) -> dict[str, Any]:
    """``["pos.drug=100", "neg.drug=0"]`` as ``{"pos": {"drug": 100.0}, ...}``."""
    if isinstance(items, Mapping):
        return {k: dict(v) for k, v in items.items()}
    out: dict[str, dict[str, float]] = {}
    for item in items or ():
        key, sep, value = str(item).partition("=")
        control, dot, factor = key.strip().partition(".")
        if not (sep and dot and control and factor):
            raise _error(f"a control setting is CONTROL.FACTOR=VALUE, got {item!r}")
        try:
            out.setdefault(control, {})[factor] = float(value)
        except ValueError as e:
            raise _error(f"{item!r}: {value!r} is not a number") from e
    return out


def _names(value: str | Sequence[str] | None) -> tuple[str, ...]:
    """A comma-separated list, or a sequence, as a tuple of names."""
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(v.strip() for v in value.split(",") if v.strip())
    return tuple(str(v).strip() for v in value if str(v).strip())


def _plate_map(layout: Any, column: str, plate: int = 1) -> str:
    """One plate as text, for a terminal: the column's value, or the control's name."""
    from discopt.doe.plate import SAMPLE, _row_name

    grid = layout.grid(column, plate)
    roles = layout.grid("role", plate)

    def cell(value: Any, role: Any) -> str:
        if role is None:
            return "."  # an empty or excluded well
        if role != SAMPLE:
            return str(role)
        if value is None:
            return "?"
        if isinstance(value, float):
            return f"{value:.4g}"
        return str(value)

    body = [[cell(v, r) for v, r in zip(row, role_row)] for row, role_row in zip(grid, roles)]
    width = max(3, max((len(c) for row in body for c in row), default=3))
    head = "    " + " ".join(f"{j + 1:>{width}d}" for j in range(len(grid[0])))
    lines = [head]
    for i, row in enumerate(body):
        lines.append(f"{_row_name(i):<3s} " + " ".join(f"{c:>{width}s}" for c in row))
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────
# plate layout
# ──────────────────────────────────────────────────────────────────


@dataclass
class PlateLayoutParams:
    """Inputs to :func:`do_plate_layout`.

    ``runs`` is a campaign workbook (its pending runs, by default) or a CSV whose header
    names the factors. The rest mirrors :func:`~discopt.doe.plate_layout`.
    """

    runs: Path
    which: str = "pending"
    output: Path | None = None
    csv_path: Path | None = None
    plate_csv: Path | None = None
    plate_csv_columns: Sequence[str] = ("condition",)
    show: str = "condition"
    wells: int = 96
    replicates: int = 1
    controls: Sequence[str] | Mapping[str, Any] | None = None
    exclude: Sequence[str] = ()
    n_plates: int | None = None
    plate_by: Sequence[str] = ()
    keep_together: Sequence[str] = ()
    spread_copies: bool = True
    empty: str = "edge"
    factors: Sequence[str] | None = None
    balance: bool = True
    separate: bool = True
    seed: int | None = None


def do_plate_layout(params: PlateLayoutParams) -> dict[str, Any]:
    """Place runs on plates, and write the layout for the steps that follow."""
    from discopt.doe.plate import plate_layout

    source = Path(params.runs)
    _not_over_input(
        {"-o": params.output, "--csv": params.csv_path, "--plate-csv": params.plate_csv},
        {"the runs it reads": source},
    )
    runs, inputs = _runs_from(source, params.which)
    factors = _names(params.factors) or inputs
    try:
        layout = plate_layout(
            runs,
            wells=int(params.wells),
            replicates=int(params.replicates),
            controls=_controls(params.controls),
            exclude=_names(params.exclude),
            n_plates=params.n_plates,
            plate_by=_names(params.plate_by),
            keep_together=_names(params.keep_together),
            spread_copies=bool(params.spread_copies),
            empty=params.empty,
            factors=factors,
            balance=bool(params.balance),
            separate=bool(params.separate),
            seed=params.seed,
        )
    except ValueError as e:
        raise _error(str(e)) from e

    out_path = Path(params.output) if params.output else source.with_suffix(".plate.json")
    layout.save(out_path)
    written = {"layout": str(out_path)}
    if params.csv_path:
        layout.to_csv(params.csv_path)
        written["csv"] = str(params.csv_path)
    if params.plate_csv:
        columns = _names(params.plate_csv_columns) or ("condition",)
        try:
            layout.to_plate_csv(params.plate_csv, columns)
        except (KeyError, ValueError) as e:
            raise _error(f"cannot write {params.plate_csv}: {e}") from e
        written["plate_csv"] = str(params.plate_csv)

    show = params.show if params.show in layout.rows[0] else "condition"
    return {
        "runs_path": str(source),
        "written": written,
        "n_plates": layout.n_plates,
        "shape": list(layout.shape),
        "n_wells": len(layout),
        "n_conditions": len({r["condition"] for r in layout.rows if r["condition"] is not None}),
        "controls": list(layout.controls),
        "excluded": list(layout.excluded),
        "empty_wells": [f"{p + 1}:{w}" for p, w in layout.empty_wells],
        "plate_by": list(layout.plate_by),
        "factors": list(layout.factors),
        "efficiency": layout.efficiency(),
        "touching_pairs": layout.neighbour_pairs(),
        "summary": layout.summary(),
        "map_column": show,
        "map": _plate_map(layout, show),
        "rows": layout.rows,
    }


# ──────────────────────────────────────────────────────────────────
# plate worklist
# ──────────────────────────────────────────────────────────────────


@dataclass
class PlateWorklistParams:
    """Inputs to :func:`do_plate_worklist`."""

    layout: Path
    output: Path | None = None
    volumes: Sequence[str] = ()
    stocks: Sequence[str] = ()
    fill: str | None = None
    total: float | None = None
    min_volume: float = 0.0
    control_settings: Sequence[str] = ()
    pad: bool = False
    decimals: int | None = 3


def _volumes(items: Sequence[str]) -> dict[str, str]:
    """``["acid", "base=stock 2"]`` as ``{"acid": "acid", "base": "stock 2"}``."""
    out: dict[str, str] = {}
    for item in items or ():
        factor, sep, source = str(item).partition("=")
        factor = factor.strip()
        if not factor:
            raise _error(f"a volume is FACTOR or FACTOR=SOURCE, got {item!r}")
        out[factor] = source.strip() if sep and source.strip() else factor
    return out


def _stocks(items: Sequence[str]) -> dict[str, list[float]]:
    """``["drug=0.1,1000"]`` as ``{"drug": [0.1, 1000.0]}``."""
    out: dict[str, list[float]] = {}
    for item in items or ():
        factor, sep, values = str(item).partition("=")
        if not (sep and factor.strip() and values.strip()):
            raise _error(f"a stock is FACTOR=CONCENTRATION[,CONCENTRATION...], got {item!r}")
        try:
            out[factor.strip()] = [float(v) for v in values.split(",") if v.strip()]
        except ValueError as e:
            raise _error(f"{item!r}: {e}") from e
    return out


def do_plate_worklist(params: PlateWorklistParams) -> dict[str, Any]:
    """Turn a layout into the transfers that make up its wells."""
    from discopt.doe.plate import PlateLayout

    _not_over_input({"-o": params.output}, {"the layout": params.layout})
    layout = _load_layout(params.layout)
    try:
        transfers = layout.worklist(
            _volumes(params.volumes),
            stocks=_stocks(params.stocks) or None,
            fill=params.fill,
            total=params.total,
            min_volume=float(params.min_volume),
            control_settings=_settings(params.control_settings) or None,
            pad=bool(params.pad),
        )
    except ValueError as e:
        raise _error(str(e)) from e
    assert isinstance(layout, PlateLayout)
    if params.decimals is not None:
        # No instrument resolves more than this, and a full float is unreadable in a
        # worklist. The fill volume is rounded with the rest, so a well can miss its
        # total by a rounding step.
        for t in transfers:
            t["volume"] = round(float(t["volume"]), int(params.decimals))

    written = {}
    if params.output:
        path = Path(params.output)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(transfers[0]))
            writer.writeheader()
            writer.writerows(transfers)
        written["worklist"] = str(path)
    by_source: dict[str, float] = {}
    for t in transfers:
        by_source[t["source"]] = by_source.get(t["source"], 0.0) + float(t["volume"])
    return {
        "layout_path": str(params.layout),
        "written": written,
        "n_transfers": len(transfers),
        "total_volume": {k: round(v, 6) for k, v in by_source.items()},
        "transfers": transfers,
    }


# ──────────────────────────────────────────────────────────────────
# plate analyze
# ──────────────────────────────────────────────────────────────────


@dataclass
class PlateAnalyzeParams:
    """Inputs to :func:`do_plate_analyze`."""

    layout: Path
    readings: Path | None = None
    tables: Sequence[str] = ()
    response: str = "y"
    position: Sequence[str] = ("row", "column")
    per_plate: bool = True
    use_controls: Sequence[str] = ()
    compare: str | None = None
    adjust: str = "holm"
    normalize: str | None = None
    positive: str | None = None
    negative: str | None = None
    quality: bool = False
    output: Path | None = None
    plate_csv: Path | None = None
    save_layout: Path | None = None
    model: str = "conditions"


def _load_layout(path: Path | str) -> Any:
    from discopt.doe.plate import PlateLayout

    path = Path(path)
    if not path.exists():
        raise _error(f"no such layout: {path}")
    try:
        return PlateLayout.load(path)
    except (ValueError, KeyError, TypeError) as e:
        raise _error(f"{path} is not a layout written by `discopt doe plate layout`: {e}") from e


def _attach_readings(layout: Any, params: Any) -> Any:
    """The layout with the readings from ``--readings``, if any were given."""
    from discopt.doe.assay import read_plates

    if params.readings is None:
        if not any(params.response in r for r in layout.rows):
            raise _error(
                f"the layout has no column {params.response!r}; pass --readings FILE, or "
                "--response with a column the layout holds"
            )
        return layout
    tables = read_plates(Path(params.readings))
    wanted = _names(params.tables)
    if wanted:
        missing = [t for t in wanted if t not in tables]
        if missing:
            raise _error(f"{params.readings} has no table(s) {missing}; it has {list(tables)}")
        chosen = [tables[t] for t in wanted]
    else:
        chosen = [g for g in tables.values() if any(isinstance(v, float) for row in g for v in row)]
    if len(chosen) < layout.n_plates:
        raise _error(
            f"{params.readings} holds {len(chosen)} numeric table(s) but the layout has "
            f"{layout.n_plates} plate(s); name them with --table, one per plate"
        )
    grids = chosen[: layout.n_plates]
    try:
        return layout.with_response(grids if layout.n_plates > 1 else grids[0], params.response)
    except ValueError as e:
        raise _error(f"cannot read {params.readings} onto this layout: {e}") from e


def _same(a: Any, b: Any) -> bool:
    """Whether two settings mean the same value, 1 and "1.0" included."""
    if str(a) == str(b):
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def _describe(means: Sequence[Mapping[str, Any]], factors: Sequence[str]) -> str:
    """The conditions, for an error message."""
    out = []
    for m in means:
        settings = ", ".join(f"{f}={m[f]}" for f in factors if f in m)
        out.append(f"{m['label']} ({settings})" if settings else str(m["label"]))
    return ", ".join(out)


def _resolve_condition(
    means: Sequence[Mapping[str, Any]], text: str, factors: Sequence[str]
) -> Any:
    """A condition's label, from the label itself or from its settings.

    Labels are numbers for a design read from a file, which no one wants to count out, so
    ``"compound=A, dose=1"`` names a condition by what is in the well.
    """
    for m in means:
        if str(m["label"]) == text.strip():
            return m["label"]
    wanted: dict[str, str] = {}
    for part in text.split(","):
        key, sep, value = part.partition("=")
        if sep:
            wanted[key.strip()] = value.strip()
    matches = [
        m for m in means if wanted and all(k in m and _same(m[k], v) for k, v in wanted.items())
    ]
    if len(matches) == 1:
        return matches[0]["label"]
    what = "names several conditions" if matches else "is not a condition of this layout"
    raise _error(f"{text!r} {what}; they are: {_describe(means, factors)}")


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def do_plate_analyze(params: PlateAnalyzeParams) -> dict[str, Any]:
    """Read plate readings and report them with the position effects removed."""
    from discopt.doe.assay import normalize_plates, plate_quality
    from discopt.doe.plate import plate_analysis

    _not_over_input(
        {"-o": params.output, "--plate-csv": params.plate_csv, "--save-layout": params.save_layout},
        {"the layout": params.layout, "the readings": params.readings},
        may_update={"--save-layout": "the layout"},
    )
    layout = _attach_readings(_load_layout(params.layout), params)
    out: dict[str, Any] = {"layout_path": str(params.layout), "response": params.response}
    written: dict[str, str] = {}

    position = _names(params.position)
    if position in (("none",), ("",)):
        position = ()
    try:
        fit = plate_analysis(
            layout,
            params.response,
            model=params.model,
            position=position,
            per_plate=bool(params.per_plate),
            use_controls=_names(params.use_controls),
        )
    except ValueError as e:
        raise _error(str(e)) from e
    layout = fit.layout
    out.update(
        {
            "position": list(position),
            "sigma": fit.sigma,
            "df": fit.df,
            "plates_removed": fit.plates_removed,
            "plate_level_factors": list(fit.plate_level_factors),
            "anova": [asdict(r) for r in fit.anova.rows],
            "means": fit.means,
            "coefficients": fit.coefficients,
            "plate_means": fit.plate_means,
            "efficiency": layout.efficiency(),
            "factors": list(layout.factors),
            "summary": fit.summary(),
        }
    )
    if params.compare is not None:
        reference = _resolve_condition(fit.means, str(params.compare), layout.factors)
        try:
            out["comparisons"] = fit.comparisons(reference, adjust=params.adjust)
        except ValueError as e:
            raise _error(str(e)) from e
        out["compare"] = reference
        out["adjust"] = params.adjust

    if params.quality:
        if not (params.positive and params.negative):
            raise _error("--quality needs --positive and --negative, the two controls")
        try:
            out["quality"] = plate_quality(
                layout, params.response, positive=params.positive, negative=params.negative
            )
        except ValueError as e:
            raise _error(str(e)) from e

    if params.normalize:
        try:
            layout = normalize_plates(
                layout,
                params.response,
                method=params.normalize,
                positive=params.positive,
                negative=params.negative,
            )
        except ValueError as e:
            raise _error(str(e)) from e
        column = f"{params.response}_{params.normalize}"
        out["normalized_column"] = column
        scored = [r for r in layout.rows if r["role"] == "sample" and r.get(column) is not None]
        scored.sort(key=lambda r: r[column])
        out["extremes"] = {
            "lowest": scored[:10],
            "highest": scored[-10:][::-1],
        }

    if params.output:
        _write_rows(Path(params.output), layout.rows)
        written["csv"] = str(params.output)
    if params.plate_csv:
        columns = [params.response, f"{params.response}_corrected"]
        columns += [out["normalized_column"]] if params.normalize else []
        layout.to_plate_csv(params.plate_csv, [c for c in columns if c in layout.rows[0]])
        written["plate_csv"] = str(params.plate_csv)
    if params.save_layout:
        layout.save(params.save_layout)
        written["layout"] = str(params.save_layout)
    out["written"] = written
    out["n_wells"] = len(layout)
    out["n_plates"] = layout.n_plates
    return out


# ──────────────────────────────────────────────────────────────────
# plate dose-response
# ──────────────────────────────────────────────────────────────────


@dataclass
class PlateCurvesParams:
    """Inputs to :func:`do_plate_curves`.

    The readings come from ``readings`` or from the layout itself, as for
    :func:`do_plate_analyze`.
    """

    layout: Path
    dose: str
    readings: Path | None = None
    tables: Sequence[str] = ()
    response: str = "y"
    group: Sequence[str] = ()
    position: Sequence[str] = ("surface",)
    per_plate: bool = True
    share: Sequence[str] = ()
    anchors: Sequence[str] | Mapping[str, str] = ()
    confidence: float = 0.95
    output: Path | None = None
    save_layout: Path | None = None


def _anchors(items: Sequence[str] | Mapping[str, str]) -> dict[str, str]:
    """``["dmso=bottom", "kill=top"]`` as ``{"dmso": "bottom", "kill": "top"}``."""
    if isinstance(items, Mapping):
        return dict(items)
    out: dict[str, str] = {}
    for item in items or ():
        control, sep, what = str(item).partition("=")
        if not (sep and control.strip() and what.strip()):
            raise _error(f"an anchor is CONTROL=bottom or CONTROL=top, got {item!r}")
        out[control.strip()] = what.strip()
    return out


def do_plate_curves(params: PlateCurvesParams) -> dict[str, Any]:
    """Fit a dose-response curve per group, with the position effects in the same fit."""
    from discopt.doe.assay import dose_response

    _not_over_input(
        {"-o": params.output, "--save-layout": params.save_layout},
        {"the layout": params.layout, "the readings": params.readings},
        may_update={"--save-layout": "the layout"},
    )
    layout = _attach_readings(_load_layout(params.layout), params)
    position = _names(params.position)
    if position in (("none",), ("",)):
        position = ()
    share = _names(params.share)
    anchors = _anchors(params.anchors)
    try:
        fit = dose_response(
            layout,
            params.response,
            dose=params.dose,
            group=_names(params.group),
            position=position,
            per_plate=bool(params.per_plate),
            shared=share,
            use_controls=anchors or None,
            confidence=float(params.confidence),
        )
    except (ValueError, KeyError) as e:
        raise _error(str(e)) from e

    written: dict[str, str] = {}
    if params.output:
        _write_rows(Path(params.output), fit.curves)
        written["csv"] = str(params.output)
    if params.save_layout:
        layout.save(params.save_layout)
        written["layout"] = str(params.save_layout)
    return {
        "layout_path": str(params.layout),
        "response": params.response,
        "dose": fit.dose,
        "group": list(fit.group),
        "position": list(position),
        "shared": list(share),
        "anchors": anchors,
        "confidence": float(params.confidence),
        "sigma": fit.sigma,
        "df": fit.df,
        "curves": fit.curves,
        "summary": fit.summary(),
        "written": written,
    }
