"""Excel-workbook state layer for the ``discopt doe`` CLI.

A single ``.xlsx`` file is the source of truth for a DoE campaign.
The workbook is portable between the lab bench (where experimentalists
fill in measured responses) and the CLI (which estimates parameters
and proposes the next batch). All CLI verbs after ``new`` need only
the workbook path — template metadata, prior FIM, and per-run state
all live inside the file.

Sheets
------
``runs``
    Columns: ``run_id``, ``batch``, ``<input_1>``, …, ``<response_1>``, …,
    ``measured_at``. One row per recommended experiment. Most campaigns have
    one response column; a ``--module`` experiment gets one per response of its
    model. The CLI treats a row as "completed" when *any* response column is
    non-empty; blank responses in a completed row are missing values, dropped
    from the likelihood rather than imputed.

``metadata``
    Key/value sheet. Includes ``discopt_version``, ``template``,
    ``template_args`` (JSON), ``input_specs`` (JSON list of
    ``{name, lb, ub}``), ``criterion``, ``measurement_error``, ``seed``,
    ``response_name``, ``responses`` (JSON list of ``{name, sigma}``, one
    per response column; ``response_name``/``measurement_error`` mirror the
    first entry for older readers), ``module_callable`` (escape-hatch only),
    and ``param_initial_guess`` (JSON, escape-hatch only). Sufficient to
    re-build the :class:`~discopt.estimate.Experiment` in
    :meth:`Workbook.rebuild_experiment`.

``parameters``
    Written by ``fit``. Columns: ``name``, ``estimate``, ``std_error``,
    ``ci_lower_95``, ``ci_upper_95``, ``updated_at``.

``fim``
    The latest cumulative Fisher Information Matrix, labelled
    rows/columns. Used by ``extend`` as the ``prior_fim`` for the next
    optimal-design call.

``history``
    Append-only log of CLI commands run against this workbook.

``instructions``
    Human-readable workflow guide, one styled block per row in column A
    (title, section headers, body, code). Rendered by
    :func:`_write_instructions_sheet`.

``anova``
    Regression diagnostics written by ``fit``: per-parameter coefficient
    table (estimate, std error, t-statistic, p-value, 95% CI), overall
    ANOVA decomposition (regression / residual / total sums of squares,
    F-statistic, p-value), and fit-summary statistics (R², adjusted R²,
    RMSE). Only populated for built-in templates (the OLS path).
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:  # `Experiment` is only a return annotation on rebuild_experiment.
    from discopt.estimate import Experiment

# Sheet names — single source of truth.
SHEET_RUNS = "runs"
SHEET_METADATA = "metadata"
SHEET_PARAMETERS = "parameters"
SHEET_FIM = "fim"
SHEET_HISTORY = "history"
SHEET_INSTRUCTIONS = "instructions"
SHEET_ANOVA = "anova"

# Columns the workbook itself owns on the runs sheet. A factor, input, response
# or extra column with one of these names would share a column with the
# bookkeeping (dict(zip(headers, row)) keeps only the last duplicate) and read
# or write the wrong cells. ``replicate`` is written by the factorial/Latin
# templates as an extra column, so it is reserved for factors and responses but
# may be passed as an ``extra_columns`` entry.
BOOKKEEPING_COLUMNS: frozenset[str] = frozenset({"run_id", "batch", "measured_at", "run_order"})
# ``is_center`` is the same case as ``replicate``: the two-level templates write it
# themselves, and every analysis reads it as the centre-point flag (see
# ``anova._center_rows``), so a factor of that name would be replaced by the flag and
# the design would say True/False where it should say what to set the factor to.
RESERVED_COLUMN_NAMES: frozenset[str] = BOOKKEEPING_COLUMNS | {"replicate", "is_center"}

# Instructions sheet layout: a list of (style, text) blocks rendered top-to-bottom.
# Styles: "title" (large bold), "h2" (bold section header), "body" (wrapped prose),
# "code" (monospace, no wrap). Each block becomes one cell in column A.
_INSTRUCTIONS_BLOCKS: list[tuple[str, str]] = [
    ("title", "discopt DoE campaign workbook"),
    ("h2", "Workflow"),
    (
        "body",
        "1. The 'runs' sheet lists the experiments to perform. For each row, "
        "run the experiment at the listed input conditions and fill in the "
        "response column (and optionally 'measured_at'). Leave rows you "
        "haven't done yet blank.",
    ),
    ("body", "2. Save the workbook."),
    ("body", "3. From the command line, check status:"),
    ("code", "    discopt doe status <this-file.xlsx>"),
    ("body", "   then estimate parameters from the completed rows:"),
    ("code", "    discopt doe fit <this-file.xlsx>"),
    ("body", "   Results are written to the 'parameters' and 'fim' sheets."),
    ("body", "4. To request more recommended runs:"),
    ("code", "    discopt doe extend <this-file.xlsx> --n M"),
    ("body", "   New rows are appended to 'runs' with the next batch number."),
    ("h2", "Hands off"),
    (
        "body",
        "Do not edit the 'metadata', 'fim', or 'history' sheets by hand. "
        "The CLI rewrites them and any manual edits will be lost.",
    ),
    ("h2", "Sheets in this workbook"),
    ("body", "runs — experiments to perform; you fill in the response column."),
    ("body", "metadata — campaign configuration (template, inputs, criterion, seed, ...)."),
    ("body", "parameters — fitted parameter estimates, std errors, and 95% CIs."),
    (
        "body",
        "anova — regression report: coefficient table (estimate, SE, t, p, 95% CI), "
        "ANOVA decomposition, R², adjusted R², RMSE.",
    ),
    ("body", "fim — cumulative Fisher Information Matrix (reused by 'extend')."),
    ("body", "history — append-only log of CLI commands run against this workbook."),
]


def _write_instructions_sheet(sheet: Any) -> None:
    """Render the instructions blocks into ``sheet`` with readable formatting."""
    from openpyxl.styles import Alignment, Font

    # Single wide column, generous height so wrapped prose isn't clipped.
    sheet.column_dimensions["A"].width = 100

    title_font = Font(name="Calibri", size=16, bold=True)
    h2_font = Font(name="Calibri", size=12, bold=True)
    body_font = Font(name="Calibri", size=11)
    code_font = Font(name="Consolas", size=10)
    wrap = Alignment(wrap_text=True, vertical="top")
    nowrap = Alignment(wrap_text=False, vertical="top")

    # Heuristic row-height per style; openpyxl can't auto-fit wrapped text.
    row_height = {"title": 28, "h2": 22, "body": None, "code": 18}
    font_for = {"title": title_font, "h2": h2_font, "body": body_font, "code": code_font}
    align_for = {"title": nowrap, "h2": nowrap, "body": wrap, "code": nowrap}

    # Width in characters used for body row-height estimation.
    col_chars = 95

    for idx, (style, text) in enumerate(_INSTRUCTIONS_BLOCKS, start=1):
        cell = sheet.cell(row=idx, column=1, value=text)
        cell.font = font_for[style]
        cell.alignment = align_for[style]
        if style == "body":
            # Estimate wrapped line count; ~16pt per line.
            lines = max(1, (len(text) + col_chars - 1) // col_chars)
            sheet.row_dimensions[idx].height = 16 * lines + 4
        else:
            sheet.row_dimensions[idx].height = row_height[style]


@dataclass
class InputSpec:
    name: str
    lb: float
    ub: float

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "lb": self.lb, "ub": self.ub}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "InputSpec":
        return cls(name=d["name"], lb=float(d["lb"]), ub=float(d["ub"]))


@dataclass
class ResponseSpec:
    """One measured response: its column name and measurement standard deviation."""

    name: str
    sigma: float

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "sigma": self.sigma}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ResponseSpec":
        return cls(name=str(d["name"]), sigma=float(d["sigma"]))


def _require_openpyxl():
    try:
        import openpyxl  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "discopt doe needs openpyxl. Install with: pip install 'discopt-doe'"
        ) from e


def _reject_duplicate_run_ids(runs: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Raise when two rows of the runs sheet share a ``run_id``.

    The usual cause is replicating a run (often a center point) by copying its
    row in a spreadsheet, which copies the id too. Responses are recorded and
    run order is resolved by ``run_id``, so a shared id would silently write to,
    or order, the wrong row.
    """
    seen: dict[Any, int] = {}
    for r in runs:
        rid = r.get("run_id")
        try:
            key: Any = int(rid)
        except (TypeError, ValueError):
            key = rid
        seen[key] = seen.get(key, 0) + 1
    dups = {k: c for k, c in seen.items() if c > 1}
    if dups:
        listed = ", ".join(f"{k} ({c} rows)" for k, c in sorted(dups.items(), key=str))
        nxt = max((k for k in seen if isinstance(k, int)), default=0) + 1
        raise ValueError(
            f"duplicate run_id in the 'runs' sheet of {path}: {listed}. Every row "
            "needs its own run_id -- if you copied a row to replicate a run (e.g. "
            f"an extra center point), give each copy a new id (next free: {nxt})."
        )


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def _coerce_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class Workbook:
    """Read/write wrapper for a discopt DoE campaign workbook."""

    def __init__(self, path: Path, wb: Any) -> None:
        self.path = Path(path)
        self._wb = wb
        self._backed_up = False

    # ------------------------------------------------------------------
    # Construction / open / save
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        path: Path | str,
        *,
        template: str | None,
        template_args: dict[str, Any],
        input_specs: list[InputSpec],
        criterion: str,
        measurement_error: float,
        seed: int,
        response_name: str,
        module_callable: str | None = None,
        param_initial_guess: dict[str, float] | None = None,
        extra_columns: Sequence[str] = (),
        responses: Sequence[ResponseSpec] | None = None,
    ) -> "Workbook":
        """Write a new campaign workbook.

        ``responses`` lists every measured response (one runs-sheet column
        each). When omitted the campaign has the single response
        ``response_name`` with standard deviation ``measurement_error``; when
        given, those two arguments are ignored and the first entry fills the
        legacy ``response_name``/``measurement_error`` metadata.
        """
        _require_openpyxl()
        from openpyxl import Workbook as _OpenpyxlWorkbook

        specs = (
            [ResponseSpec(str(r.name), float(r.sigma)) for r in responses]
            if responses
            else [ResponseSpec(str(response_name), float(measurement_error))]
        )
        response_names = [r.name for r in specs]
        if len(set(response_names)) != len(response_names):
            raise ValueError(f"duplicate response names in {response_names}")
        response_name = specs[0].name
        measurement_error = specs[0].sigma

        # Validate column names up front: duplicates or collisions with the
        # reserved/bookkeeping columns silently corrupt the runs sheet
        # (dict(zip(headers, row)) keeps only the last duplicate, so reads pick
        # the wrong column).
        for name in response_names:
            if name in RESERVED_COLUMN_NAMES:
                raise ValueError(
                    f"response name {name!r} is reserved for the workbook's own "
                    f"columns ({sorted(RESERVED_COLUMN_NAMES)}); choose another name."
                )
        input_names = [s.name for s in input_specs]
        seen: set[str] = set()
        for name in [*input_names, *extra_columns]:
            if name in BOOKKEEPING_COLUMNS or name in response_names:
                raise ValueError(
                    f"column name {name!r} is reserved (the workbook's own columns are "
                    f"{sorted(BOOKKEEPING_COLUMNS)}; responses are {response_names}); "
                    "rename the input/factor."
                )
            if name in seen:
                raise ValueError(f"duplicate column name {name!r}; names must be unique.")
            seen.add(name)
        for name in input_names:
            if name in RESERVED_COLUMN_NAMES:
                raise ValueError(
                    f"column name {name!r} is reserved (the workbook's own columns are "
                    f"{sorted(RESERVED_COLUMN_NAMES)}); rename the input/factor."
                )

        path = Path(path)
        wb = _OpenpyxlWorkbook()
        # Remove default sheet
        default = wb.active
        wb.remove(default)

        # Create all sheets in a stable order
        wb.create_sheet(SHEET_INSTRUCTIONS)
        wb.create_sheet(SHEET_RUNS)
        wb.create_sheet(SHEET_METADATA)
        wb.create_sheet(SHEET_PARAMETERS)
        wb.create_sheet(SHEET_ANOVA)
        wb.create_sheet(SHEET_FIM)
        wb.create_sheet(SHEET_HISTORY)

        # Instructions
        _write_instructions_sheet(wb[SHEET_INSTRUCTIONS])

        # Metadata. The base package is absent in environments that only carry the
        # `discopt.doe` namespace portion (Pyodide/WASM has no jax, so `discopt`
        # cannot be installed there); the stamp is provenance, not a dependency.
        try:
            import discopt as _discopt

            _discopt_version = _discopt.__version__
        except (ImportError, AttributeError):
            _discopt_version = "unknown"

        meta_rows: list[tuple[str, Any]] = [
            ("discopt_version", _discopt_version),
            ("created_at", _now_iso()),
            ("template", template or ""),
            ("template_args", json.dumps(template_args, sort_keys=True)),
            ("input_specs", json.dumps([s.to_dict() for s in input_specs], sort_keys=True)),
            ("criterion", criterion),
            ("measurement_error", float(measurement_error)),
            # Excel stores numbers as doubles, so an integer seed beyond 2**53
            # would come back as a different seed; store those as text.
            ("seed", int(seed) if abs(int(seed)) < 2**53 else str(int(seed))),
            ("response_name", response_name),
            ("responses", json.dumps([r.to_dict() for r in specs])),
            ("module_callable", module_callable or ""),
            (
                "param_initial_guess",
                json.dumps(param_initial_guess or {}, sort_keys=True),
            ),
        ]
        meta_sheet = wb[SHEET_METADATA]
        meta_sheet.append(["key", "value"])
        for k, v in meta_rows:
            meta_sheet.append([k, v])

        # Runs header row. Any ``extra_columns`` (e.g. "replicate" bookkeeping
        # for factorial/latin designs) sit between the design inputs and the
        # response so ``anova_report`` can pick them up as blocking factors.
        runs_sheet = wb[SHEET_RUNS]
        # "run_order" is blank unless the bench deviated from the order the
        # rows are written in -- the randomized order the design was created in.
        # A number there records what actually happened, without which the
        # deviation is lost and the drift check the randomization pays for runs
        # against an order that never happened.
        #
        # It goes *after* measured_at rather than next to the response, which
        # would read better on the sheet, because the response's column index is
        # part of this file's contract in practice: two of this package's own
        # notebooks write it by position, and so will other people's scripts.
        # New columns are appended; they do not shift the old ones.
        header = (
            ["run_id", "batch"]
            + [s.name for s in input_specs]
            + list(extra_columns)
            + response_names
            + ["measured_at", "run_order"]
        )
        runs_sheet.append(header)

        # Parameters header
        params_sheet = wb[SHEET_PARAMETERS]
        params_sheet.append(
            ["name", "estimate", "std_error", "ci_lower_95", "ci_upper_95", "updated_at"]
        )

        # History header
        hist_sheet = wb[SHEET_HISTORY]
        hist_sheet.append(["timestamp", "command", "args", "note"])

        # FIM sheet starts empty; populated by fit/extend.

        path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(path)
        obj = cls(path, wb)
        # The file on disk is the skeleton just written, nothing of the user's,
        # so the first save in this session has nothing to back up.
        obj._backed_up = True
        return obj

    @classmethod
    def open(cls, path: Path | str) -> "Workbook":
        _require_openpyxl()
        from openpyxl import load_workbook

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"workbook not found: {path}")
        try:
            wb = load_workbook(path)
        except Exception as exc:  # openpyxl raises InvalidFileException, BadZipFile, KeyError...
            from zipfile import BadZipFile

            from openpyxl.utils.exceptions import InvalidFileException

            if isinstance(exc, (InvalidFileException, BadZipFile, KeyError)):
                raise ValueError(
                    f"cannot open {path} as an Excel workbook ({exc}). Campaign "
                    "workbooks are .xlsx files written by `discopt doe new`."
                ) from exc
            raise
        required = {
            SHEET_RUNS,
            SHEET_METADATA,
            SHEET_PARAMETERS,
            SHEET_FIM,
            SHEET_HISTORY,
        }
        missing = required - set(wb.sheetnames)
        if missing:
            raise ValueError(f"workbook {path} is missing required sheets: {sorted(missing)}")
        obj = cls(path, wb)
        obj._check_runs_headers()
        if obj._has_embedded_objects():
            import warnings

            warnings.warn(
                f"workbook {path.name} contains charts or images; openpyxl "
                "cannot preserve them across a load+save, so they will be lost "
                "the next time this campaign writes to the file (fit/extend/"
                "optimize). Keep plots in a separate file. A one-time backup is "
                "written to the .bak sibling before the first save.",
                stacklevel=2,
            )
        return obj

    def _has_embedded_objects(self) -> bool:
        """True if any sheet carries charts or images openpyxl would drop."""
        for ws in self._wb.worksheets:
            if getattr(ws, "_charts", None) or getattr(ws, "_images", None):
                return True
        return False

    def save(self) -> None:
        # Back up the pre-session file once, before the first in-place write.
        # openpyxl load+save silently drops charts/images and other unsupported
        # content, so the .bak preserves whatever the user had.
        if not self._backed_up and self.path.exists():
            import shutil

            backup = self.path.with_name(self.path.name + ".bak")
            try:
                shutil.copy2(self.path, backup)
            except OSError:
                pass  # a failed backup must not block saving results
            self._backed_up = True
        self._wb.save(self.path)

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def metadata(self) -> dict[str, Any]:
        sheet = self._wb[SHEET_METADATA]
        out: dict[str, Any] = {}
        # Skip header row.
        for row in sheet.iter_rows(min_row=2, values_only=True):
            if not row or row[0] is None:
                continue
            out[str(row[0])] = row[1]
        return out

    def input_specs(self) -> list[InputSpec]:
        raw = self.metadata().get("input_specs") or "[]"
        return [InputSpec.from_dict(d) for d in json.loads(raw)]

    def response_name(self) -> str:
        """The first (for most campaigns, the only) response column."""
        return self.response_names()[0]

    def response_specs(self) -> list[ResponseSpec]:
        """Every measured response, in column order.

        Workbooks written before multi-response support carry only the scalar
        ``response_name``/``measurement_error`` keys; they read back as one
        response.
        """
        meta = self.metadata()
        raw = meta.get("responses")
        if raw:
            specs = [ResponseSpec.from_dict(d) for d in json.loads(raw)]
            if specs:
                return specs
        return [ResponseSpec(str(meta.get("response_name") or "y"), self.measurement_error())]

    def response_names(self) -> list[str]:
        return [r.name for r in self.response_specs()]

    def response_sigmas(self) -> dict[str, float]:
        return {r.name: r.sigma for r in self.response_specs()}

    def _has_response(self, row: Mapping[str, Any], names: Sequence[str] | None = None) -> bool:
        names = self.response_names() if names is None else names
        return any(_coerce_float(row.get(n)) is not None for n in names)

    def template_name(self) -> str | None:
        v = self.metadata().get("template")
        return str(v) if v else None

    def template_args(self) -> dict[str, Any]:
        raw = self.metadata().get("template_args") or "{}"
        result: dict[str, Any] = json.loads(raw)
        return result

    def module_callable(self) -> str | None:
        v = self.metadata().get("module_callable")
        return str(v) if v else None

    def param_initial_guess(self) -> dict[str, float]:
        raw = self.metadata().get("param_initial_guess") or "{}"
        out: dict[str, float] = {}
        for k, v in json.loads(raw).items():
            out[str(k)] = float(v)
        return out

    def criterion(self) -> str:
        v = self.metadata().get("criterion")
        return "determinant" if v is None or v == "" else str(v)

    def target_spec(self) -> dict[str, Any] | None:
        """The campaign's design target (see :meth:`discopt.doe.Target.from_spec`), if any."""
        raw = self.metadata().get("target")
        if not raw:
            return None
        spec: dict[str, Any] = json.loads(raw)
        return spec

    def set_target_spec(self, spec: Mapping[str, Any] | None) -> None:
        """Store (or with ``None`` clear) the design target that `extend` reuses."""
        self._set_metadata("target", json.dumps(dict(spec)) if spec else "")

    def constraints_spec(self) -> list[dict[str, Any]]:
        """The constraints on the runs (see :func:`discopt.doe.constraints_from_spec`)."""
        raw = self.metadata().get("constraints")
        spec: list[dict[str, Any]] = json.loads(raw) if raw else []
        return spec

    def set_constraints_spec(self, spec: Sequence[Mapping[str, Any]] | None) -> None:
        """Store (or with ``None`` clear) the constraints `extend` and `optimize` keep to."""
        self._set_metadata("constraints", json.dumps([dict(c) for c in spec]) if spec else "")

    def setup_ratio(self) -> float | None:
        """The setup/run variance ratio of the last fit, if it used one."""
        v = self.metadata().get("setup_ratio")
        return None if v is None or v == "" else float(v)

    def set_setup_ratio(self, ratio: float | None) -> None:
        self._set_metadata("setup_ratio", "" if ratio is None else repr(float(ratio)))

    def failed_runs(self) -> list[int]:
        """Ids of the runs marked as failed: made, but without a usable result."""
        raw = self.metadata().get("failed_runs")
        return [int(i) for i in json.loads(raw)] if raw else []

    def set_failed_runs(self, run_ids: Sequence[int]) -> None:
        """Mark exactly these runs as failed.

        They count neither as completed nor as pending, whatever their cells hold.
        """
        ids = sorted({int(i) for i in run_ids})
        unknown = sorted(set(ids) - {int(r["run_id"]) for r in self.all_runs()})
        if unknown:
            raise ValueError(f"no run with id {unknown} in the workbook")
        self._set_metadata("failed_runs", json.dumps(ids) if ids else "")

    def set_target_profile_cache(self, entry: Mapping[str, Any] | None) -> None:
        """Store the last ``status --profile`` result with the key it is valid for."""
        self._set_metadata("target_profile_cache", json.dumps(dict(entry)) if entry else "")

    def measurement_error(self) -> float:
        # `or 1.0` would turn a legitimately-stored 0.0 into 1.0; guard on
        # None/"" only so falsy-but-valid values survive the round-trip.
        v = self.metadata().get("measurement_error")
        return 1.0 if v is None or v == "" else float(v)

    def seed(self) -> int:
        # `or 42` would turn a stored seed of 0 into 42, breaking
        # reproducibility of campaigns created with --seed 0.
        v = self.metadata().get("seed")
        return 42 if v is None or v == "" else int(v)

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    def _runs_headers(self) -> list[str]:
        # Surrounding whitespace is stripped: a header typed as "y " in Excel
        # would otherwise not match the response "y" and every run would look
        # pending. Cell positions are unaffected (one entry per column).
        sheet = self._wb[SHEET_RUNS]
        first = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True), None)
        return [str(c).strip() if c is not None else "None" for c in (first or [])]

    def _check_runs_headers(self) -> None:
        """Refuse a runs sheet whose header row names a column twice.

        Rows are read as ``dict(zip(headers, row))``, so with two columns named
        ``y`` the last one would silently win -- and a partly filled re-measure
        column would replace the real responses.
        """
        sheet = self._wb[SHEET_RUNS]
        first = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True), None) or ()
        from openpyxl.utils import get_column_letter

        where: dict[str, list[str]] = {}
        for i, c in enumerate(first, start=1):
            if c is None or not str(c).strip():
                continue
            where.setdefault(str(c).strip(), []).append(get_column_letter(i))
        dups = {k: v for k, v in where.items() if len(v) > 1}
        if dups:
            listed = "; ".join(f"{k!r} in columns {', '.join(v)}" for k, v in dups.items())
            raise ValueError(
                f"the 'runs' sheet of {self.path} has duplicate column header(s): {listed}. "
                "Each column needs its own name (header whitespace is ignored); rename "
                "or delete the extra column."
            )

    def _input_column_names(self) -> list[str]:
        return [s.name for s in self.input_specs()]

    def _has_setups(self) -> bool:
        """Whether the runs sheet has the package's own ``setup`` column.

        It is appended after the other automatic columns, so an input or extra
        column that happens to be called ``setup`` comes before them.
        """
        headers = self._runs_headers()
        return (
            "setup" in headers[headers.index("measured_at") :]
            if "measured_at" in headers
            else False
        )

    def _add_setup_column(self) -> None:
        if self._has_setups():
            return
        headers = self._runs_headers()
        if "setup" in headers:
            raise ValueError(
                "a hard-to-change factor needs a column named 'setup' in the runs sheet, and "
                "this workbook already has an input or extra column of that name; rename it"
            )
        self._wb[SHEET_RUNS].cell(row=1, column=len(headers) + 1).value = "setup"

    def run_setups(self, runs: Sequence[Mapping[str, Any]]) -> list[Any] | None:
        """The setup each of these runs was made in, or ``None`` without a ``setup`` column.

        Runs with the same entry share a setup, also across batches. A blank
        entry is a setup of its own.
        """
        if not self._has_setups():
            return None
        out: list[Any] = []
        for run in runs:
            raw = run.get("setup")
            if raw is None or not str(raw).strip():
                out.append(("run", run.get("run_id")))
                continue
            try:
                out.append(float(raw))
            except (TypeError, ValueError):
                out.append(str(raw).strip())
        return out

    def append_runs(
        self,
        batch_idx: int,
        runs: Sequence[Mapping[str, object]],
        *,
        setups: Sequence[int] | None = None,
    ) -> list[int]:
        """Append a batch of pending runs to the workbook. Returns the new run_ids.

        ``setups`` numbers the setup of each run, for a hard-to-change factor.
        The numbers go in a ``setup`` column, counted on from those already there.
        """
        sheet = self._wb[SHEET_RUNS]
        first_setup = 0
        if setups is not None:
            if len(setups) != len(runs):
                raise ValueError(f"{len(setups)} setups for {len(runs)} runs")
            self._add_setup_column()
            used = [s for s in self.run_setups(self.all_runs()) or [] if isinstance(s, float)]
            first_setup = int(max(used, default=0))
        # Built from the header names rather than from slice positions: the
        # layout has grown a column before (run_order) and slicing is how that
        # kind of change turns into a silently misplaced value.
        headers = self._runs_headers()
        automatic = {"run_id", "batch", *self.response_names(), "measured_at", "run_order"}
        if self._has_setups():
            automatic.add("setup")
        middle = [h for h in headers[2:] if h not in automatic] or self._input_column_names()
        # Determine next run_id
        existing_ids = []
        for row in sheet.iter_rows(min_row=2, values_only=True):
            if row and row[0] is not None:
                try:
                    existing_ids.append(int(row[0]))
                except (TypeError, ValueError):
                    continue
        next_id = (max(existing_ids) + 1) if existing_ids else 1
        new_ids: list[int] = []
        for i, run in enumerate(runs):
            values: dict[str, Any] = {"run_id": next_id, "batch": int(batch_idx)}
            if setups is not None:
                values["setup"] = first_setup + int(setups[i])
            for nm in middle:
                v = run.get(nm)
                values[nm] = (
                    float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
                )
            # response, measured_at and run_order stay blank: the first two are
            # what marks a run pending, and the third is only written when the
            # bench departs from the order below.
            sheet.append([values.get(h) for h in headers])
            # A string level like "=A" would be stored by openpyxl as a live
            # formula (spreadsheet-injection). Force such cells to plain text.
            written = sheet[sheet.max_row]
            for cell in written:
                if isinstance(cell.value, str) and cell.value.startswith(("=", "+", "-", "@")):
                    cell.data_type = "s"
            new_ids.append(next_id)
            next_id += 1
        return new_ids

    def run_order(self) -> dict[int, int]:
        """The order the runs were executed in, ``{run_id: position}``.

        Read from the runs sheet's ``run_order`` column (after ``measured_at``).
        A blank ``run_order`` cell means that run went in ``run_id`` order,
        which is the randomized order the design was written in. A number
        overrides it, so a bench that ran #7 before #3 can say so and the drift
        check still sees the truth.

        Raises
        ------
        ValueError
            If the filled-in positions repeat, or a filled-in position equals
            the ``run_id`` position of a run left blank, which would make the
            order ambiguous. Partial completion is fine otherwise: the runs left
            blank keep their ``run_id`` position.
        """
        headers = self._runs_headers()
        if "run_order" not in headers:  # written before the column existed
            return {int(r["run_id"]): int(r["run_id"]) for r in self.all_runs()}
        out: dict[int, int] = {}
        stated: dict[int, int] = {}
        for row in self.all_runs():
            run_id = int(row["run_id"])
            raw = row.get("run_order")
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                out[run_id] = run_id
                continue
            try:
                position = int(float(raw))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"run {run_id} has run_order {raw!r}, which is not a number"
                ) from exc
            if position in stated:
                raise ValueError(
                    f"runs {stated[position]} and {run_id} both claim run_order {position}; "
                    "the executed order has to be unambiguous"
                )
            stated[position] = run_id
            out[run_id] = position
        # A stated position can also collide with the default position of a run
        # left blank (run 6 says 3 while run 3 is blank, so also 3): the order
        # is just as ambiguous, so say which runs to fill in.
        defaults = {pos: rid for rid, pos in out.items() if rid not in stated.values()}
        clashes = sorted(
            (pos, rid, defaults[pos])
            for pos, rid in stated.items()
            if pos in defaults and defaults[pos] != rid
        )
        if clashes:
            listed = "; ".join(
                f"run {rid} claims run_order {pos}, which is also run {other}'s position "
                "(its run_order is blank, so it keeps its run_id)"
                for pos, rid, other in clashes
            )
            raise ValueError(
                f"{listed}. The executed order has to be unambiguous: fill in run_order "
                "for the runs whose position changed as well."
            )
        return out

    def _cached_runs_rows(self) -> list[list[Any]]:
        """On-disk *computed* values of the runs sheet (Excel formula results).

        openpyxl returns the formula *text* for formula cells unless the
        workbook is opened with ``data_only=True``, which reads the value
        Excel cached when it last saved the file. We keep the ordinary
        (formula-preserving) handle for writing and consult this view only to
        resolve formula cells, so user-entered formulas survive round-trips.
        """
        from openpyxl import load_workbook

        dwb = load_workbook(self.path, data_only=True)
        sheet = dwb[SHEET_RUNS]
        return [list(r) for r in sheet.iter_rows(min_row=2, values_only=True)]

    def all_runs(self) -> list[dict[str, Any]]:
        """Return every run as a dict (including pending rows).

        Formula cells (e.g. a response entered as ``=AVERAGE(...)`` in Excel)
        are resolved to their cached computed values. A formula in the
        response column with no stored value raises a clear error rather than
        being silently treated as a pending run.
        """
        sheet = self._wb[SHEET_RUNS]
        headers = self._runs_headers()
        resp_idx = {headers.index(r) for r in self.response_names() if r in headers}
        cached_rows: list[list[Any]] | None = None
        out: list[dict[str, Any]] = []
        for r_i, row in enumerate(sheet.iter_rows(min_row=2, values_only=True)):
            if not row or row[0] is None:
                continue
            row = list(row)
            for c_i, val in enumerate(row):
                if not (isinstance(val, str) and val.startswith("=")):
                    continue
                if cached_rows is None:
                    cached_rows = self._cached_runs_rows()
                cached = cached_rows[r_i][c_i] if r_i < len(cached_rows) else None
                if cached is None and c_i in resp_idx:
                    raise ValueError(
                        f"run {row[0]}: response cell {headers[c_i]!r} contains "
                        f"the formula {val!r} but no computed value is stored. "
                        "Open the workbook in Excel/LibreOffice and save it so "
                        "the formula is evaluated, or enter a numeric value "
                        "directly."
                    )
                row[c_i] = cached
            out.append(dict(zip(headers, row)))
        _reject_duplicate_run_ids(out, self.path)
        return out

    def record_responses(
        self,
        responses: Mapping[int, Any] | Sequence[tuple[int, Any]],
        *,
        extra: Mapping[int, Mapping[str, Any]] | None = None,
        timestamp: bool = True,
        measured_at: Mapping[int, Any] | None = None,
    ) -> None:
        """Write measured responses into the runs sheet.

        Parameters
        ----------
        responses : mapping run_id -> value, or sequence of (run_id, value)
            The response for each run. A number fills the first response
            column; a mapping ``{response_name: value}`` fills several (any
            response it leaves out is untouched). ``None`` clears a cell; a run
            with every response cleared is pending again.
        extra : mapping run_id -> {column: value}, optional
            Other columns to fill for the same runs, e.g. a feasibility flag
            created with ``extra_columns``. Only existing columns may be set.
        timestamp : bool, default True
            Stamp ``measured_at`` with the current local time for each run
            given a value.
        measured_at : mapping run_id -> value, optional
            An explicit ``measured_at`` per run, written instead of the
            current time. Used when copying measurements from another
            workbook, so the original time travels with the value.

        Call :meth:`save` afterwards to write the file.
        """
        from datetime import datetime

        pairs = list(responses.items()) if isinstance(responses, Mapping) else list(responses)
        sheet = self._wb[SHEET_RUNS]
        headers = self._runs_headers()
        response_names = self.response_names()
        col = {h: i + 1 for i, h in enumerate(headers)}
        rows_by_id: dict[int, int] = {}
        for r_i, row in enumerate(sheet.iter_rows(min_row=2, values_only=True), start=2):
            if row and row[0] is not None:
                try:
                    rows_by_id[int(row[0])] = r_i
                except (TypeError, ValueError):
                    continue
        extra = dict(extra or {})
        unknown = [rid for rid, _ in pairs if int(rid) not in rows_by_id] + [
            rid for rid in [*extra, *(measured_at or {})] if int(rid) not in rows_by_id
        ]
        if unknown:
            raise ValueError(f"no run(s) with run_id {sorted(set(unknown))} in {self.path}")
        protected = {"run_id", "batch", *response_names, "measured_at"}
        for fields in extra.values():
            bad = [c for c in fields if c not in col or c in protected]
            if bad:
                raise ValueError(
                    f"cannot set column(s) {bad}; settable columns are "
                    f"{[h for h in headers if h not in protected]}"
                )
        stamp = datetime.now().isoformat(timespec="seconds")
        # Validate everything before writing anything, so a bad value cannot
        # leave the sheet half-updated.
        planned: list[tuple[int, dict[str, float | None]]] = []
        for rid, value in pairs:
            per = dict(value) if isinstance(value, Mapping) else {response_names[0]: value}
            unknown_resp = [k for k in per if k not in response_names]
            if unknown_resp:
                raise ValueError(
                    f"run {rid}: {unknown_resp} are not response columns ({response_names})"
                )
            clean: dict[str, float | None] = {}
            for name, v in per.items():
                if v is None:
                    clean[name] = None
                    continue
                f = float(v)
                if not np.isfinite(f):
                    raise ValueError(f"run {rid}: response {name!r} must be finite, got {v!r}")
                clean[name] = f
            planned.append((rows_by_id[int(rid)], clean))
        for r_i, clean in planned:
            for name, f in clean.items():
                sheet.cell(row=r_i, column=col[name]).value = f
            if timestamp and "measured_at" in col and any(f is not None for f in clean.values()):
                sheet.cell(row=r_i, column=col["measured_at"]).value = stamp
        if measured_at and "measured_at" in col:
            for rid, when in measured_at.items():
                sheet.cell(row=rows_by_id[int(rid)], column=col["measured_at"]).value = when
        for rid, fields in extra.items():
            for c, v in fields.items():
                sheet.cell(row=rows_by_id[int(rid)], column=col[c]).value = v

    def unreadable_responses(self, names: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Response cells that are filled in but are not a finite number.

        Such a cell (``"n/a"``, ``"--"``) is read as blank, so a run with no
        other response looks pending and is left out of an analysis. Each entry gives
        ``run_id``, the response ``name``, the cell as Excel names it
        (``cell``, e.g. ``"F7"``; ``row`` is the sheet row) and the ``value``,
        so a caller can say exactly which cell was ignored.
        """
        from openpyxl.utils import get_column_letter

        names = self.response_names() if names is None else list(names)
        headers = self._runs_headers()
        sheet = self._wb[SHEET_RUNS]
        sheet_rows = [
            r_i
            for r_i, row in enumerate(sheet.iter_rows(min_row=2, values_only=True), start=2)
            if row and row[0] is not None
        ]
        failed = set(self.failed_runs())
        out: list[dict[str, Any]] = []
        for r_i, run in zip(sheet_rows, self.all_runs()):
            if run.get("run_id") in failed:
                continue
            for n in names:
                if n not in headers:
                    continue
                raw = run.get(n)
                if raw is None or (isinstance(raw, str) and not raw.strip()):
                    continue
                v = _coerce_float(raw)
                if v is None or not np.isfinite(v):
                    out.append(
                        {
                            "run_id": run.get("run_id"),
                            "name": n,
                            "row": r_i,
                            "cell": f"{get_column_letter(headers.index(n) + 1)}{r_i}",
                            "value": raw,
                        }
                    )
        return out

    def _checked_runs(self) -> list[dict[str, Any]]:
        """:meth:`all_runs`, refusing response cells that are not measurements.

        A response cell holding ``TRUE``/``FALSE`` (read by Python as 1/0) or a
        non-finite number (``"nan"``, ``"inf"`` typed as text) would otherwise
        count the run as completed and feed a NaN or a fake 1.0 into the fit.
        Text that is not a number at all (``"n/a"``) is still read as blank;
        see :meth:`unreadable_responses`. The cells of a run marked as failed
        are not checked, since that run is left out whatever they hold.
        """
        from openpyxl.utils import get_column_letter

        runs = self.all_runs()
        headers = self._runs_headers()
        failed = set(self.failed_runs())
        bad: list[str] = []
        for run in runs:
            if run.get("run_id") in failed:
                continue
            for n in self.response_names():
                if n not in headers:
                    continue
                raw = run.get(n)
                if isinstance(raw, (bool, np.bool_)):
                    why = "a TRUE/FALSE value, not a measurement"
                else:
                    v = _coerce_float(raw)
                    if v is None or np.isfinite(v):
                        continue
                    why = "not a finite number"
                cell = f"{get_column_letter(headers.index(n) + 1)}"
                bad.append(f"run {run.get('run_id')} ({n!r}, column {cell}) = {raw!r} is {why}")
        if bad:
            raise ValueError(
                f"invalid response cell(s) in {self.path}: {'; '.join(bad)}. Enter the "
                "measured number, or clear the cell to mark the run pending."
            )
        return runs

    def pending_runs(self) -> list[dict[str, Any]]:
        """Runs with every response blank, except those marked as failed.

        Raises ``ValueError`` for a response cell that is boolean or not finite.
        """
        names, failed = self.response_names(), set(self.failed_runs())
        return [
            r
            for r in self._checked_runs()
            if not self._has_response(r, names) and r.get("run_id") not in failed
        ]

    def completed_runs(self) -> list[dict[str, Any]]:
        """Runs with at least one response filled in.

        With several responses a completed run may still have blank cells (a
        phase not assayed, say). Those are missing values: the fit drops them
        from the likelihood and the prior FIM counts only what was measured.
        Runs marked as failed (:meth:`set_failed_runs`) are left out.
        """
        names, failed = self.response_names(), set(self.failed_runs())
        return [
            r
            for r in self._checked_runs()
            if self._has_response(r, names) and r.get("run_id") not in failed
        ]

    def next_batch_index(self) -> int:
        batches = [r.get("batch") for r in self.all_runs()]
        ints = [int(b) for b in batches if b is not None]
        return (max(ints) + 1) if ints else 1

    # ------------------------------------------------------------------
    # Parameters / FIM
    # ------------------------------------------------------------------

    def write_parameters(
        self,
        names: list[str],
        estimates: dict[str, float],
        std_errors: dict[str, float],
        confidence_intervals: dict[str, tuple[float, float]],
        *,
        sigma: float | None = None,
        sigma_source: str | None = None,
    ) -> None:
        """Record the fit. ``sigma`` is the noise level behind ``std_errors``.

        The FIM sheet is written on the *declared* sigma scale, because that is
        what ``extend`` adds the next runs' information to and a design does not
        care about the overall scale. Storing the fitted sigma alongside it is
        what lets :meth:`read_covariance` turn that matrix back into the
        covariance the standard errors came from, instead of leaving a reader to
        recover the scale from a stored standard error.
        """
        if sigma is not None:
            self._set_metadata("sigma_hat", float(sigma))
        if sigma_source is not None:
            self._set_metadata("sigma_source", str(sigma_source))
        sheet = self._wb[SHEET_PARAMETERS]
        # Clear existing data rows, keep header.
        if sheet.max_row > 1:
            sheet.delete_rows(2, sheet.max_row - 1)
        ts = _now_iso()
        for name in names:
            est = float(estimates.get(name, float("nan")))
            se = float(std_errors.get(name, float("nan")))
            lo, hi = confidence_intervals.get(name, (float("nan"), float("nan")))
            sheet.append([name, est, se, float(lo), float(hi), ts])

    def write_anova(
        self,
        *,
        coefficients: list[dict[str, Any]],
        anova_rows: list[dict[str, Any]],
        fit_summary: list[tuple[str, Any]],
    ) -> None:
        """Write the regression report (coefficients + ANOVA + summary) sheet.

        ``coefficients`` rows: ``name``, ``estimate``, ``std_error``,
        ``t_statistic``, ``p_value``, ``ci_lower_95``, ``ci_upper_95``.
        ``anova_rows`` rows: ``source``, ``ss``, ``df``, ``ms``,
        ``f_statistic``, ``p_value`` (last two may be ``None`` for the
        Residual / Total rows). ``fit_summary`` is an ordered list of
        ``(label, value)`` pairs.
        """
        from openpyxl.styles import Alignment, Font

        if SHEET_ANOVA not in self._wb.sheetnames:
            self._wb.create_sheet(SHEET_ANOVA)
        sheet = self._wb[SHEET_ANOVA]
        if sheet.max_row >= 1:
            sheet.delete_rows(1, sheet.max_row)

        # Column widths tuned for the longest expected content.
        widths = {"A": 22, "B": 16, "C": 8, "D": 16, "E": 14, "F": 14, "G": 14}
        for col, w in widths.items():
            sheet.column_dimensions[col].width = w

        h1 = Font(name="Calibri", size=14, bold=True)
        h2_font = Font(name="Calibri", size=11, bold=True)
        body = Font(name="Calibri", size=11)
        right = Alignment(horizontal="right")

        def _section(row: int, title: str) -> int:
            cell = sheet.cell(row=row, column=1, value=title)
            cell.font = h1
            return row + 1

        def _header(row: int, cols: list[str]) -> int:
            for j, name in enumerate(cols, start=1):
                c = sheet.cell(row=row, column=j, value=name)
                c.font = h2_font
            return row + 1

        def _num(row: int, col: int, value: Any, fmt: str = "0.0000") -> None:
            c = sheet.cell(row=row, column=col, value=value)
            c.font = body
            c.alignment = right
            if isinstance(value, (int, float)) and value is not None:
                c.number_format = fmt

        r = 1
        # --- Coefficients ---
        r = _section(r, "Coefficients")
        r = _header(
            r,
            [
                "name",
                "estimate",
                "std_error",
                "t_statistic",
                "p_value",
                "ci_lower_95",
                "ci_upper_95",
            ],
        )
        for coef in coefficients:
            sheet.cell(row=r, column=1, value=coef["name"]).font = body
            _num(r, 2, coef.get("estimate"), "0.000000")
            _num(r, 3, coef.get("std_error"), "0.0000E+00")
            _num(r, 4, coef.get("t_statistic"), "0.0000")
            _num(r, 5, coef.get("p_value"), "0.0000E+00")
            _num(r, 6, coef.get("ci_lower_95"), "0.000000")
            _num(r, 7, coef.get("ci_upper_95"), "0.000000")
            r += 1
        r += 1  # blank spacer

        # --- ANOVA table ---
        r = _section(r, "ANOVA")
        r = _header(r, ["source", "SS", "df", "MS", "F", "p_value"])
        for row in anova_rows:
            sheet.cell(row=r, column=1, value=row["source"]).font = body
            _num(r, 2, row.get("ss"), "0.000000")
            _num(r, 3, row.get("df"), "0")
            _num(r, 4, row.get("ms"), "0.000000")
            _num(r, 5, row.get("f_statistic"), "0.0000")
            _num(r, 6, row.get("p_value"), "0.0000E+00")
            r += 1
        r += 1

        # --- Fit summary ---
        r = _section(r, "Fit summary")
        for label, value in fit_summary:
            sheet.cell(row=r, column=1, value=label).font = body
            if isinstance(value, float):
                _num(r, 2, value, "0.000000")
            else:
                c = sheet.cell(row=r, column=2, value=value)
                c.font = body
                c.alignment = right
            r += 1

    def _set_metadata(self, key: str, value: Any) -> None:
        """Upsert one key in the metadata sheet."""
        sheet = self._wb[SHEET_METADATA]
        for row in sheet.iter_rows(min_row=2):
            if row[0].value is not None and str(row[0].value) == key:
                row[1].value = value
                return
        sheet.append([key, value])

    def fitted_sigma(self) -> tuple[float | None, str | None]:
        """The noise level behind the stored standard errors, and where it came from.

        ``(None, None)`` for a workbook written before this was recorded, or one
        that has not been fitted.
        """
        meta = self.metadata()
        raw = meta.get("sigma_hat")
        if raw is None or raw == "":
            return None, None
        source = meta.get("sigma_source")
        return float(raw), (None if source is None or source == "" else str(source))

    def read_covariance(self) -> tuple[np.ndarray, list[str]] | None:
        """The parameter covariance behind the stored standard errors.

        The stored information matrix is on the declared-sigma scale, so this is
        ``inv(F) * (sigma_hat / sigma_declared)**2``. Returns ``None`` when the
        workbook has no FIM, or was written before the fitted sigma was
        recorded -- in which case the standard errors themselves are still in
        the parameters sheet.
        """
        read = self.read_fim()
        if read is None:
            return None
        fim, names = read
        sigma_hat, _ = self.fitted_sigma()
        if sigma_hat is None:
            return None
        declared = self.measurement_error()
        if declared <= 0.0:
            return None
        try:
            cov = np.linalg.inv(fim)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(fim)
        return cov * (sigma_hat / declared) ** 2, names

    def read_parameters(self) -> list[dict[str, Any]]:
        sheet = self._wb[SHEET_PARAMETERS]
        out: list[dict[str, Any]] = []
        for row in sheet.iter_rows(min_row=2, values_only=True):
            if not row or row[0] is None:
                continue
            out.append(
                {
                    "name": str(row[0]),
                    "estimate": _coerce_float(row[1]),
                    "std_error": _coerce_float(row[2]),
                    "ci_lower_95": _coerce_float(row[3]),
                    "ci_upper_95": _coerce_float(row[4]),
                    "updated_at": row[5],
                }
            )
        return out

    def write_fim(self, fim: np.ndarray, names: list[str]) -> None:
        sheet = self._wb[SHEET_FIM]
        if sheet.max_row >= 1:
            sheet.delete_rows(1, sheet.max_row)
        sheet.append([""] + list(names))
        for i, name in enumerate(names):
            sheet.append([name] + [float(fim[i, j]) for j in range(len(names))])

    def read_fim(self) -> tuple[np.ndarray, list[str]] | None:
        sheet = self._wb[SHEET_FIM]
        rows = list(sheet.iter_rows(values_only=True))
        if not rows or len(rows) < 2:
            return None
        header = rows[0]
        names = [str(c) for c in header[1:] if c is not None]
        if not names:
            return None
        n = len(names)
        m = np.zeros((n, n), dtype=np.float64)
        for i, row in enumerate(rows[1 : 1 + n]):
            for j in range(n):
                val = _coerce_float(row[1 + j])
                m[i, j] = 0.0 if val is None else val
        return m, names

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    def log(self, command: str, args: dict[str, Any] | None = None, note: str = "") -> None:
        sheet = self._wb[SHEET_HISTORY]
        sheet.append([_now_iso(), command, json.dumps(args or {}, sort_keys=True), note])

    # ------------------------------------------------------------------
    # Rebuild Experiment from metadata
    # ------------------------------------------------------------------

    @staticmethod
    def _reject_non_parametric(template: str) -> None:
        """Raise when ``template`` is one the fit/extend verbs cannot handle."""
        from discopt.doe.templates import COMBINATORIAL_TEMPLATES

        if template == "supersaturated":
            raise ValueError(
                "workbook uses the supersaturated template; use `discopt doe screen` "
                "instead of fit/extend"
            )
        if template in COMBINATORIAL_TEMPLATES:
            raise ValueError(
                f"workbook uses combinatorial template {template!r}; use `discopt doe anova` "
                "instead of fit/extend"
            )
        if template == "optimize":
            raise ValueError(
                "workbook uses the active-learning 'optimize' template; use "
                "`discopt doe optimize` instead of fit/extend"
            )

    def symbolic_model(self):
        """Rebuild the user-defined model this campaign was designed for.

        The workbook stores the response *expression*, never executable source,
        so this parses rather than evaluates — opening a campaign someone sent
        you runs none of their code. See :mod:`discopt.doe.symbolic`.
        """
        from discopt.doe.symbolic import SymbolicModel
        from discopt.doe.templates import SYMBOLIC_TEMPLATE

        template = self.metadata().get("template") or ""
        if template != SYMBOLIC_TEMPLATE:
            raise ValueError(
                f"workbook uses template {template!r}, not a user-defined model; "
                "there is no expression to rebuild"
            )
        return SymbolicModel.from_metadata(
            self.template_args(),
            response_name=self.response_name(),
            measurement_error=self.measurement_error(),
        )

    def parameter_names(self) -> list[str]:
        """Return the parameter-name order without constructing an Experiment.

        Same ordering as ``rebuild_experiment()[1]``, derived from the template
        metadata alone. Every built-in template is linear in its parameters, so
        the names are a pure function of the template, degree, and input count.
        Callers that only need the ordering — ``do_fit`` builds its design matrix
        from it — should prefer this: it stays clear of ``discopt.modeling``, and
        so works where the base package cannot be installed.
        """
        from discopt.doe.templates import SYMBOLIC_TEMPLATE, template_parameter_names

        template = self.metadata().get("template") or ""
        self._reject_non_parametric(template)
        if template == SYMBOLIC_TEMPLATE:
            return list(self.symbolic_model().parameter_names)
        if not template:
            raise ValueError(
                "workbook has no template (a --module experiment); parameter names "
                "come from the model itself, so use rebuild_experiment() instead"
            )
        args = self.template_args()
        degree = args.get("degree")
        return template_parameter_names(
            template,
            degree=int(degree) if degree is not None else None,
            n_inputs=len(self.input_specs()),
            basis=args.get("basis"),
        )

    def rebuild_experiment(self) -> tuple[Experiment, list[str]]:
        """Reconstruct the campaign's :class:`Experiment` and parameter-name order.

        Returns ``(experiment, parameter_names)``. Parameter names come
        from the :class:`ExperimentModel` so they match the order used
        by FIM / covariance matrices throughout this module.
        """
        from discopt.doe.templates import CLASSICAL_TEMPLATES, build_template

        meta = self.metadata()
        template = meta.get("template") or ""
        self._reject_non_parametric(template)
        if template in CLASSICAL_TEMPLATES:
            # A classical design records a regression basis, not a generative
            # model, so there is no Experiment to rebuild. `fit` works via
            # parameter_names(), and `extend` augments the design through that
            # basis (`linear_batch_design`) without needing an Experiment.
            raise ValueError(
                f"workbook uses classical design template {template!r}, which carries a "
                "regression basis rather than a model, so there is no Experiment to "
                "rebuild. `discopt doe fit`, `anova` and `extend` all work from the basis; "
                "in Python use discopt.doe.linear_design.linear_batch_design."
            )
        specs = self.input_specs()
        response = self.response_name()
        sigma = self.measurement_error()
        if template:
            args = self.template_args()
            degree = args.get("degree")
            mixture_total = args.get("mixture_total")
            inputs = [(s.name, s.lb, s.ub) for s in specs]
            exp = build_template(
                template,
                inputs=inputs,
                response_name=response,
                measurement_error=sigma,
                degree=int(degree) if degree is not None else None,
                mixture_total=float(mixture_total) if mixture_total is not None else None,
            )
        else:
            mod_call = self.module_callable()
            if not mod_call:
                raise ValueError(
                    "workbook has no template and no module_callable; cannot rebuild experiment"
                )
            # Resolve the model next to the workbook first, so a campaign
            # opened by path works from any directory (issue #48).
            exp = _load_module_callable(mod_call, search_dirs=[self.path.resolve().parent])
            # Workbooks written before multi-response support recorded only the
            # CLI's --response/--error, which never reached a module model (it
            # always used its own measurement errors). Only a stored
            # ``responses`` list is authoritative.
            if self.metadata().get("responses"):
                exp = module_experiment_with_sigmas(
                    exp, self.response_sigmas(), self.param_initial_guess()
                )

        em = exp.create_model(**self.param_initial_guess())
        return exp, em.parameter_names


def module_experiment_with_sigmas(
    experiment: Experiment,
    sigmas: Mapping[str, float],
    param_guess: Mapping[str, float] | None = None,
) -> Experiment:
    """Return ``experiment`` with its responses' measurement errors replaced.

    ``sigmas`` must name exactly the model's responses (the workbook's response
    columns are the model's responses, so a mismatch means the module changed
    under the campaign). When every sigma already matches the model's own, the
    experiment is returned unchanged.
    """
    em = experiment.create_model(**dict(param_guess or {}))
    model_names = list(em.response_names)
    if set(model_names) != set(sigmas):
        raise ValueError(
            f"the workbook's responses {sorted(sigmas)} do not match the model's "
            f"responses {sorted(model_names)}; was the module changed after the "
            "campaign was created?"
        )
    bad = [n for n, s in sigmas.items() if not (float(s) > 0 and np.isfinite(float(s)))]
    if bad:
        raise ValueError(f"measurement error must be positive and finite for {bad}")
    if all(float(em.measurement_error[n]) == float(sigmas[n]) for n in model_names):
        return experiment
    return _sigma_override(experiment, {n: float(sigmas[n]) for n in model_names})


def _sigma_override(inner: Any, sigmas: dict[str, float]) -> Experiment:
    """Wrap ``inner`` so its ExperimentModel reports ``sigmas`` as measurement errors.

    The class is built on first use: ``discopt.estimate`` needs the base
    package, which this module otherwise avoids importing (see the top).
    """
    from discopt.estimate import Experiment as _Experiment
    from discopt.estimate import ExperimentModel

    class _SigmaOverrideExperiment(_Experiment):
        def __init__(self, inner: Any, sigmas: dict[str, float]) -> None:
            self.inner = inner
            self.sigmas = dict(sigmas)

        def create_model(self, **kwargs: Any):
            em = self.inner.create_model(**kwargs)
            return ExperimentModel(
                model=em.model,
                unknown_parameters=em.unknown_parameters,
                design_inputs=em.design_inputs,
                responses=em.responses,
                measurement_error={n: self.sigmas[n] for n in em.responses},
            )

    return _SigmaOverrideExperiment(inner, sigmas)


def _load_module_callable(spec: str, search_dirs: Sequence[str | Path] = ()) -> Experiment:
    """Load ``"pkg.mod:callable"`` and return the callable's result.

    The callable must take no required arguments and return an
    :class:`Experiment` instance.

    While importing and calling it, ``search_dirs`` and then the current
    working directory are put at the front of ``sys.path``. A console script's
    ``sys.path[0]`` is its bin directory, not the working directory, so without
    this a ``my_model.py`` sitting next to the user (or next to the workbook)
    would not be importable unless they set ``PYTHONPATH``.
    """
    import importlib

    # Runtime isinstance check, so this needs the real class rather than the
    # TYPE_CHECKING-only import at the top of the module.
    from discopt.estimate import Experiment

    if ":" not in spec:
        raise ValueError(f"--module must be of the form 'pkg.mod:callable', got {spec!r}")
    mod_name, _, attr = spec.partition(":")
    if not mod_name or not attr:
        raise ValueError(f"invalid module spec {spec!r}")
    with _prepended_sys_path([*search_dirs, Path.cwd()]):
        mod = importlib.import_module(mod_name)
        try:
            target = getattr(mod, attr)
        except AttributeError as e:
            raise ValueError(f"{mod_name!r} has no attribute {attr!r}") from e
        obj = target() if callable(target) else target
    if not isinstance(obj, Experiment):
        raise TypeError(
            f"{spec!r} did not produce an Experiment instance (got {type(obj).__name__})"
        )
    return obj


@contextlib.contextmanager
def _prepended_sys_path(dirs: Sequence[str | Path]) -> Iterator[None]:
    """Temporarily put ``dirs`` (in order, deduplicated) at the front of ``sys.path``.

    Only the entries added here are removed afterwards, so path changes the
    imported module makes for itself survive.
    """
    added: list[str] = []
    for d in dirs:
        entry = str(Path(d).resolve())
        if entry not in added:
            added.append(entry)
    sys.path[0:0] = added
    try:
        yield
    finally:
        for entry in added:
            try:
                sys.path.remove(entry)
            except ValueError:
                pass


__all__ = [
    "InputSpec",
    "ResponseSpec",
    "Workbook",
    "SHEET_ANOVA",
    "SHEET_FIM",
    "SHEET_HISTORY",
    "SHEET_INSTRUCTIONS",
    "SHEET_METADATA",
    "SHEET_PARAMETERS",
    "SHEET_RUNS",
]
