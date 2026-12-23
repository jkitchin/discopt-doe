"""Python glue between the browser UI and ``discopt.doe``.

Loaded into Pyodide by ``app.js`` and driven entirely through the functions at
the bottom of this file. Every one takes and returns a JSON string, so nothing
but plain text crosses the JS boundary and no ``PyProxy`` needs to be kept
alive on the JavaScript side.

Two things make this thin rather than a reimplementation:

* Pyodide provides a virtual filesystem, so ``Workbook`` needs no changes —
  uploaded bytes are written to ``/work`` and read back from it. The app is
  stateless in the sense that matters (nothing is retained between visits, all
  state lives in the file the user holds), without the workbook layer having to
  become path-free.
* The base ``discopt`` package cannot be installed here — it ships only
  platform wheels and depends on jax, jaxlib, and a native solver, none of
  which have WebAssembly builds. So this drives only the dependency-light
  half of the package: the classical designs, the closed-form linear FIM,
  OLS fitting, and ANOVA. ``NewParams.use_linear_design`` is what routes the
  parametric templates away from autodiff; the designs it produces are
  identical, because every built-in template is linear in its parameters.
"""

from __future__ import annotations

import json
import math
import re
import traceback
from pathlib import Path
from typing import Any, Callable

WORK_DIR = Path("/work")

# Templates the browser build offers, grouped for the UI. The active-learning
# "optimize" template is absent: its surrogate round needs scikit-learn, which
# Pyodide does have, but the round itself is out of scope for phase 1.
TEMPLATE_GROUPS = [
    {
        "label": "Your own model",
        "hint": "Write the response formula; it is differentiated symbolically.",
        "templates": ["symbolic"],
    },
    {
        "label": "Space-filling & response surface",
        "hint": "Closed-form classical designs. No model assumed up front.",
        "templates": [
            "latin-hypercube",
            "maxpro",
            "uniform",
            "central-composite",
            "box-behnken",
            "doehlert",
        ],
    },
    {
        "label": "Screening & blocking",
        "hint": "Which factors matter, and how to block out nuisance variation.",
        "templates": [
            "factorial-2level",
            "fractional-factorial",
            "plackett-burman",
            "supersaturated",
            "definitive-screening",
            "latin-square",
            "graeco-latin",
            "hyper-graeco-latin",
        ],
    },
    {
        "label": "Mixed-level & robust design",
        "hint": "Factors with any number of levels, and settings robust to noise.",
        "templates": ["generalized-subset", "orthogonal-array", "taguchi"],
    },
    {
        "label": "Model-based optimal",
        "hint": "Maximize information about a specific model's parameters.",
        "templates": [
            "linear",
            "polynomial-1d",
            "response-surface-2d",
            "response-surface-3d",
            "scheffe-linear",
            "scheffe-quadratic",
            "scheffe-special-cubic",
        ],
    },
]

# The design-target fields (see discopt.doe.cli.target_spec_from_text): offered
# wherever the design is optimized for a model.
TARGET_OPTIONS = ["targets", "tolerances", "relative_precision"]

# Limits on the runs (see discopt.doe.cli.constraints_from_text): offered
# wherever the runs are searched for.
CONSTRAINT_OPTIONS = ["constraints"]

# Per-template UI metadata: which factor input style applies, and which extra
# options to render. Kept here rather than in JS so the CLI stays the single
# source of truth for what each template actually accepts.
TEMPLATE_UI: dict[str, dict[str, Any]] = {
    "symbolic": {
        "factors": "bounds",
        "options": ["n", "criterion", *TARGET_OPTIONS, *CONSTRAINT_OPTIONS],
        "min": 1,
        "max": 6,
        # Drives the model editor: an expression box plus a parameter table.
        "model_editor": True,
        "example": {
            "expression": "k0 * exp(-Ea / (8.314 * T))",
            "parameters": [
                {"name": "k0", "value": 2.0},
                {"name": "Ea", "value": 5000.0},
            ],
            "factors": [{"name": "T", "low": 300.0, "high": 500.0}],
            "response": "rate",
            "n": 6,
        },
    },
    "latin-hypercube": {
        "factors": "bounds",
        "options": ["n", "optimize", "basis"],
        "min": 1,
        "max": 12,
    },
    "maxpro": {
        "factors": "bounds",
        "options": ["n", "latin", "basis"],
        "min": 1,
        "max": 12,
    },
    "uniform": {
        "factors": "bounds",
        "options": ["n", "n_levels", "discrepancy", "basis"],
        "min": 1,
        "max": 12,
    },
    "central-composite": {
        "factors": "bounds",
        "options": ["center_points", "alpha", "outside_bounds"],
        "min": 2,
        "max": 6,
    },
    "box-behnken": {"factors": "bounds", "options": ["center_points"], "min": 3, "max": 5},
    "doehlert": {"factors": "bounds", "options": ["center_points"], "min": 2, "max": 10},
    "factorial-2level": {
        "factors": "levels2",
        "options": ["center_points", "replicates"],
        "min": 2,
        "max": 8,
    },
    "fractional-factorial": {
        "factors": "levels2",
        "options": ["generators", "center_points", "replicates"],
        "min": 3,
        "max": 15,
    },
    "plackett-burman": {
        "factors": "levels2",
        "options": ["runs", "center_points", "replicates"],
        "min": 2,
        "max": 23,
    },
    # More factors than runs; analysed with run_screen (the Lasso), not ANOVA.
    "supersaturated": {
        "factors": "levels2",
        "options": ["runs", "center_points", "replicates"],
        "min": 6,
        "max": 100,
    },
    "definitive-screening": {
        "factors": "bounds",
        "options": ["fake_factors", "center_points", "basis"],
        "min": 3,
        "max": 12,
    },
    "latin-square": {"factors": "levels", "options": ["replicates"], "min": 3, "max": 3},
    "graeco-latin": {"factors": "levels", "options": ["replicates"], "min": 4, "max": 4},
    "hyper-graeco-latin": {"factors": "levels", "options": ["replicates"], "min": 5, "max": 5},
    "generalized-subset": {
        "factors": "levels",
        "options": ["reduction", "subsets", "replicates"],
        "min": 2,
        "max": 8,
    },
    "orthogonal-array": {
        "factors": "levels",
        "options": ["array", "replicates"],
        "min": 2,
        "max": 12,
    },
    # The factor table holds the control factors; the noise factors (the
    # outer array) go in a text option, as on the command line.
    "taguchi": {
        "factors": "levels",
        "options": ["noise", "sn_kind", "array", "outer_array", "replicates"],
        "min": 1,
        "max": 8,
    },
    "linear": {
        "factors": "bounds",
        "options": ["n", "criterion", *TARGET_OPTIONS, *CONSTRAINT_OPTIONS],
        "min": 1,
        "max": 8,
    },
    "polynomial-1d": {
        "factors": "bounds",
        "options": ["n", "degree", "criterion", *TARGET_OPTIONS, *CONSTRAINT_OPTIONS],
        "min": 1,
        "max": 1,
    },
    "response-surface-2d": {
        "factors": "bounds",
        "options": ["n", "criterion", *TARGET_OPTIONS, *CONSTRAINT_OPTIONS],
        "min": 2,
        "max": 2,
    },
    "response-surface-3d": {
        "factors": "bounds",
        "options": ["n", "criterion", *TARGET_OPTIONS, *CONSTRAINT_OPTIONS],
        "min": 3,
        "max": 3,
    },
    "scheffe-linear": {
        "factors": "bounds",
        "options": ["n", "mixture_total", "criterion", *CONSTRAINT_OPTIONS],
        "min": 2,
        "max": 8,
    },
    "scheffe-quadratic": {
        "factors": "bounds",
        "options": ["n", "mixture_total", "criterion", *CONSTRAINT_OPTIONS],
        "min": 2,
        "max": 8,
    },
    "scheffe-special-cubic": {
        "factors": "bounds",
        "options": ["n", "mixture_total", "criterion", *CONSTRAINT_OPTIONS],
        "min": 3,
        "max": 8,
    },
}

DESIGN_PATH = WORK_DIR / "design.xlsx"
UPLOAD_PATH = WORK_DIR / "upload.xlsx"
# A Doehlert follow-up (shift / add-factor) is written here; its source is
# copied under its own file name first, so the new workbook's provenance names
# the file the user dropped rather than this page's scratch path.
NEXT_PATH = WORK_DIR / "next.xlsx"
SOURCE_DIR = WORK_DIR / "source"


def _sanitize(obj: Any) -> Any:
    """Replace NaN/±inf with None so ``json.dumps`` emits valid JSON.

    Mirrors the CLI's ``_sanitize_json``: JavaScript has no literal for these,
    and ``JSON.parse`` rejects the bare tokens Python would otherwise write.
    """
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _ok(payload: dict[str, Any]) -> str:
    return json.dumps({"ok": True, **_sanitize(payload)})


def _err(message: str, *, detail: str = "") -> str:
    return json.dumps({"ok": False, "error": message, "detail": detail})


def _guard(fn: Callable[..., str]) -> Callable[..., str]:
    """Turn any exception into a JSON error rather than a JS-side throw."""

    def wrapper(*args: Any, **kwargs: Any) -> str:
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - the boundary must not leak
            return _err(str(e) or e.__class__.__name__, detail=traceback.format_exc())

    wrapper.__name__ = fn.__name__
    return wrapper


@_guard
def describe_templates() -> str:
    """Return the template catalogue plus the UI metadata for each."""
    from discopt.doe.cli import do_templates

    descriptions = {t["name"]: t["description"] for t in do_templates()["templates"]}
    groups = []
    for group in TEMPLATE_GROUPS:
        entries = [
            {
                "name": name,
                "description": descriptions.get(name, ""),
                **TEMPLATE_UI.get(name, {}),
            }
            for name in group["templates"]
            if name in descriptions
        ]
        groups.append({"label": group["label"], "hint": group["hint"], "templates": entries})
    return _ok({"groups": groups})


def _maybe_number(v: Any) -> object:
    """A level as a float when it reads as a number, else the stripped text."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    s = str(v).strip()
    try:
        return float(s)
    except ValueError:
        return s


@_guard
def create_design(spec_json: str) -> str:
    """Build a design workbook at :data:`DESIGN_PATH` and return its summary.

    ``spec_json`` carries the template name, the factor rows, and whatever
    template-specific options the UI collected.
    """
    from discopt.doe.cli import NewParams, constraints_from_text, do_new, target_spec_from_text
    from discopt.doe.linear_design import LINEAR_TEMPLATES
    from discopt.doe.templates import MIXED_LEVEL_TEMPLATES

    spec = json.loads(spec_json)
    template = spec["template"]
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    DESIGN_PATH.unlink(missing_ok=True)

    inputs: list[tuple[str, float, float]] = []
    levels: dict[str, list[object]] | None = None
    factor_pairs: dict[str, tuple[object, object]] | None = None

    style = TEMPLATE_UI.get(template, {}).get("factors", "bounds")
    # A dict keyed on the name would keep the last of two rows called "T" and
    # silently drop the first; refuse the table instead.
    seen_names: set[str] = set()
    for row in spec["factors"]:
        name = str(row.get("name") or "").strip()
        if name in seen_names:
            raise ValueError(f"two factors are named {name!r}; factor names must be unique")
        seen_names.add(name)
    if style == "bounds":
        for row in spec["factors"]:
            inputs.append((row["name"], float(row["low"]), float(row["high"])))
    elif style == "levels2":
        # The level boxes are text inputs (a level may be "lo"/"hi"), so a
        # numeric level arrives as the string "-1". Convert numeric strings the
        # way the CLI's NAME:LOW:HIGH parser does, or every factor is treated as
        # categorical and centre points are refused.
        factor_pairs = {
            row["name"]: (_maybe_number(row["low"]), _maybe_number(row["high"]))
            for row in spec["factors"]
        }
    else:  # "levels" — the Latin-square family and the mixed-level designs
        levels = {
            row["name"]: [v.strip() for v in str(row["levels"]).split(",") if v.strip()]
            for row in spec["factors"]
        }
        if template in MIXED_LEVEL_TEMPLATES:
            # As on the command line: a factor whose levels are all numbers
            # is numeric, so its level means come out in numeric order.
            levels = {n: _numeric_levels(v) for n, v in levels.items()}

    # A user-defined model: the parameter table carries both the names (whose
    # order fixes the FIM layout) and the nominal values the design is centred on.
    nominal: dict[str, float] = {}
    for row in spec.get("parameters") or []:
        name = str(row.get("name") or "").strip()
        if name:
            nominal[name] = float(row.get("value") or 0.0)

    params = NewParams(
        output=DESIGN_PATH,
        n=int(spec.get("n") or 1),
        inputs=inputs,
        response_name=spec.get("response") or "y",
        measurement_error=float(spec.get("error") or 1.0),
        criterion=spec.get("criterion") or "determinant",
        seed=int(spec.get("seed") or 42),
        n_starts=int(spec.get("n_starts") or 8),
        template=template,
        degree=int(spec["degree"]) if spec.get("degree") not in (None, "") else None,
        mixture_total=(
            float(spec["mixture_total"]) if spec.get("mixture_total") not in (None, "") else None
        ),
        levels=levels,
        replicates=_int_option(spec, "replicates", 1),
        factor_pairs=factor_pairs,
        # Blank is the design's own default; an explicit 0 means no centre runs.
        center_points=(
            int(spec["center_points"]) if spec.get("center_points") not in (None, "") else None
        ),
        basis=spec.get("basis") or "quadratic",
        alpha=str(spec.get("alpha") or "rotatable"),
        within_bounds=not bool(spec.get("outside_bounds")),
        # Screening-design options. The fractional factorial only offers the
        # generator route here: the MILP fraction search needs the base discopt
        # solver, which has no WebAssembly build.
        generators=[g.strip() for g in str(spec.get("generators") or "").split(",") if g.strip()]
        or None,
        runs=int(spec["runs"]) if spec.get("runs") not in (None, "") else None,
        fake_factors=int(spec.get("fake_factors") or 0),
        lhs_optimize=str(spec.get("optimize") or "discrepancy"),
        maxpro_latin=bool(spec.get("latin")),
        ud_levels=int(spec["n_levels"]) if spec.get("n_levels") not in (None, "") else None,
        ud_discrepancy=str(spec.get("discrepancy") or "centered"),
        # The autodiff path cannot run here; the closed form is exact for every
        # one of these templates, so route the parametric family through it.
        use_linear_design=template in LINEAR_TEMPLATES,
        expression=(spec.get("expression") or None),
        param_initial_guess=nominal,
        force=True,
        # Design for chosen quantities instead of every parameter; stored in
        # the workbook, so a later CLI `extend` reuses it.
        target=target_spec_from_text(
            spec.get("targets"), spec.get("tolerances"), bool(spec.get("relative_precision"))
        ),
        constraints=constraints_from_text(spec.get("constraints")),
        # Mixed-level design options.
        reduction=_int_option(spec, "reduction", 2),
        subsets=_parse_subsets(spec.get("subsets")),
        array=str(spec.get("array") or "").strip() or None,
        noise_levels=_parse_noise(spec.get("noise")),
        outer_array=str(spec.get("outer_array") or "").strip() or None,
        sn_kind=str(spec.get("sn_kind") or "larger"),
    )

    out = do_new(params)
    out["download_name"] = f"{template}-campaign.xlsx"
    out["file_path"] = str(DESIGN_PATH)

    # The model the design was built for, read back from the workbook it was
    # written into — so what the page shows is what the campaign carries.
    from discopt.doe.workbook import Workbook

    out["model"] = _model_summary(Workbook.open(DESIGN_PATH))
    return _ok(out)


def _numeric_levels(values: list[str]) -> list[object]:
    """Levels as floats when every one parses as a number, else as given."""
    try:
        out = [float(v) for v in values]
    except ValueError:
        return list(values)
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"levels {', '.join(values)}: every level must be a finite number")
    return list(out)


def _int_option(spec: dict[str, Any], key: str, default: int) -> int:
    """A whole-number option, ``default`` only when the box is left empty.

    ``int(spec.get(key) or default)`` would quietly turn an explicit 0 into
    the default; this passes it on, to be refused with a message.
    """
    value = spec.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key}: expected a whole number, got {value!r}") from None


def _parse_subsets(text: object) -> list[int] | None:
    """``"0, 1"`` -> ``[0, 1]``; blank -> None (subset 0)."""
    parts = str(text or "").replace(",", " ").split()
    try:
        return [int(v) for v in parts] or None
    except ValueError:
        raise ValueError(
            f"subsets: expected subset numbers such as '0' or '0, 1', got {text!r}"
        ) from None


def _parse_noise(text: object) -> dict[str, list[object]] | None:
    """``"N: lo, hi; M: 1, 2"`` -> ``{"N": ["lo", "hi"], "M": [1.0, 2.0]}``.

    The Taguchi noise factors, in the CLI's ``--noise NAME:L1,L2`` form, one
    per ``;`` (or line).
    """
    out: dict[str, list[object]] = {}
    for part in str(text or "").replace("\n", ";").split(";"):
        if not part.strip():
            continue
        name, sep, rest = part.partition(":")
        name = name.strip()
        vals = [v.strip() for v in rest.split(",") if v.strip()]
        if not sep or not name or len(vals) < 2:
            raise ValueError(
                f"noise factor {part.strip()!r}: write NAME: L1, L2, ... with at least two "
                "levels, and separate factors with ';'"
            )
        if name in out:
            raise ValueError(f"noise factor {name!r} is listed twice")
        out[name] = _numeric_levels(vals)
    return out or None


@_guard
def check_model(spec_json: str) -> str:
    """Validate a model expression and report its symbolic derivatives.

    Drives the live feedback under the editor: a typo becomes a message while
    you are still typing, rather than an error when you press Generate. Also
    returns ∂y/∂θ so you can see what the design is actually being built from.
    """
    from discopt.doe.symbolic import SymbolicModel

    spec = json.loads(spec_json)
    names = [str(p.get("name") or "").strip() for p in (spec.get("parameters") or [])]
    names = [n for n in names if n]
    inputs = [str(f.get("name") or "").strip() for f in (spec.get("factors") or [])]
    inputs = [n for n in inputs if n]

    if not names:
        return _err("declare at least one parameter")
    if not inputs:
        return _err("declare at least one factor")

    model = SymbolicModel(
        source=str(spec.get("expression") or ""),
        parameter_names=tuple(names),
        input_names=tuple(inputs),
        response_name=spec.get("response") or "y",
        measurement_error=float(spec.get("error") or 1.0),
    )
    return _ok(
        {
            "expression": str(model.expression),
            "parameters": list(model.parameter_names),
            "inputs": list(model.input_names),
            "derivatives": [
                {"parameter": n, "expression": str(d)}
                for n, d in zip(model.parameter_names, model.jacobian_expressions)
            ],
        }
    )


@_guard
def inspect_workbook(path: str = str(UPLOAD_PATH)) -> str:
    """Return the campaign's status plus its runs, for the results table."""
    from discopt.doe.cli import do_status
    from discopt.doe.workbook import Workbook

    from discopt.doe.templates import COMBINATORIAL_TEMPLATES

    status = do_status({"workbook": path})
    wb = Workbook.open(Path(path))
    runs = wb.all_runs()
    response = wb.response_name()
    columns = ["run_id", *[s.name for s in wb.input_specs()], response]
    if any(r.get("replicate") is not None for r in runs):
        columns.insert(-1, "replicate")
    return _ok(
        {
            "status": status,
            "columns": columns,
            "rows": [{c: r.get(c) for c in columns} for r in runs],
            "response": response,
            # Which analysis actually means something for this design. The
            # factor-level ANOVA compares level means, so it needs factors with
            # levels; run it on a continuous design and every distinct value
            # becomes its own "level", which decomposes nothing. Those designs
            # are fitted instead, and the coefficient t-tests are their
            # significance test.
            "combinatorial": (status.get("template") or "") in COMBINATORIAL_TEMPLATES,
            # A supersaturated design has more factors than runs: neither the fit
            # nor the ANOVA can run, and run_screen is its analysis.
            "screen": status.get("template") == "supersaturated",
        }
    )


@_guard
def design_spec_from_workbook(path: str = str(UPLOAD_PATH)) -> str:
    """Describe an uploaded campaign in the shape step 1's form takes.

    A workbook carries the whole design: template, factors, and the options it
    was built with. Reading it back means uploading a campaign shows you what
    produced it — and leaves the form ready to build the next one like it,
    rather than reset to the page defaults.

    Factors come back in whichever style the template's editor uses: bounds for
    a continuous box, a low/high pair for a 2-level factorial, a level list for
    the Latin-square family. ``supported`` is false, with a reason, for a
    campaign this page cannot rebuild — a `--module` experiment, or a template
    only the CLI offers.
    """
    from discopt.doe.linear_design import ALL_CRITERIA as CRITERIA
    from discopt.doe.workbook import Workbook

    wb = Workbook.open(Path(path))
    template = wb.template_name()
    if not template:
        return _ok(
            {
                "supported": False,
                "reason": (
                    "this campaign was built from a Python module rather than a template, "
                    "so there is no form to fill in"
                ),
            }
        )
    ui = TEMPLATE_UI.get(template)
    if ui is None:
        return _ok(
            {
                "supported": False,
                "reason": f"'{template}' is a command-line template this page does not offer",
            }
        )

    args = wb.template_args()
    specs = wb.input_specs()
    levels: dict[str, list[Any]] = args.get("levels") or {}
    style = ui.get("factors", "bounds")

    if style == "levels":
        # The level lists, not the input specs: a Taguchi campaign's specs
        # also hold its noise factors, which the form keeps in an option.
        # Taken in the specs' order, which is the order they were declared in.
        names = [s.name for s in specs if s.name in levels] or [s.name for s in specs]
        factors = [
            {"name": n, "levels": ", ".join(_level_text(v) for v in levels.get(n, []))}
            for n in names
        ]
    elif style == "levels2":
        # Stored as a two-entry level list per factor; the editor wants the
        # pair split across a low and a high column.
        factors = []
        for s in specs:
            pair = list(levels.get(s.name) or ["", ""])
            pair += [""] * (2 - len(pair))
            factors.append(
                {"name": s.name, "low": _level_text(pair[0]), "high": _level_text(pair[1])}
            )
    else:
        factors = [{"name": s.name, "low": s.lb, "high": s.ub} for s in specs]

    options: dict[str, Any] = {"response": wb.response_name(), "seed": wb.seed()}
    for key in ui.get("options", []):
        if key == "n":
            # Run count rather than a stored option: the optimal-design
            # templates take it as "how many runs do you want".
            options["n"] = len(wb.all_runs())
        elif key == "criterion":
            # Classical and combinatorial campaigns store a family label here
            # ("classical", "anova") rather than one of the search criteria.
            criterion = wb.criterion()
            if criterion in CRITERIA:
                options["criterion"] = criterion
        elif key == "constraints":
            from discopt.doe.constraints import constraints_from_spec

            options["constraints"] = "; ".join(
                str(c) for c in constraints_from_spec(wb.constraints_spec())
            )
        elif key == "outside_bounds":
            options["outside_bounds"] = not args.get("within_bounds", True)
        elif key == "subsets":
            options["subsets"] = ", ".join(str(v) for v in args.get("subsets") or [0])
        elif key == "noise":
            noise = args.get("noise_levels") or {}
            options["noise"] = "; ".join(
                f"{s.name}: {', '.join(_level_text(v) for v in noise[s.name])}"
                for s in specs
                if s.name in noise
            )
        elif key == "array" and template == "taguchi":
            options["array"] = args.get("inner_array") or ""
        elif key == "outer_array":
            options["outer_array"] = args.get("outer_array") or ""
        elif key in args and args[key] is not None:
            options[key] = args[key]

    out: dict[str, Any] = {
        "supported": True,
        "template": template,
        "factors": factors,
        "options": options,
    }
    if template == "symbolic":
        guess = wb.param_initial_guess()
        out["expression"] = args.get("expression") or ""
        # `parameters` fixes the FIM layout, so keep that order rather than
        # whatever order the guess mapping happens to iterate in.
        out["parameters"] = [
            {"name": name, "value": guess.get(name, 0.0)} for name in args.get("parameters") or []
        ]
    return _ok(out)


def _level_text(v: object) -> str:
    """A level as the form shows it: ``2.0`` -> ``"2"``, so it reads as typed."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _model_summary(wb: Any, estimates: dict[str, float] | None = None) -> dict[str, Any] | None:
    """Describe the campaign's model so the page can write the equation out.

    Two shapes, because there are two kinds of model. A template linear in its
    parameters becomes one monomial per coefficient — the same terms
    ``design_row`` evaluates, so the equation shown is the model actually
    fitted. A ``symbolic`` campaign already has an expression; with
    ``estimates`` in hand the fitted values are substituted into it by sympy,
    rather than by pasting numbers into a string. Returns ``None`` for the
    combinatorial designs, which have no model — ANOVA is their analysis.
    """
    from discopt.doe.linear_design import LINEAR_TEMPLATES, basis_terms

    template = wb.template_name()
    if not template:
        return None
    response = wb.response_name()

    if template == "symbolic":
        model = wb.symbolic_model()
        out: dict[str, Any] = {
            "response": response,
            "expression": str(model.expression),
            "terms": None,
        }
        if estimates:
            import sympy

            # `real=True` matters: SymbolicModel builds its symbols that way,
            # and a plain Symbol(name) is a *different* object that substitutes
            # into nothing.
            fitted = model.expression.subs(
                {sympy.Symbol(name, real=True): value for name, value in estimates.items()}
            )
            out["fitted_expression"] = str(sympy.N(fitted, 4))
        return out

    if template not in LINEAR_TEMPLATES:
        return None

    names = wb.parameter_names()
    terms = basis_terms(template, wb.template_args(), names, [s.name for s in wb.input_specs()])
    return {
        "response": response,
        "expression": None,
        "terms": [{"parameter": n, "powers": t} for n, t in zip(names, terms)],
    }


def _cell_state(raw: Any, cached: Any) -> tuple[str, str]:
    """Classify one cell as (state, what the user sees in Excel).

    ``raw`` is what openpyxl reads with formulas preserved, ``cached`` what it
    reads with ``data_only=True`` — the result Excel stored the last time it
    saved the file. The distinction is the whole point: a formula whose result
    was never cached is indistinguishable from an empty cell in the ordinary
    read, even though the sheet plainly shows a number.
    """
    formula = isinstance(raw, str) and raw.startswith("=")
    value = cached if formula else raw
    shown = str(raw) if formula else ("" if value is None else str(value))
    if value is None or (isinstance(value, str) and not value.strip()):
        return ("formula" if formula else "empty"), shown
    try:
        float(value)
    except (TypeError, ValueError):
        return "text", str(value)
    return "ok", shown


@_guard
def diagnose_workbook(path: str = str(UPLOAD_PATH)) -> str:
    """Report why each run is or is not usable, cell by cell.

    Deliberately does not go through :meth:`Workbook.all_runs`, which raises on
    the first unresolvable formula: this has to survive whatever is in the file
    in order to describe it. Run states are ``ok`` (a number the fit can use),
    ``empty`` (nothing typed yet), ``formula`` (a formula whose computed value
    is not stored in the file, so the number on screen exists only in Excel),
    and ``text`` (something that is not a number — a stray unit, a comma
    decimal separator, "n/a").
    """
    from openpyxl import load_workbook

    from discopt.doe.workbook import SHEET_RUNS

    live = load_workbook(path)[SHEET_RUNS]
    cached = load_workbook(path, data_only=True)[SHEET_RUNS]
    headers = [c.value for c in live[1]]
    if not headers:
        return _err("the 'runs' sheet has no header row")

    # The response and factor names come from the metadata when the workbook
    # opens; a file too damaged for that still gets its response column
    # diagnosed, on the convention that it is the last one.
    response: Any = headers[-1]
    input_names: list[str] = []
    try:
        from discopt.doe.workbook import Workbook

        wb = Workbook.open(Path(path))
        response = wb.response_name()
        input_names = [s.name for s in wb.input_specs()]
    except Exception:  # noqa: BLE001 - diagnosing is the fallback, not the failure
        pass

    resp_i = headers.index(response) if response in headers else len(headers) - 1
    input_cols = [(i, h) for i, h in enumerate(headers) if h in input_names]

    runs: list[dict[str, Any]] = []
    cached_rows = list(cached.iter_rows(min_row=2, values_only=True))
    for r_i, row in enumerate(live.iter_rows(min_row=2, values_only=True)):
        if not row or row[0] is None:
            continue
        # Short rows are common (trailing blanks are simply absent); pad both
        # views to the header width so every column can be indexed directly.
        row = list(row) + [None] * (len(headers) - len(row))
        cache_row = list(cached_rows[r_i]) if r_i < len(cached_rows) else []
        cache_row += [None] * (len(headers) - len(cache_row))

        state, shown = _cell_state(row[resp_i], cache_row[resp_i])
        # Only missing factor values are reported: a *text* factor value is
        # normal for the combinatorial designs ("lo"/"hi", "t1"), so "not a
        # number" says nothing about whether the cell is right.
        bad_inputs = []
        for i, header in input_cols:
            in_state, in_shown = _cell_state(row[i], cache_row[i])
            if in_state in {"empty", "formula"}:
                bad_inputs.append({"column": header, "state": in_state, "shown": in_shown})
        runs.append({"run_id": row[0], "state": state, "shown": shown, "bad_inputs": bad_inputs})

    return _ok({"response": response, "runs": runs})


@_guard
def run_fit(path: str = str(UPLOAD_PATH)) -> str:
    """Fit the campaign's model to the completed runs (OLS over the basis)."""
    from discopt.doe.cli import do_fit
    from discopt.doe.workbook import Workbook

    from discopt.doe.cli import do_status

    fit = do_fit({"workbook": path})
    estimates = {p["name"]: p["estimate"] for p in fit["parameters"]}
    # The campaign's design target, judged on the fit just written.
    status = do_status({"workbook": path})
    # Re-open after the fit so the model is described from the saved workbook.
    return _ok(
        {
            "fit": fit,
            "model": _model_summary(Workbook.open(Path(path)), estimates),
            "target": status.get("target"),
            "target_precision": status.get("target_precision"),
        }
    )


@_guard
def run_anova(path: str = str(UPLOAD_PATH), interactions_json: str = "[]") -> str:
    """Run ANOVA over the completed runs."""
    from discopt.doe.cli import do_anova

    pairs = [tuple(p) for p in json.loads(interactions_json or "[]")]
    return _ok(
        {"anova": do_anova({"workbook": path, "interactions": pairs, "include_replicate": False})}
    )


def _level_text(v: Any) -> str:
    """A level as the factorial editor shows it: 60, not 60.0."""
    return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)


# The confirmation design run_screen proposes: a replicated two-level factorial
# on the selected factors, as long as the page's factorial editor takes them.
# Follow-up designs `screen` may propose that step 1 can set up.
CONFIRM_TEMPLATES = ("factorial-2level", "fractional-factorial")


@_guard
def run_screen(path: str = str(UPLOAD_PATH), options_json: str = "{}") -> str:
    """Select the active factors with the Lasso (see ``discopt doe screen``).

    Besides the CLI's result, returns ``confirm``: a spec in the shape
    :func:`design_spec_from_workbook` gives, so the page can set step 1 up for
    the replicated confirmation experiment on the selected factors: the design ``screen`` proposes (a two-level
    factorial for 2-4 factors, a 16-run fractional factorial for 5-8).
    ``None`` when there is no such design (one factor, or more than 8).
    """
    from discopt.doe.cli import do_screen
    from discopt.doe.workbook import Workbook

    opts = json.loads(options_json or "{}")
    out = do_screen(
        {
            "workbook": path,
            "selection": opts.get("selection") or "aicc",
            "prune": float(opts["prune"]) if opts.get("prune") not in (None, "") else "auto",
            "no_prune": bool(opts.get("no_prune")),
            "max_active": int(opts["max_active"]) if opts.get("max_active") else None,
        }
    )
    wb = Workbook.open(Path(path))
    levels = wb.template_args().get("levels") or {}
    template = out.get("follow_up_template")
    confirm = None
    if template in CONFIRM_TEMPLATES:
        options: dict[str, Any] = {
            "replicates": 2,
            "response": wb.response_name(),
            "seed": wb.seed(),
        }
        if out.get("follow_up_generators"):
            options["generators"] = ", ".join(out["follow_up_generators"])
        confirm = {
            "supported": True,
            "template": template,
            "factors": [
                {"name": f, "low": _level_text(levels[f][0]), "high": _level_text(levels[f][1])}
                for f in out["active"]
            ],
            "options": options,
        }
    out.pop("summary", None)
    # The workbook lives at a Pyodide path the user never sees; name the
    # output file plainly instead.
    for key in ("follow_up_command", "next_command"):
        if out.get(key):
            out[key] = re.sub(r"(-o )\S+$", r"\1confirm.xlsx", out[key])
    return _ok({"screen": out, "confirm": confirm})


@_guard
def doehlert_next(path: str = str(UPLOAD_PATH), spec_json: str = "{}") -> str:
    """Move a Doehlert campaign or add a factor to it, as a new workbook.

    ``spec`` is ``{"operation": "shift", "to_best": "max"|"min"}`` or
    ``{"operation": "add-factor", "factor": {"name", "low", "high"}}``, with
    optional ``center_points``, ``response`` and ``source_name`` (the dropped
    file's name). Writes :data:`NEXT_PATH`.
    """
    import re
    import shutil

    from discopt.doe.cli import (
        DoehlertAddFactorParams,
        DoehlertShiftParams,
        do_add_factor,
        do_shift,
    )

    spec = json.loads(spec_json or "{}")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(spec.get("source_name") or "campaign.xlsx"))
    if not name.lower().endswith(".xlsx"):
        name += ".xlsx"
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    source = SOURCE_DIR / name
    shutil.copyfile(path, source)

    cp = spec.get("center_points")
    center_points = int(cp) if cp not in (None, "") else None
    operation = spec.get("operation")
    if operation == "shift":
        out = do_shift(
            DoehlertShiftParams(
                workbook=source,
                output=NEXT_PATH,
                to_best=str(spec.get("to_best") or "max"),
                response=spec.get("response") or None,
                center_points=center_points,
                force=True,
            )
        )
        suffix = "shifted"
    elif operation == "add-factor":
        factor = spec.get("factor") or {}
        fname = str(factor.get("name") or "").strip()
        if not fname:
            raise ValueError("name the new factor")
        low, high = float(factor.get("low")), float(factor.get("high"))
        if not high > low:
            raise ValueError(f"factor {fname!r}: high must exceed low")
        out = do_add_factor(
            DoehlertAddFactorParams(
                workbook=source,
                output=NEXT_PATH,
                factor=(fname, low, high),
                center_points=center_points,
                force=True,
            )
        )
        suffix = f"plus-{re.sub(r'[^A-Za-z0-9_-]+', '_', fname)}"
    else:
        raise ValueError(f"operation must be 'shift' or 'add-factor', got {operation!r}")

    out["file_path"] = str(NEXT_PATH)
    out["download_name"] = f"{Path(name).stem}-{suffix}.xlsx"
    return _ok(out)


@_guard
def environment() -> str:
    """Report the runtime, for the footer and for bug reports."""
    import sys

    import numpy
    import scipy

    from discopt.doe.workbook import Workbook  # noqa: F401 - import must succeed

    version = "unknown"
    try:
        from importlib.metadata import version as _dist_version

        version = _dist_version("discopt-doe")
    except Exception:  # noqa: BLE001 - a missing dist is not fatal here
        pass

    return _ok(
        {
            "discopt_doe": version,
            "python": sys.version.split()[0],
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
        }
    )
