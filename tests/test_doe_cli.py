"""Smoke tests for the ``discopt doe`` CLI surface.

Drives every verb through its pure ``do_*`` function (not via the
argparse layer) so the contract a future GUI binds to is what's
under test. Argparse parsing is exercised separately in one focused
test.
"""

from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.smoke


openpyxl = pytest.importorskip("openpyxl")

from discopt.doe.cli import (  # noqa: E402
    do_screen,
    DoEError,
    ExtendParams,
    NewParams,
    OptimizeParams,
    do_anova,
    do_extend,
    do_fit,
    do_new,
    do_optimize,
    do_status,
    do_templates,
)
from discopt.doe.workbook import InputSpec, Workbook  # noqa: E402

# ──────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────


def _fill_response(path: Path, response: str, predictor) -> None:
    """Fill in the response column on every pending row using `predictor`."""
    wb = openpyxl.load_workbook(path)
    runs = wb["runs"]
    headers = [c.value for c in runs[1]]
    resp_idx = headers.index(response) + 1
    for row in runs.iter_rows(min_row=2):
        if row[0].value is None:
            continue
        row_dict = dict(zip(headers, [c.value for c in row]))
        row[resp_idx - 1].value = float(predictor(row_dict))
    wb.save(path)


# ──────────────────────────────────────────────────────────────────
# do_templates
# ──────────────────────────────────────────────────────────────────


def test_templates_lists_all():
    out = do_templates()
    names = [t["name"] for t in out["templates"]]
    assert names == [
        "linear",
        "polynomial-1d",
        "response-surface-2d",
        "response-surface-3d",
        "scheffe-linear",
        "scheffe-quadratic",
        "scheffe-special-cubic",
        "latin-square",
        "graeco-latin",
        "hyper-graeco-latin",
        "generalized-subset",
        "orthogonal-array",
        "taguchi",
        "factorial-2level",
        "fractional-factorial",
        "plackett-burman",
        "supersaturated",
        "definitive-screening",
        "latin-hypercube",
        "maxpro",
        "uniform",
        "central-composite",
        "box-behnken",
        "doehlert",
        "symbolic",
        "optimize",
    ]


# ──────────────────────────────────────────────────────────────────
# do_new — one test per template
# ──────────────────────────────────────────────────────────────────


def _new_params(tmpdir, *, template, inputs, n, degree=None, response="y", error=1.0, n_starts=1):
    return NewParams(
        output=Path(tmpdir) / f"{template}.xlsx",
        n=n,
        inputs=inputs,
        response_name=response,
        measurement_error=error,
        criterion="determinant",
        seed=0,
        n_starts=n_starts,
        template=template,
        degree=degree,
    )


def test_new_linear(tmp_path):
    out = do_new(_new_params(tmp_path, template="linear", inputs=[("x", 0.0, 10.0)], n=3))
    assert out["template"] == "linear"
    assert out["parameter_names"] == ["b0", "b1"]
    assert len(out["designs"]) == 3
    assert all(0 <= d["x"] <= 10 for d in out["designs"])
    assert out["next_command"].startswith("discopt doe status")


def test_new_polynomial_1d(tmp_path):
    out = do_new(
        _new_params(tmp_path, template="polynomial-1d", inputs=[("x", 0.0, 10.0)], n=4, degree=3)
    )
    assert out["parameter_names"] == ["b0", "b1", "b2", "b3"]
    assert len(out["designs"]) == 4


def test_new_response_surface_2d(tmp_path):
    out = do_new(
        _new_params(
            tmp_path,
            template="response-surface-2d",
            inputs=[("x1", 0.0, 10.0), ("x2", -5.0, 5.0)],
            n=6,
        )
    )
    assert out["parameter_names"] == ["b0", "b1", "b2", "b11", "b22", "b12"]
    assert len(out["designs"]) == 6


@pytest.mark.slow
def test_new_response_surface_3d(tmp_path):
    # Marked slow: a 10-parameter D-optimal search drives ~700 inner QP solves
    # and runs ~40s locally, blowing past the 120s CI fast-job timeout under
    # parallel load. n_starts=1 keeps the full-suite run as short as possible.
    # The response-surface model-based path is already covered by the 2D test.
    out = do_new(
        _new_params(
            tmp_path,
            template="response-surface-3d",
            inputs=[("x1", 0.0, 10.0), ("x2", -5.0, 5.0), ("x3", 0.0, 1.0)],
            n=10,
            n_starts=1,
        )
    )
    assert len(out["parameter_names"]) == 10
    assert len(out["designs"]) == 10


# ──────────────────────────────────────────────────────────────────
# Synthetic-truth round trip: new → fill → fit → recover
# ──────────────────────────────────────────────────────────────────


def test_fit_recovers_known_truth_response_surface(tmp_path):
    """do_fit recovers known quadratic-truth parameters from a filled workbook.

    The workbook is built directly with a fixed 3x3-grid-plus-center design
    rather than via do_new. This test validates *fit recovery*, not design
    optimality (the model-based design path is covered by
    test_new_response_surface_2d). do_new's inner D-optimal search costs ~20s
    even at n_starts=1 — that fixed cost is what previously pushed this test
    past the 120s CI timeout. Bypassing it keeps the run under a second.
    """
    inputs = [("x1", 0.0, 10.0), ("x2", -5.0, 5.0)]
    truth = {
        "b0": 1.0,
        "b1": 0.5,
        "b2": -0.3,
        "b11": -0.02,
        "b22": 0.1,
        "b12": 0.05,
    }

    def predict(row):
        x1, x2 = row["x1"], row["x2"]
        return (
            truth["b0"]
            + truth["b1"] * x1
            + truth["b2"] * x2
            + truth["b11"] * x1 * x1
            + truth["b22"] * x2 * x2
            + truth["b12"] * x1 * x2
        )

    # Fixed 3x3 grid (corners, edge midpoints, center) plus one extra center
    # run = 10 points: well-conditioned for the 6-term quadratic surface.
    design = [{"x1": x1, "x2": x2} for x1 in (0.0, 5.0, 10.0) for x2 in (-5.0, 0.0, 5.0)]
    design.append({"x1": 5.0, "x2": 0.0})

    wb_path = tmp_path / "response-surface-2d.xlsx"
    wb = Workbook.create(
        wb_path,
        template="response-surface-2d",
        template_args={},
        input_specs=[InputSpec(name, lb, ub) for name, lb, ub in inputs],
        criterion="determinant",
        measurement_error=0.01,
        seed=0,
        response_name="y",
    )
    wb.append_runs(1, design)
    wb.save()
    _fill_response(wb_path, "y", predict)

    fit = do_fit({"workbook": str(wb_path)})
    estimates = {p["name"]: p["estimate"] for p in fit["parameters"]}
    for name, expected in truth.items():
        assert estimates[name] == pytest.approx(expected, abs=1e-3)
    assert fit["n_observations"] == 10
    assert fit["log_det_fim"] > 0


def test_extend_appends_new_batch(tmp_path):
    inputs = [("x", 0.0, 10.0)]

    def predict(row):
        return 2.0 + 3.0 * row["x"]

    out = do_new(_new_params(tmp_path, template="linear", inputs=inputs, n=4, error=0.05))
    wb_path = Path(out["workbook_path"])
    _fill_response(wb_path, "y", predict)
    do_fit({"workbook": str(wb_path)})

    before_status = do_status({"workbook": str(wb_path)})
    assert before_status["n_pending"] == 0

    ext = do_extend(ExtendParams(workbook=wb_path, n=3, n_starts=1))
    assert ext["batch"] == 2
    assert len(ext["new_run_ids"]) == 3
    assert sorted(ext["new_run_ids"]) == ext["new_run_ids"]  # contiguous & sorted

    after_status = do_status({"workbook": str(wb_path)})
    assert after_status["n_completed"] == 4
    assert after_status["n_pending"] == 3
    assert after_status["n_total"] == 7


# ──────────────────────────────────────────────────────────────────
# Module escape hatch
# ──────────────────────────────────────────────────────────────────


_MODULE_EXPERIMENT_SOURCE = """
import discopt.modeling as dm
from discopt.estimate import Experiment, ExperimentModel


class CliTestKExp(Experiment):
    \"\"\"y = k * x for the --module escape-hatch test.\"\"\"

    def create_model(self, **kwargs):
        m = dm.Model("k_exp")
        k = m.continuous("k", lb=0.01, ub=20.0)
        x = m.continuous("x", lb=0.1, ub=10.0)
        return ExperimentModel(
            model=m,
            unknown_parameters={"k": k},
            design_inputs={"x": x},
            responses={"y": k * x},
            measurement_error={"y": 0.1},
        )
"""


@pytest.fixture
def module_experiment(tmp_path, monkeypatch):
    """Write a tiny Experiment module to a tmp dir and put it on sys.path."""
    import sys

    pkg_dir = tmp_path / "mod_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "kexp.py").write_text(_MODULE_EXPERIMENT_SOURCE)
    monkeypatch.syspath_prepend(str(pkg_dir))
    sys.modules.pop("kexp", None)
    yield "kexp:CliTestKExp"
    sys.modules.pop("kexp", None)


def test_module_callable_escape_hatch(tmp_path, module_experiment):
    out_path = tmp_path / "mod.xlsx"
    out = do_new(
        NewParams(
            output=out_path,
            n=2,
            inputs=[("x", 0.1, 10.0)],
            response_name="y",
            measurement_error=0.1,
            criterion="determinant",
            seed=0,
            n_starts=3,
            module_callable=module_experiment,
            param_initial_guess={"k": 1.5},
        )
    )
    assert out["module_callable"] == module_experiment
    assert out["template"] is None
    assert out["parameter_names"] == ["k"]
    assert out["designs"][0]["x"] == pytest.approx(10.0, abs=1e-3)


def test_module_fit(tmp_path, module_experiment):
    out_path = tmp_path / "mod.xlsx"
    do_new(
        NewParams(
            output=out_path,
            n=2,
            inputs=[("x", 0.1, 10.0)],
            response_name="y",
            measurement_error=0.1,
            criterion="determinant",
            seed=0,
            n_starts=3,
            module_callable=module_experiment,
            param_initial_guess={"k": 1.5},
        )
    )
    _fill_response(out_path, "y", lambda row: 2.5 * row["x"])
    out = do_fit({"workbook": str(out_path)})
    assert out["parameter_names"] == ["k"]
    assert out["parameters"][0]["estimate"] == pytest.approx(2.5, rel=1e-6)
    # The FIM written for `extend` is the fit's, at the estimate.
    fim, names = Workbook.open(out_path).read_fim()
    assert names == ["k"] and fim[0, 0] > 0


# ──────────────────────────────────────────────────────────────────
# Failure modes
# ──────────────────────────────────────────────────────────────────


def test_new_rejects_wrong_input_count(tmp_path):
    with pytest.raises((DoEError, ValueError), match="exactly two inputs"):
        do_new(
            _new_params(
                tmp_path,
                template="response-surface-2d",
                inputs=[("x", 0.0, 10.0)],
                n=4,
            )
        )


def test_new_rejects_both_template_and_module(tmp_path):
    with pytest.raises(DoEError, match="either --template or --module"):
        do_new(
            NewParams(
                output=tmp_path / "x.xlsx",
                n=1,
                inputs=[("x", 0, 1)],
                response_name="y",
                measurement_error=1.0,
                criterion="determinant",
                seed=0,
                n_starts=2,
                template="linear",
                module_callable="some.mod:thing",
            )
        )


def test_fit_no_completed_runs(tmp_path):
    out = do_new(_new_params(tmp_path, template="linear", inputs=[("x", 0, 1)], n=2))
    with pytest.raises(DoEError, match="no completed runs"):
        do_fit({"workbook": out["workbook_path"]})


def test_status_missing_workbook(tmp_path):
    with pytest.raises(FileNotFoundError):
        do_status({"workbook": str(tmp_path / "nope.xlsx")})


# ──────────────────────────────────────────────────────────────────
# Workbook persistence round-trip
# ──────────────────────────────────────────────────────────────────


def test_workbook_metadata_roundtrip(tmp_path):
    # Metadata is written at workbook *creation*; this test asserts only the
    # persistence round-trip, not anything about the generated design. Build
    # the workbook directly rather than paying do_new's ~15s D-optimal search
    # (the model-based design path is covered by test_new_response_surface_2d).
    inputs = [("x1", 0.0, 10.0), ("x2", -5.0, 5.0)]
    wb_path = tmp_path / "response-surface-2d.xlsx"
    wb = Workbook.create(
        wb_path,
        template="response-surface-2d",
        template_args={},
        input_specs=[InputSpec(name, lb, ub) for name, lb, ub in inputs],
        criterion="determinant",
        measurement_error=0.5,
        seed=0,
        response_name="y",
    )
    wb.save()

    wb = Workbook.open(wb_path)
    assert wb.template_name() == "response-surface-2d"
    assert wb.response_name() == "y"
    assert wb.measurement_error() == 0.5
    specs = wb.input_specs()
    assert [(s.name, s.lb, s.ub) for s in specs] == [
        ("x1", 0.0, 10.0),
        ("x2", -5.0, 5.0),
    ]
    _, names = wb.rebuild_experiment()
    assert names == ["b0", "b1", "b2", "b11", "b22", "b12"]


def test_fim_persisted_and_used_by_extend(tmp_path):
    # Asserts the FIM is persisted by do_fit and positive-definite — not that
    # the design is D-optimal. Build a fixed, well-conditioned 3x3-grid design
    # directly (as in test_fit_recovers_known_truth_response_surface) to skip
    # do_new's ~18s D-optimal search, which this test does not exercise.
    inputs = [("x1", 0.0, 10.0), ("x2", -5.0, 5.0)]
    wb_path = tmp_path / "response-surface-2d.xlsx"
    wb = Workbook.create(
        wb_path,
        template="response-surface-2d",
        template_args={},
        input_specs=[InputSpec(name, lb, ub) for name, lb, ub in inputs],
        criterion="determinant",
        measurement_error=0.5,
        seed=0,
        response_name="y",
    )
    design = [{"x1": x1, "x2": x2} for x1 in (0.0, 5.0, 10.0) for x2 in (-5.0, 0.0, 5.0)]
    design.append({"x1": 5.0, "x2": 0.0})
    wb.append_runs(1, design)
    wb.save()

    def predict(row):
        return 1 + 0.5 * row["x1"] - 0.3 * row["x2"]

    _fill_response(wb_path, "y", predict)
    do_fit({"workbook": str(wb_path)})

    wb = Workbook.open(wb_path)
    fim_data = wb.read_fim()
    assert fim_data is not None
    fim, names = fim_data
    assert names == ["b0", "b1", "b2", "b11", "b22", "b12"]
    eigvals = np.linalg.eigvalsh(fim)
    assert (eigvals > 0).all()


# ──────────────────────────────────────────────────────────────────
# do_optimize — resolves settings from the workbook (issue #1)
# ──────────────────────────────────────────────────────────────────


def _new_optimize_workbook(tmp_path, *, direction):
    """Create an optimize-template workbook created with the given direction."""
    return do_new(
        NewParams(
            output=Path(tmp_path) / "opt.xlsx",
            n=3,
            inputs=[("x", -5.0, 5.0)],
            response_name="y",
            measurement_error=0.05,
            criterion="determinant",
            seed=0,
            n_starts=1,
            template="optimize",
            optimize_criterion=direction,
        )
    )


def test_do_optimize_uses_stored_direction(tmp_path):
    """A minimize workbook must be minimized when no --criterion is given.

    Regression for the P0 bug where do_optimize ignored the workbook's stored
    direction and always used the argparse default ('maximize').
    """
    pytest.importorskip("sklearn")
    wb_path = Path(tmp_path) / "opt.xlsx"
    _new_optimize_workbook(tmp_path, direction="minimize")
    _fill_response(wb_path, "y", lambda row: (row["x"] - 1.0) ** 2)

    out = do_optimize(OptimizeParams(workbook=wb_path))

    assert out["criterion"] == "minimize"
    assert out["warnings"] == []


def test_do_optimize_explicit_override_warns(tmp_path):
    """Passing --criterion that differs from the stored value warns but obeys."""
    pytest.importorskip("sklearn")
    wb_path = Path(tmp_path) / "opt.xlsx"
    _new_optimize_workbook(tmp_path, direction="minimize")
    _fill_response(wb_path, "y", lambda row: (row["x"] - 1.0) ** 2)

    out = do_optimize(OptimizeParams(workbook=wb_path, criterion="maximize"))

    assert out["criterion"] == "maximize"
    assert any("criterion overridden" in w for w in out["warnings"])


# ──────────────────────────────────────────────────────────────────
# Excel formula cells in the response column (issue #2)
# ──────────────────────────────────────────────────────────────────


def _formula_workbook(tmp_path):
    out = do_new(_new_params(tmp_path, template="linear", inputs=[("x", 0.0, 10.0)], n=3))
    return Path(out["workbook_path"])


def test_formula_response_without_cached_value_raises(tmp_path):
    """A response formula openpyxl can't resolve is a loud error, not a drop.

    Regression for the P0 bug where '=AVERAGE(...)' in a response cell was
    silently classified as a pending run and dropped from fit/anova/optimize.
    """
    wb_path = _formula_workbook(tmp_path)
    book = openpyxl.load_workbook(wb_path)
    runs = book["runs"]
    headers = [c.value for c in runs[1]]
    resp_col = headers.index("y") + 1
    for r in runs.iter_rows(min_row=2):
        if r[0].value is None:
            continue
        r[resp_col - 1].value = "=AVERAGE(1,2)"
        break
    book.save(wb_path)

    with pytest.raises(ValueError, match="formula"):
        Workbook.open(wb_path).completed_runs()


def test_formula_response_with_cached_value_is_read(tmp_path, monkeypatch):
    """A response formula with an Excel-cached value is read as that value."""
    wb_path = _formula_workbook(tmp_path)
    book = openpyxl.load_workbook(wb_path)
    runs = book["runs"]
    headers = [c.value for c in runs[1]]
    resp_col = headers.index("y") + 1
    data_rows = [r for r in runs.iter_rows(min_row=2) if r[0].value is not None]
    for r in data_rows[:-1]:
        r[resp_col - 1].value = 5.0
    data_rows[-1][resp_col - 1].value = "=1+2"  # Excel would cache 3.0
    book.save(wb_path)

    # Stub the data_only view as if Excel had computed the formula: read the
    # formula-preserving rows and substitute the cached result.
    def fake(self):
        sheet = self._wb["runs"]
        rows = [list(r) for r in sheet.iter_rows(min_row=2, values_only=True)]
        for row in rows:
            for j, v in enumerate(row):
                if isinstance(v, str) and v.startswith("="):
                    row[j] = 3.0
        return rows

    monkeypatch.setattr(Workbook, "_cached_runs_rows", fake)

    completed = Workbook.open(wb_path).completed_runs()
    assert sorted(float(r["y"]) for r in completed) == [3.0, 5.0, 5.0]


# ──────────────────────────────────────────────────────────────────
# In-place save safety: backup + chart/image warning (issue #10)
# ──────────────────────────────────────────────────────────────────


def test_save_writes_one_time_backup(tmp_path):
    out = do_new(_new_params(tmp_path, template="linear", inputs=[("x", 0.0, 10.0)], n=3))
    wb_path = Path(out["workbook_path"])
    original = wb_path.read_bytes()

    wb = Workbook.open(wb_path)
    wb.append_runs(2, [{"x": 5.0}])
    wb.save()

    bak = wb_path.with_name(wb_path.name + ".bak")
    assert bak.exists()
    assert bak.read_bytes() == original


def test_new_workbook_writes_no_backup(tmp_path):
    """The .bak protects a user's file; a freshly created one has nothing to protect."""
    out = do_new(_new_params(tmp_path, template="linear", inputs=[("x", 0.0, 10.0)], n=3))
    wb_path = Path(out["workbook_path"])
    assert not wb_path.with_name(wb_path.name + ".bak").exists()


def test_open_warns_on_embedded_chart(tmp_path):
    from openpyxl.chart import BarChart, Reference

    out = do_new(_new_params(tmp_path, template="linear", inputs=[("x", 0.0, 10.0)], n=3))
    wb_path = Path(out["workbook_path"])
    book = openpyxl.load_workbook(wb_path)
    chart = BarChart()
    chart.add_data(Reference(book["runs"], min_col=1, min_row=1, max_row=2))
    book["runs"].add_chart(chart, "H2")
    book.save(wb_path)

    with pytest.warns(UserWarning, match="charts or images"):
        Workbook.open(wb_path)


# ──────────────────────────────────────────────────────────────────
# Falsy metadata round-trips; --error validation (issue #11)
# ──────────────────────────────────────────────────────────────────


def test_seed_zero_survives_round_trip(tmp_path):
    out = do_new(_new_params(tmp_path, template="linear", inputs=[("x", 0.0, 10.0)], n=3))
    wb_path = Path(out["workbook_path"])
    wb = Workbook.open(wb_path)
    # _new_params uses seed=0; it must not be silently replaced with 42.
    assert wb.seed() == 0


def test_measurement_error_half_survives(tmp_path):
    out = do_new(
        _new_params(tmp_path, template="linear", inputs=[("x", 0.0, 10.0)], n=3, error=0.5)
    )
    wb = Workbook.open(Path(out["workbook_path"]))
    assert wb.measurement_error() == 0.5


def test_cli_new_rejects_nonpositive_error(tmp_path, capsys):
    import argparse

    from discopt.doe.cli import add_subparser

    top = argparse.ArgumentParser()
    add_subparser(top.add_subparsers(dest="cmd"))
    args = top.parse_args(
        [
            "doe",
            "new",
            "linear",
            "-o",
            str(tmp_path / "z.xlsx"),
            "--input",
            "x:0:1",
            "--error",
            "0",
        ]
    )
    assert args.doe_func(args) == 1
    assert not (tmp_path / "z.xlsx").exists()


# ──────────────────────────────────────────────────────────────────
# --json output is always valid JSON (issue #36)
# ──────────────────────────────────────────────────────────────────


def test_json_new_factorial_is_valid_json(tmp_path, capsys):
    """`new factorial-2level --json` embeds a NaN criterion_value; the emitted
    JSON must still parse strictly (no bare NaN)."""
    import argparse
    import json

    from discopt.doe.cli import add_subparser

    top = argparse.ArgumentParser()
    add_subparser(top.add_subparsers(dest="cmd"))
    args = top.parse_args(
        [
            "doe",
            "new",
            "factorial-2level",
            "-o",
            str(tmp_path / "f.xlsx"),
            "--factor",
            "A:-1:1",
            "--factor",
            "B:-1:1",
            "--json",
        ]
    )
    assert args.doe_func(args) == 0
    out = capsys.readouterr().out

    # Strict parse: parse_constant fires on NaN/Infinity, so raise if present.
    def _boom(x):
        raise ValueError(f"non-finite literal {x!r} in JSON")

    parsed = json.loads(out, parse_constant=_boom)
    assert parsed["template"] == "factorial-2level"


# ──────────────────────────────────────────────────────────────────
# Column-name collision validation (issue #40)
# ──────────────────────────────────────────────────────────────────


def test_input_named_like_response_rejected(tmp_path):
    """An input named 'y' would collide with the default response column."""
    with pytest.raises(DoEError, match="reserved"):
        do_new(_new_params(tmp_path, template="linear", inputs=[("y", 0.0, 1.0)], n=2))


def test_duplicate_input_names_rejected(tmp_path):
    with pytest.raises(DoEError, match="duplicate"):
        do_new(
            _new_params(
                tmp_path,
                template="linear",
                inputs=[("x", 0.0, 1.0), ("x", 2.0, 3.0)],
                n=2,
            )
        )


def test_fit_blank_input_gives_actionable_error(tmp_path):
    """A completed row with a blanked input errors clearly, not a raw traceback.

    Regression for issue #41 (float(None) TypeError surfaced as a stack trace).
    """
    out = do_new(_new_params(tmp_path, template="linear", inputs=[("x", 0.0, 10.0)], n=3))
    wb_path = Path(out["workbook_path"])
    book = openpyxl.load_workbook(wb_path)
    runs = book["runs"]
    headers = [c.value for c in runs[1]]
    x_idx = headers.index("x")
    y_idx = headers.index("y")
    for row in runs.iter_rows(min_row=2):
        if row[0].value is None:
            continue
        row[y_idx].value = 1.0  # mark completed
        row[x_idx].value = None  # but blank the input
    book.save(wb_path)

    with pytest.raises(DoEError, match="blank value for input"):
        do_fit({"workbook": str(wb_path)})


# ──────────────────────────────────────────────────────────────────
# status recommends the right verb per template (issue #37)
# ──────────────────────────────────────────────────────────────────


def test_status_recommends_anova_for_latin(tmp_path):
    do_new(
        NewParams(
            output=tmp_path / "l.xlsx",
            n=9,
            inputs=[],
            response_name="y",
            measurement_error=1.0,
            criterion="anova",
            seed=0,
            n_starts=1,
            template="latin-square",
            levels={"row": [1, 2, 3], "col": [1, 2, 3], "t": ["A", "B", "C"]},
            replicates=1,
        )
    )
    out = do_status({"workbook": str(tmp_path / "l.xlsx")})
    assert "anova" in out["next_command"]
    assert " fit " not in out["next_command"]


def test_fit_on_optimize_workbook_points_to_optimize(tmp_path):
    from discopt.doe.workbook import Workbook

    do_new(
        NewParams(
            output=tmp_path / "o.xlsx",
            n=3,
            inputs=[("x", 0.0, 1.0)],
            response_name="y",
            measurement_error=0.1,
            criterion="determinant",
            seed=0,
            n_starts=1,
            template="optimize",
        )
    )
    with pytest.raises(ValueError, match="discopt doe optimize"):
        Workbook.open(tmp_path / "o.xlsx").rebuild_experiment()


def test_do_status_exposes_seed(tmp_path):
    """do_status returns the campaign seed (GUI optimize default relies on it)."""
    out = do_new(
        NewParams(
            output=tmp_path / "s.xlsx",
            n=3,
            inputs=[("x", 0.0, 1.0)],
            response_name="y",
            measurement_error=0.1,
            criterion="determinant",
            seed=7,
            n_starts=1,
            template="linear",
        )
    )
    status = do_status({"workbook": out["workbook_path"]})
    assert status["seed"] == 7


def test_extend_warns_when_pending_runs_exist(tmp_path):
    """Extending while runs are still pending warns the user (issue #38).

    Pending runs contribute nothing to the prior FIM, so a second extend can
    re-recommend overlapping points; surface that instead of doing it silently.
    """

    def predict(row):
        return 2.0 + 3.0 * row["x"]

    out = do_new(
        _new_params(tmp_path, template="linear", inputs=[("x", 0.0, 10.0)], n=4, error=0.05)
    )
    wb_path = Path(out["workbook_path"])
    _fill_response(wb_path, "y", predict)
    do_fit({"workbook": str(wb_path)})

    e1 = do_extend(ExtendParams(workbook=wb_path, n=2, n_starts=3))
    assert e1["warnings"] == []  # nothing pending yet
    # batch 2 is now pending; a second extend must warn.
    e2 = do_extend(ExtendParams(workbook=wb_path, n=2, n_starts=3))
    assert any("pending" in w for w in e2["warnings"])


def test_do_new_refuses_to_overwrite(tmp_path):
    """do_new must not silently clobber an existing workbook (issue #69)."""
    p = _new_params(tmp_path, template="linear", inputs=[("x", 0.0, 1.0)], n=2)
    do_new(p)
    with pytest.raises(DoEError, match="already exists"):
        do_new(_new_params(tmp_path, template="linear", inputs=[("x", 0.0, 1.0)], n=2))


def test_new_optimize_default_n_succeeds(tmp_path):
    """`new optimize` with no --n must not fail (default is >= 2) (issue #70)."""
    import argparse

    from discopt.doe.cli import add_subparser

    top = argparse.ArgumentParser()
    add_subparser(top.add_subparsers(dest="cmd"))
    args = top.parse_args(
        ["doe", "new", "optimize", "-o", str(tmp_path / "o.xlsx"), "--input", "x:0:1"]
    )
    assert args.n >= 2
    assert args.doe_func(args) == 0


# ──────────────────────────────────────────────────────────────────
# Fuzz-found robustness fixes
# ──────────────────────────────────────────────────────────────────


def test_do_new_rejects_nonpositive_mixture_total(tmp_path):
    """mixture_total <= 0 is a clean error, not a downstream RuntimeError."""
    with pytest.raises(DoEError, match="mixture-total must be positive"):
        do_new(
            NewParams(
                output=tmp_path / "m.xlsx",
                n=6,
                inputs=[("A", 0.0, 1.0), ("B", 0.0, 1.0), ("C", 0.0, 1.0)],
                response_name="y",
                measurement_error=0.1,
                criterion="determinant",
                seed=0,
                n_starts=3,
                template="scheffe-quadratic",
                mixture_total=0.0,
            )
        )


def test_cmd_new_catches_runtime_error(tmp_path, monkeypatch):
    """A RuntimeError from the design search exits cleanly (exit 1), no traceback."""
    import argparse

    import discopt.doe.cli as cli

    def boom(_params):
        raise RuntimeError("No feasible design point found")

    monkeypatch.setattr(cli, "do_new", boom)
    top = argparse.ArgumentParser()
    cli.add_subparser(top.add_subparsers(dest="cmd"))
    args = top.parse_args(
        ["doe", "new", "linear", "-o", str(tmp_path / "z.xlsx"), "--input", "x:0:1"]
    )
    assert args.doe_func(args) == 1


def test_anova_on_factorial_workbook_with_center_points(tmp_path):
    """`discopt doe anova` on a factorial-2level workbook with centre points must
    report one df per factor plus a curvature term, not refuse the design."""
    do_new(
        NewParams(
            output=tmp_path / "f.xlsx",
            n=0,
            inputs=[],
            response_name="y",
            measurement_error=1.0,
            criterion="anova",
            seed=0,
            n_starts=1,
            template="factorial-2level",
            factor_pairs={"A": (-1.0, 1.0), "B": (10.0, 20.0)},
            center_points=3,
        )
    )
    rng = np.random.default_rng(3)
    _fill_response(
        tmp_path / "f.xlsx",
        "y",
        lambda r: 1.0 + 2.0 * r["A"] + 0.1 * r["B"] + rng.normal(0, 0.1),
    )
    out = do_anova({"workbook": str(tmp_path / "f.xlsx")})
    sources = {row["source"]: row for row in out["rows"]}
    assert sources["A"]["df"] == 1 and sources["B"]["df"] == 1
    assert sources["curvature"]["df"] == 1


# ──────────────────────────────────────────────────────────────────
# Screening templates: plackett-burman, fractional-factorial,
# definitive-screening; latin-hypercube --optimize
# ──────────────────────────────────────────────────────────────────


def _screen_params(tmp_path, template, **kw):
    base = dict(
        output=tmp_path / f"{template}.xlsx",
        n=0,
        inputs=[],
        response_name="y",
        measurement_error=1.0,
        criterion="anova",
        seed=0,
        n_starts=1,
        template=template,
    )
    base.update(kw)
    return NewParams(**base)


def test_plackett_burman_workbook_round_trip(tmp_path):
    pairs = {f"X{i}": (-1.0, 1.0) for i in range(1, 6)}  # 5 factors, 8 runs: 2 df left
    out = do_new(_screen_params(tmp_path, "plackett-burman", factor_pairs=pairs))
    assert len(out["new_run_ids"]) == 8
    rng = np.random.default_rng(1)
    _fill_response(
        tmp_path / "plackett-burman.xlsx",
        "y",
        lambda r: 3.0 * r["X1"] - 2.0 * r["X4"] + rng.normal(0, 0.01),
    )
    table = do_anova({"workbook": str(tmp_path / "plackett-burman.xlsx")})
    ss = {row["source"]: row["ss"] for row in table["rows"]}
    assert ss["X1"] == pytest.approx(8 * 9.0, rel=1e-3)
    fx = {e["factor"]: e["effect"] for e in table["effects"]}
    assert fx["X1"] == pytest.approx(6.0, abs=0.05) and fx["X4"] == pytest.approx(-4.0, abs=0.05)
    assert do_status({"workbook": str(tmp_path / "plackett-burman.xlsx")})[
        "next_command"
    ].startswith("discopt doe anova")


def test_saturated_plackett_burman_reports_lenth_effects(tmp_path):
    """7 factors in 8 runs leaves no residual df: no ANOVA F-test exists, so
    `anova` reports the effects against Lenth's pseudo standard error."""
    pairs = {f"X{i}": (-1.0, 1.0) for i in range(1, 8)}
    do_new(_screen_params(tmp_path, "plackett-burman", factor_pairs=pairs))
    rng = np.random.default_rng(2)
    _fill_response(
        tmp_path / "plackett-burman.xlsx",
        "y",
        lambda r: 5.0 * r["X1"] + rng.normal(0, 0.3),
    )
    out = do_anova({"workbook": str(tmp_path / "plackett-burman.xlsx")})
    assert out["rows"] == []
    assert all(e["method"] == "lenth" for e in out["effects"])
    assert "saturated" in out["summary"]


def _supersaturated_workbook(tmp_path, k=14, **kw):
    pairs = {f"X{i}": (0.0, 10.0) for i in range(1, k - 1)}
    pairs["solvent"] = ("tol uene", "dioxane")  # a space, to exercise quoting
    pairs["base"] = ("K2CO3", "Cs2CO3")
    out = do_new(_screen_params(tmp_path, "supersaturated", factor_pairs=pairs, **kw))
    return tmp_path / "supersaturated.xlsx", out


def test_supersaturated_workbook_round_trip(tmp_path):
    path, out = _supersaturated_workbook(tmp_path)
    assert len(out["new_run_ids"]) == 8  # default: smallest even N with 2N - 2 >= 14
    assert out["design_quality"]["efficiency"] == pytest.approx(1.0)
    assert out["next_command"] == f"discopt doe screen {path}"
    assert out["criterion"] == "screen"
    status = do_status({"workbook": str(path)})
    assert "discopt doe screen" in status["next_command"]

    rng = np.random.default_rng(0)
    _fill_response(
        path,
        "y",
        lambda r: (
            50
            + 4.0 * (1 if r["X3"] == 10 else -1)
            - 3.0 * (1 if r["base"] == "Cs2CO3" else -1)
            + rng.normal(0, 0.5)
        ),
    )
    res = do_screen({"workbook": str(path)})
    assert set(res["active"]) == {"X3", "base"}
    fx = {e["factor"]: e["effect"] for e in res["effects"]}
    assert fx["X3"] == pytest.approx(8.0, abs=1.0)
    assert fx["base"] == pytest.approx(-6.0, abs=1.0)
    assert res["follow_up_command"].startswith("discopt doe new factorial-2level ")
    assert "--factor X3:0:10" in res["follow_up_command"]
    assert "--factor base:K2CO3:Cs2CO3" in res["follow_up_command"]
    assert "--response" not in res["follow_up_command"]  # the default name, y
    assert do_status({"workbook": str(path)})["next_command"] == f"discopt doe screen {path}"

    with pytest.raises(DoEError, match="screen"):
        do_anova({"workbook": str(path)})


def test_supersaturated_options_and_errors(tmp_path):
    path, out = _supersaturated_workbook(tmp_path, runs=10, center_points=1, replicates=2)
    # the centre run is made at each of the 4 solvent x base combinations
    assert len(out["new_run_ids"]) == 2 * (10 + 4)
    wb = Workbook.open(path)
    assert wb.template_args()["runs"] == 10
    with pytest.raises(DoEError, match="plackett-burman"):
        _supersaturated_workbook(tmp_path, runs=16, force=True)
    with pytest.raises(DoEError, match="at least 6 factors"):
        do_new(
            _screen_params(
                tmp_path,
                "supersaturated",
                factor_pairs={f"X{i}": (0, 1) for i in range(5)},
                force=True,
            )
        )
    with pytest.raises(DoEError, match="up to 100"):
        do_new(
            _screen_params(
                tmp_path,
                "supersaturated",
                factor_pairs={f"X{i}": (0, 1) for i in range(101)},
                force=True,
            )
        )


def test_screen_quotes_levels_and_runs_on_other_two_level_designs(tmp_path):
    pairs = {f"X{i}": (-1.0, 1.0) for i in range(1, 8)}
    pairs["solvent"] = ("tol uene", "dioxane")
    do_new(
        _screen_params(
            tmp_path, "plackett-burman", factor_pairs=pairs, runs=12, response_name="purity"
        )
    )
    path = tmp_path / "plackett-burman.xlsx"
    rng = np.random.default_rng(3)
    _fill_response(
        path,
        "purity",
        lambda r: 4.0 * (1 if r["solvent"] == "dioxane" else -1) + rng.normal(0, 0.3),
    )
    res = do_screen({"workbook": str(path), "no_prune": True})
    assert "solvent" in res["active"] and res["prune"] is None
    assert "'solvent:tol uene:dioxane'" in res["follow_up_command"]
    assert "--response purity" in res["follow_up_command"]


def test_screen_notes_a_hidden_model_and_a_pruned_away_one(tmp_path):
    # Issue 89: an empty screen must say why, not just "no factor stands out".
    pairs = {f"X{i}": (-1.0, 1.0) for i in range(11)}
    do_new(_screen_params(tmp_path, "plackett-burman", factor_pairs=pairs, runs=12))
    path = tmp_path / "plackett-burman.xlsx"
    rng = np.random.default_rng(0)
    _fill_response(
        path,
        "y",
        lambda r: 3 * (r["X0"] + r["X1"] - r["X2"] + r["X3"] + r["X4"]) + rng.normal(0, 0.1),
    )
    res = do_screen({"workbook": str(path)})
    assert res["active"] == []
    assert any("max_active=5" in n for n in res["notes"])
    assert "note: " in res["summary"]

    res = do_screen({"workbook": str(path), "max_active": 5, "prune": 1e-30})
    assert res["active"] == [] and len(res["dropped"]) == 5
    assert any("--no-prune" in n for n in res["notes"])


def test_screen_rejects_non_two_level_workbooks(tmp_path):
    do_new(
        _screen_params(
            tmp_path,
            "latin-square",
            levels={"A": ["a1", "a2", "a3"], "B": [1, 2, 3], "C": ["x", "y", "z"]},
        )
    )
    with pytest.raises(DoEError, match="two-level"):
        do_screen({"workbook": str(tmp_path / "latin-square.xlsx")})


def test_supersaturated_cli_entry_points(tmp_path, capsys):
    import argparse

    from discopt.doe import cli

    parser = argparse.ArgumentParser()
    cli.add_subparser(parser.add_subparsers())
    out = tmp_path / "ss.xlsx"
    factors = [a for i in range(10) for a in ("--factor", f"F{i}:0:1")]
    args = parser.parse_args(["doe", "new", "supersaturated", *factors, "-o", str(out)])
    assert cli.run(args) == 0
    assert "efficiency" in capsys.readouterr().out
    _fill_response(out, "y", lambda r: 3 * r["F2"])
    args = parser.parse_args(["doe", "screen", str(out), "--selection", "ebic", "--json"])
    assert cli.run(args) == 0
    res = json.loads(capsys.readouterr().out)
    # A noiseless response: the exact one-factor model is found, and with one
    # factor there is no factorial to propose, only advice.
    assert res["active"] == ["F2"]
    assert res["follow_up_command"] is None
    assert "replicates at each of its two levels" in res["follow_up_note"]
    args = parser.parse_args(["doe", "screen", str(out)])
    assert cli.run(args) == 0
    text = capsys.readouterr().out
    assert "F2" in text and "two levels" in text and "discopt doe new" not in text


def test_new_rejects_repeated_factor_names(tmp_path, capsys):
    import argparse

    from discopt.doe import cli

    parser = argparse.ArgumentParser()
    cli.add_subparser(parser.add_subparsers())
    factors = [a for i in [0, 1, 2, 3, 4, 4, 5] for a in ("--factor", f"F{i}:0:1")]
    out = tmp_path / "dup.xlsx"
    args = parser.parse_args(["doe", "new", "supersaturated", *factors, "-o", str(out)])
    assert cli.run(args) != 0
    assert "factor 'F4' is given twice" in capsys.readouterr().err
    assert not out.exists()


def test_fractional_factorial_from_generators(tmp_path):
    pairs = {n: (-1.0, 1.0) for n in "ABCD"}
    out = do_new(
        _screen_params(
            tmp_path,
            "fractional-factorial",
            factor_pairs=pairs,
            generators=["D=ABC"],
            center_points=2,
        )
    )
    assert len(out["new_run_ids"]) == 10
    wb = Workbook.open(tmp_path / "fractional-factorial.xlsx")
    rows = wb.pending_runs()
    corners = [r for r in rows if r["A"] != 0.0]
    assert all(r["D"] == r["A"] * r["B"] * r["C"] for r in corners)
    assert wb.template_args()["generators"] == ["D=ABC"]


def test_fractional_factorial_needs_generators_or_runs(tmp_path):
    pairs = {n: (-1.0, 1.0) for n in "ABCD"}
    with pytest.raises(DoEError, match="--generator"):
        do_new(_screen_params(tmp_path, "fractional-factorial", factor_pairs=pairs))


def test_definitive_screening_workbook_fits_main_effects(tmp_path):
    inputs = [("T", 300.0, 400.0), ("P", 1.0, 5.0), ("F", 10.0, 20.0), ("X", 0.0, 1.0)]
    out = do_new(
        _screen_params(
            tmp_path, "definitive-screening", inputs=inputs, criterion="classical", basis="linear"
        )
    )
    assert len(out["new_run_ids"]) == 9  # 2m + 1 with m = 4
    _fill_response(
        tmp_path / "definitive-screening.xlsx", "y", lambda r: 1.0 + 0.02 * r["T"] - 0.5 * r["P"]
    )
    fit = do_fit({"workbook": str(tmp_path / "definitive-screening.xlsx")})
    est = {p["name"]: p["estimate"] for p in fit["parameters"]}
    assert est["b1"] == pytest.approx(0.02, abs=1e-8)
    assert est["b2"] == pytest.approx(-0.5, abs=1e-8)


def test_definitive_screening_rejects_unestimable_basis(tmp_path):
    inputs = [(n, 0.0, 1.0) for n in "ABCD"]
    with pytest.raises(DoEError, match="--basis linear"):
        do_new(
            _screen_params(
                tmp_path,
                "definitive-screening",
                inputs=inputs,
                criterion="classical",
                basis="quadratic",
            )
        )


def test_latin_hypercube_maximin_option(tmp_path):
    out = do_new(
        _screen_params(
            tmp_path,
            "latin-hypercube",
            n=12,
            inputs=[("a", 0.0, 1.0), ("b", 0.0, 1.0)],
            criterion="classical",
            basis="linear",
            lhs_optimize="maximin",
        )
    )
    assert len(out["new_run_ids"]) == 12
    assert Workbook.open(tmp_path / "latin-hypercube.xlsx").template_args()["optimize"] == "maximin"


def test_latin_hypercube_maxpro_option(tmp_path):
    from discopt.doe import maxpro_criterion

    out = do_new(
        _screen_params(
            tmp_path,
            "latin-hypercube",
            n=10,
            inputs=[("a", 0.0, 1.0), ("b", 0.0, 1.0)],
            criterion="classical",
            basis="linear",
            lhs_optimize="maxpro",
        )
    )
    wb = Workbook.open(tmp_path / "latin-hypercube.xlsx")
    assert wb.template_args()["optimize"] == "maxpro"
    x = np.array([[r["a"], r["b"]] for r in out["designs"]])
    assert np.isfinite(maxpro_criterion(x))


def test_maxpro_template_builds_a_classical_workbook(tmp_path):
    out = do_new(
        _screen_params(
            tmp_path,
            "maxpro",
            n=9,
            inputs=[("T", 300.0, 400.0), ("P", 1.0, 5.0), ("F", 0.1, 2.0)],
            criterion="classical",
            basis="linear",
        )
    )
    assert len(out["new_run_ids"]) == 9
    assert out["criterion"] == "classical"
    assert out["parameter_names"] == ["b0", "b1", "b2", "b3"]
    wb = Workbook.open(tmp_path / "maxpro.xlsx")
    assert wb.template_name() == "maxpro"
    assert "latin" not in wb.template_args()
    for d in out["designs"]:
        assert 300.0 <= d["T"] <= 400.0 and 1.0 <= d["P"] <= 5.0


def test_maxpro_too_few_runs_hint_depends_on_basis(tmp_path):
    # Suggest --basis linear only when the basis is not already linear.
    inputs = [("T", 300.0, 400.0), ("P", 1.0, 5.0)]
    with pytest.raises(DoEError, match="only 2 runs") as linear:
        do_new(
            _screen_params(
                tmp_path, "maxpro", n=2, inputs=inputs, criterion="classical", basis="linear"
            )
        )
    assert "--n 3 or more" in str(linear.value)
    assert "--basis linear" not in str(linear.value)
    with pytest.raises(DoEError, match="--basis linear"):
        do_new(
            _screen_params(
                tmp_path, "maxpro", n=4, inputs=inputs, criterion="classical", basis="quadratic"
            )
        )


def test_maxpro_template_latin_flag_is_recorded(tmp_path):
    out = do_new(
        _screen_params(
            tmp_path,
            "maxpro",
            n=8,
            inputs=[("a", 0.0, 8.0), ("b", 0.0, 8.0)],
            criterion="classical",
            basis="linear",
            maxpro_latin=True,
        )
    )
    a = sorted(d["a"] for d in out["designs"])
    np.testing.assert_allclose(a, np.arange(8) + 0.5)
    assert Workbook.open(tmp_path / "maxpro.xlsx").template_args()["latin"] is True


def test_uniform_template_builds_a_balanced_workbook(tmp_path):
    out = do_new(
        _screen_params(
            tmp_path,
            "uniform",
            n=12,
            inputs=[("T", 300.0, 400.0), ("P", 1.0, 5.0)],
            criterion="classical",
            basis="quadratic",
            ud_levels=4,
            ud_discrepancy="mixture",
        )
    )
    assert len(out["new_run_ids"]) == 12
    temps = sorted(d["T"] for d in out["designs"])
    assert temps == [312.5] * 3 + [337.5] * 3 + [362.5] * 3 + [387.5] * 3
    args = Workbook.open(tmp_path / "uniform.xlsx").template_args()
    assert args["levels"] == 4 and args["discrepancy"] == "mixture"
    assert args["basis"] == "quadratic"


def test_uniform_template_rejects_levels_that_do_not_divide_n(tmp_path):
    with pytest.raises(DoEError, match="divide"):
        do_new(
            _screen_params(
                tmp_path,
                "uniform",
                n=10,
                inputs=[("T", 300.0, 400.0)],
                criterion="classical",
                basis="linear",
                ud_levels=4,
            )
        )


def test_uniform_template_refuses_two_levels_with_a_quadratic_basis(tmp_path):
    with pytest.raises(DoEError, match="at least 3 levels"):
        do_new(
            _screen_params(
                tmp_path,
                "uniform",
                n=12,
                inputs=[("T", 300.0, 400.0), ("P", 1.0, 5.0)],
                criterion="classical",
                basis="quadratic",
                ud_levels=2,
            )
        )
    # Three levels estimate the quadratic.
    out = do_new(
        _screen_params(
            tmp_path,
            "uniform",
            n=12,
            inputs=[("T", 300.0, 400.0), ("P", 1.0, 5.0)],
            criterion="classical",
            basis="quadratic",
            ud_levels=3,
        )
    )
    assert len(out["parameter_names"]) == 6


def test_uniform_template_names_the_flags_when_levels_do_not_divide_runs(tmp_path):
    with pytest.raises(DoEError, match="--n-levels must be at least 2 and divide --n"):
        do_new(
            _screen_params(
                tmp_path,
                "uniform",
                n=12,
                inputs=[("T", 300.0, 400.0)],
                criterion="classical",
                basis="linear",
                ud_levels=5,
            )
        )


@pytest.mark.parametrize("template", ["maxpro", "latin-hypercube", "uniform"])
def test_classical_design_with_fewer_runs_than_coefficients_is_refused(tmp_path, template):
    with pytest.raises(DoEError, match="6 coefficients but the design has only 3 runs"):
        do_new(
            _screen_params(
                tmp_path,
                template,
                n=3,
                inputs=[("T", 300.0, 400.0), ("P", 1.0, 5.0)],
                criterion="classical",
                basis="quadratic",
            )
        )


def test_space_filling_template_flags_parse(tmp_path, capsys):
    import argparse

    from discopt.doe.cli import add_subparser

    top = argparse.ArgumentParser()
    add_subparser(top.add_subparsers(dest="cmd"))
    ud = top.parse_args(
        [
            "doe",
            "new",
            "uniform",
            "-o",
            str(tmp_path / "u.xlsx"),
            "--input",
            "T:0:1",
            "--input",
            "P:0:1",
            "--n",
            "6",
            "--n-levels",
            "3",
            "--discrepancy",
            "wrap-around",
        ]
    )
    assert (ud.ud_levels, ud.ud_discrepancy, ud.basis) == (3, "wrap-around", "linear")
    assert ud.doe_func(ud) == 0
    args = Workbook.open(tmp_path / "u.xlsx").template_args()
    assert args["levels"] == 3 and args["discrepancy"] == "wrap-around"

    mp = top.parse_args(
        [
            "doe",
            "new",
            "maxpro",
            "-o",
            str(tmp_path / "m.xlsx"),
            "--input",
            "T:0:1",
            "--input",
            "P:0:1",
            "--latin",
        ]
    )
    assert mp.maxpro_latin is True and mp.n == 8 and mp.maxpro_polish_iter is None
    capped = top.parse_args(
        [
            "doe",
            "new",
            "maxpro",
            "-o",
            str(tmp_path / "c.xlsx"),
            "--input",
            "T:0:1",
            "--input",
            "P:0:1",
            "--polish-iter",
            "0",
        ]
    )
    assert capped.maxpro_polish_iter == 0
    assert capped.doe_func(capped) == 0
    assert mp.doe_func(mp) == 0
    assert len(Workbook.open(tmp_path / "m.xlsx").all_runs()) == 8

    lhs = top.parse_args(
        [
            "doe",
            "new",
            "latin-hypercube",
            "-o",
            str(tmp_path / "l.xlsx"),
            "--input",
            "T:0:1",
            "--optimize",
            "maxpro",
        ]
    )
    assert lhs.lhs_optimize == "maxpro"
    capsys.readouterr()


def test_scheffe_rejects_infeasible_component_bounds(tmp_path):
    """Bounds that cannot sum to the mixture total used to be clipped away,
    returning a design that broke them; now they are refused up front."""
    with pytest.raises(DoEError, match="mixture total"):
        do_new(
            NewParams(
                output=tmp_path / "m.xlsx",
                n=6,
                inputs=[("A", 300.0, 500.0), ("B", 300.0, 500.0), ("C", 0.0, 1.0)],
                response_name="y",
                measurement_error=1.0,
                criterion="determinant",
                seed=0,
                n_starts=1,
                template="scheffe-linear",
                mixture_total=1.0,
            )
        )


@pytest.mark.parametrize(
    "m, template",
    [
        (2, "factorial-2level"),
        (4, "factorial-2level"),
        (5, "fractional-factorial"),
        (8, "fractional-factorial"),
        (9, "plackett-burman"),
        (24, None),
    ],
)
def test_screen_follow_up_fits_the_number_selected(tmp_path, monkeypatch, m, template):
    import discopt.doe.supersaturated as ss

    path, _ = _supersaturated_workbook(tmp_path, k=30)
    _fill_response(path, "y", lambda r: 1.0)
    names = [f"X{i}" for i in range(1, 29)][:m]
    fake = ss.LassoScreeningResult(
        factors=tuple(names),
        alphas=np.array([1.0]),
        path=np.zeros((1, m)),
        criterion=np.zeros(1),
        selection="aicc",
        alpha=1.0,
        active=tuple(names),
        dropped=(),
        effects=[
            {
                "factor": f,
                "effect": 1.0,
                "se": 0.1,
                "t": 10.0,
                "p": 0.001,
                "df": 1,
                "low": 0.0,
                "high": 10.0,
                "lasso_effect": 0.5,
            }
            for f in names
        ],
        intercept=0.0,
        sigma=0.1,
    )
    monkeypatch.setattr(ss, "lasso_screening", lambda *a, **k: fake)
    res = do_screen({"workbook": str(path)})
    if template is None:
        assert res["follow_up_command"] is None
        assert "too many" in res["follow_up_note"]
    else:
        cmd = res["follow_up_command"]
        assert cmd.startswith(f"discopt doe new {template} ")
        assert cmd.count("--factor ") == m
        assert res["follow_up_template"] == template
        # The proposed command builds, and stays small.
        import argparse
        import shlex

        from discopt.doe import cli

        parser = argparse.ArgumentParser()
        cli.add_subparser(parser.add_subparsers())
        argv = shlex.split(cmd)[1:]
        argv[argv.index("-o") + 1] = str(tmp_path / "confirm.xlsx")
        assert cli.run(parser.parse_args(argv)) == 0
        out = do_status({"workbook": str(tmp_path / "confirm.xlsx")})
        n_runs = out["n_runs"] if "n_runs" in out else out["n_pending"]
        assert n_runs <= {2: 8, 4: 32, 5: 32, 8: 32, 9: 24}[m]
        if template == "fractional-factorial":
            assert len(res["follow_up_generators"]) == m - 4
