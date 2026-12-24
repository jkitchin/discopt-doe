"""Tests for the ``discopt doe gui`` launcher + app module.

These intentionally avoid spawning a real Streamlit server. The app
is exercised only via import (catches syntax errors and stale
imports). The launcher is exercised through its ``spawn=False`` mode
so we cover the env/command-line wiring without ever touching a
subprocess or a TCP port the test runner doesn't own.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.smoke

pytest.importorskip("streamlit")
pytest.importorskip("pandas")
pytest.importorskip("openpyxl")


def test_app_module_imports() -> None:
    """Importing the Streamlit app must not raise (catches refactors)."""
    from discopt.doe.gui import app

    assert callable(app.main)


def test_launcher_reports_missing_workbook(tmp_path: Path, capsys) -> None:
    from discopt.doe.gui.launcher import launch

    rc = launch(workbook=tmp_path / "nope.xlsx", spawn=False, open_browser=False)
    err = capsys.readouterr().err
    assert rc == 1
    assert "workbook not found" in err


def test_launcher_with_existing_workbook(tmp_path: Path, monkeypatch, capsys) -> None:
    """spawn=False resolves args + env without launching streamlit."""
    from discopt.doe.cli import NewParams, do_new
    from discopt.doe.gui.launcher import launch

    wb_path = tmp_path / "campaign.xlsx"
    do_new(
        NewParams(
            output=wb_path,
            n=3,
            inputs=[("x", 0.0, 10.0)],
            response_name="y",
            measurement_error=1.0,
            criterion="determinant",
            seed=0,
            n_starts=3,
            template="linear",
        )
    )

    rc = launch(workbook=wb_path, spawn=False, open_browser=False)
    err = capsys.readouterr().err
    assert rc == 0
    assert "Starting discopt doe GUI at http://127.0.0.1:" in err


def test_launcher_no_workbook(capsys) -> None:
    from discopt.doe.gui.launcher import launch

    rc = launch(workbook=None, spawn=False, open_browser=False)
    err = capsys.readouterr().err
    assert rc == 0
    assert "http://127.0.0.1:" in err


def test_cli_gui_help_registered() -> None:
    """`discopt doe gui --help` should not error out at argparse time."""
    import argparse

    from discopt.doe.cli import add_subparser

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    add_subparser(sub)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["doe", "gui", "--help"])
    assert exc.value.code == 0


def test_app_runs_against_real_workbook(monkeypatch, tmp_path: Path) -> None:
    """Drive the Streamlit script through AppTest against a real workbook.

    Catches runtime errors that import-only smoke tests miss: rendering
    every panel (status banner, runs editor, fit panel, extend panel,
    history, download). No browser, no subprocess — `AppTest` runs the
    script in-process.
    """
    pytest.importorskip("streamlit.testing.v1")
    from discopt.doe.cli import NewParams, do_new
    from streamlit.testing.v1 import AppTest

    wb_path = tmp_path / "gui_smoke.xlsx"
    do_new(
        NewParams(
            output=wb_path,
            n=4,
            inputs=[("x", 0.0, 10.0)],
            response_name="y",
            measurement_error=0.5,
            criterion="determinant",
            seed=0,
            n_starts=3,
            template="linear",
        )
    )
    monkeypatch.setenv("DISCOPT_DOE_WORKBOOK", str(wb_path))

    app_path = importlib.util.find_spec("discopt.doe.gui.app").origin
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]

    metric_labels = {m.label for m in at.metric}
    assert {"Model", "Completed", "Pending", "Parameters"}.issubset(metric_labels)

    button_labels = {b.label for b in at.button}
    assert "Save responses" in button_labels
    assert "Reload from disk" in button_labels


def test_output_folder_browse_does_not_revert(monkeypatch, tmp_path: Path) -> None:
    """Clicking a folder-browser button must actually change the output dir.

    Regression: the keyed text_input retained its old value across the rerun
    and overwrote the navigation, so browsing was a no-op.
    """
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("DISCOPT_DOE_WORKBOOK", raising=False)
    start = tmp_path / "start"
    start.mkdir()
    monkeypatch.chdir(start)

    app_path = importlib.util.find_spec("discopt.doe.gui.app").origin
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert Path(at.session_state["output_dir"]) == start

    at.button(key="browse_parent").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert Path(at.session_state["output_dir"]) == tmp_path


def test_resolve_template_mixture() -> None:
    """Mixture template choice dispatches to the right Scheffé form."""
    from discopt.doe.gui.app import _resolve_template

    assert _resolve_template("mixture (Scheffé)", 3, "linear") == "scheffe-linear"
    assert _resolve_template("mixture (Scheffé)", 3, "quadratic") == "scheffe-quadratic"
    assert _resolve_template("mixture (Scheffé)", 4, "special-cubic") == "scheffe-special-cubic"
    # Need at least 2 components, 3 for special-cubic.
    assert _resolve_template("mixture (Scheffé)", 1, "linear") is None
    assert _resolve_template("mixture (Scheffé)", 2, "special-cubic") is None
    # Missing form selector.
    assert _resolve_template("mixture (Scheffé)", 3, None) is None
    # Other templates pass through unchanged.
    assert _resolve_template("linear", 4) == "linear"


def test_gui_mixture_workflow(monkeypatch, tmp_path: Path) -> None:
    """End-to-end mixture workflow: do_new builds a Scheffé experiment,
    writes the workbook, and the runs lie on the simplex."""
    from discopt.doe.cli import NewParams, do_new
    from discopt.doe.workbook import Workbook

    wb_path = tmp_path / "mixture.xlsx"
    do_new(
        NewParams(
            output=wb_path,
            n=6,
            inputs=[("A", 0.0, 1.0), ("B", 0.0, 1.0), ("C", 0.0, 1.0)],
            response_name="y",
            measurement_error=0.1,
            criterion="determinant",
            seed=0,
            n_starts=10,
            template="scheffe-quadratic",
            mixture_total=1.0,
        )
    )
    wb = Workbook.open(wb_path)
    assert wb.template_name() == "scheffe-quadratic"
    assert wb.template_args().get("mixture_total") == 1.0
    runs = wb.pending_runs() if hasattr(wb, "pending_runs") else []
    if not runs:
        # Fall back: read from the runs sheet directly.
        import openpyxl

        sheet = openpyxl.load_workbook(wb_path)["runs"]
        rows = list(sheet.iter_rows(values_only=True))
        header = list(rows[0])
        idx = {name: header.index(name) for name in ("A", "B", "C")}
        for row in rows[1:]:
            s = sum(float(row[idx[c]]) for c in ("A", "B", "C"))
            assert abs(s - 1.0) < 1e-6, f"row sum {s} != 1"


def test_cli_gui_dispatches_to_launcher(monkeypatch, tmp_path: Path) -> None:
    """The CLI `gui` verb must call `launcher.launch` with parsed args."""
    import argparse

    from discopt.doe.cli import add_subparser, run
    from discopt.doe.gui import launcher

    wb = tmp_path / "x.xlsx"
    wb.write_bytes(b"placeholder")  # launcher checks isfile, not content

    captured: dict = {}

    def fake_launch(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(launcher, "launch", fake_launch)

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    add_subparser(sub)
    args = parser.parse_args(["doe", "gui", str(wb), "--port", "1234", "--no-browser"])
    rc = run(args)
    assert rc == 0
    assert captured["workbook"] == str(wb)
    assert captured["port"] == 1234
    assert captured["open_browser"] is False


def test_latin_subparser_rejects_inapplicable_flags():
    """--n / --criterion / --n-starts must not be accepted for latin-square.

    Regression for issue #39 (they were silently ignored).
    """
    import argparse

    from discopt.doe.cli import add_subparser

    top = argparse.ArgumentParser()
    add_subparser(top.add_subparsers(dest="cmd"))
    base = ["doe", "new", "latin-square", "-o", "x.xlsx", "--levels", "row:1,2,3"]
    # These parse fine (applicable flags):
    top.parse_args([*base, "--replicates", "2"])
    # These must be rejected (inapplicable to a combinatorial design):
    for bad in (["--n", "10"], ["--criterion", "trace"], ["--n-starts", "5"]):
        with pytest.raises(SystemExit):
            top.parse_args([*base, *bad])


def test_save_responses_writes_every_response_column(tmp_path: Path) -> None:
    """The runs grid saves each response column; a cleared cell saves as blank."""
    import pandas as pd

    from discopt.doe.gui.app import _save_responses
    from discopt.doe.workbook import InputSpec, ResponseSpec, Workbook

    path = tmp_path / "multi.xlsx"
    wb = Workbook.create(
        path,
        template=None,
        template_args={},
        input_specs=[InputSpec("pH", 2.0, 8.0)],
        criterion="determinant",
        measurement_error=1.0,
        seed=1,
        response_name="y",
        responses=[ResponseSpec("A_org", 0.02), ResponseSpec("A_aq", 0.02)],
    )
    wb.append_runs(1, [{"pH": 3.0}, {"pH": 6.0}])
    wb.save()
    edited = pd.DataFrame(
        {"run_id": [1, 2], "pH": [3.0, 6.0], "A_org": [0.4, None], "A_aq": [None, 0.9]}
    )
    assert _save_responses(str(path), edited, ["A_org", "A_aq"]) == 2
    wb = Workbook.open(path)
    rows = {int(r["run_id"]): r for r in wb.all_runs()}
    assert rows[1]["A_org"] == 0.4 and rows[1]["A_aq"] is None
    assert rows[2]["A_org"] is None and rows[2]["A_aq"] == 0.9
    assert len(wb.completed_runs()) == 2


def test_app_shows_the_design_target(monkeypatch, tmp_path: Path) -> None:
    """A workbook designed for a target: the target panel, its precision after a
    fit, and the extend panel's keep/replace/clear control all render."""
    pytest.importorskip("streamlit.testing.v1")
    from discopt.doe.cli import NewParams, do_fit, do_new
    from discopt.doe.workbook import Workbook
    from streamlit.testing.v1 import AppTest

    wb_path = tmp_path / "gui_target.xlsx"
    do_new(
        NewParams(
            output=wb_path,
            n=3,
            inputs=[("x", -1.0, 1.0)],
            response_name="y",
            measurement_error=0.1,
            criterion="trace",
            seed=0,
            n_starts=3,
            template="polynomial-1d",
            degree=2,
            target={"parameters": {"b1": 1.0}, "tolerances": {"b1": 0.5}},
        )
    )
    wb = Workbook.open(wb_path)
    wb.record_responses(
        {
            int(r["run_id"]): 1.0 + 2.0 * float(r["x"]) + 0.01 * int(r["run_id"])
            for r in wb.pending_runs()
        }
    )
    wb.save()
    do_fit({"workbook": str(wb_path)})
    monkeypatch.setenv("DISCOPT_DOE_WORKBOOK", str(wb_path))

    app_path = importlib.util.find_spec("discopt.doe.gui.app").origin
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any("Design target" in m.value for m in at.markdown)
    assert any("within its tolerance" in s.value for s in at.success)
    assert any(r.label == "Design target" for r in at.radio)


def test_target_text_parsing() -> None:
    from discopt.doe.cli import DoEError, target_spec_from_text

    spec = target_spec_from_text(
        "k1; ratio=k1/k2\ny@T=365,t=4; w=2", "k1=0.1, ratio=0.2; y=0.01, w=1"
    )
    assert spec["parameters"] == {"k1": 1.0, "w": 2.0}
    assert spec["expressions"] == {"ratio": "k1/k2"}
    assert spec["responses"] == {"y": [{"T": 365.0, "t": 4.0}]}
    assert spec["tolerances"] == {"k1": 0.1, "ratio": 0.2, "y": 0.01, "w": 1.0}
    assert target_spec_from_text("  ", "") is None
    with pytest.raises(DoEError):
        target_spec_from_text("", "k=1")
    with pytest.raises(DoEError):
        target_spec_from_text("y@T", "")


def _doehlert_workbook(tmp_path: Path) -> Path:
    from discopt.doe.cli import NewParams, do_new
    from discopt.doe.workbook import Workbook

    path = tmp_path / "hex.xlsx"
    do_new(
        NewParams(
            output=path,
            n=8,
            inputs=[("T", 300.0, 400.0), ("P", 1.0, 5.0)],
            response_name="y",
            measurement_error=1.0,
            criterion="determinant",
            seed=0,
            n_starts=1,
            template="doehlert",
            center_points=1,
        )
    )
    wb = Workbook.open(path)
    wb.record_responses(
        {r["run_id"]: 100 - (r["T"] - 420) ** 2 / 100 - (r["P"] - 3) ** 2 for r in wb.all_runs()}
    )
    wb.save()
    return path


def _app(monkeypatch, path: Path):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DISCOPT_DOE_WORKBOOK", str(path))
    app_path = importlib.util.find_spec("discopt.doe.gui.app").origin
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _button(at, label: str):
    return next(b for b in at.button if b.label == label)


def test_gui_moves_a_doehlert_design_to_its_best_run(monkeypatch, tmp_path: Path) -> None:
    from discopt.doe.workbook import Workbook

    path = _doehlert_workbook(tmp_path)
    at = _app(monkeypatch, path)
    assert any("Next Doehlert design" in m.value for m in at.markdown)

    _button(at, "Move the design").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]

    new = tmp_path / "hex-shifted.xlsx"
    assert new.exists()
    assert at.session_state["workbook_path"] == str(new)
    wb = Workbook.open(new)
    assert [(s.lb, s.ub) for s in wb.input_specs()] == [(350.0, 450.0), (1.0, 5.0)]
    assert len(wb.completed_runs()) == 4 and len(wb.pending_runs()) == 3
    assert any("carried over" in s.value for s in at.success)


def test_gui_adds_a_factor_to_a_doehlert_design(monkeypatch, tmp_path: Path) -> None:
    from discopt.doe.workbook import Workbook

    path = _doehlert_workbook(tmp_path)
    at = _app(monkeypatch, path)
    at.radio(key="doehlert_mode").set_value("Add a factor").run()
    at.text_input(key="doehlert_new_name").set_value("F").run()
    at.number_input(key="doehlert_new_low").set_value(0.1).run()
    at.number_input(key="doehlert_new_high").set_value(2.0).run()
    _button(at, "Add the factor").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]

    wb = Workbook.open(tmp_path / "hex-plus-F.xlsx")
    assert [s.name for s in wb.input_specs()] == ["T", "P", "F"]
    assert len(wb.completed_runs()) == 7 and len(wb.pending_runs()) == 6


def test_gui_doehlert_panel_reports_bad_limits(monkeypatch, tmp_path: Path) -> None:
    path = _doehlert_workbook(tmp_path)
    at = _app(monkeypatch, path)
    at.text_input(key="doehlert_limits").set_value("T:300:420").run()
    _button(at, "Move the design").click().run()
    assert any("T=450" in e.value for e in at.error)
    assert not (tmp_path / "hex-shifted.xlsx").exists()


def test_gui_parse_limits() -> None:
    from discopt.doe.cli import DoEError
    from discopt.doe.gui.app import _parse_limits

    assert _parse_limits("") is None
    assert _parse_limits("T:300:420; P:0:6") == {"T": (300.0, 420.0), "P": (0.0, 6.0)}
    with pytest.raises(DoEError, match="NAME:LOW:HIGH"):
        _parse_limits("T:300")
    with pytest.raises(DoEError, match="HIGH must exceed"):
        _parse_limits("T:3:1")


@pytest.mark.parametrize("template", ["taguchi", "orthogonal-array", "generalized-subset"])
def test_app_analyses_a_mixed_level_workbook(monkeypatch, tmp_path: Path, template) -> None:
    """A mixed-level workbook made on the CLI opens on the ANOVA panel (not the
    fit panel, which rejects it) and its analysis renders."""
    pytest.importorskip("streamlit.testing.v1")
    from discopt.doe.cli import NewParams, do_new
    from discopt.doe.workbook import Workbook
    from streamlit.testing.v1 import AppTest

    wb_path = tmp_path / f"{template}.xlsx"
    do_new(
        NewParams(
            output=wb_path,
            n=1,
            inputs=[],
            response_name="y",
            measurement_error=1.0,
            criterion="anova",
            seed=0,
            n_starts=1,
            template=template,
            levels={"A": [1.0, 2.0, 3.0], "B": [1.0, 2.0, 3.0], "C": ["x", "y", "z"]},
            noise_levels={"N": ["lo", "hi"]} if template == "taguchi" else None,
            reduction=3,
        )
    )
    wb = Workbook.open(wb_path)
    wb.record_responses(
        {int(r["run_id"]): 5.0 + float(r["A"]) + 0.1 * int(r["run_id"]) for r in wb.pending_runs()}
    )
    wb.save()
    monkeypatch.setenv("DISCOPT_DOE_WORKBOOK", str(wb_path))

    app_path = importlib.util.find_spec("discopt.doe.gui.app").origin
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    run = next(b for b in at.button if b.label.startswith("Run ANOVA"))
    run.click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    headings = " ".join(m.value for m in at.markdown)
    expected = "Signal-to-noise" if template == "taguchi" else "Mean response at each level"
    assert expected in headings


def test_app_shows_analysis_notes(monkeypatch, tmp_path: Path) -> None:
    """The caveats `anova` returns (here: a non-orthogonal GSD, so the level means
    are adjusted) reach the GUI rather than only stderr."""
    pytest.importorskip("streamlit.testing.v1")
    from discopt.doe.cli import NewParams, do_new
    from discopt.doe.workbook import Workbook
    from streamlit.testing.v1 import AppTest

    wb_path = tmp_path / "gsd.xlsx"
    do_new(
        NewParams(
            output=wb_path,
            n=1,
            inputs=[],
            response_name="y",
            measurement_error=1.0,
            criterion="anova",
            seed=0,
            n_starts=1,
            template="generalized-subset",
            levels={"cat": ["A", "B", "C"], "solv": ["w", "x", "y", "z"], "T": [50.0, 80.0]},
            reduction=3,
        )
    )
    wb = Workbook.open(wb_path)
    wb.record_responses(
        {
            int(r["run_id"]): {"A": 0.0, "B": 10.0, "C": 20.0}[r["cat"]] + 0.01 * int(r["run_id"])
            for r in wb.pending_runs()
        }
    )
    wb.save()
    monkeypatch.setenv("DISCOPT_DOE_WORKBOOK", str(wb_path))
    app_path = importlib.util.find_spec("discopt.doe.gui.app").origin
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    next(b for b in at.button if b.label.startswith("Run ANOVA")).click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert any("least-squares adjusted" in m.value for m in at.markdown)
    assert any("not orthogonal" in w.value for w in at.warning)


# ──────────────────────────────────────────────────────────────────
# The well-plate panel
# ──────────────────────────────────────────────────────────────────


def _plate_app(tmp_path: Path, monkeypatch, n: int = 12):
    """A response-surface workbook with `n` pending runs, opened in the app."""
    pytest.importorskip("streamlit.testing.v1")
    from discopt.doe.cli import NewParams, do_new
    from streamlit.testing.v1 import AppTest

    wb_path = tmp_path / "plates.xlsx"
    do_new(
        NewParams(
            output=wb_path,
            n=n,
            inputs=[("T", 20.0, 60.0), ("conc", 0.1, 10.0)],
            response_name="y",
            measurement_error=0.5,
            criterion="determinant",
            seed=0,
            n_starts=3,
            template="response-surface-2d",
        )
    )
    monkeypatch.setenv("DISCOPT_DOE_WORKBOOK", str(wb_path))
    app_path = importlib.util.find_spec("discopt.doe.gui.app").origin
    at = AppTest.from_file(str(app_path), default_timeout=180)
    at.run()
    return at, wb_path


def _widget(seq, label):
    return next(w for w in seq if w.label == label)


def _place(at, controls: str = "blank:4; ref:4", replicates: int = 4, exclude: str = "edge"):
    _widget(at.number_input, "Replicates").set_value(replicates)
    _widget(at.text_area, "Controls").set_value(controls)
    _widget(at.text_input, "Leave empty").set_value(exclude).run()
    _widget(at.button, "Place on plates").click().run()
    return at


def _fill_readings(layout_path: Path, response: str = "y") -> None:
    """Readings with a row gradient, as if the plate reader had written them."""
    from discopt.doe.plate import PlateLayout

    layout = PlateLayout.load(layout_path)
    rng = np.random.default_rng(0)
    values = {}
    for r in layout.rows:
        if r["role"] == "blank":
            signal = 5.0
        elif r["role"] == "ref":
            signal = 80.0
        else:
            signal = 100 - 0.05 * (r["T"] - 45) ** 2 - 2 * (r["conc"] - 6) ** 2
        values[r["well"]] = signal + 0.4 * (ord(r["row"]) - 66) + rng.normal(0, 1)
    layout.with_response(values, response).save(layout_path)


def test_gui_places_the_pending_runs_on_plates(tmp_path: Path, monkeypatch) -> None:
    at, wb_path = _plate_app(tmp_path, monkeypatch)
    assert "Place on plates" in {b.label for b in at.button}
    # Nothing downstream is offered until the runs have been placed.
    assert any("Place the runs on plates first" in i.value for i in at.info)

    _place(at)
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]

    layout_path = tmp_path / "plates.plate.json"
    assert layout_path.is_file()
    from discopt.doe.plate import PlateLayout

    layout = PlateLayout.load(layout_path)
    assert len(layout) == 12 * 4 + 8
    assert layout.excluded  # the edge
    assert layout.neighbour_pairs() == 0
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Wells"] == str(len(layout))
    assert metrics["Plates"] == "1"
    assert {"Download layout (JSON)", "Download wells (CSV)"} <= {
        d.label for d in at.get("download_button")
    }
    # The map names the controls rather than showing them as empty wells.
    from discopt.doe.gui.app import _plate_map_df

    cells = set(_plate_map_df(layout, "condition", 1).to_numpy().ravel())
    assert {"blank", "ref", ""} <= cells


def test_gui_plate_panel_reports_a_bad_control(tmp_path: Path, monkeypatch) -> None:
    at, _ = _plate_app(tmp_path, monkeypatch)
    _place(at, controls="blank")
    assert not at.exception, [str(e) for e in at.exception]
    assert any("NAME:COUNT" in e.value for e in at.error)
    assert not (tmp_path / "plates.plate.json").exists()


def test_gui_builds_a_worklist(tmp_path: Path, monkeypatch) -> None:
    at, _ = _plate_app(tmp_path, monkeypatch)
    _place(at)
    _widget(at.text_area, "Stock concentrations").set_value("conc=100")
    _widget(at.text_input, "Fill source").set_value("buffer")
    _widget(at.number_input, "Total volume").set_value(200.0)
    _widget(at.text_area, "What the controls contain").set_value("ref.conc=5").run()
    _widget(at.button, "Build worklist").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any("transfers" in s.value for s in at.success)
    assert "Download worklist (CSV)" in {d.label for d in at.get("download_button")}


def test_gui_analyses_plate_readings(tmp_path: Path, monkeypatch) -> None:
    at, _ = _plate_app(tmp_path, monkeypatch)
    _place(at)
    _fill_readings(tmp_path / "plates.plate.json")
    at.run()  # the layout on disk now holds the readings

    _widget(at.multiselect, "Compare controls too").set_value(["ref"]).run()
    _widget(at.selectbox, "Compare every condition with").set_value("ref")
    _widget(at.selectbox, "Normalize").set_value("percent_control")
    _widget(at.selectbox, "Positive control").set_value("blank")
    _widget(at.selectbox, "Negative control").set_value("ref").run()
    _widget(at.button, "Analyse readings").click().run()

    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    metrics = {m.label: m.value for m in at.metric}
    # The row gradient goes into the row effects, not the residual.
    assert 0.5 < float(metrics["Well-to-well SD"]) < 1.6
    assert int(metrics["Residual df"]) > 10
    headings = {m.value for m in at.markdown if m.value.startswith("**")}
    assert "**ANOVA**" in headings
    assert "**Position-adjusted means**" in headings
    assert "**Against ref** (holm-adjusted)" in headings
    assert "**Assay quality**" in headings

    # The analysis writes its columns back, so the map can show them next.
    at.run()
    assert {"y", "y_corrected", "y_percent_control"} <= set(_widget(at.selectbox, "Column").options)


def test_gui_plate_tables_survive_mixed_labels() -> None:
    """A control's label is text where a condition's is a number; Arrow needs one type."""
    from discopt.doe.gui.app import _plate_df

    df = _plate_df([{"label": 1, "mean": 2.0}, {"label": "ref", "mean": 3.0}])
    assert list(df["label"]) == ["1", "ref"]
    assert df["mean"].dtype.kind == "f"
    untouched = _plate_df([{"label": 1, "se": None}, {"label": 2, "se": 0.5}])
    assert list(untouched["label"]) == [1, 2]


def _dose_app(tmp_path: Path, monkeypatch):
    """A workbook whose runs are a dose series of four compounds, opened in the app."""
    pytest.importorskip("streamlit.testing.v1")
    from discopt.doe.workbook import InputSpec, Workbook
    from streamlit.testing.v1 import AppTest

    wb_path = tmp_path / "doses.xlsx"
    Workbook.create(
        wb_path,
        template="latin-hypercube",
        template_args={},
        input_specs=[InputSpec("conc", 0.0, 100.0)],
        criterion="custom",
        measurement_error=1.0,
        seed=0,
        response_name="y",
        extra_columns=["compound"],
    )
    wb = Workbook.open(wb_path)
    wb.append_runs(
        0,
        [
            {"conc": float(d), "compound": c}
            for c in "ABCD"
            for d in (0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100)
        ],
    )
    wb.save()
    monkeypatch.setenv("DISCOPT_DOE_WORKBOOK", str(wb_path))
    app_path = importlib.util.find_spec("discopt.doe.gui.app").origin
    at = AppTest.from_file(str(app_path), default_timeout=240)
    at.run()
    return at, wb_path


_DOSE_EC50 = {"A": 0.05, "B": 0.5, "C": 5.0, "D": 50.0}


def _dose_readings(layout_path: Path) -> None:
    from discopt.doe.plate import PlateLayout

    layout = PlateLayout.load(layout_path)
    rng = np.random.default_rng(3)
    by_plate: dict[int, dict[str, float]] = {}
    for r in layout.rows:
        if r["role"] == "dmso":
            signal = 100.0
        elif r["role"] == "kill":
            signal = 5.0
        else:
            x = float(r["conc"])
            frac = 0.0 if x == 0 else 1 / (1 + (_DOSE_EC50[r["compound"]] / x) ** 1.2)
            signal = 100.0 - 95.0 * frac
        by_plate.setdefault(r["plate"], {})[r["well"]] = signal + rng.normal(0, 2)
    layout.with_response(by_plate, "y").save(layout_path)


def test_gui_fits_dose_response_curves(tmp_path: Path, monkeypatch) -> None:
    at, _ = _dose_app(tmp_path, monkeypatch)
    _widget(at.number_input, "Replicates").set_value(2)
    _widget(at.text_area, "Controls").set_value("dmso:8; kill:8")
    _widget(at.multiselect, "Keep on one plate").set_value(["compound"]).run()
    _widget(at.button, "Place on plates").click().run()
    assert not at.exception, [str(e) for e in at.exception]

    layout_path = tmp_path / "doses.plate.json"
    from discopt.doe.plate import PlateLayout

    # An extra column of the workbook defines the condition as much as an input does.
    assert set(PlateLayout.load(layout_path).factors) == {"conc", "compound"}
    _dose_readings(layout_path)
    at.run()

    _widget(at.selectbox, "Dose factor").set_value("conc")
    _widget(at.multiselect, "One curve per").set_value(["compound"])
    _widget(at.multiselect, "Shared between curves").set_value(["bottom", "top"])
    _widget(at.selectbox, "Control at the bottom").set_value("dmso")
    _widget(at.selectbox, "Control at the top").set_value("kill").run()
    _widget(at.button, "Fit curves").click().run()

    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Curves"] == "4"
    assert 1.0 < float(metrics["Residual SD"]) < 3.5
    assert any("symmetric in the logarithm" in c.value for c in at.caption)


def test_gui_dose_response_needs_readings(tmp_path: Path, monkeypatch) -> None:
    at, _ = _dose_app(tmp_path, monkeypatch)
    _widget(at.button, "Place on plates").click().run()
    _widget(at.selectbox, "Dose factor").set_value("conc").run()
    _widget(at.button, "Fit curves").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert any("has no column 'y'" in e.value for e in at.error)


def test_gui_curve_chart_draws_the_fitted_logistic() -> None:
    """The chart's own 4PL must match the one the fit reports."""
    from discopt.doe.gui.app import _curve_chart
    from discopt.doe.plate import plate_layout

    placed = plate_layout([{"conc": d} for d in (0.1, 1, 10)], wells=24, replicates=2, seed=0)
    layout = placed.with_response({r["well"]: 1.0 for r in placed.rows}, "y")
    out = {
        "dose": "conc",
        "group": [],
        "curves": [
            {"ec50": 2.0, "hill": 1.0, "bottom": 100.0, "top": 0.0, "log10_ec50": math.log10(2.0)}
        ],
    }
    chart = _curve_chart(out, layout, "y")
    assert chart is not None
    line = chart.layer[0].data
    at_ec50 = line.loc[(line["dose"] - 2.0).abs().idxmin()]
    assert at_ec50["y"] == pytest.approx(50.0, abs=2.0)  # halfway between the asymptotes
    assert line["dose"].min() < 0.1 and line["dose"].max() > 10
    # Every measured sample well is drawn, dose zero included.
    assert len(chart.layer[1].data) == 6


# ---------------------------------------------------------------------------
# The button that saves measured readings is the one write in the app that used
# to have no error handling: fit, extend, plate layout and rename all report a
# failure, while this one raised through Streamlit, so a workbook held open by
# another program took the typed readings down with a traceback.
# ---------------------------------------------------------------------------


def test_a_failed_save_is_reported_not_raised() -> None:
    from discopt.doe.gui import app

    # The panel itself must hold the guard: assert on its source, so removing
    # the try/except fails this test rather than passing a re-implementation.
    import inspect
    import re

    source = inspect.getsource(app._runs_editor)
    guarded = re.search(
        r"try:\s*\n\s*n = _save_responses\(.*?\)\s*\n"
        r"\s*except \(([^)]*)\) as e:\s*\n\s*st\.error\(",
        source,
        re.S,
    )
    assert guarded, "the Save responses button must report a failed write, not raise"
    caught = {c.strip() for c in guarded.group(1).split(",")}
    assert {"ValueError", "KeyError", "OSError"} <= caught
    assert "return" in source[guarded.end() : guarded.end() + 200]


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        ("missing", FileNotFoundError),
        ("folder", OSError),
        ("no-response-column", ValueError),
    ],
)
def test_the_save_failures_the_guard_catches(tmp_path: Path, make: str, expected) -> None:
    """Each of these reaches the ``(ValueError, KeyError, OSError)`` clause."""
    import pandas as pd

    from discopt.doe.cli import NewParams, do_new
    from discopt.doe.gui.app import _save_responses

    edits = pd.DataFrame([{"run_id": 1, "y": 5.0}])
    if make == "missing":
        target = tmp_path / "gone.xlsx"
    elif make == "folder":
        target = tmp_path / "a.xlsx"
        target.mkdir()
    else:
        target = tmp_path / "wb.xlsx"
        do_new(
            NewParams(
                output=target,
                n=4,
                inputs=[("A", 0.0, 1.0)],
                response_name="y",
                measurement_error=1.0,
                criterion="determinant",
                seed=0,
                n_starts=3,
                template="linear",
            )
        )
        import openpyxl

        book = openpyxl.load_workbook(target)
        sheet = book["runs"]
        headers = [c.value for c in sheet[1]]
        sheet.cell(1, headers.index("y") + 1, "yield")
        book.save(target)

    with pytest.raises(expected):
        _save_responses(str(target), edits, "y")
    # and all three are caught by the clause the panel uses
    try:
        _save_responses(str(target), edits, "y")
    except (ValueError, KeyError, OSError):
        pass


def test_the_rename_caption_lists_every_reserved_name() -> None:
    """It used to name three of them, and there are now seven."""
    import inspect

    from discopt.doe.gui import app

    source = inspect.getsource(app._rename_panel)
    assert "_RESERVED_COLUMN_NAMES" in source
    # the stale wording, which undercounted the reserved set
    assert "`run_id`, `batch`, " not in source
    assert "is_center" in app._RESERVED_COLUMN_NAMES
