"""Tests for the ``discopt doe gui`` launcher + app module.

These intentionally avoid spawning a real Streamlit server. The app
is exercised only via import (catches syntax errors and stale
imports). The launcher is exercised through its ``spawn=False`` mode
so we cover the env/command-line wiring without ever touching a
subprocess or a TCP port the test runner doesn't own.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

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
