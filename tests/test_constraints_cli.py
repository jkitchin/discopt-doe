"""Constraints in the workbook and on the command line (issue #97, phase 2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

openpyxl = pytest.importorskip("openpyxl")

from discopt.doe.cli import (  # noqa: E402
    DoEError,
    ExtendParams,
    NewParams,
    OptimizeParams,
    add_subparser,
    constraints_from_text,
    do_extend,
    do_fit,
    do_new,
    do_optimize,
    do_status,
)
from discopt.doe.workbook import Workbook  # noqa: E402

AB = [("A", 0.0, 10.0), ("B", 0.0, 10.0)]
TOL = 1e-4


def _new(path: Path, template: str, inputs, constraints=None, n=5, **kw) -> dict:
    kw.setdefault("measurement_error", 0.1)
    return do_new(
        NewParams(
            output=path,
            n=n,
            inputs=list(inputs),
            response_name="y",
            criterion="determinant",
            seed=0,
            n_starts=4,
            template=template,
            constraints=constraints,
            **kw,
        )
    )


def _fill(path: Path, f, noise: float = 0.0, column: str = "y") -> None:
    wb = Workbook.open(path)
    rng = np.random.default_rng(1)
    wb.record_responses(
        {int(r["run_id"]): float(f(r)) + rng.normal(0, noise or 1e-12) for r in wb.pending_runs()}
    )
    wb.save()


def _extend(path: Path, n: int = 1, **kw) -> dict:
    return do_extend(ExtendParams(workbook=path, n=n, n_starts=4, **kw))


def _cli(*argv: str) -> int:
    top = argparse.ArgumentParser()
    add_subparser(top.add_subparsers(dest="cmd"))
    args = top.parse_args(["doe", *argv])
    return args.doe_func(args) or 0


def test_text_is_split_into_constraints():
    assert constraints_from_text("A + B <= 5; not together: A, B\n\nA >= 1 ") == [
        "A + B <= 5",
        "not together: A, B",
        "A >= 1",
    ]
    assert constraints_from_text(" \n;") is None
    assert constraints_from_text(None) is None


@pytest.mark.parametrize("template", ["linear", "response-surface-2d"])
def test_linear_templates_keep_to_the_constraints_and_store_them(tmp_path, template):
    path = tmp_path / "a.xlsx"
    out = _new(path, template, AB, ["cost: A + 2*B <= 12"], n=8)
    assert all(d["A"] + 2 * d["B"] <= 12 + TOL for d in out["designs"])
    assert out["constraints"] == ["cost: A + 2*B <= 12"]
    assert len(out["active_constraints"]) == 8
    assert any(out["active_constraints"])
    assert do_status({"workbook": path})["constraints"] == ["cost: A + 2*B <= 12"]
    json.dumps(out, default=str)

    _fill(path, lambda r: 1 + r["A"] + r["B"])
    more = _extend(path, n=3)
    assert all(d["A"] + 2 * d["B"] <= 12 + TOL for d in more["designs"])

    # New ones replace the stored ones; --clear-constraints drops them.
    more = _extend(path, n=2, constraints=["not together: A, B"])
    assert all(min(d["A"], d["B"]) == 0 for d in more["designs"])
    assert do_status({"workbook": path})["constraints"] == ["not together: A, B"]
    more = _extend(path, n=1, clear_constraints=True)
    assert more["constraints"] == []
    assert do_status({"workbook": path})["constraints"] == []
    with pytest.raises(DoEError, match="not both"):
        _extend(path, constraints=["A <= 1"], clear_constraints=True)


def test_a_batch_limit(tmp_path):
    out = _new(tmp_path / "a.xlsx", "linear", AB, ["A + B <= 20 (batch)"], n=4)
    assert sum(d["A"] + d["B"] for d in out["designs"]) <= 20 + TOL
    assert "total" in out["batch_constraints"][0]


def test_mixture_with_a_constraint(tmp_path):
    parts = [(n, 0.0, 1.0) for n in ("x1", "x2", "x3")]
    path = tmp_path / "m.xlsx"
    out = _new(path, "scheffe-quadratic", parts, ["x1 + 2*x2 <= 0.9"], n=7)
    for d in out["designs"]:
        assert d["x1"] + d["x2"] + d["x3"] == pytest.approx(1.0, abs=1e-4)
        assert d["x1"] + 2 * d["x2"] <= 0.9 + TOL


SYMBOLIC = dict(
    expression="a*A*exp(-k*A) + b*B",
    param_initial_guess={"a": 2.0, "k": 0.3, "b": 1.0},
)


def _truth(r) -> float:
    return 2.0 * r["A"] * np.exp(-0.3 * r["A"]) + r["B"]


@pytest.mark.parametrize("target", [None, {"parameters": {"k": 0.05}}])
def test_symbolic_model(tmp_path, target):
    path = tmp_path / "s.xlsx"
    out = _new(path, "symbolic", AB, ["not together: A, B"], n=6, target=target, **SYMBOLIC)
    assert all(min(d["A"], d["B"]) == 0 for d in out["designs"])
    if target is None:  # k needs runs with A only
        assert {d["A"] == 0 for d in out["designs"]} == {True, False}


def test_response_limit_with_confidence_after_a_fit(tmp_path):
    path = tmp_path / "s.xlsx"
    with pytest.raises(DoEError, match="needs data"):
        _new(path, "symbolic", AB, ["y <= 6 (confidence 0.95)"], n=6, **SYMBOLIC)
    out = _new(path, "symbolic", AB, ["y <= 6"], n=6, **SYMBOLIC)
    assert all(_truth(d) <= 6 + TOL for d in out["designs"])

    _fill(path, _truth, 0.1)
    do_fit({"workbook": path})
    theta = {p["name"]: p["estimate"] for p in Workbook.open(path).read_parameters()}

    def fitted(d):
        return theta["a"] * d["A"] * np.exp(-theta["k"] * d["A"]) + theta["b"] * d["B"]

    plain = _extend(path, n=1)
    sure = _extend(path, n=1, constraints=["y <= 6 (confidence 0.95)"])
    assert fitted(plain["designs"][0]) <= 6 + 1e-3
    assert fitted(sure["designs"][0]) < 6 - 1e-3  # a margin for the uncertainty


def test_a_confidence_for_the_batch_and_for_measured_values(tmp_path):
    path = tmp_path / "l.xlsx"
    _new(path, "linear", AB[:1], n=6)
    _fill(path, lambda r: 1 + r["A"], 0.3)
    do_fit({"workbook": path})
    widest = []
    for form in ("(confidence 0.95)", "(confidence 0.95 for the batch)"):
        for measured in ("", ", measured"):
            text = "3 <= y <= 9 " + form.replace(")", measured + ")")
            out = _extend(path, n=4, constraints=[text])
            widest.append(max(abs(d["A"] - 5) for d in out["designs"]))
            said = " ".join(out["batch_constraints"])
            assert ("Bonferroni" in said or "Scheffe" in said) == ("batch" in form)
    one, one_measured, batch, batch_measured = widest
    assert batch < one and one_measured < one and batch_measured < batch
    with pytest.raises((DoEError, ValueError), match="ODEExperiment"):
        _extend(path, constraints=["y <= 6 (throughout)"])


def test_response_limit_on_a_linear_model_needs_a_fit(tmp_path):
    path = tmp_path / "l.xlsx"
    with pytest.raises(DoEError, match="no parameter values yet"):
        _new(path, "linear", AB, ["y <= 6"])
    _new(path, "linear", AB, n=5)
    with pytest.raises(DoEError, match="no parameter values yet"):
        _extend(path, constraints=["y <= 6"])
    _fill(path, lambda r: 1 + r["A"] + r["B"], 0.1)
    do_fit({"workbook": path})
    out = _extend(path, n=3, constraints=["y <= 6 (confidence 0.9)"])
    assert all(1 + d["A"] + d["B"] <= 6.2 for d in out["designs"])


def test_a_classical_design_can_be_extended_with_constraints(tmp_path):
    path = tmp_path / "c.xlsx"
    with pytest.raises(DoEError, match="fixes its runs in advance"):
        _new(path, "central-composite", AB, ["A + B <= 8"], n=1)
    assert not path.exists()
    _new(path, "central-composite", AB, n=1)
    out = _extend(path, n=3, constraints=["A + B <= 8"])
    assert all(d["A"] + d["B"] <= 8 + TOL for d in out["designs"])


@pytest.mark.parametrize("template", ["factorial-2level", "latin-square", "latin-hypercube"])
def test_fixed_designs_refuse_constraints(tmp_path, template):
    with pytest.raises(DoEError, match="fixes its runs in advance"):
        _new(tmp_path / "f.xlsx", template, AB, ["A + B <= 8"])


@pytest.mark.parametrize(
    "text, match",
    [
        ("A + Z <= 3", "Z"),
        ("A plus B", "cannot read the constraint"),
        ("A + B >= 50", "satisf"),
    ],
)
def test_bad_constraints_are_reported(tmp_path, text, match):
    path = tmp_path / "x.xlsx"
    with pytest.raises(DoEError, match=match):
        _new(path, "linear", AB, [text])
    assert not path.exists()


OPT = dict(measurement_error=0.0)


def test_optimize_seed_runs_and_rounds(tmp_path):
    pytest.importorskip("sklearn")
    path = tmp_path / "o.xlsx"
    rules = ["A + B <= 8", "not together: A, B"]
    out = _new(path, "optimize", AB, rules, n=6, **OPT)
    assert len(out["designs"]) == 6
    assert all(min(d["A"], d["B"]) == 0 and d["A"] + d["B"] <= 8 + TOL for d in out["designs"])
    assert {d["A"] == 0 for d in out["designs"]} == {True, False}
    _fill(path, lambda r: r["A"] + 2 * r["B"])
    result = do_optimize(OptimizeParams(workbook=path, n_candidates=128, batch_size=2))
    assert result["constraints"] == rules
    for d in result["next_designs"]:
        assert min(d["A"], d["B"]) == 0 and d["A"] + d["B"] <= 8 + TOL
    result = do_optimize(OptimizeParams(workbook=path, n_candidates=128, clear_constraints=True))
    assert result["constraints"] == [] and do_status({"workbook": path})["constraints"] == []


def test_optimize_seed_runs_within_a_batch_limit(tmp_path):
    out = _new(tmp_path / "o.xlsx", "optimize", AB, ["A + B <= 20 (batch)"], n=6, **OPT)
    assert sum(d["A"] + d["B"] for d in out["designs"]) <= 20 + TOL
    assert len({tuple(d[n] for n in "AB") for d in out["designs"]}) == 6


def test_optimize_limits_a_measured_column(tmp_path):
    pytest.importorskip("sklearn")
    path = tmp_path / "o.xlsx"
    with pytest.raises(DoEError, match="add the column with --extra-column"):
        _new(path, "optimize", AB, ["viscosity >= 200"], n=5, **OPT)
    out = _new(path, "optimize", AB, ["y <= 9"], n=6, **OPT)
    assert any("cannot be judged" in w for w in out["warnings"])
    _fill(path, lambda r: 10 + r["A"] + 2 * r["B"])  # every run breaks it
    result = do_optimize(OptimizeParams(workbook=path, n_candidates=128))
    assert result["incumbent_y"] is None
    assert result["constraints"] == ["y <= 9"]


def test_command_line(tmp_path, capsys):
    path = str(tmp_path / "c.xlsx")
    bounds = ["--input", "A:0:10", "--input", "B:0:10"]
    rule = ["--constraint", "A + B <= 8", "--constraint", "not together: A, B"]
    assert _cli("new", "linear", *bounds, "-o", path, "--n", "5", *rule) == 0
    text = capsys.readouterr().out
    assert "constraints:" in text and "active (run_ids):" in text
    assert _cli("status", path) == 0
    assert "not together: A, B" in capsys.readouterr().out
    assert _cli("extend", path, "--n", "2", "--constraint", "A + B <= 3", "--json") == 0
    assert json.loads(capsys.readouterr().out)["constraints"] == ["A + B <= 3"]
    assert _cli("extend", path, "--n", "1", "--clear-constraints") == 0
    assert "constraints:" not in capsys.readouterr().out


def test_command_line_says_when_no_run_satisfies_the_constraints(tmp_path, capsys):
    pytest.importorskip("sklearn")
    path = tmp_path / "c.xlsx"
    bounds = ["--input", "A:0:10", "--input", "B:0:10"]
    assert _cli("new", "optimize", *bounds, "-o", str(path), "--n", "5") == 0
    _fill(path, lambda r: 10 + r["A"])
    assert _cli("optimize", str(path), "--constraint", "y <= 9", "--n-candidates", "64") == 0
    assert "no completed run satisfies the constraints yet" in capsys.readouterr().out


_MODULE = """
import discopt.modeling as dm
from discopt.estimate import Experiment, ExperimentModel


class Decay(Experiment):
    def create_model(self, **kwargs):
        m = dm.Model("decay")
        a = m.continuous("a", lb=0.1, ub=10.0)
        k = m.continuous("k", lb=0.01, ub=5.0)
        t = m.continuous("t", lb=0.0, ub=10.0)
        c = m.continuous("c", lb=0.0, ub=4.0)
        return ExperimentModel(
            model=m,
            unknown_parameters={"a": a, "k": k},
            design_inputs={"t": t, "c": c},
            responses={"y": a * (1 + c) * dm.exp(-k * t)},
            measurement_error={"y": 0.05},
        )
"""


def test_a_module_experiment(tmp_path, monkeypatch):
    pytest.importorskip("jax")
    (tmp_path / "decay97.py").write_text(_MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    path = tmp_path / "m.xlsx"
    out = do_new(
        NewParams(
            output=path,
            n=4,
            inputs=[("t", 0.0, 10.0), ("c", 0.0, 4.0)],
            response_name="y",
            measurement_error=1.0,
            criterion="determinant",
            seed=0,
            n_starts=3,
            module_callable="decay97:Decay",
            param_initial_guess={"a": 2.0, "k": 0.4},
            constraints=["t + 2*c <= 7", "y <= 5"],
        )
    )

    def y(d):
        return 2.0 * (1 + d["c"]) * np.exp(-0.4 * d["t"])

    assert all(d["t"] + 2 * d["c"] <= 7 + TOL and y(d) <= 5 + 1e-3 for d in out["designs"])
    assert any("y <= 5" in run for run in out["active_constraints"])
    _fill(path, y, 0.05)
    do_fit({"workbook": path})
    for n in (1, 2):
        out = _extend(path, n, constraints=["y <= 5 (confidence 0.95)", "t + 2*c <= 7"])
        assert all(y(d) < 5 and d["t"] + 2 * d["c"] <= 7 + TOL for d in out["designs"])
        _fill(path, y, 0.05)


@pytest.fixture
def bootstrap(tmp_path, monkeypatch):
    import importlib.util

    src = Path(__file__).resolve().parents[1] / "web" / "bootstrap.py"
    spec = importlib.util.spec_from_file_location("_web_bootstrap97", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "WORK_DIR", tmp_path)
    monkeypatch.setattr(module, "DESIGN_PATH", tmp_path / "design.xlsx")
    return module


def test_the_browser_app_takes_and_returns_constraints(bootstrap):
    text = "cost: A + 2*B <= 12.3456789; not together: A, B"
    spec = {
        "template": "linear",
        "factors": [{"name": n, "low": 0, "high": 10} for n in "AB"],
        "n": 6,
        "criterion": "determinant",
        "constraints": text,
    }
    out = json.loads(bootstrap.create_design(json.dumps(spec)))
    assert out["ok"], out
    assert all(min(d["A"], d["B"]) == 0 for d in out["designs"])
    back = json.loads(bootstrap.design_spec_from_workbook(str(bootstrap.DESIGN_PATH)))
    assert back["options"]["constraints"] == text


def _app(monkeypatch, path):
    import importlib.util

    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DISCOPT_DOE_WORKBOOK", str(path))
    app = importlib.util.find_spec("discopt.doe.gui.app").origin
    at = AppTest.from_file(str(app), default_timeout=60).run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_the_gui_shows_replaces_and_clears_constraints(monkeypatch, tmp_path):
    path = tmp_path / "g.xlsx"
    _new(path, "linear", AB, ["A + B <= 8"], n=5)
    _fill(path, lambda r: 1 + r["A"] + r["B"], 0.1)
    do_fit({"workbook": path})

    def step(new_text):
        at = _app(monkeypatch, path)
        box = next(t for t in at.text_area if (t.key or "").startswith("extend_constraints"))
        before = box.value
        if new_text is not None:
            box.set_value(new_text)
        at = next(b for b in at.button if b.key == "extend_btn").click().run()
        assert not at.exception and not at.error, [e.value for e in at.error]
        _fill(path, lambda r: 1 + r["A"] + r["B"], 0.1)
        return before, do_status({"workbook": path})["constraints"]

    assert step(None) == ("A + B <= 8", ["A + B <= 8"])
    assert step("A + B <= 5\nnot together: A, B")[1] == ["A + B <= 5", "not together: A, B"]
    assert step("") == ("A + B <= 5\nnot together: A, B", [])


def test_renaming_columns_renames_them_in_the_constraints(tmp_path):
    pytest.importorskip("streamlit")
    from discopt.doe.gui.app import _rename_columns

    path = tmp_path / "r.xlsx"
    _new(path, "linear", AB, ["A + exp(0.1*B) <= 9", "not together: A, B"], n=5)
    _rename_columns(str(path), input_renames={"A": "B", "B": "A"}, response_rename=None)
    assert do_status({"workbook": path})["constraints"] == [
        "B + exp(0.1*A) <= 9",
        "not together: B, A",
    ]


def test_a_lost_interaction_is_reported(tmp_path):
    out = _new(tmp_path / "q.xlsx", "response-surface-2d", AB, ["not together: A, B"], n=10)
    assert len(out["warnings"]) == 1 and "cannot estimate b12:" in out["warnings"][0]
    fine = _new(tmp_path / "l.xlsx", "linear", AB, ["not together: A, B"], n=6)
    assert not fine.get("warnings")

    from discopt.doe import NotTogether, linear_batch_design

    args = dict(
        parameter_names=["b0", "b1", "b2", "b11", "b22", "b12"],
        input_names=["A", "B"],
        design_bounds={"A": (0, 10), "B": (0, 10)},
    )
    with pytest.warns(UserWarning, match="cannot estimate b12:"):
        linear_batch_design("response-surface-2d", 8, constraints=[NotTogether("A", "B")], **args)


@pytest.mark.parametrize("command", ["extend", "optimize"])
def test_a_campaign_budget_counts_the_runs_in_the_workbook(tmp_path, command):
    if command == "optimize":
        pytest.importorskip("sklearn")
    path = tmp_path / "c.xlsx"
    budget = "A + B <= 60 (campaign)"
    template = "optimize" if command == "optimize" else "linear"
    _new(path, template, AB, [budget, "A absent or 4 <= A <= 10"], n=4)

    def total():
        return sum(r["A"] + r["B"] for r in Workbook.open(path).all_runs())

    first = total()
    assert first <= 60 + 1e-3
    _fill(path, lambda r: 1 + r["A"] + 2 * r["B"], 0.1)
    if command == "optimize":
        do_optimize(OptimizeParams(workbook=path, batch_size=3))
    else:
        _extend(path, 3)
    assert first < total() <= 60 + 1e-3
    assert not any(1e-6 < r["A"] < 4 - 1e-6 for r in Workbook.open(path).all_runs())
    # The workbook keeps the budget itself, and status says what is left of it.
    assert Workbook.open(path).constraints_spec()[0]["upper"] == 60
    assert "campaign" in do_status({"workbook": path})["constraints"][0]
