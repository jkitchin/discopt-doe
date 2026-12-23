"""Rules on a batch in the workbook, on the command line and in the sequential loop."""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
import pytest

openpyxl = pytest.importorskip("openpyxl")

from discopt.doe.cli import (  # noqa: E402
    DoEError,
    ExtendParams,
    NewParams,
    add_subparser,
    do_anova,
    do_extend,
    do_fit,
    do_new,
    do_optimize,
    do_status,
)
from discopt.doe.setups import grouped_information  # noqa: E402
from discopt.doe.workbook import Workbook  # noqa: E402

TX = [("T", 0.0, 10.0), ("x", -1.0, 1.0)]
HARD = "T hard to change: 4 setups, variance ratio 2"
EXPRESSION = {
    "expression": "b0 + b1*T + b2*x",
    "param_initial_guess": {"b0": 1.0, "b1": 1.0, "b2": 1.0},
}


def _new(path, template="linear", constraints=(HARD,), n=8, inputs=TX, **kw):
    kw.setdefault("measurement_error", 0.1)
    return do_new(
        NewParams(
            output=path,
            n=n,
            inputs=list(inputs),
            response_name="y",
            criterion="determinant",
            seed=0,
            n_starts=2,
            template=template,
            constraints=list(constraints),
            **kw,
        )
    )


def _fill(path, setup_sd=0.0, run_sd=0.1, seed=3):
    """Responses whose setups share an error."""
    wb = Workbook.open(path)
    rng = np.random.default_rng(seed)
    runs = wb.pending_runs()
    shift: dict = {}
    values = {}
    for r, s in zip(runs, wb.run_setups(runs) or range(len(runs))):
        shift.setdefault(s, rng.normal(0, setup_sd) if setup_sd else 0.0)
        y = 1 + 0.5 * float(r["T"]) + 2 * float(r["x"])
        values[int(r["run_id"])] = y + shift[s] + rng.normal(0, run_sd)
    wb.record_responses(values)
    wb.save()


def _cli(*argv: str) -> int:
    top = argparse.ArgumentParser()
    add_subparser(top.add_subparsers(dest="cmd"))
    args = top.parse_args(["doe", *argv])
    return args.doe_func(args) or 0


def _setups_hold(path, batch=1, at_most=4):
    """Runs of one setup have one T, and setups follow one another."""
    wb = Workbook.open(path)
    rows = [r for r in wb.all_runs() if r["batch"] == batch]
    setups = wb.run_setups(rows)
    assert len(set(setups)) <= at_most
    assert setups == sorted(setups)
    for s in set(setups):
        ts = [float(r["T"]) for r, k in zip(rows, setups) if k == s]
        assert np.ptp(ts) < 1e-6
    return setups


@pytest.mark.parametrize("template", ["linear", "symbolic"])
def test_new_fit_and_extend_with_a_hard_to_change_factor(tmp_path, template):
    path = tmp_path / "w.xlsx"
    extra = EXPRESSION if template == "symbolic" else {}
    out = _new(path, template, **extra)
    first = _setups_hold(path)
    assert out["setups"] == [int(s) for s in first]

    _fill(path, setup_sd=0.5)
    fit = do_fit({"workbook": path})
    # Four setups and a slope between them leave two degrees of freedom: too few.
    assert fit["setups"]["setup_ratio_source"] == "assumed"
    assert fit["setups"]["setup_ratio"] == 2.0

    # The stored information is that of runs which share an error.
    wb = Workbook.open(path)
    done = wb.completed_runs()
    X = np.array([[1.0, r["T"], r["x"]] for r in done])
    fim, names = wb.read_fim()
    np.testing.assert_allclose(fim, grouped_information(X / 0.1, wb.run_setups(done), 2.0))
    # A quantity between setups is known less well than independent runs would say.
    alone = np.linalg.inv(X.T @ X / 0.01)
    assert np.linalg.inv(fim)[0, 0] > 1.5 * alone[0, 0]

    more = do_extend(ExtendParams(workbook=path, n=4, n_starts=2))
    second = _setups_hold(path, batch=2)
    assert not set(first) & set(second)  # a new batch starts new setups
    assert more["setups"] == [int(s) for s in second]


def test_the_ratio_is_estimated_when_the_setups_allow(tmp_path):
    path = tmp_path / "w.xlsx"
    _new(path, constraints=["T hard to change: 8 setups"], n=24)
    _fill(path, setup_sd=1.0)
    fit = do_fit({"workbook": path})
    assert fit["setups"]["setup_ratio_source"] == "estimated"
    ratio = fit["setups"]["setup_ratio"]
    assert ratio > 10  # the truth is 100
    assert Workbook.open(path).setup_ratio() == pytest.approx(ratio)
    assert any("variance_ratio" in w for w in fit["warnings"])

    # The factor within setups is known far better than the one between them, and
    # its interval rests on more degrees of freedom.
    width = {
        c["name"]: (c["ci_upper_95"] - c["ci_lower_95"]) / c["std_error"]
        for c in fit["coefficients"]
    }
    assert width["b1"] > 1.05 * width["b2"]
    by_name = {p["name"]: p for p in fit["parameters"]}
    for c in fit["coefficients"]:
        assert by_name[c["name"]]["ci_lower_95"] == pytest.approx(c["ci_lower_95"])
    assert "f_statistic" not in fit["summary"] or not np.isfinite(
        fit["summary"].get("f_statistic") or np.nan
    )

    anova = do_anova({"workbook": path})
    p = {r.get("term"): r["p"] for r in anova["rows"]}
    ps = {c["name"]: c["p_value"] for c in fit["coefficients"]}
    assert p["b1"] == pytest.approx(ps["b1"], rel=1e-6)
    assert "share an error" in anova["summary"]


def test_the_ratio_can_be_given(tmp_path, capsys):
    path = tmp_path / "w.xlsx"
    _new(path)
    _fill(path)
    assert _cli("fit", str(path), "--setup-ratio", "0", "--json") == 0
    fit = json.loads(capsys.readouterr().out)
    assert fit["setups"]["setup_ratio_source"] == "given"
    wb = Workbook.open(path)
    X = np.array([[1.0, r["T"], r["x"]] for r in wb.completed_runs()])
    np.testing.assert_allclose(wb.read_fim()[0], X.T @ X / 0.01)  # ordinary least squares
    assert _cli("fit", str(path), "--setup-ratio", "assumed") == 0
    assert "variance ratio 2, assumed" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        _cli("fit", str(path), "--setup-ratio", "-1")


def test_the_setup_column_can_be_edited(tmp_path):
    path = tmp_path / "w.xlsx"
    _new(path)
    wb = Workbook.open(path)
    sheet = wb._wb["runs"]
    col = [c.value for c in sheet[1]].index("setup") + 1
    sheet.cell(row=2, column=col).value = "redone"
    sheet.cell(row=3, column=col).value = None
    wb.save()
    wb = Workbook.open(path)
    labels = wb.run_setups(wb.all_runs())
    assert labels[0] == "redone"
    assert labels[1] == ("run", 2)  # blank: a setup of its own


@pytest.mark.parametrize("kind", ["input", "extra"])
def test_a_column_named_setup_is_refused(tmp_path, kind):
    path = tmp_path / "w.xlsx"
    kw = (
        {"inputs": [*TX[:1], ("setup", -1.0, 1.0)]}
        if kind == "input"
        else {"extra_columns": ["setup"]}
    )
    with pytest.raises(DoEError, match="setup"):
        _new(path, **kw)
    assert not path.exists()
    # Without a hard-to-change factor the name is free.
    _new(path, constraints=["T <= 9"], **kw)
    assert Workbook.open(path).run_setups([]) is None


def test_order_required_and_replicated_runs(tmp_path):
    path = tmp_path / "w.xlsx"
    _new(
        path,
        constraints=["T changes by at most 4", "include 2 runs at T = 5, x = 0"],
        n=8,
    )
    rows = Workbook.open(path).all_runs()
    T = np.array([float(r["T"]) for r in rows])
    assert np.abs(np.diff(T)).max() <= 4 + 1e-6
    centers = [r for r in rows if abs(r["T"] - 5) < 1e-6 and abs(r["x"]) < 1e-6]
    assert len(centers) >= 2


def test_at_most_a_few_recipes_with_a_symbolic_model(tmp_path):
    path = tmp_path / "w.xlsx"
    _new(path, "symbolic", constraints=["at most 3 distinct recipes"], **EXPRESSION)
    rows = Workbook.open(path).all_runs()
    recipes = Counter((round(r["T"], 5), round(r["x"], 5)) for r in rows)
    assert len(recipes) == 3


def test_the_command_line_prints_the_setups(tmp_path, capsys):
    path = tmp_path / "w.xlsx"
    args = ["linear", "--input", "T:0:10", "--input", "x:-1:1", "-o", str(path), "--n", "6"]
    assert _cli("new", *args, "--constraint", "T hard to change: 3 setups") == 0
    text = capsys.readouterr().out
    assert "setup 1: 1" in text and "hard to change" in text


def test_optimize_refuses_a_batch_rule(tmp_path):
    from discopt.doe.cli import OptimizeParams

    path = tmp_path / "w.xlsx"
    with pytest.raises((DoEError, ValueError), match="hard to change|batch"):
        _new(path, "optimize", measurement_error=0.0)
    _new(path, "optimize", constraints=["T <= 9"], measurement_error=0.0)
    _fill(path)
    with pytest.raises((DoEError, ValueError), match="hard to change|batch"):
        do_optimize(OptimizeParams(workbook=path, batch_size=2, constraints=[HARD]))


def test_text_with_several_rules_is_split_between_them():
    from discopt.doe.cli import constraints_from_text

    text = "T hard to change: 4 setups, variance ratio 2; T <= 9; include 2 runs at T = 5, x = 0"
    parts = constraints_from_text(text)
    assert len(parts) == 3
    assert constraints_from_text("; ".join(str(p) for p in parts)) == parts


def _done(path):
    return [int(r["run_id"]) for r in Workbook.open(path).completed_runs()]


def test_failed_runs_in_the_workbook(tmp_path, capsys):
    pytest.importorskip("sklearn")
    path = tmp_path / "w.xlsx"
    _new(path, constraints=(), n=8)
    rows = {int(r["run_id"]): r for r in Workbook.open(path).all_runs()}
    hot = [i for i, r in rows.items() if r["T"] > 5]
    assert hot and len(hot) < 8
    wb = Workbook.open(path)
    wb.record_responses({i: 1 + 0.5 * r["T"] + 2 * r["x"] for i, r in rows.items() if i not in hot})
    # A few runs in the middle keep the fit possible once every hot run failed.
    wb.append_runs(2, [{"T": 2.0, "x": 0.5}, {"T": 4.0, "x": -0.5}])
    wb.save()
    wb = Workbook.open(path)
    wb.record_responses({9: 3.1, 10: 1.9})
    wb.save()
    assert _cli("fit", str(path)) == 0
    capsys.readouterr()
    assert _cli("extend", str(path), "--n", "2", "--failed", *map(str, hot), "--json") == 0
    out = json.loads(capsys.readouterr().out)
    assert all(d["T"] < 9.6 for d in out["designs"])
    status = do_status({"workbook": path})
    assert status["failed_runs"] == hot
    assert not set(hot) & set(_done(path))
    assert status["n_pending"] == 2  # only the new ones wait for a result
    assert _cli("status", str(path)) == 0
    assert "(left out)" in capsys.readouterr().out
    more = do_extend(ExtendParams(workbook=path, n=1, n_starts=2, not_failed=hot))
    assert do_status({"workbook": path})["failed_runs"] == []
    assert len(more["designs"]) == 1


def test_failed_runs_must_exist(tmp_path):
    path = tmp_path / "w.xlsx"
    _new(path, constraints=())
    _fill(path)
    do_fit({"workbook": path})
    with pytest.raises(DoEError, match="99"):
        do_extend(ExtendParams(workbook=path, n=1, n_starts=2, failed=[99]))
    with pytest.raises(DoEError, match="as failed and as not failed"):
        do_extend(ExtendParams(workbook=path, n=1, n_starts=2, failed=[1], not_failed=[1]))


def test_optimize_learns_from_failed_runs(tmp_path):
    pytest.importorskip("sklearn")
    from discopt.doe.cli import OptimizeParams

    path = tmp_path / "o.xlsx"
    _new(path, "optimize", constraints=(), n=10, measurement_error=0.0)
    wb = Workbook.open(path)
    rows = {int(r["run_id"]): r for r in wb.all_runs()}
    hot = [i for i, r in rows.items() if r["T"] > 6]
    wb.record_responses({i: float(r["T"]) for i, r in rows.items() if i not in hot})
    wb.save()
    out = do_optimize(OptimizeParams(workbook=path, n_candidates=128, batch_size=1, failed=hot))
    # T is maximized, and the best place that is not known to fail lies below the failures.
    assert out["next_designs"][0]["T"] < 8
    assert do_status({"workbook": path})["failed_runs"] == hot


def test_sequential_rounds_keep_setups_and_refit_with_them():
    from discopt.doe import HardToChange, sequential_doe, symbolic_experiment
    from discopt.doe.symbolic import SymbolicModel

    model = SymbolicModel("b0 + b1*T + b2*x", ("b0", "b1", "b2"), ("T", "x"), measurement_error=0.1)
    exp = symbolic_experiment(model, input_bounds={"T": (0, 10), "x": (-1, 1)})
    rng = np.random.default_rng(0)

    def measure(d):
        return {"y": 1 + 0.5 * d["T"] + 2 * d["x"] + rng.normal(0, 0.1)}

    start = [
        {"T": t, "x": x, "setup": s} for s, t in enumerate((0.0, 5.0, 10.0)) for x in (-1.0, 1.0)
    ]
    initial = [{**r, **measure(r)} for r in start]
    common = dict(
        initial_data=None,
        initial_guess={"b0": 1.0, "b1": 0.5, "b2": 2.0},
        design_bounds={"T": (0.0, 10.0), "x": (-1.0, 1.0)},
        experiments_per_round=4,
        n_rounds=3,
        run_experiment=measure,
        constraints=[HardToChange("T", setups=2, variance_ratio=3.0)],
    )
    history = sequential_doe(exp, initial_runs=initial, **common)
    first, last = history[0].estimation, history[-1].estimation
    assert first.setup_ratio.source == "assumed" and first.setup_ratio.value == 3.0
    assert last.setup_ratio.source == "estimated"  # seven setups by then
    for h in history:
        ts = {}
        for s, d in zip(h.design.setups, h.design.designs):
            ts.setdefault(s, []).append(d["T"])
        assert len(ts) <= 2 and all(np.ptp(v) < 1e-6 for v in ts.values())
    with pytest.raises(ValueError, match="initial_runs"):
        sequential_doe(exp, **{**common, "initial_data": {"y": 1.0}})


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


def test_a_module_experiment_with_setups(tmp_path, monkeypatch):
    pytest.importorskip("jax")
    (tmp_path / "decay100.py").write_text(_MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    path = tmp_path / "m.xlsx"
    guess = {"a": 2.0, "k": 0.4}
    do_new(
        NewParams(
            output=path,
            n=6,
            inputs=[("t", 0.0, 10.0), ("c", 0.0, 4.0)],
            response_name="y",
            measurement_error=1.0,
            criterion="determinant",
            seed=0,
            n_starts=2,
            module_callable="decay100:Decay",
            param_initial_guess=guess,
            constraints=["t hard to change: 3 setups"],
        )
    )
    wb = Workbook.open(path)
    runs = wb.pending_runs()
    rng = np.random.default_rng(0)
    wb.record_responses(
        {
            int(r["run_id"]): 2.0 * (1 + r["c"]) * np.exp(-0.4 * r["t"]) + rng.normal(0, 0.05)
            for r in runs
        }
    )
    wb.save()

    def information(theta):
        decay = np.array([np.exp(-theta["k"] * r["t"]) * (1 + r["c"]) for r in runs])
        t = np.array([r["t"] for r in runs])
        J = np.column_stack([decay, -theta["a"] * t * decay]) / 0.05
        return grouped_information(J, wb.run_setups(runs), 1.0)

    # Before a fit the prior comes from the runs themselves, at the starting values.
    from discopt.doe.cli import _cumulative_fim_from_completed

    experiment, names = wb.rebuild_experiment()
    done = Workbook.open(path)
    fim = _cumulative_fim_from_completed(
        experiment, names, done.completed_runs(), ["t", "c"], guess, ridge=False, wb=done
    )
    order = [names.index("a"), names.index("k")]
    np.testing.assert_allclose(fim[np.ix_(order, order)], information(guess), rtol=1e-6)

    fit = do_fit({"workbook": path})
    assert fit["setups"]["setup_ratio_source"] == "assumed"
    theta = {p["name"]: p["estimate"] for p in fit["parameters"]}
    fim, names = Workbook.open(path).read_fim()
    order = [names.index("a"), names.index("k")]
    np.testing.assert_allclose(fim[np.ix_(order, order)], information(theta), rtol=1e-6)
    out = do_extend(ExtendParams(workbook=path, n=1, n_starts=2))
    assert out["setups"] == [4]


def test_cells_of_a_failed_run_are_not_checked(tmp_path):
    path = tmp_path / "w.xlsx"
    _new(path, constraints=())
    _fill(path)
    wb = Workbook.open(path)
    column = [c.value for c in wb._wb["runs"][1]].index(wb.response_name()) + 1
    wb._wb["runs"].cell(row=2, column=column).value = "nan"
    with pytest.raises(ValueError, match="not a finite number"):
        wb.completed_runs()
    first = int(wb.all_runs()[0]["run_id"])
    wb.set_failed_runs([first])
    assert first not in [int(r["run_id"]) for r in wb.completed_runs() + wb.pending_runs()]
    assert wb.unreadable_responses() == []
