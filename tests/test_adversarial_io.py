"""Regression tests for workbook/CLI input handling found by adversarial testing.

Each test pins a case where a user-edited workbook or an unusual command line
used to give a silently wrong analysis, a confusing message or a traceback.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import openpyxl
import pytest
from discopt.doe.cli import (
    DoEError,
    NewParams,
    _parse_factor_pair,
    _parse_input_spec,
    _parse_levels_spec,
    add_subparser,
    do_anova,
    do_fit,
    do_new,
    do_status,
)
from discopt.doe.workbook import RESERVED_COLUMN_NAMES, Workbook

# ──────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────


def _cli(*argv: str) -> int:
    top = argparse.ArgumentParser()
    add_subparser(top.add_subparsers(dest="cmd"))
    args = top.parse_args(["doe", *argv])
    return args.doe_func(args)


def _linear(tmp_path: Path, name: str = "lin.xlsx") -> Path:
    path = tmp_path / name
    do_new(
        NewParams(
            output=path,
            n=6,
            inputs=[("x", 0.0, 10.0)],
            response_name="y",
            measurement_error=1.0,
            criterion="determinant",
            seed=0,
            n_starts=2,
            template="linear",
        )
    )
    return path


def _factorial(tmp_path: Path, name: str = "ff.xlsx") -> Path:
    path = tmp_path / name
    do_new(
        NewParams(
            output=path,
            n=1,
            inputs=[],
            response_name="y",
            measurement_error=1.0,
            criterion="determinant",
            seed=0,
            n_starts=1,
            template="factorial-2level",
            factor_pairs={"T": (300.0, 400.0), "P": (1.0, 2.0)},
            replicates=2,
        )
    )
    return path


def _edit(path: Path, fn) -> None:
    book = openpyxl.load_workbook(path)
    fn(book["runs"])
    book.save(path)


def _col(sheet, name: str) -> int:
    return [c.value for c in sheet[1]].index(name) + 1


def _fill(path: Path, column: str, values) -> None:
    def fn(ws):
        c = _col(ws, column)
        for i, v in enumerate(values, start=2):
            ws.cell(row=i, column=c).value = v

    _edit(path, fn)


def _x_values(path: Path) -> list[float]:
    return [float(r["x"]) for r in Workbook.open(path).all_runs()]


# ──────────────────────────────────────────────────────────────────
# 1. ANOVA factor cells are matched to the declared levels
# ──────────────────────────────────────────────────────────────────


YS = [10, 2, 4, 9, 5, 3, 1, 8]


def test_anova_text_number_is_the_declared_level(tmp_path) -> None:
    ok = _factorial(tmp_path, "ok.xlsx")
    _fill(ok, "y", YS)
    text = _factorial(tmp_path, "text.xlsx")
    _fill(text, "y", YS)
    first_t = Workbook.open(text).all_runs()[0]["T"]
    _edit(text, lambda ws: setattr(ws.cell(row=2, column=_col(ws, "T")), "value", str(first_t)))

    a, b = do_anova({"workbook": str(ok)}), do_anova({"workbook": str(text)})
    t_a = next(r for r in a["rows"] if r["source"] == "T")
    t_b = next(r for r in b["rows"] if r["source"] == "T")
    assert t_b["df"] == 1
    assert t_b["p"] == pytest.approx(t_a["p"])


def test_anova_refuses_a_value_that_is_not_a_level(tmp_path) -> None:
    path = _factorial(tmp_path)
    _fill(path, "y", YS)
    _edit(path, lambda ws: setattr(ws.cell(row=2, column=_col(ws, "T")), "value", 401))
    with pytest.raises(DoEError, match=r"run 1: 'T' is 401, which is not one of"):
        do_anova({"workbook": str(path)})


# ──────────────────────────────────────────────────────────────────
# 2. duplicate headers are refused
# ──────────────────────────────────────────────────────────────────


def test_duplicate_header_is_refused_on_open(tmp_path) -> None:
    path = _linear(tmp_path)
    _fill(path, "y", [21, 1, 19, 1.2, 20.5, 0.8])

    def add(ws):
        c = ws.max_column + 1
        ws.cell(row=1, column=c).value = "y"
        ws.cell(row=2, column=c).value = 100

    _edit(path, add)
    with pytest.raises(ValueError, match=r"duplicate column header.*'y' in columns D, "):
        Workbook.open(path)


# ──────────────────────────────────────────────────────────────────
# 3. reserved names
# ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", sorted(RESERVED_COLUMN_NAMES))
def test_reserved_response_names_are_refused(tmp_path, name) -> None:
    with pytest.raises(DoEError, match="reserved"):
        do_new(
            NewParams(
                output=tmp_path / "r.xlsx",
                n=1,
                inputs=[],
                response_name=name,
                measurement_error=1.0,
                criterion="determinant",
                seed=0,
                n_starts=1,
                template="factorial-2level",
                factor_pairs={"T": (300.0, 400.0), "P": (1.0, 2.0)},
            )
        )


@pytest.mark.parametrize("name", ["run_order", "replicate"])
def test_reserved_factor_names_are_refused(tmp_path, name) -> None:
    with pytest.raises(DoEError, match="reserved"):
        do_new(
            NewParams(
                output=tmp_path / "r.xlsx",
                n=1,
                inputs=[],
                response_name="y",
                measurement_error=1.0,
                criterion="determinant",
                seed=0,
                n_starts=1,
                template="factorial-2level",
                factor_pairs={"T": (300.0, 400.0), name: (1.0, 2.0)},
            )
        )


def test_workbook_create_refuses_reserved_response(tmp_path) -> None:
    from discopt.doe.workbook import InputSpec

    with pytest.raises(ValueError, match="reserved"):
        Workbook.create(
            tmp_path / "w.xlsx",
            template="linear",
            template_args={},
            input_specs=[InputSpec("x", 0.0, 1.0)],
            criterion="determinant",
            measurement_error=1.0,
            seed=0,
            response_name="run_order",
        )


def test_gui_rename_refuses_reserved_and_existing_names(tmp_path) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("streamlit")
    from discopt.doe.gui import app

    path = _factorial(tmp_path)
    for new in ("replicate", "run_order", "P"):
        with pytest.raises(ValueError):
            app._rename_columns(str(path), input_renames={"T": new}, response_rename=None)
    # A swap is fine.
    app._rename_columns(str(path), input_renames={"T": "P", "P": "T"}, response_rename=None)


def test_gui_rename_rewrites_generators(tmp_path) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("streamlit")
    from discopt.doe.gui import app

    path = tmp_path / "frac.xlsx"
    do_new(
        NewParams(
            output=path,
            n=1,
            inputs=[],
            response_name="y",
            measurement_error=1.0,
            criterion="determinant",
            seed=0,
            n_starts=1,
            template="fractional-factorial",
            factor_pairs={n: (0.0, 1.0) for n in "ABCD"},
            generators=["D=ABC"],
        )
    )
    app._rename_columns(str(path), input_renames={"A": "Temp"}, response_rename=None)
    assert Workbook.open(path).template_args()["generators"] == ["D=Temp*B*C"]


def test_gui_save_responses_keeps_runs_missing_from_the_frame(tmp_path) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("streamlit")
    from discopt.doe.gui import app

    path = _factorial(tmp_path)
    wb = Workbook.open(path)
    wb.record_responses({i: float(i) for i in range(1, 9)})
    wb.save()
    df = app._runs_df(str(path))
    df.loc[0, "y"] = 99.0
    assert app._save_responses(str(path), df.iloc[[0]], "y") == 1
    ys = [r["y"] for r in Workbook.open(path).all_runs()]
    assert ys == [99, 2, 3, 4, 5, 6, 7, 8]


# ──────────────────────────────────────────────────────────────────
# 4/5. invalid and unreadable responses
# ──────────────────────────────────────────────────────────────────

GOOD = [21, 1, 19, 1.2, 20.5, 0.8]


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", True])
def test_non_finite_or_boolean_response_is_refused(tmp_path, bad) -> None:
    path = _linear(tmp_path)
    _fill(path, "y", [*GOOD[:5], bad])
    with pytest.raises(ValueError, match=r"run 6 \('y'"):
        do_fit({"workbook": str(path)})
    with pytest.raises(ValueError, match=r"run 6 \('y'"):
        do_status({"workbook": str(path)})


@pytest.mark.parametrize("bad", ["n/a", "8,5"])
def test_unreadable_response_is_named_by_fit_and_status(tmp_path, bad) -> None:
    path = _linear(tmp_path)
    _fill(path, "y", [*GOOD[:5], bad])
    out = do_fit({"workbook": str(path)})
    assert out["n_observations"] == 5
    assert any("run 6" in w and repr(bad) in w for w in out["warnings"])
    st = do_status({"workbook": str(path)})
    assert any("run 6" in w for w in st["warnings"])


def test_non_numeric_input_names_run_and_column(tmp_path) -> None:
    path = _linear(tmp_path)
    _fill(path, "y", GOOD)
    _edit(path, lambda ws: setattr(ws.cell(row=7, column=_col(ws, "x")), "value", "zero"))
    with pytest.raises(DoEError, match=r"run 6 has 'zero' for input 'x'"):
        do_fit({"workbook": str(path)})


# ──────────────────────────────────────────────────────────────────
# 6. header whitespace / near misses
# ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("column", ["y", "x"])
def test_header_whitespace_is_ignored(tmp_path, column) -> None:
    path = _linear(tmp_path)
    _fill(path, "y", GOOD)
    _edit(path, lambda ws: setattr(ws.cell(row=1, column=_col(ws, column)), "value", column + " "))
    assert do_status({"workbook": str(path)})["n_completed"] == 6
    assert do_fit({"workbook": str(path)})["n_observations"] == 6


def test_missing_response_column_suggests_the_near_miss(tmp_path) -> None:
    path = _linear(tmp_path)
    _fill(path, "y", GOOD)
    _edit(path, lambda ws: setattr(ws.cell(row=1, column=_col(ws, "y")), "value", "Y1"))
    st = do_status({"workbook": str(path)})
    assert any("column 'y' not found" in w and "'Y1'" in w for w in st["warnings"])
    with pytest.raises(DoEError, match="column 'y' not found"):
        do_fit({"workbook": str(path)})


# ──────────────────────────────────────────────────────────────────
# 7. output path / unreadable files
# ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["out.csv", "noext"])
def test_new_refuses_a_non_xlsx_output(tmp_path, name) -> None:
    rc = _cli("new", "linear", "--input", "x:0:1", "-o", str(tmp_path / name))
    assert rc == 1
    assert not (tmp_path / name).exists()


@pytest.mark.parametrize("verb", ["status", "fit", "anova"])
def test_verbs_report_a_non_workbook_cleanly(tmp_path, verb, capsys) -> None:
    bogus = tmp_path / "w.csv"
    bogus.write_text("a,b\n1,2\n")
    assert _cli(verb, str(bogus), "--json") == 1
    out = json.loads(capsys.readouterr().out)
    assert "cannot open" in out["error"]


# ──────────────────────────────────────────────────────────────────
# 8. explicit zeros are honoured
# ──────────────────────────────────────────────────────────────────


def test_center_points_zero_is_honoured(tmp_path) -> None:
    path = tmp_path / "dsd.xlsx"
    assert (
        _cli(
            "new",
            "definitive-screening",
            *("--input", "a:0:1", "--input", "b:0:1", "--input", "c:0:1"),
            "--center-points",
            "0",
            "-o",
            str(path),
        )
        == 0
    )
    wb = Workbook.open(path)
    assert wb.template_args()["center_points"] == 0
    centers = [r for r in wb.all_runs() if all(float(r[n]) == 0.5 for n in "abc")]
    assert centers == []


def test_ccd_center_points_zero_is_refused_not_replaced(tmp_path) -> None:
    rc = _cli(
        "new",
        "central-composite",
        *("--input", "a:0:1", "--input", "b:0:1"),
        "--center-points",
        "0",
        "-o",
        str(tmp_path / "c.xlsx"),
    )
    assert rc == 1


def test_n_zero_is_refused_not_replaced(tmp_path) -> None:
    rc = _cli("new", "linear", "--input", "x:0:1", "--n", "0", "-o", str(tmp_path / "n.xlsx"))
    assert rc == 1


# ──────────────────────────────────────────────────────────────────
# 9. factor / level parsing
# ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("spec", ["x:-inf:1", "x:0:inf", "x:nan:1"])
def test_input_bounds_must_be_finite(spec) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_input_spec(spec)


@pytest.mark.parametrize("spec", ["x:nan:1", "x:0:inf", "x:1:0"])
def test_factor_pair_must_be_finite_and_ordered(spec) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_factor_pair(spec)


def test_factor_pair_keeps_string_levels() -> None:
    assert _parse_factor_pair("cat:A:B") == ("cat", "A", "B")
    assert _parse_factor_pair("lot:01:02") == ("lot", "01", "02")


@pytest.mark.parametrize("spec", ["trt:1,1,2", "trt:1,1.0,2", "trt:a,b,a"])
def test_duplicate_levels_are_refused(spec) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="more than once"):
        _parse_levels_spec(spec)


def test_leading_zero_codes_stay_text() -> None:
    assert _parse_levels_spec("lot:01,02,03") == ("lot", ["01", "02", "03"])
    assert _parse_levels_spec("t:0,0.5,1") == ("t", [0.0, 0.5, 1.0])


# ──────────────────────────────────────────────────────────────────
# 10. run_order collisions
# ──────────────────────────────────────────────────────────────────


def test_run_order_collision_with_a_blank_runs_default(tmp_path) -> None:
    path = _linear(tmp_path)
    _edit(path, lambda ws: setattr(ws.cell(row=7, column=_col(ws, "run_order")), "value", 3))
    with pytest.raises(ValueError, match="run 6 claims run_order 3, which is also run 3"):
        Workbook.open(path).run_order()


# ──────────────────────────────────────────────────────────────────
# 11. Latin-square blocks
# ──────────────────────────────────────────────────────────────────


def test_latin_square_blocks_keep_days_together() -> None:
    from discopt.doe import latin_square_design

    levels = {"trt": ["A", "B", "C"], "day": ["d1", "d2", "d3"], "op": ["x", "y", "z"]}
    design = latin_square_design(levels, replicates=2, seed=3, blocks=["replicate", "day"])
    seq = [(r["replicate"], r["day"]) for r in design.rows]
    # Each (replicate, day) block is one contiguous stretch of the run order.
    starts = [seq[i] for i in range(len(seq)) if i == 0 or seq[i] != seq[i - 1]]
    assert len(starts) == len(set(starts)) == 6
    assert [r["replicate"] for r in design.rows] == sorted(r["replicate"] for r in design.rows)
    assert [r["run_order"] for r in design.rows] == list(range(18))


def test_latin_square_default_order_is_unchanged() -> None:
    from discopt.doe import latin_square_design

    levels = {"trt": ["A", "B", "C"], "day": ["d1", "d2", "d3"], "op": ["x", "y", "z"]}
    a = latin_square_design(levels, seed=3)
    b = latin_square_design(levels, seed=3, blocks=None)
    assert a.rows == b.rows


def test_latin_square_unknown_block_is_refused() -> None:
    from discopt.doe import latin_square_design

    levels = {"trt": ["A", "B"], "day": ["d1", "d2"], "op": ["x", "y"]}
    with pytest.raises(ValueError, match="not factors"):
        latin_square_design(levels, blocks=["week"])


def test_cli_latin_block_option(tmp_path) -> None:
    path = tmp_path / "ls.xlsx"
    rc = _cli(
        "new",
        "latin-square",
        *("--levels", "trt:A,B,C", "--levels", "day:d1,d2,d3", "--levels", "op:x,y,z"),
        "--block",
        "day",
        "-o",
        str(path),
    )
    assert rc == 0
    days = [r["day"] for r in Workbook.open(path).all_runs()]
    assert len([i for i in range(len(days)) if i == 0 or days[i] != days[i - 1]]) == 3


# ──────────────────────────────────────────────────────────────────
# 12. small ones
# ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("seed", [2**53 + 1, 99999999999999999999])
def test_large_seed_round_trips(tmp_path, seed) -> None:
    path = tmp_path / "s.xlsx"
    rc = _cli(
        "new",
        "factorial-2level",
        *("--factor", "a:0:1", "--factor", "b:0:1"),
        "--seed",
        str(seed),
        "-o",
        str(path),
    )
    assert rc == 0
    assert Workbook.open(path).seed() == seed


@pytest.mark.parametrize(
    "kwargs",
    [
        {"components": ["a", "b"], "degree": 2.5},
        {"components": ["a", "b"], "degree": 2, "total": -1.0},
        {"components": ["a", "a"], "degree": 2},
    ],
)
def test_simplex_lattice_points_validates(kwargs) -> None:
    from discopt.doe.templates import simplex_lattice_points

    with pytest.raises(ValueError):
        simplex_lattice_points(**kwargs)


def test_unbalanced_note_is_printed_once(tmp_path) -> None:
    path = _factorial(tmp_path)
    _fill(path, "y", [*YS[:7], None])
    out = do_anova({"workbook": str(path)})
    assert out["summary"].lower().count("unbalanced") == 1


# ──────────────────────────────────────────────────────────────────
# is_center is the workbook's own column, not a factor name
# ──────────────────────────────────────────────────────────────────


def test_is_center_is_reserved_like_replicate() -> None:
    """It used to be absent from the reserved set that every other one is in.

    ``anova`` reads ``is_center`` as the centre-point flag, so a factor of that
    name is not a factor at all.
    """
    assert "is_center" in RESERVED_COLUMN_NAMES


def test_a_factor_named_is_center_is_refused(tmp_path) -> None:
    """It used to be accepted, and the flag then replaced the factor's settings.

    ``new factorial-2level --factor is_center:-1:1 --factor B:-1:1 --center-points 2``
    wrote a runs sheet whose ``is_center`` column held True and False -- the
    centre-point flag -- where it should have said -1 or +1. The design could not be
    run: one of its two factors had no settings, and every analysis then read those
    runs as centre points.
    """
    out = tmp_path / "w.xlsx"
    rc = _cli(
        "new",
        "factorial-2level",
        "--factor",
        "is_center:-1:1",
        "--factor",
        "B:-1:1",
        "--center-points",
        "2",
        "-o",
        str(out),
    )
    assert rc == 1
    assert not out.exists()


@pytest.mark.parametrize(
    "argv",
    [
        ("new", "linear", "--input", "is_center:0:10", "--input", "B:0:10", "--n", "4"),
        ("new", "latin-square", "--levels", "is_center:a,b,c", "--levels", "B:1,2,3"),
        ("new", "linear", "--input", "A:0:10", "--n", "2", "--response", "is_center"),
    ],
)
def test_is_center_is_refused_as_an_input_a_level_factor_and_a_response(tmp_path, argv) -> None:
    out = tmp_path / "w.xlsx"
    assert _cli(*argv, "-o", str(out)) == 1
    assert not out.exists()


def test_center_points_still_work_and_are_found_by_the_analysis(tmp_path) -> None:
    """The fix must not touch the real centre points, which are marked by value."""
    out = tmp_path / "w.xlsx"
    assert (
        _cli(
            "new",
            "factorial-2level",
            "--factor",
            "A:-1:1",
            "--factor",
            "B:-1:1",
            "--center-points",
            "2",
            "-o",
            str(out),
        )
        == 0
    )
    wb = openpyxl.load_workbook(out)
    ws = wb["runs"]
    header = [c.value for c in ws[1]]
    assert "is_center" not in header
    rows = [dict(zip(header, r)) for r in ws.iter_rows(min_row=2, values_only=True)]
    assert sum(1 for r in rows if r["A"] == 0 and r["B"] == 0) == 2


@pytest.mark.parametrize(
    "parse,spec",
    [
        (_parse_input_spec, " :0:10"),
        (_parse_input_spec, "\t:0:10"),
        (_parse_factor_pair, "  :-1:1"),
        (_parse_levels_spec, " :a,b,c"),
    ],
)
def test_a_name_of_only_whitespace_is_as_empty_as_the_empty_name(parse, spec) -> None:
    """An empty name was refused; a space was accepted, and the sheet then carried a
    column whose name the user cannot see."""
    with pytest.raises(argparse.ArgumentTypeError, match="is empty"):
        parse(spec)
