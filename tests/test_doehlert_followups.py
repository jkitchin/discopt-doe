"""Doehlert follow-ups on a workbook: ``shift`` and ``add-factor``.

Both write a *new* campaign workbook: the runs the new design shares with the
old one are copied over with their measurements (batch 1), and only the runs
still to do are left pending (batch 2). The source workbook is never touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

openpyxl = pytest.importorskip("openpyxl")

from discopt.doe.cli import (  # noqa: E402
    DoEError,
    DoehlertAddFactorParams,
    DoehlertShiftParams,
    NewParams,
    add_subparser,
    do_add_factor,
    do_fit,
    do_new,
    do_shift,
)
from discopt.doe.workbook import Workbook  # noqa: E402

HEX = [("T", 300.0, 400.0), ("P", 1.0, 5.0)]


def _new(path: Path, inputs=HEX, template="doehlert", **kw) -> Path:
    do_new(
        NewParams(
            output=path,
            n=8,
            inputs=list(inputs),
            response_name="y",
            measurement_error=1.0,
            criterion="determinant",
            seed=0,
            n_starts=1,
            template=template,
            **kw,
        )
    )
    return path


def _measure(path: Path, f) -> None:
    """Fill every pending run with ``f(row)``."""
    wb = Workbook.open(path)
    wb.record_responses({r["run_id"]: f(r) for r in wb.pending_runs()})
    wb.save()


def _peak(r) -> float:
    return 100.0 - (r["T"] - 420.0) ** 2 / 100.0 - (r["P"] - 3.0) ** 2


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _points(runs, names) -> set[tuple[float, ...]]:
    return {tuple(round(float(r[n]), 9) for n in names) for r in runs}


@pytest.fixture
def measured_hex(tmp_path) -> Path:
    path = _new(tmp_path / "a.xlsx", center_points=1)
    _measure(path, _peak)
    return path


# ─────────────────────────────── shift ───────────────────────────────


def test_shift_to_best_moves_onto_the_best_run_and_copies_measurements(
    measured_hex, tmp_path
) -> None:
    before = _digest(measured_hex)
    src = Workbook.open(measured_hex)
    src_runs = src.all_runs()
    best = max(src_runs, key=lambda r: r["y"])

    out = do_shift(
        DoehlertShiftParams(workbook=measured_hex, output=tmp_path / "b.xlsx", to_best="max")
    )

    assert _digest(measured_hex) == before  # source untouched
    assert out["best_run_id"] == best["run_id"]
    assert out["new_center"] == {"T": best["T"], "P": best["P"]}
    assert out["bounds"] == {"T": [350.0, 450.0], "P": [1.0, 5.0]}
    assert len(out["reused_run_ids"]) == 4 and out["reused_measured"] == 4
    assert len(out["new_run_ids"]) == 3

    wb = Workbook.open(out["workbook_path"])
    assert wb.template_name() == "doehlert"
    assert [(s.name, s.lb, s.ub) for s in wb.input_specs()] == [
        ("T", 350.0, 450.0),
        ("P", 1.0, 5.0),
    ]
    by_old = {r["run_id"]: r for r in src_runs}
    runs = {r["run_id"]: r for r in wb.all_runs()}
    for pair in out["reused"]:
        new, old = runs[pair["run_id"]], by_old[pair["previous_run_id"]]
        assert (new["T"], new["P"], new["y"]) == (old["T"], old["P"], old["y"])
        assert new["measured_at"] == old["measured_at"]
        assert new["batch"] == 1
    assert all(runs[i]["y"] is None and runs[i]["batch"] == 2 for i in out["new_run_ids"])
    # Together they are exactly a Doehlert design over the new region.
    assert _points(runs.values(), ["T", "P"]) == {
        (400.0, 3.0),
        (450.0, 3.0),
        (350.0, 3.0),
        (425.0, 5.0),
        (425.0, 1.0),
        (375.0, 5.0),
        (375.0, 1.0),
    }
    meta = wb.template_args()
    assert meta["operation"] == "shift"
    assert meta["previous_workbook"] == str(measured_hex)


def test_shifted_campaign_fits_the_quadratic_exactly(measured_hex, tmp_path) -> None:
    out = do_shift(
        DoehlertShiftParams(workbook=measured_hex, output=tmp_path / "b.xlsx", to_best="max")
    )
    path = Path(out["workbook_path"])
    _measure(path, _peak)
    fitted = do_fit({"workbook": str(path)})
    est = {p["name"]: p["estimate"] for p in fitted["parameters"]}
    # 100 - (T-420)^2/100 - (P-3)^2, expanded.
    assert est["b11"] == pytest.approx(-0.01, abs=1e-9)
    assert est["b22"] == pytest.approx(-1.0, abs=1e-9)
    assert est["b12"] == pytest.approx(0.0, abs=1e-9)
    assert est["b1"] == pytest.approx(8.4, abs=1e-7)


def test_shift_to_min_and_named_response(tmp_path) -> None:
    path = _new(tmp_path / "a.xlsx", center_points=1)
    _measure(path, lambda r: -_peak(r))
    out = do_shift(
        DoehlertShiftParams(workbook=path, output=tmp_path / "b.xlsx", to_best="min", response="y")
    )
    assert out["new_center"]["T"] == 400.0


def test_shift_with_an_explicit_centre(measured_hex, tmp_path) -> None:
    out = do_shift(
        DoehlertShiftParams(
            workbook=measured_hex,
            output=tmp_path / "b.xlsx",
            center={"T": 325.0, "P": 5.0},
            center_points=3,
        )
    )
    assert "best_run_id" not in out
    # One old run at the new centre plus two new replicates.
    wb = Workbook.open(out["workbook_path"])
    centre = [r for r in wb.all_runs() if (r["T"], r["P"]) == (325.0, 5.0)]
    assert len(centre) == 3
    assert sum(r["y"] is not None for r in centre) == 1


def test_shift_with_a_partial_centre_keeps_the_rest_at_the_current_centre(
    measured_hex, tmp_path, capsys
) -> None:
    out = do_shift(
        DoehlertShiftParams(workbook=measured_hex, output=tmp_path / "b.xlsx", center={"T": 400.0})
    )
    assert out["new_center"] == {"T": 400.0, "P": 3.0}
    assert out["center_defaulted"] == ["P"]
    # The same from the command line, on a three-factor design.
    path = _new(tmp_path / "c.xlsx", inputs=BOX3, center_points=1)
    args = ["shift", str(path), "-o", str(tmp_path / "c2.xlsx"), "--center", "T=400"]
    assert _cli(args) == 0
    printed = capsys.readouterr().out
    assert "T=400, P=3, F=1" in printed and "P, F kept at the current centre" in printed


def test_shift_can_be_chained_through_workbooks(measured_hex, tmp_path) -> None:
    b = do_shift(
        DoehlertShiftParams(workbook=measured_hex, output=tmp_path / "b.xlsx", to_best="max")
    )
    _measure(Path(b["workbook_path"]), _peak)
    c = do_shift(
        DoehlertShiftParams(
            workbook=Path(b["workbook_path"]),
            output=tmp_path / "c.xlsx",
            center={"T": 450.0, "P": 3.0},
        )
    )
    assert c["bounds"]["T"] == [400.0, 500.0]
    assert c["reused_measured"] == 4


def test_shift_keeps_bookkeeping_columns(tmp_path) -> None:
    path = _new(tmp_path / "a.xlsx", center_points=1, extra_columns=["operator"])
    wb = Workbook.open(path)
    ids = [r["run_id"] for r in wb.all_runs()]
    wb.record_responses({i: 1.0 for i in ids}, extra={i: {"operator": f"op{i}"} for i in ids})
    wb.save()
    out = do_shift(
        DoehlertShiftParams(
            workbook=path, output=tmp_path / "b.xlsx", center={"T": 400.0, "P": 3.0}
        )
    )
    new = Workbook.open(out["workbook_path"])
    runs = {r["run_id"]: r for r in new.all_runs()}
    old = {r["run_id"]: r for r in Workbook.open(path).all_runs()}
    for pair in out["reused"]:
        assert runs[pair["run_id"]]["operator"] == old[pair["previous_run_id"]]["operator"]
    assert all(runs[i]["operator"] is None for i in out["new_run_ids"])


def test_shift_warns_about_reused_runs_not_measured_yet(tmp_path) -> None:
    path = _new(tmp_path / "a.xlsx", center_points=1)
    out = do_shift(
        DoehlertShiftParams(
            workbook=path, output=tmp_path / "b.xlsx", center={"T": 400.0, "P": 3.0}
        )
    )
    assert out["reused_measured"] == 0
    assert any("not measured yet" in w for w in out["warnings"])
    assert any("beyond the old bounds" in w for w in out["warnings"])


def test_shift_enforces_limits(measured_hex, tmp_path) -> None:
    with pytest.raises(DoEError, match="T=450"):
        do_shift(
            DoehlertShiftParams(
                workbook=measured_hex,
                output=tmp_path / "b.xlsx",
                to_best="max",
                limits={"T": (300.0, 420.0)},
            )
        )
    assert not (tmp_path / "b.xlsx").exists()


@pytest.mark.parametrize(
    "kw, match",
    [
        ({}, "exactly one of"),
        ({"center": {"T": 400.0, "P": 3.0}, "to_best": "max"}, "exactly one of"),
        ({"center": {"T": 400.0, "P": 3.0, "Q": 1.0}}, "unknown factor"),
        ({"center": {"T": 390.0, "P": 3.0}}, "not a point of the design's lattice"),
        ({"center": {"T": 350.0, "P": 3.0}}, "nothing to shift"),
        ({"to_best": "max", "response": "nope"}, "unknown response"),
        # P defaults to the current centre (3), and (375, 3) is off the lattice.
        ({"center": {"T": 375.0}}, "not a point of the design's lattice"),
    ],
)
def test_shift_rejects_bad_requests(measured_hex, tmp_path, kw, match) -> None:
    with pytest.raises(DoEError, match=match):
        do_shift(DoehlertShiftParams(workbook=measured_hex, output=tmp_path / "b.xlsx", **kw))


def test_shift_refuses_when_the_best_run_is_the_centre(tmp_path) -> None:
    path = _new(tmp_path / "a.xlsx", center_points=1)
    _measure(path, lambda r: -((r["T"] - 350.0) ** 2) - (r["P"] - 3.0) ** 2)
    with pytest.raises(DoEError, match="is the centre"):
        do_shift(DoehlertShiftParams(workbook=path, output=tmp_path / "b.xlsx", to_best="max"))


def test_shift_refuses_unmeasured_to_best(tmp_path) -> None:
    path = _new(tmp_path / "a.xlsx")
    with pytest.raises(DoEError, match="no run has a measured"):
        do_shift(DoehlertShiftParams(workbook=path, output=tmp_path / "b.xlsx", to_best="max"))


def test_shift_refuses_other_designs_and_overwrites(measured_hex, tmp_path) -> None:
    bbd = _new(tmp_path / "bbd.xlsx", inputs=[*HEX, ("F", 0.0, 1.0)], template="box-behnken")
    with pytest.raises(DoEError, match="apply to Doehlert designs"):
        do_shift(DoehlertShiftParams(workbook=bbd, output=tmp_path / "x.xlsx", to_best="max"))
    with pytest.raises(DoEError, match="not over its source"):
        do_shift(DoehlertShiftParams(workbook=measured_hex, output=measured_hex, to_best="max"))
    (tmp_path / "taken.xlsx").write_bytes(b"")
    with pytest.raises(DoEError, match="already exists"):
        do_shift(
            DoehlertShiftParams(
                workbook=measured_hex, output=tmp_path / "taken.xlsx", to_best="max"
            )
        )


# ───────────────────────────── add-factor ─────────────────────────────


def test_add_factor_reuses_every_run_at_the_midpoint(measured_hex, tmp_path) -> None:
    before = _digest(measured_hex)
    out = do_add_factor(
        DoehlertAddFactorParams(
            workbook=measured_hex, output=tmp_path / "c.xlsx", factor=("F", 0.1, 2.0)
        )
    )
    assert _digest(measured_hex) == before
    assert out["reused_measured"] == len(out["reused_run_ids"]) == 7
    assert len(out["new_run_ids"]) == 6
    assert out["n_parameters"] == 10
    wb = Workbook.open(out["workbook_path"])
    assert [s.name for s in wb.input_specs()] == ["T", "P", "F"]
    runs = {r["run_id"]: r for r in wb.all_runs()}
    assert all(runs[i]["F"] == 1.05 for i in out["reused_run_ids"])
    assert {runs[i]["F"] for i in out["new_run_ids"]} == {0.1, 2.0}


def test_add_factor_campaign_fits_the_full_quadratic(measured_hex, tmp_path) -> None:
    def truth(r) -> float:
        return _peak(r) + 3.0 * r["F"] - 2.0 * r["F"] ** 2 + 0.01 * r["T"] * r["F"]

    # The old runs were measured at F = 1.05 under the same truth.
    src = Workbook.open(measured_hex)
    src.record_responses({r["run_id"]: truth({**r, "F": 1.05}) for r in src.all_runs()})
    src.save()
    out = do_add_factor(
        DoehlertAddFactorParams(
            workbook=measured_hex, output=tmp_path / "c.xlsx", factor=("F", 0.1, 2.0)
        )
    )
    path = Path(out["workbook_path"])
    _measure(path, truth)
    est = {p["name"]: p["estimate"] for p in do_fit({"workbook": str(path)})["parameters"]}
    assert est["b33"] == pytest.approx(-2.0, abs=1e-7)
    assert est["b13"] == pytest.approx(0.01, abs=1e-9)


def test_add_factor_then_shift(measured_hex, tmp_path) -> None:
    c = do_add_factor(
        DoehlertAddFactorParams(
            workbook=measured_hex, output=tmp_path / "c.xlsx", factor=("F", 0.0, 1.0)
        )
    )
    _measure(Path(c["workbook_path"]), lambda r: _peak(r) + r["F"])
    d = do_shift(
        DoehlertShiftParams(
            workbook=Path(c["workbook_path"]), output=tmp_path / "d.xlsx", to_best="max"
        )
    )
    assert d["reused_measured"] == 6  # 2k for k = 3
    assert len(d["new_run_ids"]) == 7


@pytest.mark.parametrize(
    "factor, match",
    [(("T", 0.0, 1.0), "already in the design"), (("y", 0.0, 1.0), "already a column")],
)
def test_add_factor_rejects_name_clashes(measured_hex, tmp_path, factor, match) -> None:
    with pytest.raises(DoEError, match=match):
        do_add_factor(
            DoehlertAddFactorParams(
                workbook=measured_hex, output=tmp_path / "c.xlsx", factor=factor
            )
        )


# ─────────────────────────────── argparse ───────────────────────────────


def _cli(argv: list[str]) -> int:
    top = argparse.ArgumentParser()
    add_subparser(top.add_subparsers(dest="cmd"))
    args = top.parse_args(["doe", *argv])
    return int(args.doe_func(args))


def test_cli_shift_and_add_factor(measured_hex, tmp_path, capsys) -> None:
    b, c = tmp_path / "b.xlsx", tmp_path / "c.xlsx"
    assert (
        _cli(
            [
                "shift",
                str(measured_hex),
                "-o",
                str(b),
                "--center",
                "T=400",
                "--center",
                "P=3",
                "--limit",
                "T:300:500",
                "--json",
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["operation"] == "shift" and len(out["new_run_ids"]) == 3

    assert _cli(["add-factor", str(b), "-o", str(c), "--input", "F:0:1", "--seed", "3"]) == 0
    text = capsys.readouterr().out
    assert "added factor:  F 0..1" in text
    assert "7 run(s) copied" in text


def test_cli_shift_requires_a_destination(measured_hex, tmp_path) -> None:
    with pytest.raises(SystemExit):
        _cli(["shift", str(measured_hex), "-o", str(tmp_path / "b.xlsx")])


def test_cli_shift_reports_errors(measured_hex, tmp_path, capsys) -> None:
    rc = _cli(
        [
            "shift",
            str(measured_hex),
            "-o",
            str(tmp_path / "b.xlsx"),
            "--center",
            "T=390",
            "--center",
            "P=3",
            "--json",
        ]
    )
    assert rc == 1
    assert "lattice" in json.loads(capsys.readouterr().out)["error"]


def test_measured_at_override_validates_run_ids(measured_hex) -> None:
    wb = Workbook.open(measured_hex)
    with pytest.raises(ValueError, match="no run"):
        wb.record_responses({}, measured_at={999: "2026-01-01T00:00:00"})


def test_fit_matrix_is_well_conditioned_after_shift(measured_hex, tmp_path) -> None:
    """The reused and new runs together support every quadratic coefficient."""
    out = do_shift(
        DoehlertShiftParams(workbook=measured_hex, output=tmp_path / "b.xlsx", to_best="max")
    )
    runs = Workbook.open(out["workbook_path"]).all_runs()
    x = np.array([[r["T"], r["P"]] for r in runs])
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    m = np.column_stack([np.ones(len(x)), x, x**2, x[:, 0] * x[:, 1]])
    assert np.linalg.matrix_rank(m) == 6


# ─────────────── review of #75: edge cases in the follow-ups ───────────────

BOX3 = [("T", 300.0, 400.0), ("P", 1.0, 5.0), ("F", 0.0, 2.0)]


def _set_cells(path: Path, fn) -> None:
    """Rewrite run rows in place: ``fn(row_dict) -> {column: value}``."""
    book = openpyxl.load_workbook(path)
    sheet = book["runs"]
    head = [c.value for c in sheet[1]]
    for row in sheet.iter_rows(min_row=2):
        vals = dict(zip(head, [c.value for c in row]))
        if vals.get("run_id") is None:
            continue
        for col, value in fn(vals).items():
            row[head.index(col)].value = value
    book.save(path)


def test_cli_rejects_a_non_finite_centre(measured_hex, tmp_path) -> None:
    with pytest.raises(DoEError, match="must be finite"):
        do_shift(
            DoehlertShiftParams(
                workbook=measured_hex,
                output=tmp_path / "x.xlsx",
                center={"T": float("nan"), "P": 3.0},
            )
        )
    assert not (tmp_path / "x.xlsx").exists()


def test_cli_rejects_non_finite_factor_values_in_the_source(measured_hex, tmp_path) -> None:
    _set_cells(measured_hex, lambda r: {"T": "nan"} if r["run_id"] == 2 else {})
    with pytest.raises(DoEError, match="run 2 of .*must be finite"):
        do_shift(
            DoehlertShiftParams(workbook=measured_hex, output=tmp_path / "x.xlsx", to_best="max")
        )


def test_add_factor_carries_every_measured_centre_replicate(tmp_path) -> None:
    path = _new(tmp_path / "a.xlsx", center_points=3)
    _measure(path, _peak)
    out = do_add_factor(
        DoehlertAddFactorParams(
            workbook=path, output=tmp_path / "c.xlsx", factor=("F", 0.0, 2.0), center_points=1
        )
    )
    assert out["reused_measured"] == len(out["reused_run_ids"]) == 9
    wb = Workbook.open(out["workbook_path"])
    assert len(wb.all_runs()) == 9 + 6
    assert wb.template_args()["center_points"] == 3


def test_shift_carries_every_old_centre_replicate_and_lists_the_rest(tmp_path) -> None:
    path = _new(tmp_path / "a.xlsx", center_points=3)
    _measure(path, _peak)
    out = do_shift(
        DoehlertShiftParams(
            workbook=path, output=tmp_path / "b.xlsx", center={"T": 400.0, "P": 3.0}
        )
    )
    assert out["reused_measured"] == 4 + 2  # 2k shared points + 2 extra old centre runs
    # The three old runs on the far side of the move are reported, not silently gone.
    assert len(out["left_out_run_ids"]) == 3
    src = {r["run_id"]: r for r in Workbook.open(path).all_runs()}
    assert all(src[i]["T"] < 350.0 for i in out["left_out_run_ids"])


def test_values_rounded_in_excel_still_count_as_done(tmp_path) -> None:
    """P typed as 1.67 instead of 1.6667 must not re-plan runs already made."""
    path = _new(tmp_path / "r.xlsx", inputs=BOX3, center_points=1)
    _set_cells(path, lambda r: {"P": round(r["P"], 2)})
    _measure(path, lambda r: _peak(r) + r["F"])
    out = do_shift(DoehlertShiftParams(workbook=path, output=tmp_path / "rr.xlsx", to_best="max"))
    assert out["reused_measured"] == 6  # 2k for k = 3
    assert len(out["new_run_ids"]) == 7
    # The centre typed as the sheet shows it snaps onto the lattice.
    typed = do_shift(
        DoehlertShiftParams(
            workbook=path,
            output=tmp_path / "rr2.xlsx",
            center={"T": 350.0, "P": 4.33, "F": 0.0},
        )
    )
    assert typed["new_center"]["P"] == pytest.approx(13.0 / 3.0)
    assert typed["reused_measured"] == 6
    # Reused runs keep the value as it was typed.
    reused = Workbook.open(typed["workbook_path"]).all_runs()[: typed["reused_measured"]]
    assert any(r["P"] == 4.33 for r in reused)


def test_printout_says_when_a_typed_centre_was_snapped(tmp_path, capsys) -> None:
    path = _new(tmp_path / "s.xlsx", inputs=BOX3, center_points=1)
    args = ["shift", str(path), "-o", str(tmp_path / "s2.xlsx")]
    centre = ["--center", "T=350", "--center", "P=4.33", "--center", "F=0"]
    assert _cli(args + centre) == 0
    assert "(as given, snapped from P=4.33)" in capsys.readouterr().out
    exact = ["--center", "T=400", "--center", "P=3", "--center", "F=1"]
    assert _cli(["shift", str(path), "-o", str(tmp_path / "s3.xlsx")] + exact) == 0
    assert "(as given)" in capsys.readouterr().out


def test_a_bad_source_cell_names_the_source_run_and_leaves_no_file(measured_hex, tmp_path) -> None:
    _set_cells(measured_hex, lambda r: {"y": "nan"} if (r["T"], r["P"]) == (375.0, 1.0) else {})
    bad_id = next(
        r["run_id"]
        for r in Workbook.open(measured_hex).all_runs()
        if (r["T"], r["P"]) == (375.0, 1.0)
    )
    out = tmp_path / "tt.xlsx"
    with pytest.raises(DoEError, match=rf"run {bad_id} of .*'nan', not a finite number"):
        do_shift(
            DoehlertShiftParams(workbook=measured_hex, output=out, center={"T": 400.0, "P": 3.0})
        )
    assert not out.exists()
    assert not list(tmp_path.glob(".*tmp*"))


def test_to_best_names_a_run_with_text_in_its_response(measured_hex, tmp_path) -> None:
    _set_cells(measured_hex, lambda r: {"y": "n/a"} if r["run_id"] == 3 else {})
    with pytest.raises(DoEError, match=r"run 3 of .*'n/a'"):
        do_shift(
            DoehlertShiftParams(workbook=measured_hex, output=tmp_path / "x.xlsx", to_best="max")
        )


def test_to_best_explains_a_best_run_added_off_the_lattice(measured_hex, tmp_path) -> None:
    wb = Workbook.open(measured_hex)
    (rid,) = wb.append_runs(2, [{"T": 391.0, "P": 3.3}])
    wb.record_responses({rid: 1e6})
    wb.save()
    with pytest.raises(
        DoEError,
        match=rf"best run \(#{rid}\) is not on the Doehlert lattice \(added by `extend`, or",
    ):
        do_shift(
            DoehlertShiftParams(workbook=measured_hex, output=tmp_path / "x.xlsx", to_best="max")
        )


def test_add_factor_warns_about_runs_off_the_lattice(measured_hex, tmp_path) -> None:
    wb = Workbook.open(measured_hex)
    (rid,) = wb.append_runs(2, [{"T": 391.0, "P": 3.3}])
    wb.save()
    out = do_add_factor(
        DoehlertAddFactorParams(
            workbook=measured_hex, output=tmp_path / "c.xlsx", factor=("F", 0, 1)
        )
    )
    assert out["left_out_run_ids"] == [rid]
    assert any("not on the Doehlert lattice" in w for w in out["warnings"])


def test_an_existing_output_survives_a_failed_overwrite(measured_hex, tmp_path) -> None:
    out = tmp_path / "keep.xlsx"
    out.write_bytes(b"precious")
    # (375, 5) is shared by the old design and the one centred on (400, 3).
    _set_cells(measured_hex, lambda r: {"y": "oops"} if (r["T"], r["P"]) == (375.0, 5.0) else {})
    with pytest.raises(DoEError, match="'oops', not a finite number"):
        do_shift(
            DoehlertShiftParams(
                workbook=measured_hex, output=out, center={"T": 400.0, "P": 3.0}, force=True
            )
        )
    assert out.read_bytes() == b"precious"
