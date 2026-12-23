"""The ``discopt doe plate`` verbs.

Mostly through the pure ``do_plate_*`` functions, the contract a GUI would bind to,
with the argparse layer and the chain from ``optimize`` to a plate exercised once
end to end.
"""

from __future__ import annotations

import argparse
import csv
import json

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.smoke

openpyxl = pytest.importorskip("openpyxl")

from discopt.doe.cli import (  # noqa: E402
    DoEError,
    PlateAnalyzeParams,
    PlateCurvesParams,
    PlateLayoutParams,
    PlateWorklistParams,
    add_subparser,
    do_plate_analyze,
    do_plate_curves,
    do_plate_layout,
    do_plate_worklist,
)
from discopt.doe.plate import PlateLayout  # noqa: E402
from discopt.doe.workbook import InputSpec, Workbook  # noqa: E402


def _runs_csv(path: Path, rows=("A", "B", "C", "D")) -> Path:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["compound", "dose"])
        for c in rows:
            for d in (1, 10):
                w.writerow([c, d])
    return path


def _campaign(path: Path, n: int = 8) -> Path:
    """An optimize workbook with completed runs and a pending batch."""
    Workbook.create(
        path,
        template="optimize",
        template_args={"criterion": "maximize", "surrogate": "gp"},
        input_specs=[InputSpec("T", 20.0, 60.0), InputSpec("conc", 0.1, 10.0)],
        criterion="custom",
        measurement_error=0.5,
        seed=0,
        response_name="y",
    )
    wb = Workbook.open(path)
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(20, 60, n), rng.uniform(0.1, 10, n)])
    ids = wb.append_runs(0, [{"T": float(a), "conc": float(b)} for a, b in X])
    wb.record_responses({i: float(90 - 0.05 * (a - 45) ** 2) for i, (a, _) in zip(ids, X)})
    wb.append_runs(1, [{"T": 40.0 + i, "conc": 5.0} for i in range(6)])
    wb.save()
    return path


def _readings(layout: PlateLayout, path: Path, response=None, gradient: float = 0.0) -> Path:
    """A reader-style export: one plate-shaped table per plate, with a row gradient."""
    rng = np.random.default_rng(1)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        for p in range(layout.n_plates):
            grid = [[""] * layout.shape[1] for _ in range(layout.shape[0])]
            for r in layout.rows:
                pp, i, j = layout._index(r)
                if pp != p:
                    continue
                base = 100.0 if response is None else response(r)
                grid[i][j] = round(base + gradient * i + rng.normal(0, 0.5), 3)
            w.writerow([f"signal {p + 1}", *range(1, layout.shape[1] + 1)])
            for i, row in enumerate(grid):
                w.writerow([chr(65 + i), *row])
            w.writerow([])
    return path


# ──────────────────────────────────────────────────────────────────
# layout
# ──────────────────────────────────────────────────────────────────


def test_layout_from_csv_writes_a_layout_that_loads_back(tmp_path):
    out = do_plate_layout(
        PlateLayoutParams(
            runs=_runs_csv(tmp_path / "runs.csv"),
            replicates=4,
            controls=["blank:8", "ref:4"],
            seed=0,
        )
    )
    assert out["n_plates"] == 1
    assert out["n_wells"] == 8 * 4 + 12
    assert out["n_conditions"] == 8
    assert sorted(out["controls"]) == ["blank", "ref"]
    path = Path(out["written"]["layout"])
    assert path == tmp_path / "runs.plate.json"
    layout = PlateLayout.load(path)
    assert len(layout) == out["n_wells"]
    assert {r["compound"] for r in layout.rows if r["role"] == "sample"} == set("ABCD")


def test_layout_defaults_to_the_workbooks_pending_runs(tmp_path):
    out = do_plate_layout(PlateLayoutParams(runs=_campaign(tmp_path / "c.xlsx"), seed=0))
    assert out["n_wells"] == 6  # the pending batch, not the 8 completed runs
    assert set(out["factors"]) == {"T", "conc"}
    rows = PlateLayout.load(Path(out["written"]["layout"])).rows
    assert all("y" not in r and "run_id" not in r for r in rows)


def test_layout_can_take_the_completed_runs_instead(tmp_path):
    out = do_plate_layout(
        PlateLayoutParams(runs=_campaign(tmp_path / "c.xlsx"), which="completed", seed=0)
    )
    assert out["n_wells"] == 8


def test_layout_writes_the_csv_files_it_is_asked_for(tmp_path):
    out = do_plate_layout(
        PlateLayoutParams(
            runs=_runs_csv(tmp_path / "runs.csv"),
            replicates=2,
            csv_path=tmp_path / "wells.csv",
            plate_csv=tmp_path / "map.csv",
            plate_csv_columns=["condition", "dose"],
            seed=0,
        )
    )
    assert set(out["written"]) == {"layout", "csv", "plate_csv"}
    wells = list(csv.DictReader((tmp_path / "wells.csv").open()))
    assert len(wells) == 16
    assert {"plate", "well", "row", "column", "condition", "compound", "dose"} <= set(wells[0])
    assert (tmp_path / "map.csv").read_text().count("condition") == 1


def test_layout_map_names_the_controls_and_marks_empty_wells(tmp_path):
    out = do_plate_layout(
        PlateLayoutParams(
            runs=_runs_csv(tmp_path / "runs.csv"),
            replicates=2,
            controls=["blank:4"],
            exclude=["edge"],
            show="dose",
            seed=0,
        )
    )
    cells = out["map"].split("\n", 1)[1].split()
    assert "blank" in cells  # a control is named, not shown as empty
    assert cells.count(".") >= 36  # the excluded ring of a 96-well plate
    assert "10" in cells and out["map_column"] == "dose"


def test_layout_falls_back_to_condition_for_a_column_that_is_not_there(tmp_path):
    out = do_plate_layout(
        PlateLayoutParams(runs=_runs_csv(tmp_path / "runs.csv"), show="not_a_column", seed=0)
    )
    assert out["map_column"] == "condition"


def test_layout_spreads_a_plate_level_factor_over_plates(tmp_path):
    path = tmp_path / "runs.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["temp", "dose"])
        for t in (30, 37):
            for d in range(1, 9):
                w.writerow([t, d])
    out = do_plate_layout(
        PlateLayoutParams(runs=path, replicates=6, plate_by=["temp"], n_plates=4, seed=0)
    )
    assert out["n_plates"] == 4
    assert out["plate_by"] == ["temp"]
    layout = PlateLayout.load(Path(out["written"]["layout"]))
    per_plate = {}
    for r in layout.rows:
        per_plate.setdefault(r["plate"], set()).add(r["temp"])
    assert all(len(v) == 1 for v in per_plate.values())
    assert len(per_plate) == 4


@pytest.mark.parametrize(
    "params, message",
    [
        (dict(runs=Path("nope.csv")), "no such file"),
        (dict(which="sideways"), "'pending', 'completed' or 'all'"),
        (dict(controls=["blank"]), "NAME:COUNT"),
        (dict(wells=100), "wells must be one of"),
        (dict(replicates=0), "replicates must be >= 1"),
        (dict(plate_csv="x.csv", plate_csv_columns=["nope"]), "cannot write"),
    ],
)
def test_layout_refuses_bad_inputs(tmp_path, params, message):
    runs = _runs_csv(tmp_path / "runs.csv")
    if "plate_csv" in params:
        params["plate_csv"] = tmp_path / "x.csv"
    with pytest.raises(DoEError, match=message):
        do_plate_layout(PlateLayoutParams(**{"runs": runs, "seed": 0, **params}))


def test_layout_says_what_to_do_when_a_workbook_has_no_pending_runs(tmp_path):
    path = tmp_path / "c.xlsx"
    _campaign(path)
    wb = Workbook.open(path)
    wb.record_responses({rid: 1.0 for rid in [r["run_id"] for r in wb.pending_runs()]})
    wb.save()
    with pytest.raises(DoEError, match="discopt doe optimize"):
        do_plate_layout(PlateLayoutParams(runs=path, seed=0))


def test_layout_is_reproducible(tmp_path):
    a = do_plate_layout(
        PlateLayoutParams(runs=_runs_csv(tmp_path / "runs.csv"), replicates=3, seed=7)
    )
    b = do_plate_layout(
        PlateLayoutParams(
            runs=tmp_path / "runs.csv", replicates=3, seed=7, output=tmp_path / "b.json"
        )
    )
    assert a["rows"] == b["rows"]


# ──────────────────────────────────────────────────────────────────
# worklist
# ──────────────────────────────────────────────────────────────────


def _layout_file(tmp_path, **kwargs) -> Path:
    out = do_plate_layout(
        PlateLayoutParams(runs=_runs_csv(tmp_path / "runs.csv"), seed=0, **kwargs)
    )
    return Path(out["written"]["layout"])


def test_worklist_turns_concentrations_into_volumes(tmp_path):
    out = do_plate_worklist(
        PlateWorklistParams(
            layout=_layout_file(tmp_path, replicates=2, controls=["dmso:4"]),
            stocks=["dose=20"],
            fill="buffer",
            total=200.0,
            control_settings=["dmso.dose=0"],
            output=tmp_path / "work.csv",
        )
    )
    assert out["n_transfers"] == 2 * 16 + 4  # dose and buffer per sample, buffer per control
    rows = list(csv.DictReader((tmp_path / "work.csv").open()))
    # One source after the other, and down the columns as a multichannel head moves.
    wells = [(int(r["well"][1:]), r["well"][0]) for r in rows if r["source"] == "dose"]
    assert wells == sorted(wells)
    doses = {float(r["volume"]) for r in rows if r["source"] == "dose"}
    assert doses == {10.0, 100.0}  # 1 and 10 of a 20 stock in 200 uL
    assert all(float(r["volume"]) >= 0 for r in rows)


def test_worklist_rounds_the_volumes_it_writes(tmp_path):
    layout = _layout_file(tmp_path)
    kwargs = dict(layout=layout, stocks=["dose=30"], fill="buffer", total=1.0)
    rounded = do_plate_worklist(PlateWorklistParams(**kwargs))["transfers"]
    exact = do_plate_worklist(PlateWorklistParams(**kwargs, decimals=None))["transfers"]
    assert any(t["volume"] != e["volume"] for t, e in zip(rounded, exact))
    assert all(t["volume"] == round(t["volume"], 3) for t in rounded)
    assert any(e["volume"] != round(e["volume"], 3) for e in exact)


def test_worklist_pads_well_names_on_request(tmp_path):
    out = do_plate_worklist(
        PlateWorklistParams(layout=_layout_file(tmp_path), volumes=["dose"], pad=True)
    )
    import re

    assert all(re.fullmatch(r"[A-H]\d\d", t["well"]) for t in out["transfers"])


@pytest.mark.parametrize(
    "params, message",
    [
        (dict(volumes=["dose=water", "dose"], stocks=["dose=10"]), "both a volume"),
        (dict(stocks=["dose"]), "FACTOR=CONCENTRATION"),
        (dict(control_settings=["dmso=0"]), "CONTROL.FACTOR=VALUE"),
        (dict(volumes=["dose"], fill="buffer"), "fill needs total"),
        (dict(stocks=["dose=20"], total=200.0, min_volume=50.0), "cannot be dispensed"),
    ],
)
def test_worklist_refuses_bad_inputs(tmp_path, params, message):
    with pytest.raises(DoEError, match=message):
        do_plate_worklist(PlateWorklistParams(layout=_layout_file(tmp_path), **params))


def test_worklist_refuses_a_file_that_is_not_a_layout(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"hello": 1}')
    with pytest.raises(DoEError, match="not a layout"):
        do_plate_worklist(PlateWorklistParams(layout=bad, volumes=["dose"]))
    with pytest.raises(DoEError, match="no such layout"):
        do_plate_worklist(PlateWorklistParams(layout=tmp_path / "gone.json"))


# ──────────────────────────────────────────────────────────────────
# analyze
# ──────────────────────────────────────────────────────────────────


def test_analyze_removes_the_row_gradient_it_is_given(tmp_path):
    layout = PlateLayout.load(_layout_file(tmp_path, replicates=4, controls=["dmso:8"]))
    readings = _readings(
        layout,
        tmp_path / "read.csv",
        response=lambda r: 100.0 if r["role"] != "sample" else 100.0 - 4.0 * r["dose"],
        gradient=3.0,
    )
    out = do_plate_analyze(
        PlateAnalyzeParams(layout=tmp_path / "runs.plate.json", readings=readings)
    )
    assert out["n_wells"] == 40
    assert out["sigma"] == pytest.approx(0.5, abs=0.25)  # the gradient is not in the residual
    rows = {r["source"] for r in out["anova"]}
    assert {"row", "column", "conditions"} & rows
    means = {m["label"]: m["mean"] for m in out["means"]}
    low = [m for m in out["means"] if m.get("dose") == 1][0]["mean"]
    high = [m for m in out["means"] if m.get("dose") == 10][0]["mean"]
    assert high - low == pytest.approx(-36, abs=2)
    assert len(means) == 8


def test_analyze_compares_conditions_named_by_their_settings(tmp_path):
    layout = PlateLayout.load(_layout_file(tmp_path, replicates=4))
    readings = _readings(
        layout,
        tmp_path / "read.csv",
        response=lambda r: 100.0 - (30.0 if r["compound"] == "C" else 0.0),
    )
    out = do_plate_analyze(
        PlateAnalyzeParams(
            layout=tmp_path / "runs.plate.json",
            readings=readings,
            compare="compound=A, dose=1",
            adjust="bh",
        )
    )
    hits = [c for c in out["comparisons"] if c["p_adjusted"] < 0.01]
    assert len(hits) == 2  # C at both doses
    labels = {c["label"] for c in hits}
    settings = {m["label"]: m["compound"] for m in out["means"]}
    assert {settings[lab] for lab in labels} == {"C"}
    assert all(c["difference"] < -25 for c in hits)


def test_analyze_names_the_conditions_when_compare_misses(tmp_path):
    layout = PlateLayout.load(_layout_file(tmp_path, replicates=4))
    readings = _readings(layout, tmp_path / "read.csv")
    params = PlateAnalyzeParams(
        layout=tmp_path / "runs.plate.json", readings=readings, compare="compound=Z"
    )
    with pytest.raises(DoEError, match="compound=A"):
        do_plate_analyze(params)


def test_analyze_reports_quality_and_normalizes(tmp_path):
    layout = PlateLayout.load(_layout_file(tmp_path, replicates=4, controls=["pos:8", "neg:8"]))
    readings = _readings(
        layout,
        tmp_path / "read.csv",
        response=lambda r: {"pos": 10.0, "neg": 100.0}.get(
            r["role"], 100.0 - (30.0 if r["compound"] == "C" else 0.0)
        ),
    )
    out = do_plate_analyze(
        PlateAnalyzeParams(
            layout=tmp_path / "runs.plate.json",
            readings=readings,
            quality=True,
            positive="pos",
            negative="neg",
            normalize="percent_control",
            output=tmp_path / "scored.csv",
            save_layout=tmp_path / "scored.json",
            plate_csv=tmp_path / "scored_map.csv",
        )
    )
    assert out["quality"][0]["z_prime"] > 0.9
    assert out["normalized_column"] == "y_percent_control"
    assert {r["compound"] for r in out["extremes"]["lowest"][:4]} == {"C"}
    assert out["extremes"]["lowest"][0]["y_percent_control"] == pytest.approx(70, abs=3)
    assert set(out["written"]) == {"csv", "plate_csv", "layout"}
    scored = list(csv.DictReader((tmp_path / "scored.csv").open()))
    assert "y_percent_control" in scored[0] and "y_corrected" in scored[0]
    # The saved layout carries the new columns on to the next step.
    assert "y_percent_control" in PlateLayout.load(tmp_path / "scored.json").rows[0]


def test_analyze_needs_both_controls_for_quality(tmp_path):
    layout = PlateLayout.load(_layout_file(tmp_path, replicates=4, controls=["pos:4"]))
    readings = _readings(layout, tmp_path / "read.csv")
    with pytest.raises(DoEError, match="--positive and --negative"):
        do_plate_analyze(
            PlateAnalyzeParams(
                layout=tmp_path / "runs.plate.json",
                readings=readings,
                quality=True,
                positive="pos",
            )
        )


def test_analyze_fits_a_polynomial_when_there_are_no_replicates(tmp_path):
    """An optimize batch has no two wells alike, so 'conditions' has no residual."""
    path = _campaign(tmp_path / "c.xlsx")
    layout = PlateLayout.load(
        Path(do_plate_layout(PlateLayoutParams(runs=path, seed=0))["written"]["layout"])
    )
    readings = _readings(
        layout, tmp_path / "read.csv", response=lambda r: 90 - 0.05 * (r["T"] - 45) ** 2
    )
    out = do_plate_analyze(
        PlateAnalyzeParams(
            layout=tmp_path / "c.plate.json",
            readings=readings,
            model="quadratic",
            position=["edge"],
        )
    )
    assert [c["term"] for c in out["coefficients"]]
    assert out["means"] == []
    assert out["df"] >= 1


def test_analyze_counts_the_tables_against_the_plates(tmp_path):
    layout = PlateLayout.load(_layout_file(tmp_path, replicates=13))  # two plates
    assert layout.n_plates == 2
    one_plate = tmp_path / "one.csv"
    with one_plate.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["signal", *range(1, 13)])
        for i in range(8):
            w.writerow([chr(65 + i), *[1.0] * 12])
    with pytest.raises(DoEError, match="1 numeric table"):
        do_plate_analyze(
            PlateAnalyzeParams(layout=tmp_path / "runs.plate.json", readings=one_plate)
        )


def test_analyze_takes_the_tables_it_is_told_to(tmp_path):
    layout = PlateLayout.load(_layout_file(tmp_path, replicates=4))
    readings = _readings(layout, tmp_path / "read.csv")
    out = do_plate_analyze(
        PlateAnalyzeParams(
            layout=tmp_path / "runs.plate.json", readings=readings, tables=["signal 1"]
        )
    )
    assert out["n_plates"] == 1
    with pytest.raises(DoEError, match="no table"):
        do_plate_analyze(
            PlateAnalyzeParams(
                layout=tmp_path / "runs.plate.json", readings=readings, tables=["plate 9"]
            )
        )


def test_analyze_without_readings_needs_the_column_in_the_layout(tmp_path):
    layout_path = _layout_file(tmp_path, replicates=4)
    with pytest.raises(DoEError, match="no column 'y'"):
        do_plate_analyze(PlateAnalyzeParams(layout=layout_path))
    layout = PlateLayout.load(layout_path)
    rng = np.random.default_rng(0)
    readings = {r["well"]: float(v) for r, v in zip(layout.rows, rng.normal(100, 1, len(layout)))}
    layout.with_response(readings, "signal").save(layout_path)
    out = do_plate_analyze(PlateAnalyzeParams(layout=layout_path, response="signal"))
    assert out["response"] == "signal"


# ──────────────────────────────────────────────────────────────────
# the argparse layer, and the chain from optimize to a plate
# ──────────────────────────────────────────────────────────────────


def _parse(argv):
    top = argparse.ArgumentParser()
    add_subparser(top.add_subparsers(dest="cmd"))
    return top.parse_args(argv)


def test_cli_lays_out_an_optimized_batch_and_analyses_it(tmp_path, capsys):
    pytest.importorskip("sklearn")  # optimize needs a surrogate; the plate verbs do not
    path = _campaign(tmp_path / "c.xlsx")
    args = _parse(
        [
            "doe",
            "optimize",
            str(path),
            "--batch-size",
            "24",
            "--batch-strategy",
            "thompson",
            "--seed",
            "1",
        ]
    )
    assert args.doe_func(args) == 0
    assert "batch rule:   thompson" in capsys.readouterr().out

    args = _parse(
        [
            "doe",
            "plate",
            "layout",
            str(path),
            "--control",
            "blank:4",
            "--exclude",
            "edge:1",
            "--show",
            "T",
            "--seed",
            "0",
            "--csv",
            str(tmp_path / "wells.csv"),
        ]
    )
    assert args.doe_func(args) == 0
    printed = capsys.readouterr().out
    assert "blank" in printed and "wrote layout" in printed
    layout = PlateLayout.load(tmp_path / "c.plate.json")
    assert len(layout) == 6 + 24 + 4  # the batch already pending, the new one, the blanks

    readings = _readings(
        layout, tmp_path / "read.csv", response=lambda r: float(r.get("T", 0) or 0)
    )
    args = _parse(
        [
            "doe",
            "plate",
            "analyze",
            str(tmp_path / "c.plate.json"),
            "--readings",
            str(readings),
            "--model",
            "linear",
            "--json",
        ]
    )
    assert args.doe_func(args) == 0
    out = json.loads(capsys.readouterr().out)
    terms = {c["term"]: c["estimate"] for c in out["coefficients"]}
    assert terms["T"] > 1.0  # the reading is T, so its coefficient is the range of T
    assert abs(terms["conc"]) < 1.0


def test_cli_plate_verbs_report_errors_as_json(tmp_path, capsys):
    args = _parse(["doe", "plate", "layout", str(tmp_path / "nope.csv"), "--json"])
    assert args.doe_func(args) == 1
    assert "no such file" in json.loads(capsys.readouterr().out)["error"]


def test_cli_plate_worklist_prints_a_sample_without_an_output_file(tmp_path, capsys):
    layout = _layout_file(tmp_path, replicates=4)
    args = _parse(["doe", "plate", "worklist", str(layout), "--volume", "dose=drug"])
    assert args.doe_func(args) == 0
    printed = capsys.readouterr().out
    assert "32 transfers" in printed
    assert "drug" in printed
    assert "pass -o to write them all" in printed


def test_cli_plate_rejects_an_unknown_strategy_and_model(tmp_path):
    with pytest.raises(SystemExit):
        _parse(["doe", "optimize", "x.xlsx", "--batch-strategy", "magic"])
    with pytest.raises(SystemExit):
        _parse(["doe", "plate", "analyze", "x.json", "--model", "cubic"])


# ──────────────────────────────────────────────────────────────────
# dose-response
# ──────────────────────────────────────────────────────────────────


def _dose_layout(tmp_path: Path, replicates: int = 2, controls=("dmso:8", "kill:8")) -> Path:
    """Four compounds over a ten-point dose series, with controls."""
    path = tmp_path / "doses.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["compound", "conc"])
        for compound in "ABCD":
            for dose in (0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100):
                w.writerow([compound, dose])
    out = do_plate_layout(
        PlateLayoutParams(
            runs=path,
            replicates=replicates,
            controls=list(controls),
            keep_together=["compound"],
            seed=0,
        )
    )
    return Path(out["written"]["layout"])


_EC50 = {"A": 0.05, "B": 0.5, "C": 5.0, "D": 50.0}


def _dose_readings(layout_path: Path, path: Path, gradient: float = 6.0) -> Path:
    """Readings from a 4PL curve per compound, plus a column gradient."""
    layout = PlateLayout.load(layout_path)

    def signal(row):
        if row["role"] == "dmso":
            return 100.0
        if row["role"] == "kill":
            return 5.0
        x = float(row["conc"])
        frac = 0.0 if x == 0 else 1 / (1 + (_EC50[row["compound"]] / x) ** 1.2)
        return 100.0 + (5.0 - 100.0) * frac

    rng = np.random.default_rng(3)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        for p in range(layout.n_plates):
            grid = [[""] * layout.shape[1] for _ in range(layout.shape[0])]
            for r in layout.rows:
                pp, i, j = layout._index(r)
                if pp == p:
                    bias = gradient * ((j - (layout.shape[1] - 1) / 2) / layout.shape[1]) ** 2
                    grid[i][j] = round(signal(r) + bias + rng.normal(0, 2), 2)
            w.writerow([f"plate {p + 1}", *range(1, layout.shape[1] + 1)])
            for i, line in enumerate(grid):
                w.writerow([chr(65 + i), *line])
            w.writerow([])
    return path


def test_curves_recover_the_ec50_of_every_compound(tmp_path):
    layout_path = _dose_layout(tmp_path)
    readings = _dose_readings(layout_path, tmp_path / "read.csv")
    out = do_plate_curves(
        PlateCurvesParams(
            layout=layout_path,
            dose="conc",
            group=["compound"],
            readings=readings,
            share=["bottom", "top"],
            anchors=["dmso=bottom", "kill=top"],
            output=tmp_path / "curves.csv",
        )
    )
    assert out["sigma"] == pytest.approx(2.0, abs=0.6)  # the gradient is in the surface
    assert [c["compound"] for c in out["curves"]] == list("ABCD")
    covered = 0
    for c in out["curves"]:
        true = _EC50[c["compound"]]
        assert c["ec50"] == pytest.approx(true, rel=0.2)
        assert c["ec50_low"] < c["ec50"] < c["ec50_high"]
        assert c["ec50_high"] / c["ec50_low"] < 1.5  # the doses pin every EC50 down
        assert c["hill"] == pytest.approx(1.2, abs=0.3)
        assert c["n"] == 20
        assert not c["note"]
        covered += c["ec50_low"] < true < c["ec50_high"]
    assert covered >= 3  # a 95% interval misses now and then
    # Shared asymptotes mean one bottom and one top for every curve.
    assert len({c["bottom"] for c in out["curves"]}) == 1
    assert len({c["top"] for c in out["curves"]}) == 1
    written = list(csv.DictReader((tmp_path / "curves.csv").open()))
    assert len(written) == 4 and "ec50" in written[0]


def test_curves_widen_when_the_top_is_not_reached(tmp_path):
    """Compound D's curve is cut off at the highest dose; unshared, it says so."""
    layout_path = _dose_layout(tmp_path)
    readings = _dose_readings(layout_path, tmp_path / "read.csv")
    free = do_plate_curves(
        PlateCurvesParams(layout=layout_path, dose="conc", group=["compound"], readings=readings)
    )
    shared = do_plate_curves(
        PlateCurvesParams(
            layout=layout_path,
            dose="conc",
            group=["compound"],
            readings=readings,
            share=["bottom", "top"],
        )
    )
    d_free = next(c for c in free["curves"] if c["compound"] == "D")
    d_shared = next(c for c in shared["curves"] if c["compound"] == "D")
    span = lambda c: c["ec50_high"] / c["ec50_low"]  # noqa: E731
    assert span(d_free) > 1.8 * span(d_shared)
    assert span(d_shared) < 1.5


def test_curves_use_the_layouts_own_readings_and_can_save_them(tmp_path):
    layout_path = _dose_layout(tmp_path)
    readings = _dose_readings(layout_path, tmp_path / "read.csv")
    do_plate_curves(
        PlateCurvesParams(
            layout=layout_path,
            dose="conc",
            readings=readings,
            save_layout=layout_path,
        )
    )
    assert "y" in PlateLayout.load(layout_path).rows[0]
    out = do_plate_curves(PlateCurvesParams(layout=layout_path, dose="conc"))
    assert len(out["curves"]) == 1  # no group: one curve over every compound
    assert out["group"] == []


def test_curves_honour_the_confidence_level(tmp_path):
    layout_path = _dose_layout(tmp_path)
    readings = _dose_readings(layout_path, tmp_path / "read.csv")
    kwargs = dict(layout=layout_path, dose="conc", group=["compound"], readings=readings)
    narrow = do_plate_curves(PlateCurvesParams(**kwargs, confidence=0.5))["curves"][0]
    wide = do_plate_curves(PlateCurvesParams(**kwargs, confidence=0.99))["curves"][0]
    assert wide["ec50_low"] < narrow["ec50_low"]
    assert wide["ec50_high"] > narrow["ec50_high"]
    assert narrow["ec50"] == pytest.approx(wide["ec50"])


@pytest.mark.parametrize(
    "params, message",
    [
        (dict(dose="nope"), "are not in the layout"),
        (dict(dose="conc", anchors=["dmso"]), "CONTROL=bottom"),
        (dict(dose="conc", anchors=["dmso=bottom"]), "named in shared"),
        (dict(dose="conc", share=["middle"]), "cannot share"),
        (dict(dose="conc", position=["sideways"]), "unknown position term"),
        (dict(dose="conc", confidence=1.0), "confidence must be between 0 and 1"),
    ],
)
def test_curves_refuse_bad_inputs(tmp_path, params, message):
    layout_path = _dose_layout(tmp_path)
    readings = _dose_readings(layout_path, tmp_path / "read.csv")
    with pytest.raises(DoEError, match=message):
        do_plate_curves(PlateCurvesParams(layout=layout_path, readings=readings, **params))


def test_cli_fits_curves_and_prints_them(tmp_path, capsys):
    layout_path = _dose_layout(tmp_path)
    readings = _dose_readings(layout_path, tmp_path / "read.csv")
    args = _parse(
        [
            "doe",
            "plate",
            "dose-response",
            str(layout_path),
            "--dose",
            "conc",
            "--group",
            "compound",
            "--readings",
            str(readings),
            "--share",
            "bottom",
            "--share",
            "top",
            "--anchor",
            "dmso=bottom",
            "--anchor",
            "kill=top",
        ]
    )
    assert args.doe_func(args) == 0
    printed = capsys.readouterr().out
    assert "residual SD" in printed
    assert "ec50" in printed and "hill" in printed
    assert "95% limits" in printed

    args = _parse(
        [
            "doe",
            "plate",
            "dose-response",
            str(layout_path),
            "--dose",
            "sideways",
            "--readings",
            str(readings),
            "--json",
        ]
    )
    assert args.doe_func(args) == 1
    assert "not in the layout" in json.loads(capsys.readouterr().out)["error"]
