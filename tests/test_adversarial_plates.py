"""Regression tests for the plate layer found by adversarial testing.

Each test pins a case where a plate command used to destroy a file, a normalization
used to replace a column the layout needs, a mistyped CSV used to give a silently
wrong design, or the Thompson draws used to disagree with the surrogate's own
posterior.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
from discopt.doe import normalize_plates, plate_layout
from discopt.doe.cli import DoEError
from discopt.doe.plate import PlateLayout
from discopt.doe.plate_commands import (
    PlateAnalyzeParams,
    PlateCurvesParams,
    PlateLayoutParams,
    PlateWorklistParams,
    do_plate_analyze,
    do_plate_curves,
    do_plate_layout,
    do_plate_worklist,
)

pytestmark = pytest.mark.smoke


# ──────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────


def _runs(path: Path, text: str | None = None) -> Path:
    path.write_text(
        text
        if text is not None
        else "compound,conc\n"
        + "".join(
            f"{c},{d}\n" for d in (0.1, 0.3, 1, 3, 10, 30, 100) for c in "AB" for _ in (0, 1)
        ),
        encoding="utf-8",
    )
    return path


def _layout(tmp_path: Path) -> Path:
    out = do_plate_layout(
        PlateLayoutParams(runs=_runs(tmp_path / "runs.csv"), wells=96, controls=["dmso:4"], seed=0)
    )
    return Path(out["written"]["layout"])


def _readings(layout_path: Path, path: Path) -> Path:
    layout = PlateLayout.load(layout_path)
    rng = np.random.default_rng(0)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        for p in range(layout.n_plates):
            grid = [[""] * layout.shape[1] for _ in range(layout.shape[0])]
            for r in layout.rows:
                pp, i, j = layout._index(r)
                if pp != p:
                    continue
                if r["role"] == "sample":
                    x = float(r["conc"])
                    frac = 0.0 if x == 0 else 1 / (1 + (1.0 / x) ** 1.2)
                    grid[i][j] = round(100.0 - 95.0 * frac + rng.normal(0, 2), 3)
                else:
                    grid[i][j] = 100.0
            w.writerow([f"signal {p + 1}", *range(1, layout.shape[1] + 1)])
            for i, row in enumerate(grid):
                w.writerow([chr(65 + i), *row])
            w.writerow([])
    return path


def _with_readings(n: int = 16) -> PlateLayout:
    layout = plate_layout([{"x": i} for i in range(n)], wells=24, controls={"lo": 2}, seed=0)
    rng = np.random.default_rng(1)
    return layout.with_response({r["well"]: 50.0 + rng.normal(0, 2) for r in layout.rows})


# ──────────────────────────────────────────────────────────────────
# a plate command must not write over its own input
# ──────────────────────────────────────────────────────────────────


def test_layout_refuses_to_write_over_the_runs_it_read(tmp_path):
    runs = _runs(tmp_path / "runs.csv")
    before = runs.read_bytes()
    with pytest.raises(DoEError, match="write over the runs it reads"):
        do_plate_layout(PlateLayoutParams(runs=runs, output=runs, wells=96, seed=0))
    assert runs.read_bytes() == before


@pytest.mark.parametrize("flag", ["output", "csv_path", "plate_csv"])
def test_every_layout_output_refuses_the_input(tmp_path, flag):
    runs = _runs(tmp_path / "runs.csv")
    with pytest.raises(DoEError, match="write over"):
        do_plate_layout(PlateLayoutParams(runs=runs, wells=96, seed=0, **{flag: runs}))
    assert runs.read_text().startswith("compound,conc")


def test_worklist_refuses_to_write_over_the_layout(tmp_path):
    layout = _layout(tmp_path)
    before = layout.read_bytes()
    with pytest.raises(DoEError, match="write over the layout"):
        do_plate_worklist(
            PlateWorklistParams(
                layout=layout, output=layout, total=100.0, stocks=["conc=200"], fill="buffer"
            )
        )
    assert layout.read_bytes() == before
    assert PlateLayout.load(layout).n_plates >= 1


@pytest.mark.parametrize("flag", ["output", "plate_csv", "save_layout"])
def test_analyze_refuses_to_write_over_its_inputs(tmp_path, flag):
    layout = _layout(tmp_path)
    readings = _readings(layout, tmp_path / "readings.csv")
    # --save-layout may write back to the layout it read -- that is how the readings and
    # the corrected columns are kept with it -- but never over the readings themselves.
    targets = [readings] if flag == "save_layout" else [layout, readings]
    for target in targets:
        before = target.read_bytes()
        with pytest.raises(DoEError, match="write over"):
            do_plate_analyze(
                PlateAnalyzeParams(layout=layout, readings=readings, position=(), **{flag: target})
            )
        assert target.read_bytes() == before


def test_save_layout_may_write_back_to_the_layout_it_read(tmp_path):
    layout = _layout(tmp_path)
    readings = _readings(layout, tmp_path / "readings.csv")
    do_plate_analyze(
        PlateAnalyzeParams(layout=layout, readings=readings, position=(), save_layout=layout)
    )
    back = PlateLayout.load(layout)
    assert any(r.get("y") is not None for r in back.rows), "the readings were not kept"
    assert {r["role"] for r in back.rows} >= {"sample", "dmso"}, "the layout lost its roles"


def test_dose_response_refuses_to_write_over_its_inputs(tmp_path):
    layout = _layout(tmp_path)
    readings = _readings(layout, tmp_path / "readings.csv")
    with pytest.raises(DoEError, match="write over the layout"):
        do_plate_curves(
            PlateCurvesParams(
                layout=layout,
                readings=readings,
                dose="conc",
                group=("compound",),
                position=(),
                output=layout,
            )
        )
    assert PlateLayout.load(layout).n_plates >= 1


def test_two_outputs_may_not_be_the_same_file(tmp_path):
    runs = _runs(tmp_path / "runs.csv")
    same = tmp_path / "both.csv"
    with pytest.raises(DoEError, match="same file"):
        do_plate_layout(
            PlateLayoutParams(runs=runs, wells=96, seed=0, csv_path=same, plate_csv=same)
        )


def test_a_different_output_path_still_works(tmp_path):
    runs = _runs(tmp_path / "runs.csv")
    out = do_plate_layout(
        PlateLayoutParams(runs=runs, output=tmp_path / "mine.json", wells=96, seed=0)
    )
    assert Path(out["written"]["layout"]) == tmp_path / "mine.json"
    assert PlateLayout.load(tmp_path / "mine.json").n_plates == 1


# ──────────────────────────────────────────────────────────────────
# a mistyped CSV of runs
# ──────────────────────────────────────────────────────────────────


def test_duplicate_headers_are_refused(tmp_path):
    runs = _runs(tmp_path / "dup.csv", "temp,temp\n20,30\n")
    with pytest.raises(DoEError, match="more than one column called temp"):
        do_plate_layout(PlateLayoutParams(runs=runs, wells=24, seed=0))


def test_a_row_short_of_a_value_is_refused(tmp_path):
    runs = _runs(tmp_path / "short.csv", "temp,conc\n20,1\n30\n")
    with pytest.raises(DoEError, match="line 3 has 1 value"):
        do_plate_layout(PlateLayoutParams(runs=runs, wells=24, seed=0))


def test_a_row_with_an_extra_value_is_refused(tmp_path):
    runs = _runs(tmp_path / "long.csv", "temp,conc\n20,1\n30,2,9\n")
    with pytest.raises(DoEError, match="line 3 has 3 value"):
        do_plate_layout(PlateLayoutParams(runs=runs, wells=24, seed=0))


def test_blank_lines_and_a_bom_are_fine(tmp_path):
    runs = tmp_path / "bom.csv"
    runs.write_bytes("\ufefftemp,conc\r\n20,1\r\n\r\n30,2\r\n".encode())
    out = do_plate_layout(PlateLayoutParams(runs=runs, wells=24, seed=0))
    samples = [r for r in out["rows"] if r["role"] == "sample"]
    assert len(samples) == 2
    assert {r["temp"] for r in samples} == {20.0, 30.0}


def test_quoted_commas_stay_in_one_field(tmp_path):
    runs = _runs(tmp_path / "q.csv", 'name,conc\n"a,b",1\n"c,d",2\n')
    out = do_plate_layout(PlateLayoutParams(runs=runs, wells=24, seed=0))
    assert "a,b" in {r.get("name") for r in out["rows"]}


def test_a_file_with_no_column_names_is_refused(tmp_path):
    runs = _runs(tmp_path / "nohead.csv", ",,\n1,2,3\n")
    with pytest.raises(DoEError, match="no column names"):
        do_plate_layout(PlateLayoutParams(runs=runs, wells=24, seed=0))


# ──────────────────────────────────────────────────────────────────
# normalize_plates must not replace a column the layout needs
# ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["role", "condition", "run", "well", "plate", "row", "column"])
def test_normalize_refuses_the_layouts_own_columns(name):
    layout = _with_readings()
    with pytest.raises(ValueError, match="choose another name"):
        normalize_plates(layout, "y", method="zscore", name=name)


def test_normalize_refuses_to_replace_the_readings():
    layout = _with_readings()
    with pytest.raises(ValueError, match="holds the readings being normalized"):
        normalize_plates(layout, "y", method="zscore", name="y")


def test_normalize_refuses_a_factor_of_the_design():
    layout = _with_readings()
    with pytest.raises(ValueError, match="is a factor of the design"):
        normalize_plates(layout, "y", method="zscore", name="x")


def test_normalize_may_be_re_run_over_its_own_output():
    layout = _with_readings()
    once = normalize_plates(layout, "y", method="zscore")
    twice = normalize_plates(once, "y", method="zscore")
    assert [r["y_zscore"] for r in twice.rows] == [r["y_zscore"] for r in once.rows]
    assert [r["y"] for r in twice.rows] == [r["y"] for r in layout.rows]


# ──────────────────────────────────────────────────────────────────
# the joint draws must be the surrogate's own posterior
# ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("preset", ["gp", "response-surface"])
def test_joint_draws_match_the_surrogates_own_latent_spread(preset):
    pytest.importorskip("sklearn")
    import warnings

    from discopt.doe.surrogate import coerce_surrogate, joint_latent_samples

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (30, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + rng.normal(0, 0.1, 30)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = coerce_surrogate(preset).fit(X, y)
    points = rng.uniform(-1, 1, (10, 2))
    draws = joint_latent_samples(s, points, 20000, np.random.default_rng(1))
    assert draws is not None and draws.shape == (20000, 10)

    mean, std = (np.asarray(v, dtype=float).ravel() for v in s.predict_latent(points))
    # the mean of the draws is predict's mean, and their spread is the latent spread:
    # the Bayesian-linear path used to apply the posterior covariance in the wrong
    # basis, which left the draws up to 30% too wide or too narrow, point by point.
    assert np.all(np.abs(draws.mean(axis=0) - mean) < 5 * draws.std(axis=0) / math.sqrt(len(draws)))
    assert np.allclose(draws.std(axis=0, ddof=1), std, rtol=0.05)


# ---------------------------------------------------------------------------
# A refused well spec must quote what the user wrote. The bare row and column
# forms were checked by synthesizing a well name ("abc" -> "abc1", "999" ->
# "A999") and letting ``_parse_well`` complain, so the message named a string
# the user had never typed, in the one message whose job is to say what to
# write instead.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "shape", "n_wells"),
    [
        ("A", (8, 12), 12),
        ("H", (8, 12), 12),
        ("I", (16, 24), 24),
        ("1", (8, 12), 8),
        ("12", (8, 12), 8),
        ("24", (16, 24), 16),
        ("A1:B3", (8, 12), 6),
        ("edge", (8, 12), 36),
        ("edge:2", (8, 12), 64),
    ],
)
def test_the_well_forms_that_worked_still_work(
    spec: str, shape: tuple[int, int], n_wells: int
) -> None:
    from discopt.doe.plate import _expand_wells

    assert len(_expand_wells(spec, shape)) == n_wells


@pytest.mark.parametrize(
    ("spec", "must_not_say"),
    [
        ("abc", "abc1"),
        ("xyz", "xyz1"),
        ("999", "A999"),
        ("0", "A0"),
    ],
)
def test_a_refused_well_names_what_was_typed(spec: str, must_not_say: str) -> None:
    from discopt.doe.plate import _expand_wells

    with pytest.raises(ValueError) as excinfo:
        _expand_wells(spec, (8, 12))
    message = str(excinfo.value)
    assert repr(spec) in message
    assert must_not_say not in message


def test_a_row_or_column_off_the_plate_says_so() -> None:
    from discopt.doe.plate import _expand_wells

    with pytest.raises(ValueError, match=r"row 'I' is not on a 8 x 12 plate"):
        _expand_wells("I", (8, 12))
    with pytest.raises(ValueError, match=r"column '13' is not on a 8 x 12 plate"):
        _expand_wells("13", (8, 12))
    # a well, as opposed to a bare row or column, was always reported correctly
    with pytest.raises(ValueError, match=r"well 'Z9' is not on a 8 x 12 plate"):
        _expand_wells("Z9", (8, 12))
