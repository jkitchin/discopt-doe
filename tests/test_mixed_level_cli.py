"""CLI workbook round-trips for the mixed-level templates.

``discopt doe new generalized-subset | orthogonal-array | taguchi`` build the
design into a workbook; ``discopt doe anova`` analyses it (Taguchi workbooks
also get signal-to-noise response tables).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openpyxl")

from discopt.doe import generalized_subset_design, orthogonal_array_design, taguchi_design
from discopt.doe.cli import DoEError, NewParams, add_subparser, do_anova, do_new, do_templates
from discopt.doe.templates import COMBINATORIAL_TEMPLATES, MIXED_LEVEL_TEMPLATES, TEMPLATE_NAMES
from discopt.doe.workbook import Workbook

pytestmark = pytest.mark.smoke


def _params(path: Path, template: str, **kw) -> NewParams:
    return NewParams(
        output=path,
        n=1,
        inputs=[],
        response_name="y",
        measurement_error=1.0,
        criterion="anova",
        seed=3,
        n_starts=1,
        template=template,
        **kw,
    )


def _fill(path: Path, fn) -> None:
    wb = Workbook.open(path)
    wb.record_responses({int(r["run_id"]): float(fn(r)) for r in wb.pending_runs()})
    wb.save()


def test_templates_registered():
    assert MIXED_LEVEL_TEMPLATES <= COMBINATORIAL_TEMPLATES
    names = {t["name"] for t in do_templates()["templates"]}
    assert MIXED_LEVEL_TEMPLATES <= names
    assert MIXED_LEVEL_TEMPLATES <= set(TEMPLATE_NAMES)


# --------------------------------------------------------------------------
# generalized-subset
# --------------------------------------------------------------------------

GSD_LEVELS = {"cat": ["A", "B", "C"], "solv": ["w", "x", "y", "z"], "T": [50.0, 80.0]}


def test_gsd_workbook_matches_python_api(tmp_path):
    path = tmp_path / "gsd.xlsx"
    out = do_new(_params(path, "generalized-subset", levels=GSD_LEVELS, reduction=2))
    ref = generalized_subset_design(GSD_LEVELS, 2, seed=3)
    assert len(out["designs"]) == len(ref.rows) == 12
    key = lambda r: tuple(r[f] for f in GSD_LEVELS)  # noqa: E731
    assert sorted(map(key, out["designs"])) == sorted(map(key, ref.rows))
    wb = Workbook.open(path)
    assert wb.template_name() == "generalized-subset"
    assert wb.template_args()["reduction"] == 2
    assert wb.template_args()["subsets"] == [0]
    assert out["next_command"].startswith("discopt doe anova")


@pytest.mark.filterwarnings("ignore:ANOVA factors are not orthogonal")
def test_gsd_anova_recovers_main_effect(tmp_path):
    path = tmp_path / "gsd.xlsx"
    do_new(_params(path, "generalized-subset", levels=GSD_LEVELS, reduction=2))
    rng = np.random.default_rng(0)
    effect = {"A": 0.0, "B": 5.0, "C": 10.0}
    _fill(path, lambda r: 50 + effect[r["cat"]] + rng.normal(0, 0.2))
    res = do_anova({"workbook": str(path)})
    rows = {r["source"]: r for r in res["rows"]}
    assert rows["cat"]["p"] < 1e-3
    assert rows["solv"]["p"] > 1e-3
    assert res["n_observations"] == 12


def test_gsd_two_subsets_are_blocks(tmp_path):
    path = tmp_path / "gsd.xlsx"
    levels = {"A": [1, 2, 3], "B": [1, 2, 3], "C": [1, 2, 3]}
    out = do_new(_params(path, "generalized-subset", levels=levels, reduction=3, subsets=[0, 2]))
    assert len(out["designs"]) == 18
    runs = Workbook.open(path).all_runs()
    assert {r["block"] for r in runs} == {0, 2}  # blocks are labelled by subset
    _fill(path, lambda r: r["A"] + 3 * r["block"])
    res = do_anova({"workbook": str(path)})
    assert "block" in {r["source"] for r in res["rows"]}


def test_gsd_errors(tmp_path):
    with pytest.raises(DoEError, match="requires --levels"):
        do_new(_params(tmp_path / "a.xlsx", "generalized-subset", reduction=2))
    with pytest.raises(DoEError, match="generalized-subset"):
        do_new(
            _params(tmp_path / "b.xlsx", "generalized-subset", levels={"A": [1, 2]}, reduction=2)
        )
    with pytest.raises(DoEError, match="reserved"):
        do_new(
            _params(
                tmp_path / "c.xlsx",
                "generalized-subset",
                levels={"block": [1, 2], "B": [1, 2]},
                reduction=2,
            )
        )
    with pytest.raises(DoEError, match="noise"):
        do_new(
            _params(
                tmp_path / "d.xlsx",
                "generalized-subset",
                levels=GSD_LEVELS,
                reduction=2,
                noise_levels={"N": [1, 2]},
            )
        )


@pytest.mark.parametrize(
    ("levels", "reduction"),
    [
        ({"a": ["A", "B", "C"], "b": ["w", "x"]}, 2),
        ({"a": ["A", "B"], "b": ["w", "x"]}, 2),
        ({"a": ["A", "B", "C"], "b": ["w", "x", "y"]}, 2),
        ({"a": ["A", "B", "C"], "b": ["w", "x", "y", "z"]}, 2),
        ({"a": ["A", "B", "C"], "b": ["w", "x", "y"]}, 3),
        ({"A": [1, 2], "B": [1, 2, 3, 4]}, 4),  # also leaves out levels
    ],
)
def test_gsd_that_cannot_estimate_main_effects_is_refused(tmp_path, levels, reduction):
    """A two-factor GSD aliases one main effect with the other; `anova` could never
    analyse it, so `new` refuses it instead of letting every run be made first."""
    path = tmp_path / "g.xlsx"
    with pytest.raises(DoEError, match="cannot estimate every main effect.*--reduction"):
        do_new(_params(path, "generalized-subset", levels=levels, reduction=reduction))
    assert not path.exists()


def test_gsd_two_factors_with_both_subsets_is_fine(tmp_path):
    """The full factorial (every subset) of two factors is estimable."""
    path = tmp_path / "g.xlsx"
    levels = {"a": ["A", "B", "C"], "b": ["w", "x"]}
    do_new(_params(path, "generalized-subset", levels=levels, reduction=2, subsets=[0, 1]))
    _fill(path, lambda r: {"A": 0, "B": 1, "C": 2}[r["a"]])
    assert do_anova({"workbook": str(path)})["n_observations"] == 6


def test_oa_warning_is_reworded_for_the_cli(tmp_path):
    out = do_new(
        _params(tmp_path / "w.xlsx", "orthogonal-array", levels={"A": list(range(6)), "B": [0, 1]})
    )
    assert out["array"] == "L49"
    (w,) = out["warnings"]
    assert "generalized-subset template" in w and "full_factorial_design" not in w


# --------------------------------------------------------------------------
# orthogonal-array
# --------------------------------------------------------------------------


def test_oa_workbook_records_array(tmp_path):
    path = tmp_path / "oa.xlsx"
    levels = {"A": [1, 2, 3], "B": [1, 2, 3], "C": ["a", "b", "c"], "D": ["x", "y"]}
    out = do_new(_params(path, "orthogonal-array", levels=levels))
    ref = orthogonal_array_design(levels)
    assert out["array"] == ref.array == "L18"
    assert len(out["designs"]) == 18
    args = Workbook.open(path).template_args()
    assert args["array"] == "L18"
    assert args["assignment"] == list(ref.assignment)


def test_oa_explicit_array_and_anova(tmp_path):
    path = tmp_path / "oa.xlsx"
    levels = {"A": [10.0, 20.0, 30.0], "B": ["p", "q", "r"], "C": [1.0, 2.0, 3.0]}
    out = do_new(_params(path, "orthogonal-array", levels=levels, array="L9", replicates=2))
    assert out["array"] == "L9" and len(out["designs"]) == 18
    rng = np.random.default_rng(1)
    _fill(path, lambda r: 0.5 * r["A"] + rng.normal(0, 0.1))
    rows = {r["source"]: r for r in do_anova({"workbook": str(path)})["rows"]}
    assert rows["A"]["p"] < 1e-3


def test_oa_merged_column_round_trips(tmp_path):
    path = tmp_path / "oa.xlsx"
    levels = {"M": [1, 2, 3, 4], "B": [1, 2], "C": [1, 2], "D": [1, 2], "E": [1, 2]}
    out = do_new(_params(path, "orthogonal-array", levels=levels))
    assert out["array"] == "L8"
    assert "merged" in Workbook.open(path).template_args()["assignment"]
    # columns survive the JSON metadata round trip
    assert isinstance(out["columns"][0], list)


def test_oa_bad_array_is_doe_error(tmp_path):
    with pytest.raises(DoEError, match="orthogonal-array"):
        do_new(
            _params(
                tmp_path / "x.xlsx",
                "orthogonal-array",
                levels={"A": [1, 2, 3], "B": [1, 2, 3]},
                array="L99",
            )
        )


# --------------------------------------------------------------------------
# taguchi
# --------------------------------------------------------------------------

CONTROL = {"A": [1.0, 2.0, 3.0], "B": [1.0, 2.0, 3.0], "C": ["x", "y", "z"]}
NOISE = {"N": ["lo", "hi"], "M": ["p", "q"]}


def test_taguchi_workbook_and_sn_analysis(tmp_path):
    path = tmp_path / "tg.xlsx"
    out = do_new(_params(path, "taguchi", levels=CONTROL, noise_levels=NOISE, sn_kind="nominal"))
    ref = taguchi_design(CONTROL, NOISE)
    assert len(out["designs"]) == len(ref.rows) == 36
    assert (out["inner_array"], out["outer_array"]) == ("L9", "L4")
    args = Workbook.open(path).template_args()
    assert args["sn_kind"] == "nominal" and args["noise_levels"] == NOISE

    # B = 3 makes the response insensitive to the noise factor N.
    def y(r):
        spread = {1.0: 4.0, 2.0: 2.0, 3.0: 0.2}[r["B"]]
        return 20 + r["A"] + (spread if r["N"] == "hi" else -spread) + 0.05 * (r["M"] == "q")

    _fill(path, y)
    res = do_anova({"workbook": str(path)})
    tg = res["taguchi"]
    assert tg["kind"] == "nominal"
    assert tg["best_levels"]["B"] == 3.0
    assert tg["rank"]["B"] == 1
    assert "S/N" in res["summary"]
    sources = {r["source"] for r in res["rows"]}
    assert {"A", "B", "C", "N", "M"} <= sources
    json.dumps(res)  # the result is JSON-serialisable for --json / the web app


def test_taguchi_sn_kind_can_be_overridden_at_anova(tmp_path):
    path = tmp_path / "tg.xlsx"
    do_new(_params(path, "taguchi", levels=CONTROL, noise_levels=NOISE))
    _fill(path, lambda r: 10 + r["A"] + (r["N"] == "hi"))
    assert do_anova({"workbook": str(path)})["taguchi"]["kind"] == "larger"
    res = do_anova({"workbook": str(path), "sn_kind": "smaller"})
    assert res["taguchi"]["kind"] == "smaller"
    assert res["taguchi"]["best_levels"]["A"] == 1.0


def test_taguchi_without_noise_uses_replicates(tmp_path):
    path = tmp_path / "tg.xlsx"
    out = do_new(_params(path, "taguchi", levels=CONTROL, replicates=3))
    assert out.get("outer_array") is None
    assert len(out["designs"]) == 27
    rng = np.random.default_rng(2)
    _fill(path, lambda r: 10 + r["A"] + rng.normal(0, 0.1))
    res = do_anova({"workbook": str(path)})
    assert res["taguchi"]["best_levels"]["A"] == 3.0


def test_taguchi_errors(tmp_path):
    with pytest.raises(DoEError, match="S/N kind"):
        do_new(_params(tmp_path / "a.xlsx", "taguchi", levels=CONTROL, sn_kind="biggest"))
    with pytest.raises(DoEError, match="outer-array"):
        do_new(_params(tmp_path / "b.xlsx", "taguchi", levels=CONTROL, outer_array="L4"))
    with pytest.raises(DoEError, match="duplicate"):
        do_new(
            _params(tmp_path / "d.xlsx", "taguchi", levels=CONTROL, noise_levels={"C": ["x", "y"]})
        )


# --------------------------------------------------------------------------
# argparse wiring
# --------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    import argparse

    top = argparse.ArgumentParser()
    add_subparser(top.add_subparsers(dest="cmd"))
    args = top.parse_args(argv)
    return args.doe_func(args)


def test_cli_end_to_end(tmp_path, capsys):
    p = tmp_path / "tg.xlsx"
    rc = main(
        [
            "doe",
            "new",
            "taguchi",
            "--levels",
            "A:1,2,3",
            "--levels",
            "B:1,2,3",
            "--noise",
            "N:lo,hi",
            "--sn",
            "smaller",
            "--json",
            "-o",
            str(p),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["inner_array"] == "L9" and len(out["designs"]) == 18  # L9 x 2-run full
    _fill(p, lambda r: r["A"] * (2 if r["N"] == "hi" else 1))
    assert main(["doe", "anova", str(p), "--sn", "larger"]) == 0
    text = capsys.readouterr().out
    assert "larger" in text.lower()

    g = tmp_path / "gsd.xlsx"
    argv = ["doe", "new", "generalized-subset", "--levels", "A:a,b,c", "--levels", "B:1,2,3"]
    argv += ["--levels", "C:x,y"]
    assert main([*argv, "--reduction", "2", "--subset", "1", "-o", str(g)]) == 0
    assert Workbook.open(g).template_args()["subsets"] == [1]

    o = tmp_path / "oa.xlsx"
    argv = ["doe", "new", "orthogonal-array", "--levels", "A:1,2", "--levels", "B:1,2"]
    assert main([*argv, "--levels", "C:1,2", "--array", "L4", "-o", str(o)]) == 0
    assert "L4" in capsys.readouterr().out


def test_oa_saturated_array_reports_level_means(tmp_path):
    """Four 3-level factors fill L9: no residual df, but the level means remain."""
    path = tmp_path / "oa.xlsx"
    levels = {f: [1.0, 2.0, 3.0] for f in "ABCD"}
    out = do_new(_params(path, "orthogonal-array", levels=levels))
    assert out["array"] == "L9"
    _fill(path, lambda r: 10 * r["B"] + r["C"])
    res = do_anova({"workbook": str(path)})
    assert res["rows"] == []
    lm = {e["factor"]: e for e in res["level_means"]}
    assert lm["B"]["rank"] == 1 and lm["B"]["delta"] == pytest.approx(20.0)
    assert [m["mean"] for m in lm["A"]["levels"]] == pytest.approx([22.0, 22.0, 22.0])
    assert "saturated" in res["summary"]
    json.dumps(res)


def test_gsd_anova_includes_level_means(tmp_path):
    path = tmp_path / "gsd.xlsx"
    do_new(_params(path, "generalized-subset", levels=GSD_LEVELS, reduction=2))
    _fill(path, lambda r: r["T"])
    res = do_anova({"workbook": str(path)})
    lm = {e["factor"]: e for e in res["level_means"]}
    assert [m["level"] for m in lm["solv"]["levels"]] == ["w", "x", "y", "z"]
    assert [m["mean"] for m in lm["T"]["levels"]] == pytest.approx([50.0, 80.0])


def test_gsd_level_means_are_adjusted_when_not_orthogonal(tmp_path):
    """y depends on `cat` alone. Raw solvent means in this GSD would be 5/10/15/5
    (confounded with cat); the adjusted means are flat, and the caveat is in the
    result rather than only on stderr."""
    path = tmp_path / "gsd.xlsx"
    do_new(_params(path, "generalized-subset", levels=GSD_LEVELS, reduction=3))
    _fill(path, lambda r: {"A": 0.0, "B": 10.0, "C": 20.0}[r["cat"]])
    res = do_anova({"workbook": str(path)})
    assert res["level_means_kind"] == "adjusted"
    lm = {e["factor"]: e for e in res["level_means"]}
    assert [m["mean"] for m in lm["solv"]["levels"]] == pytest.approx([10.0] * 4)
    assert [m["mean"] for m in lm["cat"]["levels"]] == pytest.approx([0.0, 10.0, 20.0])
    assert lm["cat"]["rank"] == 1 and lm["solv"]["delta"] == pytest.approx(0.0, abs=1e-9)
    assert sum(m["n"] for m in lm["solv"]["levels"]) == 8
    assert any("not orthogonal" in n for n in res["notes"])
    assert "Least-squares (adjusted) mean" in res["summary"] and "note:" in res["summary"]


def test_oa_level_means_are_plain_means(tmp_path):
    path = tmp_path / "oa.xlsx"
    levels = {"A": [1.0, 2.0, 3.0], "B": [1.0, 2.0, 3.0], "C": [1.0, 2.0, 3.0]}
    do_new(_params(path, "orthogonal-array", levels=levels))
    _fill(path, lambda r: r["A"] * r["B"])
    res = do_anova({"workbook": str(path)})
    assert res["level_means_kind"] == "marginal"
    lm = {e["factor"]: e for e in res["level_means"]}
    assert [m["mean"] for m in lm["A"]["levels"]] == pytest.approx([2.0, 4.0, 6.0])


def test_taguchi_single_noise_factor_uses_full_outer_array(tmp_path):
    """One 2-level noise factor: a 2-run outer array (18 runs with L9), not L4 (36)."""
    path = tmp_path / "tg.xlsx"
    levels = {"T": [50.0, 65.0, 80.0], "P": [1.0, 2.0, 3.0]}
    out = do_new(_params(path, "taguchi", levels=levels, noise_levels={"lot": ["L1", "L2"]}))
    assert (out["inner_array"], out["outer_array"]) == ("L9", "full")
    assert len(out["designs"]) == 18 and "warnings" not in out
    forced = do_new(
        _params(
            tmp_path / "f.xlsx",
            "taguchi",
            levels=levels,
            noise_levels={"lot": ["L1", "L2"]},
            outer_array="L4",
        )
    )
    assert len(forced["designs"]) == 36


def test_taguchi_names_missing_settings(tmp_path):
    """The analysis is given the rebuilt design, so a missing setting is named."""
    path = tmp_path / "tg.xlsx"
    do_new(_params(path, "taguchi", levels=CONTROL, noise_levels=NOISE))
    wb = Workbook.open(path)
    first = wb.pending_runs()[0]
    skip = (first["A"], first["B"], first["C"])
    wb.record_responses(
        {
            int(r["run_id"]): 10 + r["A"]
            for r in wb.pending_runs()
            if (r["A"], r["B"], r["C"]) != skip
        }
    )
    wb.save()
    res = do_anova({"workbook": str(path)})
    (note,) = [n for n in res["notes"] if "missing" in n]
    assert "design=" not in note and str(skip[2]) in note


def test_sn_is_refused_for_other_templates(tmp_path):
    path = tmp_path / "oa.xlsx"
    do_new(_params(path, "orthogonal-array", levels={"A": [1, 2], "B": [1, 2], "C": [1, 2]}))
    _fill(path, lambda r: r["A"])
    with pytest.raises(DoEError, match="--sn applies to Taguchi"):
        do_anova({"workbook": str(path), "sn_kind": "larger"})


def test_cli_refuses_duplicate_factor_names_and_bad_counts(tmp_path, capsys):
    base = ["doe", "new", "orthogonal-array", "-o", str(tmp_path / "a.xlsx")]
    assert main([*base, "--levels", "T:1,2,3", "--levels", "T:4,5,6"]) == 1
    assert "given twice" in capsys.readouterr().err
    tg = ["doe", "new", "taguchi", "-o", str(tmp_path / "t.xlsx"), "--levels", "A:1,2"]
    assert main([*tg, "--noise", "N:a,b", "--noise", "N:c,d"]) == 1
    assert "given twice" in capsys.readouterr().err
    assert main([*base, "--levels", "T:1,2", "--levels", "P:1,2", "--replicates", "0"]) == 1
    assert "replicates must be at least 1" in capsys.readouterr().err
    gsd = ["doe", "new", "generalized-subset", "-o", str(tmp_path / "g.xlsx")]
    gsd += ["--levels", "A:1,2,3", "--levels", "B:1,2,3"]
    assert main([*gsd, "--reduction", "0"]) == 1
    assert not (tmp_path / "a.xlsx").exists() and not (tmp_path / "g.xlsx").exists()
    for bad in ("T:50,nan,80", "T:1,inf"):
        with pytest.raises(SystemExit):
            main([*base, "--levels", bad, "--levels", "P:1,2"])


# --------------------------------------------------------------------------
# The browser app's Python half (web/bootstrap.py), run under CPython
# --------------------------------------------------------------------------


@pytest.fixture
def bootstrap(tmp_path, monkeypatch):
    import importlib.util

    src = Path(__file__).resolve().parents[1] / "web" / "bootstrap.py"
    spec = importlib.util.spec_from_file_location("_web_bootstrap", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "WORK_DIR", tmp_path)
    monkeypatch.setattr(mod, "DESIGN_PATH", tmp_path / "design.xlsx")
    return mod


def _call(fn, *args):
    out = json.loads(fn(*args))
    assert out["ok"], out.get("error")
    return out


def test_web_offers_the_mixed_level_templates(bootstrap):
    groups = _call(bootstrap.describe_templates)["groups"]
    offered = {t["name"]: t for g in groups for t in g["templates"]}
    for name in MIXED_LEVEL_TEMPLATES:
        assert offered[name]["factors"] == "levels"


def test_web_taguchi_round_trip_keeps_declared_order(bootstrap):
    spec = {
        "template": "taguchi",
        "factors": [{"name": "Z", "levels": "1, 2, 3"}, {"name": "A", "levels": "lo, mid, hi"}],
        "noise": "lot: A, B; hum: 30, 70",
        "sn_kind": "smaller",
    }
    out = _call(bootstrap.create_design, json.dumps(spec))
    assert out["inner_array"] == "L9" and out["outer_array"] == "L4"
    assert list(out["designs"][0])[1:] == ["Z", "A", "lot", "hum"]
    # Numeric levels are numbers, as on the command line.
    assert {r["Z"] for r in out["designs"]} == {1.0, 2.0, 3.0}

    path = str(bootstrap.DESIGN_PATH)
    back = _call(bootstrap.design_spec_from_workbook, path)
    assert [f["name"] for f in back["factors"]] == ["Z", "A"]
    assert back["factors"][0]["levels"] == "1, 2, 3"
    assert back["options"]["noise"] == "lot: A, B; hum: 30, 70"
    assert back["options"]["sn_kind"] == "smaller"

    _fill(bootstrap.DESIGN_PATH, lambda r: r["Z"] + (r["hum"] == 70.0))
    anova = _call(bootstrap.run_anova, path, "[]")["anova"]
    assert anova["taguchi"]["kind"] == "smaller"
    assert anova["taguchi"]["best_levels"]["Z"] == 1.0


def test_web_gsd_and_oa(bootstrap):
    gsd = {
        "template": "generalized-subset",
        "factors": [
            {"name": "A", "levels": "1,2,3"},
            {"name": "B", "levels": "a,b,c"},
            {"name": "C", "levels": "x,y"},
        ],
        "reduction": 2,
        "subsets": "0, 1",
    }
    out = _call(bootstrap.create_design, json.dumps(gsd))
    assert len(out["designs"]) == 18
    back = _call(bootstrap.design_spec_from_workbook, str(bootstrap.DESIGN_PATH))
    assert back["options"]["subsets"] == "0, 1" and back["options"]["reduction"] == 2

    oa = {
        "template": "orthogonal-array",
        "factors": [{"name": f, "levels": "10,20,30"} for f in "ABCD"],
        "array": "",
    }
    out = _call(bootstrap.create_design, json.dumps(oa))
    assert out["array"] == "L9"
    _fill(bootstrap.DESIGN_PATH, lambda r: r["A"])
    anova = _call(bootstrap.run_anova, str(bootstrap.DESIGN_PATH), "[]")["anova"]
    assert anova["rows"] == [] and anova["level_means"][0]["rank"] == 1


def test_web_rejects_bad_noise_text(bootstrap):
    spec = {"template": "taguchi", "factors": [{"name": "A", "levels": "1,2"}], "noise": "lot"}
    out = json.loads(bootstrap.create_design(json.dumps(spec)))
    assert not out["ok"] and "NAME: L1, L2" in out["error"]


def test_web_refuses_duplicates_zeros_and_bad_subsets(bootstrap):
    def err(spec):
        out = json.loads(bootstrap.create_design(json.dumps(spec)))
        assert not out["ok"]
        return out["error"]

    two_t = [{"name": "T", "levels": "1,2,3"}, {"name": "T", "levels": "4,5,6"}]
    assert "named 'T'" in err({"template": "orthogonal-array", "factors": two_t})
    three = [{"name": f, "levels": "1,2,3"} for f in "ABC"]
    gsd = {"template": "generalized-subset", "factors": three}
    assert "subset numbers" in err({**gsd, "subsets": "first"})
    assert "reduction" in err({**gsd, "reduction": 0}).lower()
    assert "replicates must be at least 1" in err({**gsd, "replicates": "0"})
    nan = [{"name": "A", "levels": "1,nan,3"}, {"name": "B", "levels": "1,2"}]
    assert "finite" in err({"template": "orthogonal-array", "factors": nan})


def test_taguchi_with_no_fitting_array_fails_fast(tmp_path):
    levels = {f"x{i}": [0.0, 1.0] for i in range(70)}
    with pytest.raises(
        DoEError, match="no catalogued orthogonal array.*generalized-subset template"
    ):
        do_new(
            _params(tmp_path / "t.xlsx", "taguchi", levels=levels, noise_levels={"N": ["a", "b"]})
        )


def test_cli_prints_whole_number_levels_without_trailing_zero(tmp_path, capsys):
    """Levels read back from the workbook are floats; print 2, not 2.0 (JSON stays numeric)."""
    p = tmp_path / "tg.xlsx"
    argv = ["doe", "new", "taguchi", "--levels", "A:1,2,3", "--levels", "B:1,2.5,3"]
    assert main([*argv, "--noise", "N:lo,hi", "-o", str(p)]) == 0
    _fill(p, lambda r: r["A"] * (2 if r["N"] == "hi" else 1) + r["B"])
    capsys.readouterr()
    assert main(["doe", "anova", str(p)]) == 0
    text = capsys.readouterr().out
    assert "A: 1=1, 2=2, 3=3" in text and "B: 1=1, 2=2.5, 3=3" in text
    assert "Best S/N levels: A=3, B=3" in text and "=3.0" not in text
    assert main(["doe", "anova", str(p), "--json"]) == 0
    tg = json.loads(capsys.readouterr().out)["taguchi"]
    assert tg["best_levels"]["A"] == 3.0 and isinstance(tg["best_levels"]["A"], float)

    o = tmp_path / "oa.xlsx"
    argv = ["doe", "new", "orthogonal-array"]
    for f in "ABCD":
        argv += ["--levels", f"{f}:1,2,3"]
    assert main([*argv, "-o", str(o)]) == 0
    _fill(o, lambda r: 2 * r["A"] + r["B"])
    capsys.readouterr()
    assert main(["doe", "anova", str(o)]) == 0
    text = capsys.readouterr().out
    assert "1: 4, 2: 6, 3: 8" in text and "1.0:" not in text


def _put_text_response(path: Path, run_ids: dict[int, str]) -> dict[int, str]:
    """Write text into the response cell of some runs; return each run's cell name."""
    from openpyxl.utils import get_column_letter

    wb = Workbook.open(path)
    sheet = wb._wb["runs"]
    headers = [c.value for c in sheet[1]]
    col = headers.index("y") + 1
    cells = {}
    for row in sheet.iter_rows(min_row=2):
        rid = row[0].value
        if rid in run_ids:
            row[col - 1].value = run_ids[rid]
            cells[rid] = f"{get_column_letter(col)}{row[0].row}"
    wb.save()
    return cells


@pytest.mark.filterwarnings("ignore:ANOVA factors are not orthogonal")
def test_anova_names_ignored_text_response_cells(tmp_path):
    path = tmp_path / "gsd.xlsx"
    do_new(_params(path, "generalized-subset", levels=GSD_LEVELS, reduction=2))
    _fill(path, lambda r: 50 + {"A": 0.0, "B": 5.0, "C": 10.0}[r["cat"]] + r["T"] / 100)
    cells = _put_text_response(path, {3: "n/a", 7: "--"})
    assert {b["cell"] for b in Workbook.open(path).unreadable_responses()} == set(cells.values())
    res = do_anova({"workbook": str(path)})
    assert res["n_observations"] == 10
    note = res["notes"][-1]
    assert f"run 3 ('y', cell {cells[3]}) = 'n/a'" in note
    assert f"run 7 ('y', cell {cells[7]}) = '--'" in note
    assert f"cell {cells[3]}" in res["summary"]
    json.dumps(res)
    # A clean workbook gets no such note.
    _fill(path, lambda r: 1.0)
    assert not any("not numbers" in n for n in do_anova({"workbook": str(path)})["notes"])


def test_taguchi_anova_names_ignored_text_response_cells(tmp_path):
    path = tmp_path / "tg.xlsx"
    do_new(_params(path, "taguchi", levels=CONTROL, replicates=3))
    rng = np.random.default_rng(2)
    _fill(path, lambda r: 10 + r["A"] + rng.normal(0, 0.1))
    cells = _put_text_response(path, {5: "n/a"})
    res = do_anova({"workbook": str(path)})
    assert f"run 5 ('y', cell {cells[5]}) = 'n/a'" in res["notes"][-1]
    assert "not numbers" in res["summary"]


def test_anova_with_only_text_responses_names_them_in_the_error(tmp_path):
    path = tmp_path / "gsd.xlsx"
    do_new(_params(path, "generalized-subset", levels=GSD_LEVELS, reduction=2))
    runs = [int(r["run_id"]) for r in Workbook.open(path).all_runs()]
    _put_text_response(path, dict.fromkeys(runs, "n/a"))
    with pytest.raises(DoEError, match=r"no completed runs(.|\n)*ignored 12 response cell"):
        do_anova({"workbook": str(path)})
