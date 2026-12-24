"""Plate files, normalization, assay quality and dose-response fits."""

from __future__ import annotations

import math

import numpy as np
import pytest

from discopt.doe import (
    dose_response,
    normalize_plates,
    plate_layout,
    plate_quality,
    read_plates,
    z_prime,
)

DOSES = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


# ---------------------------------------------------------------- files


def test_plate_csv_round_trip(tmp_path):
    lay = plate_layout([{"a": i} for i in range(20)], wells=24, replicates=2, seed=0)
    grids = np.random.default_rng(0).random((lay.n_plates, 4, 6)).round(6)
    lay = lay.with_response(grids)
    lay.to_plate_csv(tmp_path / "p.csv", ["condition", "y"])
    got = read_plates(tmp_path / "p.csv")
    assert list(got) == ["condition plate 1", "y plate 1", "condition plate 2", "y plate 2"]
    for p in (1, 2):
        assert got[f"y plate {p}"] == lay.grid("y", p)


def test_reader_export_with_other_lines(tmp_path):
    text = (
        "Instrument: X;serial 1\nDate;2026-01-01\n\nAbsorbance 450\n"
        "<>;1;2;3\nA;0,1;2;\nB;OVER;5;6\n\nTemperature;25\n;1;2;3\nA;1;2;3\nB;4;5;6\n"
    )
    (tmp_path / "r.txt").write_text(text)
    got = read_plates(tmp_path / "r.txt")
    assert list(got) == ["Absorbance 450", "Temperature 25"]
    assert got["Absorbance 450"][1] == ["OVER", 5.0, 6.0]
    assert got["Absorbance 450"][0][1:] == [2.0, None]
    (tmp_path / "t.tsv").write_text(
        "x\t1\t2\t3\nA\t1\t2\t3\nB\t4\t5\t6\nx\t1\t2\t3\nA\t1\t2\t3\nB\t4\t5\t6\n"
    )
    assert list(read_plates(tmp_path / "t.tsv")) == ["x", "x (2)"]
    (tmp_path / "no.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="no plate-shaped table"):
        read_plates(tmp_path / "no.csv")


# ---------------------------------------------------------------- normalization


def _screen(seed=0, noise=0.0):
    """Two plates of mostly inert wells, with row and column effects and four hits."""
    lay = plate_layout([{"cmpd": i} for i in range(150)], controls={"neg": 8, "pos": 8}, seed=seed)
    rng = np.random.default_rng(seed)
    grids = np.zeros((lay.n_plates, 8, 12))
    for r in lay.rows:
        p, i, j = lay._index(r)
        v = {"neg": 100.0, "pos": 20.0}.get(r["role"], 100.0)
        v = 60.0 if r["role"] == "sample" and r["cmpd"] in (3, 50, 90, 140) else v
        grids[p, i, j] = v + 3 * i + 2 * j + 10 * p + rng.normal(scale=noise or 1e-12)
    return lay.with_response(grids)


def test_control_based_scales():
    lay = _screen()
    pc = normalize_plates(lay, method="percent_control", negative="neg")
    pi = normalize_plates(
        lay, method="percent_inhibition", negative="neg", positive="pos", name="pi"
    )
    for p in range(1, lay.n_plates + 1):
        rows = [r for r in pi.rows if r["plate"] == p]
        assert np.mean([r["pi"] for r in rows if r["role"] == "neg"]) == pytest.approx(0)
        assert np.mean([r["pi"] for r in rows if r["role"] == "pos"]) == pytest.approx(100)
        neg = [r["y_percent_control"] for r in pc.rows if r["plate"] == p and r["role"] == "neg"]
        assert np.mean(neg) == pytest.approx(100)
    with pytest.raises(ValueError, match="needs positive="):
        normalize_plates(lay, method="percent_inhibition", negative="neg")
    with pytest.raises(ValueError, match="is not a control"):
        normalize_plates(lay, method="percent_control", negative="dmso")
    with pytest.raises(ValueError, match="method must be one of"):
        normalize_plates(lay, method="loess")


def test_scores_find_the_hits_despite_position_effects():
    lay = _screen(noise=2.0)
    for method in ("robust_zscore", "bscore"):
        got = normalize_plates(lay, method=method)
        score = {r["cmpd"]: r[f"y_{method}"] for r in got.rows if r["role"] == "sample"}
        assert set(sorted(score, key=score.get)[:4]) == {3, 50, 90, 140}
    inert = [v for k, v in score.items() if k not in (3, 50, 90, 140)]
    assert np.std(inert) < 1.5 and max(np.abs(inert)) < 6
    assert max(score[k] for k in (3, 50, 90, 140)) < -8
    z = normalize_plates(lay, method="zscore")
    one = [r["y_zscore"] for r in z.rows if r["plate"] == 1 and r["role"] == "sample"]
    assert np.mean(one) == pytest.approx(0) and np.std(one, ddof=1) == pytest.approx(1)


def test_quality():
    lay = plate_layout([{"a": 1}], wells=24, controls={"pos": 3, "neg": 3}, seed=0)
    values = {"pos": iter([9.0, 10, 11]), "neg": iter([1.0, 2, 3]), "sample": iter([5.0])}
    grid = np.full((4, 6), np.nan)
    for r in lay.rows:
        grid[lay._index(r)[1:]] = next(values[r["role"]])
    data = lay.with_response(grid)
    (q,) = plate_quality(data, positive="pos", negative="neg")
    assert q["z_prime"] == pytest.approx(1 - 6 / 8)
    assert q["z_prime"] == pytest.approx(z_prime(data, positive="pos", negative="neg")[1])
    assert q["robust_z_prime"] == pytest.approx(1 - 6 * 1.4826 / 8)
    assert q["ssmd"] == pytest.approx(8 / math.sqrt(2))
    assert q["signal_to_background"] == pytest.approx(5)
    assert (q["cv_positive"], q["cv_negative"]) == pytest.approx((10, 50))


# ---------------------------------------------------------------- dose-response


def _curves(lay, ec50, noise, seed, bowl=0.0):
    rng = np.random.default_rng(seed)
    grids = np.full((lay.n_plates, *lay.shape), np.nan)
    for r in lay.rows:
        p, i, j = lay._index(r)
        if r["role"] == "sample":
            s = r["dose"] ** 1.2 / (r["dose"] ** 1.2 + ec50[r["cmpd"]] ** 1.2)
        else:
            s = float(r["role"] == "kill")
        u, v = (2 * k / (m - 1) - 1 for k, m in zip((i, j), lay.shape))
        grids[p, i, j] = 100 - 90 * s + bowl * (u * u + v * v) + 5 * p + rng.normal(scale=noise)
    return lay.with_response(grids)


def _layout(seed=0, **kw):
    runs = [{"cmpd": c, "dose": d} for c in "abcde" for d in DOSES]
    return plate_layout(runs, replicates=2, controls={"dmso": 6, "kill": 6}, seed=seed, **kw)


EC50 = dict(zip("abcde", (0.05, 0.1, 0.4, 1.0, 2.0)))


def test_curves_are_recovered_exactly_under_a_bowl():
    data = _curves(_layout(), EC50, 1e-7, 0, bowl=-20)
    fit = dose_response(data, dose="dose", group="cmpd")
    assert fit.sigma < 1e-5
    assert [c["cmpd"] for c in fit.curves] == list("abcde")
    for c in fit.curves:
        assert c["ec50"] == pytest.approx(EC50[c["cmpd"]], rel=1e-5)
        assert c["hill"] == pytest.approx(1.2, rel=1e-5)
        assert c["bottom"] - c["top"] == pytest.approx(90, rel=1e-5)
        assert c["note"] == "" and c["n"] == 16
    assert fit.predict([EC50["a"]])[0] == pytest.approx(
        (fit.curves[0]["top"] + fit.curves[0]["bottom"]) / 2
    )
    assert "cmpd=a" in str(fit)


def test_confidence_limits_cover_the_truth():
    lay, hits, total = _layout(), 0, 0
    for seed in range(60):
        data = _curves(lay, EC50, 5.0, seed, bowl=-20)
        fit = dose_response(
            data, dose="dose", group="cmpd", shared=["bottom", "top"],
            use_controls={"dmso": "bottom", "kill": "top"},
        )  # fmt: skip
        for c in fit.curves:
            hits += c["ec50_low"] <= EC50[c["cmpd"]] <= c["ec50_high"]
            total += 1
    assert 0.90 < hits / total < 0.985


def test_untrustworthy_curves_are_flagged():
    data = _curves(_layout(), {**EC50, "e": 500.0}, 1.0, 0)
    fit = dose_response(data, dose="dose", group="cmpd", position=())
    note = {c["cmpd"]: c["note"] for c in fit.curves}
    assert note["e"] and not note["b"]


def test_dose_response_errors():
    data = _curves(_layout(), EC50, 1.0, 0)
    with pytest.raises(ValueError, match="not in the layout"):
        dose_response(data, dose="conc")
    with pytest.raises(ValueError, match="cannot share"):
        dose_response(data, dose="dose", group="cmpd", shared="ec50")
    with pytest.raises(ValueError, match="named in shared"):
        dose_response(data, dose="dose", group="cmpd", use_controls={"dmso": "bottom"})
    few = plate_layout([{"dose": d} for d in (1.0, 2.0)], wells=24, replicates=5)
    few = few.with_response(np.ones((4, 6)))
    with pytest.raises(ValueError, match="needs at least 4"):
        dose_response(few, dose="dose")
