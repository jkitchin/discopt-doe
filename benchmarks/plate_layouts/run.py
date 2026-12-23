"""What a plate layout, and adjusting for position, are worth.

Four layouts of the same wells, each analysed with and without position terms, under
simulated plate effects. The effects are not of the form the analysis assumes: the bowl is
a power of the distance to the centre, which neither additive rows and columns nor a
quadratic surface reproduces exactly.

    uv run python benchmarks/plate_layouts/run.py

Everything here is computed with this package. The reference layouts are coded below; no
other layout software is run.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from discopt.doe import dose_response, plate_analysis, plate_layout

DOSES = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
N_LAYOUTS, N_NOISE = 12, 8


def refill(layout, order):
    """The same contents in another order of the filled wells."""
    place = ("plate", "well", "row", "column")
    rows = [{**layout.rows[k], **{c: w[c] for c in place}} for w, k in zip(layout.rows, order)]
    return replace(layout, rows=rows)


def layouts(design, seed, **kw):
    """name -> layout, on the same wells."""
    ours = plate_layout(design, seed=seed, **kw)
    yield "balanced", ours
    yield "random", plate_layout(design, seed=seed, balance=False, **kw)
    rng = np.random.default_rng(seed)
    order = np.array(rng.permutation(len(ours.rows)))
    # Controls in the outer columns, samples at random: the common border layout.
    edge = np.argsort([min(w["column"], 13 - w["column"]) for w in ours.rows], kind="stable")
    control = np.array([ours.rows[k]["role"] != "sample" for k in order])
    border = np.empty(len(order), dtype=int)
    border[edge] = np.concatenate([order[control], order[~control]])
    yield "border controls", refill(ours, border)
    # Conditions in order along the rows, as pipetted by hand.
    by_row = sorted(range(len(order)), key=lambda k: ours.rows[k]["condition"] or 10**6)
    yield "in order", refill(ours, by_row)


def field(layout, kind):
    out = []
    for r in layout.rows:
        _, i, j = layout._index(r)
        u, v = 2 * i / (layout.shape[0] - 1) - 1, 2 * j / (layout.shape[1] - 1) - 1
        out.append({
            "none": 0.0,
            "gradient": u + 2 * v,
            "bowl": -3.0 * ((u * u + v * v) / 2) ** 1.5 * 2,
        }[kind])  # fmt: skip
    return np.array(out)


def read(layout, y):
    grid = np.full((layout.n_plates, *layout.shape), np.nan)
    for r, v in zip(layout.rows, y):
        grid[layout._index(r)] = v
    return layout.with_response(grid)


def one(seed):
    """Squared errors: (experiment, plate effect, layout, analysis) -> list."""
    out = defaultdict(list)
    rng = np.random.default_rng(1000 + seed)
    screen = [{"t": k} for k in range(20)]
    curves = [{"cmpd": c, "dose": d} for c in range(5) for d in DOSES]
    logs = np.linspace(-1.2, 0.8, 5)
    for kind in ("none", "gradient", "bowl"):
        for name, lay in layouts(screen, seed, replicates=4, controls={"ref": 16}):
            f = field(lay, kind)
            for _ in range(N_NOISE):
                data = read(lay, f + rng.normal(size=len(f)))
                for how, pos in (("ignored", ()), ("row + column", ("row", "column")),
                                 ("surface", ("surface",))):  # fmt: skip
                    try:
                        fit = plate_analysis(data, position=pos, use_controls=["ref"])
                        d = [fit.difference(k, "ref")["difference"] for k in range(1, 21)]
                    except ValueError:
                        d = [np.nan]
                    out["difference from control", kind, name, how].append(np.mean(np.square(d)))
        for name, lay in layouts(curves, seed, replicates=2, controls={"dmso": 8, "kill": 8}):
            f = field(lay, kind)
            truth = np.array([
                float(r["role"] == "kill") if r["role"] != "sample"
                else r["dose"] / (r["dose"] + 10 ** logs[r["cmpd"]]) for r in lay.rows
            ])  # fmt: skip
            for _ in range(N_NOISE):
                data = read(lay, 10 - 10 * truth + f + rng.normal(size=len(f)))
                for how, pos in (("ignored", ()), ("surface", ("surface",))):
                    fit = dose_response(data, dose="dose", group="cmpd", position=pos,
                                        shared=["bottom", "top"],
                                        use_controls={"dmso": "bottom", "kill": "top"})  # fmt: skip
                    err = np.array([c["log10_ec50"] for c in fit.curves]) - logs
                    # A curve that failed counts as one decade.
                    err = np.minimum(np.abs(err), 1.0)
                    out["log10 EC50", kind, name, how].append(np.mean(err**2))
    return dict(out)


def main() -> None:
    total = defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for part in pool.map(one, range(N_LAYOUTS)):
            for k, v in part.items():
                total[k] += v
    print(f"RMS error, {N_LAYOUTS} layouts x {N_NOISE} noise draws (noise SD 1)\n")
    print("| estimate | plate effect | layout | position ignored | row + column | surface |")
    print("| --- | --- | --- | --- | --- | --- |")
    for what, kind, name in dict.fromkeys(k[:3] for k in total):
        cells = []
        for how in ("ignored", "row + column", "surface"):
            v = total.get((what, kind, name, how))
            bad = v is None or np.isnan(v).any()
            cells.append("-" if bad else f"{np.sqrt(np.mean(v)):.3f}")
        print(f"| {what} | {kind} | {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
