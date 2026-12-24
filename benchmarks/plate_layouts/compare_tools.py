"""Score layouts made by other tools against `plate_layout` on the same problems.

    Rscript other_tools.R OUT TOOL PROBLEM      # designit, blocksdesign
    uv run python compare_tools.py OUT [WELLSHUFFLED_EXECUTABLE]

Every layout is scored in the same way, from the positions alone:

* efficiency: average variance of a difference between two conditions without position
  effects, over the same with them estimated (1 is perfect), for rows and columns and for a
  quadratic surface, both within plates;
* touching: pairs of adjacent wells, diagonals included, with the same content.
"""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from discopt.doe import PlateLayout, plate_layout
from discopt.doe.plate import _orthonormal, _position_matrix

# conditions, replicates, reference wells, plates, wells
PROBLEMS = {
    "8 x 12": (8, 12, 0, 1, 96),
    "20 x 4 + 16": (20, 4, 16, 1, 96),
    "24 x 12, 3 plates": (24, 12, 0, 3, 96),
    "88 x 4 + 32": (88, 4, 32, 1, 384),
}
SHAPE = {96: (8, 12), 384: (16, 24)}


def as_layout(cells, wells):
    """``(plate, row, column, content)``, counted from 1, as a PlateLayout."""
    names = {t: k + 1 for k, t in enumerate(sorted({c[3] for c in cells}))}
    rows = [
        {"plate": p, "well": "", "row": chr(64 + r), "column": c, "role": "sample",
         "condition": names[t], "run": 0, "t": t}
        for p, r, c, t in sorted(cells)
    ]  # fmt: skip
    return PlateLayout(rows, ("t",), SHAPE[wells], max(c[0] for c in cells))


def efficiency(layout, position):
    T = np.eye(max(r["condition"] for r in layout.rows))[[r["condition"] - 1 for r in layout.rows]]
    traces = []
    for N in (np.ones((len(T), 1)), _position_matrix(layout, layout.rows, position, True)[0]):
        Q = _orthonormal(N)
        R = T - Q @ (Q.T @ T)
        eig = np.linalg.eigvalsh(R.T @ R)[1:]
        traces.append((1 / eig).sum() if eig[0] > 1e-8 else np.inf)
    return traces[0] / traces[1]


def expected(problem):
    n, r, ref, _, _ = PROBLEMS[problem]
    return sorted([r] * n + ([ref] if ref else []))


def main() -> None:
    results = defaultdict(list)

    def add(problem, tool, layout, seconds):
        counts = np.bincount([r["condition"] for r in layout.rows])[1:]
        assert sorted(counts) == expected(problem), (problem, tool)
        assert len({layout._index(r) for r in layout.rows}) == len(layout.rows)
        results[problem, tool].append(
            (efficiency(layout, ("row", "column")), efficiency(layout, ("surface",)),
             layout.neighbour_pairs(), seconds)
        )  # fmt: skip

    for path in sorted(Path(sys.argv[1]).glob("*.csv")):
        tool, problem, _ = path.stem.split("__")
        with path.open() as fh:
            rows = list(csv.DictReader(fh))
        cells = [(int(r["plate"]), int(r["row"]), int(r["column"]), r["trt"]) for r in rows]
        add(problem, tool, as_layout(cells, PROBLEMS[problem][4]), float(rows[0]["seconds"]))

    for problem, (n, r, ref, plates, wells) in PROBLEMS.items():
        runs = [{"t": f"t{k:02d}"} for k in range(n)]
        for seed in range(1, 4):
            for tool, balance in (("discopt-doe", True), ("random", False)):
                t0 = time.perf_counter()
                lay = plate_layout(runs, wells=wells, replicates=r, n_plates=plates, seed=seed,
                                   controls={"ref": ref} if ref else None, balance=balance)  # fmt: skip
                seconds = time.perf_counter() - t0
                cells = [(x["plate"], ord(x["row"]) - 64, x["column"], x["t"] or "ref")
                         for x in lay.rows]  # fmt: skip
                add(problem, tool, as_layout(cells, wells), seconds)
            if len(sys.argv) > 2 and plates == 1:
                with tempfile.TemporaryDirectory() as tmp:
                    ids = [x["t"] for x in runs for _ in range(r)] + ["ref"] * ref
                    (Path(tmp) / "ids.txt").write_text("\n".join(ids) + "\n")
                    t0 = time.perf_counter()
                    subprocess.run(
                        [sys.argv[2], "shuffle", f"{tmp}/ids.txt", f"{tmp}/out.csv",
                         "--size", str(wells), "--seed", str(seed)],
                        check=True, capture_output=True,
                    )  # fmt: skip
                    seconds = time.perf_counter() - t0
                    grid = list(csv.reader(open(f"{tmp}/out.csv")))[1:]
                cells = [(1, i + 1, j + 1, v) for i, line in enumerate(grid)
                         for j, v in enumerate(line) if v and v != "None"]  # fmt: skip
                add(problem, "wellshuffled", as_layout(cells, wells), seconds)

    print("| problem | tool | rows + columns | surface | touching | seconds |")
    print("| --- | --- | --- | --- | --- | --- |")
    for problem in PROBLEMS:
        mine = {t: v for (p, t), v in results.items() if p == problem}
        for tool, v in sorted(mine.items(), key=lambda kv: -np.mean([x[0] for x in kv[1]])):
            a = np.mean(v, axis=0)
            print(f"| {problem} | {tool} | {a[0]:.3f} | {a[1]:.3f} | {a[2]:.1f} | {a[3]:.1f} |")


if __name__ == "__main__":
    main()
