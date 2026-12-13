"""One-hot and descriptor-guided ``optimize_round`` on Gryffin-style benchmarks.

Haese et al. (2021), Appl. Phys. Rev. 8, 031406, score optimizers of categorical
variables by the fraction of the candidate space explored before the global
optimum is measured. This script scores ``optimize_round`` the same way, on
categorical surfaces written to match the paper's *descriptions* (the paper gives
no formulas), so the numbers are comparable in kind, not head to head. Gryffin
itself is not run. See REPORT.md.

    uv run python benchmarks/gryffin_comparison/run.py            # ~20 min on 10 cores
    uv run python benchmarks/gryffin_comparison/run.py --seeds 4  # quick look
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import itertools
import json
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from discopt.doe.optimize import optimize_round
from discopt.doe.workbook import InputSpec, Workbook

N_OPTIONS = 21
N_START = 5
CORRELATIONS = (1.0, 0.9, 0.8, 0.5, 0.2, 0.0)
OUT = Path(__file__).parent / "results"


def surface(name: str) -> np.ndarray:
    """``(21, 21)`` responses to minimize, indexed by the reference ordering."""
    u = np.linspace(-1.0, 1.0, N_OPTIONS)
    a, b = np.meshgrid(u, u, indexing="ij")
    if name == "dejong":  # generalized parabola, one minimum at the centre
        return a**2 + b**2
    if name == "ackley":  # narrow funnel in a rippled plain
        x, y = 4.0 * a, 4.0 * b
        return (
            -20.0 * np.exp(-0.2 * np.sqrt(0.5 * (x**2 + y**2)))
            - np.exp(0.5 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y)))
            + 20.0
            + np.e
        )
    if name == "slope":  # linear in the index, minimum in a corner
        return (a + b + 2.0) / 2.0
    raise ValueError(name)


def descriptor(rho: float, rng: np.random.Generator) -> np.ndarray:
    """One number per option whose Pearson correlation with the ordering is exactly ``rho``."""
    z = np.arange(N_OPTIONS, dtype=float)
    z = (z - z.mean()) / z.std()
    e = rng.normal(size=N_OPTIONS)
    e -= e.mean()
    e -= (e @ z) / (z @ z) * z
    e /= e.std()
    return rho * z + np.sqrt(max(1.0 - rho**2, 0.0)) * e


def campaign(job: tuple[str, str, float | None, int]) -> dict:
    """Run one sequential campaign; return the runs used to reach the optimum."""
    name, mode, rho, seed = job
    warnings.filterwarnings("ignore")
    truth = surface(name)
    best = float(truth.min())
    # Labels are shuffled, so nothing but a descriptor can reveal the ordering.
    rng = np.random.default_rng(seed)
    labels = {f: [f"{f}{i:02d}" for i in rng.permutation(N_OPTIONS)] for f in "ab"}
    index = {f: {lab: i for i, lab in enumerate(labels[f])} for f in "ab"}
    kwargs: dict = {"categorical": {f: sorted(labels[f]) for f in "ab"}}
    if mode.startswith("descriptors"):
        assert rho is not None
        kwargs["level_effects"] = mode == "descriptors"
        kwargs["descriptors"] = {
            f: {lab: [v] for lab, v in zip(labels[f], descriptor(rho, rng))} for f in "ab"
        }
    kwargs["allow_repeats"] = mode == "onehot-repeats"

    def measure(d: dict) -> float:
        return float(truth[index["a"][d["a"]], index["b"][d["b"]]])

    pool = list(itertools.product(kwargs["categorical"]["a"], kwargs["categorical"]["b"]))
    cap = len(pool) if mode != "onehot-repeats" else 150
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "w.xlsx"
        Workbook.create(
            path,
            template=None,
            template_args={},
            input_specs=[InputSpec("a", 0.0, 1.0), InputSpec("b", 0.0, 1.0)],
            criterion="custom",
            measurement_error=0.1,
            seed=0,
            response_name="y",
        )
        wb = Workbook.open(path)
        column = [c.value for c in wb._wb["runs"][1]].index("y") + 1

        def fill(designs: list[dict]) -> float:
            sheet = wb._wb["runs"]
            values = [measure(d) for d in designs]
            for row, value in zip(
                range(sheet.max_row - len(designs) + 1, sheet.max_row + 1), values
            ):
                sheet.cell(row=row, column=column, value=value)
            return min(values)

        start = [pool[i] for i in rng.choice(len(pool), N_START, replace=False)]
        designs = [{"a": a, "b": b} for a, b in start]
        wb.append_runs(0, designs)
        found, n = fill(designs), N_START
        while found > best + 1e-9 and n < cap:
            result = optimize_round(wb, criterion="minimize", seed=seed, **kwargs)
            found = min(found, fill(result.next_designs))
            n += 1
    return {
        "surface": name,
        "mode": mode,
        "rho": rho,
        "seed": seed,
        "runs": n,
        "found": bool(found <= best + 1e-9),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    cases: list[tuple[str, str, float | None]] = []
    for name in ("dejong", "ackley", "slope"):
        cases += [(name, "onehot-repeats", None), (name, "onehot", None)]
        cases += [(name, "descriptors", 1.0), (name, "descriptors-only", 1.0)]
    for mode in ("descriptors", "descriptors-only"):
        cases += [("slope", mode, rho) for rho in CORRELATIONS[1:]]
    jobs = [(*case, seed) for case in cases for seed in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(campaign, jobs))

    OUT.mkdir(exist_ok=True)
    (OUT / "runs.json").write_text(json.dumps(rows) + "\n")
    total = N_OPTIONS**2
    lines = [
        f"{total} candidates, {N_START} random starting runs, {args.seeds} seeds",
        "explored % = runs until the optimum was measured / candidates",
        "",
        f"{'surface':8} {'mode':16} {'rho':>4} {'found':>6} {'mean %':>7} {'sem':>5} {'median':>7}",
    ]
    for name, mode, rho in cases:
        sel = [r for r in rows if (r["surface"], r["mode"], r["rho"]) == (name, mode, rho)]
        pct = 100.0 * np.array([r["runs"] for r in sel]) / total
        found = sum(r["found"] for r in sel)
        sem = pct.std(ddof=1) / np.sqrt(len(pct)) if len(pct) > 1 else float("nan")
        mark = ">" if found < len(sel) else " "
        lines.append(
            f"{name:8} {mode:16} {'' if rho is None else rho:>4} {found:>3}/{len(sel)} "
            f"{mark}{pct.mean():6.1f} {sem:5.1f} {np.median(pct):7.1f}"
        )
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
