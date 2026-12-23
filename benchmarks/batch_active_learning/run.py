"""How to spend a fixed budget of runs when they come a plate at a time.

A fixed budget of runs after the same pilot design, spent in rounds of 8, 24 or 96, with
each batch chosen by mean imputation or by Thompson sampling (`batch_strategy`). The
question a plate user has is not only which rule is better, but how much is lost by having
to commit 96 runs at once instead of 8.

    uv run python benchmarks/batch_active_learning/run.py [--quick] [--seeds N]

Readings are noisy, so what is reported is the regret of the *recommendation*: after each
round a GP is fitted to everything measured so far, and the run it predicts to be best is
scored against the true optimum. (The best reading alone would reward luck, and with enough
runs a random design wins that game.) Lower is better, on the function's own scale. The
surrogate knows nothing of the functions; it is the ``"gp"`` preset throughout.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

import numpy as np

from discopt.doe.optimize import optimize_round
from discopt.doe.workbook import InputSpec, Workbook

BUDGET = 96  # one 96-well plate, spent in one go or in smaller rounds
BATCHES = (8, 24, 96)
STRATEGIES = ("thompson", "fantasy", "random")


def branin(X: np.ndarray) -> np.ndarray:
    """2 inputs, 3 global minima of 0.3979 (Dixon & Szego 1978); here negated."""
    x, y = X[:, 0], X[:, 1]
    b, c = 5.1 / (4 * np.pi**2), 5 / np.pi
    return -((y - b * x**2 + c * x - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x) + 10)


branin.bounds = [(-5.0, 10.0), (0.0, 15.0)]
branin.best = -0.397887
branin.noise = 0.5  # the optimum cannot be read off a single lucky run

_A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14],
               [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])  # fmt: skip
_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                      [2348, 1451, 3522, 2883, 3047, 6650],
                      [4047, 8828, 8732, 5743, 1091, 381]])  # fmt: skip


def hartmann6(X: np.ndarray) -> np.ndarray:
    """6 inputs, one narrow global maximum of 3.3224. A hard case for any surrogate."""
    alpha = np.array([1.0, 1.2, 3.0, 3.2])
    inner = ((X[:, None, :] - _P[None, :, :]) ** 2 * _A[None, :, :]).sum(axis=2)
    return (alpha * np.exp(-inner)).sum(axis=1)


hartmann6.bounds = [(0.0, 1.0)] * 6
hartmann6.best = 3.32237
hartmann6.noise = 0.05

FUNCTIONS = {"branin": branin, "hartmann6": hartmann6}


def pilot(path: Path, fn, seed: int, n: int = 16) -> tuple[Workbook, np.ndarray]:
    """A Sobol pilot design, the same for every strategy at a given seed."""
    from scipy.stats import qmc

    names = [f"x{j}" for j in range(len(fn.bounds))]
    Workbook.create(
        path, template=None, template_args={},
        input_specs=[InputSpec(n, lo, hi) for n, (lo, hi) in zip(names, fn.bounds)],
        criterion="custom", measurement_error=0.0, seed=seed, response_name="y",
    )  # fmt: skip
    wb = Workbook.open(path)
    lo, hi = np.array(fn.bounds).T
    X = lo + (hi - lo) * qmc.Sobol(len(names), seed=seed).random(n)
    ids = wb.append_runs(0, [dict(zip(names, map(float, row))) for row in X])
    wb.record_responses(dict(zip(ids, map(float, measure(fn, X, np.random.default_rng(seed))))))
    wb.save()
    return wb, X


def measure(fn, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return fn(X) + rng.normal(0.0, fn.noise, len(X))


def recommendation_regret(wb: Workbook, fn, names: Sequence[str], seed: int) -> float:
    """How good the run the fitted model would recommend actually is."""
    from scipy.optimize import minimize
    from scipy.stats import qmc

    from discopt.doe.surrogate import coerce_surrogate

    rows = wb.completed_runs()
    X = np.array([[float(r[n]) for n in names] for r in rows])
    y = np.array([float(r["y"]) for r in rows])
    model = coerce_surrogate("gp", random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    lo, hi = np.array(fn.bounds).T
    pool = lo + (hi - lo) * qmc.Sobol(len(names), seed=seed + 7).random(4096)
    mean, _ = model.predict(pool)
    start = pool[int(np.argmax(mean))]
    # Polish, so the measure is not quantized by the pool: the recommendation is the
    # model's optimum, not the best point that happened to be sampled.
    best = minimize(
        lambda x: -float(model.predict(np.atleast_2d(x))[0][0]),
        start,
        method="L-BFGS-B",
        bounds=list(fn.bounds),
    )
    x = best.x if best.success and -best.fun > float(np.max(mean)) else start
    return float(fn.best - fn(np.atleast_2d(x))[0])


def one(job: tuple[str, int, str, int]) -> tuple[tuple, list[float], float]:
    """Regret after each round, and the seconds the proposals took."""
    name, batch, strategy, seed = job
    fn = FUNCTIONS[name]
    names = [f"x{j}" for j in range(len(fn.bounds))]
    lo, hi = np.array(fn.bounds).T
    rng = np.random.default_rng(1000 + seed)
    regret, spent = [], 0.0
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "opt.xlsx"
        wb, _ = pilot(path, fn, seed)
        for _ in range(BUDGET // batch):
            t0 = time.perf_counter()
            if strategy == "random":
                X = lo + (hi - lo) * rng.random((batch, len(names)))
                ids = wb.append_runs(
                    wb.next_batch_index(), [dict(zip(names, map(float, r))) for r in X]
                )
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out = optimize_round(
                        wb, batch_size=batch, batch_strategy=strategy, seed=seed, n_candidates=2048
                    )
                ids = out.new_run_ids
                X = np.array([[row[n] for n in names] for row in out.next_designs], dtype=float)
            spent += time.perf_counter() - t0
            wb.record_responses(dict(zip(ids, map(float, measure(fn, X, rng)))))
            wb.save()
            regret.append(recommendation_regret(wb, fn, names, seed))
    return job, regret, spent


def main() -> None:
    quick = "--quick" in sys.argv
    n_seeds = 2 if quick else 10
    if "--seeds" in sys.argv:
        n_seeds = int(sys.argv[sys.argv.index("--seeds") + 1])
    seeds = range(n_seeds)
    functions = ["branin"] if quick else list(FUNCTIONS)
    jobs = [
        (f, b, s, seed) for f in functions for b in BATCHES for s in STRATEGIES for seed in seeds
    ]
    done: dict[tuple, list] = defaultdict(list)
    times: dict[tuple, list] = defaultdict(list)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for (f, b, s, _), regret, spent in pool.map(one, jobs):
            done[f, b, s].append(regret)
            times[f, b, s].append(spent)
    print(f"{len(jobs)} runs of the loop in {time.perf_counter() - t0:.0f} s\n")
    for name in functions:
        fn = FUNCTIONS[name]
        print(
            f"### {name}: regret of the recommendation after {BUDGET} runs, noise SD "
            f"{fn.noise:g} (median [min, max] of {len(seeds)} seeds)\n"
        )
        print("| runs per batch | " + " | ".join(STRATEGIES) + " | seconds to propose |")
        print("| --- " * (len(STRATEGIES) + 2) + "|")
        for b in BATCHES:
            cells = []
            for s in STRATEGIES:
                final = [r[-1] for r in done[name, b, s]]
                cells.append(
                    f"{np.median(final):.3g} [{min(final):.3g}, {max(final):.3g}]" if final else "-"
                )
            per = [
                f"{s[0]} {np.median(times[name, b, s]):.0f}" for s in STRATEGIES if s != "random"
            ]
            print(f"| {b} | " + " | ".join(cells) + " | " + ", ".join(per) + " |")
        print()
        # The strategies share a pilot design at each seed, so compare them seed by seed:
        # with a handful of seeds the spread between seeds swamps the difference.
        for b in BATCHES:
            pairs = [
                (ts[-1], fa[-1])
                for ts, fa in zip(done[name, b, "thompson"], done[name, b, "fantasy"])
            ]
            wins = sum(ts < fa for ts, fa in pairs)
            ratio = np.exp(np.mean([np.log(fa / ts) for ts, fa in pairs if ts > 0 and fa > 0]))
            print(
                f"* {b} per batch: Thompson had the lower regret in {wins} of {len(pairs)} "
                f"seeds, by a factor of {ratio:.2f} on average."
            )
        print()


if __name__ == "__main__":
    main()
