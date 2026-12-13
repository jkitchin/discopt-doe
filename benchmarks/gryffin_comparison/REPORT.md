# `optimize_round` and Gryffin: categorical factors with descriptors

Gryffin (Häse, Aldeghi, Hickman, Roch and Aspuru-Guzik, *Appl. Phys. Rev.* **8**,
031406, 2021, [doi:10.1063/5.0048164](https://doi.org/10.1063/5.0048164),
[arXiv:2003.12127](https://arxiv.org/abs/2003.12127)) is a Bayesian optimizer for
categorical variables that uses descriptors of the options. This report says what
`optimize_round` took from it, how well that works, and what Gryffin still does
that we do not.

**Gryffin was not run.** Its PyPI package did not build on the machine used here
(the bundled C code failed to compile). Everything attributed to Gryffin below is
from the paper. Our numbers are for our own reimplementation of its style of
benchmark, so compare the *pattern*, not the percentages.

## Method

`run.py` minimizes three surfaces over two categorical variables with 21 options
each (441 candidates), one run at a time from 5 random runs, through a real
workbook. Option labels are shuffled, so only a descriptor can reveal their order.
The score is the paper's: the share of candidates measured by the time the global
optimum is measured (lower is better; random order averages about 50 %).

The paper describes its surfaces but gives no formulas. Ours follow the
descriptions: a parabola (`dejong`), a funnel in a rippled plain (`ackley`) and a
linear `slope`. Each variable has one descriptor, with an exact Pearson
correlation ρ to the true order. Four modes:

- **onehot-repeats**: the previous behaviour, which could propose a run again.
  Stopped at 150 runs (34 %).
- **onehot**: names only, no repeats. The counterpart of Gryffin's *naive* mode.
- **descriptors**: descriptors plus one-hot columns, the new default. The
  counterpart of Gryffin's *static* mode.
- **descriptors-only**: `level_effects=False`.

## Results

Mean % of candidates explored ± standard error, 20 seeds. Every campaign found the
optimum except where a count is given.

With an ideal descriptor (ρ = 1):

| surface | onehot-repeats | onehot    | descriptors | descriptors-only |
|---------|----------------|-----------|-------------|------------------|
| dejong  | > 27 (6/20)    | 7.3 ± 0.7 | 3.7 ± 0.2   | 2.1 ± 0.1        |
| ackley  | > 32 (2/20)    | 7.9 ± 0.7 | 3.9 ± 0.5   | 2.8 ± 0.2        |
| slope   | > 31 (3/20)    | 7.0 ± 0.5 | 1.5 ± 0.0   | 1.4 ± 0.0        |

With worse descriptors, on `slope` (one-hot: 7.0 ± 0.5):

| ρ   | descriptors | descriptors-only |
|-----|-------------|------------------|
| 0.9 | 2.7 ± 0.2   | 5.4 ± 1.6        |
| 0.8 | 3.9 ± 0.4   | 9.3 ± 2.4        |
| 0.5 | 6.3 ± 0.7   | 17.6 ± 3.3       |
| 0.2 | 6.9 ± 0.7   | 21.9 ± 3.8       |
| 0.0 | 8.0 ± 0.6   | 28.4 ± 3.8       |

What this shows:

1. **Repeats were the larger problem.** The old behaviour usually failed to reach
   the optimum within 150 runs, because it kept proposing runs it already had.
   This was measured for names only; repeats with descriptors were not tested.
2. **Good descriptors cut the runs by a factor of 2 to 5.**
3. **Keeping the one-hot columns is cheap insurance.** With them, useless
   descriptors cost about what one-hot costs. Without them, a level cannot differ
   from what its descriptors predict, and the search is about four times slower
   than one-hot at ρ = 0. The price is a slower search when descriptors are perfect, which
   real ones are not. Hence the default.

## Next to the paper's numbers

- **Synthetic surfaces.** The paper fits the explored share of static Gryffin as
  `y = a x^(-g)` for `x` options per variable: Ackley 2.34 and 1.25, Dejong 2.04
  and 1.27. If `y` is a fraction, 21 options gives about 5 % and 4 %. Ours are 3.9 %
  and 3.7 %. That is the same range, and no more can be said: the surfaces, the
  starting runs and possibly the descriptors' form differ.
- **Descriptor quality.** In the paper's slope study (51 options), static
  descriptors beat naive at a correlation of 0.80 or more and are comparable below,
  with more variance; dynamic ones beat naive from 0.10. Our default clearly beats
  one-hot down to 0.8 and is comparable from 0.5 down, so it behaves like the static
  mode.
- **Applications.** The paper also reports non-fullerene acceptors (4,216
  candidates: naive about 11 %, static 8.7 %, dynamic 6.9 %), perovskites (192
  candidates) and Suzuki coupling. We did not reproduce these.

## Features

- Options treated as equally different
  - Gryffin: yes (*naive*). discopt-doe: yes (`categorical=`).
- Descriptors that make options similar
  - Gryffin: yes (*static*). discopt-doe: yes (`descriptors=`).
- Learning new combinations of descriptors during the campaign
  - Gryffin: yes (*dynamic*), which also indicates which descriptors matter.
  - discopt-doe: **no**. The GP can weight the descriptors it is given, one
    length-scale each, but cannot combine them.
- Mixed categorical and continuous factors
  - Both.
- Several objectives
  - Gryffin: Chimera, a ranking of objectives with tolerances.
  - discopt-doe: ParEGO, which maps the Pareto front. A strict ranking with
    tolerances is **not** available.
- Batches
  - Gryffin: built in, through a sampling parameter. discopt-doe: greedy picks
    with imputed results.
- Unknown constraints (failed runs)
  - Not covered in the paper. discopt-doe: `infeasible_runs=`,
    `feasibility_column=`.
- Surrogate
  - Gryffin: kernel density estimate from a Bayesian neural network.
  - discopt-doe: a Gaussian process by default, or any object with a mean and a
    standard deviation. GP cost grows with the cube of the number of runs.

## Reproduce

```bash
uv run python benchmarks/gryffin_comparison/run.py            # 20 seeds
uv run python benchmarks/gryffin_comparison/run.py --seeds 4  # quick look
```

Output is in `results/summary.txt`; `results/runs.json` has every campaign.
