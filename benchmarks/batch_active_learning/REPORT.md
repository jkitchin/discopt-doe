# Choosing a plate-sized batch

`optimize_round` proposes a batch in one of two ways. `batch_strategy="fantasy"` picks
greedily by the acquisition function, adding each pick back into the surrogate with its
predicted mean. `batch_strategy="thompson"` draws one plausible response surface per pick
from the surrogate's joint posterior and takes its best candidate
([Hernandez-Lobato et al. 2017](https://proceedings.mlr.press/v70/hernandez-lobato17a.html)).
This measures what the choice is worth.

## The two failures of mean imputation at plate size

Both are reproduced in `docs/notebooks/active-learning.ipynb`, on 48 runs proposed at once
from the same 24-run campaign:

| | mean imputation | Thompson sampling |
| --- | --- | --- |
| Surrogate fits | one per pick (48) | one |
| Time | 11.1 s | 0.5 s |
| Score of pick 1 | 9.70e-03 | -5.78e-03 |
| Score of pick 24 | 2.83e-16 | -1.10e-01 |
| Score of pick 48 | 9.27e-57 | -1.72e-01 |

The imputed means flatten expected improvement: by the 24th pick it is 1e-13 of what it was,
so the rest of the plate is filled by a criterion that can no longer tell its candidates
apart. (Thompson scores are sampled responses, not improvements, so only their spread is
comparable.)

## Does the better-behaved criterion find better optima?

    uv run python benchmarks/batch_active_learning/run.py        # ~10 min on 4 cores

A fixed budget of 96 runs after the same 16-run Sobol pilot, spent in rounds of 8, 24 or 96.
Readings are noisy, so what is scored is the *recommendation*: a GP fitted to everything
measured, its predicted optimum polished by L-BFGS, against the known true optimum. Lower is
better. Branin has 2 inputs, Hartmann6 has 6. The strategies share a pilot at each seed, so
the paired win counts, not the medians, are what to read.

### branin: regret of the recommendation after 96 runs, noise SD 0.5 (median [min, max] of 10 seeds)

| runs per batch | thompson | fantasy | random | seconds to propose |
| --- | --- | --- | --- | --- |
| 8 | 0.00878 [0.000947, 0.0202] | 0.00592 [0.000939, 0.0183] | 1.58 [0.0141, 2.97] | t 7, f 25 |
| 24 | 0.00684 [0.000469, 0.0191] | 0.00812 [0.00136, 0.0264] | 1.91 [1.55, 4.61] | t 2, f 22 |
| 96 | 0.00372 [0.000924, 0.0629] | 0.0101 [0.00205, 0.225] | 1.94 [0.54, 6.26] | t 0, f 20 |

* 8 per batch: Thompson had the lower regret in 4 of 10 seeds, by a factor of 0.85 on average.
* 24 per batch: Thompson had the lower regret in 5 of 10 seeds, by a factor of 2.04 on average.
* 96 per batch: Thompson had the lower regret in 7 of 10 seeds, by a factor of 2.29 on average.

### hartmann6: regret of the recommendation after 96 runs, noise SD 0.05 (median [min, max] of 10 seeds)

| runs per batch | thompson | fantasy | random | seconds to propose |
| --- | --- | --- | --- | --- |
| 8 | 0.0922 [0.0295, 0.684] | 0.182 [0.0262, 0.47] | 0.515 [0.258, 2.41] | t 7, f 39 |
| 24 | 0.141 [0.0295, 0.562] | 0.179 [0.0531, 0.726] | 0.478 [0.284, 1.13] | t 2, f 41 |
| 96 | 0.45 [0.192, 1.14] | 0.462 [0.0909, 1.39] | 0.746 [0.446, 1.11] | t 1, f 32 |

* 8 per batch: Thompson had the lower regret in 7 of 10 seeds, by a factor of 1.68 on average.
* 24 per batch: Thompson had the lower regret in 8 of 10 seeds, by a factor of 1.48 on average.
* 96 per batch: Thompson had the lower regret in 4 of 10 seeds, by a factor of 0.93 on average.

## What this says

* **Speed is the clear win.** One surrogate fit instead of one per pick: 20 to 40 times less
  time to propose a plate, and the gap grows with the batch size and with the number of runs
  already done, since each fit is cubic in them.
* **Accuracy is a wash.** Thompson sampling had the lower regret in 4 to 8 of 10 seeds
  depending on the cell, and the average ratio ranges from 0.85 (slightly worse) to 2.3
  (clearly better). Its median regret is the lower one in 5 of the 6 cells, but on this
  evidence the honest claim is "about as good, much faster", not "better". The flattened
  acquisition function does not hurt as much as it looks like it should, because by then the
  surrogate already knows roughly where to look.
* **Batch size costs far more than the batch rule.** On Hartmann6, twelve rounds of 8 reach a
  regret of 0.09; one round of 96 reaches 0.45, barely ahead of 0.75 for a random design. A
  single round cannot react to anything it measures, and no batch rule repairs that. On the
  2-input Branin the same comparison is nearly free (0.009 against 0.004). So the cost of
  committing a whole plate at once rises steeply with the number of factors: with many
  factors, prefer several smaller plates, or screen first.
* **Both beat a random design by 100 to 500 times in regret** on Branin, and by 1.5 to 5
  times on Hartmann6 -- except for one round of 96 in 6 inputs, where active learning is
  worth little.

## Caveats

* Ten seeds, two test functions, one surrogate (`"gp"`), one acquisition function (expected
  improvement) and a 2048-point candidate pool. The functions are smooth and noise is
  Gaussian with a known scale; a real assay is neither.
* The regret of a recommendation depends on the model that recommends, so part of what is
  measured is the GP's fit, not only where the runs were placed.
* Mean imputation was run as the library implements it: greedy expected improvement with the
  mean imputed. Other batch rules (local penalization, q-EI by Monte Carlo, a determinantal
  point process) are not implemented and were not compared.
