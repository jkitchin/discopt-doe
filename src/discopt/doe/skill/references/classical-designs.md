# discopt-doe classical and space-filling designs: reference

Details that the skill body only summarizes. Read the section you need.

## Doehlert designs

- **Doehlert factor order**: the first factor gets 5 levels, the last 3, the
  rest 7. Put the factor to resolve best in the middle, the hardest to change last.
- **Move onto the best run** (when it is on the edge; at the centre, use
  `canonical_analysis`): `shift_doehlert(design, new_center, limits=...)` /
  `discopt doe shift WB -o NEW --to-best max` (or `--center NAME=VALUE`,
  `--limit NAME:LO:HI`). It shares `2k` points with the old design, so
  `k**2 - k + 1` are new, plus extra centre replicates (5 for two factors at the default 3).
- **Add a factor** held at its midpoint in the old runs: `add_doehlert_factor(design,
  name, bounds)` / `discopt doe add-factor WB -o NEW --input NAME:LB:UB`;
  every old run is reused and `2(k + 1)` are new.
- Both return a `DoehlertUpdate` (`design`, `new_runs`, `reused_runs`, `offset`,
  `center`, `left_out`). Reused rows hold **lattice coordinates**, not the
  settings the run was made at; `source` names the previous row, so fit with
  its measured settings (the workbook commands copy them).

## Space-filling designs

`f` is a `{name: (lb, ub)}` mapping. All return a `ClassicalDesign`
(`.rows`, `.to_matrix()`, `.to_unit_matrix()`, `.design_rows()`, `.metrics()`).

- **MaxPro** (Joseph, Gul & Ba 2015) minimizes
  `psi = (mean over pairs of prod_l 1/(x_il - x_jl)^2)^(1/k)`. The penalty blows
  up when two runs nearly agree in *any* factor, so runs stay apart in every
  projection onto a subset of the factors. A maximin design only guarantees
  distance in the full space. The default polishes continuously, which pushes
  runs toward the faces and raises the centred discrepancy; `latin=True` (or
  `latin_hypercube_design(..., optimize="maxpro")`) keeps one run per stratum.
  The polish costs `O(n^2 k)` per iteration; above 200 runs it is skipped with
  a warning unless `polish_iter=` (CLI `--polish-iter`) is given.
  The geometric gain is reliable; a better surrogate is likely but not
  guaranteed, so do not promise it. Every factor must be continuous: the
  extension to nominal factors (MaxProQQ, Joseph, Gul & Ba 2020) is not
  implemented.
- **Uniform design** (Fang 1980; Wang & Fang 1981): U-type, so each factor takes `levels`
  equally spaced values at `(2l-1)/(2q)` on the unit scale (never the bounds
  themselves), each used `n/levels` times. `levels` must divide `n`; default
  `levels = n`. `discrepancy="centered"` (default, matches published tables),
  `"wrap-around"`, or `"mixture"` (the modern recommendation). With few levels
  it is less uniform than a continuous Latin hypercube; that is the price of
  the restriction, so only choose few levels when the equipment requires it.
  A quadratic basis needs `levels >= 3`: with 2 levels `x^2` is collinear with
  `x` and the intercept, and the CLI refuses it.
- **Comparing designs**: `space_filling_metrics(design)` returns
  `min_distance`, `mean_min_distance`, `phi_p`, `centered_discrepancy`,
  `max_projection_gap` and `maxpro` (smaller is better; `inf` when two runs share
  a factor value, as in any factorial). `design_discrepancy(design,
  method="centered"|"wrap-around"|"mixture")` gives one discrepancy. Pass
  `bounds=[(lb, ub), ...]` for a raw matrix in natural units.
- These are classical templates: the workbook records `--basis linear|quadratic`
  (default linear), so `discopt doe fit` and `discopt doe extend` work on them.
  `n` must reach the basis size (a 3-factor quadratic has 10 coefficients);
  `discopt doe new` refuses a Latin hypercube, MaxPro or uniform design whose
  runs cannot estimate its basis, so pick `n` and `--basis` together.

## Supersaturated screening

`new` reports the design's E(s²) efficiency and `max |s_ij|`. `screen` prints
the selected factors with their effects and a ready-to-run `discopt doe new
factorial-2level ...` command for the confirmation experiment. `anova`, `fit`
and `extend` refuse a supersaturated workbook and point to `screen`. `screen`
also runs on the other two-level templates.

`supersaturated_matrix(n_runs, n_factors, seed=0)` returns just the coded ±1
matrix, without factor names.

- `n_runs` must be even, at least 6, and at most the number of factors
  (and `n` runs hold at most C(n, n/2)/2 distinct factors: 10 in 6 runs, 35
  in 8). With
  fewer factors than runs, use `plackett_burman_design` instead.
- With exactly `2n - 2` factors and 6, 10, 12, 14, 16, 22 or 24 runs, Lin's
  half-Hadamard construction gives `efficiency == 1.0`. Elsewhere, report
  `efficiency` as "against a lower bound that is not always attainable": 1.0
  proves optimality, but a lower value does not prove the design is poor
  (8 factors in 8 runs cannot beat 0.75). Report `max_abs_s` too; a
  `max_abs_s` near `n_runs` means two factors are hard to tell apart.
- Size the design so you expect **at most about `n_runs // 4` active
  factors** (the package's own simulations; Marley & Woods 2010 put the limit
  at `n_runs / 3`). In simulations with effects of 4-7 noise SDs, a 12-run,
  22-factor design found 88% of 3 active factors but 63% of 4 (`n_runs // 3`,
  the default `max_active`); a 16-run, 30-factor design found 94% of 4. If
  more could matter, recommend more runs. In 6 runs expect to find one
  factor: AICc's small-sample penalty almost never allows two there.
- With nothing active, the default (pruning at `0.01 / k`) reports a factor
  in about 3-4% of experiments. Say so when `screen` finds one factor with a
  modest effect: confirmation is what settles it.
- Missed factors are not only small ones: correlated columns can hide a large
  effect. Always recommend the confirmation experiment `screen` prints. With
  one factor selected there is no factorial to run; it prints advice to
  compare its two levels with replicates instead.
- **An empty result is not "nothing is active".** Read the warnings
  (`lasso_screening`) or `notes` (`screen` JSON / summary) before reporting
  one. A note that the cap hides a larger model means more factors than
  `max_active` are active: rerun with the `max_active` it names. A note that
  pruning removed every selected factor (also the usual outcome under pure
  noise) means look at the unpruned model (`--no-prune` / `prune=None`) and
  recommend more runs. Even with no note, an empty screen only says that
  these runs could not pick factors out; with about `n_runs - 4` or more
  active factors nothing can be fit.
- `prune=None` keeps every factor AICc chose: more power, but typically one
  or more inert factors per experiment. A looser `prune` (e.g. `0.05 / k`)
  finds a few more factors near `n_runs // 3` active, at the cost of a
  factor reported in about a quarter of pure-noise 12-run experiments.
  `selection="bic"` or `"ebic"` replace AICc.
- `effect` is HIGH mean minus LOW mean, as in `effects_estimates`. The refit
  `p` values ignore the selection step, so present them as a ranking, not a
  significance test. Do not use `effects_estimates` or `anova_report` on a
  supersaturated design: its columns are not orthogonal.
- Always recommend a small **confirmation experiment** on the selected
  factors (e.g. a fractional factorial), since a missed or spurious factor
  is likely when effects are small relative to noise.
- Worked example: `docs/notebooks/supersaturated-designs.ipynb`.
