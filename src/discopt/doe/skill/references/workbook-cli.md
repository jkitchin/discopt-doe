# discopt-doe workbook CLI: reference

Details for `discopt doe ...` that the skill body only summarizes. Read the
section you need.

## Mixed-level fractions and Taguchi designs

Mixed-level fractions and Taguchi robust designs are templates too (Python:
`generalized_subset_design`, `orthogonal_array_design`, `taguchi_design` +
`taguchi_analysis(rows, y, kind=..., design=tg)` for S/N ratios):
```bash
discopt doe new generalized-subset -o g.xlsx --levels cat:A,B,C --levels solv:w,x,y,z --reduction 2 [--subset 0 --subset 1]
discopt doe new orthogonal-array -o o.xlsx --levels T:50,65,80 --levels cat:A,B,C [--array L9]
discopt doe new taguchi -o t.xlsx --levels T:50,65,80 --levels P:1,2,3 --noise lot:L1,L2 --sn nominal
discopt doe anova t.xlsx [--sn larger]       # S/N response table + best levels + ANOVA
```
A Taguchi workbook needs `--noise` factors or `--replicates >= 2`; the example
above is 18 runs (L9 crossed with the 2-run full factorial of `lot`).
`--array`/`--outer-array full` forces a full factorial side. `new` refuses a
GSD whose runs cannot estimate every main effect (e.g. a two-factor GSD); for
a non-orthogonal GSD `anova` reports adjusted (least-squares) level means and
says so in its `notes`. Split-plot
and blocked factorials are Python-only. Analyse multi-level designs with
`anova`/`anova_report`, not `effects_estimates` (a two-level tool).
Lower-level helpers: `orthogonal_array("L18")` returns a raw 0-based array
(`orthogonal_array_catalog()` lists them), `is_orthogonal_array(a,
strength=2)` checks one, `generalized_subset_indices(n_levels, reduction)`
returns every complementary GSD subset as level-index rows (Surowiec et al.
2017), and `signal_to_noise(y, kind)` is one S/N ratio in dB
(`taguchi_analysis` computes them per control setting).

## The user's own model (`new symbolic`, `new module`)

`discopt doe new symbolic --expr '...' --param NAME=VALUE --input NAME:LB:UB`.
An existing `discopt.estimate.Experiment`, especially one with **several
responses per run** (species × phases, several assays), uses `new module`:
```bash
discopt doe new module --module pkg.mod:MyExperiment -o c.xlsx \
    --bounds pH:2:8 --params k1=0.5 --params k2=1.2 [--sigma RESP=0.03] --n 8
discopt doe fit c.xlsx                       # weighted LS over every measured response
discopt doe extend c.xlsx --n 10 [--batch-strategy greedy|joint|penalized]
```
- Response columns and their sigmas come from the `ExperimentModel`
  (`responses`, `measurement_error`). `--sigma NAME=VALUE` overrides one, and
  `--response`/`--error` are refused for a module.
- Every design input of the model needs a `--bounds NAME:LB:UB` whose name
  matches the model's `design_inputs` key. The module is looked up next to
  the workbook and in the working directory (no `PYTHONPATH` needed), so keep
  the model file beside the workbook.
- Tell the user to **leave unmeasured cells blank** and not to type 0. A run is
  "completed" once any response is filled in, and blanks are dropped from the
  likelihood.
- `fit` equals `sequential_doe(experiment, None, guess, bounds,
  initial_runs=rows, n_rounds=1)` and uses the declared sigmas for the
  intervals. It reports `identification_report`'s verdicts: read **adequate**
  (the chi-square lack-of-fit test; its p-value and the reduced chi-square,
  where well above 1 means the model is wrong or the declared errors are too
  small, so the intervals are too narrow), the per-parameter t-tests, the
  correlated pairs, and every **warning** (unidentifiable parameters,
  parameters on a bound, no residual dof).
- In Python, call `identification_report(fit)` after every fit
  (`print(report.summary())`); it is the post-fit check, where
  `diagnose_identifiability` is the pre-data one that finds *which*
  parameter combination a design cannot see.
- The chi-square adequacy test is only meaningful when the declared σ are
  the real measurement errors. If σ is a placeholder (e.g. 1), use
  `identification_report(fit, scale_by_chi2=True)`, which rescales the
  covariance by the reduced chi-square, and ignore `adequate`.
- Run `fit` before each `extend`. `extend` designs around the last fit's
  estimates and FIM.
- Relative (RSD) errors: model `log10` of the response, set its sigma to
  `RSD / 2.303`, and record `log10` of the measured values. The workbook does
  not transform values for you.
- Criteria: `determinant` (D, default), `trace` (A), `min_eigenvalue` (E),
  `condition_number` (ME), and for prediction quality over the factor box
  `average_variance` (I) and `max_variance` (G).

## Design targets

`--use-linear-design`, and `extend` of a classical design). Use them when the
user needs some quantities, not every parameter:
```bash
discopt doe new symbolic ... --criterion trace \
    --target Ea                                  # a parameter (repeatable; NAME=WEIGHT)
    --target-expr "half_life=log(2)/k"           # a formula in the parameters
    --target-response "y@T=365,t=4"              # a prediction at an operating point
    --tolerance Ea=0.02 --relative-precision     # SE wanted (all targets, if any)
discopt doe extend c.xlsx --n 2                  # reuses the stored target
discopt doe extend c.xlsx --n 2 --target b12     # replace it (CCD: one interaction)
discopt doe extend c.xlsx --n 2 --clear-target   # back to all parameters
discopt doe status c.xlsx                        # SE and SE/tolerance after `fit`
discopt doe status c.xlsx --profile              # is that SE honest? (profile likelihood)
```
- Use `--criterion trace` with targets: the weighted sum of target variances,
  or the sum of (SE/tolerance)² with tolerances. Use `max_variance` for the
  worst target, and `determinant` for D_s, where weights have no effect.
- Mixing parameters, formulas and responses requires `--tolerance` on every
  target, because they are in different units.
- With a target, `new symbolic` accepts fewer runs than parameters, and the
  reported precision says "not estimable" when the runs cannot identify the
  target.
- `status` judges the tolerance at the declared measurement error, the scale
  the designs are predicted on. The parameters table may use the residual
  sigma instead, so the two SEs can differ.

## Well plates (`discopt doe plate`)

Three verbs around one file: `layout` writes the layout as JSON, `worklist` and
`analyze` read it back, so the readings can arrive long after the plates were poured.

```bash
# 1. place the runs. A workbook (its pending runs) or a CSV whose header names the factors.
discopt doe plate layout c.xlsx --control blank:8 --control ref:4 --exclude edge \
    --replicates 3 --wells 384 --show dose --csv wells.csv --plate-csv map.csv --seed 0
#    -> c.plate.json, and a plate map on the terminal
discopt doe plate layout doses.csv --keep-together compound --plates 4   # a dose series per plate
discopt doe plate layout doses.csv --plate-by temp --plates 4            # one temperature per plate

# 2. what goes in each well (down the columns, as a multichannel head moves)
discopt doe plate worklist c.plate.json --stock drug=10,1000 --volume cells \
    --fill buffer --total 200 --min-volume 2 --control-setting ref.drug=1 -o work.csv

# 3. the readings, with the position effects removed
discopt doe plate analyze c.plate.json --readings reader.csv --position surface \
    --use-control ref --compare "compound=A, dose=1" --adjust bh \
    --quality --positive kill --negative dmso --normalize robust_zscore \
    -o scored.csv --save-layout scored.json
```
- `--runs-from pending|completed|all` chooses which runs of a workbook to place;
  pending is the default, so `optimize` then `plate layout` places the new batch.
  Responses and bookkeeping columns are left out; a workbook's own extra columns count
  as part of the condition, since a run of the same settings with another compound is a
  different well. `--factor` overrides the lot.
- `--control NAME:COUNT` spreads the controls with the samples; `NAME:A1,H12` fixes
  wells, which makes them share that position's bias. Repeat the option per control.
- `--exclude edge` (or `edge:2`, `A1`, `A1:B12`, a row `A`, a column `12`) leaves wells
  empty on every plate. `--empty spread` scatters the unused wells instead of filling
  the middle first.
- The map prints the control's name in its wells and `.` where a well is empty or
  excluded. `--show COLUMN` picks what the samples show (default `condition`).
- `worklist`: `--volume FACTOR[=SOURCE]` for factors that are already volumes,
  `--stock FACTOR=CONC[,CONC]` for final concentrations (several stocks: each well uses
  the strongest it can). `--decimals` (default 3) keeps the file readable; the fill
  volume is rounded too, so a well can miss its total by one step.
```bash
# 4. dose-response curves, if the design is a dose series
discopt doe plate dose-response c.plate.json --dose conc --group compound \
    --share bottom --share top --anchor dmso=bottom --anchor kill=top -o curves.csv
```
- `dose-response` reports each curve's EC50 with confidence limits, its Hill slope and its
  asymptotes, fitted together with the position effects. `--share bottom --share top` pins down a
  compound whose highest dose did not saturate: without it the EC50 limits of such a curve
  widen by a factor of two or more, and a `note` column says so. `--anchor dmso=bottom`
  uses a control to measure an asymptote, which also needs that asymptote in `--share`.
  Doses are linear, not logarithms, and dose zero is allowed (it is the `bottom`).
- `analyze` needs replicated wells for the default `--model conditions`. An optimize
  batch has none, so use `--model linear|quadratic`, which fits the factors instead.
- `--compare` takes a condition's label or its settings (`"compound=A, dose=1"`); the
  error lists the conditions with their settings when it matches none.
- `--readings` takes a reader export with one table per plate, in plate order;
  `--table NAME` names them when the file holds more. Without `--readings` the layout
  must already hold the response column (from an earlier `--save-layout`).
