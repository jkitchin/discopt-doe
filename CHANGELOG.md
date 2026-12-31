# Changelog

All notable changes to `discopt-doe` are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- Requires `discopt>=0.19` (was 0.17), which pulls `pounce-solver>=0.24.1`.

## [0.10.0] - 2026-12-24

### Added
- `tests/test_adversarial_inference.py` cross-checks the statistical core against
  independent implementations, from a review that looked for a wrong number that
  looks like a right one. ANOVA sums of squares, degrees of freedom, F and p are
  checked against a Type-I fit in statsmodels over four design shapes;
  profile-likelihood intervals against their closed form on a linear model at three
  confidence levels; Hunter-Reiner against its documented formula; D-efficiency
  against its definition; the robust modes against the measure each claims to
  optimise; and `certify_design`'s bound against a search for any design of the same
  size that beats it, in the two configurations where that bound is tight to parts
  per billion. The review found no defect in `anova_report`, `level_means`,
  `certify_design`, `profile_likelihood`, the discrimination criteria,
  `design_efficiencies` or `robust_optimal_experiment`. Each new check was confirmed
  to fail when the quantity it checks is deliberately broken, so the tests have
  teeth rather than merely passing.
- Well plates. `plate_layout` assigns the runs of any design to wells (6 to 1536, or
  any shape), balancing conditions and factor settings over plates, rows, columns and
  the edge. It handles controls (spread or in fixed wells), excluded wells, replicates,
  several plates, and factors that are constant on a plate (`plate_by`). The layout
  draws plate maps, writes CSV files and liquid-handler worklists, and takes readings
  back with `with_response`.
- `plate_analysis` fits plate, row, column or edge effects together with the conditions
  or a polynomial model, and returns adjusted means, comparisons and corrected
  readings. Factors that are constant on a plate are tested between plates.
  `z_prime` gives the Z'-factor of each plate from two controls.
- `optimize_round(batch_strategy=...)` chooses how a batch is built. The new
  `"thompson"` draws one plausible response surface per pick from the surrogate's joint
  posterior, which keeps a plate-sized batch informative where mean imputation flattens
  the acquisition function, and fits the surrogate once instead of once per pick (48 runs
  on the notebook's example: 0.4 s instead of 9.7 s). `"auto"`, the default, uses it from 8
  runs up and mean imputation below. Surrogates gained `sample_latent` for the joint
  draws; one that cannot draw them falls back with a warning. The mean-imputation path no
  longer refits after its final pick.
- `plate_layout` also keeps replicates and controls from touching (`separate`), keeps a
  dose series on one plate (`keep_together`, `spread_copies`), leaves a border of any
  width empty (`exclude="edge:2"`) and can spread empty wells (`empty="spread"`).
  `plate_analysis` accepts a smooth `position=("surface",)`, and `comparisons` tests every
  condition against a control with Holm or Benjamini-Hochberg correction. Worklists
  compute volumes from stock concentrations.
- Assay tools: `read_plates` reads plate-shaped files and most reader exports,
  `normalize_plates` computes percent of control, percent inhibition, z-scores and
  B-scores, `plate_quality` reports Z', SSMD and related measures, and `dose_response`
  fits four-parameter logistic curves together with the position effects.
- `discopt doe plate layout|worklist|analyze`, so a plate campaign needs no Python.
  `layout` places a workbook's pending runs (or a CSV of runs) on plates and prints a
  plate map; `worklist` turns the settings into transfers; `analyze` reads a plate reader's
  export and reports the conditions with the position effects removed, with Z', the usual
  screening scores and comparisons against a reference. The layout is written as JSON and
  read back by the other two, so the readings can arrive days later.
- `discopt doe optimize --batch-strategy auto|fantasy|thompson`, which is how a
  plate-sized batch is asked for from the command line.
- `discopt doe plate dose-response`, and a fourth tab in the GUI panel: four-parameter
  logistic curves per compound with the position effects in the same fit, each EC50 with
  confidence limits, and a chart of the curves over the measured wells. Sharing the
  asymptotes (`--share bottom --share top`), optionally anchored to controls
  (`--anchor dmso=bottom`), pins down a curve whose top dose did not saturate.
- A **Well plates** panel in the GUI, with the same steps as tabs: place the runs and see
  the plate map as a heat map, build the worklist, upload the reader's export to analyse
  it, and fit the dose-response curves. The layout is saved beside the workbook, and the analysis writes its
  corrected and normalized columns back so the map can show them.
- A notebook, *Designs on well plates*, and `benchmarks/plate_layouts`, which measures
  layouts against those of `designit`, `blocksdesign` and `wellshuffled`, and lists what other
  plate tools offer.
- Two worked campaigns, under a new *Worked Examples* part of the book.
  *Optimizing a microbial growth medium* screens eight medium components on one
  96-well plate with a definitive screening design and then fits a Box-Behnken
  surface to the three that survive; it quantifies what the position adjustment is
  worth (here it recovers a real salt inhibition the raw readings miss, p = 0.27 to
  p = 0.03) and ends with a stationary point outside the explored range, which is the
  usual honest outcome. *Matching a colour with a pH indicator* designs a bounded
  five-component blend of two acids, two bases and water read at two wavelengths; it
  shows a Scheffé quadratic failing on a response that is sigmoid in a derived
  quantity, replaces it with a three-parameter mechanistic fit, and judges candidate
  recipes by whether they survive a 1% pipetting error rather than by fit quality.
- Constraints on the runs, stated as data (#97). `constraints=[...]` takes these kinds:
  - `Limit("3*A + 12*B", upper=50)` bounds a known function of the settings, per run
    or, with `over="batch"`, as a total over the runs designed together. With
    `over="campaign"` the runs already in the workbook, measured or pending, use up
    part of the total; in Python, `after_runs(constraints, runs)` takes them off (#98).
  - `ResponseLimit("viscosity", lower=200, confidence=0.95)` bounds a response. With
    `confidence`, a run is kept only if the prediction meets the limit with that
    probability, given how well the data determine the parameters.
  - `NotTogether("A", "B")` allows at most one of its factors per run, the others
    being exactly zero (or within `tol=`). Runs of one batch may use different factors.
  - `AbsentOr("A", 5, 20)`: a factor is absent, or within a range (#98).
  - `PresentCount("A", "B", "C", "D", at_most=2)`: how many of the factors are
    present; also `at_least=` and `exactly=` (#98).
  - `IfThen("A present", "B present")` or `IfThen("T > 80", "p >= 2")`: a requirement
    that holds only under a condition (#98).
  - `Steps("T", 5)` or `Steps("vial", values=[2, 5, 20])`: a factor takes only multiples
    of a step, or listed values (#99).
  - `HardToChange("T", setups=4)`: a furnace or a bath is set once for several runs. The
    design, the predicted precision and the fit of the workbook all count the error that
    the runs of one setup share. `variance_ratio=` is the size of that error relative to
    the run error, and is estimated from the data once there are enough setups;
    `--setup-ratio` overrides it. A `setup` column in the workbook says which runs belong
    together (#100).
  - Rules on the runs of a batch together (#101): `DistinctRecipes` (at most so many
    recipes, or at least so many repeats), `MaxChange` (from one run to the next),
    `CleanAfter` (how often to clean), `MinDistance` (between runs) and `Required` (runs
    that every batch includes). A rule about the order makes the order part of the
    design, and the report says what a steady drift over the batch would do.
  - `ResponseLimit` (#102) also takes `whole_batch=True` (the confidence covers all runs
    of the batch together), `measured=True` (it covers the measured value, noise
    included) and `throughout=True` (the limit holds during a whole run of an
    `ODEExperiment`, not only at the sampling times).

  Results list `active_constraints` for each run and `batch_constraints`. Constraints
  that no run can satisfy raise an error naming the ones that conflict. When the rules
  allow more than 24 combinations of factors, the search starts from the most promising
  ones and improves by swaps instead of searching each combination.
- `constraints=` works in optimal, batch, sequential, robust, linear, exchange and
  trade-off designs, in model discrimination, in certificates, and in both optimize
  rounds. In `optimize_round` a `ResponseLimit` names a measured column: a second
  surrogate learns it, and runs that break a constraint never count as the best so far.
- `discopt doe new`, `extend` and `optimize` take `--constraint TEXT` (repeatable),
  e.g. `"cost: 3*A + 12*B <= 50"`, `"not together: A, B"` or
  `"viscosity >= 200 (confidence 0.95)"`. The workbook stores the constraints, later
  rounds reuse them, and `--clear-constraints` drops them. The GUI and the browser app
  have a box for the same text. `parse_constraint`, `constraints_to_spec` and
  `constraints_from_spec` convert them in Python.
- Runs that fail teach where not to go (#102). `extend` and `optimize` take
  `--failed RUN_ID ...` (and `--not-failed`), `sequential_doe` and
  `sequential_discrimination` accept a run without a result, and new runs keep away from
  settings like those. In Python, `AvoidFailures(completed, failed)` is the constraint.
- A notebook, *Designing with constraints*, and a section in *Choosing a design*.
- `experiment_region(constraints=)`, also used for the default region of the I and G
  criteria when `constraints` is given, so that they only count predictions at
  allowed runs.

### Fixed

Most of these come from an adversarial review of 0.9.1, which looked for inputs where
the package gave a wrong answer that looked normal, or silently did something other
than what the user asked. Each of those fixes has a regression test.

GUI and plates (from an adversarial review of the Streamlit app)

- The **Save responses** button was the only write in the app with no error handling:
  fit, extend, plate layout and rename all report a failure, while this one raised
  through Streamlit. A workbook held open by another program, moved since the page
  loaded, or whose response column had been renamed outside the app took the typed
  readings down with a traceback and no word that nothing had been saved. It now says
  what went wrong and that the edits are still in the table.
- A refused well spec quoted a string the user had never typed. The bare row and
  column forms were checked by synthesizing a well name, so `abc` was reported as
  `'abc1'` and `999` as `'A999'`, in the one message whose job is to say what to write
  instead. Rows and columns off the plate now say so by name.
- `scheffe_quadratic_template` and `scheffe_special_cubic_template` name a term by
  joining its component indices, so from twelve components component 12's own term and
  the 1-2 blending term are both `b12`. The model refused the repeated name deep in the
  design search, which surfaced as "No feasible design point found" -- a message about
  the design region, not the component count. They now refuse the component count up
  front and name the remedy. Eleven components and the linear template are unaffected.
- The rename panel's caption named three reserved columns when there are seven; it now
  lists them from the reserved set itself, so it cannot drift again.

CLI (from an adversarial review of the command line)

- `discopt doe --help` opened with a hand-written list of the verbs that had
  drifted: the whole `plate` verb, this release's headline feature, was missing
  from it, so a user reading the help to find out what the tool does would not
  learn that plate support exists. The list now names every verb, and a test
  reads it back off the real parser so it cannot drift again. (Found by the
  release checklist's own clean-venv smoke test.)
- `new` accepted `is_center` as a factor, input, level factor or response name, and the
  centre-point flag then replaced the factor's own settings: a two-level factorial asked
  for with `--factor is_center:-1:1` wrote a runs sheet whose `is_center` column held
  True and False where it should have said -1 or +1, so one of its factors had no
  settings and every analysis read those runs as centre points. It is now reserved for
  factors and responses exactly as `replicate` is, in the CLI, the GUI and the library;
  the two-level templates still write the column themselves, and real centre points,
  which are marked by their values, are untouched.
- `--input`, `--factor` and `--levels` refused an empty name but accepted one that was
  only whitespace, which put a column in the runs sheet whose name the user cannot see.

Classical analysis (from an adversarial review of the rest of the package)
- A factor value standing for "not recorded" became a level of its own in
  `anova_report` and `level_means`: a blank cell, an empty string or a non-finite
  number was counted as a setting the factor was run at. Each one took a run and a
  degree of freedom with it, so three blank cells turned a two-level factor into a
  five-level one (NaN compares unequal even to itself, so no two blanks shared a
  level) and its F from 199 to 62, with nothing in the table naming the cause. The
  response column was already refused for the same values, and the workbook reader
  already refuses a value that is not one of the design's levels, so only rows
  assembled by hand were affected. Both now refuse it, naming the row and the factor.
  `level_means` previously raised a bare `StopIteration` out of its level lookup on
  the same rows.
- `alias_structure` took only `FactorialDesign`. Every other design object of this
  package carries its runs in `rows` but is not itself a sequence, so
  `alias_structure(full_factorial_design(...))` died with `TypeError:
  'GeneralFactorialDesign' object is not iterable`. It now reads any of them, giving
  what passing `design.rows` gave.

Well plates (from an adversarial review of the plate work itself)
- Every `discopt doe plate` verb would write its output over one of its own inputs when
  given the same path: `plate layout c.xlsx -o c.xlsx` replaced the campaign workbook,
  runs and recorded responses and all, with layout JSON, and `plate worklist`,
  `analyze` and `dose-response` would do the same to the layout or the readings. Each
  verb now refuses, as `discopt doe reuse` already did for workbooks, and refuses two
  outputs that name one file.
- A mistyped CSV of runs was read as a design: two columns of the same name silently
  kept one, a row short of a value became a condition with a missing setting, and an
  extra value was dropped. All three are refused now, by name and line number. Blank
  lines, a BOM and quoted commas still read.
- `normalize_plates(name=...)` would replace whatever column the name held. `name="y"`
  overwrote the readings it had just normalized; `name="role"` replaced the column that
  says which wells are controls, leaving a layout nothing downstream could read. It now
  reserves the layout's own columns, the design's factors and the response, as
  `with_response` already did, while still allowing a re-run over its own output.
- The joint posterior draws behind `batch_strategy="thompson"` applied the posterior
  covariance in the wrong basis for the `"response-surface"` surrogate, because
  scikit-learn's `BayesianRidge` keeps `sigma_` in the basis its fit centred. The draws
  were up to 30% too wide or too narrow, point by point, and disagreed with the
  surrogate's own `predict_latent`. The GP path was always right.

Constraints
- `batch_optimal_experiment` with callable constraints could return runs that break
  them: `strategy="penalized"` ignored them when choosing among the candidates, and
  `strategy="joint"` could keep an infeasible starting batch.
- An input fixed by equal lower and upper bounds could move off that value when a
  constrained search projected its starting points, or in the final polish of the
  E and ME criteria.

Singular designs
- A design that cannot estimate every parameter now always has log det `-inf`. The test
  was the sign of the determinant, which is round-off for such a design, so some of them
  got a finite value, and which ones depended on the platform. `explore_design_space`
  could miss its "singular at every grid point" warning and return such a point as the
  best one, and `design_efficiencies` could give a small positive efficiency.
- When no design can estimate every parameter, the D-optimal searches return the design
  that says most about what can be estimated, with criterion `-inf` and the singular
  warning. Round-off chose it before, or the search failed with "No feasible design
  point found".

Classical analysis
- `effects_estimates` reports least-squares effects and standard errors, so missing
  runs or unequal replication no longer produce spurious significant effects (losing
  the two (+,+,+) runs of a replicated 2^3 made an inert factor significant in every
  simulation; it is now rejected at the nominal 5 %). Balanced designs give the same
  numbers as before.
- `effects_estimates` raises when requested effects are completely aliased (e.g. `C`
  and `A:B` in a `C = AB` fraction), naming the pair, instead of listing them as two
  separate findings.
- `effects_estimates` raises when a declared `levels=` value never occurs in the data
  (e.g. coded `(-1, 1)` for natural-unit data) instead of silently dropping the factor.
- Numeric levels read back as text (`"80"`, `"120"`) sort numerically, so effect signs
  no longer flip; `anova_report` and `level_means` no longer split `80` and `"80"` into
  two levels.
- An `is_center` column read back from CSV as the text `"False"` is no longer treated
  as true (it inflated every standard error and broke `anova_report`).
- `level_means` works on factorials with centre points; it excludes the centre runs
  and says so (`LevelMeansTable.n_center_excluded`).
- `lenth_pse` returns NaN with a warning when more than half the effects are exactly
  zero, instead of a PSE of 0 that declared every non-zero effect significant.
- `prediction_variance`, `fds_curve`, `i_criterion` and `g_criterion` keep numpy-typed
  factor columns (they were dropped, giving wrong variances) and ignore the split-plot
  `whole_plot` / `sub_replicate` columns.
- `stationary_point_ci` refuses `dof=0` instead of silently using a normal critical value.
- `basis_parameter_names("quadratic", k)` refuses k >= 11, where coefficient names collide.
- Box-Behnken docstring: k = 5 gives 43 runs by default (46 with `center_points=6`).

Screening, orthogonal arrays and robust design
- `plackett_burman_design` with 4, 8, 16 or 32 runs no longer places a factor on
  another pair's interaction column (3 factors in 8 runs gave 4 distinct runs, each
  twice, with C = AB). Power-of-two designs are now the maximum-resolution,
  minimum-aberration regular fraction. **This changes existing power-of-two designs.**
- `orthogonal_array_design` with two-level factors picks maximum-resolution columns by
  default (resolution IV for 6-8 factors in L16 and 7-8 in L32, previously III).
- `model_selection(method="aicc")` no longer falls back to AIC for a model with
  n - p - 1 <= 0, which let an over-parameterised model win. Such a model scores +inf
  with a warning, `weights` is `None`, and a ValueError is raised if no candidate is
  defined.
- `design_efficiencies` returns 0 for a singular design and raises for a singular
  reference (it reported 1.0 or inf).
- `taguchi_analysis(..., design=d, factors=[subset])` computes S/N per inner-array run,
  instead of counting the other control factors' variation as noise.

Optimal and space-filling linear designs
- Constrained `linear_batch_design` / `linear_optimal_design` could return runs that
  violate the constraints (and scored better because of it); every run now satisfies
  them. Infeasible constraints raise `InfeasibleDesignError` (a `ValueError` and a
  `RuntimeError`) instead of returning the unconstrained design.
- E- and ME-optimal linear batches were well short of the optimum (lambda_min 5.2 vs 8
  for 4 factors in 8 runs). They now start from the D-optimal batch, search on a
  soft-min of the log-eigenvalues and are polished on the exact criterion; this
  recovers the factorial optima but takes about 2-3x longer.
- A- and I-optimal designs no longer change with `measurement_error`: the searches and
  acceptance tolerances are scale-free.
- `candidate_exchange_design` now improves saturated (n = p) A- and I-optimal designs;
  swaps are scored directly when the rank-one update is singular.
- `design_region` with 5 or more box factors no longer gives the 2^k corners equal
  weight in the I average (the I value of a 2^10 factorial was 31 % high); the corners
  are used only for G.
- `relative_efficiency` raises ValueError for any singular design.
- `extreme_vertices_design` no longer returns duplicate points in degenerate regions.
- `blocked_factorial_design(partial_confounding=True)` warns when some interactions are
  confounded in every replicate (unavoidable for 2^3 in 4 blocks), and avoids it when
  it can.

Model-based design and estimation
- `optimal_experiment` and `batch_optimal_experiment` warn when a fixed-step (rk4,
  trapezoid) ODE integration is not converged at the returned design. An unstable RK4
  step had made an integration artefact (FIM 5e23, exact 2e-121) look like the optimum.
- `profile_likelihood` no longer interpolates a confidence limit across a large step;
  it refits inside the bracket (a flat-then-steep profile gave 0.204 for a limit of 0.029).
- The FIM cache detects in-place edits to large numpy arrays and to attributes of plain
  objects held by an experiment, instead of returning a stale FIM.
- `ParametricSurrogate` defaults its noise variance to the experiment's measurement
  error squared instead of 1.0.
- `check_identifiability` gives the same verdict whatever units the parameters are in,
  and names the same parameter as `diagnose_identifiability`.
- `compute_fim(method="finite_difference")` uses a step relative to the parameter's
  magnitude for parameters below 1 (it was 42 % off for k = 2e-5).
- ODE response names stay distinct for sampling times that agree to 6 significant digits.

Sequential design, discrimination and surrogates
- Buzzi-Ferraris discrimination no longer prefers runs where the rival models agree:
  the criterion is the original T = Delta^T (2 Sigma + V_i + V_j)^-1 Delta, and identical
  models score 0. Prediction covariances come only from `prior_fims` (the data already
  collected); without them they are 0 and `result.warnings` says so.
- `sequential_discrimination` no longer fits observations from different designs as
  replicates: the new `initial_runs=` attaches each run's design, and the response-keyed
  form warns.
- `optimize_round` with infeasible runs gives the same recommendation when a constant
  is added to the response (UCB, LCB, steepest ascent); so do its `ResponseLimit` screen and
  `model_based_optimize_round`. A run more likely to break a `ResponseLimit` than to meet
  it is left out for every acquisition, while there is any other.
- Expected improvement is never negative and no longer overflows at tiny sigma.
- The "response-surface" surrogate's latent sigma no longer includes observation noise.
- The "gp" preset fits inputs in any units (length-scale bounds are relative to each
  input's spread).
- `ExplorationResult.best_point` refuses instead of returning an arbitrary point when
  the FIM is singular everywhere.
- The mutual-information criterion is exactly 0 for identical models and stays within
  [0, H(prior)]; zero prior probabilities no longer emit divide-by-zero warnings.

CLI, workbook and DOE Studio
- `anova` matches factor cells to the design's levels: a number typed as text no longer
  becomes an extra level, and a value that is not a level is refused, naming the run
  and column.
- A runs sheet with two columns of the same name is refused instead of silently reading
  the last one; stray spaces in headers are ignored.
- `run_order`, `replicate`, `run_id`, `batch` and `measured_at` are refused as factor or
  response names in `new`, `Workbook.create` and the Studio rename dialog.
- Response cells holding `nan`/`inf` text or TRUE/FALSE are refused, naming the run and
  column, instead of giving NaN fits or a fake 1.0. `fit` and `status` name the
  response cells they ignore ("n/a", "8,5") and columns missing from the runs sheet.
- `new -o` refuses non-.xlsx paths; opening a file that is not a workbook gives a clean
  error, also with `--json`.
- `--center-points 0` is honoured (or refused where the design needs centre runs), and
  `--n 0` is refused instead of becoming 1.
- Non-finite bounds or levels, LOW above HIGH and repeated levels are refused; level
  codes with leading zeros stay text.
- `Workbook.run_order()` refuses a stated position that collides with a blank run's
  default position.
- Seeds of 2^53 or more round-trip through the workbook.
- Studio: saving a partial table no longer blanks other runs' responses; renaming a
  factor updates fractional-factorial generators.
- `simplex_lattice_points` validates degree, total and component names.

### Changed
- The `block` column (CCD point type, fold-over, blocked factorial) is bookkeeping in
  inferred factors for `anova_report`, `level_means` and `effects_estimates`, with a
  warning when it varies; name it explicitly to model it. With `blocks=`, effects are
  adjusted for the blocks.
- `effects_estimates` warns when runs sit at levels other than low, high or midpoint
  (e.g. CCD axial points), and raises for such a column when factors are inferred
  (e.g. a second response column).
- `canonical_analysis` gains `half_range=` for natural-unit fits and a `strict_nature`
  attribute; a ridge that is strictly a saddle is labelled as such.
- A factor name containing `:` is refused when interactions are requested.
- `signal_to_noise(kind="smaller")` warns on negative responses; `taguchi_analysis` with
  `design=` raises if `factors` names something that is not a control factor.
- `compute_fim`, `predict_responses`, `diagnose_identifiability` and
  `check_identifiability` raise when a design input has no value, instead of evaluating
  at an arbitrary point; inputs pinned by lb == ub need none.
- `prior_fim` accepts a `FIMResult`, reordered to the experiment's parameter order by name.
- `DiscriminationRound` has a new `runs` field; its `estimation_results` is documented as
  fitted before that round's data. BF notes when no run can discriminate.
- `GPSurrogate` / `gp_surrogate` take `relative_length_scales=True`.
- Linear-design functions refuse a non-positive `measurement_error`, a non-integer
  `n_experiments` and `parameter_names` that don't match the template, and
  `linear_batch_design` warns when there are fewer runs than parameters.
- Latin-family designs take `blocks=` / `--block NAME` to keep a block such as a day
  together in the run order; `NewParams.center_points` defaults to `None`.

## [0.9.1] - 2026-12-21

### Fixed
- A design refinement whose exact gradient raised part way through (JAX unable
  to differentiate the model at some point) was dropped, leaving that start
  unrefined. It now falls back to finite differences from that point, as it
  already did when the first gradient call raised.
- `optimal_experiment` and `batch_optimal_experiment` now refine a design on a
  `method="diffrax"` ODE model. scipy's default finite-difference step (1.5e-8,
  absolute) measured the adaptive solver's error rather than the slope, so the
  refinement returned its start (Robertson kinetics: a sampling time stayed at
  400 s; the optimum is near 925 s). The refinement now follows an exact gradient:
  JAX differentiates the sensitivities with respect to the design inputs, through
  the ODE solve, and the criterion's derivative is in closed form. This applies to
  every explicit model and every criterion, including targets and prediction
  regions. Models with constraints or implicit states, which have no such
  gradient, are still differenced (#93). The searches with no exact gradient,
  `discriminate_design`, `discriminate_compound`, `robust_optimal_experiment` and the
  point refinement of `approximate_targeted_design`, now difference a diffrax model
  the same way: central differences at `sqrt(rtol)` of each input's range.
- `optimal_experiment` with design constraints could return an unrefined start: a
  refinement that ended slightly infeasible displaced the feasible ones and was then
  dropped. Infeasible refinements are now skipped, and a constrained search is
  restarted from its result while that helps, since SLSQP stalls on the kink of a
  constraint such as `max(times) <= limit`.
- `level_means` returns least-squares (adjusted) means whenever the level counts are
  unequal (with two or more factors), not only when frequencies are non-proportional. With the dummy levels of
  an orthogonal array, plain means carry a constant offset per factor (#91).
- `effects_estimates` warns when it falls back to Lenth's method on correlated effect
  columns (a supersaturated design, or interactions partially aliased with main
  effects), where inert factors get spuriously small p-values, and points to
  `lasso_screening` (#90).
- `lasso_screening` warns when the `max_active` cap hides a better, larger model:
  with more active factors than the cap it returned nothing, silently. When the
  selected set is empty or at the cap, it repeats the selection with the largest cap
  the runs allow (same pruning) and names the factors that model keeps. It also
  warns when pruning removes every selected factor, so an empty result says why
  (under pure noise that is the usual outcome as well). `discopt doe screen`
  reports both as notes instead of just "no factor stands out from the noise" (#89).

### Changed
- `ODEExperiment.check_accuracy` on a fixed-step method now suggests
  `method='diffrax'` (the adaptive stiff integrator) as well as `method='trapezoid'`
  for a stiff system (#92).

## [0.9.0] - 2026-12-20

### Added
- **Supersaturated screening designs** (`discopt.doe.supersaturated`).
  `supersaturated_design(factors, n_runs)` builds a balanced two-level design with
  fewer runs than factors that minimizes E(s²) (Booth & Cox 1962). It starts from
  Lin's (1993) half-fraction of a cyclic Plackett-Burman or Paley-I Hadamard
  matrix where that fits, then runs the columnwise-pairwise exchange of Li & Wu
  (1997) with random restarts, never accepting fully aliased columns. Runs must
  be even and at least 6, and `n` runs take at most C(n, n/2)/2 factors (10 in
  6 runs, 35 in 8), the number of distinct balanced columns.
  `supersaturated_metrics` reports E(s²), `max |s_ij|` and the efficiency
  against the Nguyen / Tang & Wu lower bound, rounded up to the values s_ij can
  take (Bulutoglu & Cheng 2004); the bound is not always attainable.
- **`lasso_screening`** analyses a supersaturated (or any two-level) design. It
  fits the Lasso path, scores every set of up to `max_active` factors by AICc
  (all factors when there are at most 20 000 such sets, else those that enter
  the path; `selection="bic"` or `"ebic"` also offered; `search="path"` scores
  only the path's own sets), prunes factors whose refit p-value exceeds
  `prune` (default `0.01 / k`, a Bonferroni level, so pure noise yields a
  factor in about 3-4% of experiments), and refits the survivors by least
  squares for unshrunken effects. The result carries the path, the criterion, the pruned factors and
  `predict()`. A noiseless response is handled (the smallest exact-fit set
  wins). No scikit-learn needed.
- **`supersaturated` workbook template and `discopt doe screen`.**
  `discopt doe new supersaturated --factor NAME:LOW:HIGH ...` (6-100 factors;
  `--runs N`, default the smallest even N with 2N-2 >= factors;
  `--center-points`, `--replicates`) creates the campaign and reports the
  design's E(s²) efficiency. The new `screen` verb runs `lasso_screening` on any
  two-level workbook (`--selection`, `--prune`/`--no-prune`, `--max-active`)
  and prints a replicated confirmation design for the selected factors:
  `factorial-2level` for 2-4, a 16-run `fractional-factorial` (resolution IV
  or better, explicit generators) for 5-8, `plackett-burman` for 9-23, and
  advice for one factor or more than 23. `status` points supersaturated campaigns to `screen`;
  `anova`, `fit` and `extend` refuse them with a pointer to it.
- **Supersaturated designs in the browser app.** *Supersaturated* is offered
  under Screening (6-100 factors, `runs`, centre points, replicates); the design
  summary shows its E(s²) efficiency. Uploading a filled supersaturated workbook
  runs the Lasso screening instead of a model fit and offers a button that sets
  up the replicated confirmation design on the selected factors (2-8 of them).
- `discopt doe new` refuses repeated `--factor` names instead of keeping the
  last one.
- The browser app shows numeric two-level factor levels as `60`, not `60.0`,
  when it reads a workbook back.
- `supersaturated_design` takes `center_points` and `replicates`, like the
  other two-level designs.
- New notebook *Supersaturated Designs* (`scripts/build_supersaturated_notebook.py`),
  a section in *Choosing a design*, and supersaturated-screening guidance in the
  bundled `/discopt-doe` skill and the `doe-expert` agent.
- **`identification_report(fit)`**: the standard post-fit checks of model-based
  design (Franceschini & Macchietto 2008). Per parameter it gives a t-test of
  `θ/se` against `t(1-α/2, N-r)`, the `1-α` confidence interval, its relative
  half-width and the p-value. For the fit it runs a chi-square adequacy
  (lack-of-fit) test of the weighted residual sum of squares against
  `χ²(1-α, N-r)` and gives the reduced chi-square, where `r` is the rank of the
  free parameters' Fisher information (the effective residual dof counts only the
  directions the data determine). The rank is taken from the Jacobi-scaled FIM
  `D F D`, `D = diag(F)^-1/2`, so the verdict does not depend on parameter units
  or on the estimate's value. Parameters that load on a null direction are
  reported *not identifiable*, and the covariance is recomputed from the FIM, so
  their standard errors are NaN, whatever a pseudo-inverse or a round-off
  dominated inverse says. Their correlations are blanked (pseudo-inverse
  artifacts), and pairs of the other parameters correlated above 0.95 are
  flagged, as are parameters fixed or on a bound. Works on any `EstimationResult` (the base estimator,
  `ODEExperiment.estimate`, campaign fits). Options: `alpha`,
  `correlation_threshold`, `singular_rtol`, and `scale_by_chi2` for errors known
  only up to a common factor. The default Student-t quantile is conservative when
  the declared errors are right; the docstring explains this. `.summary()` prints
  a table, `.to_dict()` gives JSON, and the result is immutable.
  `discopt doe fit` now uses it: its JSON gains `chi_square_p_value`, `adequate`
  and `high_correlations`, its `warnings` are the report's (lack of fit,
  unidentifiable parameters, no residual dof, ...), and the text output prints
  the adequacy verdict and correlated pairs. A new cell in the
  *Identifiability and Estimability* notebook shows the report.
- **MaxPro (maximum projection) designs** (Joseph, Gul & Ba 2015,
  doi:10.1093/biomet/asv002). `maxpro_design(factors, n)` keeps runs apart in
  every projection onto a subset of the factors, not only in the full space, so
  the design stays useful when only a few factors turn out to matter. It anneals
  a midpoint Latin hypercube by column swaps (`O(n)` per step) and then polishes
  it continuously; `latin=True` stops at the MaxPro Latin hypercube, also
  available as `latin_hypercube_design(..., optimize="maxpro")`.
  `maxpro_criterion` scores any design, and `space_filling_metrics` now reports
  it as `"maxpro"`. The polish costs `O(n^2 k)` per iteration, so above 200
  runs it is skipped with a warning unless `polish_iter=` is given. CLI:
  `discopt doe new maxpro [--latin] [--polish-iter K]` and
  `latin-hypercube --optimize maxpro`.
- **Uniform designs** (Fang 1980; Wang & Fang 1981; Fang, Lin, Winker & Zhang 2000,
  doi:10.1080/00401706.2000.10486045). `uniform_design(factors, n, levels=q,
  discrepancy=...)` builds a U-type design, each factor on `q` equally spaced
  levels used equally often, with minimum centred, wrap-around or mixture
  discrepancy. It scores good-lattice-point designs (power generators, with
  the leave-one-out variant) and random balanced starts, then improves the best
  by threshold accepting over within-column swaps with an `O(n)` discrepancy
  update. `design_discrepancy` scores any design. CLI:
  `discopt doe new uniform --n-levels Q --discrepancy {centered,wrap-around,mixture}`.
- Both are classical templates: the workbook records a regression basis, so
  `fit` and `extend` work on them. The browser app creates them; the GUI opens
  and extends them but does not create them.
  `discopt doe new` refuses a `latin-hypercube`, `maxpro` or `uniform` design
  whose runs cannot estimate the chosen basis (too few runs, or a quadratic
  basis on a 2-level uniform design), instead of leaving `fit` to report no
  standard errors.
- New notebooks *Maximum Projection (MaxPro) Designs* and *Uniform Designs*.
- **Doehlert (uniform shell) designs.** `doehlert_design(factors, center_points=3)`
  and the `doehlert` template (`discopt doe new doehlert` and the browser app)
  build a Doehlert design (Doehlert 1970) for 2–10 factors. It has
  `k² + k` runs spread evenly over a sphere, plus the centre replicates. The
  factors get different numbers of levels: 5 for the first, 3 for the last and 7
  for any between them, so the hardest-to-change factor should be listed last.
  Like the other classical designs, the workbook records a regression basis, so
  `fit` and `extend` work on it directly. `doehlert_coded(k)` returns the coded
  points.
- **Moving a Doehlert design and adding a factor to it.**
  `shift_doehlert(design, new_center)` moves the design to a new centre,
  usually its best run. A one-step move shares `2k` design points with the old
  design. With `center_points=1` that leaves 3 new runs for two factors and 7
  for three; at the default `center_points=3` the new centre's two extra
  replicates are new runs too (5 and 9). Step sizes are kept.
  `add_doehlert_factor(design, name, bounds)` brings in a factor that was held
  at the midpoint of `bounds`. It reuses every old run and adds `2(k + 1)` new
  ones. Both return a `DoehlertUpdate` with `new_runs`, `reused_runs` and the
  full `.design` (whose rows record which old run each reused point came from),
  take `limits=` to refuse new runs past a hard limit, and can be chained.
  Previous runs are matched within a quarter of each factor's level step, so values
  rounded in a spreadsheet still count as done, and a requested centre snaps
  onto the lattice. Every previous run that is a point of the new design is
  carried, replicates included (`center_points` is a minimum); the rest are
  listed in `left_out`.
- **`discopt doe shift` and `discopt doe add-factor`** do the same for a
  campaign workbook. Each writes a new workbook: the shared runs are copied into
  batch 1 with their responses, `measured_at` and bookkeeping columns, and the
  new runs are batch 2. The source workbook is not changed. `shift` takes
  `--center NAME=VALUE ...` or `--to-best max|min [--response NAME]`; it refuses
  to move when the best run is already the centre, and suggests fitting the
  quadratic instead. Both take `--center-points`, `--limit NAME:LO:HI` and
  `--seed`. Every value to be copied is checked first, and the workbook is
  written to a temporary file and moved into place, so a bad source cell names
  its source run and leaves no file behind.
- **The GUI and the browser app** offer both moves. The GUI shows a *Next
  Doehlert design* panel for an open Doehlert workbook and switches to the new
  workbook. The browser app shows the same block after analyzing a dropped
  Doehlert workbook and downloads the new one.
- `Workbook.record_responses(..., measured_at={run_id: value})` writes a given
  `measured_at` instead of the current time, so copied measurements keep theirs.
- **Adaptive ODE integration through diffrax** (prototype):
  `ode_experiment(..., method="diffrax")`, new optional extra
  `pip install 'discopt-doe[diffrax]'`. It uses an error-controlled adaptive
  solver (`solver="kvaerno5"` by default, an L-stable implicit method for stiff
  systems, or `"tsit5"`, `"dopri5"`, `"dopri8"`, `"kvaerno3"`, `"kvaerno4"`),
  with options `rtol`, `atol` and `max_steps`. Exact sensitivities come from
  differentiating through the solver (`DirectAdjoint`, so forward and reverse
  mode both work). All sampling times come from one solve that steps exactly
  onto each of them, so designed sampling times stay differentiable.
  `breakpoints` become the controller's `jump_ts`. A failed solve returns NaN
  responses *and* NaN sensitivities, never a silently zero FIM.
  `check_accuracy` compares against tolerances 100x tighter. On Robertson
  kinetics, where RK4 and the trapezoid rule give NaN even at 400 steps, the
  sensitivities match a Radau plus central-difference reference to about 2e-8
  (the test allows 1e-7).
- **Generalized subset designs** (Surowiec et al. 2017). The new
  `generalized_subset_design(levels, reduction, subset=...)` fractions any
  mixed-level factorial by an integer `reduction`. Every level of every factor
  is kept, in near-equal numbers, when each factor has at least `reduction`
  levels; if a chosen subset drops a level, a `UserWarning` names it. The
  `reduction` complementary subsets together form the full factorial. Several
  subsets come back as `block`s. The new
  `generalized_subset_indices` returns the raw level indices; it matches
  `pyDOE3.gsd` run for run.
- **Orthogonal arrays.** The new `orthogonal_array(name)` and
  `orthogonal_array_catalog()` cover L4, L8, L9, L12, L16, L16b (4^5), L18
  (2^1 3^7), L25, L27, L32, L49, L64, L64b (4^21) and L81. The two-level arrays
  and L9/L27 use Taguchi's standard column numbering; L12 is the cyclic
  Plackett-Burman array, equivalent to but not row-for-row Taguchi's printed L12.
  Each array records the defining contrast of every column. `orthogonal_array_design(levels, array=..., columns=...)` assigns named
  factors to columns. By default it fills the basic columns first and then the
  highest-order interaction columns. `is_orthogonal_array` checks the strength of
  any array.
- **Taguchi robust design.** The new `taguchi_design(control, noise)` builds the
  crossed inner x outer product array, reproducibly for a given `seed`.
  `signal_to_noise` computes the larger-, smaller- and nominal-the-best S/N
  ratios. `taguchi_analysis` gives the S/N and mean response tables, deltas,
  ranks, best levels and additive predictions. Given `design=`, it rejects
  noise factors passed as control factors and names missing control settings.
  It raises when every setting has one response, and warns on missing or short
  settings.
- When no array matches the factor levels exactly, `orthogonal_array_design`
  falls back to Taguchi's *dummy levels* (two 2-level and three 3-level factors
  go in L18) and *column merging* (one 4-level and four 2-level factors go in
  L8). The fallback picks the array with the fewest dummy-level factors, then
  the fewest runs, and `OrthogonalArrayDesign.assignment` records the technique
  each factor needed. A `UserWarning` points to `full_factorial_design` or
  `generalized_subset_design` when the automatically chosen array has more runs
  than the full factorial, as with a 6-level factor, which needs L49.
- New notebook *Mixed-Level Fractions, Orthogonal Arrays and Taguchi Designs*,
  and a matching section in *Choosing a design*.
- **CLI, browser-app and GUI support for the mixed-level designs.** There are
  three new templates:
  - `discopt doe new generalized-subset` (`--levels`, `--reduction`, `--subset`)
  - `discopt doe new orthogonal-array` (`--levels`, `--array`)
  - `discopt doe new taguchi` (`--levels` for the control factors, `--noise`,
    `--array`, `--outer-array`, `--sn`)

  All three are analysed with `discopt doe anova`. For a Taguchi workbook it
  reports the S/N response table, ranks, best levels and the predicted S/N.
  `anova --sn KIND` switches the ratio, and the analysis is given the rebuilt
  design, so a missing control setting is named. For the other two it adds a
  table of the mean response at each level, which is still reported when an
  orthogonal array is saturated and leaves no residual for an F-test. When the
  factors are not orthogonal in the runs, as in most generalized subset designs,
  that table holds least-squares (adjusted) means, since a plain mean would mix
  in the other factors' effects. The caveats `anova` raises (non-orthogonal or
  unbalanced factors, missing Taguchi settings) are returned as `notes` and
  printed in the summary, and the browser app and GUI show them.

  `new` refuses a generalized subset or orthogonal-array design whose runs
  cannot estimate every main effect (for example any two-factor GSD at one
  subset), which `anova` could never analyse.

  The browser app offers all three in a new *Mixed-level & robust design* group,
  with the noise factors typed as `lot: A, B; humidity: 30, 70`. The Streamlit
  GUI opens these workbooks on its ANOVA panel.
- `taguchi_design` uses the full factorial for the inner or outer array when it
  has fewer runs than the smallest orthogonal array that fits: one 2-level noise
  factor now gives a 2-run outer array (18 runs with L9), not L4 (36 runs).
  `inner="full"` / `outer="full"` (CLI `--array full`, `--outer-array full`)
  asks for it explicitly (refused above 100,000 runs); `inner.array` /
  `outer.array` reads `"full"`. This changes the **default** design for Python
  callers too: a seeded `taguchi_design` with a single two-level noise factor
  now returns half the runs it used to, in a different order. Pass
  `outer="L4"` for the previous design.
- New notebook *Doehlert Designs* (`scripts/build_doehlert_notebook.py`): the
  coded geometry, a simulated two-factor optimization with canonical analysis,
  `shift_doehlert` to the best run and a refit, and `add_doehlert_factor`.
- New notebook *Stiff ODE Experiments with diffrax*
  (`scripts/build_stiff_ode_diffrax_notebook.py`): `ode_experiment(method="diffrax")`
  checked against an exact FIM, on a stiff linear model where RK4 fails, and on
  Robertson kinetics; `check_accuracy`, `rtol`/`atol`/`max_steps`, and a
  D-optimal sampling time.
- The *Mixed-Level* notebook analyses the dummy-level L18 with `anova_report`
  and shows the GSD's adjusted level means through `discopt doe anova`.
  `anova_report`'s warnings now call the sums of squares sequential (Type I)
  and order-dependent, not marginal.

- `level_means(rows, response, levels=...)` (with `LevelMeansTable` and
  `FactorLevelMeans`): the main-effect response table of a categorical design.
  It gives plain level means when the design is orthogonal and least-squares
  (adjusted) means when it is not, as in most generalized subset designs
  (Searle, Speed & Milliken 1980). `.kind` says which. `discopt doe anova`
  now uses it, and the *Mixed-Level Designs* notebook shows it.
- `Workbook.unreadable_responses()` lists the response cells that hold text
  such as `"n/a"`, with run, column and cell name.

### Changed
- `anova_report` no longer warns "unbalanced" when the level counts are unequal
  but every pair of factors has proportional frequencies, as in an orthogonal
  array with dummy levels. The main-effect sums of squares are then exact and do
  not depend on factor order. The new `AnovaTable.proportional` field flags this
  case, and `summary()` drops the factor-order note for it.
- `ODEExperiment.estimate` and campaign fits (`campaign_experiment(...).estimate`,
  used by `discopt doe fit`) now fill in `active_bounds` (`"fixed"`, `"lower"`,
  `"upper"`, from `least_squares`' active set) and invert only the free
  parameters' FIM block, with NaN rows for the others, as
  `discopt.estimate.estimate_parameters` does. Before this, `inv` of a
  numerically singular FIM returned round-off variances (negative on some BLAS
  builds), and a fixed parameter got a standard error as if it had been
  estimated. `fim` is unchanged (all parameters). The inverse (and its rank) come
  from one shared helper that works on the Jacobi-scaled FIM, so a model whose
  parameters span 1e8 in magnitude is not mistaken for a singular one, which an
  unscaled `matrix_rank` does. `fit_campaign` uses the same helper in place of its
  own `_safe_inverse`.
- `compute_fim`'s warning about a non-finite FIM gives diffrax-specific advice
  (raise `max_steps`, loosen `rtol`/`atol`, use an implicit solver) for
  `method="diffrax"`, instead of the RK4 advice.
- `ruff==0.15.13` is pinned in the `dev` group, matching the pre-commit hook.
  Before this, `make lint` used any ruff on `PATH` and could disagree with CI.
  `tests/test_tooling.py` checks that the pin, the pre-commit `rev` and `uv.lock`
  agree.
- The packaged skill's body is now under the Agent Skills 5k-token
  recommendation (~4.7k, was ~6.7k). The detailed workbook-CLI guidance and the
  Doehlert, space-filling and supersaturated details moved to
  `skill/references/workbook-cli.md` and `skill/references/classical-designs.md`,
  which the skill names by relative path. `discopt-doe-install-skill` installs
  them as `skills/discopt-doe/references/*.md`, the repo exposes them to
  knowhow as file symlinks, and `tests/test_skill_coverage.py` counts them.

### Fixed
- `discopt doe new` and the browser app silently kept only the last of two
  factors with the same name (`--levels T:1,2,3 --levels T:4,5,6`, and likewise
  `--noise` and `--factor`). They now refuse it.
- `--replicates 0` (and the browser app's replicate box set to 0) silently
  became 1, and `--reduction 0` became 2; both are now refused. `--levels` and
  the browser app refuse `nan` and `inf` levels. `anova --sn` on a workbook that
  is not a Taguchi design is refused instead of ignored.
- The Streamlit GUI opened fractional-factorial and Plackett-Burman workbooks on
  the model-fit panel, which rejects them. It now routes every combinatorial
  design to the ANOVA panel.
- A code fence in the README's CLI section was closed on the same line as the
  following sentence, which broke the rendering of the rest of the section.
- **`seed=` accepts numpy integers and generators in every design generator.**
  `seed=np.int64(3)` (what `rng.integers` returns) and
  `seed=np.random.default_rng(0)` used to fail deep inside `random.Random` with
  a `TypeError` naming neither the argument nor the function. All 26 public
  generators (classical, space-filling, factorial, screening, supersaturated,
  Latin-square, orthogonal-array, Taguchi, blocked and split-plot) now normalize `seed` on
  entry: a numpy integer gives the same design as the equal Python `int`, and
  a `Generator` gives a design reproducible from its state. Any other type
  (`bool`, `float`, `str`) raises a `TypeError` that says what `seed` accepts,
  and a negative seed raises a `ValueError` everywhere (numpy-based generators
  used to fail inside numpy, while `random.Random`-based ones accepted it). The
  signatures say so too: `seed` is annotated `SeedLike` (`int | np.integer |
  np.random.Generator | None`) and each docstring states the Generator rule.
- **The same `seed=` rule now holds for every other public function that takes
  a seed** (23 of them): optimal and batch-optimal experiments, the trade-off,
  robust, exchange, linear and region designs, model discrimination (single,
  compound and sequential), parameter estimation, prediction-variance criteria
  (`region_points`, `fds_curve`, `i_criterion`, `g_criterion`), `optimize_round`
  and `model_based_optimize_round`. The last raised `TypeError: unsupported
  operand` for a `Generator` seed with `objectives=`, and the batch designs did
  the same `seed + i` arithmetic internally. Functions whose seed defaults to a
  fixed integer are annotated `IntSeedLike` (`SeedLike` without `None`); passing
  `None` still behaves as before. A test now fails if any public function that
  takes `seed` skips the normalization or the documentation. Results from a
  `Generator` seed change for functions that previously used it directly (about
  20 of them passed it straight to `np.random.default_rng`; they now draw one
  integer from it first); integer seeds are unaffected.
- `maxpro_criterion` and `design_discrepancy` no longer warn that the scores
  "assume unit-cube coordinates" just before refusing a matrix outside the unit
  cube; the error alone says to pass `bounds=`.
- `discopt doe new latin-hypercube|maxpro|uniform` with too few runs for the
  basis no longer suggests `--basis linear` when the basis already is linear.
  `discopt doe --help` now lists the `shift` and `add-factor` verbs.
- `ode_experiment(..., method="diffrax")` refuses an infinite or NaN `rtol` or
  `atol` (an infinite one used to fail later inside lineax with an opaque error)
  and a `max_steps` that is not an integer (`1.5` was silently truncated and
  `True` taken as 1), with a `ValueError` naming the argument.
- `taguchi_design(control)` with no noise factors and `replicates=1` raises a
  `ValueError`, as the CLI already did: with one response per control setting
  `taguchi_analysis` could never analyse it.
- Documentation: the *Uniform Designs* notebook labelled each seed's share of
  worse random designs as "worse than"; it now says "better than". The
  `identification` module docstring gives the residual dof as `N - r` (the
  FIM rank), as the code computes it, and says when its intervals match
  `EstimationResult.confidence_intervals`. The *Identifiability and
  Estimability* notebook no longer says two of α, k1, k2 are identifiable
  (only their product is). The install instructions list the `[diffrax]`
  extra, the introduction covers the space-filling, Doehlert, supersaturated
  and identification features and every CLI verb, and the browser-app page
  says that its Doehlert move goes only to the best run with no hard limits.
  A duplicate bibliography entry for Franceschini & Macchietto (2008) was
  merged.
- `ODEExperiment.check_accuracy` with the diffrax backend: when a solve fails
  (non-finite responses or sensitivities), the advice is now to raise
  `max_steps`, plus to use a stiff solver such as `kvaerno5` when the solver
  is explicit. Tightening `rtol`/`atol` is advised only for a finite but
  unconverged result.
- `identification_report` with no residual degrees of freedom (dof <= 0)
  used the t quantile with 1 dof (12.7 at 95 %). It now uses the normal
  quantile (1.96), and the `t_ref` docstring and the warning say so.
- `discopt doe shift --center` accepts a partial centre: factors not given
  stay at the current design centre (the result must still be a lattice
  point). The help text, the output and *Choosing a Design* say so.
- CLI ANOVA, level-mean and Taguchi output prints whole-number levels
  without a trailing `.0` (`1=1, 2=1.5`); the JSON stays numeric.
- `orthogonal_array_design` (including merged mixed-level columns) and `taguchi_design`
  warn when an explicit `columns=` puts a factor on the interaction column of
  two other assigned factors in a Rao-Hamming array (e.g. L8 columns 1, 2, 3),
  since that main effect is then aliased with the interaction. The automatic
  assignment never does this and does not warn.
- `discopt doe anova` (including Taguchi workbooks) names the response cells
  it ignored because they are not numbers (`run 3 ('y', cell F4) = 'n/a'`) in
  its notes, instead of dropping those runs silently.
- Citations: uniform designs are attributed to Fang 1980; Wang & Fang 1981
  (skill, `doe-expert`, docs, uniform notebook) instead of "Fang & Wang" with
  no year. The Robertson problem cites Robertson (1966) alongside Hairer &
  Wanner, whose entry now has its subtitle, edition, series volume and ISBN.
  "10 runs per factor" cites Loeppky, Sacks & Welch (2009). The docs and skill
  say MaxPro takes continuous factors only (the nominal-factor extension of
  Joseph, Gul & Ba 2020 is not implemented). The Doehlert docstrings cite
  Doehlert & Klee (1972) and, for `shift_doehlert` / `add_doehlert_factor`,
  Ferreira et al. (2004). The MaxPro polish no longer cites an unverified
  section number of Joseph, Gul & Ba (2015).

### Tests
- `tests/test_skill_coverage.py`: every name in `discopt.doe.__all__` must be mentioned in the packaged skill or an agent (result types are allowlisted), and the skill's `description` must fit the 1024-character spec; the skill and `doe-expert` now cover Doehlert designs, mixed-level and orthogonal-array helpers, diffrax ODE integration, `scale_by_chi2` and the `seed=` rule.
- The diffrax A→B→C FIM test uses forward mode (`ODEExperiment.fim`): about 6 s
  instead of about 75 s. The time was `compute_fim`'s reverse-mode compile through
  `DirectAdjoint` (about 40 s), not the tight tolerance. Reverse mode stays covered
  by the decay test. Its tight-tolerance check is now `rtol=1e-8` (was 1e-7); the
  measured error is about 1e-10.
- Regression tests for the rank test: a model rewritten with a 1e8 spread in
  parameter magnitude gives the same relative precisions; an estimate near zero is
  identifiable (just not significant); and `(a + b) x` flags both `a` and `b`
  whatever their sizes.

## [0.8.0] - 2026-12-19

### Added
- **Descriptors for categorical factors.** `optimize_round(descriptors={"solvent":
  {"THF": [7.6, 1.8], ...}})` tells the surrogate which levels are alike, so a run
  at one informs similar ones and untried levels can be ranked. This is the idea
  of Gryffin's static formulation (Häse et al. 2021, doi:10.1063/5.0048164). The
  one-hot columns are kept next to the descriptors, so uninformative descriptors
  do little harm; `level_effects=False` drops them. New notebook
  *Choosing a Solvent* and `benchmarks/gryffin_comparison`.
- `optimize_round(allow_repeats=True)` lets the acquisition replicate a run (see
  below).
- **`estimator_kwargs` for the loops that refit internally** (#66).
  `profile_likelihood`, `profile_all`, `profile_target`, `estimability_rank`
  (`method="mse"`), `mse_subset_selection`, `sequential_doe` and
  `sequential_discrimination` take `estimator_kwargs`. It is forwarded to every
  inner fit, including the fixed-parameter fits a combination profile runs for a
  model without a compiled deviance. For example,
  `estimator_kwargs={"solver_options": {"pounce_options":
  {"hessian_approximation": "limited-memory"}}}` cut one black-box ODE fit from
  620 s to 45 s. Keys the loop sets itself (`initial_guess`, `fixed_parameters`,
  `design`, `quiet` for the profile functions, and `n_starts` for the subset
  fits) raise a `ValueError` if they
  appear in `estimator_kwargs`. `DevianceFunction` takes `estimator_kwargs` too.
  It drops the wrapper-only options (`n_starts`, `seed`, `quiet`,
  `tie_tolerance`) from its fixed-parameter fits.

### Changed
- **Requires discopt 0.17.** The dependency floor is now `discopt[jax]>=0.17`
  (which pulls `pounce-solver>=0.22`), and the lockfile resolves `discopt`
  0.17.0, `pounce-solver` 0.22.0 and `highspy` 1.16.1.
  The import-time version check (`_MIN_DISCOPT`) now matches, so an older
  discopt fails at `import discopt.doe` with an upgrade message.
- **`optimize_round` no longer proposes settings already in the workbook**
  (completed, failed or pending). On a finite candidate pool it could ask for the
  incumbent again and again and never reach the optimum. If fewer new candidates
  remain than `batch_size` the batch is shortened with a warning, and if none
  remain a `ValueError` is raised. Pass `allow_repeats=True` for the old behaviour.

### Fixed
- **I- and G-optimal searches stopped short of the optimum.** They were refined on
  the raw variance, so when it is small the optimizer's absolute gradient
  tolerance was met too early (0.5 % off in the design in one case). They are now
  refined on a log scale, as A, E and ME already were. I- and G-optimal designs
  may shift slightly.
- When every remaining candidate looked infeasible, a batch could contain the same
  run more than once.
- A categorical level given as `5` is recognised when Excel returns `5.0`.
- `mse_subset_selection` now runs one plain fixed-parameter fit per subset size
  when a model has no compiled deviance. The check compared against a path name
  `DevianceFunction` never sets, so these models ran L-BFGS-B over full solves
  with finite-difference gradients instead.
- **Browser app: numeric low/high levels are numbers again.** Levels such as `-1`/`1`
  were read as text, so every factor was treated as categorical and centre points
  were refused.

## [0.7.1] - 2026-11-23

### Fixed
- **I/G-optimal designs on the basis path.** `discopt doe new symbolic --criterion I`
  (and `G`, `average_variance`, `max_variance`) failed with "unknown criterion
  'average_variance'". The same happened for `linear_batch_design` /
  `batch_design_from_basis` given those names (the browser app's `symbolic`
  designs go through the same `do_new` path). `linear_design` spells the criteria
  `average_prediction_variance` / `max_prediction_variance`, while the CLI (which
  maps `I`/`G` to the short names), `DesignCriterion` and the design targets use
  `average_variance` / `max_variance`. The basis search now accepts both.

## [0.7.0] - 2026-11-22

### Added
- **Certificates beyond the candidate grid.** `approximate_targeted_design` /
  `certify_design` refine the candidates by local search for sensitivity
  maxima between the grid points. This is on by default with `design_bounds`,
  and `n_refined` reports the points added. With `global_bound=True`, for a
  symbolic model, discopt's spatial branch-and-bound bounds the maximum
  sensitivity over the whole region rigorously, so the certificate holds for
  every design there (`region_certified`). Formulas with no finite bound are
  reported in `region_note` rather than trusted.
- **Condition-number certificate.** When the targets are an invertible set of
  all the parameters, the condition number is quasiconvex. Bisection over a
  bilinear game (exponentiated-gradient play plus an exact LP over rank-1
  duals) gives a certified lower bound on the optimal condition number,
  within 1 % of the exact optimum in the tests.
- **Fast profile check.** `profile_target(mode="auto")` first evaluates the
  constrained deviance only at the linear interval's ends (2 fits per
  target), and profiles fully only the targets that fail. It is 4–40×
  faster, and its ratios matched the full profiles' to within 2 %.
  `discopt doe status --profile` caches its result in the workbook, keyed by
  the data, the target and the model.
- **Certificates for the minimax target criteria.** `approximate_targeted_design`
  and `certify_design` now cover `"max_variance"` and `"min_eigenvalue"` as well
  as `"trace"` and `"determinant"`. Each is a maximum of trace criteria, so
  every dual weight gives a smooth criterion whose own certified bound bounds
  the minimax optimum. Exponentiated-gradient ascent on the dual closes the
  duality gap, and `.dual` reports which targets bind.
- **Profile-likelihood check of a target's precision.** `profile_target(experiment,
  data, target, model=...)` compares each target's linearized interval with
  its profile likelihood, and flags targets whose uncertainty the SE
  understates or skews. `Target.values` evaluates ψ(θ) itself; response
  targets use a θ-generic compiled predictor, about 30× faster than
  per-θ `predict_responses` inside a profile. In the CLI: `discopt doe status
  --profile`.
- **Design targets in the GUI and the browser app.** Both take a target as
  text (`k1; ratio=k1/k2; y@T=365,t=4`), tolerances and relative precision.
  `cli.target_spec_from_text` parses them. The GUI's extend panel keeps,
  replaces or clears the stored target, and both apps show each target's SE
  against its tolerance after a fit. In the browser, where there is no jax, a
  targeted `symbolic` design falls back to the basis search.
- **Certified efficiency for targeted designs** (`discopt.doe.certificate`).
  `approximate_targeted_design` solves the convex approximate design problem
  for a target (`"trace"`/`"determinant"`, with a prior and a run budget) by
  multiplicative updates interleaved with Frank-Wolfe vertex and away steps. It
  returns the optimal support and weights, the sensitivity function and the
  equivalence-theorem gap. `certify_design` turns that gap into a certified
  lower bound on any exact design's efficiency for the target, relative to the
  candidate grid. `ApproximateTargetDesign.rounded(n)` gives an exact design
  by efficient rounding.
- **Robust targeted design.** `robust_optimal_experiment(..., target=...)`
  averages (`expected`) or guards (`maximin`) the targeted criterion over
  parameter samples, re-resolving `K` at every sample, and reports each
  target's standard error per sample.
- **Targets on the jax-free design path.** `linear_batch_design` /
  `batch_design_from_basis` take `target=`, and `basis_target` builds one from a
  spec on a basis model. The exchange and joint-polish passes start as soon as
  the targets are estimable. In the CLI, `extend` of a classical design (CCD,
  Box-Behnken, ...) takes `--target`, as does `new ... --use-linear-design`.
- **Worked example notebook** *Targeted design: a worked example*. A
  four-parameter A→B→C Arrhenius model with a question about the plant
  operating point: targeted against D-optimal designs (D-optimal needs about
  twice the runs for the same yield precision), certificates and a
  sensitivity map, mixed goals with tolerances, a sequential campaign that
  stops at the goal in half the runs, robust design, and the CLI. Generated by
  `scripts/build_targeted_design_notebook.py`.
- The skill and the `doe-expert` agent cover targeted design, certificates and
  the CLI target flags.
- **Targeted (goal-oriented) design: `Target` and `target=`.** Weighted precision
  on what you care about instead of on every parameter. `Target.parameters` covers
  a subset with the rest as nuisance (D_s / A_s), per-parameter weights,
  `relative=True` and `tolerances`. `Target.linear` handles combinations (c,
  D_A), `Target.function` any JAX-differentiable g(θ), `Target.responses`
  model outputs at operating points (including an unmeasured quantity-of-interest
  model), and `Target.region` the I/G region. All of them reduce to one matrix
  K = ∂ψ/∂θ with Σ_ψ = KᵀM⁺K. `optimal_experiment`, `batch_optimal_experiment`
  and `sequential_doe` take `target=`. The existing criteria apply to the targets
  (`"trace"` → weighted variance sum, `"determinant"` → D_s, `"min_eigenvalue"`,
  and `"max_variance"` → minimax). Targets can be estimable while the full FIM is
  singular. Results carry `target` and `target_precision()`. `sequential_doe(...,
  stop_at_tolerance=True)` stops once every target meets its tolerance.
  `target_precision()` reports the same check for any FIM. New docs page
  *Targeted design*.
- **Design targets in the CLI.** `discopt doe new` (parametric templates,
  `--module`, `symbolic`) and `discopt doe extend` take `--target PARAM[=WEIGHT]`,
  `--target-expr NAME=FORMULA`, `--target-response RESP@INPUT=V[,...]`,
  `--tolerance NAME=TAU` and `--relative-precision`. The target is stored in the
  workbook (`Workbook.target_spec`) and reused by `extend`. `extend --target`
  replaces it and `--clear-target` drops it. `new` and `extend` report the
  predicted target precision, counting only the runs' information and not the
  search's regularizing ridge. After `fit`, `status` reports each target's
  standard error and tolerance ratio, and says when every tolerance is met.
  With a target, `new symbolic` accepts fewer runs than parameters, and a
  targeted symbolic `extend` offers every `--batch-strategy`. The Python side
  adds `Target.expression` (sympy formulas), `Target.from_spec` and
  `validate_target_spec`.
- **Multi-response `--module` campaigns, end to end** (#46). `discopt doe new
  module` now takes its response columns from the `ExperimentModel` the
  callable returns: one runs-sheet column per response, each with the model's
  `measurement_error` as its sigma, overridable with `--sigma NAME=VALUE`
  (`NewParams.sigma_overrides`). `--response`/`--error` are refused for a module,
  since the model already names its responses. The workbook records them under a
  new `responses` metadata key; `response_name`/`measurement_error` mirror the
  first entry, and workbooks without the key read back as one response.
- **`discopt doe fit` for `--module` experiments.** It used to refuse them. It now
  fits by weighted least squares over every measured response of every completed
  run, through `campaign_experiment`, starting from the stored parameter guesses.
  This is the estimate `sequential_doe(..., initial_runs=...)` makes, and
  estimates, standard errors, CIs and covariance match it. Uncertainty uses the
  declared errors, as the Python API does, and the fit reports the reduced
  chi-square so you can judge them. Estimates, CIs and the FIM are written back,
  so the next `extend` re-centres on the data.
- **Missing values.** A run counts as completed once *any* of its responses is
  filled in. Blank cells in a completed run are dropped from the likelihood, and
  an `extend` before any fit counts only the measured responses in its prior
  FIM. `Workbook.record_responses` accepts a `{response: value}` mapping per run.
- **`discopt doe extend --batch-strategy {greedy,joint,penalized}`**
  (`ExtendParams.batch_strategy`) for the parametric templates and `--module`.
  The basis-driven paths (symbolic, classical) stay greedy and refuse the option.
- **I- and G-optimal criteria in the CLI, GUI and browser app**:
  `--criterion average_variance` / `max_variance` (aliases `I`, `G`), with the
  prediction region taken from the factor box. Refused for Scheffé templates on
  the Experiment path, where the box is mostly off the mixture simplex.
- GUI: the runs grid edits every response column, `--module` workbooks can be
  fitted, and Extend offers the batch strategy.
- Docs: the CLI notebook's escape-hatch section is now a worked two-species,
  two-phase example (new → partial rows → fit → extend → fit), checked against
  `sequential_doe`, with a note on fitting log10 values for RSD-type errors.
- Docs: running the full workbook GUI, jax included, with no install:
  `uvx --from discopt --with "discopt-doe[gui]" discopt doe gui` (README,
  intro, browser-app page). The README and the bundled Claude skill now cover
  multi-response `--module` campaigns, and the criterion guide covers I/G.

### Changed
- **Requires discopt 0.13.** The dependency floor is now `discopt[jax]>=0.13`
  (which pulls `pounce-solver>=0.18`), and the lockfile resolves `discopt`
  0.13.0 and `pounce-solver` 0.18.0.
- **Tested against discopt 0.12.0** (#45). The lockfile now resolves
  `discopt` 0.12.0 (and `pounce-solver` 0.17.0), so CI runs against it. The
  full suite, slow tests included, and every notebook pass unchanged. The
  `discopt[jax]>=0.10` floor stays, since nothing here needs 0.11 or 0.12.

### Fixed
- **`status` called an unidentifiable target precise.** `fit` stored the FIM with
  its regularizing ridge, and `status` judged targets on it, so one run of a
  straight line reported a finite SE for the slope (and, with a loose
  tolerance, "within tolerance"). `fit` now stores the information the data
  carry, and `extend` adds the ridge itself when it uses that as a prior.
- **The penalized batch strategy ignored the design target and the I/G region.**
  Picks were ranked by the untargeted criterion, and a targeted
  `max_variance` (or I/G) found no candidate at all.
- **A `global_model` that did not match the experiment gave a wrong "certified"
  region bound.** It is now checked against the experiment's FIM, and a bound
  below an observed sensitivity is an error, not clamped.
- Determinant certificates stop on an absolute gap (log det can be 0); the
  smoothed criterion no longer gives uninformed parameters a borrowed ridge;
  partial target weights, `stop_at_tolerance` without tolerances, duplicate or
  malformed target text, and formulas undefined at the nominals are refused
  with a clear message; `status --profile` reports its errors (including no
  stored target) and keeps its result when the cache cannot be written; the GUI
  no longer designs without the target when the target text is invalid, and its
  replace mode keeps tolerances and exact values; linear/RSM workbooks show the
  target in the browser app; robust targeted design handles a
  `ParameterScaledExperiment`; the rank check uses the scale-normalized `K`.
- **Targeted searches on a singular FIM.** A target can be estimable while the
  FIM is singular, and then the exact criterion can be discontinuous: only a
  run at exactly the right point (often a replicate) helps. Local refinement
  now follows a lightly ridged criterion and ranks its seeds on it. Batch
  searches offer their own earlier picks as candidates, `extend` offers the
  completed runs, and `batch_optimal_experiment` takes `initial_designs`.
- **Greedy batch I/G designs ignored a custom prediction region.**
  `batch_optimal_experiment(strategy="greedy", ...)` rebuilt the region inside
  every pick and exchange sweep from the design box, which dropped
  `prediction_points` and `prediction_region`. A batch built to predict at
  chosen points was therefore I/G-optimal for the whole box instead. The picks
  now use the batch's own region.
- **Center points with a categorical factor.** A 2-level full factorial,
  fractional factorial or Plackett-Burman design with any string-valued factor
  (e.g. `catalyst:A:B`) refused center points ("center_points > 0 requires all
  factors to be numeric"). That included the GUI's default factor table as soon as
  center points were added. A categorical factor has no midpoint, so the center
  points are now run at each combination of its levels, with the numeric factors at
  their midpoints (Montgomery §6.8): `--center-points 3` with one categorical
  factor gives 6 center runs, 3 at each level. `anova` and the effects table give
  them a curvature term and use them for pure error. Only an all-categorical design
  still rejects center points. Blocked factorials keep the old restriction.
- **Center points in a blocked factorial.** `anova_report` coded the numeric block
  index of center runs as 0, as if they ran between blocks, so the block shift
  stayed in the residual: with `center_points_per_block` the residual MS came out
  ~40x the noise variance and real effects looked insignificant. Without the
  `is_center` flag the same design failed as "aliased". A factor whose center runs
  sit at one of its levels (a block, a categorical factor) now keeps its -1/+1
  coding.
- **`anova --include-replicate`**: the effects table now removes the replicate
  block from its error term too (`effects_estimates(..., blocks=[...])`), so its
  p-values match the ANOVA table.
- **`foldover` keeps each run's replicate index.** The mirrored runs had a blank
  `replicate`, so `anova --include-replicate` refused the workbook afterwards.
- **`alias_structure` with categorical center runs** reported no resolution (and
  `foldover` printed none), because those runs are not all-zero rows. They are
  now recognized as center runs, and no `^2` column is listed for a categorical
  factor.
- **Center points no longer inflate the screening effects table.** `effects_estimates`
  (the "Effects" table of `discopt doe anova` on a factorial, fractional-factorial or
  Plackett-Burman workbook) left center runs without a term of their own, so any
  curvature fell into its error term. Its p-values then contradicted the ANOVA table
  printed above them, and adding center points made it worse: with 8 center runs a
  factor at p = 1e-6 in the ANOVA showed p = 0.15 in the effects table. The joint
  model now carries a one-df curvature term, as `anova_report` does.
- **`discopt doe anova` on central-composite, Box-Behnken, definitive-screening and
  other regression workbooks** now reports the regression ANOVA of the model: one row
  per term (adjusted SS), Model, Error, Total. Before, it compared factor-level means.
  That always failed on a central-composite design ("term 'x2' is aliased"), and on
  the others the replicated center points set off the "unbalanced"/"not orthogonal"
  warnings. A basis these runs cannot estimate now gives a clear error, not NaN rows.
- **`fit` of a model the runs cannot estimate** (e.g. a full quadratic from a
  3-factor definitive screening design, whose 9 distinct settings determine only 8
  of its 10 terms) reported SE = 0 for every coefficient, a false certainty, with
  degrees of freedom counted from the parameter count. It now reports no standard
  errors, warns that the model is not estimable, takes the degrees of freedom from
  the design's rank, and suggests `extend`.
- **Lack of fit vs. pure error.** When input settings are replicated (e.g. center
  points), the regression ANOVA from `fit` and `anova` (and the workbook's `anova`
  sheet) splits the residual into lack of fit and pure error, with the F-test. `fit`
  prints the result.
- **Duplicate `run_id`s are rejected** with a message that names the next free id.
  Copying a row in the spreadsheet to replicate a run also copies its id, and runs
  are recorded and ordered by id.
- **GP surrogate with replicates that agree exactly.** When replicate responses are
  identical (a deterministic simulator, or rounded readings), the pure-error noise
  estimate was zero, so the GP interpolated every run with ~0 error bars. Such
  replicates are now ignored, with a warning, and the noise is fitted.
- **`--module` models resolve without `PYTHONPATH`** (#48). Loading a module
  spec now puts the workbook's directory and the working directory at the front
  of `sys.path` for the import (only for its duration), so a `my_model.py`
  beside the workbook works for `new module`, `fit`, `extend`, `status` and the
  GUI, whether run from that folder or from elsewhere with a path to the
  workbook. `new` also searches the output file's directory.

## [0.6.0] - 2026-10-30

### Added
- **`discopt doe extend` augments classical designs.** A central composite,
  Box-Behnken, definitive screening or Latin hypercube campaign used to be
  refused ("carries a regression basis rather than a model"). It is now
  augmented through that basis with `linear_batch_design`: the new runs are
  D-optimal given every run already in the workbook -- measured or still
  pending, since a linear model's information does not depend on the responses
  -- so two extends in a row do not pile onto the same points. The result
  reports `precision_gain`, the average factor by which the coefficient
  intervals shrink (and the CLI prints it as a percentage).
- **`discopt doe foldover`** (`do_foldover`, `FoldoverParams`): the workbook
  counterpart of `fold_over`. Appends the mirror image of every corner run of a
  `factorial-2level`, `fractional-factorial` or `plackett-burman` campaign as
  batch 2, in a seeded random order, and reports the combined resolution.
  `--factor NAME` reverses only that factor. Centre runs are not mirrored, and
  a campaign that has already been followed up is refused rather than
  duplicated.

### Changed
- `extend` on a two-level screening workbook now says why optimal runs are the
  wrong follow-up and points to `foldover`, instead of the generic "use
  `anova`" refusal.

## [0.5.1] - 2026-10-28

### Fixed
- **The penalized batch strategy no longer picks by roundoff, or fails on
  Linux, while the batch has fewer runs than parameters** (#40). It scanned
  candidates against the singular running FIM, so every one scored log det =
  -inf: an arbitrary pick on macOS, and *"penalized batch: no feasible
  candidate found"* where the zeros are exact. It now ranks against the same
  ridged prior as the greedy strategy (0.5.0). The ridge helpers are shared,
  and a regression test emulates exact zeros, so it fails on every platform.

## [0.5.0] - 2026-10-28

### Added
- **knowhow / Agent Skills layout.** The skill and expert agents can be installed straight
  from GitHub with [knowhow](https://github.com/jkitchin/knowhow)
  (`uvx knowhow add jkitchin/discopt-doe --skill discopt-doe`) or `npx skills`.
  `skills/discopt-doe/SKILL.md` and `agents/*.md` at the repository root are symlinks to the
  packaged files; the packaged skill is now `discopt/doe/skill/discopt-doe.md` (the
  `discopt-doe-install-skill` command still installs it as `SKILL.md`), so the repository
  holds exactly one `SKILL.md`. Its `allowed-tools` is now the spec's space-separated form,
  and it declares `license: EPL-2.0`. CI runs `knowhow validate`.
- **Multi-objective model-based optimization.** `model_based_optimize_round` takes
  `objectives=` (response names, or a mapping name -> `"maximize"`/`"minimize"`),
  mirroring `optimize_round`. The responses of one mechanistic model are fitted
  *jointly* by weighted least squares, each with its own measurement error
  (`MultiResponseParametricSurrogate`; `measurement_noise_override` accepts a
  per-response mapping). Each recommended run draws a ParEGO weight vector; the
  model's predictions are scalarized with the augmented Chebyshev function and
  scored with its linearized uncertainty. The result carries `pareto_front`
  (measured), `predicted_front` (the fitted model's whole trade-off curve with
  standard errors) and `scalarization_weights`.
- **`design_tradeoff`: information-vs-cost Pareto fronts for optimal design.**
  Sweeps the ε-constraint front between a design criterion and a second
  objective -- a response of the experiment (e.g. a yield the run must deliver)
  or any function of the design (duration, cost) -- each point an
  `optimal_experiment` solve, warm-started along the sweep. Returns a
  `TradeoffResult` with per-point efficiencies relative to the unconstrained
  optimum, `knee`, `summary()`, `rows()` and `plot()`.
- Two notebooks: *Multi-objective optimization with a mechanistic model* and
  *Trade-offs in optimal design*.

### Changed
- **Requires `discopt[jax]>=0.10` (was `discopt>=0.9`).** discopt 0.10 made JAX
  an optional extra, and `discopt.estimate` / `discopt.parametric` -- which the
  FIM, model-based design and workbook layers import -- raise `MissingJaxError`
  without it, so the dependency now names the `jax` extra explicitly. The import
  guard's floor (`_MIN_DISCOPT`) moves to `(0, 10)`. `uv.lock` is refreshed to
  discopt 0.10.0, which pulls `pounce-solver` 0.14.0 (discopt's new floor;
  this package does not use pounce directly).

### Fixed
- **A new workbook no longer gets a useless `.bak`.** The one-time backup exists
  to keep a user's file safe from openpyxl dropping charts on the first in-place
  save. `discopt doe new` writes the workbook and then saves it again, so every
  new campaign got a `.bak` holding the half-written skeleton the package itself
  had just made. A workbook created in the current session is now not backed up;
  an opened one still is.
- **Batch designs no longer warn about a singular FIM they do not have.**
  `batch_optimal_experiment` builds its batch from single-run optimisations, and
  the first few picks are singular by construction (fewer runs than
  parameters), so the greedy strategy -- and the joint strategy, which it seeds
  -- emitted *"the FIM at the optimal design is singular"* once per early pick
  even when the finished batch was perfectly informative. The check now runs
  once, on the joint FIM of the whole batch, and still fires when that is
  singular.
- **Greedy batch designs no longer depend on BLAS roundoff for their first
  picks.** While the accumulated FIM had fewer runs than parameters, every
  candidate scored log det = -inf, so the pick was decided by roundoff: on
  macOS an arbitrary point won, and on Linux (exact zeros) greedy -- and the
  joint strategy it seeds -- failed with *"No feasible design point found"*.
  Candidates are now ranked against the running FIM plus a ridge 1e-8 times
  the FIM's own scale while it is rank-deficient; the recorded FIMs stay
  exact. The four-component mixture batch in the docs now lands on the
  textbook vertices, edge midpoints and face centroids, with a higher log det.

### Docs
- Notebook outputs re-executed against discopt 0.10.
- The model-based DoE page lists the batch, robust, ODE and constrained design
  entry points and the I/G criteria, and its Pyomo.DoE comparison now matches
  the benchmark report (finite-difference sensitivities, single-start Ipopt
  search, no batch designs) instead of claiming MINLP and envelope-theorem
  features this package does not have. The README no longer says Pyomo.DoE
  takes sensitivities from `k_aug`.
- The CLI notebook describes the 10-run initial batch it actually builds.

## [0.4.1] - 2026-10-21

### Fixed
- **A locally-solved row-selection MILP is no longer reported as an infeasible
  design.** `fractional_factorial_design` tested the solver status against a
  hardcoded `{"optimal", "feasible"}`. discopt 0.9 split locally-found results
  into their own terminal statuses (`discopt.status.LOCAL_STATUSES`), so a
  `local_optimal` answer -- a perfectly good fraction -- was rejected with
  *"MILP infeasible or unsolved; try a larger n_runs or lower resolution"*,
  blaming the user's parameters for a label change. Row selection is a pure
  feasibility problem (the objective is a constant), so the rows are now
  **verified directly**: the count, and every interaction column that has to
  balance. That is stronger than any status test and does not depend on the
  status taxonomy staying still. A design that comes back unbalanced now says
  so instead of being returned as if it had the requested resolution.

### Changed
- **An estimation result's `solve_result.status` now uses discopt 0.9's local
  vocabulary.** The `_FitStatus` stand-in returned by `ODEExperiment.estimate`
  and `campaign_experiment` reported `"optimal"` on success and `"failed"`
  otherwise. A nonlinear least-squares fit that converged is a *local* result
  and makes no claim about the global problem, and because this object stands in
  for `SolveResult` a caller may put it through
  `discopt.status.is_certified_status` -- which must not answer `True` for a
  local fit. It now reports `local_optimal` and `local_limit`. Read `.success`
  and `.message` for the precise outcome; code matching the literal
  `"optimal"` needs updating.

Found by cross-checking against `pyomo.contrib.doe` (see
`benchmarks/pyomo_doe_comparison/REPORT.md`).

### Fixed
- **FIM of models with constraint-defined states was wrong.** When a response
  depended on a variable fixed by an equality constraint (an equilibrium, a mass
  balance, a discretized ODE), `compute_fim` differentiated the response with
  the states held fixed, so `dz/dθ` was dropped: a response that *is* a state got
  an all-zero Jacobian, and a mixed one a plausible but wrong, non-singular FIM
  that moved the optimal design. The sensitivities now include the implicit
  function theorem term `∂y/∂s · ds/dθ` (for `method="finite_difference"` too),
  and a state the equality constraints do not determine raises instead.
- **A nominal parameter outside its variable bounds was silently clipped.** The
  FIM was then evaluated at a different parameter vector. `compute_fim` now
  raises `ValueError`.
- **A-optimal designs could pick a singular FIM.** `trace(FIM⁻¹)` used
  `np.linalg.inv`, which returns garbage (often a large *negative* trace) for a
  numerically singular FIM; the minimizing search then chose exactly those
  designs. The A criterion now goes through a Cholesky factor and scores any
  non-positive-definite FIM `inf` (`discopt.doe.linear_design.trace_inverse`).
- **`optimal_experiment` stopped at local optima.** It refined only the single
  best multi-start candidate, which misses the global optimum on multimodal
  criteria and can stall when the first step hits a singular region. It now
  refines the best `n_refine` candidates (new argument, default 4), and the A
  and ME criteria are refined on a log scale.

- **Model discrimination ignored constraint-defined states too.** The
  prediction covariance behind every discrimination criterion took the same
  partial Jacobian `compute_fim` used to; it now shares `compute_fim`'s
  total-sensitivity path.
- **`ParametricSurrogate` evaluated implicit states at 0.** Its compiled
  predictor sets only the parameters and design inputs, so a constrained
  model's states were silently zero in every prediction; it now refuses such a
  model (as campaigns already did).
- **Constrained designs from infeasible seeds.** When no random candidate
  satisfied the constraints (four sampling times summing to <= 5 in
  [0.05, 30]^4), SLSQP ran from one infeasible point and whatever feasible
  corner it reached was returned -- a singular design (log det -39.7 against
  an optimum of 30.43). Infeasible candidates are now pulled into the feasible
  set (toward a max-slack interior point for inequalities, by projection for
  equalities) and the best `n_refine` feasible seeds are refined. With no
  random feasible point and `local_refine=False` a design is therefore returned
  rather than an error.
- **Joint batch designs could be worse than greedy ones.** The joint search
  refined only its best random start (Michaelis-Menten, 4 runs: 13.75 against
  a greedy 14.04). It is now seeded with the greedy batch and refines its best
  few starts, so it is never worse than greedy.
- **E-optimal designs stopped at the first step** when the minimum eigenvalue
  is small in absolute terms (~1e-6 for an activation energy in J/mol): the
  refiner's gradient tolerance is absolute. E is now refined on a log scale,
  like A and ME (Arrhenius: 6.3e-7 -> 3.0e-6, the brute-force optimum).
- **E- and ME-optimal searches did not leave nearly singular starts.** Both
  criteria are nonsmooth, and random candidates are often nearly singular
  (bi-exponential sampling times: E = 1e-7 against an optimum of 120, ME = 8e11
  against 335). The D-optimal design is now added to their candidates, the
  refinement runs on a smooth soft-min/soft-max of the log-eigenvalues
  (tightened in stages), and a Nelder-Mead polish follows: L-BFGS-B's
  finite-difference line search could stop after one iteration, depending on
  round-off in the start point. Nine of the ten E/ME comparison problems reach
  the brute-force optimum for every seed tried; ME on a multimodal sine model
  does for 5 of 10 seeds at the default `n_starts=10` (9 of 10 at 40).
- **Vector-valued parameters got one FIM label for several rows.** A parameter
  declared as a single `Variable` of size n produced an n×n block but one
  name, which crashed `diagnose_identifiability` and mislabelled standard
  errors. Such parameters are now labelled `k[0] .. k[n-1]`
  (`discopt.doe.fim.fim_parameter_names`).

- **A blown-up ODE integration passed silently.** Explicit RK4 on a stiff
  system (k1 = 500, 50 steps) overflows to an infinite FIM, which
  `compute_fim` returned without comment, and `ODEExperiment.check_accuracy`
  compared nans and reported success. Non-finite results now make
  `check_accuracy` return `inf` and warn, and `compute_fim` warns about a
  non-finite FIM.

- **Designs over inputs spanning decades missed fast modes.** Multi-start
  candidates were uniform in each input, so sampling times in [0.01, 60] almost
  never fell early enough to see a rate constant of 5: every candidate FIM was
  singular and flat, and a 6-parameter tri-exponential design came back at log
  det -198 against an optimum of 42.87. Inputs whose bounds span two decades or
  more (lower bound > 0) now also get log-uniform candidates.
- **Vector-valued design inputs were collapsed to one value.** A single design
  `Variable` of size n (three sampling times) was optimized as one scalar, so
  all n entries came back equal. `optimal_experiment` and
  `batch_optimal_experiment` now refuse it and ask for scalar inputs.
- **Malformed prior FIMs were accepted or misreported.** A non-symmetric or
  indefinite `prior_fim` was used as given, and a wrongly shaped or non-finite
  one surfaced as "No feasible design point found". `compute_fim` and the
  design searches now validate it (`discopt.doe.fim.check_prior_fim`).

### Added
- **Constraints on what an experiment does.** `optimal_experiment` and
  `batch_optimal_experiment` take `response_bounds={"name": (lo, hi)}`, bounds
  on *predicted* responses at the nominal parameters (a temperature limit, a
  by-product cap), and `discopt.doe.predict_responses` exposes the predictions
  for general output constraints, including unmeasured quantities. pyomo.doe
  expresses these as model constraints; discopt could only constrain the design
  settings.
- **Relative-parameter FIM.** `scale_parameters=True` on both functions
  evaluates the criterion on `S F S`, `S = diag(|θ_nominal|)` (pyomo.doe's
  `scale_nominal_param_value`). This changes A-, E- and ME-optimal designs,
  which depend on the parameters' units. `prior_fim` stays in unscaled units
  (pyomo expects it pre-scaled, a silent trap), the returned FIM is unscaled,
  and a zero nominal value is refused. `ParameterScaledExperiment` is the
  underlying wrapper.
- `ode_experiment` initial values may name an unknown parameter, so an
  uncertain initial condition is estimated and enters the FIM (pyomo.doe
  models this with a constraint; discopt could not express it).
- `optimal_experiment(initial_designs=[...])`: designs to add to the
  multi-start (the current operating point, a previous round's design). In a
  10-variable design space random starts rarely reach the basin of a design
  that is already known.
- `ode_experiment(breakpoints=[...])`: times where the right-hand side jumps (a
  piecewise temperature or feed profile). Integration is split there, so RK4
  keeps its fourth-order accuracy: on pyomo.doe's reactor example the FIM
  error drops from ~3e-3 (50 steps across the profile, converging only at
  first order) to 1.7e-5 with 10 steps and 2e-8 with 50 steps per segment. All
  segments run in one `lax.scan`, so this costs no extra compile time.
- `optimal_experiment` warns when the FIM at the returned design is numerically
  singular (condition number of its diagonal-normalized form above 1e12, or a
  parameter with no information). Such a design optimizes round-off: e.g.
  Arrhenius `A` and `E` from an experiment at one constant temperature.

### Fixed (discrimination search)
- **Model-discrimination designs now really do multi-start.** The same defect
  fixed above in `optimal_experiment` was live, independently, in
  `_optimize_over_design`, which backs `discriminate_design` and
  `discriminate_compound`: it scored `n_starts` random candidates plus the
  `2*d` bound/centre points, then ran L-BFGS-B **once**, from the single best
  *sample*. On a rugged objective the best sample routinely sits in a different
  basin from the best optimum, so the other starts were never followed
  downhill and raising `n_starts` could not fix a wrong answer. Every feasible
  start is now refined and the best refined result wins; objective evaluations
  are memoised to pay back part of the cost. The visible symptom was a compound
  design that was not monotone in `discrimination_weight` -- at some weights it
  returned a run worse on *both* of its own criteria than the run returned at a
  neighbouring weight (measured: compound objective 2.44 where a 60x60 grid
  found 3.32). Designs may differ from previous versions; where they do, the
  new one has an objective value at least as good.

### Added
- **`discriminate_compound(..., normalize=True)`** combines **log-efficiencies**
  rather than raw criterion values. The default sums a log-determinant and a
  discrimination criterion that scales as `1/sigma^2`, so `lambda` is not
  dimensionless and the precision/discrimination crossover moves when the noise
  is restated -- halving sigma moves it from `lambda` 0.49 to 0.20 on the worked
  example. `normalize=True` divides each term by its own optimum, which is the
  compound criterion as Atkinson, Bogacka & Bogacki (1998) define it: both terms
  are `<= 0`, both are `0` at their own optimum, and `lambda` means the same
  thing across problems. It costs two extra optimisations and needs
  `precision_criterion="determinant"`. The default is unchanged.


## [0.4.0] - 2026-09-25

A large release. Highlights: campaigns (runs with conditions), robust designs,
dynamic (ODE) experiments, I- and G-optimal designs, categorical factors and
multi-objective (ParEGO) Bayesian optimization, `ModelCard` for saving a fitted
model, and constrained mixtures with ratio bounds.

**Compatibility:** this release requires **Python >= 3.12** and
**`discopt>=0.9`**. Some results change: batch designs now choose different
runs (they no longer waste the first ones), and the workbook adds a
`run_order` column.

### Fixed
- **Deviance-based tools work on a campaign.** `DevianceFunction` called
  `predict(theta, design)`, but a campaign's conditions live in its runs, so its
  `predict` takes `theta` alone and the call raised `TypeError`. It now adapts
  to either signature. Profiling a *parameter* never reaches that code, which is
  why this went unseen: only a combination (`expression=`/`function=`) on a
  campaign hit it.
- **A campaign's deviance uses its own sigma.** A campaign keeps its
  measurement errors on the per-run model and spells them out only when it
  builds the campaign model, so an attribute lookup found nothing and fell back
  to sigma = 1 -- a factor of 10,000 on a campaign measured to 0.01, and every
  deviance-based answer moves with it. The built model's `measurement_error` is
  now consulted as the authority of last resort, which every `Experiment`
  provides.
- **`mse_subset_selection` is fast enough to use.** It fits the model once per
  subset size, and each fit went through the base estimator: a model rebuild and
  a solver call every time, about 7 s for 7 parameters and worse from there. All
  `p` fits minimize the *same* deviance over different subsets of its
  coordinates, so the deviance is now built once and each fit is a bounded
  minimization of an already-compiled objective with an exact gradient. Seven
  parameters dropped from 7.3 s to 0.8 s, with the deviances, the critical
  ratios and the recommended subset unchanged (tests pin them against the
  estimator path). An experiment with no compiled path -- one that needs a solve
  -- still goes through the estimator.
- **`profile_likelihood` no longer reports a flat profile for a dynamic model.**
  Asking for a combination (`expression=` or `function=`) on an `ODEExperiment`
  returned `shape="flat"` and no interval, where the same quantity asked for as
  `parameter_name=` came back bounded. The deviance read the experiment's
  measurement error from a `measurement_error` attribute; a dynamic experiment
  spells it `sigma`, keyed by the measured state behind a `state@time` response
  name, so the lookup silently fell back to sigma = 1. With a true sigma of 0.01
  the deviance came out 10,000x too small and never crossed its chi-square
  threshold. All the spellings are now resolved, and an experiment that reports
  no measurement error says so instead of assuming 1. A profile of a combination
  also uses the experiment's own sensitivity matrix for the deviance gradient
  where it has one, which made the ODE case above about 5x faster.
- **A sweep over parameter values no longer recompiles the FIM.** The compiled
  Jacobian was cached per set of nominal parameter values, so anything that moves
  the parameters -- a robust design over draws, a profile, a Monte Carlo over the
  posterior -- paid a full trace per draw (0.15 s against 0.0002 s cached). The
  Jacobian does not depend on the nominal values (they enter through `x*`), so it
  is now reused whenever the model those values build is structurally identical,
  down to the callables behind a custom node; a model that really does fold its
  nominal values in, and an experiment edited after a first call, still recompile.
- **Model-based design is fast.** `compute_fim` rebuilt and recompiled the model on
  every call, about a second for an ODE model. It now caches a compiled Jacobian per
  experiment, and `clear_fim_cache` resets it. A three-batch joint design for a
  four-parameter reactor dropped from 358 s to 0.2 s, and a constrained greedy
  batch that did not finish in ten minutes now takes 1.4 s, with the same designs.
- **The GP preset no longer reads a small design as pure noise.** With about 8
  runs, "everything is noise" was the exact maximum-likelihood fit, so batches
  degenerated into exploration.
  - Hyperparameters are now fit by MAP with weak log-normal priors on the
    length-scales and noise (after Hvarfner et al. 2024).
  - `ard="auto"` compares log posteriors, which no longer under-selects per-factor
    length-scales in high dimension. BO regret in 12-D fell from 0.74 to 0.18.
  - Unreplicated coverage is 0.97, where it was 0.92.
  - The cost: when the response is mostly noise, intervals run
    overconfident. A few replicated runs, which give a pure-error noise
    estimate, fix it.
  - `priors=False` restores plain maximum likelihood.
- `discriminate_design` builds and jits each model once per call, and sequential
  discrimination is about 3× faster.
- `explore_design_space` reports and warns about points it could not evaluate,
  where it used to leave NaN silently.
- **`anova_report` no longer reports wrong sums of squares when an
  interaction is partly confounded with a block.** The decomposition used
  marginal (cell-mean) sums of squares, which are exact only for orthogonal
  terms, and the orthogonality check compared main effects pairwise. A day ×
  catalyst interaction in a Latin square replicated with a fresh randomization
  passes that check but is partly confounded with the operator block, so the
  table was silently wrong (SS 8.26 where a joint least-squares fit gives
  6.68), still marked `balanced`. Sums of squares are now computed by
  sequential least squares (Type I, factors then interactions in the order
  given). That is identical for orthogonal designs and correct for the rest.
  A term with fewer estimable degrees of freedom than its nominal count is
  refused as aliased, with a message that says what to do. A term that is
  estimable but not orthogonal is reported with a warning and `balanced=False`.
  The data-dependent "negative residual" guard is gone: it caught this case only
  when the data happened to push the residual below zero.
- **Batch designs no longer waste their first runs.** `linear_batch_design`,
  `batch_design_from_basis`, and the greedy strategy of `batch_optimal_experiment`
  picked the first run arbitrarily: until the accumulated FIM is full rank every
  candidate scores `log det = -inf`, and the E-criterion fallback is flat too,
  since `λ_min = 0`. Greedy never revisited those picks, so a 6-run straight-line
  design put one run at x = 6.97 instead of at an end. Rank-deficient rounds now
  maximize `log det(FIM + εI)`, with ε a tiny multiple of the typical single-run
  information, and the batch is polished by exchange sweeps (new
  `exchange_passes`, default 2; 0 restores pure greedy). The results match the
  known D-optimal designs: 3 + 3 at the ends for a line, 2 + 2 + 2 at the ends
  and midpoint for a quadratic, and the 3² factorial for a 9-run two-factor
  quadratic.
  The ridge is scaled per parameter, and the rank test runs on the
  correlation-scaled FIM, so parameters on wildly different scales (an
  Arrhenius k0 ~ 1e9 next to Ea ~ 6e4) get the same design as a well-scaled
  model instead of collapsing every run onto one point.
- **Flat optimal-design criteria converge.** The linear-design search now uses
  tight L-BFGS-B/SLSQP tolerances. The default ones stopped a quadratic's center
  points at 4.86 and 5.05 instead of 5.0.
- **`fit_least_squares` reports a FIM consistent with its standard errors.**
  `fim` was `JᵀJ/σ²` with the *declared* measurement error, while the standard
  errors used the residual estimate, so `inv(fim)` disagreed with the reported
  covariance by `σ̂/σ` (0.092 vs 0.020 in a simple line fit). `fim` now uses
  the same σ. The result also carries `covariance`, `sigma` and `sigma_source`
  (`"residual"` or `"declared"`). The CLI rescales before writing the
  workbook's FIM, so `discopt doe extend` still adds new runs on the declared-σ
  scale and behaves as before.
- **`anova_report` analyzes 2-level factorials with centre points
  correctly.** Centre runs were treated as a third level of every factor. That
  gave each factor two df, aliased every factor's "centre" contrast with every
  other's, and made `discopt doe anova` fail on any `factorial-2level` workbook
  with `--center-points` once an interaction was requested. Now each factor is
  coded -1/+1 with the centres at 0 (one df each), and the centre runs add a
  one-df `curvature` term, the classical test for curvature, plus pure error.
  The results match an equivalent least-squares fit exactly. Centre rows are
  recognized by the `is_center` flag or, for data read back from a workbook, as
  the runs where every numeric factor sits at the midpoint of its two levels.
- **`project_to_simplex(..., bounds=)`** is now the exact Euclidean projection
  onto the bounded simplex. It used to clip after projecting, which could leave
  the sum off the total. **`sample_simplex(..., bounds=)`** now samples the
  bounded region uniformly, where clip-and-rescale could push a component back
  outside its bounds. Infeasible bounds now raise instead of producing a design
  that violates them. The Scheffé templates check the bounds up front with a
  clear message.
- `template_parameter_names` accepts `n_inputs` positionally.
- `anova_report` raises a `ValueError` naming a missing column instead of a
  bare `KeyError`.
- **`AnovaTable.summary()`** prints `---` for the Total row's mean square
  instead of a misleading `0.0000`.

### Added
- **Ratio bounds on a mixture region.** Formulations are stated in ratios far
  more often than in component bounds -- an emulsifier that has to be two to
  three times the oil, a solvent-to-solids ratio a coating has to hold -- and
  neither the classical design nor a search could express one.
  - `extreme_vertices(bounds, ratios={("emulsifier", "oil"): (2.0, 3.0)})` and
    `extreme_vertices_design(..., ratios=...)` take them. A ratio is linear once
    multiplied through by the denominator, so it cuts the region with a straight
    face like any other constraint -- but the region stops being a slice of a
    box, so the corners come from general constraint enumeration rather than the
    McLean-Anderson rule. Edges, faces and centroids follow the new geometry,
    and an unsatisfiable ratio says that the ratios, not the bounds, closed the
    region.
  - `ratio_constraints(numerator, denominator, low, high)` gives the same
    statement as `h(design) >= 0` callables, for `optimal_experiment`,
    `robust_optimal_experiment` or any other search that takes constraints. They
    stay finite where the ratio itself is undefined, at a zero denominator.
- **`quadratic_from_fit`: a quadratic fitted elsewhere, in this package's
  convention.** A model fitted through a formula interface names its terms after
  the formula (`Intercept`, `I(x1 ** 2)`, `x1:x2`) while the RSM tools speak
  `b0`, `b11`, `b12`, so using `canonical_analysis` or `stationary_point_ci` on
  someone else's fit meant writing two parallel name lists in exactly the right
  order. Getting the cross-term order wrong is silent: the analysis still runs
  and reports the wrong stationary point. The adapter takes any fit with named
  coefficients (a statsmodels result, a pandas `Series`, a mapping) plus the
  factor names, recognizes the usual spellings (`I(x ** 2)`, `x:x`, `x_sq`,
  `x^2`, `a:b`, `a*b`, `Intercept`, `const`), and returns a
  `fit_least_squares`-shaped dict -- estimates, reordered covariance and
  residual degrees of freedom -- that the analysis functions accept directly. It
  also reports which source term each coefficient came from, and an unrecognized
  term raises with what it searched for rather than guessing (`aliases=` covers
  the rest).
- **Robust designs take constraints, and criteria beyond D.**
  `robust_optimal_experiment` optimized over bounds only and refused anything
  but D-optimality, so a schedule it produced could be one nobody can run --
  two samples at the same instant, say.
  - `equality_constraints` / `inequality_constraints` are the same per-run
    callables `batch_optimal_experiment` takes (`g(design) == 0`,
    `h(design) >= 0`), so a minimum spacing between sampling times carries over
    from the local design to the robust one. The search switches to SLSQP when
    any are given, rejects infeasible refinements rather than returning them,
    and says so when no start reaches a feasible point.
  - `criterion="A"` (minimize `tr(F⁻¹)`) and `criterion="E"` (maximize
    `lambda_min`) join `"D"`, for both `robust="expected"` and `"maximin"`,
    each with the matching efficiency scale. D remains the default and the one
    to prefer: its efficiency is invariant to parameter scaling, which is what
    makes values from different samples commensurable, and the docstring says
    so.
  - `reference_scores` generalizes `reference_log_dets` (still accepted for D,
    and an error for A or E rather than silently misread).
  - Max-min now optimizes in epigraph form -- maximize `t` subject to every
    sample's efficiency being at least `t` -- instead of minimizing a
    non-smooth worst case with Powell. It is never worse and sometimes better
    (worst-case efficiency 0.60 to 0.63 on the book's reactor schedule), and it
    is what lets the constraints be carried at the same time. **Max-min designs
    can shift slightly** as a result.
- **I- and G-optimality for nonlinear and dynamic models.** The prediction
  criteria existed only for models linear in their parameters; the FIM path had
  D, A, E and ME, all of which are about the *parameters*. Now
  `DesignCriterion.I_OPTIMAL` ("average_variance") and `G_OPTIMAL`
  ("max_variance") work in `optimal_experiment` and `batch_optimal_experiment`
  for any `Experiment`, including `ODEExperiment`.
  - For a model nonlinear in its parameters the row the prediction variance is
    built from is the *sensitivity* row `dy/dtheta`, which is what the FIM is
    assembled from anyway. `experiment_region(experiment, theta, bounds=...)`
    computes those rows once for the whole region; they depend on the nominals
    and the region, never on the design being searched, so each candidate costs
    one solve against a precomputed matrix.
  - The region defaults to the design bounds, sampled at `n_prediction_points`;
    `prediction_points` names explicit points and `prediction_region` reuses a
    region across calls.
  - An experiment with several responses (a dynamic experiment measuring a
    state at four times has four) contributes one row per response per point,
    so I averages over points *and* responses and G takes the worst of them.
  - The values are variances of the fitted response in its own units, since the
    FIM carries `1/sigma**2`. They agree exactly with the linear path's
    `evaluate_criterion(fim, "I"|"G", region=...)` on a model that is linear in
    its parameters, which is what the tests pin.
- **The workbook records the order the runs were actually executed in.** A
  design is randomized so drift cannot bias the factor estimates, and the order
  is stored so drift can be *looked for*. The second half of that bargain broke
  the moment a bench ran #7 before #3, because there was nowhere to say so.
  - The runs sheet now carries a `run_order` column next to the response -- the
    two columns the bench writes. Blank means that run went in `run_id` order,
    which is the randomized order the design was written in; a number records
    what actually happened.
  - `Workbook.run_order()` returns `{run_id: position}`, filling the blanks from
    `run_id`. Two runs claiming the same position is an error rather than an
    ambiguous order, and a non-numeric entry names the run it is on. A workbook
    written before the column existed still reads, as `run_id` order.
  - `NewParams.extra_columns` and `discopt doe new --extra-column NAME`
    (repeatable) add bookkeeping columns of your own -- operator, lot,
    instrument. They sit between the factors and the response, where
    `anova_report` looks for blocking factors, and a name clashing with a
    built-in column is refused.
- **Categorical factors in the BO loop.** `optimize_round(categorical={"catalyst":
  ["A", "B", "C"]})`. A GP measures distance between runs, so a categorical has
  to be encoded before it can be modelled at all, and coding levels 0, 1, 2
  invents an ordering and a spacing the chemistry does not have. The levels are
  one-hot encoded, so every pair is equally far apart and none lies between any
  others; the candidate pool is the product of the levels with the continuous
  box, so each level is offered at the *same* conditions rather than losing on
  the luck of the draw; and the level is written back to the workbook as itself,
  not as an index. A categorical factor needs no bounds.
- **Several objectives at once (ParEGO).** `optimize_round(objectives={"yield":
  "maximize", "impurity": "minimize"})`. Each requested run draws its own weight
  vector and scalarizes with an augmented Chebyshev function (Knowles 2006),
  which is what lets a scalarized search reach the concave parts of a front that
  a weighted sum cannot -- and what spreads a batch along the trade-off instead
  of crowding one end. The result carries `pareto_front`, the non-dominated
  completed runs, and `scalarization_weights`, in place of a single incumbent:
  with several objectives there is no single best run, and choosing a point on
  the front is a judgement about value, not about data.
- **A fitted model is a file now: `ModelCard`.** A model is only reusable if
  everything a prediction needs travels with it — the model form, the estimates,
  their covariance, and the noise estimate behind that covariance. `ModelCard`
  is that bundle as JSON:
  - `ModelCard.from_fit(model, fit, design_region=..., rows=...)` builds one from
    a `fit_least_squares` result; `save`/`load` and `to_json`/`from_json` move it
    between sessions. The expression is *parsed* on the way back in, never
    executed, so opening a card someone sent you runs none of their code.
  - `predict`, `standard_error` (the delta method) and `interval(kind="mean" |
    "prediction")` come with it, so a reloaded model answers *how well* and not
    only *what*. The critical value is t with the fit's degrees of freedom when
    sigma was estimated, normal when it was declared.
  - The card records the `design_region` it was fitted over, because that is the
    only thing that lets a later reader tell interpolation from extrapolation
    (`inside_design_region`), plus a digest of the runs, a timestamp and the
    package version. It deliberately does not carry the data.
  - `SymbolicModel.to_json`/`from_json` (and `to_dict`/`from_dict`) serialize a
    model on its own, carrying the response name and measurement error that
    `to_metadata` leaves to the workbook.
- **A workbook records the sigma behind its standard errors.** The stored
  information matrix is on the *declared*-sigma scale, which is what `extend`
  needs, so turning it back into the covariance the standard errors came from
  meant recovering the scale by hand from a stored standard error. `fit` now
  writes `sigma_hat`/`sigma_source` as well, `Workbook.fitted_sigma()` reads them
  back, and `Workbook.read_covariance()` does the rescaling. `do_fit` reports
  `sigma`, `sigma_source` and `degrees_of_freedom` in its result, on both the
  linear and the user-defined-model paths. Workbooks written before this return
  `(None, None)` and `None`.
- **Campaigns: runs with conditions.**
  - `campaign_experiment(model, runs)` turns a per-run model (a `SymbolicModel`,
    an `ODEExperiment` or an `Experiment` with design inputs) plus a list of run
    conditions into one experiment, so the FIM, identifiability,
    estimability and profile-likelihood tools take a whole campaign.
  - `fit_campaign` fits one with exact Jacobians and calibrated SEs.
  - `symbolic_experiment` wraps a `SymbolicModel` as an `Experiment`.
  - `sequential_doe` accepts runs that carry their conditions, so models
    with design inputs, including ODE models, work round by round.
  - `ParametricSurrogate.from_symbolic` builds the mechanistic BO surrogate
    from the same equation.
- **Robust designs.** `robust_optimal_experiment(..., robust="expected"|"maximin")`
  gives pseudo-Bayesian and max-min D-optimal designs over a sample of
  parameter values. `design_efficiencies` scores designs over that sample.
- **Identifiability and estimability.**
  - `profile_likelihood(..., expression="k*K")` or `function=` profiles a
    derived quantity, which can be identifiable when its parts are not.
  - Multi-start estimation (`n_starts=`) warns when distinct optima tie,
    as mirror solutions do.
  - `EstimabilityResult.raw_norms`, and `mse_subset_selection` /
    `estimability_rank(method="mse")`, choose how many parameters to
    estimate by the mean-squared-error criterion of Wu, McAuley & Harris
    (2011).
  - Correlation matrices carry parameter names: `correlation_frame()` and
    `correlation(a, b)`.
  - `quiet_solver()` silences base-discopt solver logging, and profiles and
    estimation use it by default.
- **Discrimination.**
  - `discriminate_compound` and `evaluate_discrimination_criterion` accept
    `prior_fims`, so designs account for data already collected. With data
    in hand, the compound design at weight 0 is now the D-optimal design
    given the data, and at weight 1 the Buzzi-Ferraris design.
  - A Box–Hill (1967) criterion (`DiscriminationCriterion.BH`).
  - `likelihood_ratio_test(..., boundary=)` applies the chi-bar-squared
    correction of Self & Liang (1987) for parameters on a bound.
- **ODE experiments.**
  - Public `jacobian`, `fim` and `response_function`.
  - `check_accuracy` compares against twice the steps.
  - `simulate` asks only for the inputs it uses.
- **`fit_least_squares`.** `sigma=` gives known-noise standard errors, and it
  warns, naming the parameters involved, when the Jacobian is rank-deficient.
  So does `check_jacobian_rank`.
- **Dynamic (ODE) experiments.** `ode_experiment(rhs, states=, parameters=,
  measured=, sample_times=, design_inputs=)` builds an `ODEExperiment`. Its
  sampling times, initial conditions and inputs (such as temperature) can be
  design variables. `compute_fim`, `optimal_experiment`,
  `batch_optimal_experiment`, the identifiability and estimability
  diagnostics, `profile_likelihood` and model discrimination all work on it.
  The ODE is integrated in JAX (RK4, or implicit trapezoid for stiff systems)
  inside one differentiable node, so the sensitivities are exact. The FIMs
  match the analytic results for A→B and A→B→C, and the optimal single
  sampling time for a first-order rate constant comes out at t = 1/k.
- **I- and G-optimal design, and candidate-set exchange.** `linear_optimal_design`,
  `linear_batch_design` and `batch_design_from_basis` accept `criterion="I"`
  (average prediction variance over a region) and `"G"` (maximum prediction
  variance) with a `region=` or `region_bounds=`. `design_region` builds the
  region's moment matrix, exactly by Gauss–Legendre quadrature on boxes of up
  to 4 factors. `candidate_exchange_design` runs a Fedorov exchange over a
  finite candidate list, for irregular regions, categorical factors, or
  choosing from the runs that are actually available. `relative_efficiency`,
  `d_efficiency` and `i_efficiency` compare designs. The textbook letters
  ("D", "A", "I", "G", ...) are accepted as criterion names.
- **Bayesian-optimization surrogates you can trust.** `gp_surrogate(noise=,
  ard=, ...)` is the new `"gp"` preset:
  - It estimates noise from exact replicates when there are any. Otherwise it
    fits the noise with a floor of 10% of the response SD and warns when the
    fit sits on that floor. `noise=` fixes a known noise, and `noise=0` suits a
    deterministic simulator.
  - It chooses one length-scale per input (ARD) or a shared one by BIC.
  - Its length-scale floor is sensible, and `seed` makes it reproducible.
  - `predict_latent` gives the uncertainty of the mean. EI and UCB use it by
    default, so EI decays as the optimum is pinned down instead of staying
    inflated by measurement noise.

  The old preset let the noise collapse to ~0 on unreplicated data. Its 95%
  intervals then covered ~79% of held-out points; they now cover ~91%.
- `optimize_round` also gains:
  - `candidates=` or a `candidate_sampler` callable, for known constraints
    and mixtures;
  - `infeasible_runs=`/`feasibility_column=`, where a classifier's
    P(feasible) steers away from runs that failed;
  - a `max_variance` (pure exploration) acquisition for active learning.
- The bootstrap surrogate adapter can include observation noise
  (`include_noise=True`).
- `Workbook.record_responses` records measured responses without touching
  openpyxl.
- **Screening designs and their diagnostics.**
  - `plackett_burman_design` (4 to 32 runs) and `definitive_screening_design`
    (Jones & Nachtsheim 2011, built from conference matrices).
  - `fold_over`, and `full_factorial_design` for general mixed-level factorials.
  - `fractional_factorial_design(..., generators=["D=ABC", ...])` builds a
    fraction directly from its generators. It needs no solver and never
    enumerates all 2^k runs.
  - `alias_structure` gives the defining relation, resolution, alias groups,
    and effect-correlation map of any two-level or three-level design,
    including nonregular ones.
  - `lenth_pse` and `half_normal_scores` handle unreplicated designs.
    `effects_estimates` now also estimates interactions and reports p-values.
    When no residual df are left it uses Lenth's PSE instead of returning NaN.
- **Response-surface analysis.**
  - `canonical_analysis` finds the stationary point and classifies it as a
    maximum, minimum, saddle or ridge.
  - `stationary_point_ci` gives a delta-method confidence interval on the
    optimum's location.
  - `steepest_ascent_path` and `ridge_analysis`.
  - `desirability` and `overall_desirability` (Derringer & Suich).
  - These accept a `fit_least_squares` result directly.
- **Prediction variance.** `prediction_variance`,
  `scaled_prediction_variance`, `fds_curve` (fraction-of-design-space plots),
  and `i_criterion`/`g_criterion`. They work over box and mixture regions, for
  the linear templates, any basis, or a `SymbolicModel`.
- **Restricted randomization.**
  - `blocked_factorial_design` uses minimum-aberration block generators and
    supports partial confounding.
  - `split_plot_design` builds split-plot designs, and `split_plot_anova`
    analyzes them with two error strata and variance components.
- **Space filling.**
  - `latin_hypercube_design(optimize="maximin")` uses Morris–Mitchell
    annealing.
  - `space_filling_metrics` reports minimum distance, φp, centered
    discrepancy, and projection gaps.
  - `quasi_random_design` gives Sobol and Halton designs, and
    `ClassicalDesign.to_unit_matrix()` rescales a design to the unit cube.
- **Constrained mixtures.**
  - `check_mixture_bounds` tests bound consistency and tightens implied bounds.
  - `extreme_vertices` and `extreme_vertices_design` (McLean & Anderson 1966).
  - Pseudo-component transforms, and `cox_direction_trace` for trace plots.
- **CLI and browser app templates.** `fractional-factorial` (generators; the
  `--runs` MILP search is CLI-only), `plackett-burman` and
  `definitive-screening` are available as `discopt doe new` templates and in
  the browser app. `latin-hypercube` takes `--optimize
  {discrepancy,maximin,none}`. `discopt doe anova` on a two-level design now
  also reports signed effects. On a saturated design it reports them against
  Lenth's PSE instead of failing.
- Follow-ups from using the new API in worked examples:
  - `coded_matrix`: a design's coded ±1 run matrix, with centre and middle levels
    at their coded positions.
  - `stationary_point_ci(..., center=, half_range=)`: natural units.
  - `effects_estimates` reports the `df` behind each standard error (residual
    df, or Lenth's m/3).
  - `split_plot_design(..., sub_plot_replicates=)`: several copies of the
    sub-plot factorial per whole plot.
  - `ridge_analysis` solves the degenerate "hard case" (`b` orthogonal to the
    leading canonical axis, including `b = 0`) in closed form instead of
    raising.
  - `check_mixture_bounds` states the tightened ranges.
  - `space_filling_metrics` warns when handed a natural-unit matrix without
    `bounds`.
- `fit_least_squares(..., level=0.95)`: the confidence level of the reported
  intervals. `initial` is now optional; a model linear in its parameters
  converges from the default start.

### Changed
- **Requires `discopt>=0.9`** (was `>=0.8`). The import-time guard now rejects
  discopt 0.8.x with an upgrade message.
- **Requires Python >= 3.12** (was `>=3.10`), because discopt 0.9 does. CI now
  tests 3.12 and 3.13.
- **I-optimal design search is faster.** `DesignRegion.moment_matrix` was a
  plain property, so the region's moment matrix `W` was rebuilt on every
  candidate evaluation inside the search even though a region is constructed
  once and never mutated. It is now cached per region. Measured on quadratic
  regions over a box: 1.8x fewer seconds per criterion evaluation with 2
  factors, 4x with 3, and 10x with 4, since the discarded work grows with the
  number of integration points. Results are unchanged.

### Docs
- `choosing-a-design.md`: replicating a Latin square is not enough to test an
  interaction. You must also drop a block, and the text now says so.
- `references.bib`: corrected the DOI of `atkinson1998-dt`
  (`10.1016/S0169-7439(98)00046-X`).

## [0.3.0] - 2026-08-16

### Added
- **The browser app is counted in Google Analytics.** A GA4 tag on
  `web/index.html` only — the docs are not instrumented — reporting to the same
  property as `kitchingroup.cheme.cmu.edu`, so the app's traffic lands beside
  the group site's and the two separate on the `hostname` dimension. Beyond the
  page view it records five events, because page views answer nothing about an
  app whose whole point is what people build with it: `design` and
  `design_failed` (which design types get generated, and which ones fail in the
  wild — otherwise visible only to the person who hit the error), `analyze` and
  `analyze_rejected` (the funnel question: do people run the experiments and
  come back with data?), and `boot_failed` (a Pyodide or wheel-install failure
  leaves the page dead on arrival and otherwise looks like an ordinary visit).
  The design type rides along as a `template` parameter, since GA4 event names
  take no hyphens. The snippet is wrapped rather than pasted verbatim: gtag.js
  has no local opt-out of its own, so a plain one would count every load from
  `build_web_app.py --serve` as a real visit. Every call is best-effort — read
  off `globalThis` so the Node test harness does not trip over a missing
  `window`, and an absent, still-loading or unconfigured `gtag` is a no-op.
  The masthead's "nothing is uploaded anywhere" is now "your data never leaves
  it", which is the claim that was ever the point and is still true.

### Changed
- **The `discopt` floor moved from 0.6 to 0.8.** 0.6 is still the release that
  introduced the public `discopt.parametric` API and the `"discopt.cli"` plugin
  hook this package is built on; 0.8 is what it is now pinned to, because that
  release fixes solver answers the constrained and model-based design paths
  depend on — a GDP disjunction wrongly reported `infeasible`, a false
  `Unbounded` on a bounded LP, vectorized models silently receiving no
  relaxation, and a non-zero `Constraint.rhs` ignored through the public API.
  The import-time guard (`_MIN_DISCOPT`) and its test moved with it. The browser
  app is unaffected: it never installs the base package, so the guard's
  "no dist metadata" branch is what it takes, as `web/test-wasm.mjs` confirms.

### Fixed
- **`anova_report(include_replicate=True)` was inert for most callers.** The flag
  was only honoured inside the `factors is None` branch, so it did nothing for
  anyone passing an explicit `factors=` list — the common case, and the one the
  CLI takes. `replicate` is a bookkeeping column that automatic detection skips
  and a caller naming its factors has no reason to list, which is exactly why
  the flag has to work in both cases: a request to block on replicate came back
  silently unblocked, with the replicate variance left in the residual and every
  F-ratio smaller than it should be. `discopt doe anova` carried a local
  workaround for this, now removed.

- **Model discrimination broke on any model with a large parameter.** Predicting
  a candidate design went through a dummy QP — `min Σ(θ - θ_nom)²` with the
  design pinned — purely to read back a point every term of which was already
  known. That objective is badly scaled when a parameter is large: an activation
  energy of ~8e4 leaves a KKT residual of 4e-6 against the solver's absolute
  1e-6 stationarity tolerance, and from discopt 0.8 on the stationarity guard
  correctly refuses to certify the point and returns `status="error"`, so
  `discriminate_design` died with *"No solution available in result"* on the
  canonical Arrhenius-vs-Eyring case. `_predict_with_covariance` now assembles
  `x*` directly via `fim._assemble_x_flat_direct` — the fast path `compute_fim`
  has taken since it was added — and falls back to the solve only for a
  constrained or implicit-state model that genuinely needs one. Guarded by a
  test that makes `Model.solve` raise.
- **Every mixture design was broken in the browser.** `scheffe-linear`,
  `scheffe-quadratic` and `scheffe-special-cubic` failed at design time with
  `No module named 'discopt.estimate'`: the mixture branch reached for
  `project_to_simplex` and `sum_constraint` through `discopt.doe`, whose
  package-level names resolved via `discopt.doe.design` — which imports the FIM
  machinery and the base package, neither of which exists in a WebAssembly
  build. The three helpers are pure simplex geometry and now live in a new
  `discopt.doe.simplex`, re-exported from `discopt.doe.design` so existing
  imports keep working. Found by `web/test-fuzz.mjs`; guarded by a hygiene test
  that *builds* a mixture design without the base package rather than only
  importing the module.
- **Browser app — a hidden element was not hidden.** The `hidden` attribute is
  honoured by a UA-stylesheet rule, which any author rule setting `display`
  outranks; `.boot { display: flex }` was enough to leave the analysis status
  line on screen permanently, so its spinner kept spinning after the work had
  finished — and was there before any workbook was dropped. A
  `[hidden] { display: none !important }` guard settles it for every element,
  and `test-dom.mjs` fails if the guard is removed while any element carries
  both `hidden` and a class.
- **Browser app — the analysis could stall in a backgrounded tab.** Each step
  yielded through `requestAnimationFrame` so the progress line would paint
  before Pyodide blocked the thread. Browsers stop firing frame callbacks for a
  tab that is hidden, backgrounded or fully occluded, so switching back to
  Excel after dropping a workbook left the analysis waiting for a frame that
  would not arrive until you returned — and a drop landing while it was stalled
  was silently ignored, which made it look permanent. The yield is now raced
  against a timer, and a drop during an analysis says so.
- **The regularizing ridge could decide the design.** `_RIDGE` is meant to keep
  `log det FIM` finite before a design reaches full rank, but as an absolute
  `1e-6` it outvoted the data whenever a parameter's information was smaller
  than that in its own units — which is ordinary, not exotic: an Arrhenius
  activation energy in J/mol has `∂y/∂Ea ~ 1e-4`, so its information is ~1e-8.
  For `k0·exp(-Ea/RT)` over T ∈ [300, 500] K at σ = 1 (the browser app's
  default, and its own worked example) a six-run design collapsed onto a single
  temperature and scored *higher* than the correct two-point design; the
  returned design identified neither parameter, silently. The ridge is now a
  fraction of the information in each direction, measured over the factor box,
  so it keeps the guard and loses the vote. Every design search and the FIM
  `fit` writes back are covered. A design is now independent of σ, as
  D-optimality requires, and `test_symbolic.py` pins that.

### Changed
- **Browser app — the analyze step runs on drop.** Dropping (or choosing) a
  filled-in workbook now reads it, fits the model, and runs the ANOVA on its
  own; the *Fit model* and *ANOVA* buttons are gone. Progress is reported while
  Pyodide works, and the fit and the ANOVA are independent, so whichever does
  not apply to a design explains itself instead of hiding the other's results.
- **Browser app — the right ANOVA for the design.** The factor-level ANOVA now
  runs only for designs built out of levels (the Latin-square family, 2-level
  factorials), where comparing level means *is* the analysis. On a continuous
  design every distinct factor value was becoming its own "level", which
  decomposes nothing and reports F-ratios against an aliased residual; those
  designs get the fit's regression ANOVA and coefficient tests instead. It
  still appears as a fallback when the fit could not run, labelled as one.

### Added
- **`discopt.doe.linear_design.basis_terms`**: the basis function multiplying
  each parameter, as factor powers (`{}` for the intercept, `{"T": 2}` for a
  pure square). It is `design_row`'s ordering knowledge in a form a caller can
  print, which is what lets the model be written out as an equation from
  workbook metadata alone; the test suite evaluates every term against
  `design_row` so the two cannot drift.
- **Browser app — the model, written out.** Step 1 shows the equation the
  design is built to estimate (`yield = b0 + b1·T + b11·T² + b12·T·P`), and the
  fit shows it again with the fitted numbers substituted — by sympy for a
  user-defined model, so the expression stays exact rather than being
  string-pasted. Designs with no model (the Latin-square family) show none.
- **Browser app — uploading a workbook fills step 1 in.** A campaign carries its
  whole design, so dropping one now shows the design that produced it —
  template, factors, and the options it was built with, including a
  user-defined model's expression and nominal parameters — instead of leaving
  the form on the page defaults. Factors come back in whichever editor style
  the template uses (continuous bounds, a low/high pair, a level list). A
  campaign the page cannot rebuild, such as a `--module` experiment, says so
  and leaves the form alone. New `design_spec_from_workbook` in
  `web/bootstrap.py`.
- **`web/test-fuzz.mjs`**: every design type, end to end, through the real page
  against real WebAssembly — fill the form, generate, write responses into the
  workbook, drop it back on step 2, check what the page shows. Randomization is
  seeded and the seed is printed, so a failure replays. It is the only test
  where the JavaScript and Python halves have to agree; it found the mixture
  bug above on its first run. Runs in CI, and `web/fake-dom.mjs` now holds the
  DOM stand-in that it shares with `test-dom.mjs`.
- **A user-defined model's fit reports the same statistics as a template's.**
  `_do_fit_symbolic` now returns coefficient t-tests, the
  Regression/Residual/Total decomposition and the summary (R², RMSE), and
  writes the ANOVA sheet into the workbook. For a nonlinear model these are the
  asymptotic forms — the footing its confidence intervals already stood on.
- **`do_fit` returns its regression statistics.** The per-coefficient
  t-statistics and p-values, the Regression/Residual/Total decomposition, and
  the summary (R², adjusted R², RMSE, F) were already computed and written to
  the workbook's ANOVA sheet, but were dropped from the returned dict, so every
  caller had to recompute the t-tests to answer the question a fit is usually
  asked. Now returned as `coefficients`, `regression_anova`, and `summary`.
- **Browser app — significance where it belongs.** Each fitted coefficient is
  marked ✓ or ✗ on whether its 95% interval excludes zero (equivalent to the
  t-test at α = 0.05, and the one rule that works for the nonlinear fit too,
  which reports intervals but no p-values), and the model's own
  Regression/Residual/Total ANOVA is shown with R². The glyph carries the
  verdict; colour only reinforces it. A fit with no residual left says so
  rather than presenting degenerate p-values as a result.
- **Browser app — actionable diagnostics for a workbook that cannot be
  analyzed.** A new `diagnose_workbook` entry point in `web/bootstrap.py`
  classifies every response and factor cell against both the formula-preserving
  and the `data_only` views of the sheet, so the page can name the runs at fault
  and say what is wrong with each: empty, text rather than a number, or — the
  case that looks like a perfectly good number in Excel — a formula whose
  computed result was never written to the file. Fewer completed runs than
  parameters is likewise called out rather than silently returning blank
  standard errors. `web/test-dom.mjs` covers the flow with no browser and no
  network.
- **Browser app** (`web/`, published at `/app/` alongside the docs): the design →
  download → fill in → upload → fit workflow, running entirely client-side on
  Pyodide with no server and no install. Workbooks round-trip with the CLI.
  Build it locally with `python scripts/build_web_app.py --serve`.
- **Classical designs** (`discopt.doe.classical`): `latin_hypercube_design`,
  `central_composite_design`, and `box_behnken_design`, plus matching
  `latin-hypercube`, `central-composite`, and `box-behnken` CLI templates. These
  record a regression basis (`--basis linear|quadratic`) rather than a model, so
  `discopt doe fit` works on them directly — including at factor counts the
  `response-surface-2d`/`-3d` templates do not cover.
- **`discopt.doe.linear_design`**: closed-form optimal design for models linear
  in their parameters. Every built-in template is of that form, so the Fisher
  information is exactly `XᵀX/σ²` and needs no autodiff; the test suite pins the
  result against the jax path to machine precision. `NewParams.use_linear_design`
  opts `do_new` into it. This is what lets model-based optimal design run where
  jax cannot be installed.
- `Workbook.parameter_names()`, which derives the parameter ordering from
  template metadata without constructing an `Experiment`.
- **User-defined models** (`discopt.doe.symbolic`) and a matching `symbolic` CLI
  template: write the response expression, name its parameters, and it is
  differentiated with sympy to design for it. Works for models nonlinear in
  their parameters, where the closed-form linear FIM does not apply — the tests
  pin the symbolic Jacobian against jax autodiff on Arrhenius,
  Michaelis-Menten, exponential-decay, and two-factor models. `fit` uses
  nonlinear least squares with that analytic Jacobian, and `extend` re-centres
  the next batch on the fitted values. The browser app gains a model editor
  that shows the parsed model and its derivatives as you type.
- `linear_design.batch_design_from_basis`, the greedy batch search factored out
  so it can be driven by any Jacobian-row provider — a basis function or a
  sympy derivative.
- `sympy` is now a runtime dependency (it has a WebAssembly build; jax does not).

### Changed
- `discopt.doe` now resolves its re-exports lazily (PEP 562). `from discopt.doe
  import X` is unchanged, but importing the package no longer pulls all 18
  submodules — and with them `discopt.estimate`, scipy, and the jax entry
  points. Submodules that do not need the base package or jax (`anova`,
  `classical`, `cli`, `latin`, `linear_design`, `screening`, `templates`,
  `workbook`) now import without either present, which `tests/test_import_hygiene.py`
  enforces and a new `wasm` CI job proves end to end.
- `discopt doe fit` derives its parameter ordering from metadata instead of
  rebuilding the `Experiment`, so it no longer requires `discopt.modeling`.
- Missing jax now raises an actionable error naming the alternatives, rather
  than a bare `ModuleNotFoundError` from inside a Jacobian call.
- Verified against `discopt` 0.7.0 and refreshed `uv.lock` to it (pulls `pounce-solver`
  0.9.0). The 0.7 release changes solver internals only — the `discopt.estimate`,
  `discopt.parametric`, `discopt.modeling` and `discopt.cli` surfaces this package
  consumes are unchanged — so the `discopt>=0.6` floor still holds and no code changes
  were needed.

### Security
- A campaign workbook stores a user-defined model as an *expression*, never as
  executable source, and reading one back never calls `eval`:
  `discopt.doe.symbolic.parse_expression` walks Python's AST and rebuilds the
  sympy tree node by node, rejecting attribute access, subscripts, lambdas,
  comprehensions, and any call outside a fixed function list. Opening a
  workbook someone sent you therefore executes none of their code.

### Documentation
- **The committed notebook outputs are now re-generated and gated.** Jupyter Book
  runs with `execute_notebooks: "off"`, so the committed outputs *are* the
  published book — and nothing re-ran them after the initial commit. Eight of the
  nine had drifted, and `latin-designs.ipynb` no longer ran at all. New
  `scripts/execute_notebooks.py` executes them and writes the outputs back
  (`make notebooks`); a `notebooks` CI job runs it with `--check` so this cannot
  recur silently. All notebooks re-executed, plus these content fixes:
  - `latin-designs.ipynb` asked for a row×treatment interaction on a single
    Latin square. Row and treatment determine column there, so the interaction
    subspace contains the column main effect and the terms are aliased — the
    non-orthogonality guard now (correctly) refuses it, and the notebook errored
    out on that cell. The section is rewritten to explain the aliasing, show the
    refusal deliberately, and demonstrate the two ways out: replicate and block
    on `replicate`, or drop `column` and pay for the interaction with a block.
  - `tutorial_batch_doe.ipynb` demonstrated `sequential_doe` with the exact
    replicate-confusion antipattern its docstring warns about: a runner always
    returning `{"y": ...}`, so observations taken at different designed times
    were fitted as replicates at one condition and `k_hat` wandered (0.219,
    0.543, 0.586 against `k_true = 0.7`). It now uses the prescribed stateful
    experiment, converging to 0.693, and explains why.
  - `active-learning.ipynb` drew its simulated measurement noise from
    `np.random.default_rng()` with no seed — fresh entropy on every call, so the
    notebook could not reproduce its own numbers. It now uses a seeded
    generator. Its `ConvergenceWarning` filter matched on the message text,
    which a `ConvergenceWarning` does not contain, so the filter never fired;
    it now filters on the category.
  - `identifiability-estimability.ipynb` published ~55 KB of solver log lines,
    ANSI escape codes and absolute `site-packages` paths from the deliberately
    singular fit it is built around. The solver's tracing is quieted via
    `RUST_LOG`, the `nan`-standard-error `RuntimeWarning` is filtered (the
    summary tables already report it), and the repeated `discopt.solver`
    "duals withheld" warning is scoped away from the profile loop — leaving the
    one occurrence where it is the point.
- **New chapter: "Choosing a design"** (`docs/choosing-a-design.md`), a router
  from the question you are trying to answer to the design that answers it —
  screening, blocking, response surfaces, space filling, optimal design,
  mixtures and your own model — with the run-count and criterion (D/A/E/ME)
  guidance, the pitfalls that cost a batch of experiments, and links into the
  notebook that works each one through. The browser app links to it from the
  design-type selector and its footer.

## [0.2.0] - 2026-07-12

First public release on PyPI.

### Added
- Design-of-experiments plugin for the `discopt` modeling language, packaged as the
  `discopt.doe` PEP 420 namespace subpackage.
- `discopt doe` CLI verbs (via the `discopt.cli` entry-point group) and the
  `discopt-doe-install-skill` console script.
- Optional `gui` (Streamlit app) and `ml` (scikit-learn surrogates) extras.
- Pre-commit hooks (ruff lint/format + hygiene) enforced identically locally and in CI
  (`lint` job), plus a release `Makefile` and an OIDC trusted-publishing workflow
  (`publish.yml`).

### Fixed
- `optimal_experiment`: constrained designs no longer spuriously raise
  "No constraint-feasible design point found" when the single SLSQP refinement seed
  diverges (observed on macOS/Accelerate). It now falls back to a multi-start SLSQP
  refine and keeps the best feasible design.

### Changed
- Depend on `discopt>=0.6` from PyPI (removed the temporary `[tool.uv.sources]` git pin).

[Unreleased]: https://github.com/jkitchin/discopt-doe/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/jkitchin/discopt-doe/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/jkitchin/discopt-doe/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/jkitchin/discopt-doe/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/jkitchin/discopt-doe/compare/v0.7.1...v0.8.0
[0.7.1]: https://github.com/jkitchin/discopt-doe/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/jkitchin/discopt-doe/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/jkitchin/discopt-doe/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/jkitchin/discopt-doe/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/jkitchin/discopt-doe/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/jkitchin/discopt-doe/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/jkitchin/discopt-doe/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/jkitchin/discopt-doe/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/jkitchin/discopt-doe/releases/tag/v0.2.0
