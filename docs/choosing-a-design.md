# Choosing a design

Every design in this package answers a different question, and picking the
wrong one is the most expensive mistake in the whole workflow — you find out
only after the experiments are run. This page is the router: start from what
you want to know, and it points at the design, the option settings that matter,
and the notebook that works it through.

The design names below are exactly the ones in the **Design type** menu of the
[browser app](https://jkitchin.github.io/discopt-doe/app/), and the same names
the CLI takes as `discopt doe new --template NAME`.

## Start here

| What you want to know | Design | In the app |
| --- | --- | --- |
| Which of these factors actually matter? | 2-level factorial | `factorial-2level` |
| …and there are too many of them for every combination | Fractional factorial, Plackett-Burman | `fractional-factorial`, `plackett-burman` |
| …and some may act through curvature | Definitive screening | `definitive-screening` |
| …and there are more of them than runs I can afford | Supersaturated | `supersaturated` |
| …and they have three or more levels (catalysts, solvents, …) | Generalized subset, orthogonal array | `generalized-subset`, `orthogonal-array` |
| …and some factors are hard to change, or runs come in batches | Split-plot, blocked factorial | Python: `split_plot_design`, `blocked_factorial_design` |
| …and the runs go in a 96- or 384-well plate | Any design, then a plate layout | Python: `plate_layout`, `plate_analysis` |
| …and something I cannot hold constant is also varying | Latin square family | `latin-square`, `graeco-latin`, `hyper-graeco-latin` |
| Which settings keep the result steady when things I cannot control vary? | Taguchi robust design | `taguchi` |
| Where is the optimum, and what does the surface look like near it? | Central composite, Box-Behnken, Doehlert | `central-composite`, `box-behnken`, `doehlert` |
| Nothing yet — I want coverage before I commit to a model | Latin hypercube | `latin-hypercube` |
| …and probably only a few of the factors will matter | MaxPro | `maxpro` |
| …and each factor can only be set to a few values | Uniform design | `uniform` |
| How precisely can I pin down *this* model's coefficients? | Model-based optimal | `linear`, `polynomial-1d`, `response-surface-2d`, `response-surface-3d` |
| Same, but my factors are proportions of a blend | Scheffé mixture | `scheffe-linear`, `scheffe-quadratic`, `scheffe-special-cubic` |
| Same, but my model is not in that list | Symbolic | `symbolic` |
| What is the best operating point? (not: what is the model?) | Active learning | CLI: `discopt doe optimize` |
| Which of two rival models is right? | Discrimination design | Python: `discriminate_design` |

Rows marked CLI or Python are not in the browser app. Active learning needs a
surrogate refit between rounds, and discrimination needs the base `discopt`
solver; both are one command or one function call away at the keyboard (see
{doc}`the CLI workflow <notebooks/doe_cli>`). The split-plot and blocked
designs are one function call each in Python.

## Which factors matter? — screening

**`factorial-2level`.** Run every combination of each factor at a low and a
high level. With $k$ factors that is $2^k$ runs, and from them you get a signed
estimate of every main effect and every interaction, plus an ANOVA table
{cite:p}`BoxHunter2005,Montgomery2017`. Levels may be numbers or strings, so
"catalyst A vs catalyst B" is a factor like any other.

Use it *first*, before fitting any response surface. A quadratic model in five
factors costs 21 coefficients; a screening run that shows three of the five do
nothing turns that into a 10-coefficient model over a smaller box.

- **Centre points** (run at each level of any categorical factor) buy you two things for a handful of
  extra runs: a pure-error estimate that does not assume the model is right,
  and a curvature check — if the centre response sits well off the plane
  through the corners, a 2-level design cannot describe your system and you
  want a response surface.
- **Replicates** repeat the whole design. Replicate when your measurement noise
  is the thing you are unsure about; add centre points when the *model form* is
  what you are unsure about.
- $k \gtrsim 7$ makes the full factorial unaffordable (128 runs). Drop to one
  of the designs below.

Worked through in {doc}`notebooks/factor-screening`.

### Many factors, few runs

**`fractional-factorial`** runs a $2^{k-p}$ fraction of the full factorial.
Give the fraction by its generators, e.g. `D=ABC`, which works everywhere
including the browser app. Or, in Python and at the command line, ask
`fractional_factorial_design` to search for a fraction of a given size and
resolution; the search needs the base `discopt` solver. Every fraction aliases
some effects with others. `alias_structure(design)` prints the defining
relation, the resolution and the alias groups, so check it *before* you run
anything. `fold_over(design)` adds the mirror-image runs that break a
resolution III design's main-effect aliases; for a campaign workbook,
`discopt doe foldover` does the same and appends them as a second batch.

**`plackett-burman`** estimates up to $N-1$ main effects in $N$ runs, where $N$
is a multiple of 4 {cite:p}`PlackettBurman1946`. Its main effects are only
*partially* aliased with two-factor interactions, which spreads a real
interaction thinly over many columns rather than onto one.

**`definitive-screening`** uses three levels and $2m+1$ runs. Main effects are
orthogonal to every two-factor interaction *and* every quadratic effect, so a
curved factor is not mistaken for an inert one {cite:p}`jones2011`. Analyse it
with `fit` and the default linear model, then follow up on what is active.

**Supersaturated designs** go further still: fewer runs than factors, e.g.
22 factors in 12 runs {cite:p}`BoothCox1962,Lin1993`. Not every main effect
can then be estimated, so the design only works when few factors are active.
`supersaturated_design(factors, n_runs)` builds a balanced design whose
columns are as close to orthogonal as possible, minimizing $E(s^2)$, the mean
squared inner product of pairs of columns. `supersaturated_metrics` reports its
efficiency against a lower bound
{cite:p}`Nguyen1996,TangWu1997,BulutogluCheng2004`; 1 proves the design
optimal, but the bound is not always attainable. Analyse the
results with `lasso_screening`, not with `effects_estimates` or ANOVA, whose
contrasts assume orthogonal columns. It selects factors with the Lasso and
AICc {cite:p}`Tibshirani1996,HurvichTsai1989`, prunes weak ones, and refits
the rest. {cite:t}`MarleyWoods2010` found that this works while about $n/3$
or fewer factors are active; the simulations in
{doc}`notebooks/supersaturated-designs` suggest sizing the design for about
$n/4$. Confirm the survivors with a follow-up factorial. At the command line, `discopt doe new supersaturated` creates the
workbook and `discopt doe screen` analyses it, printing the follow-up
factorial command for the factors it selects. In the browser app, choose
*Supersaturated* under Screening; uploading the filled workbook runs the same
Lasso screening and offers to set up the confirmation design in step 1.
Worked through in {doc}`notebooks/supersaturated-designs`.

A design with as many effects as runs leaves no residual degrees of freedom and
so no ANOVA. `discopt doe anova` then reports the effects against Lenth's
pseudo standard error {cite:p}`lenth1989`, which assumes most effects are inert.
`lenth_pse` and `half_normal_scores` give the same numbers in Python.

### Factors with more than two levels

Squeezing a four-solvent factor into a low/high pair throws away the
question you wanted answered. Two designs fraction a *mixed-level* factorial
instead.

**`generalized_subset_design(levels, reduction)`** cuts the full factorial
by an integer `reduction` {cite:p}`Surowiec2017`. When every factor has at
least `reduction` levels, every level of every factor stays in the design in
near-equal numbers; a factor with fewer levels can lose levels from a subset,
and the function warns when it does. The `reduction` complementary
subsets together make up the full factorial, so you can run subset 0 and add
subset 1 later if you need to (`subset=[0, 1]` returns them as blocks). It is
not orthogonal in general, so use it for main effects.

**`orthogonal_array_design(levels)`** assigns factors to the columns of a
catalogued orthogonal array: L4–L64 for two levels, L9/L27/L81 for three,
L16b/L64b for four, L25 and L49 (the Rao-Hamming arrays {cite:p}`Rao1947`),
L12 (Plackett-Burman {cite:p}`PlackettBurman1946`), and the mixed L18
($2^1 3^7$) {cite:p}`Hedayat1999`. Main effects are exactly orthogonal. Interactions are
aliased with main effects, and each column's generator label shows which.
Columns use Taguchi's 1-based numbering, so a textbook column assignment
carries over directly. When no array matches the levels exactly, it uses
Taguchi's two standard techniques {cite:p}`Phadke1989`. *Dummy levels* put
two 2-level and three 3-level factors in L18. *Column merging* builds a
4-level factor from three columns of a two-level array, which puts one 4-level
and four 2-level factors in L8.

Analyse multi-level designs with `anova_report` (and, for Taguchi studies,
the `taguchi_analysis` response tables). Do not use `effects_estimates`:
it is a two-level tool and reports a single "effect" between two levels of a
three-level factor.

### Robust settings — Taguchi designs

When the goal is settings that work *despite* noise you cannot control in
production (raw-material lot, humidity, operator), **`taguchi_design(control,
noise)`** crosses an inner array of control factors with an outer array of
noise factors. **`taguchi_analysis(rows, y, kind=..., design=design)`**
reduces each control setting's responses to a signal-to-noise ratio and
reports the response tables, ranks and best levels. Passing `design=` lets it
reject noise factors given as control factors and name any control settings
with missing responses {cite:p}`Taguchi1987,Phadke1989`. S/N ratios and crossed arrays have
well-known critics {cite:p}`Box1988,Nair1992`. A combined-array
response-surface model is the common alternative when runs are expensive
{cite:p}`Myers2016`.

All three are worked through in {doc}`notebooks/mixed-level-designs`. In the
app and on the command line they are the `generalized-subset`,
`orthogonal-array` and `taguchi` templates, analysed with `discopt doe anova`
(which adds the S/N response tables and best levels for a Taguchi workbook,
and a table of level means for the other two; when the factors are not
orthogonal in the runs, as in most generalized subset designs, those are
least-squares adjusted means, and the result says so). Either Taguchi array is
the full factorial of its factors when that is smaller than the smallest
orthogonal array that fits: a single two-level noise factor gives a 2-run outer
array, not L4. `--outer-array full` or `--outer-array L4` chooses explicitly.
A generalized subset design that cannot
estimate every main effect, such as any two-factor design run as a single
subset, is refused when you create it:

```bash
discopt doe new generalized-subset -o gsd.xlsx --reduction 2 \
    --levels cat:A,B,C --levels solvent:w,x,y,z --levels T:50,80
discopt doe new orthogonal-array -o oa.xlsx --array L9 \
    --levels T:50,65,80 --levels P:1,2,3 --levels cat:A,B,C
discopt doe new taguchi -o robust.xlsx --sn nominal \
    --levels T:50,65,80 --levels P:1,2,3 --levels cat:A,B,C \
    --noise lot:L1,L2 --noise humidity:30,70
```

## Something else is varying — blocking

**`latin-square` (3 factors), `graeco-latin` (4), `hyper-graeco-latin` (5).**
When a nuisance variable — day, operator, batch of feedstock, position in the
furnace — will vary whether you like it or not, a square design arranges the
runs so that its effect is *estimated and removed* rather than left in the
residual {cite:p}`Fisher1935,Cochran1957`. One factor is the treatment you care
about; the rest are blocks.

The cost is severe constraints on shape. Every factor must have the same number
of levels $k$; a Latin square is then $k^2$ runs instead of $k^3$, which is the
whole point. Graeco-Latin squares need $k \ge 3$ and $k \ne 6$;
hyper-Graeco-Latin needs three mutually orthogonal Latin squares, so
$k \in \{4, 5, 7, 8, \ldots\}$.

```{warning}
A single Latin square cannot test an interaction. Row and treatment together
determine column, so the row×treatment subspace already contains the column
main effect — the terms are aliased, and `anova_report` refuses the fit rather
than reporting an F-ratio for a term that is partly some other term. Getting an
interaction means giving something up: replicate the square *and* drop one
block from the model, spending its degrees of freedom on the interaction.
Replicating alone is not enough: with every block still in the model the
interaction stays confounded (fully or partly, depending on how the second
square was randomized) with a block, and `anova_report` either refuses it or
warns that the sums of squares depend on term order. Shown in
{doc}`notebooks/latin-designs`.
```

**Batches and hard-to-change factors.** When a nuisance variable splits the
runs of a factorial into batches, `blocked_factorial_design` confounds the
highest-order interactions with the blocks, so the main effects stay clean.
When a factor is slow or expensive to change, such as a furnace temperature, the
runs are really a **split-plot**. The factor is set once per *whole plot*, and
the other factors vary within it. `split_plot_design` builds that structure and
`split_plot_anova` tests each effect against the right error term
{cite:p}`Jones2009-splitplot`. Analysing a split-plot as if it were fully
randomized makes whole-plot effects look far more significant than they are.

**Well plates.** Wells differ by row, column and distance to the edge, so which
well a run goes in matters as much as which runs you choose. `plate_layout`
takes any design on this page and spreads its conditions evenly over the plate,
and `plate_analysis` removes the position effects from the readings. See
{doc}`notebooks/well-plates` for the mechanics, and
{doc}`notebooks/media-optimization` for a two-plate campaign that screens eight
medium components and then puts a response surface on the three that survive.

## Where is the optimum? — response surfaces

Both designs here fit a full quadratic — intercept, main, square and cross
terms — which is the cheapest model that has a stationary point to find
{cite:p}`Box1951,Montgomery2017`.

**`central-composite`** is the classic: a $2^k$ factorial core, $2k$ axial
points, and centre replicates.

- **Axial distance** `rotatable` makes prediction variance depend only on
  distance from the centre, which is what you want when you do not know which
  direction matters. `face` puts the axial points on the face centres, giving a
  3-level design.
- By default every run stays inside the bounds you typed. Tick **axial points
  outside bounds** for the textbook scaling, where the axial runs sit beyond
  them — only if those settings are actually reachable.

**`box-behnken`** never visits a corner of the design box: every run sits at an
edge midpoint, so no single run combines the extreme level of *every* factor
{cite:p}`BoxBehnken1960`. Choose it when the corners are dangerous, infeasible,
or simply outside what the equipment will do. It needs 3–5 factors (a central
composite handles 2–6).

**`doehlert`** spreads its runs evenly over a sphere: in coded units, every run
is the same distance from its nearest neighbours {cite:p}`Doehlert1970`. (Each
factor is then scaled to its own range, so in natural units the sphere becomes
an ellipsoid.) With two factors it
is a hexagon around the centre. It needs `k² + k` runs plus centre points, which
for 2–4 factors is as few as a central composite or Box-Behnken design, or
fewer. Two properties set it apart:

- **The factors get different numbers of levels.** The first factor gets 5, the
  last gets 3, and any factor between them gets 7 {cite:p}`DoehlertKlee1972`. List the factor that is
  hardest or costliest to change last.
- **The design is a regular lattice.** A follow-up design can reuse runs you
  have already done, in two ways (below).

What you give up is orthogonality. Beyond two factors the design is not
rotatable either. Each factor is scaled to its own bounds, so every run stays
inside the ranges you typed.

**Moving the design.** When the best run is on the edge of the region, the
optimum is probably outside it {cite:p}`Ferreira2004`. Move the centre onto that run and the new
design shares `2k` design points with the old one: the old centre, the new
centre, and the runs next to both. With a single centre point, only 3 runs are
new with two factors and 7 with three. At the default of 3 centre points the
new centre's two extra replicates are new runs as well (5 and 9 in all), while
the old centre's replicates are carried over. The step sizes stay the same, so the new region is the old one
translated, and some new runs fall outside the bounds you first typed. Give a
hard limit for any factor that cannot go further. If the best run is the
centre, the optimum is inside the region: fit the quadratic and locate it with
canonical analysis instead.

**Adding a factor.** A `k`-factor Doehlert design is the slice of the
`(k + 1)`-factor design where the new factor sits at its centre
{cite:p}`Ferreira2004`. So a factor you
held fixed can be brought in later, and every run already made is reused: only
`2(k + 1)` runs are new (6 going from two factors to three). The old runs count
as made at the midpoint of the range you give the new factor, so centre that
range on the value it was held at. The new factor gets 3 levels.

Both write a **new** campaign workbook. The shared runs are copied into batch 1
with their measurements, every replicate included; the new runs are batch 2. The
source workbook is not changed. Runs are matched to the new design within a quarter
of a level step, so values rounded in a spreadsheet (1.67 for 1.6667) still count as
done; old runs outside the new design are listed, not silently dropped.

```bash
discopt doe shift dhl.xlsx -o dhl2.xlsx --to-best max          # or --center T=400 --center P=3
discopt doe shift dhl.xlsx -o dhl2.xlsx --to-best max --limit T:300:430
discopt doe add-factor dhl.xlsx -o dhl3.xlsx --input S:10:30     # old runs were at S = 20
```

`--center` takes one `NAME=VALUE` per factor. A factor you leave out stays at
the current design centre (the midpoint of its range), so `--center T=400` on
this design moves along `T` only, to `T=400, P=3`. The centre that results must
still be a point of the design's lattice.

The browser app offers both under **Next Doehlert design** once a Doehlert
workbook is analyzed, and so does the GUI (`discopt doe gui`). In Python,
`shift_doehlert(design, new_center)` and `add_doehlert_factor(design, name,
bounds)` return a `DoehlertUpdate` with `new_runs`, `reused_runs` and the full
`.design`, which can be moved or enlarged again.

After the fit, `canonical_analysis` locates the stationary point and says
whether it is a maximum, minimum, saddle or ridge. `stationary_point_ci` puts a
confidence interval on its location {cite:p}`delcastillo2001`. A flat optimum
performs well but is poorly located, and the interval says so.
`steepest_ascent_path` gives the classical path out of a first-order region,
and `ridge_analysis` gives the best point at each distance from the centre. To
compare designs *before* running them, `scaled_prediction_variance` and
`fds_curve` show how evenly each one predicts over the region
{cite:p}`zahran2003`. `desirability` and `overall_desirability` combine
several responses into one {cite:p}`derringer1980`.

## No model yet — space filling

**`latin-hypercube`.** A stratified sample over the continuous box: each factor
is split into $n$ equal-probability strata and each stratum is used exactly
once, so the sample covers every factor's range no matter how many factors
there are {cite:p}`McKay1979`. Unlike every other design here, *you* set the
run count — it is not dictated by the factor count.

Reach for it when you want coverage without committing to a model form: fitting
a surrogate, mapping a region before deciding where to look closely, or feeding
an active-learning loop. The **fit model** option (`linear` or `quadratic`)
only tells the later `fit` step which basis to estimate; it does not change the
sample.

The **space-filling criterion** chooses among the many Latin hypercubes of the
same size. `discrepancy` (the default) makes the points uniform. `maximin`
pushes the closest pair of points as far apart as possible, which suits fitting
a Gaussian-process surrogate {cite:p}`morris1995`. `maxpro` keeps the points
apart in every projection onto a subset of the factors (next paragraph).
`space_filling_metrics` scores any design on all of these criteria, and
`quasi_random_design` gives Sobol and Halton sequences for comparison; a Sobol
sequence is the one to use if you will add runs later, because it can be
extended without losing its balance.

**`maxpro`.** A maximin design spreads runs out in the full space, but two runs
can be far apart there and still share nearly the same value of one factor. If
only a few factors turn out to matter, which is common, the design that counts
is the projection onto those factors, and a maximin design can have
near-duplicate runs in it. The maximum projection criterion
{cite:p}`joseph2015` penalizes any pair of runs that nearly agree in *any*
factor, so a MaxPro design stays space-filling in every subset of the factors.
By default the design is polished continuously and runs may leave the Latin
strata; **Keep it a Latin hypercube** (`--latin`) keeps one run per stratum.
The polish costs $O(n^2 k)$ per iteration, so above 200 runs it is skipped
unless you ask for it (`polish_iter=`, `--polish-iter`).
Every factor must be continuous: the MaxPro extension to nominal (categorical)
factors {cite:p}`joseph2020` is not implemented.
Choose it over `latin-hypercube` when you expect effect sparsity, for example
before a Gaussian-process surrogate with a length scale per factor. See
{doc}`notebooks/maxpro-designs`.

**`uniform`.** A uniform design {cite:p}`fang1980,wang1981,fang2000` puts each factor on
**Levels per factor** equally spaced values, each used equally often, and
chooses how to combine them so that the runs cover the box as evenly as
possible, measured by a **discrepancy**: `centered` or `wrap-around`
{cite:p}`hickernell1998`, or `mixture` {cite:p}`zhou2013`, the current
recommendation. Use
it when a factor can only be set to a few values (oven set points, fixed dosing
steps) and you still want even coverage rather than a factorial grid, or when
you want a design that does not bet on a model form. The level count must divide
the run count; leaving it blank gives one level per run. A quadratic fit model
needs at least 3 levels (with 2, $x^2$ is a combination of $x$ and the
intercept), and the app refuses a design whose runs cannot estimate the fit
model. See {doc}`notebooks/uniform-designs`.

## Estimate a known model precisely — optimal design

`linear`, `polynomial-1d`, `response-surface-2d`, `response-surface-3d`.

These do not spread runs out for coverage — they place them where they carry
the most information about the coefficients of a model you have already
committed to, by maximizing a scalar function of the Fisher information matrix
{cite:p}`Atkinson2007,Franceschini2008,KieferWolfowitz1959`. Expect the answer
to look sparse and repetitive; a D-optimal design for a straight line puts half
its runs at each end of the range, because that is genuinely the best way to
estimate a slope.

| Template | Model | Factors | Coefficients |
| --- | --- | --- | --- |
| `linear` | $b_0 + \sum_i b_i x_i$ | 1–8 | $1 + k$ |
| `polynomial-1d` | $\sum_{j=0}^{d} b_j x^j$ | exactly 1 | $d + 1$ |
| `response-surface-2d` | full quadratic | exactly 2 | 6 |
| `response-surface-3d` | full quadratic | exactly 3 | 10 |

Set the run count to at least the coefficient count — with fewer runs than
coefficients the information matrix is singular and standard errors are
meaningless. A little above it is where these designs pay off.

The theory is in {doc}`notebooks/model_based_doe`.

## Blends — mixture designs

`scheffe-linear`, `scheffe-quadratic`, `scheffe-special-cubic`.

When the factors are proportions of a formulation they are not free: they sum
to a fixed total, so the design space is a simplex rather than a box, and the
usual polynomial has no intercept {cite:p}`Scheffe1958,Scheffe1963,Cornell2002`.
Set **mixture total** to whatever your components sum to (1.0 for fractions,
100 for percentages).

With $q$ components:

| Template | Terms | Coefficients |
| --- | --- | --- |
| `scheffe-linear` | pure blends only | $q$ |
| `scheffe-quadratic` | + pairwise blending | $q + \binom{q}{2}$ |
| `scheffe-special-cubic` | + three-way blending | $q + \binom{q}{2} + \binom{q}{3}$ |

Start linear unless you have reason to expect synergy between components; the
quadratic terms are what a *blend* being better than either ingredient alone
looks like. See {doc}`notebooks/mixture-designs`.

**Component bounds.** Real formulations bound each component, and the bounds
carve an irregular region out of the simplex. `check_mixture_bounds` reports
whether the bounds can be met at all and tightens the ones the others imply.
`extreme_vertices_design` gives the classical design on the region: its
vertices, edge and face centroids, and the overall centroid
{cite:p}`mclean1966`. `to_pseudo_components` rescales the region so the
standard Scheffé designs apply again. The optimal-design templates accept the
same bounds and refuse ones that no blend can satisfy.
{doc}`notebooks/colour-matching` works a bounded five-component blend end to
end, and is also a warning: where the response is sigmoid in a derived quantity
(there, colour through pH), the Scheffé polynomial fits badly however good the
design is, and the fix is a smaller mechanistic model rather than more runs.

## Your own model

**`symbolic`.** Type the response as an expression — `k0 * exp(-Ea / (8.314 *
T))` — list its parameters with nominal values, and it is differentiated
symbolically to build a design that estimates *those* parameters as precisely
as possible.

```{important}
A nonlinear model's information depends on the parameter values, so the design
is only optimal *around* the numbers you supply. This is not a flaw to work
around, it is the loop: design around a guess, run it, fit, then re-centre the
next batch on the fitted values with `discopt doe extend`
{cite:p}`Franceschini2008,galvanin2009-online`. Several turns of
that loop are worked through in {doc}`notebooks/model-based-active-learning`.
```

Two practical notes. Parameter *scale* matters — an activation energy in J/mol
is ~$10^5$ while a pre-exponential may be ~1, and criteria computed from a
matrix spanning ten orders of magnitude are numerically fragile; prefer
parameters of comparable size, e.g. fitting $E_a/R$ in kelvin. And check
{doc}`notebooks/identifiability-estimability` before designing for a model with
many parameters: if two of them only ever appear as a product, no design will
separate them, and the diagnostics say so before you spend the runs.

## Beyond a single design

**Optimize, don't model.** If you want the best operating point and do not care
about the model that gets you there, run active-learning rounds instead: fit a
surrogate to what you have, propose the next batch by an acquisition function,
repeat {cite:p}`Jones1998,Snoek2012,Rasmussen2006`. That is `discopt doe
optimize`, worked through in {doc}`notebooks/active-learning`. To choose among
named options (solvents, ligands, catalysts), use `optimize_round` from Python and
describe each option with a few numbers {cite:p}`hase2021-gryffin`; see
{doc}`notebooks/categorical-descriptors`.

**Several runs at once.** With parallel capacity, design the batch jointly
rather than one point at a time — the information matrix is additive over
independent runs, so a joint design beats picking the best point $N$ times
{cite:p}`Galvanin2007,Sandrin2025`. See {doc}`notebooks/tutorial_batch_doe`.

**A whole plate at once.** For an optimization round the size of a 96- or
384-well plate, `optimize_round(batch_size=88, batch_strategy="thompson")` draws
one plausible response surface per pick instead of imputing means, which keeps
the late picks informative and fits the surrogate once rather than once per run
{cite:p}`HernandezLobato2017`. Hand `result.next_designs` to `plate_layout` to
place them. Expect the batch *size* to cost more than the rule that chose it,
the more so with many factors: see `benchmarks/batch_active_learning`.

**Only some quantities matter.** With many parameters and a small budget, the
question is often narrower than "all the parameters": a prediction at the
plant's operating point, a derived quantity such as a half-life, or two of
seven parameters. A *targeted* design spends the runs on those, and the other
parameters become nuisance parameters. It can make them precise with fewer runs than
there are parameters, and it can stop as soon as they meet a tolerance. See
{doc}`targeted-design` and the {doc}`worked example
<notebooks/targeted-design-example>`. On the command line, use `--target`,
`--target-expr`, `--target-response` and `--tolerance`.

**Not every run is allowed.** A run may not cost too much, a viscosity has to
stay in range, or two reagents must never meet. State these as constraints and the
search keeps to them:

- a limit on a function of the settings: `"cost: 3*A + 12*B <= 50"`, or
  `"3*A + 12*B <= 400 (batch)"` for all runs together;
- a limit on a response: `"viscosity >= 200"`, or, once there are data,
  `"viscosity >= 200 (confidence 0.95)"` to keep a margin for what the model does
  not know yet;
- `"not together: A, B"`: at most one of them in a run, the other exactly zero;
- `"A absent or 5 <= A <= 20"`: none of it, or an amount that matters;
- `"at most 2 of: A, B, C, D"`, and likewise `at least` and `exactly`;
- `"if T > 80 then p >= 2"`, or `"if A present then B present"`;
- `"A <= 100 (campaign)"`: the total over every run in the workbook, so that `extend`
  and `optimize` spend only what earlier runs have left;
- `"T in steps of 5"` or `"vial in {2, 5, 20}"`: only values you can set.

Others are about the runs of a batch together, for the optimal-design templates and your
own model:

- `"T hard to change: 4 setups"`: the furnace is set four times, and each setting is
  shared by several runs. See [below](#a-factor-that-is-hard-to-change);
- `"at most 4 distinct recipes"`, or `"at least 2 replicates"`;
- `"T changes by at most 20"` from one run to the next, or
  `"clean after dye at most 1 times"`;
- `"runs at least 0.2 apart"`, with every factor scaled to 0–1;
- `"include 2 runs at T = 300, P = 1"`: controls that every batch contains.

```bash
discopt doe new linear -o runs.xlsx --n 8 --response y \
    --input A:0:10 --input B:0:4 --error 0.1 \
    --constraint "cost: 3*A + 12*B <= 50" --constraint "not together: A, B"
```

Two factors that are never together have no measurable interaction, so a model
with an `A*B` term cannot be fitted then; `doe new` warns about it.

The workbook remembers them for `extend` and `optimize`. Constraints need a design
that is *searched for*: the optimal-design templates, your own model, or `optimize`.
Fixed designs (factorial, Latin square, central composite, space-filling) choose their
runs in advance and refuse them. For proportions that sum to a total, use a mixture
template instead. See {doc}`notebooks/designing-with-constraints`.

(a-factor-that-is-hard-to-change)=
**A factor that is hard to change.** If heating a furnace takes a day, you make several
samples per temperature. Those samples share whatever went wrong with that heating, so
six samples from two heatings say less about temperature than six separate ones.
`"T hard to change: 4 setups"` plans for this and marks the runs of each setup in a
`setup` column. How much less they say depends on the variance between setups relative to
that between runs of one setup. It is taken as 1 until the data can tell; state a better
guess with `"T hard to change: 4 setups, variance ratio 3"`. For a two-level factorial
with whole plots, `discopt.doe.split_plot_design` in Python is the classical alternative.

**Some runs fail.** A run that gives nothing (the gel never set, the crystal cracked) has
no number to fit, but it does say where not to go. Name such runs with
`--failed 7 9` on `extend` or `optimize`, and new runs keep away from settings like
theirs. This is a guess from a few yes/no outcomes. Where a failure is *dangerous*, state
a limit on the settings instead.

**Two rival models.** When the question is *which* model rather than *what
parameters*, design for the condition where the models disagree most relative
to their prediction uncertainty {cite:p}`hunter1965,buzzi-ferraris-1984`. See
{doc}`notebooks/model-discrimination`.

## Which criterion?

The optimal-design templates take a **criterion** — a single number summarising
"how much information", since a matrix has no natural ordering
{cite:p}`Atkinson2007`.

| Option | Optimizes | Choose it when |
| --- | --- | --- |
| `determinant` (D) | maximize $\log\det\mathrm{FIM}$ | Default. Minimizes the volume of the joint confidence ellipsoid — the best all-round answer, and invariant to rescaling the parameters. |
| `trace` (A) | minimize $\operatorname{tr}\mathrm{FIM}^{-1}$ | You care about the average of the individual parameter variances rather than their joint volume. |
| `min_eigenvalue` (E) | maximize $\lambda_{\min}$ | One combination of parameters is much worse determined than the rest and you want to fix the worst case. |
| `condition_number` (ME) | minimize $\lambda_{\max}/\lambda_{\min}$ | The parameters are badly correlated and you want a *balanced* design more than a maximally informative one. |
| `average_variance` (I) | minimize the average of $f(x)^\top\mathrm{FIM}^{-1}f(x)$ over the factor box | You will use the model to **predict** across the region, and you care about the typical prediction error more than any one parameter. |
| `max_variance` (G) | minimize the largest of $f(x)^\top\mathrm{FIM}^{-1}f(x)$ over the factor box | As for I, but you need the *worst* prediction anywhere in the region to be good. |

Start with `determinant`. Switch to `min_eigenvalue` or `condition_number` when
a fit comes back with one enormous standard error, or with two parameters whose
errors are nearly perfectly correlated — that is the geometry those criteria
are for. Use I or G when the goal is a model that predicts well, not
parameters you will report. Both measure prediction variance over the
factor bounds. On the command line they are refused for the Scheffé mixture
templates, because there the factor box is mostly blends that cannot be made.

## How many runs?

- **Screening**: $2^k$, times replicates, plus centre points. Non-negotiable —
  the structure is the design.
- **Latin square family**: $k^2$ per replicate, where $k$ is the shared level
  count.
- **Response surface**: set by the template ($2^k + 2k +$ centres for a central
  composite).
- **Latin hypercube, MaxPro, uniform**: your call. A common starting point for
  surrogate work is 10 runs per factor {cite:p}`loeppky2009`. A uniform design's run count must be a
  multiple of its level count.
- **Optimal designs**: at least the coefficient count from the tables above, and
  more if you want to test lack of fit rather than only estimate coefficients.

Everywhere: below the parameter count you get no standard errors, and at
exactly the parameter count you get a perfect fit with zero residual degrees of
freedom, which tells you nothing about whether the model is right.

## After the experiments

Fill in the response column and drop the workbook back on the app — the fit and
the ANOVA run on their own. Both are reported where they apply: a model-based
design gets a coefficient table with confidence intervals, a Latin square gets
the factor-level F-table, and whichever does not apply says why. At the command
line the same steps are `discopt doe fit` and `discopt doe anova`, plus
`discopt doe extend` to design the next batch from what you now know
({doc}`notebooks/doe_cli`).

## Four ways this goes wrong

1. **Reading an interaction out of a single Latin square.** It is aliased with a
   block; the guard refuses it. Replicate *and* give up a block.
2. **Trusting a locally-optimal design far from the truth.** For a nonlinear
   model the design is optimal around your nominal parameters and nowhere else.
   Design, fit, re-centre — do not run a hundred points off one guess.
3. **Fitting different conditions as replicates.** In a sequential loop, a runner
   that always returns the response under the same key hands the estimator a
   pile of values at one nominal condition, throwing away the very conditions
   the design chose. Give each observation its own response key
   ({doc}`notebooks/tutorial_batch_doe`).
4. **Skipping the identifiability check.** Diagnostics on the model you already
   have cost nothing; a batch of experiments that cannot separate two parameters
   costs a week ({doc}`notebooks/identifiability-estimability`).

## Further reading

- {cite:t}`BoxHunter2005` and {cite:t}`Montgomery2017` — the two standard texts
  for the classical designs; either covers screening, blocking and response
  surfaces end to end.
- {cite:t}`Atkinson2007` — optimal design: the criteria, the equivalence
  theorem, and what D-optimality actually buys.
- {cite:t}`Cornell2002` — mixtures, in far more depth than the Scheffé papers.
- {cite:t}`Franceschini2008` and {cite:t}`geremia2026-review` — model-based
  design for parameter precision, state of the art and where it is going.
- {cite:t}`raue2009-profile` and {cite:t}`yao2003-estimability` — what to do
  when a model has more parameters than the data can support.

Full bibliography in the {doc}`references`.
