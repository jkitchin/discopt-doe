# discopt-doe

**discopt-doe** is the design-of-experiments plugin for the
[discopt](https://github.com/jkitchin/discopt) modeling language. It installs
as the `discopt.doe` namespace package, so `from discopt.doe import ...` works
exactly as it did when the module lived in the base package.

The package has three complementary entry points, each tailored to a
different question:

1. **"What is the best operating condition?"** — `optimize_round` runs one
   active-learning round: fit a surrogate to the experiments completed so
   far, recommend the next batch via an acquisition function (expected
   improvement, UCB, steepest ascent) {cite:p}`Jones1998,Snoek2012`, and
   append the batch to an Excel workbook for execution. Named options such as
   solvents or catalysts can carry descriptors, so that similar ones inform each
   other {cite:p}`hase2021-gryffin`; see
   {doc}`notebooks/categorical-descriptors`.

2. **"Does this factor matter?"** — 2-level full and fractional factorial
   screening designs {cite:p}`BoxHunter2005,Montgomery2017`, signed
   main-effect estimates, and ANOVA F-tables {cite:p}`Fisher1935`. When there
   are more factors than runs to spare, supersaturated designs
   {cite:p}`BoothCox1962,Lin1993` are analysed by Lasso screening
   {cite:p}`Tibshirani1996` (see {doc}`notebooks/supersaturated-designs`). Factors
   with more than two levels get generalized subset designs
   {cite:p}`Surowiec2017` and orthogonal arrays {cite:p}`Hedayat1999`, and
   Taguchi crossed arrays with signal-to-noise analysis
   {cite:p}`Taguchi1987,Phadke1989` find settings that are robust to noise
   (see {doc}`notebooks/mixed-level-designs`). Mixture designs
   {cite:p}`Scheffe1958,Cornell2002` and Latin / Graeco-Latin squares
   {cite:p}`Cochran1957` round out the classical toolbox.

   For mapping a response, there are response-surface designs (central
   composite, Box-Behnken {cite:p}`Box1951,BoxBehnken1960`, and Doehlert
   designs {cite:p}`Doehlert1970`, which can be moved toward the optimum or
   given a new factor while reusing the runs already made) and space-filling
   designs: Latin hypercubes {cite:p}`McKay1979`, maximum projection (MaxPro)
   designs {cite:p}`joseph2015` and uniform designs {cite:p}`fang2000`. See
   {doc}`choosing-a-design`.

3. **"How precisely can I estimate the model parameters?"** — exact
   D/A/E-optimal design {cite:p}`Atkinson2007,Franceschini2008` using the
   Fisher Information Matrix computed with JAX autodiff, plus
   identifiability {cite:p}`miao2011-identifiability,raue2009-profile` and
   estimability {cite:p}`yao2003-estimability,brun2001-collinearity`
   diagnostics, model discrimination
   {cite:p}`hunter1965,buzzi-ferraris-1984`, and sequential model-based DoE
   {cite:p}`galvanin2009-online,Franceschini2008`. After each fit,
   `identification_report` gives the standard post-fit checks: per-parameter
   t-tests and confidence intervals, and a chi-square adequacy test
   {cite:p}`Franceschini2008,BatesWatts1988`. Dynamic models are integrated
   with fixed-step RK4 or trapezoid schemes, or, for stiff systems, with
   adaptive solvers through the optional diffrax extra.

Parameter estimation itself (`discopt.estimate`) lives in the base discopt
package; both share the same `Experiment` interface.

## Install

Both `discopt-doe` and its `discopt>=0.17` dependency are published on
[PyPI](https://pypi.org/project/discopt-doe/), so pip resolves everything:

```bash
pip install discopt-doe            # core: FIM design, screening, workbooks
pip install "discopt-doe[gui]"     # + Streamlit workbook GUI
pip install "discopt-doe[ml]"      # + scikit-learn surrogates for active learning
pip install "discopt-doe[diffrax]" # + adaptive / stiff ODE solvers (prototype)
```

Or with uv:

```bash
uv pip install "discopt-doe[gui]"
```

Or skip the install and launch the workbook GUI directly. uv fetches Python,
jax and the rest into its cache on the first run (well over a gigabyte), and
later runs start from there:

```bash
uvx --from discopt --with "discopt-doe[gui]" discopt doe gui
```

To work on the package itself, install from source:

```bash
git clone https://github.com/jkitchin/discopt-doe
cd discopt-doe
uv sync --all-extras        # core + gui + ml + diffrax + dev
```

The `discopt doe ...` command-line workflow (workbook campaigns:
`templates`, `new`, `status`, `fit`, `anova`, `screen`, `extend`, `foldover`,
`optimize`, `shift`, `add-factor`, `gui`)
registers itself with the base discopt CLI automatically when this package
is installed.

## Where to start

- New to DoE with discopt? Start with the {doc}`tutorial <notebooks/tutorial_doe>`.
- Running lab campaigns from a spreadsheet? See the {doc}`CLI workflow <notebooks/doe_cli>`.
- Optimizing a process with unknown model structure? See
  {doc}`active learning <notebooks/active-learning>`.
- Estimating parameters precisely? See
  {doc}`model-based DoE <notebooks/model_based_doe>`.
