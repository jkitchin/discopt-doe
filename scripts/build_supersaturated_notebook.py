"""Generate docs/notebooks/supersaturated-designs.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text))


md(
    r"""# Supersaturated Designs: More Factors Than Runs

A screening study sometimes starts with a long list of candidate factors and a
short budget: twenty things that *might* matter, and twelve runs. A
Plackett-Burman design needs at least 21 runs for 20 factors. A
**supersaturated design** uses fewer runs than factors, $n < k + 1$, and
relies on **effect sparsity**: only a few of the candidates are really active
{cite:p}`BoothCox1962,Lin1993`.

The price is that the factor columns can no longer all be orthogonal, so least
squares cannot fit every main effect. Two things make the approach work:

* **Design:** choose the columns to be as close to orthogonal as possible.
  The standard measure is $E(s^2)$: with $\pm 1$ coding and
  $s_{ij} = x_i^\top x_j$,
  $$E(s^2) = \binom{k}{2}^{-1} \sum_{i<j} s_{ij}^2 .$$
  `supersaturated_design` minimizes it over balanced columns ($n/2$ runs at
  each level).
* **Analysis:** use a method that assumes sparsity. `lasso_screening` fits the
  Lasso {cite:p}`Tibshirani1996` along its path, picks the active set by AICc
  {cite:p}`HurvichTsai1989` among the factors that enter it, and prunes
  factors whose refitted effect is not clearly real.

## When to use this

* You have **many more candidate factors than affordable runs** and expect at
  only a few of them to matter: {cite:t}`MarleyWoods2010` put the limit at
  about $n/3$, and the simulation in section 5 suggests planning for $n/4$.
* Each factor has a sensible LOW and HIGH setting, numeric or categorical.
* You can afford a **follow-up experiment** on the factors that survive. A
  supersaturated design narrows the list; it does not settle it.

If you can afford $k + 1$ runs, use a Plackett-Burman or fractional factorial
design instead (see {doc}`factor-screening`): every main effect is then
estimable and no selection step is needed.

## Plan

1. Build a 12-run design for 22 factors and check its quality.
2. Simulate a response with three active factors.
3. See why the usual effect contrasts mislead here.
4. Select the active factors with the Lasso.
5. Measure how often this finds the right factors, with and without pruning.
6. Confirm the survivors with a small full factorial.
7. Run the same campaign from the command line.
"""
)

code(
    """import os
os.environ["JAX_PLATFORMS"] = "cpu"

import textwrap
import warnings

import numpy as np
import matplotlib.pyplot as plt

from discopt.doe import (
    effects_estimates,
    factorial_2level_design,
    lasso_screening,
    supersaturated_design,
    supersaturated_matrix,
    supersaturated_metrics,
)
"""
)

md(
    """## 1. Build the design

Twenty-two candidate factors for a hypothetical catalytic coupling. Most are
numeric ranges; two are categorical choices. Levels are given as
`(low, high)`, exactly as for the other screening designs."""
)

code(
    """factors = {
    "temp": (60, 100),            # degC
    "time": (2, 8),               # h
    "cat_loading": (0.5, 2.0),    # mol %
    "ligand_ratio": (1.0, 2.0),
    "base_equiv": (1.5, 3.0),
    "conc": (0.1, 0.5),           # M
    "water": (0, 5),              # vol %
    "stir_rate": (300, 900),      # rpm
    "solvent": ("toluene", "dioxane"),
    "base": ("K2CO3", "Cs2CO3"),
    "degas_time": (5, 30),        # min
    "addition_rate": (1, 10),     # mL/min
    "ramp": (1, 5),               # degC/min
    "additive": (0, 10),          # mol %
    "halide_equiv": (1.0, 1.3),
    "boronic_equiv": (1.1, 1.5),
    "pressure": (1, 3),           # bar
    "light": (0, 1),              # off/on
    "vial_fill": (25, 75),        # %
    "premix_time": (0, 15),       # min
    "quench_temp": (0, 25),       # degC
    "workup_ph": (4, 8),
}
design = supersaturated_design(factors, n_runs=12, seed=0)
print(f"{len(design.rows)} runs for {len(design.factors)} factors")
for r in design.rows[:3]:
    print({k: r[k] for k in ["run_order", "temp", "time", "solvent", "base", "workup_ph"]}, "...")
"""
)

md(
    r"""### How good is it?

`supersaturated_metrics` reports $E(s^2)$ and compares it with the lower bound
for balanced designs {cite:p}`Nguyen1996,TangWu1997`,

$$E(s^2) \ge \frac{n^2 (k - n + 1)}{(k - 1)(n - 1)} .$$

`supersaturated_metrics` rounds this up to a value $\sum s_{ij}^2$ can take
(each $s_{ij}$ is 0 mod 4 when $n$ is, and 2 mod 4 otherwise)
{cite:p}`BulutogluCheng2004`. An efficiency of 1 means no balanced design does
better; the bound is not always attainable, so a lower value does not prove
that a better design exists. For 12 runs and up to
22 factors the construction starts from Lin's half of a 24-run Plackett-Burman
design {cite:p}`Lin1993`, which meets the bound. For comparison, here is a
balanced design whose columns are just shuffled at random."""
)

code(
    """m = supersaturated_metrics(design)
print(f"E(s^2) = {m.e_s2:.3f}   bound = {m.lower_bound:.3f}   "
      f"efficiency = {m.efficiency:.3f}   max|s| = {m.max_abs_s}   balanced = {m.balanced}")

rng = np.random.default_rng(0)
col = np.array([1] * 6 + [-1] * 6)
X_random = np.column_stack([rng.permutation(col) for _ in range(22)])
mr = supersaturated_metrics(X_random)
print(f"random balanced:  E(s^2) = {mr.e_s2:.3f}   efficiency = {mr.efficiency:.3f}   "
      f"max|s| = {mr.max_abs_s}")
"""
)

md(
    r"""The correlation between two columns is $s_{ij}/n$. In the optimized design
no pair is correlated more than $|r| = 1/3$, and many pairs are orthogonal. The random design has
several pairs at $|r| \ge 2/3$, and two such factors are hard to tell apart."""
)

code(
    """def coded(d):
    return np.array([[1 if r[f] == hi else -1 for f, hi in zip(d.factors, d.high)]
                     for r in d.rows])

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
for ax, X, title in [(axes[0], coded(design), "E(s²)-optimal"),
                     (axes[1], X_random, "random balanced")]:
    R = X.T @ X / X.shape[0]
    im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title(f"{title}: column correlations")
    ax.set_xlabel("factor index")
axes[0].set_ylabel("factor index")
fig.colorbar(im, ax=axes, shrink=0.8)
plt.show()
"""
)

md(
    r"""## 2. Simulate the experiment

Suppose three factors matter: temperature, the base, and water content. In
coded units

$$y = 70 + 6\,x_\text{temp} + 4\,x_\text{base} - 3\,x_\text{water} + \varepsilon,
\qquad \varepsilon \sim \mathcal{N}(0, 1.5^2),$$

so the true **effects** (HIGH mean minus LOW mean) are $+12$, $+8$ and $-6$.
The other 19 factors do nothing."""
)

code(
    """TRUE = {"temp": 6.0, "base": 4.0, "water": -3.0}   # coded coefficients
levels = dict(zip(design.factors, zip(design.low, design.high)))

def simulate(rows, coefs, sigma=1.5, seed=1):
    rng = np.random.default_rng(seed)
    for r in rows:
        x = {f: (1 if r[f] == levels[f][1] else -1) for f in coefs}
        r["yield"] = 70 + sum(c * x[f] for f, c in coefs.items()) + rng.normal(0, sigma)

simulate(design.rows, TRUE)
print([round(r["yield"], 1) for r in design.rows])
"""
)

md(
    """## 3. Why the usual contrasts mislead

`effects_estimates` computes each factor's contrast as if the columns were
orthogonal. Here many inert factors are correlated ($r = \\pm 1/3$) with an
active one, and each such factor picks up a share of its effect. Real and inert factors
are no longer cleanly separated, and the standard errors have no residual
degrees of freedom behind them. `effects_estimates` says so: it falls back to
Lenth's pseudo standard error, which assumes orthogonal contrasts, and warns."""
)

code(
    """with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    contrasts = effects_estimates(design.rows, "yield", design.factors, levels)
for e in contrasts[:8]:
    tag = "  <- active" if e["factor"] in TRUE else ""
    print(f"{e['factor']:14s} {e['effect']:+7.2f}{tag}")
print("...")
for w in caught:
    print(textwrap.fill(f"warning: {w.message}", 88))
"""
)

md(
    """## 4. Select the active factors with the Lasso

`lasso_screening` minimizes

$$\\frac{1}{2n}\\lVert y - \\beta_0 - X\\beta \\rVert^2 + \\alpha \\lVert \\beta \\rVert_1$$

for a decreasing sequence of penalties $\\alpha$. A large penalty sets every
coefficient to zero; as it shrinks, factors enter one at a time. Then:

1. Every set of up to `max_active` (default $n/3 = 4$) factors drawn from
   those that enter the path is refitted by least squares and scored by
   AICc; the best is kept. Scoring only the sets *on* the path would not be
   enough: the columns are correlated, so an inert factor can enter ahead of
   the real ones, and the true set may never appear on the path at a size
   that can be scored, however large its effects. (`search="path"` does
   that, for comparison.) A noiseless response, from a simulator for
   instance, is handled too: the smallest set that fits exactly wins.
2. The best set is **pruned**: while its least significant factor has a refit
   p-value above `prune` (default 0.01), that factor is dropped and the rest
   refitted. With few runs and many candidates, AICc alone tends to pick up an
   inert factor or two that happen to fit the noise.

The reported `effect` comes from the refit, so it is not shrunk toward zero;
`lasso_effect` is the shrunken value at the first penalty on the path where
every selected factor is in."""
)

code(
    """res = lasso_screening(design, "yield")
print("selected:", res.active, f"(alpha = {res.alpha:.3f}, by {res.selection})")
print("dropped by pruning:", res.dropped)
print()
print(f"{'factor':10s} {'effect':>8s} {'se':>6s} {'p':>9s} {'lasso':>8s}")
for e in res.effects:
    print(f"{e['factor']:10s} {e['effect']:+8.2f} {e['se']:6.2f} {e['p']:9.1e} "
          f"{e['lasso_effect']:+8.2f}")
"""
)

md(
    """The three active factors are found and their effects are close to the
true $+12$, $+8$ and $-6$. The plot shows the whole path: each line is one
factor's Lasso effect as the penalty is relaxed (right to left is decreasing
$\\alpha$). Below it is the AICc of the refit at each penalty; the dashed line
marks the first penalty at which all three selected factors are in. `water`
has only just entered there, so its Lasso effect is still near zero, while
its refit effect is close to the truth."""
)

code(
    """fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1.3]})
for j, f in enumerate(res.factors):
    active = f in res.active
    ax1.plot(res.alphas, res.path[:, j], lw=2 if active else 0.8,
             color=None if active else "0.7", label=f if active else None)
ax1.axvline(res.alpha, ls="--", color="k")
ax1.set_ylabel("Lasso effect")
ax1.legend(loc="upper left")
ax2.plot(res.alphas, res.criterion, "o-", ms=3)
ax2.axvline(res.alpha, ls="--", color="k")
ax2.set_ylabel("AICc of refit")
ax2.set_xlabel("penalty α")
ax2.set_xscale("log"); ax2.invert_xaxis()
plt.tight_layout(); plt.show()
"""
)

md(
    """**About the p-values.** They come from the least-squares refit and ignore the
fact that the factors were *chosen* by looking at the same data. They are
therefore optimistic. Use them to rank the selected factors, not as a test
that a factor is real; the follow-up experiment is the test.

## 5. How reliable is it?

Reusing this design, we repeat the experiment many times with 0 to 5 active
factors chosen at random (0 means the response is pure noise). Each has an effect of 4 to 7 noise SDs (coefficient
3 to 5, noise SD 1.5). Two numbers summarize each setting:

* **power**: the share of the active factors that were found;
* **false positives**: the average number of inert factors selected.

We compare AICc alone (`prune=None`) with the default, which adds pruning at
$0.01/k$.

"""
)

code(
    """sim_rng = np.random.default_rng(42)
names = list(design.factors)
n_reps = 40
settings = {"AICc only": {"prune": None}, "AICc + pruning (default)": {}}
power = {s: [] for s in settings}
false_pos = {s: [] for s in settings}
counts = range(0, 6)
for n_active in counts:
    tally = {s: [0.0, 0.0] for s in settings}
    for rep in range(n_reps):
        picked = [str(f) for f in sim_rng.choice(names, n_active, replace=False)]
        coefs = {f: sim_rng.choice([-1, 1]) * sim_rng.uniform(3, 5) for f in picked}
        chosen = set(picked)
        simulate(design.rows, coefs, seed=int(sim_rng.integers(1 << 30)))
        for s, kw in settings.items():
            with warnings.catch_warnings():
                # past max_active the default warns that the cap hides a larger model
                warnings.simplefilter("ignore")
                found = set(lasso_screening(design, "yield", **kw).active)
            tally[s][0] += len(found & chosen) / n_active if n_active else 0.0
            tally[s][1] += len(found - chosen)
    for s in settings:
        power[s].append(tally[s][0] / n_reps if n_active else np.nan)
        false_pos[s].append(tally[s][1] / n_reps)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
w = 0.38
for i, s in enumerate(settings):
    x = np.array(counts) + (i - 0.5) * w
    ax1.bar(x, power[s], w, label=s)
    ax2.bar(x, false_pos[s], w, label=s)
for ax in (ax1, ax2):
    ax.axvline(12 / 3 + 0.5, ls="--", color="k", lw=1)
    ax.set_xlabel("number of active factors")
ax1.set_ylabel("power"); ax1.set_ylim(0, 1.05); ax1.legend(loc="lower left")
ax2.set_ylabel("false positives per experiment")
fig.suptitle("12 runs, 22 candidate factors (dashed: n/3)")
plt.tight_layout(); plt.show()
for s in settings:
    print(f"{s:26s} power {np.round(power[s], 2)}   false+ {np.round(false_pos[s], 2)}")
"""
)

md(
    """Three things to take from this:

* **When nothing is active**, the default reports a factor only rarely (0.02
  false positives per experiment here; about 3-4% of experiments in larger
  simulations). AICc alone is no use there: it scores every set of up to
  four factors and nearly always finds one that fits the noise.
* With one or two active factors nearly every one is found. At three (here
  $n/4$) about four in five are, and at $n/3$ (here 4) about two in three;
  past that a 12-run experiment cannot sort the real effects out from 22
  candidates. Plan the run count so that you expect at most about $n/4$
  active factors. When more factors than `max_active` are active, no
  allowed set fits and the screen can come back empty; `lasso_screening`
  then repeats the search with the cap lifted and warns when that finds a
  larger model, and it warns when pruning removes every selected factor
  (the simulation above silences those warnings). An empty result without a
  warning still does not mean that nothing is active: with about $n - 4$ or
  more active factors no model the runs can score fits at all.
* Pruning at $0.01/k$ is a Bonferroni correction: the subset search tries
  thousands of sets, so the refit p-values of the winner are optimistic, and
  a strict level is what keeps chance fits out. If missing a factor would be
  costlier than carrying an extra one into the follow-up, loosen it (e.g.
  `prune=0.05 / k`) or switch it off (`prune=None`) and lean on the
  confirmation experiment.

If you suspect more active factors, use more runs: the same call with
`n_runs=16` or `20` costs a little more and tolerates more.

## 6. Confirm with a follow-up design

The selected factors now go into a small, fully estimable design. A
replicated $2^3$ factorial is 16 runs and gives clean, unbiased main effects
and two-factor interactions for the three survivors, with a pure-error
estimate behind the standard errors. The other 19 factors are held at a
convenient setting."""
)

code(
    """simulate(design.rows, TRUE)              # back to the original experiment
res = lasso_screening(design, "yield")
follow = factorial_2level_design({f: levels[f] for f in res.active}, replicates=2, seed=3)
simulate(follow.rows, TRUE, seed=7)
pairs = [(a, b) for i, a in enumerate(follow.factors) for b in follow.factors[i + 1:]]
for e in effects_estimates(follow.rows, "yield", follow.factors,
                           dict(zip(follow.factors, zip(follow.low, follow.high))),
                           interactions=pairs):
    print(f"{e['factor']:12s} {e['effect']:+7.2f}  se = {e['se']:.2f}")
"""
)

md(
    """## 7. The same campaign from the command line

When the runs are recorded in a spreadsheet, the workbook CLI does the same
thing. In a shell:

```bash
discopt doe new supersaturated -o campaign.xlsx --response yield \\
    --factor temp:60:100 --factor time:2:8 ... --factor workup_ph:4:8
# run the experiments, type the yields into the 'runs' sheet, save
discopt doe screen campaign.xlsx
```

`new` reports the design's efficiency, and `screen` reports the selected
factors and prints the command for the follow-up factorial. `anova`, `fit` and
`extend` refuse a supersaturated workbook and point you to `screen`. The cells
below call the functions behind those two commands, and fill in the yields
with the simulated response in place of the lab."""
)

code(
    """from pathlib import Path

import openpyxl

from discopt.doe.cli import NewParams, do_new, do_screen

path = Path("supersaturated-campaign.xlsx")
path.unlink(missing_ok=True)
out = do_new(NewParams(
    output=path, n=0, inputs=[], response_name="yield", measurement_error=1.0,
    criterion="anova", seed=0, n_starts=1,
    template="supersaturated", factor_pairs=factors,
))
print(f"{len(out['new_run_ids'])} runs; design quality: {out['design_quality']}")
print("next:", out["next_command"])

# Stand-in for the lab: write the simulated yields into the workbook.
book = openpyxl.load_workbook(path)
sheet = book["runs"]
header = [c.value for c in sheet[1]]
rng = np.random.default_rng(11)
for cells in sheet.iter_rows(min_row=2):
    run = dict(zip(header, (c.value for c in cells)))
    x = {f: (1 if run[f] == levels[f][1] else -1) for f in TRUE}
    y = 70 + sum(c * x[f] for f, c in TRUE.items()) + rng.normal(0, 1.5)
    cells[header.index("yield")].value = float(y)
book.save(path)

screen = do_screen({"workbook": str(path)})
print()
print(screen["summary"])
print()
print("follow-up:", screen["follow_up_command"])
"""
)

md(
    """## Practical guidance

* **Size the design for the sparsity you expect.** Plan on at most about
  $n/4$ active factors (section 5); {cite:t}`MarleyWoods2010` found $n/3$ to
  be the limit. With $2n - 2$ factors, Lin's construction gives a provably
  E(s²)-optimal design for 6, 10, 12, 14, 16, 22 or 24 runs (10, 18, 22, 26,
  30, 42 or 46 factors). Other sizes use the exchange search and report their
  efficiency against a lower bound that is not always attainable: below 1 the
  design may still be optimal.
* **In 6 runs, expect to find one factor.** AICc's small-sample penalty is
  so steep there (54 for two factors against 24 for one) that it almost never
  chooses two; `selection="bic"` is less strict.
* **Look at `max_abs_s`, not only the efficiency.** E(s²) controls the
  *average* correlation. A pair with $|s_{ij}|$ close to $n$ cannot be told
  apart, whatever the analysis.
* **Missed factors are not only small ones.** With effects only one or two
  noise SDs in size, expect misses; replicating a few runs, or a better
  measurement, helps there. But correlated columns can also hide a large
  effect behind an inert factor, which is one more reason to confirm the
  result and to keep the number of active factors low.
* **Other criteria.** `selection="bic"` or `"ebic"` (the extended BIC of
  {cite:t}`ChenChen2008`, which also charges for the number of candidate
  sets) replace AICc. With the default pruning the choice matters little.
* **Interactions are not modelled.** A large interaction can show up as a
  spurious main effect. The follow-up factorial is where interactions are
  estimated.
* **Do not use `effects_estimates` or `anova_report` on the supersaturated
  design itself.** Their contrasts assume orthogonal columns.

## References

* {cite:t}`BoothCox1962` introduced supersaturated designs and E(s²).
* {cite:t}`Lin1993` gave the half-Hadamard construction used here (from a
  Plackett-Burman or Paley matrix).
* {cite:t}`LiWu1997` introduced the columnwise-pairwise exchange that
  improves it.
* {cite:t}`Nguyen1996` and {cite:t}`TangWu1997` derived the E(s²) lower bound;
  {cite:t}`BulutogluCheng2004` sharpened it using the values $s_{ij}$ can take.
* {cite:t}`Tibshirani1996` introduced the Lasso; {cite:t}`HurvichTsai1989`
  the AICc.
* {cite:t}`ChenChen2008` extended the BIC to large model spaces.
* {cite:t}`MarleyWoods2010` compare designs and analysis methods for
  supersaturated experiments, including the $n/3$ guideline.
* Further reading: {cite:t}`WeeseSmuckerEdwards2015` choose supersaturated
  designs for the power of the analysis rather than by E(s²).
"""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

dest = Path("docs/notebooks/supersaturated-designs.ipynb")
dest.parent.mkdir(parents=True, exist_ok=True)
with dest.open("w") as f:
    nbf.write(nb, f)
print(f"wrote {dest} with {len(cells)} cells")
