"""Generate docs/notebooks/stiff-ode-diffrax.ipynb.

Re-run after changing :func:`discopt.doe.dynamic.ode_experiment` (in particular
``method="diffrax"``), then execute the notebook with
``uv run python scripts/execute_notebooks.py stiff-ode-diffrax``.
Needs the ``diffrax`` extra (``uv sync --all-extras``).
"""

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
    r"""# Stiff ODE Experiments with diffrax

`ode_experiment` turns an ODE model into an experiment that the rest of
`discopt.doe` can use: the Fisher information matrix (FIM), optimal and batch
design, identifiability and estimability. It has three integrators:

- `method="rk4"` (the default): classical fourth-order Runge-Kutta with a
  fixed number of steps.
- `method="trapezoid"`: the implicit trapezoidal rule, also fixed-step. It is
  A-stable, but not L-stable.
- `method="diffrax"`: an adaptive solver with error control from the
  [diffrax](https://docs.kidger.site/diffrax/) library {cite:p}`Kidger2021`.
  The default is the L-stable implicit `Kvaerno5` {cite:p}`Kvaerno2004`.
  The explicit `Tsit5` {cite:p}`Tsitouras2011`, `Dopri5` and `Dopri8` are
  also offered.

A fixed-step scheme is accurate only when its step resolves the fastest time
scale in the model. In a *stiff* system that time scale is many orders of
magnitude shorter than the one you are measuring, so a fixed step is either
unstable or very expensive. An adaptive implicit solver takes tiny steps only
while the fast mode decays, then long steps {cite:p}`HairerWanner1996`.

```{note}
`method="diffrax"` is a **prototype**. It needs the optional extra
(`pip install "discopt-doe[diffrax]"`), and its interface may change. It
differentiates through the solver, so the FIM still comes from exact
sensitivities rather than finite differences.
```

## Plan

1. A non-stiff check: first-order decay, where the FIM is known exactly.
   All three methods agree with it.
2. A stiff linear model with an exact solution: RK4 fails at a practical step
   count, `diffrax` does not.
3. Robertson kinetics, the standard stiff test problem: what each method
   returns, and how `check_accuracy` reports a failure.
4. The solver settings: `rtol`, `atol` and `max_steps`.
5. Designing a sampling time with `diffrax`.
"""
)

code(
    r"""import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import warnings

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from discopt.doe import compute_fim, optimal_experiment
from discopt.doe.dynamic import ode_experiment

jax.config.update("jax_enable_x64", True)
SIGMA = 0.01  # measurement standard deviation"""
)

md(
    r"""## 1. A non-stiff check: first-order decay

For $A \to$ products with rate constant $k$ and $A(0) = 1$,
$A(t) = e^{-kt}$ and $\partial A / \partial k = -t\,e^{-kt}$. With
measurements at times $t_j$ and noise $\sigma$, the FIM is a scalar:

$$F = \sum_j \frac{t_j^2 e^{-2 k t_j}}{\sigma^2}.$$

Every method should reproduce it.
"""
)

code(
    r"""TIMES = [0.5, 1.0, 2.0, 4.0]
k = 0.5


def decay(**kw):
    return ode_experiment(
        lambda t, x, p, u: {"A": -p["k"] * x["A"]},
        states={"A": 1.0},
        parameters={"k": (0.5, 1e-6, 10.0)},
        measured=["A"],
        sample_times=TIMES,
        measurement_error=SIGMA,
        **kw,
    )


t = np.array(TIMES)
F_exact = np.sum((t * np.exp(-k * t) / SIGMA) ** 2)
print(f"exact FIM            {F_exact:.6f}")
for label, kw in [
    ("rk4, 50 steps", dict(method="rk4")),
    ("trapezoid, 50 steps", dict(method="trapezoid")),
    ("diffrax Kvaerno5", dict(method="diffrax")),
    ("diffrax Tsit5", dict(method="diffrax", solver="tsit5")),
]:
    F = compute_fim(decay(**kw), {"k": k}).fim[0, 0]
    print(f"{label:20s} {F:.6f}   relative error {abs(F - F_exact) / F_exact:.1e}")"""
)

md(
    r"""All four agree with the exact value. The fixed-step trapezoidal rule is
only second order, so at 50 steps it is the least accurate. The `diffrax`
solvers meet their default tolerances (`rtol=1e-8`, `atol=1e-10`). On a
problem like this, `diffrax` buys nothing: `rk4` is accurate and does not
need the extra.

## 2. A stiff model with an exact solution

Now take $A \xrightarrow{k_1} B \xrightarrow{k_2}$ with $k_1 = 1000$ and
$k_2 = 1$, measuring $B$. The exact solution is

$$B(t) = \frac{k_1}{k_2 - k_1}\left(e^{-k_1 t} - e^{-k_2 t}\right).$$

The fast mode ($k_1$) is over within a few milliseconds; the measurements are
at 0.5 to 4 time units, where only $k_2$ shows. With 200 steps to $t = 4$ the
RK4 step is 0.02, and $k_1 h = 20$ is far outside its stability region. The
exact FIM comes from differentiating the formula above with JAX.
"""
)

code(
    r"""K1, K2 = 1000.0, 1.0


def consecutive(**kw):
    return ode_experiment(
        lambda t, x, p, u: {
            "A": -p["k1"] * x["A"],
            "B": p["k1"] * x["A"] - p["k2"] * x["B"],
        },
        states={"A": 1.0, "B": 0.0},
        parameters={"k1": K1, "k2": K2},
        measured=["B"],
        sample_times=TIMES,
        measurement_error=SIGMA,
        **kw,
    )


def B_exact(theta):
    k1, k2 = theta
    tt = jnp.array(TIMES)
    return k1 / (k2 - k1) * (jnp.exp(-k1 * tt) - jnp.exp(-k2 * tt))


J = np.asarray(jax.jacfwd(B_exact)(jnp.array([K1, K2])))
F_exact = J.T @ J / SIGMA**2
theta = {"k1": K1, "k2": K2}
for label, kw in [
    ("rk4, 200 steps", dict(method="rk4", n_steps=200)),
    ("trapezoid, 200 steps", dict(method="trapezoid", n_steps=200)),
    ("diffrax Kvaerno5", dict(method="diffrax")),
]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the rk4 FIM is NaN; we print it instead
        F = compute_fim(consecutive(**kw), theta).fim
    err = np.max(np.abs(F - F_exact)) / np.max(np.abs(F_exact))
    print(f"{label:22s} largest relative FIM error {err:.1e}")"""
)

md(
    r"""RK4 overflows to NaN. The trapezoidal rule is stable here and close, and
`Kvaerno5` matches the exact FIM to its tolerance without any step count to
choose.

The FIM itself says something worth noticing: the $k_1$ entry is tiny. By
$t = 0.5$ the fast step is long over, so these samples carry almost no
information about $k_1$. That is a property of the design, not of the solver.

## 3. Robertson kinetics

The Robertson problem is the classic stiff chemical kinetics test
{cite:p}`Robertson1966,HairerWanner1996`:

$$
\begin{aligned}
\dot A &= -k_1 A + k_3 B C,\\
\dot B &= k_1 A - k_3 B C - k_2 B^2,\\
\dot C &= k_2 B^2,
\end{aligned}
\qquad k_1 = 0.04,\; k_2 = 3\times 10^7,\; k_3 = 10^4,
$$

with $A(0) = 1$. The rate constants span nine orders of magnitude. We measure
$A$ and $C$ at $t = 0.4, 4, 40, 400$.
"""
)

code(
    r"""RTIMES = [0.4, 4.0, 40.0, 400.0]
TRUE = {"k1": 0.04, "k2": 3e7, "k3": 1e4}


def robertson_rhs(t, x, p, u):
    a, b, c = x["A"], x["B"], x["C"]
    return {
        "A": -p["k1"] * a + p["k3"] * b * c,
        "B": p["k1"] * a - p["k3"] * b * c - p["k2"] * b * b,
        "C": p["k2"] * b * b,
    }


def robertson(**kw):
    return ode_experiment(
        robertson_rhs,
        states={"A": 1.0, "B": 0.0, "C": 0.0},
        parameters=TRUE,
        measured=["A", "C"],
        sample_times=RTIMES,
        measurement_error=SIGMA,
        **kw,
    )


# Reference: SciPy's Radau at very tight tolerances.
def f(t, y, k1=0.04, k2=3e7, k3=1e4):
    return [
        -k1 * y[0] + k3 * y[1] * y[2],
        k1 * y[0] - k3 * y[1] * y[2] - k2 * y[1] ** 2,
        k2 * y[1] ** 2,
    ]


ref = solve_ivp(f, (0, 400), [1, 0, 0], "Radau", t_eval=RTIMES, rtol=1e-12, atol=1e-16)
print("reference (Radau)")
print("  A:", np.round(ref.y[0], 6))
print("  C:", np.round(ref.y[2], 6))"""
)

code(
    r"""def show(label, exp):
    pred = exp.predict(TRUE)
    a = np.array([pred[f"A@{tj:g}"] for tj in RTIMES])
    c = np.array([pred[f"C@{tj:g}"] for tj in RTIMES])
    print(f"{label}")
    print("  A:", np.round(a, 6))
    print("  C:", np.round(c, 6))


show("rk4, 400 steps", robertson(method="rk4", n_steps=400))
show("trapezoid, 400 steps", robertson(method="trapezoid", n_steps=400))
show("trapezoid, 4000 steps", robertson(method="trapezoid", n_steps=4000))
show("diffrax Kvaerno5", robertson(method="diffrax"))
show("diffrax Tsit5", robertson(method="diffrax", solver="tsit5"))"""
)

md(
    r"""- `rk4` survives the first sample and then blows up. Each sample time is
  integrated from $t_0$ with `n_steps` steps, so a later sample has a longer
  step.
- `trapezoid` is A-stable, yet it still returns NaN once its step reaches
  0.1 (the sample at 40 with 400 steps, at 400 with 4000 steps). Ten times
  the steps only moves the failure to a later sample.
- `Kvaerno5` matches the reference at every time.
- `Tsit5` is explicit: on a stiff problem its step size is limited by
  stability, not accuracy, and it exhausts `max_steps` (4096 by default).

A failed `diffrax` solve returns NaN rather than raising, and the FIM is NaN
too, never a silent zero. `check_accuracy` repeats the computation with tighter
tolerances (for `diffrax`, `rtol` and `atol` divided by 100; for the
fixed-step methods, twice the steps) and returns the largest relative change
in the responses and sensitivities. A failed solve gives `inf`, with a
warning. Its advice (tighten `rtol`/`atol`) is generic; here the cure is
a stiff solver, or a larger `max_steps`.
"""
)

code(
    r"""print(f"Kvaerno5: {robertson(method='diffrax').check_accuracy(TRUE):.1e}")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    change = robertson(method="diffrax", solver="tsit5").check_accuracy(TRUE)
print(f"Tsit5:    {change}")
for w in caught:
    print("warning:", w.message)"""
)

md(
    r"""The sensitivities from `Kvaerno5` also agree with an independent
reference: central differences on the tight Radau solution. The raw
sensitivity columns span nine orders of magnitude, so compare the relative
sensitivities $\theta_j\,\partial y / \partial \theta_j$.
"""
)

code(
    r"""theta0 = np.array([0.04, 3e7, 1e4])


def ref_y(th):
    s = solve_ivp(
        lambda t, y: f(t, y, *th), (0, 400), [1, 0, 0], "Radau",
        t_eval=RTIMES, rtol=1e-12, atol=1e-16,
    )
    return np.concatenate([[s.y[0, i], s.y[2, i]] for i in range(len(RTIMES))])


J_ref = np.zeros((2 * len(RTIMES), 3))
for j in range(3):
    h = 1e-5 * theta0[j]
    tp, tm = theta0.copy(), theta0.copy()
    tp[j] += h
    tm[j] -= h
    J_ref[:, j] = (ref_y(tp) - ref_y(tm)) / (2 * h)

J = robertson(method="diffrax").jacobian(TRUE)
scale = np.max(np.abs(J_ref * theta0))
print(f"largest relative sensitivity difference: {np.max(np.abs((J - J_ref) * theta0)) / scale:.1e}")"""
)

md(
    r"""## 4. Solver settings: `rtol`, `atol`, `max_steps`

- `rtol`, `atol` (defaults `1e-8`, `1e-10`): the error tolerances of the
  adaptive step controller. The FIM needs sensitivities, which are less
  accurate than the states, so the defaults are tight. Loosen them for speed
  and confirm with `check_accuracy`.
- `max_steps` (default 4096): the step budget for the solve. The memory used
  to differentiate through the solver grows with it. If it is too small, the
  solve fails and returns NaN.
- `solver`: `"kvaerno5"` (default), `"kvaerno4"`, `"kvaerno3"`, `"tsit5"`,
  `"dopri5"` or `"dopri8"`. Use an explicit solver only for a non-stiff
  model.
"""
)

code(
    r"""for label, kw in [
    ("rtol=1e-4, atol=1e-8", dict(rtol=1e-4, atol=1e-8)),
    ("defaults", dict()),
    ("max_steps=50", dict(max_steps=50)),
]:
    exp = robertson(method="diffrax", **kw)
    c400 = exp.predict(TRUE)["C@400"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        change = exp.check_accuracy(TRUE, warn=False)
    print(f"{label:22s} C(400) = {c400:.7f}   check_accuracy = {change:.1e}")"""
)

md(
    r"""Looser tolerances still give $C(400)$ within $10^{-6}$ of the default, and
`check_accuracy` reports the larger change (about $10^{-5}$), well within its
default acceptance threshold of $10^{-3}$. Fifty steps are not enough to get
through the fast transient, so every response is NaN and the check returns
`inf`.

## 5. Designing a sampling time

Everything in `discopt.doe` that takes an experiment works with
`method="diffrax"`. A sampling time can be a continuous design variable,
because `diffrax` steps exactly onto each sampling time. The search
follows an exact gradient: JAX differentiates the sensitivities with respect to
the sampling time, through the ODE solve.

For the decay model with a single sample, the D-optimal time maximizes
$t^2 e^{-2kt}$, which is $t = 1/k = 2$.
"""
)

code(
    r"""one_sample = ode_experiment(
    lambda t, x, p, u: {"A": -p["k"] * x["A"]},
    states={"A": 1.0},
    parameters={"k": (0.5, 1e-6, 10.0)},
    measured=["A"],
    sample_times=["t1"],
    design_inputs={"t1": (0.05, 10.0)},
    measurement_error=SIGMA,
    method="diffrax",
)
design = optimal_experiment(one_sample, {"k": 0.5}, {"t1": (0.05, 10.0)}, n_starts=2, seed=0)
print(f"D-optimal sampling time: {design.design['t1']:.5f}   (theory: 1/k = 2)")"""
)

md(
    r"""## Summary

- Use `method="rk4"` (the default) for a non-stiff model. Check it with
  `check_accuracy`.
- For a stiff model, `rk4` blows up and the fixed-step `trapezoid` needs
  enough steps to resolve the fast transient. `method="diffrax"` with the
  default `Kvaerno5` adapts its step and controls its error.
- A failed solve gives NaN responses, a NaN FIM and `inf` from
  `check_accuracy`, never a silently wrong answer.
- `rtol`, `atol`, `max_steps` and `solver` control the `diffrax` solve.
- `method="diffrax"` is a prototype and needs
  `pip install "discopt-doe[diffrax]"`.

## References

- {cite:t}`Kidger2021`: neural differential equations and the diffrax
  library.
- {cite:t}`Kvaerno2004`: the ESDIRK methods behind `Kvaerno3/4/5`.
- {cite:t}`Tsitouras2011`: the `Tsit5` Runge-Kutta pair.
- {cite:t}`HairerWanner1996`: stiff problems, implicit Runge-Kutta methods
  and the Robertson problem.
- {cite:t}`Robertson1966`: the original reaction scheme and rate constants.
"""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

out = Path(__file__).resolve().parent.parent / "docs" / "notebooks" / "stiff-ode-diffrax.ipynb"
nbf.write(nb, out)
print(f"wrote {out}")
