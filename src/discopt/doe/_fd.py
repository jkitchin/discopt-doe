"""Finite-difference settings for design searches on adaptive-solver models.

An ODE experiment integrated with ``method="diffrax"`` has a criterion that is
smooth only down to the solver's error tolerance. scipy's default
finite-difference step (``1.5e-8``, absolute) then measures that error rather
than the slope: on a Robertson sampling time in ``[1, 4000]`` s the difference
quotient was 2.06 against a true 5.5e-4, and the refinement stopped at its
start. :func:`minimize_in_box` runs such searches in a rescaled box with central
differences at a step above the noise; for every other model it is plain
:func:`scipy.optimize.minimize`.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize


def adaptive_fd_step(*experiments: Any) -> float | None:
    """Relative finite-difference step for the experiments, or ``None``.

    ``None`` when no experiment uses an adaptive solver (its criterion is
    smooth to round-off). Otherwise ``sqrt(rtol)`` of the loosest such solver,
    clipped to ``[1e-6, 1e-2]``: it balances the solver noise against the
    truncation error of a central difference. Wrappers that keep the model as
    ``.experiment`` (``ParameterScaledExperiment``) are looked through.
    """
    steps = []
    for exp in experiments:
        for _ in range(8):
            if exp is None or getattr(exp, "method", None) == "diffrax":
                break
            exp = getattr(exp, "experiment", None)
        if exp is None or getattr(exp, "method", None) != "diffrax":
            continue
        try:
            rtol = float(getattr(exp, "rtol", 1e-8))
        except (TypeError, ValueError):
            rtol = 1e-8
        steps.append(float(np.clip(np.sqrt(max(rtol, 1e-16)), 1e-6, 1e-2)))
    return max(steps) if steps else None


def minimize_in_box(
    fun: Callable[[np.ndarray], float],
    x0: Sequence[float] | np.ndarray,
    *,
    bounds: Sequence[tuple[float | None, float | None]],
    fd_eps: float | None,
    method: str,
    constraints: Sequence[dict] = (),
    jac: Any = None,
    options: dict | None = None,
) -> Any:
    """``scipy.optimize.minimize``, with a noise-aware gradient when ``fd_eps`` is set.

    With ``fd_eps`` (from :func:`adaptive_fd_step`) and no analytic ``jac``,
    every variable with a finite box ``[lo, hi]`` is searched over ``[1, 2]``
    instead, and the gradient (of the objective and of the constraints) is a
    central difference with ``finite_diff_rel_step=fd_eps``. scipy scales a
    relative step by ``|z|``, so in ``[1, 2]`` the step is 1-2 times ``fd_eps``
    of the range everywhere, also next to the lower bound. Variables without a
    finite box (an epigraph variable) are left as they are. The returned
    ``res.x`` is in the original coordinates.
    """
    cons = list(constraints)
    if fd_eps is None or jac is not None:
        kw: dict[str, Any] = {"method": method, "bounds": bounds, "options": options}
        if jac is not None:
            kw["jac"] = jac
        if cons:
            kw["constraints"] = cons
        return minimize(fun, np.asarray(x0, dtype=float), **kw)

    n = len(bounds)
    shift = np.zeros(n)
    scale = np.ones(n)
    lo = np.full(n, -np.inf)
    hi = np.full(n, np.inf)
    z_bounds: list[tuple[float | None, float | None]] = []
    for i, (a, b) in enumerate(bounds):
        if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and b > a:
            scale[i] = float(b) - float(a)
            shift[i] = float(a) - scale[i]  # x = a + (z - 1) * span
            lo[i], hi[i] = float(a), float(b)
            z_bounds.append((1.0, 2.0))
        else:
            z_bounds.append((a, b))

    def to_x(z: np.ndarray) -> np.ndarray:
        return np.clip(shift + scale * np.asarray(z, dtype=float), lo, hi)

    z0 = (np.asarray(x0, dtype=float) - shift) / scale
    kw = {
        "method": method,
        "bounds": z_bounds,
        "jac": "3-point",
        "options": {**(options or {}), "finite_diff_rel_step": fd_eps},
    }
    if cons:
        kw["constraints"] = [
            {**c, "fun": (lambda z, f=c["fun"]: f(to_x(z)))} for c in cons if "jac" not in c
        ] + [
            {
                **c,
                "fun": (lambda z, f=c["fun"]: f(to_x(z))),
                "jac": (lambda z, g=c["jac"]: np.asarray(g(to_x(z))) * scale),
            }
            for c in cons
            if "jac" in c
        ]
    res = minimize(lambda z: fun(to_x(z)), z0, **kw)
    res.x = to_x(np.asarray(res.x))
    if getattr(res, "jac", None) is not None:
        res.jac = np.asarray(res.jac, dtype=float) / scale
    return res
