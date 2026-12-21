"""Finite differences for design searches on adaptive-solver models.

An ODE experiment integrated with ``method="diffrax"`` has a criterion that is
smooth only down to the solver's error tolerance. scipy's default
finite-difference step (``1.5e-8``, absolute) then measures that error rather
than the slope: on a Robertson sampling time in ``[1, 4000]`` s the difference
quotient was 2.06 against a true 5.5e-4, and the refinement stopped at its
start.

``optimal_experiment`` and the joint batch follow an exact JAX gradient
instead (``discopt.doe.design._DesignSearch``). The searches that have no such
gradient (discrimination, robust and certificate refinements) go through
:func:`minimize_in_box`, which differences the same way that class's fallback
does; for every other model it is plain :func:`scipy.optimize.minimize`.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize


def adaptive_fd_step(*experiments: Any) -> float | None:
    """Finite-difference step, as a fraction of each input's range, or ``None``.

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
    every variable with a finite box ``[lo, hi]`` is searched over ``[0, 1]``,
    and the gradients of the objective and of the constraints are central
    differences (one-sided at a bound) at the absolute step ``fd_eps``: a fixed
    fraction of the range, also next to the lower bound, where scipy's own
    relative step would vanish. A variable without a finite box (an epigraph
    variable) keeps its units and is differenced at ``fd_eps * max(1, |v|)``.
    The returned ``res.x`` is in the original coordinates.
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
    lo = np.full(n, -np.inf)
    hi = np.full(n, np.inf)
    span = np.ones(n)
    boxed = np.zeros(n, dtype=bool)
    z_bounds: list[tuple[float | None, float | None]] = []
    for i, (a, b) in enumerate(bounds):
        if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and b > a:
            lo[i], hi[i], span[i], boxed[i] = float(a), float(b), float(b) - float(a), True
            z_bounds.append((0.0, 1.0))
        else:
            z_bounds.append((a, b))
    z_lo = np.array([-np.inf if b[0] is None else float(b[0]) for b in z_bounds])
    z_hi = np.array([np.inf if b[1] is None else float(b[1]) for b in z_bounds])

    def to_x(z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        return np.where(boxed, np.clip(lo + z * span, lo, hi), z)

    def difference(f: Callable[[np.ndarray], float]) -> Callable[[np.ndarray], np.ndarray]:
        def grad(z: np.ndarray) -> np.ndarray:
            z = np.asarray(z, dtype=float)
            g = np.zeros(n)
            for k in range(n):
                h = fd_eps if boxed[k] else fd_eps * max(1.0, abs(z[k]))
                up, down = z.copy(), z.copy()
                up[k], down[k] = min(z[k] + h, z_hi[k]), max(z[k] - h, z_lo[k])
                if up[k] > down[k]:
                    g[k] = (f(to_x(up)) - f(to_x(down))) / (up[k] - down[k])
            return g

        return grad

    z0 = np.where(boxed, (np.asarray(x0, dtype=float) - lo) / span, np.asarray(x0, dtype=float))
    kw = {
        "method": method,
        "bounds": z_bounds,
        "jac": difference(fun),
        "options": options,
    }

    def chain(j: Callable[[np.ndarray], Any]) -> Callable[[np.ndarray], np.ndarray]:
        """An analytic constraint Jacobian, in the search coordinates."""
        return lambda z: np.asarray(j(to_x(z)), dtype=float) * np.where(boxed, span, 1.0)

    if cons:
        kw["constraints"] = [
            {
                **c,
                "fun": (lambda z, f=c["fun"]: f(to_x(z))),
                "jac": chain(c["jac"]) if "jac" in c else difference(c["fun"]),
            }
            for c in cons
        ]
    res = minimize(lambda z: fun(to_x(z)), z0, **kw)
    res.x = to_x(np.asarray(res.x))
    return res
