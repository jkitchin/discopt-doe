"""Exact gradient of a design criterion with respect to the FIM.

The local design searches minimize ``phi(F(u))`` over the design inputs ``u``.
With ``F = J' W J + F_prior`` (``J`` the response sensitivities, ``W`` the
inverse error variances) the chain rule gives

    d phi / d u_k = 2 * sum( (W J G) * dJ/du_k ),    G = d phi / d F.

JAX supplies ``dJ/du`` (:func:`discopt.doe.fim._make_design_gradient_evaluator`),
the part that depends on the model. ``G`` depends only on the criterion and has a
closed form, computed here. Closed forms are used rather than differentiating an
eigendecomposition, whose derivative is singular where two eigenvalues meet --
exactly where E- and ME-optimal designs tend to sit. The derivative of a smooth
*symmetric* function of the eigenvalues, ``V diag(df/dlambda) V'``, is not.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Exponent of the soft maximum used by DesignRegion.soft_max_variance and
# ResolvedTarget.criterion(smooth=True); the gradient must match the value.
SOFT_MAX_POWER = 32.0


def _sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


def _spd_inverse(fim: np.ndarray) -> np.ndarray | None:
    """``F^-1`` through the correlation form, or ``None`` unless positive definite."""
    d = np.diag(fim)
    if not np.all(np.isfinite(fim)) or np.any(d <= 0):
        return None
    s = 1.0 / np.sqrt(d)
    try:
        L_inv = np.linalg.inv(np.linalg.cholesky(_sym(fim) * s[:, None] * s[None, :]))
    except np.linalg.LinAlgError:
        return None
    return (L_inv.T @ L_inv) * s[:, None] * s[None, :]


def _max_weights(v: np.ndarray, smooth: bool) -> np.ndarray:
    """Derivative of ``max(v)``, or of its soft maximum, with respect to ``v``."""
    vmax = float(np.max(v))
    if not smooth or vmax <= 0:
        out = np.zeros(len(v))
        out[int(np.argmax(v))] = 1.0
        return out
    r = v / vmax
    q = SOFT_MAX_POWER
    soft = float(np.mean(r**q)) ** (1.0 / q)
    return r ** (q - 1.0) * soft ** (1.0 - q) / len(v)


def _eigen_gradient(mat: np.ndarray, criterion: str, tau: float | None) -> np.ndarray | None:
    """Gradient of the E or ME value, or (``tau`` given) of its smooth objective."""
    ev, V = np.linalg.eigh(_sym(mat))
    if not np.all(np.isfinite(ev)) or ev[0] <= 0:
        return None
    if tau is None:
        d = np.zeros(len(ev))
        if criterion == "min_eigenvalue":
            d[0] = 1.0
        else:
            d[-1] += 1.0 / ev[0]
            d[0] -= ev[-1] / ev[0] ** 2
    else:  # design._smooth_eigen_objective: -softmin(log ev), plus softmax for ME
        logs = np.log(ev)
        low = np.exp(-(logs - logs[0]) / tau)
        d = -low / low.sum() / ev
        if criterion != "min_eigenvalue":
            high = np.exp((logs - logs[-1]) / tau)
            d = d + high / high.sum() / ev
    return (V * d) @ V.T


def eigen_objective_gradient(
    fim: np.ndarray, criterion: str, target: Any | None, tau: float
) -> np.ndarray | None:
    """``dF`` gradient of the smooth E / ME objective (see ``_smooth_eigen_objective``)."""
    if target is None:
        return _eigen_gradient(fim, criterion, tau)
    C = target.information(fim)
    Z = target.solve(fim)
    if C is None or Z is None:
        return None
    H = _eigen_gradient(C, criterion, tau)
    if H is None:
        return None
    r = np.sqrt(target.weights)
    ZR = Z * r
    return ZR @ (C @ H @ C) @ ZR.T


def _target_gradient(
    fim: np.ndarray, criterion: str, target: Any, smooth: bool
) -> np.ndarray | None:
    from discopt.doe.targets import _SMOOTH_RIDGE

    if smooth:
        fim = fim + np.diag(_SMOOTH_RIDGE * np.abs(np.diag(fim)))
    sigma, ok = target.covariance(fim)
    Z = target.solve(fim)
    if not ok or Z is None:
        return None
    w = target.weights
    if criterion == "trace":
        S = np.diag(w)
    elif criterion == "average_variance":
        S = np.diag(w / np.sum(w))
    elif criterion == "max_variance":
        S = np.diag(w * _max_weights(w * np.diag(sigma), smooth))
    elif criterion == "determinant":
        inv = _spd_inverse(sigma)
        if inv is None:
            return None
        S = -inv
    else:
        r = np.sqrt(w)
        A = _sym(sigma * r[:, None] * r[None, :])
        ev, U = np.linalg.eigh(A)
        if ev[0] <= 0:
            return None
        d = np.zeros(len(ev))
        if criterion == "min_eigenvalue":  # 1 / largest eigenvalue of A
            d[-1] = -1.0 / ev[-1] ** 2
        else:
            d[-1] += 1.0 / ev[0]
            d[0] -= ev[-1] / ev[0] ** 2
        S = ((U * d) @ U.T) * r[:, None] * r[None, :]
    G = -Z @ S @ Z.T
    if smooth:
        G = G + np.diag(_SMOOTH_RIDGE * np.diag(G))
    return G


def criterion_gradient(
    fim: np.ndarray, criterion: str, region: Any | None = None, *, smooth: bool = False
) -> np.ndarray | None:
    """``d(criterion)/dF`` as a symmetric matrix, or ``None`` where undefined.

    Differentiates the value returned by ``design._criterion_from_fim`` with the
    same ``region`` and ``smooth``. ``None`` (a singular FIM, an inestimable
    target) tells the caller to difference the objective at that point.
    """
    fim = np.asarray(fim, dtype=float)
    if not np.all(np.isfinite(fim)):
        return None
    if getattr(region, "is_target", False):
        return _target_gradient(fim, criterion, region, smooth)
    if criterion in ("min_eigenvalue", "condition_number"):
        return _eigen_gradient(fim, criterion, None)
    inv = _spd_inverse(fim)
    if inv is None:
        return None
    if criterion == "determinant":
        return inv
    if criterion == "trace":
        return -inv @ inv
    if region is None:
        return None
    if criterion == "average_variance":
        return -inv @ region.moment_matrix @ inv
    if criterion == "max_variance":
        R = region.grid_rows @ inv
        v = np.einsum("ij,ij->i", R, region.grid_rows)
        return -(R * _max_weights(v, smooth)[:, None]).T @ R
    return None
