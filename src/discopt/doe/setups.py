"""Runs that share a setup share an error.

When a factor is hard to change, several runs are made at one setting of it: one
furnace heating, one batch of feed, one plate. The error of that setup is then in all
of those runs, on top of the error of each run. With ``ratio`` the variance of the
setup error over that of one run, the errors of the runs of one setup have covariance
``sigma**2 * (I + ratio * 1 1')``, and runs of different setups are independent.

Both the information in a design and the fit have to use that covariance.
Treating the runs as independent makes the predicted precision of the hard-to-change
factors too good: more runs in a setup do not average its error away.

This module needs only numpy and scipy, so it also runs in the browser build.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

# Fewer degrees of freedom between setups than this say too little about the ratio.
MIN_SETUP_DOF = 3
_RATIOS = np.concatenate([[0.0], np.geomspace(1e-3, 1e3, 61)])


def _codes(setups: Sequence[Any]) -> np.ndarray:
    seen: dict[Any, int] = {}
    return np.array([seen.setdefault(s, len(seen)) for s in setups], dtype=int)


def per_response(setups: Sequence[Any], n_responses: int) -> list[tuple[Any, int]]:
    """The setup labels of runs stacked by response, ``(run 1, all responses), (run 2, ...``.

    Each response has a setup error of its own.
    """
    return [(s, k) for s in setups for k in range(n_responses)]


def check_ratio(ratio: float) -> float:
    """``ratio`` as a float; raises ``ValueError`` unless it is finite and not negative."""
    value = float(ratio)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"the variance ratio must be finite and >= 0, got {ratio!r}")
    return value


def grouped_information(J: np.ndarray, setups: Sequence[Any], ratio: float) -> np.ndarray:
    """Fisher information of runs that share setup errors.

    Parameters
    ----------
    J : array, (runs, parameters) or (runs, responses, parameters)
        Sensitivities divided by the standard deviation of the run error. Each
        response has a setup error of its own.
    setups : sequence
        The setup of each run; equal labels share an error.
    ratio : float
        Variance of the setup error over the variance of the run error.
    """
    J = np.asarray(J, dtype=float)
    if J.ndim == 2:
        J = J[:, None, :]
    codes = _codes(setups)
    M = np.einsum("irp,irq->pq", J, J)
    if ratio > 0:
        for g in range(codes.max(initial=-1) + 1):
            here = J[codes == g]
            total = here.sum(axis=0)
            M -= ratio / (1.0 + ratio * len(here)) * total.T @ total
    return M


def whiten(A: np.ndarray, setups: Sequence[Any], ratio: float) -> np.ndarray:
    """``W A`` with ``W' W`` the inverse of ``I + ratio 1 1'`` per setup.

    An ordinary least-squares fit of the whitened data is the generalized
    least-squares fit of the data.
    """
    out = np.array(A, dtype=float)
    if ratio > 0:
        codes = _codes(setups)
        for g in range(codes.max(initial=-1) + 1):
            here = codes == g
            m = int(here.sum())
            shrink = 1.0 - 1.0 / np.sqrt(1.0 + m * ratio)
            out[here] -= shrink * out[here].mean(axis=0)
    return out


def setup_dof(X: np.ndarray, setups: Sequence[Any]) -> tuple[int, int]:
    """Degrees of freedom left for the setup error and for the run error."""
    X = np.asarray(X, dtype=float)
    codes = _codes(setups)
    Z = (codes[:, None] == np.arange(codes.max(initial=-1) + 1)).astype(float)
    norms = np.linalg.norm(X, axis=0)
    X = X / np.where(norms > 0, norms, 1.0)
    alone = int(np.linalg.matrix_rank(X))
    both = int(np.linalg.matrix_rank(np.hstack([X, Z])))
    return both - alone, len(X) - both


def reml_ratio(X: np.ndarray, residual: np.ndarray, setups: Sequence[Any]) -> float:
    """The ratio of setup to run variance, by restricted maximum likelihood.

    ``X`` holds the sensitivities and ``residual`` the observations, or their
    residuals from any parameter values, both divided by the relative size of the run error.
    """
    from scipy.optimize import minimize_scalar

    X = np.asarray(X, dtype=float)
    residual = np.asarray(residual, dtype=float)
    norms = np.linalg.norm(X, axis=0)
    X = X / np.where(norms > 0, norms, 1.0)
    sizes = np.bincount(_codes(setups))
    rank = int(np.linalg.matrix_rank(X))

    def deviance(ratio: float) -> float:
        Xw, r = whiten(X, setups, ratio), whiten(residual, setups, ratio)
        U, s, _ = np.linalg.svd(Xw, full_matrices=False)
        U, s = U[:, :rank], s[:rank]
        rss = float(np.sum((r - U @ (U.T @ r)) ** 2))
        logdet = float(np.sum(np.log1p(sizes * ratio)) + 2.0 * np.sum(np.log(s)))
        return (len(r) - rank) * np.log(max(rss, 1e-300)) + logdet

    values = [deviance(v) for v in _RATIOS]
    k = int(np.argmin(values))
    if k == 0:
        return 0.0
    ends = np.log(_RATIOS[max(k - 1, 1)]), np.log(_RATIOS[min(k + 1, len(_RATIOS) - 1)])
    found = minimize_scalar(lambda t: deviance(np.exp(t)), bounds=ends, method="bounded")
    return float(np.exp(found.x)) if found.fun < values[k] else float(_RATIOS[k])


def satterthwaite_dof(X: np.ndarray, setups: Sequence[Any], ratio: float) -> np.ndarray:
    """Approximate degrees of freedom of each estimate's standard error.

    A hard-to-change factor has only the setups to judge its error by, so its
    interval needs far fewer degrees of freedom than runs minus parameters.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    codes = _codes(setups)
    ZZ = (codes[:, None] == codes[None, :]).astype(float)
    V = np.eye(n) + ratio * ZZ
    Vi = np.linalg.inv(V)
    scale = np.where((s := np.linalg.norm(X, axis=0)) > 0, s, 1.0)
    Xs = X / scale
    C = np.linalg.pinv(Xs.T @ Vi @ Xs)
    A = Vi @ Xs @ C  # columns: the weights of the runs in each estimate
    P = Vi - A @ Xs.T @ Vi
    parts = (np.eye(n), ZZ)
    info = 0.5 * np.array([[np.sum((P @ a) * (P @ b).T) for b in parts] for a in parts])
    if np.linalg.matrix_rank(info) < 2:
        return np.full(p, float(max(n - p, 1)))
    cov = np.linalg.inv(info)
    slopes = np.array([np.einsum("ij,ik,kj->j", A, part, A) for part in parts])
    variance = slopes[0] + ratio * slopes[1]
    spread = np.einsum("aj,ab,bj->j", slopes, cov, slopes)
    dof = 2.0 * variance**2 / np.where(spread > 0, spread, np.inf)
    return np.clip(dof, 1.0, max(n - p, 1))


@dataclass(frozen=True)
class SetupRatio:
    """The variance ratio a fit uses, and where it came from."""

    value: float
    source: str  # "estimated", "assumed" or "given"
    note: str


def choose_ratio(
    X: np.ndarray,
    residual: np.ndarray,
    setups: Sequence[Any],
    assumed: float = 1.0,
    given: float | str | None = None,
) -> SetupRatio:
    """The ratio to fit with: estimated when the setups can tell, otherwise ``assumed``.

    ``given`` is a number to use instead, ``"assumed"``, or ``"estimate"`` to
    estimate it however few setups there are.
    """
    n_setups = len(set(setups))
    if given is not None and given not in ("assumed", "estimate"):
        value = check_ratio(given)  # type: ignore[arg-type]
        return SetupRatio(value, "given", f"setup/run variance ratio {value:.3g}, as given")
    between, within = setup_dof(X, setups)
    if given == "estimate" and (between < 1 or within < 1):
        raise ValueError(
            f"{n_setups} setups leave {between} degrees of freedom between setups and {within} "
            "within them, too few to estimate the variance ratio; give a number"
        )
    if given == "estimate" or (given is None and between >= MIN_SETUP_DOF and within >= 1):
        value = reml_ratio(X, residual, setups)
        note = f"setup/run variance ratio {value:.3g}, estimated from {n_setups} setups"
        if value == 0.0:
            note += (
                "; zero often only means that too few setups show the setup error, and then "
                "the standard errors of the hard-to-change factors are too small"
            )
        return SetupRatio(value, "estimated", note)
    value = check_ratio(assumed)
    note = f"setup/run variance ratio {value:.3g}, assumed"
    if given is None and between >= MIN_SETUP_DOF:
        note += (
            ": the runs that share a setup leave no degrees of freedom to judge the run error by, "
            "so the two errors cannot be told apart"
        )
    elif given is None:
        note += (
            f": {n_setups} setups leave {between} degrees of freedom to judge the setup error "
            f"by, and {MIN_SETUP_DOF} are needed"
        )
    return SetupRatio(value, "assumed", note)


def fit_with_setups(
    solve: Callable[[float], tuple[np.ndarray, np.ndarray, Any]],
    setups: Sequence[Any],
    assumed: float = 1.0,
    given: float | str | None = None,
    rounds: int = 10,
) -> tuple[SetupRatio, Any]:
    """Fit data whose runs share setup errors, choosing the variance ratio on the way.

    ``solve(ratio)`` fits with that ratio and returns ``(X, residual, fit)``, the
    first two not whitened. The ratio is chosen from the residuals of the fit
    that treats the runs as independent. An estimated ratio is refined until it
    settles, because the residuals of the new fit change it. Returns the ratio
    and the last ``fit``.
    """
    X, residual, fit = solve(0.0)
    choice = choose_ratio(X, residual, setups, assumed, given)
    used = 0.0
    for _ in range(rounds):
        if abs(choice.value - used) <= 1e-3 * max(choice.value, 1e-3):
            break
        used = choice.value
        X, residual, fit = solve(used)
        if choice.source != "estimated":
            break
        choice = choose_ratio(X, residual, setups, assumed, given)
    if choice.value != used:  # report the ratio that the fit used
        choice = replace(choice, value=used)
    return choice, fit
