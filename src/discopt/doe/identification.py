"""discopt.doe.identification -- the statistics that close a model-identification step.

After a fit, three questions decide whether the model is identified or another
experiment is needed:

1. **Is each parameter significantly determined?** A t-test of ``θ_i / se_i``
   against the two-sided Student-t quantile ``t(1 - α/2, N - p)``, its
   ``1 - α`` confidence interval, and the relative half-width of that interval.
2. **Does the model fit as well as the measurement errors allow?** A chi-square
   adequacy (lack-of-fit) test: with correct errors the weighted residual sum
   of squares ``χ² = Σ ((y - ŷ)/σ)²`` follows ``χ²(N - p)``, so a value above the
   ``1 - α`` quantile means the model, or the declared errors, are wrong. The
   reduced chi-square ``χ²/(N - p)`` should be near 1.
3. **Can the parameters be told apart?** Pairs whose correlation exceeds a
   threshold (0.95 by default) are flagged.

:func:`identification_report` answers all three from any
:class:`~discopt.estimate.EstimationResult`: the base estimator,
:meth:`ODEExperiment.estimate <discopt.doe.ODEExperiment.estimate>`, a
campaign fit, or :func:`discopt.doe.sequential_doe`'s round estimates.

Uncertainty is on the *declared* measurement-error scale (``covariance =
FIM⁻¹``), as the rest of discopt-doe uses it; the chi-square test is what says
whether those declared errors are believable. Pass ``scale_by_chi2=True`` to
rescale the covariance by the reduced chi-square instead, the usual choice when
the errors are known only up to a common factor.

Example
-------
>>> fit = exp.estimate(data)  # doctest: +SKIP
>>> rep = identification_report(fit)  # doctest: +SKIP
>>> print(rep.summary())  # doctest: +SKIP
>>> rep.adequate, rep.all_significant  # doctest: +SKIP
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["IdentificationReport", "ParameterStatistics", "identification_report"]


@dataclass(frozen=True)
class ParameterStatistics:
    """Significance statistics of one estimated parameter.

    Attributes
    ----------
    name : str
    estimate : float
    std_error : float
        ``sqrt`` of the covariance diagonal (``nan`` for a parameter on a bound).
    ci_lower, ci_upper : float
        ``1 - α`` confidence interval, ``estimate ∓ t_ref * std_error``.
    relative_precision : float
        Half-width of the interval relative to ``|estimate|`` (0.1 = ±10 %).
    t_value : float
        ``estimate / std_error``.
    p_value : float
        Two-sided p-value of ``t_value`` against Student-t with the residual
        degrees of freedom (``nan`` with none).
    significant : bool
        ``|t_value| > t_ref``: the interval excludes zero.
    on_bound : str or None
        ``"lower"``, ``"upper"`` or ``"fixed"`` when the estimate sits on a
        bound (its statistics are then undefined), else ``None``.
    """

    name: str
    estimate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    relative_precision: float
    t_value: float
    p_value: float
    significant: bool
    on_bound: str | None = None


@dataclass(frozen=True)
class IdentificationReport:
    """Result of :func:`identification_report`.

    Attributes
    ----------
    parameters : list of ParameterStatistics
        One entry per parameter, in the fit's parameter order.
    alpha : float
        Significance level of every test and interval.
    n_observations, n_parameters, dof : int
        Data points, estimated parameters, residual degrees of freedom
        (``n_observations - n_parameters``, may be <= 0).
    t_ref : float
        Two-sided reference t-value ``t(1 - α/2, max(dof, 1))``.
    chi2 : float
        Weighted residual sum of squares (the fit's ``objective``).
    chi2_ref : float
        ``χ²(1 - α, dof)``, the adequacy threshold (``nan`` when ``dof <= 0``).
    chi2_p_value : float
        Probability of a ``χ²`` at least this large under an adequate model.
    reduced_chi2 : float
        ``chi2 / dof``; near 1 when model and errors are right.
    adequate : bool or None
        ``chi2 <= chi2_ref``; ``None`` when ``dof <= 0`` (no test possible).
    correlation : numpy.ndarray
        Parameter correlation matrix (``nan`` rows for parameters on bounds).
    high_correlations : list of (str, str, float)
        Pairs with ``|ρ| >`` the threshold, most correlated first.
    covariance_scaled : bool
        Whether the covariance was rescaled by ``reduced_chi2``.
    warnings : list of str
        Plain-language notes on what limits the conclusions.
    """

    parameters: list[ParameterStatistics]
    alpha: float
    n_observations: int
    n_parameters: int
    dof: int
    t_ref: float
    chi2: float
    chi2_ref: float
    chi2_p_value: float
    reduced_chi2: float
    adequate: bool | None
    correlation: np.ndarray
    high_correlations: list[tuple[str, str, float]]
    covariance_scaled: bool
    warnings: list[str] = field(default_factory=list)

    @property
    def parameter_names(self) -> list[str]:
        return [p.name for p in self.parameters]

    @property
    def all_significant(self) -> bool:
        """Every parameter not on a bound passes its t-test."""
        return all(p.significant for p in self.parameters if p.on_bound is None)

    @property
    def insignificant(self) -> list[str]:
        """Parameters (not on a bound) that fail their t-test."""
        return [p.name for p in self.parameters if p.on_bound is None and not p.significant]

    def __getitem__(self, name: str) -> ParameterStatistics:
        for p in self.parameters:
            if p.name == name:
                return p
        raise KeyError(f"{name!r} is not a parameter ({self.parameter_names})")

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly form (lists and floats only)."""
        return {
            "alpha": self.alpha,
            "n_observations": self.n_observations,
            "n_parameters": self.n_parameters,
            "dof": self.dof,
            "t_ref": self.t_ref,
            "parameters": [
                {
                    "name": p.name,
                    "estimate": p.estimate,
                    "std_error": p.std_error,
                    "ci_lower": p.ci_lower,
                    "ci_upper": p.ci_upper,
                    "relative_precision": p.relative_precision,
                    "t_value": p.t_value,
                    "p_value": p.p_value,
                    "significant": p.significant,
                    "on_bound": p.on_bound,
                }
                for p in self.parameters
            ],
            "chi2": self.chi2,
            "chi2_ref": self.chi2_ref,
            "chi2_p_value": self.chi2_p_value,
            "reduced_chi2": self.reduced_chi2,
            "adequate": self.adequate,
            "correlation": np.asarray(self.correlation, dtype=float).tolist(),
            "high_correlations": [list(c) for c in self.high_correlations],
            "covariance_scaled": self.covariance_scaled,
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        """Plain-text report: parameter table, adequacy test, correlations, warnings."""
        pct = 100 * (1 - self.alpha)
        lines = [
            f"Identification report  (alpha = {self.alpha:g}, {self.n_observations} "
            f"observations, {self.n_parameters} parameters, dof = {self.dof})",
            "",
            f"{'parameter':>12s} {'estimate':>12s} {'std err':>10s} "
            f"{f'{pct:g}% CI':>25s} {'±%':>8s} {'t':>9s} {'p':>9s}",
        ]
        for p in self.parameters:
            if p.on_bound is not None:
                lines.append(f"{p.name:>12s} {p.estimate:12.6g}   (on {p.on_bound} bound)")
                continue
            ci = f"[{p.ci_lower:.4g}, {p.ci_upper:.4g}]"
            mark = "" if p.significant else "  *"
            lines.append(
                f"{p.name:>12s} {p.estimate:12.6g} {p.std_error:10.3g} {ci:>25s} "
                f"{100 * p.relative_precision:7.3g}% {p.t_value:9.3g} {p.p_value:9.2g}{mark}"
            )
        lines.append(f"  t_ref = {self.t_ref:.4g}; * = not significant (|t| <= t_ref)")
        lines.append("")
        if self.adequate is None:
            lines.append(f"chi-square = {self.chi2:.4g}: no residual dof, adequacy not testable")
        else:
            verdict = "adequate" if self.adequate else "NOT adequate (lack of fit)"
            lines.append(
                f"chi-square = {self.chi2:.4g}  vs  chi2_ref({1 - self.alpha:g}, {self.dof}) = "
                f"{self.chi2_ref:.4g}  (p = {self.chi2_p_value:.3g}): {verdict}"
            )
            lines.append(f"reduced chi-square = {self.reduced_chi2:.4g}")
        if self.covariance_scaled:
            lines.append("(covariance scaled by the reduced chi-square)")
        if self.high_correlations:
            lines.append("")
            lines.append("highly correlated pairs:")
            lines.extend(f"  {a} / {b}: {r:+.3f}" for a, b, r in self.high_correlations)
        if self.warnings:
            lines.append("")
            lines.extend(f"warning: {w}" for w in self.warnings)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def identification_report(
    result: Any,
    *,
    alpha: float = 0.05,
    correlation_threshold: float = 0.95,
    scale_by_chi2: bool = False,
) -> IdentificationReport:
    """t-tests, chi-square adequacy and correlations for a fitted model.

    Parameters
    ----------
    result : EstimationResult
        Any fit with ``parameters``, ``parameter_names``, ``covariance``,
        ``objective`` (the weighted residual sum of squares
        ``Σ ((y - ŷ)/σ)²``) and ``n_observations``; ``active_bounds`` is used
        when present.
    alpha : float, default 0.05
        Significance level: ``1 - α`` confidence intervals, two-sided t-tests
        at ``α``, and the chi-square test at ``α``.
    correlation_threshold : float, default 0.95
        Pairs with ``|ρ|`` above this are reported as highly correlated.
    scale_by_chi2 : bool, default False
        Multiply the covariance by the reduced chi-square before computing
        standard errors (for errors known only up to a common factor). Ignored
        when there are no residual degrees of freedom.

    Returns
    -------
    IdentificationReport
    """
    from scipy.stats import chi2 as chi2_dist
    from scipy.stats import t as t_dist

    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not 0.0 < correlation_threshold < 1.0:
        raise ValueError(f"correlation_threshold must be in (0, 1), got {correlation_threshold!r}")

    names = list(result.parameter_names)
    n_p = len(names)
    n_obs = int(result.n_observations)
    bounds = dict(getattr(result, "active_bounds", None) or {})
    # Parameters on a bound are not estimated: they do not use up a dof.
    n_free = sum(1 for n in names if n not in bounds)
    dof = n_obs - n_free
    chi2 = float(result.objective)
    reduced = chi2 / dof if dof > 0 else float("nan")

    cov = np.array(result.covariance, dtype=float, copy=True)
    scaled = bool(scale_by_chi2 and dof > 0 and np.isfinite(reduced))
    if scaled:
        cov = cov * reduced

    t_ref = float(t_dist.ppf(1.0 - alpha / 2.0, df=max(dof, 1)))
    warnings_out: list[str] = []

    stats: list[ParameterStatistics] = []
    nan = float("nan")
    for i, n in enumerate(names):
        est = float(result.parameters[n])
        if n in bounds:
            stats.append(
                ParameterStatistics(n, est, nan, nan, nan, nan, nan, nan, False, bounds[n])
            )
            continue
        var = cov[i, i]
        se = math.sqrt(var) if np.isfinite(var) and var >= 0 else nan
        if np.isfinite(se) and se > 0:
            t_val = est / se
            p_val = float(2.0 * t_dist.sf(abs(t_val), df=dof)) if dof > 0 else nan
        else:
            t_val, p_val = nan, nan
        half = t_ref * se
        rel = half / abs(est) if est != 0 and np.isfinite(half) else nan
        stats.append(
            ParameterStatistics(
                name=n,
                estimate=est,
                std_error=se,
                ci_lower=est - half,
                ci_upper=est + half,
                relative_precision=rel,
                t_value=t_val,
                p_value=p_val,
                significant=bool(np.isfinite(t_val) and abs(t_val) > t_ref),
            )
        )

    d = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.outer(d, d)
    corr[~np.isfinite(corr)] = nan
    for i, n in enumerate(names):
        if n in bounds:
            corr[i, :] = nan
            corr[:, i] = nan
        elif np.isfinite(corr[i, i]):
            corr[i, i] = 1.0
    high = [
        (names[i], names[j], float(corr[i, j]))
        for i in range(n_p)
        for j in range(i + 1, n_p)
        if np.isfinite(corr[i, j]) and abs(corr[i, j]) > correlation_threshold
    ]
    high.sort(key=lambda c: -abs(c[2]))

    if dof > 0:
        chi2_ref = float(chi2_dist.ppf(1.0 - alpha, df=dof))
        chi2_p = float(chi2_dist.sf(chi2, df=dof))
        adequate: bool | None = bool(chi2 <= chi2_ref)
    else:
        chi2_ref, chi2_p, adequate = nan, nan, None
        warnings_out.append(
            f"{n_obs} observation(s) for {n_free} estimated parameter(s): no residual "
            "degrees of freedom, so neither the t-tests' p-values nor the adequacy test "
            "can be computed, and the intervals rest entirely on the declared errors."
        )

    if adequate is False:
        warnings_out.append(
            f"lack of fit: chi-square {chi2:.4g} exceeds chi2_ref {chi2_ref:.4g}. Either "
            "the model is wrong or the declared measurement errors are too small "
            f"(reduced chi-square {reduced:.3g}); "
            + (
                "the standard errors were rescaled by it."
                if scaled
                else "standard errors on the declared-error scale are then optimistic "
                "(see scale_by_chi2)."
            )
        )
    elif adequate and dof > 0 and chi2_dist.cdf(chi2, df=dof) < alpha / 2:
        warnings_out.append(
            f"chi-square {chi2:.4g} is unusually small for {dof} dof (reduced "
            f"{reduced:.3g}): the declared measurement errors may be too large, which "
            "makes the intervals conservative."
        )
    bad = [s.name for s in stats if s.on_bound is None and not np.isfinite(s.std_error)]
    if bad:
        warnings_out.append(
            f"no finite standard error for {bad}: the FIM is singular or ill-conditioned "
            "in those directions (see diagnose_identifiability)."
        )
    if bounds:
        warnings_out.append(
            f"on a bound, not estimated: {sorted(bounds)}; their statistics are undefined."
        )
    solve = getattr(result, "solve_result", None)
    if solve is not None and getattr(solve, "success", True) is False:
        warnings_out.append(
            f"the solver did not report convergence: {getattr(solve, 'message', '')}"
        )

    return IdentificationReport(
        parameters=stats,
        alpha=float(alpha),
        n_observations=n_obs,
        n_parameters=n_p,
        dof=dof,
        t_ref=t_ref,
        chi2=chi2,
        chi2_ref=chi2_ref,
        chi2_p_value=chi2_p,
        reduced_chi2=reduced,
        adequate=adequate,
        correlation=corr,
        high_correlations=high,
        covariance_scaled=scaled,
        warnings=warnings_out,
    )
