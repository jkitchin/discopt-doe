"""discopt.doe.identification -- the statistics that close a model-identification step.

After a fit, the standard post-fit steps of model-based design of experiments
(Franceschini & Macchietto, *Chem. Eng. Sci.* 63 (2008) 4846, doi
10.1016/j.ces.2007.11.034) decide whether the model is identified or another
experiment is needed:

1. **Is each parameter significantly determined?** A t-test of ``θ_i / se_i``
   against the two-sided reference ``t_ref = t(1 - α/2, N - r)``, the ``1 - α``
   confidence interval ``θ_i ± t_ref se_i``, and its relative half-width.
2. **Does the model fit as well as the measurement errors allow?** A chi-square
   adequacy (lack-of-fit) test: with correct errors the weighted residual sum
   of squares ``χ² = Σ ((y - ŷ)/σ)²`` follows ``χ²(N - r)``, so a value above the
   ``1 - α`` quantile means the model, or the declared errors, are wrong. The
   reduced chi-square ``χ²/(N - r)`` should be near 1.

Here ``N`` is the number of observations and ``r`` the number of parameter
directions the data determine: the rank of the free parameters' Fisher
information, or the number of free parameters when the fit carries no FIM.
3. **Can the parameters be told apart?** The Fisher information of the free
   parameters is checked for rank, in Jacobi-scaled form (unit diagonal), so
   the verdict depends neither on parameter units nor on the estimates' values:
   parameters on a direction it cannot see are reported unidentifiable. When
   the fit carries its FIM, the covariance is recomputed from it with the same
   scaled rank test (inverse, or pseudo-inverse on the identifiable subspace),
   so the standard errors and the verdict cannot disagree. Pairs whose
   correlation exceeds a threshold (0.95 by default) are flagged.

:func:`identification_report` answers all three from any
:class:`~discopt.estimate.EstimationResult`: the base estimator,
:meth:`ODEExperiment.estimate <discopt.doe.ODEExperiment.estimate>`, a
campaign fit, or :func:`discopt.doe.sequential_doe`'s round estimates.

Conventions
-----------
* **Known errors, Student-t quantile.** By default the uncertainty is on the
  *declared* measurement-error scale (``covariance = FIM⁻¹``), as the rest of
  discopt-doe uses it, and the intervals and t-tests use the Student-t
  quantile with ``N - r`` degrees of freedom. That is the usual MBDoE
  convention. For a full-rank fit with no fixed parameters and none on a
  bound, ``r`` equals the number of parameters and the intervals match
  :attr:`EstimationResult.confidence_intervals`; otherwise they differ,
  because that attribute counts every declared parameter. With ``σ`` known,
  ``θ/se`` is standard normal, so the t-quantile is *conservative*: intervals
  cover more than ``1 - α`` (markedly so at small ``N - r``) and the t-tests
  reject less often than ``α``. The chi-square test is exact for a model
  linear in its parameters with Gaussian errors, and asymptotic otherwise.
* **``scale_by_chi2=True``** multiplies the covariance by the reduced
  chi-square ``s² = χ²/(N - r)``: the residual estimate of a common error
  scale (Bard 1974, *Nonlinear Parameter Estimation*; Bates & Watts 1988,
  *Nonlinear Regression Analysis and Its Applications*). The Student-t
  quantile is then the exact one. It is applied as is, *not* as
  ``max(1, s²)``: a reduced chi-square below 1 shrinks the standard errors.

Example
-------
>>> fit = exp.estimate(data)  # doctest: +SKIP
>>> rep = identification_report(fit)  # doctest: +SKIP
>>> print(rep.summary())  # doctest: +SKIP
>>> rep.adequate, rep.all_significant, rep.identifiable  # doctest: +SKIP
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from discopt.doe._estimation import SINGULAR_RTOL, fim_inverse

__all__ = ["IdentificationReport", "ParameterStatistics", "identification_report"]

# A parameter loads on a null direction of the FIM when its component in that
# unit eigenvector exceeds this (both components of a product-only pair a*b
# are ~0.7; round-off components are ~1e-8).
_NULL_LOADING = 1e-2


@dataclass(frozen=True)
class ParameterStatistics:
    """Significance statistics of one estimated parameter.

    Attributes
    ----------
    name : str
    estimate : float
    std_error : float
        ``sqrt`` of the covariance diagonal (``nan`` for a parameter on a bound
        or in an unidentifiable direction).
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
        ``|t_value| > t_ref`` with residual degrees of freedom left, the
        parameter identifiable and its variance positive. Always ``False``
        otherwise: an untestable parameter is never reported as significant.
    on_bound : str or None
        ``"lower"``, ``"upper"`` or ``"fixed"`` when the parameter sits on a
        bound or was held fixed (its statistics are then undefined).
    identifiable : bool
        ``False`` when the parameter loads on a direction the Fisher
        information cannot see (see :attr:`IdentificationReport.identifiable`).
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
    identifiable: bool = True


@dataclass(frozen=True)
class IdentificationReport:
    """Result of :func:`identification_report`. Immutable: sequences are tuples
    and :attr:`correlation` is read-only.

    Attributes
    ----------
    parameters : tuple of ParameterStatistics
        One entry per parameter, in the fit's parameter order.
    alpha : float
        Significance level of every test and interval.
    n_observations, n_parameters, dof : int
        Data points, parameters, residual degrees of freedom: the *effective*
        ``n_observations - fim_rank`` (the number of independent parameter
        directions the data determine), or ``n_observations`` minus the free
        parameters when there is no FIM. May be <= 0.
    t_ref : float
        Two-sided reference quantile for the intervals and t-tests:
        ``t(1 - α/2, dof)`` when ``dof > 0``. With no residual degrees of
        freedom (``dof <= 0``) there is no t-distribution to use, and the
        intervals rest on the declared errors alone, so this is the standard
        normal quantile ``z(1 - α/2)`` (1.96 at ``α = 0.05``), the exact
        quantile when ``σ`` is known.
    chi2 : float
        Weighted residual sum of squares (the fit's ``objective``).
    chi2_ref : float
        ``χ²(1 - α, dof)``, the adequacy threshold (``nan`` when not testable).
    chi2_p_value : float
        Probability of a ``χ²`` at least this large under an adequate model.
    reduced_chi2 : float
        ``chi2 / dof``; near 1 when model and errors are right.
    adequate : bool or None
        ``chi2 <= chi2_ref``; ``None`` when untestable (no residual dof, or a
        non-finite objective).
    fim_rank : int or None
        Numerical rank of the free parameters' Fisher information (``None``
        when the fit carries no finite FIM).
    identifiable : bool or None
        ``fim_rank`` equals the number of free parameters (``None`` without a
        FIM).
    unidentifiable : tuple of str
        Parameters loading on the FIM's null directions.
    correlation : numpy.ndarray
        Parameter correlation matrix, clipped to [-1, 1] (``nan`` rows for
        parameters on bounds or not identifiable, whose correlations are
        artifacts of the pseudo-inverse).
    high_correlations : tuple of (str, str, float)
        Pairs with ``|ρ| >`` the threshold, most correlated first.
    covariance_scaled : bool
        Whether the covariance was rescaled by ``reduced_chi2``.
    covariance_from_fim : bool
        Whether the covariance was recomputed from the fit's FIM (else the
        fit's own ``covariance`` was used).
    warnings : tuple of str
        Plain-language notes on what limits the conclusions.
    """

    parameters: tuple[ParameterStatistics, ...]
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
    fim_rank: int | None
    identifiable: bool | None
    unidentifiable: tuple[str, ...]
    correlation: np.ndarray
    high_correlations: tuple[tuple[str, str, float], ...]
    covariance_scaled: bool
    covariance_from_fim: bool = False
    warnings: tuple[str, ...] = ()

    @property
    def parameter_names(self) -> list[str]:
        return [p.name for p in self.parameters]

    @property
    def estimated(self) -> list[ParameterStatistics]:
        """Parameters that were estimated (not on a bound or fixed)."""
        return [p for p in self.parameters if p.on_bound is None]

    @property
    def all_significant(self) -> bool:
        """Every estimated parameter passes its t-test (False if none was estimated)."""
        est = self.estimated
        return bool(est) and all(p.significant for p in est)

    @property
    def insignificant(self) -> list[str]:
        """Estimated parameters that fail (or cannot take) their t-test."""
        return [p.name for p in self.estimated if not p.significant]

    def __getitem__(self, name: str) -> ParameterStatistics:
        for p in self.parameters:
            if p.name == name:
                return p
        raise KeyError(f"{name!r} is not a parameter ({self.parameter_names})")

    def to_dict(self) -> dict[str, Any]:
        """Plain lists, floats, bools and strings.

        Undefined statistics stay ``nan`` (as in the CLI's JSON), so
        ``json.dumps(..., allow_nan=False)`` refuses the result.
        """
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
                    "identifiable": p.identifiable,
                }
                for p in self.parameters
            ],
            "chi2": self.chi2,
            "chi2_ref": self.chi2_ref,
            "chi2_p_value": self.chi2_p_value,
            "reduced_chi2": self.reduced_chi2,
            "adequate": self.adequate,
            "fim_rank": self.fim_rank,
            "identifiable": self.identifiable,
            "unidentifiable": list(self.unidentifiable),
            "correlation": np.asarray(self.correlation, dtype=float).tolist(),
            "high_correlations": [list(c) for c in self.high_correlations],
            "covariance_scaled": self.covariance_scaled,
            "covariance_from_fim": self.covariance_from_fim,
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
                what = "held fixed" if p.on_bound == "fixed" else f"on {p.on_bound} bound"
                lines.append(f"{p.name:>12s} {p.estimate:12.6g}   ({what}, not estimated)")
                continue
            if not p.identifiable:
                lines.append(f"{p.name:>12s} {p.estimate:12.6g}   (not identifiable)  *")
                continue
            ci = f"[{p.ci_lower:.4g}, {p.ci_upper:.4g}]"
            mark = "" if p.significant else "  *"
            lines.append(
                f"{p.name:>12s} {p.estimate:12.6g} {p.std_error:10.3g} {ci:>25s} "
                f"{100 * p.relative_precision:7.3g}% {p.t_value:9.3g} {p.p_value:9.2g}{mark}"
            )
        lines.append(f"  t_ref = {self.t_ref:.4g}; * = not significant")
        lines.append("")
        if self.adequate is None:
            lines.append(f"chi-square = {self.chi2:.4g}: adequacy not testable")
        else:
            verdict = "adequate" if self.adequate else "NOT adequate (lack of fit)"
            lines.append(
                f"chi-square = {self.chi2:.4g}  vs  chi2_ref({1 - self.alpha:g}, {self.dof}) = "
                f"{self.chi2_ref:.4g}  (p = {self.chi2_p_value:.3g}): {verdict}"
            )
            lines.append(f"reduced chi-square = {self.reduced_chi2:.4g}")
        if self.covariance_scaled:
            lines.append("(covariance scaled by the reduced chi-square)")
        if self.identifiable is False:
            lines.append(
                f"FIM rank {self.fim_rank} < {len(self.estimated)} free parameters: "
                f"not identifiable ({', '.join(self.unidentifiable)})"
            )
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
    singular_rtol: float = SINGULAR_RTOL,
) -> IdentificationReport:
    """t-tests, chi-square adequacy, rank and correlations for a fitted model.

    Parameters
    ----------
    result : EstimationResult
        Any fit with ``parameters``, ``parameter_names``, ``covariance``,
        ``objective`` (the weighted residual sum of squares
        ``Σ ((y - ŷ)/σ)²``) and ``n_observations``. ``fim`` and
        ``active_bounds`` (parameters fixed or on a bound) are used when
        present; the base estimator, :meth:`ODEExperiment.estimate
        <discopt.doe.ODEExperiment.estimate>` and campaign fits fill both.
        With a finite ``fim`` the covariance is recomputed from it (see the
        module notes); ``covariance`` is used only without one.
        ``parameter_dof`` (a mapping, from a fit of runs that share setups) gives
        the degrees of freedom of single parameters where present.
    alpha : float, default 0.05
        Significance level: ``1 - α`` confidence intervals, two-sided t-tests
        at ``α``, and the chi-square test at ``α``.
    correlation_threshold : float, default 0.95
        Pairs with ``|ρ|`` above this are reported as highly correlated.
    scale_by_chi2 : bool, default False
        Multiply the covariance by the reduced chi-square before computing
        standard errors (errors known only up to a common factor; see the
        module notes). Ignored without residual degrees of freedom.
    singular_rtol : float, default 1e-12
        The free parameters' FIM, scaled to unit diagonal, is rank-deficient
        when an eigenvalue is at most ``singular_rtol`` times the largest.
        The FIM is ``JᵀJ``, which squares the condition number, so 1e-12
        corresponds to a condition number of 1e6 for the column-scaled
        sensitivity matrix ``J``.

    Returns
    -------
    IdentificationReport

    Notes
    -----
    The t-quantile is conservative when the declared errors are right; see the
    module notes for this and for the ``scale_by_chi2`` convention.
    """
    from scipy.stats import chi2 as chi2_dist
    from scipy.stats import norm as norm_dist
    from scipy.stats import t as t_dist

    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not 0.0 < correlation_threshold < 1.0:
        raise ValueError(f"correlation_threshold must be in (0, 1), got {correlation_threshold!r}")

    names = list(result.parameter_names)
    n_p = len(names)
    params = result.parameters
    if not isinstance(params, Mapping):
        raise ValueError("result.parameters must be a mapping {name: value}")
    missing = [n for n in names if n not in params]
    if missing:
        raise ValueError(f"result.parameters has no value for {missing}")
    cov = np.array(result.covariance, dtype=float, copy=True)
    if cov.shape != (n_p, n_p):
        raise ValueError(
            f"covariance has shape {cov.shape}, expected ({n_p}, {n_p}) for parameters {names}"
        )
    est = np.array([float(params[n]) for n in names])
    n_obs = int(result.n_observations)
    bounds = dict(getattr(result, "active_bounds", None) or {})
    free = np.array([n not in bounds for n in names])
    n_free = int(free.sum())

    fim = getattr(result, "fim", None)
    inv = None
    if fim is not None:
        F = np.asarray(fim, dtype=float)
        if F.shape != (n_p, n_p):
            raise ValueError(f"fim has shape {F.shape}, expected ({n_p}, {n_p})")
        inv = fim_inverse(F, free, rtol=singular_rtol)
    fim_rank = None if inv is None else inv.rank
    from_fim = fim_rank is not None
    if from_fim:
        # One scaled rank test for both the verdict and the standard errors.
        cov = np.array(inv.covariance, copy=True)
    identifiable = None if fim_rank is None else fim_rank == n_free
    loading = np.zeros(n_p) if inv is None else inv.null_loading
    null_params = {n for n, w in zip(names, loading) if w > _NULL_LOADING}

    n_determined = fim_rank if fim_rank is not None else n_free
    dof = n_obs - n_determined
    objective = getattr(result, "objective", None)
    chi2 = float("nan") if objective is None else float(objective)
    finite_chi2 = math.isfinite(chi2)
    reduced = chi2 / dof if dof > 0 and finite_chi2 else float("nan")

    scaled = bool(scale_by_chi2 and dof > 0 and math.isfinite(reduced))
    if scaled:
        cov = cov * reduced

    # With no residual dof there is no t-distribution; the intervals rest on the
    # declared errors, for which theta/se is standard normal. (t with 1 dof
    # would be an arbitrary choice: +-12.7 se at alpha = 0.05.)
    t_ref = (
        float(t_dist.ppf(1.0 - alpha / 2.0, df=dof))
        if dof > 0
        else float(norm_dist.ppf(1.0 - alpha / 2.0))
    )
    own_dof = dict(getattr(result, "parameter_dof", None) or {}) if dof > 0 else {}
    warnings_out: list[str] = []
    nan = float("nan")
    zero_var: list[str] = []
    no_se: list[str] = []
    stats: list[ParameterStatistics] = []
    for i, n in enumerate(names):
        e = float(est[i])
        if n in bounds:
            stats.append(
                ParameterStatistics(n, e, nan, nan, nan, nan, nan, nan, False, bounds[n], True)
            )
            continue
        if n in null_params:
            stats.append(
                ParameterStatistics(n, e, nan, nan, nan, nan, nan, nan, False, None, False)
            )
            continue
        var = cov[i, i]
        se = math.sqrt(var) if math.isfinite(var) and var >= 0 else nan
        if se == 0.0:
            zero_var.append(n)
        elif not math.isfinite(se):
            no_se.append(n)
        if math.isfinite(se) and se > 0:
            t_val = e / se
            p_val = float(2.0 * t_dist.sf(abs(t_val), df=own_dof.get(n, dof))) if dof > 0 else nan
        else:
            t_val, p_val = nan, nan
        t_n = float(t_dist.ppf(1.0 - alpha / 2.0, df=own_dof[n])) if n in own_dof else t_ref
        half = t_n * se
        rel = half / abs(e) if e != 0 and math.isfinite(half) else nan
        stats.append(
            ParameterStatistics(
                name=n,
                estimate=e,
                std_error=se,
                ci_lower=e - half,
                ci_upper=e + half,
                relative_precision=rel,
                t_value=t_val,
                p_value=p_val,
                significant=bool(dof > 0 and math.isfinite(t_val) and abs(t_val) > t_n),
            )
        )

    d = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.outer(d, d)
    corr[~np.isfinite(corr)] = nan
    corr = np.clip(corr, -1.0, 1.0)  # round-off can give |rho| = 1.0000001
    for i, n in enumerate(names):
        if n in bounds or n in null_params:
            corr[i, :] = nan
            corr[:, i] = nan
        elif math.isfinite(corr[i, i]):
            corr[i, i] = 1.0
    corr.setflags(write=False)
    high = sorted(
        (
            (names[i], names[j], float(corr[i, j]))
            for i in range(n_p)
            for j in range(i + 1, n_p)
            if math.isfinite(corr[i, j]) and abs(corr[i, j]) > correlation_threshold
        ),
        key=lambda c: -abs(c[2]),
    )

    adequate: bool | None
    if dof > 0 and finite_chi2:
        chi2_ref = float(chi2_dist.ppf(1.0 - alpha, df=dof))
        chi2_p = float(chi2_dist.sf(chi2, df=dof))
        adequate = bool(chi2 <= chi2_ref)
    else:
        chi2_ref, chi2_p, adequate = nan, nan, None

    if not finite_chi2:
        warnings_out.append(
            f"the objective (chi-square) is {objective!r}, not a finite number: the "
            "fit's residuals overflowed, the solve failed, or the fit did not record "
            "it, so adequacy cannot be tested."
        )
    if dof <= 0:
        warnings_out.append(
            f"{n_obs} observation(s) for {n_determined} determined parameter "
            "direction(s): no residual "
            "degrees of freedom, so neither the t-tests nor the adequacy test can be "
            "carried out; no parameter is reported significant, and the intervals rest "
            "entirely on the declared errors (they use the normal quantile "
            f"z({1 - alpha / 2:g}) = {t_ref:.3g}, exact only if those errors are right)."
        )
    if identifiable is False:
        warnings_out.append(
            f"the Fisher information of the {n_free} free parameter(s) has rank "
            f"{fim_rank}: {sorted(null_params)} lie in a direction these data cannot "
            "determine, so they are reported not identifiable whatever the covariance "
            "says (their correlations are not reported). The residual dof count the "
            f"{fim_rank} determined directions. See diagnose_identifiability for the "
            "unidentifiable combination."
        )
    if adequate is False:
        warnings_out.append(
            f"lack of fit: chi-square {chi2:.4g} exceeds chi2_ref {chi2_ref:.4g} "
            f"(p = {chi2_p:.2g}). Either the model is wrong or the declared measurement "
            f"errors are too small (reduced chi-square {reduced:.3g}); "
            + (
                "the standard errors were rescaled by it."
                if scaled
                else "standard errors on the declared-error scale are then optimistic "
                "(see scale_by_chi2)."
            )
        )
    elif adequate and chi2_dist.cdf(chi2, df=dof) < alpha / 2:
        warnings_out.append(
            f"chi-square {chi2:.4g} is unusually small for {dof} dof (reduced "
            f"{reduced:.3g}): the declared measurement errors may be too large, which "
            "makes the intervals conservative."
        )
    if zero_var:
        warnings_out.append(
            f"zero variance for {zero_var}: a degenerate covariance (not evidence that "
            "the parameter is insignificant); check how the fit computed it."
        )
    if no_se:
        warnings_out.append(
            f"no finite standard error for {no_se}: the covariance is negative or "
            "non-finite there, which usually means an ill-conditioned FIM (see "
            "diagnose_identifiability)."
        )
    if bounds:
        fixed = sorted(n for n, b in bounds.items() if b == "fixed")
        on_bound = sorted(n for n, b in bounds.items() if b != "fixed")
        parts = []
        if on_bound:
            parts.append(f"on a bound: {on_bound}")
        if fixed:
            parts.append(f"held fixed: {fixed}")
        warnings_out.append(f"not estimated ({'; '.join(parts)}); their statistics are undefined.")
    solve = getattr(result, "solve_result", None)
    if solve is not None and getattr(solve, "success", True) is False:
        warnings_out.append(
            f"the solver did not report convergence: {getattr(solve, 'message', '')}"
        )

    return IdentificationReport(
        parameters=tuple(stats),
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
        fim_rank=fim_rank,
        identifiable=identifiable,
        unidentifiable=tuple(n for n in names if n in null_params),
        correlation=corr,
        high_correlations=tuple(high),
        covariance_scaled=scaled,
        covariance_from_fim=from_fim,
        warnings=tuple(warnings_out),
    )
