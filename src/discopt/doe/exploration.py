"""Design space exploration via grid evaluation of FIM criteria.

Evaluates FIM metrics over a grid of design conditions to visualize
the information landscape and identify promising experimental regions.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from discopt.doe.fim import compute_fim
from discopt.estimate import Experiment


def _import_pyplot():
    """Import matplotlib.pyplot with an actionable error when it's missing."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError(
            "plotting requires matplotlib. Install it with: pip install "
            "matplotlib (it ships with the 'gui' extra: "
            'pip install "discopt-doe[gui]").'
        ) from e
    return plt


@dataclass
class ExplorationResult:
    """Result of design space exploration.

    Attributes
    ----------
    grid : dict[str, numpy.ndarray]
        Grid coordinates for each design variable.
    metrics : dict[str, numpy.ndarray]
        Criterion values at each grid point. Keys include
        ``"log_det_fim"``, ``"trace_fim_inv"``, ``"min_eigenvalue"``,
        ``"condition_number"``.
    design_names : list[str]
        Ordered design variable names.
    n_failed : int
        Grid points where the FIM could not be computed; their metrics are NaN.
    failures : list[dict]
        Up to the first ten failed points, each ``{"design": ..., "error": ...}``.
    """

    grid: dict[str, np.ndarray]
    metrics: dict[str, np.ndarray]
    design_names: list[str]
    n_failed: int = 0
    failures: list[dict] = field(default_factory=list)

    def best_point(self, criterion: str = "log_det_fim") -> dict[str, float]:
        """Find the grid point with the best criterion value.

        Parameters
        ----------
        criterion : str, default "log_det_fim"
            Metric key to optimize.

        Returns
        -------
        dict[str, float]
            Design variable values at the best grid point.

        Raises
        ------
        ValueError
            If no grid point has a usable value: every point failed, or the
            FIM is singular everywhere (``log_det_fim = -inf``), so the
            parameters are not identifiable from one run at any grid point.

        Notes
        -----
        Non-finite values are the worst possible, and a point whose FIM is
        singular (``log_det_fim`` is ``-inf``) is never "best" for any
        criterion: there ``min_eigenvalue`` is 0 up to round-off and
        ``condition_number`` is round-off noise, so ranking them would pick a
        point at random.
        """
        values = np.asarray(self.metrics[criterion], dtype=float)
        if np.all(np.isnan(values)):
            raise ValueError(
                f"no feasible grid point for criterion {criterion!r}: the FIM "
                "could not be evaluated at any point in the grid."
            )
        usable = np.isfinite(values)
        log_det = self.metrics.get("log_det_fim")
        if log_det is not None:
            usable &= np.isfinite(np.asarray(log_det, dtype=float))
        if not usable.any():
            raise ValueError(
                f"no grid point has a finite, non-singular value for {criterion!r}: the FIM "
                "is singular at every evaluated point, so the parameters cannot all be "
                "estimated from one run anywhere on this grid. Pass prior_fim= (the "
                "information already collected), or design several runs together "
                "(batch_optimal_experiment)."
            )
        if criterion in ("log_det_fim", "min_eigenvalue"):
            masked = np.where(usable, values, -np.inf)
            best_idx = np.unravel_index(int(np.argmax(masked)), values.shape)
        else:
            masked = np.where(usable, values, np.inf)
            best_idx = np.unravel_index(int(np.argmin(masked)), values.shape)

        idx_tuple = best_idx if isinstance(best_idx, tuple) else (best_idx,)

        result = {}
        for i, name in enumerate(self.design_names):
            if i < len(idx_tuple):
                result[name] = float(self.grid[name][idx_tuple[i]])
            else:
                result[name] = float(self.grid[name][idx_tuple[0]])
        return result

    def plot_heatmap(
        self,
        criterion: str = "log_det_fim",
        ax=None,
        **kwargs,
    ):
        r"""Plot 2D heatmap of a design criterion.

        Requires exactly two design variables.

        Parameters
        ----------
        criterion : str, default "log_det_fim"
            Metric key to plot.
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. Creates new figure if None.
        \*\*kwargs
            Passed to ``ax.pcolormesh``.

        Returns
        -------
        matplotlib.axes.Axes
        """
        plt = _import_pyplot()

        if len(self.design_names) != 2:
            raise ValueError("plot_heatmap requires exactly 2 design variables")

        if ax is None:
            _, ax = plt.subplots()

        n1 = self.design_names[0]
        n2 = self.design_names[1]
        X, Y = np.meshgrid(self.grid[n1], self.grid[n2])
        Z = self.metrics[criterion]

        pcm = ax.pcolormesh(X, Y, Z.T, shading="auto", **kwargs)
        ax.set_xlabel(n1)
        ax.set_ylabel(n2)
        ax.set_title(criterion)
        ax.figure.colorbar(pcm, ax=ax)
        return ax

    def plot_sensitivity(
        self,
        criterion: str = "log_det_fim",
        ax=None,
    ):
        """Plot 1D sensitivity curves.

        For each design variable, plot the criterion value as the
        variable is swept while others are fixed at their midpoint.

        Parameters
        ----------
        criterion : str, default "log_det_fim"
            Metric key to plot.
        ax : matplotlib.axes.Axes, optional
            Axes to plot on.

        Returns
        -------
        matplotlib.axes.Axes
        """
        plt = _import_pyplot()

        if ax is None:
            _, ax = plt.subplots()

        values = self.metrics[criterion]
        if values.ndim == 1:
            name = self.design_names[0]
            ax.plot(self.grid[name], values, "o-", label=name)
        else:
            # For multi-D, take slices through the midpoint
            for i, name in enumerate(self.design_names):
                mid_idx = [s // 2 for s in values.shape]
                slc = [mid_idx[j] if j != i else slice(None) for j in range(values.ndim)]
                ax.plot(self.grid[name], values[tuple(slc)], "o-", label=name)

        ax.set_ylabel(criterion)
        ax.legend()
        return ax


def explore_design_space(
    experiment: Experiment,
    param_values: dict[str, float],
    design_ranges: dict[str, np.ndarray],
    *,
    prior_fim: np.ndarray | None = None,
) -> ExplorationResult:
    """Evaluate FIM metrics over a grid of design conditions.

    Parameters
    ----------
    experiment : Experiment
        Experiment definition.
    param_values : dict[str, float]
        Nominal parameter values.
    design_ranges : dict[str, numpy.ndarray]
        Grid values for each design variable. The full Cartesian
        product of all ranges is evaluated.
    prior_fim : numpy.ndarray, optional
        Prior FIM from previous experiments.

    Returns
    -------
    ExplorationResult
        FIM metrics at each grid point.
    """
    design_names = list(design_ranges.keys())
    grid_arrays = [design_ranges[name] for name in design_names]
    grid_shape = tuple(len(arr) for arr in grid_arrays)

    # Initialize metric arrays
    metric_keys = ["log_det_fim", "trace_fim_inv", "min_eigenvalue", "condition_number"]
    metrics = {key: np.full(grid_shape, np.nan) for key in metric_keys}

    # Evaluate FIM at each grid point. A point whose FIM cannot be computed is
    # left NaN, but counted and reported: silently blank regions used to look
    # like "no information here" on a map.
    n_points = int(np.prod(grid_shape))
    n_failed = 0
    failures: list[dict] = []
    for idx in product(*(range(n) for n in grid_shape)):
        design_point = {name: float(grid_arrays[i][idx[i]]) for i, name in enumerate(design_names)}
        try:
            fim_result = compute_fim(experiment, param_values, design_point, prior_fim=prior_fim)
            m = fim_result.metrics
            for key in metric_keys:
                metrics[key][idx] = m[key]
        except Exception as exc:  # noqa: BLE001 - reported below
            n_failed += 1
            if len(failures) < 10:
                failures.append({"design": design_point, "error": f"{type(exc).__name__}: {exc}"})

    if n_failed == n_points:
        raise ValueError(
            f"the FIM could not be computed at any of the {n_points} grid points; "
            f"first error: {failures[0]['error']}"
        )
    if n_failed:
        warnings.warn(
            f"the FIM could not be computed at {n_failed} of {n_points} grid points; their "
            f"metrics are NaN (see ExplorationResult.failures). First error: "
            f"{failures[0]['error']}",
            UserWarning,
            stacklevel=2,
        )

    ok = ~np.isnan(metrics["log_det_fim"])
    if ok.any() and not np.isfinite(metrics["log_det_fim"][ok]).any():
        warnings.warn(
            "the FIM is singular at every grid point (log_det_fim = -inf): the parameters "
            "cannot all be estimated from one run anywhere on this grid, and the other "
            "metrics there are round-off. Pass prior_fim= or design several runs together.",
            UserWarning,
            stacklevel=2,
        )

    return ExplorationResult(
        grid={name: grid_arrays[i] for i, name in enumerate(design_names)},
        metrics=metrics,
        design_names=design_names,
        n_failed=n_failed,
        failures=failures,
    )
