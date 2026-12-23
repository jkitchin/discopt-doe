"""Sequential model-discrimination loop.

Alternates between fitting all candidate models and designing the
experiment that best separates the survivors, in the spirit of
:func:`discopt.doe.sequential.sequential_doe` but with a discrimination
criterion and an AIC-weight stopping rule.

Usage
-----

>>> from discopt.doe import sequential_discrimination, DiscriminationCriterion
>>> rounds = sequential_discrimination(
...     experiments={"first": FirstOrderExp(), "second": SecondOrderExp()},
...     initial_data={"C_0": 0.95, "C_1": 0.80, ...},
...     design_bounds={"t": (0.0, 10.0), "C0": (1.0, 5.0)},
...     n_rounds=5,
...     run_experiment=my_simulator,
...     criterion=DiscriminationCriterion.BF,
... )
>>> rounds[-1].selection.weights   # per-model AIC weights at the final round
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Sequence, Union

import numpy as np

from discopt.doe.constraints import (
    Constraint,
    as_list,
    compile_constraints,
    has_response_limit,
)
from discopt.doe.discrimination import (
    DiscriminationCriterion,
    DiscriminationDesignResult,
    discriminate_design,
)
from discopt.doe.failures import constraints_after_failures, gave_result
from discopt.doe.selection import ModelSelectionResult, model_selection
from discopt.doe._estimation import _validate_estimator_kwargs, estimate_parameters
from discopt.estimate import EstimationResult, Experiment
from discopt.doe._seed import SeedLike, normalize_seed


@dataclass
class DiscriminationRound:
    """One round of :func:`sequential_discrimination`.

    Attributes
    ----------
    round : int
        Zero-indexed round number.
    estimation_results : dict[str, EstimationResult]
        Fit for each candidate model on the data accumulated *before* this
        round's experiment (the initial data plus every earlier round's
        ``collected_data``); this round's ``collected_data`` enters the fit of
        the next round. Refit on the full data if you need the final estimate.
    selection : ModelSelectionResult
        AIC / BIC weights from this round's fit.
    design : DiscriminationDesignResult or None
        Recommended next design. ``None`` when the loop stopped because
        ``stop_when_dominant`` was met.
    collected_data : dict or None
        New data gathered at this round's design (present only when
        ``run_experiment`` was provided).
    failed : bool
        The run at this round's design gave no result; later rounds stay away
        from settings like it.
    runs : list of dict or None
        With ``initial_runs``: every run (design inputs and responses) the
        round's fits used.
    """

    round: int
    estimation_results: dict[str, EstimationResult]
    selection: ModelSelectionResult
    design: DiscriminationDesignResult | None = None
    collected_data: dict | None = None
    failed: bool = False
    runs: list[dict[str, Any]] | None = None


def sequential_discrimination(
    experiments: dict[str, Experiment],
    initial_data: dict[str, Union[float, np.ndarray]] | None,
    design_bounds: dict[str, tuple[float, float]],
    *,
    initial_runs: Sequence[Mapping[str, Any]] | None = None,
    n_rounds: int = 5,
    run_experiment: Callable[[dict[str, float]], dict] | None = None,
    criterion: DiscriminationCriterion = DiscriminationCriterion.BF,
    selection_method: Literal["aic", "bic"] = "aic",
    stop_when_dominant: float = 0.95,
    initial_guesses: dict[str, dict[str, float]] | None = None,
    callback: Callable[[DiscriminationRound], None] | None = None,
    mi_samples: int = 2000,
    n_starts: int = 10,
    local_refine: bool = True,
    constraints: Sequence[Constraint] | Constraint | None = None,
    seed: SeedLike = None,
    estimator_kwargs: Mapping[str, Any] | None = None,
    avoid_failures: float | None = 0.5,
) -> list[DiscriminationRound]:
    """Run the sequential discrimination loop.

    At each round:

    1. Fit every candidate model with
       :func:`discopt.estimate.estimate_parameters` on the data
       accumulated so far (before this round's experiment).
    2. Score the fits with :func:`discopt.doe.selection.model_selection`
       using ``selection_method``.
    3. If ``max(weights) >= stop_when_dominant``, stop and return; this is
       the only stop whose round carries ``design=None`` (no further
       experiment is needed).
    4. Otherwise call :func:`discriminate_design` to pick the next design.
       Every non-converged round carries a design, including the final one.
       If ``run_experiment`` is supplied it is run each round (including the
       last) and the data accumulated; with a runner, ``n_rounds`` rounds run
       ``n_rounds`` experiments. If ``run_experiment`` is ``None`` (caller-
       driven mode) the function returns after the first round with the
       recommended design for the caller to run before re-entering the loop.

    Parameters
    ----------
    experiments : dict[str, Experiment]
        Candidate models keyed by user-chosen names.
    initial_data : dict or None
        Response-keyed starting dataset for the first round's fits. Pass
        ``None`` when giving ``initial_runs``.

        .. important::
           Response-keyed data carry no design values. If ``run_experiment``
           returns the *same* response keys each round (e.g. ``{"y": 3.2}``),
           observations taken at different designs are concatenated and fitted
           as replicates at one condition, which corrupts every estimate and
           model weight. The loop warns when that happens; use
           ``initial_runs`` instead whenever the models have design inputs.
    design_bounds : dict[str, tuple[float, float]]
        Bounds on the design variables.
    initial_runs : sequence of dict, optional
        **Runs with conditions** (recommended whenever the models have design
        inputs), as in :func:`~discopt.doe.sequential_doe`: each row gives
        every design input and the measured responses under the models' own
        response names. Every round fits each model as a
        :func:`~discopt.doe.campaign_experiment` over all runs so far, and
        each ``run_experiment(design)`` result is appended as a new run at
        that design, so every observation is fitted at the conditions it was
        taken at. Nothing needs a fresh response key.
    n_rounds : int, default 5
        Maximum number of rounds.
    run_experiment : callable, optional
        ``design -> new_data`` simulator / lab runner. When ``None``,
        the loop returns after the first design is proposed. A run that gives
        no result may return None, an empty dict or only NaN; it counts as
        failed and is left out of the data.
    criterion : DiscriminationCriterion, default BF
        Discrimination criterion used to score candidate designs each round.
    selection_method : {"aic", "bic"}, default "aic"
        Information criterion used to weight competing models from the fits.
    stop_when_dominant : float, default 0.95
        Early-stop threshold on the maximum selection weight.
    initial_guesses : dict[str, dict[str, float]], optional
        Per-model initial-guess dicts for the first round's fits.
    callback : callable, optional
        ``DiscriminationRound -> None`` invoked after every round.
    mi_samples : int, default 2000
        Forwarded to :func:`discriminate_design` for MI criterion.
    n_starts, local_refine, seed
        Forwarded to :func:`discriminate_design`.
    constraints : a constraint or a list of them, optional
        Rules every proposed run must satisfy, as in :func:`discriminate_design`.
        A :class:`ResponseLimit` is judged with the estimates of the current round.
    estimator_kwargs : mapping, optional
        Extra keyword arguments for every model fit, e.g.
        ``{"solver_options": ...}``. ``initial_guess`` is set by the loop and
        may not appear.
    avoid_failures : float or None, default 0.5
        Once runs failed, the next ones need at least this estimated chance of
        success, as in :func:`sequential_doe`. None: failed runs do not change the
        designs.

    Returns
    -------
    list[DiscriminationRound]

    ``seed`` is a non-negative integer, or a ``numpy.random.Generator`` from which one integer is
    drawn (so two calls with one generator give two different results).
    """
    seed = normalize_seed(seed)
    if len(experiments) < 2:
        raise ValueError(f"Need at least 2 candidate models; got {list(experiments)}")
    if n_rounds < 1:
        raise ValueError(f"n_rounds must be >= 1; got {n_rounds}")

    # A rule that cannot be met should fail before the first fit. The limits on a
    # response have to wait for the estimates.
    constraints = as_list(constraints)
    compile_constraints([c for c in constraints if not has_response_limit([c])], design_bounds)

    if avoid_failures is not None and not 0 < avoid_failures < 1:
        raise ValueError(f"avoid_failures must be between 0 and 1 or None, got {avoid_failures}")
    succeeded: list[dict[str, float]] = []
    failed: list[dict[str, float]] = []

    opts = _validate_estimator_kwargs(estimator_kwargs, reserved=("initial_guess",))
    initial_guesses = dict(initial_guesses or {})
    rng = np.random.default_rng(seed)

    use_runs = initial_runs is not None
    if use_runs:
        if initial_data:
            raise ValueError("pass either initial_data or initial_runs, not both")
        all_runs = [dict(r) for r in initial_runs]
        if not all_runs:
            raise ValueError("initial_runs is empty")
    elif initial_data is None:
        raise ValueError("initial_data is required unless initial_runs is given")

    # Copy initial data so we can accumulate without mutating the caller's dict.
    accumulated: dict[str, Union[float, np.ndarray]] = dict(initial_data or {})
    rounds: list[DiscriminationRound] = []

    def _fit_all() -> dict[str, EstimationResult]:
        if not use_runs:
            return {
                name: estimate_parameters(
                    exp, accumulated, initial_guess=initial_guesses.get(name), **opts
                )
                for name, exp in experiments.items()
            }
        from discopt.doe.runs import campaign_experiment

        out = {}
        for name, exp in experiments.items():
            campaign = campaign_experiment(exp, all_runs)
            data = campaign.data_from_runs(all_runs)
            out[name] = estimate_parameters(
                campaign, data, initial_guess=initial_guesses.get(name), **opts
            )
        return out

    for k in range(n_rounds):
        estimation_results = _fit_all()
        runs_snapshot = [dict(r) for r in all_runs] if use_runs else None
        selection = model_selection(estimation_results, method=selection_method)
        top_weight = max(selection.weights.values()) if selection.weights else 0.0

        if top_weight >= stop_when_dominant:
            # Converged: one model dominates, so no further experiment is
            # needed. This is the only stop that carries design=None.
            round_record = DiscriminationRound(
                round=k,
                estimation_results=estimation_results,
                selection=selection,
                design=None,
                collected_data=None,
                runs=runs_snapshot,
            )
            rounds.append(round_record)
            if callback is not None:
                callback(round_record)
            break

        # Not converged: always propose the next design (even on the final
        # round, so the caller has a recommendation to run).
        param_estimates = {name: dict(res.parameters) for name, res in estimation_results.items()}
        # Propagate parameter uncertainty from the data collected so far into the
        # prediction covariances, ordered by each model's parameter names (the
        # convention of discriminate_design).
        prior_fims = {
            name: _fim_in_model_order(experiments[name], res, param_estimates[name])
            for name, res in estimation_results.items()
        }
        round_seed = int(rng.integers(0, 2**31 - 1))
        design = discriminate_design(
            experiments=experiments,
            param_estimates=param_estimates,
            design_bounds=design_bounds,
            criterion=criterion,
            model_priors=selection.weights,  # posterior-like weighting
            prior_fims=prior_fims,
            n_starts=n_starts,
            local_refine=local_refine,
            mi_samples=mi_samples,
            constraints=constraints_after_failures(
                constraints,
                all_runs if use_runs else succeeded,
                failed,
                design_bounds,
                avoid_failures,
            ),
            seed=round_seed,
        )

        new_data = None
        no_result = False
        if run_experiment is not None:
            new_data = run_experiment(dict(design.design))
            no_result = not gave_result(new_data)
            (failed if no_result else succeeded).append(dict(design.design))
            if not no_result:
                if use_runs:
                    all_runs.append({**design.design, **dict(new_data)})
                else:
                    clash = sorted(set(new_data) & set(accumulated))
                    if clash and design_bounds:
                        warnings.warn(
                            f"run_experiment returned response key(s) {clash} that already have "
                            "data, while design_bounds is non-empty. Response-keyed data carry no "
                            "design values, so these observations from different designs are "
                            "fitted as replicates at one condition, corrupting the estimates and "
                            "model weights. Pass initial_runs=[{<design inputs>, <responses>}, ...] "
                            "(and initial_data=None) so each run is fitted at its own design.",
                            UserWarning,
                            stacklevel=2,
                        )
                    accumulated = _accumulate_data(accumulated, new_data)
            # Update initial guesses with the fitted values so the next
            # round starts from the current best estimates.
            for name, res in estimation_results.items():
                initial_guesses[name] = dict(res.parameters)

        round_record = DiscriminationRound(
            round=k,
            estimation_results=estimation_results,
            selection=selection,
            design=design,
            collected_data=None if no_result else new_data,
            failed=no_result,
            runs=runs_snapshot,
        )
        rounds.append(round_record)
        if callback is not None:
            callback(round_record)

        if run_experiment is None:
            # Caller-driven mode: hand back the design and let them run.
            break

    return rounds


def _fim_in_model_order(
    experiment: Experiment, res: EstimationResult, params: dict[str, float]
) -> np.ndarray:
    """``res.fim`` reordered to ``experiment``'s own parameter order."""
    fim = np.asarray(res.fim, dtype=np.float64)
    names = list(getattr(res, "parameter_names", None) or res.parameters)
    target = list(experiment.create_model(**params).parameter_names)
    if names == target or sorted(names) != sorted(target):
        return fim
    idx = [names.index(n) for n in target]
    return fim[np.ix_(idx, idx)]


def _accumulate_data(
    existing: dict[str, Union[float, np.ndarray]],
    new: dict[str, Union[float, np.ndarray]],
) -> dict[str, Union[float, np.ndarray]]:
    """Merge new observations into the accumulated dataset.

    Keys that collide are concatenated along axis 0 after being
    promoted to arrays; fresh keys are added as-is. This mirrors the
    conventions of :func:`sequential_doe`.
    """
    merged: dict[str, Union[float, np.ndarray]] = dict(existing)
    for key, val in new.items():
        if key in merged:
            prev = np.atleast_1d(merged[key])
            cur = np.atleast_1d(val)
            merged[key] = np.concatenate([prev, cur])
        else:
            merged[key] = val
    return merged


__all__ = [
    "DiscriminationRound",
    "sequential_discrimination",
]
