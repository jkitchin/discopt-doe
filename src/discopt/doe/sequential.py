"""Sequential model-based design of experiments.

Alternates between parameter estimation and optimal design in a loop:
1. Estimate parameters from all collected data
2. Compute FIM and optimize next experiment design
3. (Optionally) run experiment and collect new data
4. Repeat
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence, Union

import numpy as np

from discopt.doe.batch_rules import BATCH_RULES, hard_to_change
from discopt.doe.constraints import Constraint, ResponseLimit, as_list, compile_constraints
from discopt.doe.design import (
    BatchDesignResult,
    BatchStrategy,
    DesignCriterion,
    DesignResult,
    batch_optimal_experiment,
    optimal_experiment,
)
from discopt.doe.failures import constraints_after_failures, gave_result
from discopt.doe.targets import Target, TargetPrecision
from discopt.doe._estimation import _validate_estimator_kwargs, estimate_parameters
from discopt.estimate import (
    EstimationResult,
    Experiment,
)


@dataclass
class DoERound:
    """Record of one round in the sequential DoE loop.

    Attributes
    ----------
    round : int
        Zero-indexed round number.
    estimation : EstimationResult
        Parameter estimation result for this round.
    design : DesignResult or BatchDesignResult
        Recommended experiment(s) for the next round. A plain
        ``DesignResult`` for single-experiment rounds; a
        ``BatchDesignResult`` when ``experiments_per_round > 1``.
    data_collected : dict[str, float or numpy.ndarray] or None
        New data collected in this round (if experiment runner provided).
    runs : list of dict or None
        With ``initial_runs``: every run (conditions and responses) that this
        round's estimate was fitted to.
    target_precision : TargetPrecision or None
        With ``target``: the targets' precision under this round's estimate
        (the data so far), before the recommended experiment(s) are run.
    stopped : bool
        The loop stopped after this round because every toleranced target was
        already precise enough (``stop_at_tolerance=True``); its recommendation
        was not run.
    failed : list of dict or None
        The conditions of this round's runs that gave no result. They are not in
        the data, and later rounds stay away from settings like them.
    """

    round: int
    estimation: EstimationResult
    design: DesignResult | BatchDesignResult
    data_collected: dict[str, Union[float, np.ndarray]] | None = None
    runs: list[dict[str, Any]] | None = None
    target_precision: TargetPrecision | None = None
    stopped: bool = False
    failed: list[dict[str, float]] | None = None


def _round_design(
    experiment: Any,
    est: EstimationResult,
    design_bounds: dict[str, tuple[float, float]],
    *,
    criterion: str,
    experiments_per_round: int,
    batch_strategy: str,
    target: Target | None,
    constraints: Any = None,
) -> tuple[DesignResult | BatchDesignResult, list[dict[str, float]], TargetPrecision | None]:
    """One round's recommendation, with the target re-resolved at the new estimate."""
    resolved = None if target is None else target.resolve(experiment, est.parameters)
    precision = None if resolved is None else resolved.precision(est.fim)
    design: DesignResult | BatchDesignResult
    if experiments_per_round == 1 and not any(
        isinstance(c, BATCH_RULES) for c in constraints or ()
    ):
        design = optimal_experiment(
            experiment,
            est.parameters,
            design_bounds,
            criterion=criterion,
            prior_fim=est.fim,
            target=resolved,
            constraints=constraints,
        )
        return design, [design.design], precision
    design = batch_optimal_experiment(
        experiment,
        est.parameters,
        design_bounds,
        n_experiments=experiments_per_round,
        criterion=criterion,
        strategy=batch_strategy,
        prior_fim=est.fim,
        target=resolved,
        constraints=constraints,
    )
    return design, list(design.designs), precision


def _should_stop(precision: TargetPrecision | None, stop_at_tolerance: bool) -> bool:
    if stop_at_tolerance and precision is not None and precision.met is None:
        # Without tolerances "precise enough" is undefined, and the loop would
        # silently run every round. Raised at the first round, before any
        # experiment is run.
        raise ValueError(
            "stop_at_tolerance needs a target with tolerances (e.g. "
            "Target.parameters(tolerances={'k': 0.05})); this target has none"
        )
    return bool(stop_at_tolerance and precision is not None and precision.met)


def sequential_doe(
    experiment: Experiment,
    initial_data: dict[str, Union[float, np.ndarray]] | None,
    initial_guess: dict[str, float],
    design_bounds: dict[str, tuple[float, float]],
    *,
    initial_runs: Sequence[Mapping[str, Any]] | None = None,
    n_rounds: int = 5,
    criterion: str = DesignCriterion.D_OPTIMAL,
    experiments_per_round: int = 1,
    batch_strategy: str = BatchStrategy.GREEDY,
    run_experiment: Callable[[dict[str, float]], dict[str, float]] | None = None,
    callback: Callable[[DoERound], None] | None = None,
    target: Target | None = None,
    stop_at_tolerance: bool = False,
    estimator_kwargs: Mapping[str, Any] | None = None,
    constraints: Sequence[Constraint] | None = None,
    failed_runs: Sequence[Mapping[str, Any]] | None = None,
    avoid_failures: float | None = 0.5,
) -> list[DoERound]:
    """Run the full sequential MBDoE loop.

    There are two ways to hand over the data. **Runs with conditions**
    (``initial_runs``, recommended whenever the model has design inputs): each
    run is a row holding its design-input values *and* its measured responses,
    every round refits one campaign (:func:`~discopt.doe.campaign_experiment`)
    over all runs so far, and ``run_experiment`` returns the responses of the
    run it was given, under the model's own response names (e.g. ``{"y": 3.2}``
    or ``{"A@2": 0.41, "A@5": 0.12}``). Nothing needs a fresh response key. The
    older **response-keyed** form (``initial_data``) is kept for models without
    design inputs; see the caveat under ``run_experiment``.

    Parameters
    ----------
    experiment : Experiment, ODEExperiment, or SymbolicModel
        The model of one run. A :class:`~discopt.doe.SymbolicModel` needs
        ``initial_runs``.
    initial_data : dict or None
        Response-keyed data for the first estimation. Pass ``None`` when
        giving ``initial_runs``.
    initial_guess : dict[str, float]
        Starting parameter estimates.
    design_bounds : dict[str, tuple[float, float]]
        Bounds on design variables.
    initial_runs : sequence of dict, optional
        Runs with conditions: each row gives every design input and the
        measured responses (missing or NaN responses are skipped).
    n_rounds : int, default 5
        Number of DoE rounds.
    criterion : str, default DesignCriterion.D_OPTIMAL
        Design criterion for optimization.
    experiments_per_round : int, default 1
        Number of experiments to design per round. When ``> 1``, the
        round calls :func:`batch_optimal_experiment` with ``batch_strategy``
        and ``run_experiment`` is invoked once per batch member.
    batch_strategy : str, default ``BatchStrategy.GREEDY``
        Batch strategy to use when ``experiments_per_round > 1``.
        Ignored otherwise.
    run_experiment : callable, optional
        Function ``f(design_dict) -> data_dict`` that runs an experiment
        at the given design conditions and returns observed data.
        If None, the loop returns after the first recommendation. A run that
        gives no result may return None, an empty dict or only NaN: it counts
        as failed (see ``avoid_failures``) and is left out of the data.

        .. important::
           The returned ``data_dict`` is merged into the cumulative data by
           response key and handed to :func:`~discopt.estimate.estimate_parameters`,
           which treats repeated values under one key as **replicate
           observations at the model's fixed conditions** -- the design values
           are *not* attached to the data. So if your model has design inputs
           and ``run_experiment`` returns the *same* response keys each round
           (e.g. always ``{"y": value}``), observations taken at *different*
           designed conditions are silently fitted as replicates at one
           condition, corrupting the estimates and every subsequent design.

           The correct pattern is a *stateful* ``Experiment`` whose
           ``create_model`` exposes a fresh response (and its design condition)
           per accumulated observation, with ``run_experiment`` appending a new
           observation under a new response key each round. See
           ``tests/test_discrimination_sequential.py`` for a worked example.
           When ``design_bounds`` is non-empty and a returned key already
           exists, this function warns that replicate-confusion may be
           occurring.
    callback : callable, optional
        Called with each ``DoERound`` after it completes.
    target : Target, optional
        Design every round for the precision of these targets (see
        :class:`~discopt.doe.Target`). It is re-resolved at each round's
        estimate, since output and function targets move with the parameters,
        and each round records ``target_precision``.
    stop_at_tolerance : bool, default False
        With a target that has tolerances: stop as soon as every target's
        standard error is within its tolerance, without running that round's
        recommendation (the round is marked ``stopped``). The budget
        ``n_rounds`` still caps the loop.
    estimator_kwargs : mapping, optional
        Extra keyword arguments for every round's fit, e.g.
        ``{"solver_options": {"pounce_options": {"hessian_approximation":
        "limited-memory"}}}``. ``initial_guess`` is set by the loop and may not
        appear.
    constraints : a constraint or a list of them, optional
        Every recommended run satisfies these; see :func:`optimal_experiment`.
        The runs already made need not. Rules on a batch (:class:`HardToChange`,
        :class:`MaxChange`, ...) apply to each round's runs, which are then in the
        order to do them. With a hard-to-change factor, ``initial_runs`` may name
        their setup in a ``"setup"`` entry (else each counts as its own), every
        round starts new setups, and the refits let the runs of a setup share an
        error.
    failed_runs : sequence of dict, optional
        The conditions of runs made before the loop that gave no result.
    avoid_failures : float or None, default 0.5
        Once runs failed, the next ones need at least this estimated chance of
        success: :class:`AvoidFailures`, refitted each round to all runs so far. If
        no allowed run reaches it, only the settings next to the failed runs are
        left out, with a warning. None: failed runs do not change the designs.

    Returns
    -------
    list[DoERound]
        History of all rounds. Each round estimates parameters *before*
        collecting that round's data, so ``history[-1].estimation`` does not
        include the final round's ``data_collected``. Re-run
        :func:`~discopt.estimate.estimate_parameters` on the accumulated data
        (or start another loop) if you need the fully-updated estimate.
    """
    if experiments_per_round < 1:
        raise ValueError(f"experiments_per_round must be >= 1, got {experiments_per_round}")
    if stop_at_tolerance and target is None:
        raise ValueError("stop_at_tolerance needs a target with tolerances")
    if avoid_failures is not None and not 0 < avoid_failures < 1:
        raise ValueError(f"avoid_failures must be between 0 and 1 or None, got {avoid_failures}")
    failed = [dict(r) for r in failed_runs or ()]
    if any(not set(design_bounds) <= set(r) for r in failed):
        raise ValueError(f"every row of failed_runs needs a value for {list(design_bounds)}")
    opts = _validate_estimator_kwargs(estimator_kwargs, reserved=("initial_guess",))
    # Now, so that constraints no run can satisfy fail before the first fit. The
    # response limits wait for it: each round predicts at its own estimates.
    constraints = as_list(constraints)
    compile_constraints(
        [c for c in constraints if not isinstance(c, ResponseLimit)],
        design_bounds,
        n_runs=experiments_per_round,
        batch_rules=True,
    )
    if initial_runs is None and hard_to_change(constraints) is not None:
        raise ValueError(
            "a hard-to-change factor needs initial_runs: with initial_data the refits "
            "cannot tell which runs share a setup"
        )
    if initial_runs is not None:
        if initial_data:
            raise ValueError("pass either initial_data or initial_runs, not both")
        return _sequential_runs(
            experiment,
            list(initial_runs),
            initial_guess,
            design_bounds,
            n_rounds=n_rounds,
            criterion=criterion,
            experiments_per_round=experiments_per_round,
            batch_strategy=batch_strategy,
            run_experiment=run_experiment,
            callback=callback,
            target=target,
            stop_at_tolerance=stop_at_tolerance,
            estimator_kwargs=opts,
            constraints=constraints,
            failed=failed,
            avoid_failures=avoid_failures,
        )
    if initial_data is None:
        raise ValueError("initial_data is required unless initial_runs is given")

    history = []
    current_guess = dict(initial_guess)
    all_data = dict(initial_data)
    # The conditions behind initial_data are not known here, only those of the rounds.
    succeeded: list[dict[str, float]] = []

    for round_idx in range(n_rounds):
        # Step 1: Estimate parameters from all data
        est = estimate_parameters(
            experiment,
            all_data,
            initial_guess=current_guess,
            **opts,
        )

        # Step 2: Design next experiment(s). est.fim is fit on *all*
        # accumulated data, so it is the cumulative prior for the next point.
        # (Summing est.fim across rounds would double-count earlier data,
        # since each round's est.fim already includes it.)
        design, round_designs, precision = _round_design(
            experiment,
            est,
            design_bounds,
            criterion=criterion,
            experiments_per_round=experiments_per_round,
            batch_strategy=batch_strategy,
            target=target,
            constraints=constraints_after_failures(
                constraints,
                succeeded,
                failed,
                design_bounds,
                avoid_failures,
                experiments_per_round,
            ),
        )
        stop = _should_stop(precision, stop_at_tolerance)

        # Step 3: Record round
        round_result = DoERound(
            round=round_idx,
            estimation=est,
            design=design,
            data_collected=None,
            target_precision=precision,
            stopped=stop,
        )

        # Step 4: Run experiment(s) if callback provided
        if run_experiment is not None and not stop:
            collected: dict[str, np.ndarray] = {}
            round_result.failed = []
            for d in round_designs:
                new_data = run_experiment(d)
                if not gave_result(new_data):
                    round_result.failed.append(dict(d))
                    continue
                succeeded.append(dict(d))
                for key, val in new_data.items():
                    arr = np.atleast_1d(val)
                    existing = collected.get(key)
                    if existing is None:
                        collected[key] = arr
                    else:
                        collected[key] = np.concatenate([existing, arr])

            failed += round_result.failed
            round_result.data_collected = dict(collected)

            # Merge round data into cumulative data
            for key, round_arr in collected.items():
                if key in all_data:
                    if design_bounds:
                        warnings.warn(
                            f"run_experiment returned response key {key!r} that "
                            "already has data, while design_bounds is non-empty. "
                            "estimate_parameters will fit these as replicates at "
                            "one fixed condition, ignoring the differing designed "
                            "conditions. Use a stateful Experiment that exposes a "
                            "fresh response key per observation (see the "
                            "sequential_doe docstring).",
                            stacklevel=2,
                        )
                    all_data[key] = np.concatenate([np.atleast_1d(all_data[key]), round_arr])
                else:
                    all_data[key] = round_arr

            current_guess = est.parameters

        history.append(round_result)

        if callback is not None:
            callback(round_result)

        # If no experiment runner, stop after first recommendation
        if run_experiment is None or stop:
            break

    return history


def _sequential_runs(
    model: Any,
    runs: list[Mapping[str, Any]],
    initial_guess: dict[str, float],
    design_bounds: dict[str, tuple[float, float]],
    *,
    n_rounds: int,
    criterion: str,
    experiments_per_round: int,
    batch_strategy: str,
    run_experiment: Callable[[dict[str, float]], dict[str, float]] | None,
    callback: Callable[[DoERound], None] | None,
    target: Target | None = None,
    stop_at_tolerance: bool = False,
    estimator_kwargs: Mapping[str, Any] | None = None,
    constraints: Any = None,
    failed: list[dict[str, Any]],
    avoid_failures: float | None,
) -> list[DoERound]:
    """The loop on runs-with-conditions: refit the campaign, design, run, repeat."""
    from discopt.doe.runs import campaign_experiment, symbolic_experiment
    from discopt.doe.symbolic import SymbolicModel

    design_model = (
        symbolic_experiment(model, input_bounds=design_bounds)
        if isinstance(model, SymbolicModel)
        else model
    )
    history: list[DoERound] = []
    current_guess = dict(initial_guess)
    all_runs = [dict(r) for r in runs]
    if not all_runs:
        raise ValueError("initial_runs is empty")
    responses = list(design_model.create_model(**initial_guess).response_names)
    # Runs of one setup share an error. Initial runs name theirs in "setup"; each
    # round then starts new setups.
    rule = hard_to_change(constraints)
    setups: list[Any] | None = None
    if rule is not None:
        named = "setup" not in design_bounds
        setups = [
            ("initial", r["setup"]) if named and r.get("setup") is not None else ("run", i)
            for i, r in enumerate(all_runs)
        ]

    for round_idx in range(n_rounds):
        campaign = campaign_experiment(
            model,
            all_runs,
            setups=setups,
            assumed_setup_ratio=1.0 if rule is None else rule.variance_ratio,
        )
        data = campaign.data_from_runs(all_runs)
        # Through the wrapper, so its options (n_starts, ...) work here as with initial_data.
        est = estimate_parameters(
            campaign, data, initial_guess=current_guess, **(estimator_kwargs or {})
        )
        design, round_designs, precision = _round_design(
            design_model,
            est,
            design_bounds,
            criterion=criterion,
            experiments_per_round=experiments_per_round,
            batch_strategy=batch_strategy,
            target=target,
            constraints=constraints_after_failures(
                constraints,
                all_runs,
                failed,
                design_bounds,
                avoid_failures,
                experiments_per_round,
            ),
        )
        stop = _should_stop(precision, stop_at_tolerance)

        round_result = DoERound(
            round=round_idx,
            estimation=est,
            design=design,
            data_collected=None,
            runs=[dict(r) for r in all_runs],
            target_precision=precision,
            stopped=stop,
        )
        if run_experiment is not None and not stop:
            collected: dict[str, np.ndarray] = {}
            planned = getattr(design, "setups", None) or range(len(round_designs))
            round_result.failed = []
            for d, s in zip(round_designs, planned):
                given = run_experiment(dict(d))
                if not gave_result(given, responses):
                    round_result.failed.append(dict(d))
                    continue
                measured = dict(given)
                if setups is not None:
                    setups.append((round_idx, s))
                all_runs.append({**d, **measured})
                for key, val in measured.items():
                    arr = np.atleast_1d(val)
                    collected[key] = (
                        arr if key not in collected else np.concatenate([collected[key], arr])
                    )
            failed += round_result.failed
            round_result.data_collected = collected
            current_guess = dict(est.parameters)
        history.append(round_result)
        if callback is not None:
            callback(round_result)
        if run_experiment is None or stop:
            break
    return history
