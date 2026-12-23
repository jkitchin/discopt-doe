"""discopt.doe.dynamic -- dynamic (ODE) experiments for model-based design.

Most kinetic, biological and process models are systems of ordinary
differential equations: a state trajectory ``x(t)`` from ``dx/dt = f(t, x; θ, u)``,
measured at a few sampling times. :func:`ode_experiment` turns such a model into
an ordinary :class:`~discopt.estimate.Experiment`, so everything in
:mod:`discopt.doe` that takes an experiment works on it unchanged:
:func:`~discopt.doe.compute_fim`, :func:`~discopt.doe.optimal_experiment` and
:func:`~discopt.doe.batch_optimal_experiment` (designing sampling times,
initial conditions and operating inputs), :func:`~discopt.doe.diagnose_identifiability`,
:func:`~discopt.doe.estimability_rank`, :func:`~discopt.doe.profile_likelihood`,
:func:`~discopt.doe.sequential_doe` and the discrimination tools.

How it works
------------
The ODE is integrated by a fixed-step scheme written in ``jax.numpy`` and
wrapped as a single opaque :func:`discopt.modeling.custom` node whose inputs
are the unknown parameters and the design inputs. The responses are therefore
*explicit, differentiable* functions of ``(θ, u, t_sample)``: exact
sensitivities ``∂y/∂θ`` come from autodiff through the integrator (no finite
differences, no sensitivity equations to write), and a sampling time can be a
continuous design variable because the step size is ``(t_j - t0) / n_steps``.

Three integrators are offered. Two are fixed-step schemes written here:
classical fourth-order Runge-Kutta (``"rk4"``, the default) and the implicit
trapezoidal rule (``"trapezoid"``, for stiff systems;
each step solves its implicit equation with a few Newton iterations, unrolled
so every autodiff mode works). The trapezoidal rule is A-stable, so it never
blows up, but it is not L-stable: a very fast mode is damped slowly and
oscillates in sign, so resolve it (or its equilibrium) with enough steps.
Neither scheme adapts its step: choose ``n_steps`` so the answer no longer
changes when you double it.

The third, ``"diffrax"`` (the optional ``discopt-doe[diffrax]`` extra), hands
the integration to `diffrax <https://docs.kidger.site/diffrax/>`_: an adaptive
solver with error control (``rtol``/``atol``), by default the L-stable implicit
``Kvaerno5`` for stiff systems or the explicit ``Tsit5``/``Dopri5``/``Dopri8``.
All sampling times come from one solve that steps exactly onto each of them
(``SaveAt(ts=...)`` with ``step_ts``), so a saved state is error-controlled
and a sampling time stays a differentiable design variable; ``breakpoints``
become the step controller's ``jump_ts``. It
differentiates through the solver with ``DirectAdjoint``, which supports
forward and reverse mode and their compositions (the FIM uses reverse mode,
the fit forward mode, a design solve may need second derivatives); its memory
grows with ``max_steps``. A solve that fails (``max_steps`` reached, a step
size collapsing) gives NaN responses and NaN sensitivities rather than
raising, which the FIM and :meth:`ODEExperiment.check_accuracy` report as
non-finite.

A collocation transcription (:mod:`discopt.dae`) is *not* used here on purpose:
there the trajectory is a set of equality-constrained variables, so every FIM
evaluation needs a solve and an implicit-function-theorem correction (which
:func:`~discopt.doe.compute_fim` applies), where this module needs one compiled
Jacobian evaluation.

Example
-------
>>> exp = ode_experiment(
...     lambda t, x, p, u: {"A": -p["k"] * x["A"]},
...     states={"A": 1.0},
...     parameters={"k": (0.5, 1e-6, 10.0)},
...     measured=["A"],
...     sample_times=["t1"],
...     design_inputs={"t1": (0.05, 10.0)},
...     measurement_error=0.01,
... )
>>> r = compute_fim(exp, {"k": 0.5}, {"t1": 2.0})  # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from discopt.estimate import EstimationResult, Experiment, ExperimentModel

__all__ = ["ODEExperiment", "ode_experiment"]

_METHODS = ("rk4", "trapezoid", "diffrax")
_DIFFRAX_SOLVERS = ("kvaerno5", "kvaerno4", "kvaerno3", "tsit5", "dopri5", "dopri8")


def _jax():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    return jax, jnp


def _diffrax():
    """The diffrax module, or an ImportError that says how to install it."""
    _jax()  # x64 on before diffrax builds any solver constants
    try:
        import diffrax
    except ImportError as e:  # pragma: no cover - exercised only without diffrax
        raise ImportError(
            "method='diffrax' needs the optional diffrax package: "
            "pip install 'discopt-doe[diffrax]'"
        ) from e
    return diffrax


@dataclass
class ODEExperiment(Experiment):
    """An ODE model measured at sampling times, usable anywhere an Experiment is.

    Build one with :func:`ode_experiment`. Besides :meth:`create_model` (the
    :class:`~discopt.estimate.Experiment` interface) it offers:

    * :meth:`predict` and :meth:`simulate` for evaluating the model directly;
    * :meth:`jacobian` and :meth:`fim`, the sensitivity matrix and Fisher
      information from a compiled Jacobian (a fraction of a millisecond per
      call after the first), for custom design searches;
    * :meth:`check_accuracy`, which compares ``n_steps`` against twice as many
      (for ``method="diffrax"``: ``rtol``/``atol`` against 100x tighter);
    * :meth:`estimate`, a least-squares fit with the exact autodiff Jacobian
      that the discopt-doe loops use in place of the NLP-based estimator.

    Attributes
    ----------
    response_names : list of str
        One response per (sampling time, measured quantity), named
        ``"<measured>@<time>"``, e.g. ``"A@2"`` for a fixed time or ``"A@t1"``
        for a sampling time that is the design input ``t1``.
    response_times : dict
        Response name -> the sampling time (a float, or a design-input name).
    """

    rhs: Callable
    state_names: tuple[str, ...]
    initial: dict[str, float | str]
    parameter_specs: dict[str, tuple[float, float, float]]
    measured: dict[str, Callable | str]
    sample_times: tuple[float | str, ...]
    design_bounds: dict[str, tuple[float, float]]
    sigma: dict[str, float]
    n_steps: int = 50
    method: str = "rk4"
    t0: float = 0.0
    name: str = "ode"
    breakpoints: tuple[float, ...] = ()
    solver: str = "kvaerno5"
    rtol: float = 1e-8
    atol: float = 1e-10
    max_steps: int = 4096
    response_names: list[str] = field(init=False)
    response_times: dict[str, float | str] = field(init=False)

    def __post_init__(self) -> None:
        names, times = [], {}
        # Short labels ("A@2", not "A@2.0"); a time whose short label it shares
        # with a *different* time (100000.0 and 100000.4 both print as 1e+05
        # under %g) gets its full repr, so distinct times always get distinct
        # names and only genuine duplicates are refused.
        short: dict[str, set[float]] = {}
        for t in self.sample_times:
            if not isinstance(t, str):
                short.setdefault(f"{float(t):g}", set()).add(float(t))
        for t in self.sample_times:
            if isinstance(t, str):
                label = t
            else:
                label = f"{float(t):g}"
                if len(short[label]) > 1:
                    label = repr(float(t))
            for m in self.measured:
                rn = f"{m}@{label}"
                if rn in times:
                    raise ValueError(
                        f"duplicate response {rn!r}: sampling time {t!r} is listed more "
                        "than once (sampling times must be distinct)"
                    )
                names.append(rn)
                times[rn] = t
        self.response_names = names
        self.response_times = times

    # ------------------------------------------------------------------
    # The integrator
    # ------------------------------------------------------------------

    @property
    def parameter_names(self) -> list[str]:
        return list(self.parameter_specs)

    @property
    def design_names(self) -> list[str]:
        return list(self.design_bounds)

    def _as_dict(self, names: Sequence[str], values: Sequence) -> dict[str, Any]:
        return dict(zip(names, values))

    def _rhs_vec(self, t, x, p: dict, u: dict):
        _, jnp = _jax()
        xs = self._as_dict(self.state_names, [x[i] for i in range(len(self.state_names))])
        out = self.rhs(t, xs, p, u)
        if isinstance(out, Mapping):
            missing = [s for s in self.state_names if s not in out]
            if missing:
                raise ValueError(f"rhs did not return derivatives for states {missing}")
            return jnp.stack([jnp.asarray(out[s], dtype=float) for s in self.state_names])
        return jnp.stack([jnp.asarray(v, dtype=float) for v in out])

    def _integrate(self, x0, t_end, p: dict, u: dict):
        """State at ``t_end`` from ``x0`` at ``t0``.

        ``n_steps`` fixed steps, per segment when there are ``breakpoints``:
        the interval is split at every breakpoint so no step straddles a jump
        in the right-hand side (a piecewise-constant temperature or feed),
        which would cut RK4 to first order. Segments past ``t_end`` have zero
        length and are no-ops, so ``t_end`` may be a traced design input. All
        segments run in one ``lax.scan`` over precomputed step times, so the
        integrator compiles once however many breakpoints there are.
        """
        jax, jnp = _jax()
        n = int(self.n_steps)
        t_end = jnp.asarray(t_end, dtype=float)
        t0 = jnp.asarray(self.t0, dtype=float)
        clamp = bool(self.breakpoints)
        edges = jnp.stack(
            [t0] + [jnp.clip(float(b), self.t0, t_end) for b in self.breakpoints] + [t_end]
        )
        lo, hi = edges[:-1], edges[1:]  # one row per segment
        h_seg = (hi - lo) / n
        k = jnp.arange(n, dtype=float)
        # Per step: its start time, size, and the segment it belongs to.
        t_steps = (lo[:, None] + k[None, :] * h_seg[:, None]).ravel()
        h_steps = jnp.repeat(h_seg, n)
        lo_steps, hi_steps = jnp.repeat(lo, n), jnp.repeat(hi, n)

        def rhs(t, x, a, b):
            if clamp:
                # Evaluate strictly inside the segment: at a breakpoint a
                # piecewise input is ambiguous (which piece owns the jump is
                # the model's convention), and either answer would put the
                # neighbouring piece into this segment.
                eps = 1e-12 * jnp.maximum(b - a, 1e-300)
                t = jnp.clip(t, a + eps, b - eps)
            return self._rhs_vec(t, x, p, u)

        if self.method == "rk4":

            def step(x, inp):
                t, h, a, b = inp
                k1 = rhs(t, x, a, b)
                k2 = rhs(t + h / 2, x + h / 2 * k1, a, b)
                k3 = rhs(t + h / 2, x + h / 2 * k2, a, b)
                k4 = rhs(t + h, x + h * k3, a, b)
                return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), None

        else:  # implicit trapezoid, Newton iterations unrolled (all AD modes work)

            def step(x, inp):
                t, h, a, b = inp
                fx = rhs(t, x, a, b)
                y = x + h * fx  # explicit Euler predictor
                for _it in range(4):
                    g = y - x - h / 2 * (fx + rhs(t + h, y, a, b))
                    jac = jnp.eye(x.size) - h / 2 * jax.jacfwd(lambda z: rhs(t + h, z, a, b))(y)
                    y = y - jnp.linalg.solve(jac, g)
                return y, None

        x_end, _ = jax.lax.scan(step, x0, (t_steps, h_steps, lo_steps, hi_steps))
        return x_end

    def _states_at(self, x0, ts, p: dict, u: dict):
        """States at each time in ``ts`` (shape ``(len(ts), n_states)``), from ``x0`` at ``t0``.

        The fixed-step methods integrate from ``t0`` to every time separately
        (batched); ``"diffrax"`` does one adaptive solve and saves at all of
        them. ``ts`` may be traced (designed sampling times) and in any order.
        """
        jax, jnp = _jax()
        ts = jnp.asarray(ts, dtype=float)
        if self.method != "diffrax":
            return jax.vmap(lambda te: self._integrate(x0, te, p, u))(ts)
        return self._diffrax_states(x0, ts, p, u)

    def _diffrax_states(self, x0, ts, p: dict, u: dict):
        jax, jnp = _jax()
        dfx = _diffrax()
        # SaveAt needs non-decreasing times; designed sampling times can come in
        # any order, so sort and undo the sort (both are differentiable gathers).
        order = jnp.argsort(ts)
        ts_sorted = ts[order]
        t1 = ts_sorted[-1]
        rtol, atol = float(self.rtol), float(self.atol)
        if self.solver.startswith("kvaerno"):
            import optimistix as optx  # a diffrax dependency

            # The default Newton (chord) tolerance follows the step controller's;
            # at tight rtol the stage equations then fail to converge, every step
            # is rejected and the solve runs out of max_steps (seen at rtol=1e-8
            # on a smooth Arrhenius decay, with or without jumps). 1000x tighter
            # converges in the same few iterations.
            solver = getattr(dfx, self.solver.capitalize())(
                root_finder=optx.Chord(rtol=rtol * 1e-3, atol=atol * 1e-3)
            )
        else:
            solver = getattr(dfx, self.solver.capitalize())()
        # step_ts: land a step exactly on every sampling time, so a saved state
        # is a solver step (error-controlled) rather than a dense-output
        # interpolation, which the controller does not check (~30x rtol off).
        # It also keeps Kvaerno5 from stalling after a jump_ts at tight rtol.
        controller = dfx.ClipStepSizeController(
            dfx.PIDController(rtol=rtol, atol=atol),
            step_ts=ts_sorted,
            jump_ts=jnp.asarray(self.breakpoints, dtype=float) if self.breakpoints else None,
        )
        sol = dfx.diffeqsolve(
            dfx.ODETerm(lambda t, x, args: self._rhs_vec(t, x, p, u)),
            solver,
            t0=float(self.t0),
            t1=t1,
            dt0=None,
            y0=x0,
            saveat=dfx.SaveAt(ts=ts_sorted),
            stepsize_controller=controller,
            adjoint=dfx.DirectAdjoint(),
            max_steps=int(self.max_steps),
            throw=False,
        )
        # A failed solve must poison the derivatives too, in both AD modes, or
        # the FIM is silently zero. jnp.where(ok, ys, nan) masks the gradient;
        # multiplying ys by NaN fixes forward mode only, because in reverse mode
        # the unsaved part of diffrax's output buffer has no path back to the
        # inputs and the NaN cotangent is dropped. So also add NaN times a sum
        # of every input: zero (with zero derivative) when the solve succeeds,
        # NaN with NaN derivatives when it fails.
        ok = sol.result == dfx.RESULTS.successful
        inputs = sum(jnp.sum(jnp.asarray(v)) for v in (x0, ts, *p.values(), *u.values()))
        ys = sol.ys * jnp.where(ok, 1.0, jnp.nan) + jnp.where(ok, 0.0, jnp.nan) * inputs
        return ys[jnp.argsort(order)]

    def _measure(self, x, p: dict, u: dict):
        _, jnp = _jax()
        xs = self._as_dict(self.state_names, [x[i] for i in range(len(self.state_names))])
        vals = []
        for m, spec in self.measured.items():
            vals.append(xs[spec] if isinstance(spec, str) else spec(xs, p, u))
        return jnp.stack([jnp.asarray(v, dtype=float) for v in vals])

    def _initial_state(self, p: Mapping, u: Mapping):
        """Initial state vector; a string names an unknown parameter or a design input."""
        _, jnp = _jax()
        return jnp.stack(
            [
                jnp.asarray((p[v] if v in p else u[v]) if isinstance(v, str) else v, dtype=float)
                for v in (self.initial[s] for s in self.state_names)
            ]
        )

    def _response_fn(self, *args):
        """All responses, ordered as :attr:`response_names`, from (θ..., u...)."""
        _, jnp = _jax()
        k = len(self.parameter_specs)
        p = self._as_dict(self.parameter_names, args[:k])
        u = self._as_dict(self.design_names, args[k:])
        x0 = self._initial_state(p, u)
        jax, _ = _jax()
        t_ends = jnp.stack(
            [jnp.asarray(u[t] if isinstance(t, str) else t, dtype=float) for t in self.sample_times]
        )
        # Fixed-step methods: one integrator traced once and batched over the
        # end times, each response integrating from t0 with its own step
        # (t_j - t0) / n_steps. diffrax: one adaptive solve saved at all times.
        states = self._states_at(x0, t_ends, p, u)
        meas = jax.vmap(lambda x: self._measure(x, p, u))(states)
        return meas.reshape(-1)

    # ------------------------------------------------------------------
    # Experiment interface
    # ------------------------------------------------------------------

    def create_model(self, **kwargs) -> ExperimentModel:
        import discopt.modeling as dm

        m = dm.Model(self.name)
        params = {
            n: m.continuous(n, lb=lb, ub=ub) for n, (_, lb, ub) in self.parameter_specs.items()
        }
        inputs = {n: m.continuous(n, lb=lb, ub=ub) for n, (lb, ub) in self.design_bounds.items()}
        node = dm.custom(self._response_fn, name=self.name)(*params.values(), *inputs.values())
        responses = {rn: node[i] for i, rn in enumerate(self.response_names)}
        err = {rn: self.sigma[rn.split("@")[0]] for rn in self.response_names}
        return ExperimentModel(
            model=m,
            unknown_parameters=params,
            design_inputs=inputs,
            responses=responses,
            measurement_error=err,
        )

    # ------------------------------------------------------------------
    # Direct evaluation
    # ------------------------------------------------------------------

    def _args(self, theta: Mapping[str, float], design: Mapping[str, float] | None):
        design = dict(design or {})
        missing = [n for n in self.design_names if n not in design]
        if missing:
            raise ValueError(f"design values missing for {missing}")
        unknown = [n for n in design if n not in self.design_bounds]
        if unknown:
            raise ValueError(
                f"unknown design input(s) {unknown}; design inputs are {self.design_names}"
            )
        missing_p = [n for n in self.parameter_names if n not in theta]
        if missing_p:
            raise ValueError(f"parameter values missing for {missing_p}")
        return [float(theta[n]) for n in self.parameter_names] + [
            float(design[n]) for n in self.design_names
        ]

    def _compiled(self):
        """``(responses, jacobian)`` jitted over ``(theta_vector, design_vector)``.

        Compiled once per experiment state and reused; editing the experiment
        (e.g. ``n_steps``) triggers a recompile.
        """
        from discopt.doe.fim import _experiment_fingerprint

        jax, jnp = _jax()
        key = _experiment_fingerprint(self)
        store = self.__dict__.setdefault("_ode_compiled", {})
        if key is None or key not in store:  # None: state not fingerprintable
            store.clear()

            def resp(theta_vec, u_vec):
                return self._response_fn(*theta_vec, *u_vec)

            store[key] = (jax.jit(resp), jax.jit(jax.jacfwd(resp, argnums=0)))
        return store[key]

    @property
    def path_names(self) -> list[str]:
        """What :meth:`path` follows along a run: the measured quantities and the states."""
        return list(dict.fromkeys([*self.measured, *self.state_names]))

    def path(
        self, theta: Mapping[str, float], design: Mapping[str, float], n_times: int = 101
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        """One run from its start to its last sampling time.

        Returns the ``n_times`` equally spaced times, and per name in
        :attr:`path_names` the values at them and their sensitivities to the
        parameters, ``(n_times, n_parameters)``.
        """
        from discopt.doe.fim import _experiment_fingerprint

        jax, jnp = _jax()
        key = (_experiment_fingerprint(self), int(n_times))
        store = self.__dict__.setdefault("_ode_paths", {})
        if key not in store:
            store.clear()
            states = [n for n in self.state_names if n not in self.measured]

            def values(theta_vec, u_vec):
                p = self._as_dict(self.parameter_names, theta_vec)
                u = self._as_dict(self.design_names, u_vec)
                ends = jnp.stack(
                    [
                        jnp.asarray(u[t] if isinstance(t, str) else t, dtype=float)
                        for t in self.sample_times
                    ]
                )
                t0 = jnp.asarray(self.t0, dtype=float)
                ts = t0 + (jnp.max(ends) - t0) * jnp.linspace(0.0, 1.0, int(n_times))
                x0 = self._initial_state(p, u)
                # The start is known; a solver need not cope with a step of zero.
                xs = jnp.concatenate([x0[None], self._states_at(x0, ts[1:], p, u)])
                measured = jax.vmap(lambda x: self._measure(x, p, u))(xs)
                others = xs[:, jnp.asarray([self.state_names.index(n) for n in states], dtype=int)]
                return jnp.concatenate([measured, others], axis=1), ts

            store[key] = (
                [*self.measured, *states],
                jax.jit(values),
                jax.jit(jax.jacfwd(lambda t, u: values(t, u)[0], argnums=0)),
            )
        names, run, slope = store[key]
        vectors = self._vectors(theta, design)
        y, ts = run(*vectors)
        y, J = np.asarray(y, dtype=float), np.asarray(slope(*vectors), dtype=float)
        return (
            np.asarray(ts, dtype=float),
            {n: y[:, i] for i, n in enumerate(names)},
            {n: J[:, i] for i, n in enumerate(names)},
        )

    def _vectors(self, theta, design):
        _, jnp = _jax()
        args = self._args(theta, design)
        k = len(self.parameter_specs)
        return jnp.asarray(args[:k], dtype=float), jnp.asarray(args[k:], dtype=float)

    @property
    def response_function(self):
        """The traceable response map ``f(θ_1, ..., θ_k, u_1, ..., u_m) -> y``.

        Pure ``jax.numpy``, so it can be composed, jitted or differentiated
        inside other JAX code (for example a campaign of several runs). Arguments
        are scalars in :attr:`parameter_names` then :attr:`design_names` order;
        the result is ordered as :attr:`response_names`. For one-off evaluations
        use :meth:`predict`, :meth:`jacobian` or :meth:`fim`, which are compiled.
        """
        return self._response_fn

    def predict(
        self, theta: Mapping[str, float], design: Mapping[str, float] | None = None
    ) -> dict[str, float]:
        """Model responses at parameters ``theta`` and design ``design``."""
        resp, _ = self._compiled()
        y = np.asarray(resp(*self._vectors(theta, design)))
        return dict(zip(self.response_names, map(float, y)))

    def jacobian(
        self, theta: Mapping[str, float], design: Mapping[str, float] | None = None
    ) -> np.ndarray:
        """Sensitivity matrix ``∂y/∂θ``: rows :attr:`response_names`, columns parameters.

        Uses a Jacobian compiled once per experiment, so repeated calls at new
        parameter values or designs cost a compiled evaluation. Every design
        input must be given.
        """
        _, jac = self._compiled()
        return np.asarray(jac(*self._vectors(theta, design)))

    def _jacobian_and_design_derivative(
        self, theta: Mapping[str, float], design: Mapping[str, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(∂y/∂θ, ∂²y/∂u∂θ)``, the latter indexed design input first.

        Lets a design search follow an exact gradient. Kept here, not left to the
        generic FIM kernel, because that one integrates once per response:
        for a diffrax model with four responses it took 19 s to compile, and 40 ms
        to run, what a single solve does in 2 s and 3 ms.
        """
        from discopt.doe.fim import _experiment_fingerprint, _jacobian_with_tangents

        jax, jnp = _jax()
        key = _experiment_fingerprint(self)
        store = self.__dict__.setdefault("_ode_design_compiled", {})
        if key is None or key not in store:  # None: state not fingerprintable
            store.clear()

            def jac(u_vec, theta_vec):
                return jax.jacfwd(lambda th: self._response_fn(*th, *u_vec))(theta_vec)

            store[key] = _jacobian_with_tangents(jac)
        th, u = self._vectors(theta, design)
        J, dJ = store[key](u, jnp.eye(len(u)), th)
        return np.asarray(J), np.asarray(dJ)

    def fim(
        self,
        theta: Mapping[str, float],
        design: Mapping[str, float] | None = None,
        *,
        prior_fim: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fisher information ``Jᵀ Σ⁻¹ J`` (plus ``prior_fim``), parameters in order.

        Identical to ``compute_fim(self, theta, design).fim``, from the same
        compiled Jacobian as :meth:`jacobian`. Sum it over independent runs for
        a batch, which makes custom design searches (robust criteria, joint
        searches over many runs) fast.
        """
        J = self.jacobian(theta, design)
        w = np.array([1.0 / self.sigma[rn.split("@")[0]] ** 2 for rn in self.response_names])
        F = J.T @ (w[:, None] * J)
        return F + prior_fim if prior_fim is not None else F

    def check_accuracy(
        self,
        theta: Mapping[str, float],
        design: Mapping[str, float] | None = None,
        *,
        rtol: float = 1e-3,
        warn: bool = True,
    ) -> float:
        """Largest change in the responses and sensitivities on a finer integration.

        A fixed-step integrator is only as accurate as its step. This recomputes
        the responses and the Jacobian with ``2 * n_steps`` and returns the
        largest change relative to the largest magnitude of each. When it
        exceeds ``rtol`` (and ``warn``), a warning suggests more steps; a fast
        mode (a large rate constant, a stiff system) is the usual cause. For
        ``method="diffrax"`` the finer integration uses the solver tolerances
        divided by 100 instead (the ``rtol`` argument here is the acceptance
        threshold, not the solver's). The advice matches the failure: a finite
        but unconverged diffrax result suggests tighter ``rtol``/``atol``; a solve
        that failed (NaN/inf, almost always ``max_steps`` exhausted) suggests a
        larger ``max_steps``, or a stiff solver (``"kvaerno5"``) in place of an
        explicit one.
        """
        import dataclasses
        import warnings

        if self.method == "diffrax":
            fine = dataclasses.replace(
                self, rtol=float(self.rtol) / 100, atol=float(self.atol) / 100
            )
            advice = "tighten the solver rtol/atol"
        else:
            fine = dataclasses.replace(self, n_steps=2 * int(self.n_steps))
            advice = (
                "increase n_steps; for a stiff system use method='diffrax' "
                "(pip install discopt-doe[diffrax]) or method='trapezoid'"
            )
        change = 0.0
        nonfinite = None  # "coarse" or "fine" when that integration gave inf/nan
        for coarse_val, fine_val in (
            (
                np.array(list(self.predict(theta, design).values())),
                np.array(list(fine.predict(theta, design).values())),
            ),
            (self.jacobian(theta, design), fine.jacobian(theta, design)),
        ):
            if not (np.all(np.isfinite(coarse_val)) and np.all(np.isfinite(fine_val))):
                # An integration that blew up (explicit RK4 on a stiff system)
                # gives inf/nan; every comparison with nan is False, so without
                # this the check passed silently on exactly the worst case.
                change = float("inf")
                nonfinite = "coarse" if not np.all(np.isfinite(coarse_val)) else "fine"
                break
            scale = max(float(np.max(np.abs(fine_val))), 1e-300)
            change = max(change, float(np.max(np.abs(coarse_val - fine_val))) / scale)
        if self.method == "diffrax" and nonfinite is not None:
            # A diffrax solve that fails returns NaN, almost always because it
            # ran out of max_steps; tighter tolerances would only make it worse.
            which = "the solve" if nonfinite == "coarse" else "the 100x-tighter verification solve"
            advice = (
                f"{which} failed (non-finite responses or sensitivities), usually "
                f"because it ran out of max_steps={self.max_steps}: raise max_steps"
            )
            if not self.solver.startswith("kvaerno"):
                advice += (
                    f", or use a stiff solver such as solver='kvaerno5' (the explicit "
                    f"{self.solver!r} needs very small steps on a stiff system)"
                )
        if warn and change > rtol:
            what = (
                f"rtol={self.rtol:g}/atol={self.atol:g}"
                if self.method == "diffrax"
                else f"n_steps={self.n_steps}"
            )
            warnings.warn(
                f"{what} is not converged: a finer integration changes the responses "
                f"or sensitivities by {change:.2g} (relative), above rtol={rtol:g}. "
                f"Advice: {advice}.",
                UserWarning,
                stacklevel=2,
            )
        return change

    def simulate(
        self,
        theta: Mapping[str, float],
        design: Mapping[str, float] | None = None,
        times: Sequence[float] | None = None,
    ) -> dict[str, np.ndarray]:
        """State trajectories on a time grid (for plotting): ``{"t": ..., state: ...}``.

        Only the design inputs the trajectory actually uses must be given: a
        designed initial state, an input the ``rhs`` reads, and (when ``times``
        is omitted, so the grid runs to the last sampling time) the sampling-time
        inputs. A missing one raises a clear error naming it.
        """
        _, jnp = _jax()
        missing_p = [n for n in self.parameter_names if n not in theta]
        if missing_p:
            raise ValueError(f"parameter values missing for {missing_p}")
        given = dict(design or {})
        unknown = [n for n in given if n not in self.design_bounds]
        if unknown:
            raise ValueError(
                f"unknown design input(s) {unknown}; design inputs are {self.design_names}"
            )
        p = {n: float(theta[n]) for n in self.parameter_names}
        u = _NeededInputs({n: float(v) for n, v in given.items()})
        if times is None:
            needed = [t for t in self.sample_times if isinstance(t, str) and t not in u]
            if needed:
                raise ValueError(
                    f"pass times=..., or values for the sampling-time input(s) {needed} "
                    "(the default grid runs to the last sampling time)"
                )
            t_max = max(float(u[t]) if isinstance(t, str) else float(t) for t in self.sample_times)
            times = np.linspace(self.t0, t_max, 101)
        x0 = self._initial_state(p, u)
        times = np.asarray(times, dtype=float)
        if self.method == "diffrax":
            xs = np.array(self._states_at(x0, np.maximum(times, self.t0), p, u))
            xs[times <= self.t0] = np.asarray(x0)
            out = {"t": times}
            out.update({s: xs[:, i] for i, s in enumerate(self.state_names)})
            return out
        xs = np.array(
            [
                np.asarray(self._integrate(x0, float(t), p, u)) if t > self.t0 else np.asarray(x0)
                for t in times
            ]
        )
        out = {"t": np.asarray(times, dtype=float)}
        out.update({s: xs[:, i] for i, s in enumerate(self.state_names)})
        return out

    # ------------------------------------------------------------------
    # Estimation
    # ------------------------------------------------------------------

    def estimate(
        self,
        data: Mapping[str, float | Sequence[float]],
        *,
        initial_guess: Mapping[str, float] | None = None,
        fixed_parameters: Mapping[str, float] | None = None,
        solver_options: Mapping[str, Any] | None = None,
        design: Mapping[str, float] | None = None,
    ) -> EstimationResult:
        """Weighted least-squares fit, returning a :class:`~discopt.estimate.EstimationResult`.

        Same contract as :func:`discopt.estimate.estimate_parameters`: ``data``
        maps response names to a value or an array of replicates, the returned
        ``objective`` is the deviance ``Σ ((y - ŷ)/σ)²``, and ``fim`` /
        ``covariance`` are at the estimate. Sampling times or inputs that are
        design inputs must be given in ``design``. The solve is
        ``scipy.optimize.least_squares`` with the exact autodiff Jacobian.
        """
        from scipy.optimize import least_squares

        jax, jnp = _jax()
        if self.design_names and not design:
            raise ValueError(
                f"this experiment has design inputs {self.design_names}; pass design=... "
                "with the conditions the data were measured at"
            )
        unknown = [k for k in data if k not in self.response_names]
        if unknown:
            raise ValueError(f"data keys {unknown} are not responses {self.response_names}")
        fixed = {k: float(v) for k, v in (fixed_parameters or {}).items()}
        for k in fixed:
            if k not in self.parameter_specs:
                raise KeyError(f"{k!r} is not an unknown parameter ({self.parameter_names})")
        free = [n for n in self.parameter_names if n not in fixed]
        guess = {n: float(spec[0]) for n, spec in self.parameter_specs.items()}
        guess.update({k: float(v) for k, v in (initial_guess or {}).items() if k in guess})
        guess.update(fixed)
        u = [float((design or {})[n]) for n in self.design_names]

        idx, obs, wts = [], [], []
        for i, rn in enumerate(self.response_names):
            if rn not in data:
                continue
            for v in np.atleast_1d(np.asarray(data[rn], dtype=float)).ravel():
                idx.append(i)
                obs.append(v)
                wts.append(1.0 / self.sigma[rn.split("@")[0]])
        if not idx:
            raise ValueError("No data matched any response names")
        idx_a, obs_a, w_a = jnp.asarray(idx), jnp.asarray(obs), jnp.asarray(wts)

        def full_theta(z):
            it = iter(z)
            return [next(it) if n in free else jnp.asarray(fixed[n]) for n in self.parameter_names]

        def resid(z):
            y = self._response_fn(*full_theta(z), *u)
            return (y[idx_a] - obs_a) * w_a

        res_j = jax.jit(resid)
        jac_j = jax.jit(jax.jacfwd(resid))
        lo = np.array([self.parameter_specs[n][1] for n in free], dtype=float)
        hi = np.array([self.parameter_specs[n][2] for n in free], dtype=float)
        z0 = np.clip(np.array([guess[n] for n in free], dtype=float), lo, hi)
        if free:
            sol = least_squares(
                lambda z: np.asarray(res_j(jnp.asarray(z))),
                z0,
                jac=lambda z: np.asarray(jac_j(jnp.asarray(z))),
                bounds=(lo, hi),
                x_scale="jac",
                **dict(solver_options or {}),
            )
            z_hat, success, message = sol.x, bool(sol.success), str(sol.message)
            active_mask = sol.active_mask
        else:
            z_hat, success, message = np.array([]), True, "all parameters fixed"
            active_mask = None

        theta_hat = {n: float(v) for n, v in zip(free, z_hat)} | fixed
        theta_hat = {n: theta_hat[n] for n in self.parameter_names}
        r = np.asarray(res_j(jnp.asarray(z_hat)))

        # FIM over all parameters at the estimate (as the base estimator does).
        def all_resid(t_all):
            y = self._response_fn(*t_all, *u)
            return y[idx_a] * w_a

        J = np.asarray(
            jax.jacfwd(lambda t: all_resid(list(t)))(
                jnp.asarray([theta_hat[n] for n in self.parameter_names])
            )
        )
        fim = J.T @ J
        # As the base estimator: only free parameters (not fixed, not on a bound)
        # are estimated, so only their FIM block is inverted (pinv if singular).
        from discopt.doe._estimation import free_covariance, least_squares_active_bounds

        active = least_squares_active_bounds(self.parameter_names, free, fixed, active_mask)
        cov = free_covariance(fim, [n not in active for n in self.parameter_names])
        return EstimationResult(
            parameters=theta_hat,
            covariance=cov,
            fim=fim,
            objective=float(r @ r),
            solve_result=_FitStatus(success=success, message=message),
            parameter_names=list(self.parameter_names),
            n_observations=len(idx),
            active_bounds=active,
        )


class _NeededInputs(dict):
    """Design-input values that name the missing input when one is read."""

    def __missing__(self, key):
        raise ValueError(
            f"design input {key!r} is needed for this simulation (an initial state or "
            "the rhs uses it); pass it in design=..."
        )


@dataclass
class _FitStatus:
    """Minimal stand-in for ``SolveResult`` on an :meth:`ODEExperiment.estimate` fit."""

    success: bool
    message: str

    @property
    def status(self) -> str:
        """A local optimiser's verdict, in ``discopt.status`` vocabulary.

        This is a nonlinear least-squares fit, so even a converged result is a
        *local* one: it makes no claim about the global problem. discopt 0.9
        added terminal statuses for exactly that distinction, and since this
        class stands in for ``SolveResult`` a caller may reasonably put it
        through ``discopt.status.is_certified_status`` -- which must not answer
        True for a local fit. Use ``success`` and ``message`` for the precise
        outcome.
        """
        from discopt.status import LOCAL_LIMIT, LOCAL_OPTIMAL

        return LOCAL_OPTIMAL if self.success else LOCAL_LIMIT


def ode_experiment(
    rhs: Callable,
    *,
    states: Mapping[str, float | str],
    parameters: Mapping[str, float | tuple[float, float, float]],
    measured: Sequence[str] | Mapping[str, Callable | str],
    sample_times: Sequence[float | str],
    design_inputs: Mapping[str, tuple[float, float]] | None = None,
    measurement_error: float | Mapping[str, float] = 1.0,
    n_steps: int = 50,
    method: str = "rk4",
    t0: float = 0.0,
    name: str = "ode",
    breakpoints: Sequence[float] = (),
    solver: str = "kvaerno5",
    rtol: float = 1e-8,
    atol: float = 1e-10,
    max_steps: int = 4096,
) -> ODEExperiment:
    """Build an :class:`~discopt.estimate.Experiment` from an ODE model.

    Parameters
    ----------
    rhs : callable
        ``rhs(t, x, p, u) -> dict`` of time derivatives, one per state (or a
        sequence in state order). ``x``, ``p`` and ``u`` are dicts of states,
        parameters and design inputs. Write it with ``jax.numpy`` (or plain
        arithmetic) so it can be differentiated, e.g.
        ``lambda t, x, p, u: {"A": -p["k"] * jnp.exp(-p["E"] / u["T"]) * x["A"]}``.
    states : mapping name -> float or str
        Every state and its initial value. A string names a design input, so an
        initial concentration can be designed, or an unknown parameter, so an
        uncertain initial condition is estimated (and its sensitivity enters
        the FIM) like any rate constant.
    parameters : mapping name -> nominal or (nominal, lower, upper)
        The unknown parameters. Bounds default to ``(0, +inf)`` for a positive
        nominal and ``(-inf, +inf)`` otherwise; estimation respects them.
    measured : sequence of state names, or mapping name -> state name or callable
        What is measured. A callable ``g(x, p, u)`` gives a derived quantity
        (a sum of states, a conversion, a signal with a response factor).
    sample_times : sequence of float or str
        When each measurement is taken. A string names a design input, which
        makes that sampling time something to optimize. Times need not be
        sorted; each response is integrated from ``t0`` on its own.
    design_inputs : mapping name -> (lower, upper), optional
        Every design input with its bounds: sampling times, designed initial
        conditions, and operating conditions used in ``rhs`` (temperature,
        feed rate, ...).
    measurement_error : float or mapping measured name -> float
        Standard deviation of each measured quantity.
    n_steps : int, default 50
        Fixed steps from ``t0`` to each sampling time (``"rk4"`` and
        ``"trapezoid"`` only).
    method : {"rk4", "trapezoid", "diffrax"}
        Explicit Runge-Kutta 4, the A-stable implicit trapezoidal rule for
        stiff systems, or an adaptive diffrax solver with error control (needs
        ``pip install 'discopt-doe[diffrax]'``).
    t0 : float, default 0
        Start time of the experiment.
    name : str
        Model name.
    breakpoints : sequence of float, optional
        Times where the right-hand side jumps -- the switching times of a
        piecewise-constant temperature or feed profile. Integration is split
        there (``n_steps`` per segment), so no step straddles a jump. Without
        them RK4 drops to first order across each jump: for a 9-level
        temperature profile, 50 steps give a FIM ~3e-3 off, against 2e-8 with
        50 steps per segment. With ``method="diffrax"`` they are the step
        controller's ``jump_ts``: the solver steps exactly to each jump.
    solver : {"kvaerno5", "kvaerno4", "kvaerno3", "tsit5", "dopri5", "dopri8"}
        The diffrax solver (``method="diffrax"`` only). The Kvaerno methods are
        L-stable implicit (ESDIRK) methods for stiff systems; Tsit5, Dopri5 and
        Dopri8 are explicit and cheaper on non-stiff ones.
    rtol, atol : float, default 1e-8, 1e-10
        Relative and absolute error tolerances of the adaptive step
        (``method="diffrax"`` only). The error control acts on the states,
        not on their sensitivities, which come from differentiating the solver:
        expect the FIM to be roughly 10-100x less accurate than ``rtol`` (about
        3e-7 at the default on a smooth two-step reaction with Kvaerno5, and
        converging as ``rtol`` tightens). :meth:`ODEExperiment.check_accuracy`
        measures it.
    max_steps : int, default 4096
        Step budget of one diffrax solve; a solve that needs more returns NaN.
        Reverse-mode memory grows with it.

    Returns
    -------
    ODEExperiment
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if int(n_steps) < 1:
        raise ValueError("n_steps must be >= 1")
    if method == "diffrax":
        _diffrax()  # fail here, with install advice, not at the first evaluation
        if solver not in _DIFFRAX_SOLVERS:
            raise ValueError(f"solver must be one of {_DIFFRAX_SOLVERS}, got {solver!r}")
        for name, tol in (("rtol", rtol), ("atol", atol)):
            try:
                value = float(tol)
            except (TypeError, ValueError):
                value = float("nan")
            if isinstance(tol, bool) or not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a finite positive number, got {tol!r}")
        if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)):
            raise ValueError(f"max_steps must be an integer >= 1, got {max_steps!r}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be an integer >= 1, got {max_steps!r}")
    design = {k: (float(v[0]), float(v[1])) for k, v in (design_inputs or {}).items()}
    for k, (lo, hi) in design.items():
        if not hi > lo:
            raise ValueError(f"design input {k!r}: upper bound must exceed lower bound")
    if not states:
        raise ValueError("an ODE experiment needs at least one state")
    for s, v in states.items():
        if isinstance(v, str) and v not in design and v not in parameters:
            raise ValueError(
                f"initial value of {s!r} names {v!r}, which is neither a design input nor "
                "an unknown parameter"
            )
    if not sample_times:
        raise ValueError("give at least one sampling time")
    for t in sample_times:
        if isinstance(t, str):
            if t not in design:
                raise ValueError(f"sampling time {t!r} is not a design input")
            if design[t][0] <= t0:
                raise ValueError(f"sampling time {t!r} must be bounded above t0={t0}")
        elif float(t) <= t0:
            raise ValueError(f"sampling time {t} must be after t0={t0}")

    bps = tuple(sorted(float(b) for b in breakpoints))
    if any(b <= t0 for b in bps):
        raise ValueError(f"breakpoints must be after t0={t0}")
    if len(set(bps)) != len(bps):
        raise ValueError("breakpoints must be distinct")

    specs: dict[str, tuple[float, float, float]] = {}
    for n, v in parameters.items():
        if isinstance(v, (tuple, list)):
            nom, lo, hi = (float(x) for x in v)
        else:
            nom = float(v)
            lo, hi = (0.0, np.inf) if nom > 0 else (-np.inf, np.inf)
        if not lo <= nom <= hi:
            raise ValueError(f"parameter {n!r}: nominal {nom} outside bounds ({lo}, {hi})")
        specs[n] = (nom, lo, hi)
    overlap = set(specs) & set(design)
    if overlap:
        raise ValueError(f"names used as both parameter and design input: {sorted(overlap)}")

    meas: dict[str, Callable | str]
    if isinstance(measured, Mapping):
        meas = dict(measured)
    else:
        meas = {m: m for m in measured}
    for m, spec in meas.items():
        if isinstance(spec, str) and spec not in states:
            raise ValueError(f"measured {m!r} refers to unknown state {spec!r}")
    if isinstance(measurement_error, Mapping):
        sigma = {m: float(measurement_error[m]) for m in meas}
    else:
        sigma = {m: float(measurement_error) for m in meas}
    if any(s <= 0 for s in sigma.values()):
        raise ValueError("measurement_error must be positive")

    return ODEExperiment(
        rhs=rhs,
        state_names=tuple(states),
        initial=dict(states),
        parameter_specs=specs,
        measured=meas,
        sample_times=tuple(sample_times),
        design_bounds=design,
        sigma=sigma,
        n_steps=int(n_steps),
        method=method,
        t0=float(t0),
        name=name,
        breakpoints=bps,
        solver=solver,
        rtol=float(rtol),
        atol=float(atol),
        max_steps=int(max_steps),
    )
