"""The inferential core, cross-checked against independent implementations.

Rounds of adversarial review before this one went after the plumbing: the
workbook, the CLI, the plate layouts, the GUI. These are the numbers a
scientist acts on -- an ANOVA p-value, a confidence interval, a certificate
that a design is optimal -- where a wrong answer looks exactly like a right
one. Each test here recomputes the quantity a second way (statsmodels, a
closed form, a hand formula, or brute force over the design region) and
insists the two agree, rather than pinning whatever the package printed.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.doe import (
    DiscriminationCriterion,
    SymbolicModel,
    Target,
    anova_report,
    batch_optimal_experiment,
    certify_design,
    compute_fim,
    design_efficiencies,
    discriminate_design,
    evaluate_discrimination_criterion,
    level_means,
    profile_likelihood,
    robust_optimal_experiment,
)
from discopt.estimate import Experiment, ExperimentModel

SIGMA = 0.05


# ---------------------------------------------------------------------------
# Experiments used below
# ---------------------------------------------------------------------------


class Decay(Experiment):
    """y = A exp(-k t)."""

    def create_model(self, **kwargs):
        m = dm.Model("decay")
        a = m.continuous("A", lb=0.01, ub=100)
        k = m.continuous("k", lb=1e-3, ub=10)
        t = m.continuous("t", lb=0.0, ub=20)
        return ExperimentModel(
            m, {"A": a, "k": k}, {"t": t}, {"y": a * dm.exp(-k * t)}, {"y": SIGMA}
        )


class Quadratic(Experiment):
    def create_model(self, **kwargs):
        m = dm.Model("quad")
        b = {n: m.continuous(n, lb=-10, ub=10) for n in ("b0", "b1", "b2")}
        x = m.continuous("x", lb=-1, ub=1)
        return ExperimentModel(
            m, b, {"x": x}, {"y": b["b0"] + b["b1"] * x + b["b2"] * x * x}, {"y": 0.1}
        )


DB = {"t": (0.05, 10.0)}
DT = {"A": 2.0, "k": 0.5}
QB = {"x": (-1.0, 1.0)}
QUAD_PARAMS = {"b0": 1.0, "b1": 1.0, "b2": 1.0}


def _fim_sum(experiment, param_values, runs, prior=None):
    p = len(list(experiment.create_model().parameter_names))
    total = np.zeros((p, p)) if prior is None else np.array(prior, dtype=float)
    for run in runs:
        total = total + np.asarray(compute_fim(experiment, dict(param_values), dict(run)).fim)
    return total


# ---------------------------------------------------------------------------
# ANOVA against statsmodels
# ---------------------------------------------------------------------------


def _two_level(factors, reps, seed):
    rng = np.random.default_rng(seed)
    return [
        {**dict(zip(factors, combo)), "y": float(sum(combo) + rng.normal())}
        for combo in itertools.product([-1, 1], repeat=len(factors))
        for _ in range(reps)
    ]


@pytest.mark.parametrize(
    ("label", "rows", "factors", "interactions"),
    [
        ("2^2 x3", _two_level(["A", "B"], 3, 1), ["A", "B"], None),
        ("2^2 x3 + AB", _two_level(["A", "B"], 3, 2), ["A", "B"], [("A", "B")]),
        ("2^3 x2", _two_level(["A", "B", "Cf"], 2, 3), ["A", "B", "Cf"], None),
        (
            "2^3 x2 + all 2-way",
            _two_level(["A", "B", "Cf"], 2, 4),
            ["A", "B", "Cf"],
            [("A", "B"), ("A", "Cf"), ("B", "Cf")],
        ),
    ],
)
def test_anova_matches_statsmodels(label, rows, factors, interactions) -> None:
    """Sums of squares, df, F and p must equal a Type-I fit of the same model."""
    pd = pytest.importorskip("pandas")
    sm = pytest.importorskip("statsmodels.api")
    smf = pytest.importorskip("statsmodels.formula.api")

    table = anova_report(rows, "y", factors=factors, interactions=interactions)
    terms = [f"C(Q('{f}'))" for f in factors]
    for ix in interactions or []:
        terms.append(":".join(f"C(Q('{f}'))" for f in ix))
    fit = smf.ols("Q('y') ~ " + " + ".join(terms), data=pd.DataFrame(rows)).fit()
    ref = sm.stats.anova_lm(fit, typ=1)

    index = {}
    for i, name in enumerate(ref.index):
        key = (
            "Residual"
            if name == "Residual"
            else tuple(sorted(part.split("'")[1] for part in name.split(":")))
        )
        index[key] = i
    for row in table.rows:
        if row.source == "Total":
            continue
        key = "Residual" if row.source == "Residual" else tuple(sorted(row.source.split(":")))
        ref_row = ref.iloc[index[key]]
        assert row.df == int(ref_row["df"]), f"{label} {row.source}: df"
        assert row.ss == pytest.approx(ref_row["sum_sq"], rel=1e-9, abs=1e-12)
        if row.f is not None and not np.isnan(ref_row.get("F", np.nan)):
            assert row.f == pytest.approx(ref_row["F"], rel=1e-7)
        if row.p is not None and not np.isnan(ref_row.get("PR(>F)", np.nan)):
            assert row.p == pytest.approx(ref_row["PR(>F)"], abs=1e-10)

    y = np.array([float(r["y"]) for r in rows])
    total = next(r for r in table.rows if r.source == "Total")
    assert total.ss == pytest.approx(float(((y - y.mean()) ** 2).sum()), rel=1e-9)


def test_a_constant_response_reports_no_f_rather_than_zero_over_zero() -> None:
    """Every SS is 0, so F is 0/0: the table must say so, not invent a number."""
    rows = [
        {"A": a, "B": b, "y": 5.0}
        for a, b in itertools.product([-1, 1], repeat=2)
        for _ in range(3)
    ]
    table = anova_report(rows, "y", factors=["A", "B"])
    for row in table.rows:
        assert row.f is None, f"{row.source} reported F={row.f} with zero variance"
        assert row.p is None, f"{row.source} reported p={row.p} with zero variance"
    assert "---" in table.summary()


def test_level_means_adjust_when_a_level_is_split_unevenly() -> None:
    """Proportional frequencies are not enough: B's levels each appear six
    times but split 4/2 across A, so the plain mean of B carries part of A's
    effect. The table must report the least-squares mean instead."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(5)
    rows = [{"A": 0, "B": b, "y": float(rng.normal())} for b in (0, 1) for _ in range(4)]
    rows += [{"A": 1, "B": b, "y": float(rng.normal())} for b in (0, 1) for _ in range(2)]
    res = level_means(rows, "y", factors=["A", "B"])
    assert res.kind == "adjusted"

    frame = pd.DataFrame(rows)
    by_factor = {f.factor: f for f in res.factors}
    # A's own levels each hold both B levels evenly, so its adjusted mean is the plain one
    plain_a = frame.groupby("A")["y"].mean().to_dict()
    for level, mean in zip(by_factor["A"].levels, by_factor["A"].means):
        assert mean == pytest.approx(plain_a[level], abs=1e-12)
    # B's are not, so the adjusted mean must differ from the plain mean
    plain_b = frame.groupby("B")["y"].mean().to_dict()
    gaps = [
        abs(mean - plain_b[level])
        for level, mean in zip(by_factor["B"].levels, by_factor["B"].means)
    ]
    assert min(gaps) > 1e-3, "B's means were not adjusted for the uneven split across A"


# ---------------------------------------------------------------------------
# The design certificate: a falsifiable claim about every rival design
# ---------------------------------------------------------------------------


def _best_quadratic_design(approx, n_runs: int, seed: int) -> float:
    """The best criterion value any ``n_runs`` design in [-1, 1] achieves.

    Random search alone does not reach the optimum closely enough to catch a
    bound nudged a fraction of a percent the wrong way, so the best draws are
    polished with Nelder-Mead.
    """
    from scipy.optimize import minimize

    def objective(flat):
        runs = [{"x": float(np.clip(v, -1.0, 1.0))} for v in flat]
        try:
            return float(approx.phi(_fim_sum(Quadratic(), QUAD_PARAMS, runs, approx.prior_fim)))
        except Exception:  # pragma: no cover - singular draws
            return 1e18

    rng = np.random.default_rng(seed)
    starts = [rng.uniform(-1.0, 1.0, n_runs) for _ in range(150)]
    best_start = min(starts, key=objective)
    best = objective(best_start)
    for start in [best_start, *(rng.uniform(-1.0, 1.0, n_runs) for _ in range(2))]:
        polished = minimize(
            objective,
            start,
            method="Nelder-Mead",
            options={"maxiter": 3000, "fatol": 1e-14, "xatol": 1e-11},
        )
        best = min(best, float(polished.fun))
    return best


@pytest.mark.parametrize(
    ("criterion", "n_runs"),
    [
        # The two configurations where the bound is tight to a few parts in a
        # billion: a bound nudged even 0.1% the wrong way is then beaten by a
        # design this search finds, which is what gives the test its teeth.
        ("trace", 4),
        ("determinant", 3),
        pytest.param("trace", 3, marks=pytest.mark.slow),
        pytest.param("determinant", 4, marks=pytest.mark.slow),
    ],
)
def test_no_design_beats_the_certified_bound(criterion: str, n_runs: int) -> None:
    """The bound claims no design of this size does better. Go looking for one."""
    design = [{"x": float(v)} for v in np.linspace(-0.9, 0.9, n_runs)]
    cert = certify_design(
        Quadratic(),
        QUAD_PARAMS,
        design,
        Target.parameters(["b0", "b1", "b2"]),
        criterion=criterion,
        design_bounds=QB,
    )
    assert 0 < cert.efficiency_lower_bound <= 1 + 1e-9
    assert cert.optimum_lower_bound <= cert.value + 1e-12

    best = _best_quadratic_design(cert.approximate, n_runs, seed=n_runs)
    bound = cert.optimum_lower_bound
    assert best >= bound - 1e-7 * max(1.0, abs(bound)), (
        f"found a {n_runs}-run design scoring {best:.10g}, below the certified {bound:.10g}"
    )
    # And the bound must not be loose to the point of being useless: the best
    # design found is within a few percent of it. Without this a bound nudged
    # the wrong way still passes the test above, hidden by the slack.
    assert best <= bound + 0.2 * max(1e-12, abs(bound))


@pytest.mark.slow
@pytest.mark.parametrize("criterion", ["trace", "determinant", "max_variance"])
def test_the_region_certificate_holds_against_a_hard_search(criterion: str) -> None:
    """``global_bound`` certifies over the whole continuous region, not just the
    candidate grid. Attack it with random search plus differential evolution."""
    from scipy.optimize import differential_evolution, minimize

    model = SymbolicModel(
        source="A*exp(-k*t)",
        parameter_names=("A", "k"),
        input_names=("t",),
        measurement_error=0.05,
    )
    from discopt.doe.runs import symbolic_experiment

    exp = symbolic_experiment(model, input_bounds=DB)
    target = Target.parameters(["k"]) if criterion == "trace" else Target.parameters(["A", "k"])
    prior = np.asarray(compute_fim(exp, DT, {"t": 0.3}).fim, dtype=float)
    cert = certify_design(
        exp,
        DT,
        [{"t": 1.0}, {"t": 3.0}],
        target,
        criterion=criterion,
        design_bounds=DB,
        global_bound=True,
        prior_fim=prior,
    )
    if not cert.region_certified:  # pragma: no cover - solver-dependent
        pytest.skip(f"no region certificate: {cert.approximate.region_note}")

    approx = cert.approximate
    assert approx.max_sensitivity_bound >= approx.sensitivity.max() - 1e-9

    lo, hi = DB["t"]

    def objective(flat):
        runs = [{"t": float(np.clip(v, lo, hi))} for v in flat]
        try:
            return float(approx.phi(_fim_sum(exp, DT, runs, approx.prior_fim)))
        except Exception:  # pragma: no cover - singular draws
            return 1e18

    rng = np.random.default_rng(0)
    best = min(objective(rng.uniform(lo, hi, 2)) for _ in range(800))
    best = min(
        best,
        float(
            differential_evolution(
                objective, [(lo, hi), (lo, hi)], seed=0, maxiter=80, tol=1e-12, polish=True
            ).fun
        ),
    )
    for _ in range(4):
        best = min(
            best,
            float(
                minimize(
                    objective,
                    rng.uniform(lo, hi, 2),
                    method="Nelder-Mead",
                    options={"maxiter": 2000, "fatol": 1e-13},
                ).fun
            ),
        )
    bound = cert.optimum_lower_bound
    assert best >= bound - 1e-7 * max(1.0, abs(bound)), (
        f"found a design scoring {best:.10g}, below the certified bound {bound:.10g}"
    )


@pytest.mark.parametrize(
    "design", [[{"x": 0.0}] * 3, [{"x": 1.0}] * 3, [{"x": 0.8}, {"x": 0.81}, {"x": 0.82}]]
)
def test_a_singular_design_is_certified_at_zero_not_nan(design) -> None:
    cert = certify_design(
        Quadratic(), QUAD_PARAMS, design, Target.parameters(["b0", "b1", "b2"]), design_bounds=QB
    )
    assert cert.efficiency_lower_bound < 1e-6
    assert np.isfinite(cert.value)


# ---------------------------------------------------------------------------
# Profile likelihood against the closed form
# ---------------------------------------------------------------------------


XS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, -0.8, 0.8, 0.3])
TRUE = {"b0": 1.5, "b1": -2.0, "b2": 0.75}
LIN_SIGMA = 0.2


class _LinearRuns(Experiment):
    """One response per fixed x, so the deviance is exactly quadratic."""

    def create_model(self, **kwargs):
        m = dm.Model("lin")
        b = {n: m.continuous(n, lb=-50, ub=50) for n in TRUE}
        out = {
            f"y{i}": b["b0"] + b["b1"] * float(x) + b["b2"] * float(x) * float(x)
            for i, x in enumerate(XS)
        }
        return ExperimentModel(m, b, {}, out, dict.fromkeys(out, LIN_SIGMA))


@pytest.mark.parametrize("level", [0.90, 0.95, 0.99])
def test_profile_ci_matches_the_closed_form_on_a_linear_model(level: float) -> None:
    """With Gaussian noise and a known sigma the profile CI is exactly
    ``theta_hat +/- sqrt(chi2(level, 1)) * se``."""
    from scipy.stats import chi2

    rng = np.random.default_rng(0)
    design = np.column_stack([np.ones_like(XS), XS, XS**2])
    beta = np.array([TRUE[n] for n in ("b0", "b1", "b2")])
    y = design @ beta + rng.normal(0, LIN_SIGMA, XS.size)
    data = {f"y{i}": float(v) for i, v in enumerate(y)}

    xtx_inv = np.linalg.inv(design.T @ design)
    beta_hat = xtx_inv @ design.T @ y
    se = LIN_SIGMA * np.sqrt(np.diag(xtx_inv))
    z = float(np.sqrt(chi2.ppf(level, 1)))

    for j, name in enumerate(("b0", "b1", "b2")):
        res = profile_likelihood(_LinearRuns(), data, name, confidence_level=level, max_steps=60)
        assert res.shape == "bounded"
        assert res.theta_hat == pytest.approx(beta_hat[j], abs=1e-8)
        assert res.threshold == pytest.approx(res.objective_hat + chi2.ppf(level, 1), abs=1e-12)
        # the grid interpolation is the only slack
        assert res.ci_lower == pytest.approx(beta_hat[j] - z * se[j], abs=1e-3 * se[j])
        assert res.ci_upper == pytest.approx(beta_hat[j] + z * se[j], abs=1e-3 * se[j])


def test_an_unidentifiable_parameter_gets_no_two_sided_interval() -> None:
    """Only the product is identifiable: k and K must not come back bounded."""
    product_xs = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])

    class ProductOnly(Experiment):
        def create_model(self, **kwargs):
            m = dm.Model("prod")
            k = m.continuous("k", lb=1e-3, ub=100.0)
            cap = m.continuous("K", lb=1e-3, ub=100.0)
            out = {f"y{i}": k * cap * float(x) for i, x in enumerate(product_xs)}
            return ExperimentModel(m, {"k": k, "K": cap}, {}, out, dict.fromkeys(out, 0.1))

    rng = np.random.default_rng(2)
    y = 2.0 * product_xs + rng.normal(0, 0.1, product_xs.size)
    data = {f"y{i}": float(v) for i, v in enumerate(y)}

    for name in ("k", "K"):
        res = profile_likelihood(ProductOnly(), data, name, max_steps=50)
        assert res.shape != "bounded", f"{name} was given a bounded CI"
        assert res.ci_upper is None
        assert any("bound" in w for w in res.warnings)
    combined = profile_likelihood(ProductOnly(), data, expression="k*K", max_steps=50)
    assert combined.shape == "bounded"
    assert combined.ci_lower < 2.0 < combined.ci_upper


# ---------------------------------------------------------------------------
# Model discrimination
# ---------------------------------------------------------------------------


class _FirstOrder(Experiment):
    def create_model(self, **kwargs):
        m = dm.Model("m1")
        k = m.continuous("k", lb=1e-3, ub=10)
        t = m.continuous("t", lb=0.0, ub=10.0)
        return ExperimentModel(m, {"k": k}, {"t": t}, {"y": 1.0 - dm.exp(-k * t)}, {"y": SIGMA})


class _SecondOrder(Experiment):
    def create_model(self, **kwargs):
        m = dm.Model("m2")
        k = m.continuous("k", lb=1e-3, ub=10)
        t = m.continuous("t", lb=0.0, ub=10.0)
        return ExperimentModel(m, {"k": k}, {"t": t}, {"y": (k * t) / (1.0 + k * t)}, {"y": SIGMA})


_RIVALS = {"first": _FirstOrder(), "second": _SecondOrder()}
_RIVAL_EST = {"first": {"k": 0.7}, "second": {"k": 0.7}}


def test_hunter_reiner_is_the_weighted_squared_prediction_gap() -> None:
    """The documented formula, evaluated by hand."""
    ts = np.linspace(0.2, 9.0, 15)
    for t in ts:
        got = evaluate_discrimination_criterion(
            _RIVALS,
            _RIVAL_EST,
            {"t": float(t)},
            criterion=DiscriminationCriterion.HR,
            seed=0,
        )
        y1 = 1.0 - np.exp(-0.7 * t)
        y2 = (0.7 * t) / (1.0 + 0.7 * t)
        assert got == pytest.approx(0.5 * 0.5 * (y1 - y2) ** 2, rel=1e-9, abs=1e-15)


@pytest.mark.parametrize(
    "criterion",
    [DiscriminationCriterion.HR, DiscriminationCriterion.BF, DiscriminationCriterion.BH],
)
def test_the_discrimination_optimum_is_the_grid_maximum(criterion) -> None:
    bounds = {"t": (0.0, 10.0)}
    res = discriminate_design(_RIVALS, _RIVAL_EST, bounds, criterion=criterion, n_starts=8, seed=0)
    at_star = evaluate_discrimination_criterion(
        _RIVALS, _RIVAL_EST, res.design, criterion=criterion, seed=0
    )
    assert at_star == pytest.approx(res.criterion_value, rel=1e-6)
    grid = np.linspace(0.0, 10.0, 1001)
    best = max(
        evaluate_discrimination_criterion(
            _RIVALS, _RIVAL_EST, {"t": float(t)}, criterion=criterion, seed=0
        )
        for t in grid
    )
    assert at_star >= best - 1e-4 * max(1.0, abs(best))


# ---------------------------------------------------------------------------
# Robust design and D-efficiency
# ---------------------------------------------------------------------------


def _decay_samples(n, seed=0):
    rng = np.random.default_rng(seed)
    return [{"A": 2.0, "k": float(k)} for k in rng.uniform(0.1, 2.0, n)]


def test_design_efficiencies_match_the_definition() -> None:
    """eff = exp((log det F_design - log det F_reference) / p), and 1 against itself."""
    exp = Decay()
    samples = _decay_samples(5, seed=0)
    design = [{"t": 0.5}, {"t": 2.0}, {"t": 4.0}]
    reference = [{"t": 0.4}, {"t": 1.5}, {"t": 3.0}]

    refs = []
    for sample in samples:
        sign, logdet = np.linalg.slogdet(_fim_sum(exp, sample, reference))
        assert sign > 0
        refs.append(logdet)
    got = design_efficiencies(exp, design, samples, reference_log_dets=refs)
    for i, sample in enumerate(samples):
        _, logdet = np.linalg.slogdet(_fim_sum(exp, sample, design))
        assert got[i] == pytest.approx(float(np.exp((logdet - refs[i]) / 2)), rel=1e-12)

    against_self = design_efficiencies(
        exp, design, samples, reference_designs=[design] * len(samples)
    )
    assert np.allclose(against_self, 1.0, atol=1e-12)


def test_efficiency_never_exceeds_one_against_each_samples_own_optimum() -> None:
    exp = Decay()
    samples = _decay_samples(4, seed=1)
    locals_ = [
        [
            dict(d)
            for d in batch_optimal_experiment(
                exp, s, DB, 2, criterion="determinant", strategy="joint", n_starts=6
            ).designs
        ]
        for s in samples
    ]
    eff = design_efficiencies(exp, [{"t": 0.5}, {"t": 2.0}], samples, reference_designs=locals_)
    assert np.all(eff <= 1.0 + 1e-8), f"efficiency above 1: {eff}"
    assert np.all(eff > 0.0)
    # all runs at one time cannot estimate both parameters
    singular = design_efficiencies(
        exp, [{"t": 1.0}, {"t": 1.0}], samples, reference_designs=locals_
    )
    assert np.all(singular == 0.0)
    with pytest.raises(ValueError, match="singular"):
        design_efficiencies(
            exp,
            [{"t": 0.5}, {"t": 2.0}],
            samples,
            reference_designs=[[{"t": 1.0}, {"t": 1.0}]] * len(samples),
        )


@pytest.mark.slow
def test_each_robust_mode_wins_on_its_own_measure() -> None:
    """maximin maximizes the worst D-efficiency, expected the mean. Each must
    beat the other on its own measure -- the trade-off, not a tie."""
    exp = Decay()
    samples = _decay_samples(10, seed=1)
    locals_ = [
        [
            dict(d)
            for d in batch_optimal_experiment(
                exp, s, DB, 2, criterion="determinant", strategy="joint", n_starts=8
            ).designs
        ]
        for s in samples
    ]
    designs = {}
    for mode in ("expected", "maximin"):
        res = robust_optimal_experiment(
            exp,
            samples,
            DB,
            criterion="D",
            robust=mode,
            n_experiments=2,
            n_starts=12,
            seed=0,
        )
        designs[mode] = [dict(d) for d in res.designs]
        # the reported log dets must be the real ones
        for i, sample in enumerate(samples):
            _, logdet = np.linalg.slogdet(_fim_sum(exp, sample, designs[mode]))
            assert float(np.asarray(res.log_dets).ravel()[i]) == pytest.approx(logdet, rel=1e-9)

    eff = {
        mode: design_efficiencies(exp, d, samples, reference_designs=locals_)
        for mode, d in designs.items()
    }
    assert eff["maximin"].min() >= eff["expected"].min() - 1e-9
    assert eff["expected"].mean() >= eff["maximin"].mean() - 1e-9
