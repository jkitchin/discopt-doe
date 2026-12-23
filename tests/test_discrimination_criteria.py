"""Analytic and closed-form tests for the five discrimination criteria.

Each criterion has at least one *quantitative* test that either
matches a closed-form value or reduces to a known limit.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.doe import (
    DesignCriterion,
    DiscriminationCriterion,
    DiscriminationDesignResult,
    discriminate_compound,
    discriminate_design,
)
from discopt.estimate import Experiment, ExperimentModel

# ─────────────────────────────────────────────────────────────────────
# Fixtures: linear vs quadratic on a single design variable
# ─────────────────────────────────────────────────────────────────────


class LinearExp(Experiment):
    """``y = a * x``."""

    def create_model(self, **kw):
        m = dm.Model("linear")
        a = m.continuous("a", lb=0.1, ub=5.0)
        x = m.continuous("x", lb=0.0, ub=2.0)
        return ExperimentModel(m, {"a": a}, {"x": x}, {"y": a * x}, {"y": 0.5})


class QuadraticExp(Experiment):
    """``y = a * x^2``."""

    def create_model(self, **kw):
        m = dm.Model("quadratic")
        a = m.continuous("a", lb=0.1, ub=5.0)
        x = m.continuous("x", lb=0.0, ub=2.0)
        return ExperimentModel(m, {"a": a}, {"x": x}, {"y": a * x * x}, {"y": 0.5})


EXPS = {"linear": LinearExp(), "quadratic": QuadraticExp()}
PE = {"linear": {"a": 1.0}, "quadratic": {"a": 1.0}}
BOUNDS = {"x": (0.0, 2.0)}


# ─────────────────────────────────────────────────────────────────────
# Hunter-Reiner
# ─────────────────────────────────────────────────────────────────────


class TestHunterReiner:
    def test_returns_discrimination_result(self):
        r = discriminate_design(
            EXPS, PE, BOUNDS, criterion=DiscriminationCriterion.HR, n_starts=5, seed=0
        )
        assert isinstance(r, DiscriminationDesignResult)
        assert set(r.model_names) == {"linear", "quadratic"}
        assert r.criterion is DiscriminationCriterion.HR

    def test_picks_upper_bound(self):
        """``|a·x − a·x²|² = a²(x − x²)²`` on [0, 2] is maximised at x=2
        (value 4) for a=1; x=0 gives 0; x=1 gives 0. Argmax = x=2.
        """
        r = discriminate_design(
            EXPS, PE, BOUNDS, criterion=DiscriminationCriterion.HR, n_starts=10, seed=0
        )
        assert r.design["x"] == pytest.approx(2.0, abs=1e-4)

    def test_closed_form_value_at_upper_bound(self):
        """At x=2: (2 − 4)² = 4; with w_i=w_j=0.5, HR = 0.5·0.5·4 = 1.0."""
        r = discriminate_design(
            EXPS, PE, BOUNDS, criterion=DiscriminationCriterion.HR, n_starts=3, seed=0
        )
        assert r.criterion_value == pytest.approx(1.0, abs=1e-3)

    def test_pairwise_matrix_is_symmetric(self):
        r = discriminate_design(
            EXPS, PE, BOUNDS, criterion=DiscriminationCriterion.HR, n_starts=3, seed=0
        )
        assert r.pairwise_divergence is not None
        np.testing.assert_allclose(r.pairwise_divergence, r.pairwise_divergence.T, atol=1e-12)
        assert np.all(np.diag(r.pairwise_divergence) == 0.0)


# ─────────────────────────────────────────────────────────────────────
# Buzzi-Ferraris-Forzatti
# ─────────────────────────────────────────────────────────────────────


class TestBuzziFerraris:
    def test_picks_upper_bound(self):
        r = discriminate_design(
            EXPS, PE, BOUNDS, criterion=DiscriminationCriterion.BF, n_starts=10, seed=0
        )
        assert r.design["x"] == pytest.approx(2.0, abs=1e-4)

    def test_bf_closed_form_value(self):
        """Scalar 2-model case: T = Δ²/S with S = 2σ² + V_i + V_j.

        Regression: an early version used S = σ² + V_i + V_j; a later one added
        a tr(2Σ S⁻¹) term that does not depend on the models' disagreement and
        rewarded runs where they agree. Neither is the Buzzi-Ferraris-Forzatti
        statistic.
        """
        from discopt.doe.discrimination import _ModelPrediction, _criterion_buzzi_ferraris

        sigma2 = 0.25
        vi, vj = 0.1, 0.3
        yi, yj = 2.0, 0.5
        preds = {
            "i": _ModelPrediction(
                y_hat=np.array([yi]),
                V=np.array([[vi]]),
                Sigma_y=np.array([[sigma2]]),
                response_names=["y"],
                fim_result=None,
            ),
            "j": _ModelPrediction(
                y_hat=np.array([yj]),
                V=np.array([[vj]]),
                Sigma_y=np.array([[sigma2]]),
                response_names=["y"],
                fim_result=None,
            ),
        }
        total, pw = _criterion_buzzi_ferraris(preds, {"i": 0.5, "j": 0.5})
        S = 2 * sigma2 + vi + vj
        expected_T = (yi - yj) ** 2 / S
        assert pw[0, 1] == pytest.approx(expected_T)
        assert total == pytest.approx(0.5 * 0.5 * expected_T)

    def test_bf_symmetric_in_model_order(self):
        """The pairwise statistic is order-independent even with unequal σ."""
        from discopt.doe.discrimination import _ModelPrediction, _criterion_buzzi_ferraris

        def pred(y, v, s):
            return _ModelPrediction(
                y_hat=np.array([y]),
                V=np.array([[v]]),
                Sigma_y=np.array([[s]]),
                response_names=["y"],
                fim_result=None,
            )

        a, b = pred(2.0, 0.1, 0.2), pred(0.5, 0.3, 0.6)
        t_ab, _ = _criterion_buzzi_ferraris({"i": a, "j": b}, {"i": 0.5, "j": 0.5})
        t_ba, _ = _criterion_buzzi_ferraris({"i": b, "j": a}, {"i": 0.5, "j": 0.5})
        assert t_ab == pytest.approx(t_ba)

    def test_prior_fim_shrinks_prediction_covariance(self):
        """Supplying a larger prior FIM reduces the prediction covariance V.

        Regression: without prior_fims, V came from the single candidate FIM
        and was independent of how well the parameters are actually known.
        """
        from discopt.doe.discrimination import _predict_with_covariance

        exp = LinearExp()
        pv, dv = {"a": 1.0}, {"x": 1.5}
        small = _predict_with_covariance(exp, pv, dv, prior_fim=np.array([[1.0]]))
        large = _predict_with_covariance(exp, pv, dv, prior_fim=np.array([[100.0]]))
        assert large.V[0, 0] < small.V[0, 0]

    def test_misaligned_response_names_raise(self):
        """All criteria index responses positionally; mismatched names error."""
        from discopt.doe.discrimination import _predict_all_models

        class ExpY(Experiment):
            def create_model(self, **kw):
                m = dm.Model("y")
                a = m.continuous("a", lb=0.1, ub=5.0)
                x = m.continuous("x", lb=0.0, ub=2.0)
                return ExperimentModel(m, {"a": a}, {"x": x}, {"y": a * x}, {"y": 0.5})

        class ExpZ(Experiment):
            def create_model(self, **kw):
                m = dm.Model("z")
                a = m.continuous("a", lb=0.1, ub=5.0)
                x = m.continuous("x", lb=0.0, ub=2.0)
                return ExperimentModel(m, {"a": a}, {"x": x}, {"z": a * x}, {"z": 0.5})

        with pytest.raises(ValueError, match="response namespace"):
            _predict_all_models(
                {"m1": ExpY(), "m2": ExpZ()},
                {"m1": {"a": 1.0}, "m2": {"a": 1.0}},
                {"x": 1.0},
            )

    def test_bf_argmax_matches_hr_argmax_on_symmetric_problem(self):
        """On a symmetric problem where prediction covariances are
        equal across models, the BF criterion and HR criterion share
        the same argmax.
        """
        r_hr = discriminate_design(
            EXPS, PE, BOUNDS, criterion=DiscriminationCriterion.HR, n_starts=5, seed=0
        )
        r_bf = discriminate_design(
            EXPS, PE, BOUNDS, criterion=DiscriminationCriterion.BF, n_starts=5, seed=0
        )
        assert r_bf.design["x"] == pytest.approx(r_hr.design["x"], abs=1e-3)


# ─────────────────────────────────────────────────────────────────────
# Jensen-Rényi
# ─────────────────────────────────────────────────────────────────────


class TestJensenRenyi:
    def test_picks_upper_bound(self):
        r = discriminate_design(
            EXPS, PE, BOUNDS, criterion=DiscriminationCriterion.JR, n_starts=10, seed=0
        )
        assert r.design["x"] == pytest.approx(2.0, abs=1e-4)

    def test_nonnegative(self):
        """Jensen-Rényi divergence is non-negative."""
        r = discriminate_design(
            EXPS, PE, BOUNDS, criterion=DiscriminationCriterion.JR, n_starts=5, seed=0
        )
        assert r.criterion_value >= -1e-10  # numerical slack

    def test_vanishes_for_identical_models(self):
        """If both models make the same predictions with the same
        covariance, JR should be ~0."""
        # Two copies of the same model.
        exps = {"a": LinearExp(), "b": LinearExp()}
        pe = {"a": {"a": 1.0}, "b": {"a": 1.0}}
        r = discriminate_design(
            exps, pe, BOUNDS, criterion=DiscriminationCriterion.JR, n_starts=5, seed=0
        )
        assert abs(r.criterion_value) < 1e-8


# ─────────────────────────────────────────────────────────────────────
# Mutual information
# ─────────────────────────────────────────────────────────────────────


class TestMutualInformation:
    def test_picks_upper_bound_at_moderate_samples(self):
        """MI argmax should agree with HR/BF on this problem even at
        modest sample counts (noise averages out at the optimum)."""
        r = discriminate_design(
            EXPS,
            PE,
            BOUNDS,
            criterion=DiscriminationCriterion.MI,
            n_starts=5,
            mi_samples=1000,
            seed=0,
        )
        assert r.design["x"] == pytest.approx(2.0, abs=0.05)

    def test_returns_no_pairwise_matrix(self):
        r = discriminate_design(
            EXPS,
            PE,
            BOUNDS,
            criterion=DiscriminationCriterion.MI,
            n_starts=3,
            mi_samples=500,
            seed=0,
        )
        assert r.pairwise_divergence is None

    def test_nonnegative(self):
        r = discriminate_design(
            EXPS,
            PE,
            BOUNDS,
            criterion=DiscriminationCriterion.MI,
            n_starts=3,
            mi_samples=500,
            seed=0,
        )
        # MC has ±noise; allow small negative.
        assert r.criterion_value > -0.1


# ─────────────────────────────────────────────────────────────────────
# DT-compound
# ─────────────────────────────────────────────────────────────────────


class TestDTCompound:
    def test_lambda_one_matches_bf(self):
        """``λ = 1`` should produce the same design and value as pure BF."""
        r_bf = discriminate_design(
            EXPS, PE, BOUNDS, criterion=DiscriminationCriterion.BF, n_starts=5, seed=0
        )
        r_dt = discriminate_compound(
            EXPS,
            PE,
            BOUNDS,
            discrimination_weight=1.0,
            discrimination_criterion=DiscriminationCriterion.BF,
            precision_model="linear",
            n_starts=5,
            seed=0,
        )
        assert r_dt.criterion is DiscriminationCriterion.DT
        np.testing.assert_allclose(r_dt.criterion_value, r_bf.criterion_value, atol=1e-4)
        assert r_dt.design["x"] == pytest.approx(r_bf.design["x"], abs=1e-3)

    def test_lambda_zero_maximises_single_model_precision(self):
        """``λ = 0`` should put the experiment where ``log_det(FIM_linear)``
        is largest, ignoring discrimination."""
        r_dt = discriminate_compound(
            EXPS,
            PE,
            BOUNDS,
            discrimination_weight=0.0,
            precision_criterion=DesignCriterion.D_OPTIMAL,
            precision_model="linear",
            n_starts=5,
            seed=0,
        )
        # For y = a*x (a=1), FIM_a = x^2/sigma^2. Maximising log(det) == log(x^2/sigma^2),
        # so argmax over [0, 2] is x=2.
        assert r_dt.design["x"] == pytest.approx(2.0, abs=1e-4)

    def test_bad_weight_raises(self):
        with pytest.raises(ValueError, match="discrimination_weight"):
            discriminate_compound(
                EXPS, PE, BOUNDS, discrimination_weight=-0.1, precision_model="linear"
            )

    def test_unknown_precision_model_raises(self):
        with pytest.raises(KeyError, match="precision_model"):
            discriminate_compound(
                EXPS, PE, BOUNDS, discrimination_weight=0.5, precision_model="does_not_exist"
            )

    def test_default_precision_model_warns(self):
        r = discriminate_compound(EXPS, PE, BOUNDS, discrimination_weight=0.5, n_starts=3, seed=0)
        assert any("precision_model" in w for w in r.warnings)


# ─────────────────────────────────────────────────────────────────────
# API validation
# ─────────────────────────────────────────────────────────────────────


class TestValidation:
    def test_single_model_raises(self):
        with pytest.raises(ValueError, match="at least 2 candidate models"):
            discriminate_design({"only": LinearExp()}, {"only": {"a": 1.0}}, BOUNDS)

    def test_mismatched_param_estimates_keys(self):
        with pytest.raises(ValueError, match="share keys"):
            discriminate_design(
                EXPS,
                {"linear": {"a": 1.0}, "other": {"a": 1.0}},
                BOUNDS,
            )

    def test_empty_design_bounds(self):
        with pytest.raises(ValueError, match="non-empty"):
            discriminate_design(EXPS, PE, {})

    def test_unknown_design_bound_key_raises(self):
        with pytest.raises(ValueError, match="not design inputs"):
            discriminate_design(EXPS, PE, {"temperture": (0.0, 2.0)})

    def test_dt_not_callable_as_plain_criterion(self):
        with pytest.raises(ValueError, match="discriminate_compound"):
            discriminate_design(EXPS, PE, BOUNDS, criterion=DiscriminationCriterion.DT)

    def test_model_priors_wrong_keys(self):
        with pytest.raises(ValueError, match="model_priors"):
            discriminate_design(EXPS, PE, BOUNDS, model_priors={"linear": 0.5, "other": 0.5})

    def test_model_priors_zero_sum(self):
        with pytest.raises(ValueError, match="positive"):
            discriminate_design(EXPS, PE, BOUNDS, model_priors={"linear": 0.0, "quadratic": 0.0})

    def test_all_candidates_failing_raises(self):
        """When every candidate fails, raise instead of returning a garbage best.

        Regression: the finite _SINGULAR_SENTINEL was accepted as a real 'best'
        value, so a failing design was returned silently.
        """

        class ExpY(Experiment):
            def create_model(self, **kw):
                m = dm.Model("y")
                a = m.continuous("a", lb=0.1, ub=5.0)
                x = m.continuous("x", lb=0.0, ub=2.0)
                return ExperimentModel(m, {"a": a}, {"x": x}, {"y": a * x}, {"y": 0.5})

        class ExpZ(Experiment):
            def create_model(self, **kw):
                m = dm.Model("z")
                a = m.continuous("a", lb=0.1, ub=5.0)
                x = m.continuous("x", lb=0.0, ub=2.0)
                return ExperimentModel(m, {"a": a}, {"x": x}, {"z": a * x}, {"z": 0.5})

        with pytest.raises(RuntimeError, match="No feasible design"):
            discriminate_design(
                {"m1": ExpY(), "m2": ExpZ()},
                {"m1": {"a": 1.0}, "m2": {"a": 1.0}},
                BOUNDS,
            )


# ─────────────────────────────────────────────────────────────────────
# Three-model stress test
# ─────────────────────────────────────────────────────────────────────


class CubicExp(Experiment):
    def create_model(self, **kw):
        m = dm.Model("cubic")
        a = m.continuous("a", lb=0.1, ub=5.0)
        x = m.continuous("x", lb=0.0, ub=2.0)
        return ExperimentModel(m, {"a": a}, {"x": x}, {"y": a * x * x * x}, {"y": 0.5})


class TestThreeModels:
    """Three rival models at once: BF and JR should both support this
    natively, and pairwise_divergence should be (3, 3)."""

    def _exps_pe(self):
        exps = {"linear": LinearExp(), "quadratic": QuadraticExp(), "cubic": CubicExp()}
        pe = {k: {"a": 1.0} for k in exps}
        return exps, pe

    def test_bf_three_models(self):
        exps, pe = self._exps_pe()
        r = discriminate_design(
            exps, pe, BOUNDS, criterion=DiscriminationCriterion.BF, n_starts=10, seed=0
        )
        assert r.design["x"] == pytest.approx(2.0, abs=1e-3)
        assert r.pairwise_divergence.shape == (3, 3)

    def test_jr_three_models(self):
        exps, pe = self._exps_pe()
        r = discriminate_design(
            exps, pe, BOUNDS, criterion=DiscriminationCriterion.JR, n_starts=10, seed=0
        )
        assert r.design["x"] == pytest.approx(2.0, abs=1e-3)


class TestMultiStartRefinement:
    """``n_starts`` must buy local searches, not just a denser random scan.

    Regression: ``_optimize_over_design`` scored every candidate, then ran
    L-BFGS-B once from the single best *sample*. On a rugged objective the best
    sample often sits in a different basin from the best optimum, so the extra
    starts were never followed downhill and raising ``n_starts`` could not fix
    a wrong answer. Seen in practice as a compound design whose chosen run was
    worse on *both* of its own criteria than the run chosen at a neighbouring
    ``discrimination_weight``.
    """

    @staticmethod
    def _rugged(design):
        # Two basins separated by a genuine barrier. The wide one (min -3.5 at
        # x = 1) is where the best random sample lands; the narrow one
        # (min -5 at x = 8) is the global optimum, reachable downhill only
        # from a start near the upper bound.
        x = design["x"]
        return -3.5 * np.exp(-((x - 1.0) ** 2) / 2.0) - 5.0 * np.exp(
            -((x - 8.0) ** 2) / (2 * 0.25**2)
        )

    def test_refines_from_more_than_the_best_sample(self):
        from discopt.doe.discrimination import _optimize_over_design

        best = _optimize_over_design(
            self._rugged, {"x": (0.0, 8.3)}, n_starts=8, local_refine=True, seed=0
        )
        assert best is not None
        # Refining only the best sample lands in the wide basin at -3.5.
        assert best["x"] == pytest.approx(8.0, abs=1e-3)
        assert self._rugged(best) == pytest.approx(-5.0, abs=1e-6)

    @staticmethod
    def _candidates(bounds, n_starts, seed):
        """Rebuild the candidate list `_optimize_over_design` generates."""
        names = list(bounds.keys())
        rng = np.random.default_rng(seed)
        cands = [{n: float(rng.uniform(*bounds[n])) for n in names} for _ in range(n_starts)]
        for n in names:
            for val in bounds[n]:
                point = {nn: 0.5 * (bounds[nn][0] + bounds[nn][1]) for nn in names}
                point[n] = float(val)
                cands.append(point)
        return cands

    def test_without_refinement_the_result_is_one_of_the_samples(self):
        from discopt.doe.discrimination import _optimize_over_design

        bounds = {"x": (0.0, 8.3)}
        best = _optimize_over_design(self._rugged, bounds, n_starts=8, local_refine=False, seed=0)
        assert best is not None
        # The real invariant: with no descent, the answer must be the best
        # *sampled* candidate -- not merely a value on the wrong side of some
        # threshold, which holds at seed 0 only by accident.
        cands = self._candidates(bounds, 8, 0)
        expected = min(cands, key=self._rugged)
        assert best["x"] == pytest.approx(expected["x"], abs=1e-12)

    def test_every_feasible_start_is_refined(self):
        """Regression: a fixed budget dropped the lowest-ranked candidates.

        The pool is ``n_starts + 2 * n_design_vars`` long, so slicing it to
        ``n_starts`` always discarded the bottom ``2 * d`` -- precisely where
        the bound and centre points sit, since they are chosen for coverage
        rather than for their sampled value. Raising ``n_starts`` grew the
        pool too, so it could never rescue a dropped start.
        """
        from discopt.doe import _fd
        from discopt.doe import discrimination as _disc

        bounds = {"x": (0.0, 8.3), "y": (0.0, 1.0)}
        n_starts = 5
        seen: list[float] = []
        # the refinement calls scipy through discopt.doe._fd.minimize_in_box
        real_minimize = _fd.minimize

        def counting_minimize(fun, x0, **kw):
            seen.append(float(np.asarray(x0, dtype=float)[0]))
            return real_minimize(fun, x0, **kw)

        _fd.minimize = counting_minimize
        try:
            _disc._optimize_over_design(
                lambda d: self._rugged(d) + d["y"],
                bounds,
                n_starts=n_starts,
                local_refine=True,
                seed=0,
            )
        finally:
            _fd.minimize = real_minimize

        expected = self._candidates(bounds, n_starts, 0)
        assert len(seen) == len(expected), (
            f"refined {len(seen)} starts but the pool holds {len(expected)}"
        )
        for cand in expected:
            assert any(abs(cand["x"] - got) < 1e-12 for got in seen), (
                f"start at x={cand['x']} was never refined"
            )

    def test_infeasible_candidates_are_skipped_not_refined(self):
        from discopt.doe.discrimination import _SINGULAR_SENTINEL, _optimize_over_design

        def half_broken(design):
            x = design["x"]
            if x < 4.0:
                return _SINGULAR_SENTINEL
            return (x - 6.0) ** 2

        best = _optimize_over_design(
            half_broken, {"x": (0.0, 10.0)}, n_starts=6, local_refine=True, seed=0
        )
        assert best is not None
        assert best["x"] == pytest.approx(6.0, abs=1e-3)

    def test_all_infeasible_returns_none(self):
        from discopt.doe.discrimination import _SINGULAR_SENTINEL, _optimize_over_design

        best = _optimize_over_design(
            lambda d: _SINGULAR_SENTINEL, {"x": (0.0, 1.0)}, n_starts=4, local_refine=True, seed=0
        )
        assert best is None


class TestCompoundNormalisation:
    """`normalize=True` puts both terms on a common, dimensionless scale.

    The raw compound objective adds a log-determinant to a discrimination
    criterion that carries 1/sigma^2, so lambda is not dimensionless and the
    precision/discrimination crossover moves when the noise is restated. The
    normalised form combines log-efficiencies instead: each term is measured
    against its own optimum, so both are <= 0 and both are exactly 0 there.
    """

    def test_endpoints_still_collapse(self):
        r0 = discriminate_compound(
            EXPS, PE, BOUNDS, discrimination_weight=0.0, normalize=True, n_starts=8, seed=0
        )
        r1 = discriminate_compound(
            EXPS, PE, BOUNDS, discrimination_weight=1.0, normalize=True, n_starts=8, seed=0
        )
        pure = discriminate_design(
            EXPS, PE, BOUNDS, criterion=DiscriminationCriterion.BF, n_starts=8, seed=0
        )
        assert r1.design["x"] == pytest.approx(pure.design["x"], abs=1e-3)
        assert np.isfinite(r0.criterion_value)

    def test_log_efficiency_is_zero_at_each_own_optimum(self):
        # lambda = 0 optimises the precision term alone, so its log-efficiency
        # -- and therefore the whole compound value -- must be 0 there.
        r0 = discriminate_compound(
            EXPS, PE, BOUNDS, discrimination_weight=0.0, normalize=True, n_starts=8, seed=0
        )
        assert r0.criterion_value == pytest.approx(0.0, abs=1e-6)
        r1 = discriminate_compound(
            EXPS, PE, BOUNDS, discrimination_weight=1.0, normalize=True, n_starts=8, seed=0
        )
        assert r1.criterion_value == pytest.approx(0.0, abs=1e-6)

    def test_intermediate_weight_is_a_nonpositive_blend(self):
        r = discriminate_compound(
            EXPS, PE, BOUNDS, discrimination_weight=0.5, normalize=True, n_starts=8, seed=0
        )
        # Both terms are log-efficiencies, so neither can exceed its own optimum.
        assert r.criterion_value <= 1e-9

    def test_rejects_a_precision_criterion_it_cannot_normalise(self):
        with pytest.raises(ValueError, match="determinant"):
            discriminate_compound(
                EXPS,
                PE,
                BOUNDS,
                discrimination_weight=0.5,
                normalize=True,
                precision_criterion=DesignCriterion.A_OPTIMAL,
                n_starts=4,
                seed=0,
            )

    def test_unnormalised_remains_the_default(self):
        plain = discriminate_compound(
            EXPS, PE, BOUNDS, discrimination_weight=0.5, n_starts=8, seed=0
        )
        assert plain.criterion_value > 0.0  # a raw log-det blend, not an efficiency
