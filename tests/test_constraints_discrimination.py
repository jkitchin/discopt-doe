"""Constraints in model discrimination (issue #97, phase 4)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("discopt.estimate")
pytest.importorskip("jax")

from discopt.doe import (  # noqa: E402
    DiscriminationCriterion,
    Limit,
    NotTogether,
    ResponseLimit,
    SymbolicModel,
    discriminate_compound,
    discriminate_design,
    evaluate_discrimination_criterion,
    sequential_discrimination,
    symbolic_experiment,
)

BOX = {"A": (0.0, 10.0), "B": (0.0, 10.0)}


def _exp(source, params):
    return symbolic_experiment(SymbolicModel(source, params, ("A", "B"), measurement_error=0.5))


MODELS = {
    "additive": _exp("a*A + b*B", ("a", "b")),
    "saturating": _exp("a*A/(1 + c*A) + b*B/(1 + c*B)", ("a", "b", "c")),
}
THETA = {"additive": {"a": 1.0, "b": 0.8}, "saturating": {"a": 1.5, "b": 1.2, "c": 0.08}}
PRIORS = {"additive": np.diag([40.0, 40.0]), "saturating": np.diag([60.0, 60.0, 900.0])}


def _grid(ok, criterion, n=81):
    """Best criterion value over the allowed part of a grid."""
    axis = np.linspace(0, 10, n)
    values = [
        evaluate_discrimination_criterion(
            MODELS, THETA, {"A": a, "B": b}, criterion=criterion, prior_fims=PRIORS, seed=1
        )
        for a in axis[::4]
        for b in axis[::4]
        if ok(a, b)
    ]
    return max(values)


@pytest.mark.parametrize("criterion", ["HR", "BF", "JR"])
def test_cost_and_not_together_against_a_grid(criterion):
    crit = getattr(DiscriminationCriterion, criterion)
    rules = [Limit("3*A + 12*B", upper=4.5, name="cost"), NotTogether("A", "B")]
    res = discriminate_design(
        MODELS, THETA, BOX, criterion=crit, prior_fims=PRIORS, constraints=rules, n_starts=4, seed=1
    )
    A, B = res.design["A"], res.design["B"]
    assert A == 0 or B == 0
    assert 3 * A + 12 * B <= 4.5 * (1 + 2e-6)
    best = _grid(lambda a, b: (a == 0 or b == 0) and 3 * a + 12 * b <= 4.5, crit)
    assert res.criterion_value >= best * (1 - 1e-6)
    assert any("cost" in c for c in res.active_constraints)


def test_without_constraints_nothing_changes():
    plain = discriminate_design(MODELS, THETA, BOX, prior_fims=PRIORS, n_starts=4, seed=1)
    empty = discriminate_design(
        MODELS, THETA, BOX, prior_fims=PRIORS, n_starts=4, seed=1, constraints=[]
    )
    assert plain.design == empty.design
    assert plain.active_constraints is None


def test_response_limit_holds_for_every_model():
    # "saturating" predicts the larger response here, so it decides.
    res = discriminate_design(
        MODELS,
        THETA,
        BOX,
        prior_fims=PRIORS,
        n_starts=4,
        constraints=ResponseLimit("y", upper=3.0),
        seed=1,
    )
    y = {k: v["y"] for k, v in res.predicted_responses.items()}
    assert max(y.values()) == pytest.approx(3.0, abs=1e-3)
    assert min(y.values()) < 2.9


def test_confidence_needs_the_prior_of_every_model():
    limit = ResponseLimit("y", upper=3.0, confidence=0.95)
    with pytest.raises(ValueError, match="saturating.*prior_fims"):
        discriminate_design(
            MODELS,
            THETA,
            BOX,
            n_starts=2,
            constraints=limit,
            prior_fims={"additive": PRIORS["additive"]},
        )
    res = discriminate_design(
        MODELS, THETA, BOX, prior_fims=PRIORS, n_starts=4, constraints=limit, seed=1
    )
    A, B = res.design["A"], res.design["B"]
    se = np.sqrt((A**2 + B**2) / 40.0)
    assert A + 0.8 * B + 1.6448536 * se <= 3.0 + 1e-4
    assert res.active_constraints


def test_equality():
    res = discriminate_design(
        MODELS, THETA, BOX, prior_fims=PRIORS, n_starts=3, constraints=Limit("A + B", 6, 6), seed=1
    )
    assert res.design["A"] + res.design["B"] == pytest.approx(6, abs=1e-4)


@pytest.mark.parametrize("normalize", [False, True])
def test_compound(normalize):
    rule = Limit("A + B", upper=2)
    ends = []
    for weight in (0.0, 1.0):
        res = discriminate_compound(
            MODELS,
            THETA,
            BOX,
            discrimination_weight=weight,
            normalize=normalize,
            precision_model="additive",
            prior_fims=PRIORS,
            constraints=rule,
            n_starts=3,
            seed=1,
        )
        assert res.design["A"] + res.design["B"] <= 2 + 1e-4
        assert res.active_constraints == ["A + B <= 2"]
        ends.append(res)
    if normalize:  # each term is measured against the best allowed run
        assert [r.criterion_value for r in ends] == pytest.approx([0.0, 0.0], abs=1e-5)


def test_impossible_rules_name_the_conflict():
    with pytest.raises(ValueError, match="A \\+ B >= 30"):
        discriminate_design(MODELS, THETA, BOX, constraints=Limit("A + B", lower=30))


class _Kinetics:
    """Decay from ``C0`` after ``t``, over the runs so far plus one free run."""

    def __init__(self, order):
        self.order, self.runs = order, []

    def create_model(self, **kwargs):
        import discopt.modeling as dm
        from discopt.estimate import ExperimentModel

        m = dm.Model("kinetics")
        k = m.continuous("k", lb=0.01, ub=5.0)
        inputs = {
            "t": m.continuous("t", lb=0.0, ub=20.0),
            "C0": m.continuous("C0", lb=0.1, ub=5.0),
        }

        def y(t, C0):
            return C0 * dm.exp(-k * t) if self.order == 1 else C0 / (1.0 + k * C0 * t)

        responses = {f"run{i}": y(t, C0) for i, (t, C0) in enumerate(self.runs)}
        responses["next"] = y(**inputs)
        return ExperimentModel(m, {"k": k}, inputs, responses, dict.fromkeys(responses, 0.05))


def test_sequential():
    models = {"first": _Kinetics(1), "second": _Kinetics(2)}
    data, seen = {}, []

    def measure(t, C0):
        label = f"run{len(data)}"
        for m in models.values():
            m.runs.append((t, C0))
        return {label: float(C0 * np.exp(-0.5 * t))}

    for t in (1.0, 2.0, 3.0):
        data.update(measure(t, 1.0))

    def run(design):
        seen.append(design)
        data.update(new := measure(design["t"], design["C0"]))
        return new

    box = {"t": (0.0, 10.0), "C0": (0.1, 5.0)}
    rule = Limit("t*C0", upper=4.0)
    with pytest.raises(ValueError, match="t >= 30"):
        sequential_discrimination(models, dict(data), box, constraints=Limit("t", lower=30))
    sequential_discrimination(
        models,
        dict(data),
        box,
        n_rounds=2,
        run_experiment=run,
        stop_when_dominant=1.1,
        n_starts=3,
        constraints=[rule, ResponseLimit("next", lower=0.3, confidence=0.9)],
        seed=1,
    )
    assert len(seen) == 2
    for d in seen:
        assert d["t"] * d["C0"] <= 4 * (1 + 2e-6)
